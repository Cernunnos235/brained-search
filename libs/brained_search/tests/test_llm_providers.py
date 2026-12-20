"""Tests du catalogue de fournisseurs d'inférence et de ses surcharges.

Quatre familles :

- les helpers historiques du catalogue (``parse_model_ref``,
  ``resolve_provider_config``, ``is_configured``) ;
- la fusion des trois couches — catalogue ← ``providers.json`` ← environnement —
  et ses cas dégradés (fichier absent, JSON corrompu) ;
- le fichier de surcharges lui-même : jamais de secret, écriture atomique ;
- le test de connexion, contre un faux serveur local (200, 401, 429, 302,
  délai dépassé), et la non-régression des replis du serveur MCP, qui lisaient
  avant ce catalogue deux tables locales.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest
from brained_search import mcp_server
from brained_search.llm_providers import (
    FALLBACK_PROVIDERS,
    PROVIDERS,
    add_provider,
    # alias : pytest collecterait ``test_connection`` comme un test
    test_connection as run_connection_test,
    is_configured,
    load_overrides,
    load_providers,
    parse_model_ref,
    providers_path,
    reset_provider,
    resolve_provider_config,
    save_overrides,
    update_provider,
)

#: Variables que la machine de test peut porter : elles fausseraient l'état des
#: clés et les URL de base. Toutes sont retirées avant chaque test.
_KEY_ENV_VARS = tuple(
    str(entry["api_key_env"]) for entry in PROVIDERS.values() if entry["api_key_env"]
)
_BASE_ENV_VARS = tuple(f"{provider_id.upper()}_API_BASE" for provider_id in PROVIDERS)


@pytest.fixture(autouse=True)
def providers_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Aucune surcharge ni clé réelle : chaque test part du seul catalogue."""
    path = tmp_path / "providers.json"
    monkeypatch.setenv("BRAINED_PROVIDERS_CONFIG", str(path))
    for name in _KEY_ENV_VARS + _BASE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return path


# ---------------------------------------------------------------------------
# Helpers du catalogue
# ---------------------------------------------------------------------------


def test_parse_model_ref_splits_only_first_slash() -> None:
    assert parse_model_ref("openai/gpt-4o") == ("openai", "gpt-4o")
    assert parse_model_ref("openrouter/anthropic/claude-x") == (
        "openrouter",
        "anthropic/claude-x",
    )


def test_parse_model_ref_returns_none_for_unknown_prefix() -> None:
    assert parse_model_ref("model-without-provider") == (None, "model-without-provider")
    assert parse_model_ref("acme/whatever") == (None, "acme/whatever")
    # un fournisseur ajouté est « connu » quand l'appelant le fournit
    assert parse_model_ref("acme/m1", providers=["acme"]) == ("acme", "m1")


def test_the_catalog_lists_the_configured_models() -> None:
    """Les identifiants retenus par fournisseur sont bien dans le catalogue."""
    expected = {
        "anthropic": {"claude-haiku-5.5"},
        "google": {"gemini-4-neon"},
        "mistral": {"deepseek-v4-1-flash-1017", "zai-glm-5-4"},
        "zai": {"glm-5.4"},
        "moonshot": {"kimi-k3.1-pro"},
        "ollama": {
            "deepseek-v4.1-flash:cloud",
            "ergo:cloud",
            "glm-5.4:cloud",
            "mimo-v2.6-flash:cloud",
        },
        "openrouter": {
            "prime-intellect/intellect-4:free",
            "nvidia/nemotron-3.5-lightning:free",
        },
    }
    for provider, model_ids in expected.items():
        catalog = {model["id"] for model in PROVIDERS[provider]["models"]}
        assert model_ids <= catalog, provider


def test_the_openrouter_catalog_drops_the_retired_models() -> None:
    """``intellect-4`` entre, ``ernie-5.5-flash-preview`` et ``muse-ember`` sortent.

    Les deux sortants sont aussi dans ``flowsettings.KH_POOL_RETIRED`` : un
    modèle absent du catalogue ne doit pas rester dans le pool.
    """
    catalog = {model["id"] for model in PROVIDERS["openrouter"]["models"]}

    assert "prime-intellect/intellect-4:free" in catalog
    assert "baidu/ernie-5.5-flash-preview:free" not in catalog
    assert "meta/muse-ember-1.1:free" not in catalog


def test_is_configured_checks_provider_key(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not is_configured("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert is_configured("openai")
    assert not is_configured("unknown")


def test_environment_overrides_catalog_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://proxy.example/v1")
    resolved = resolve_provider_config("openai")
    assert resolved is not None
    assert resolved["base_url"] == "https://proxy.example/v1"
    assert resolved["api_key_env"] == "OPENAI_API_KEY"
    assert resolved["base_url_source"] == "env"


def test_load_providers_never_returns_an_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leak")
    entry = load_providers()["openai"]
    assert entry["configured"] is True
    assert "api_key" not in entry
    assert "sk-must-not-leak" not in json.dumps(entry)


# ---------------------------------------------------------------------------
# Fusion des couches
# ---------------------------------------------------------------------------


def test_missing_field_keeps_the_catalog_value(providers_file: Path) -> None:
    providers_file.write_text(
        json.dumps({"providers": {"openai": {"base_url": "https://proxy/v1"}}}),
        encoding="utf-8",
    )
    entry = load_providers()["openai"]
    assert entry["base_url"] == "https://proxy/v1"
    assert entry["base_url_source"] == "user"
    # ce que la surcharge ne mentionne pas vient toujours du catalogue
    assert entry["label"] == PROVIDERS["openai"]["label"]
    assert entry["api_key_env"] == "OPENAI_API_KEY"
    assert [model["id"] for model in entry["models"]] == [
        model["id"] for model in PROVIDERS["openai"]["models"]
    ]


def test_a_null_value_is_not_an_override(providers_file: Path) -> None:
    providers_file.write_text(
        json.dumps({"providers": {"openai": {"base_url": None, "label": None}}}),
        encoding="utf-8",
    )
    entry = load_providers()["openai"]
    assert entry["base_url"] == PROVIDERS["openai"]["base_url"]
    assert entry["label"] == PROVIDERS["openai"]["label"]
    assert entry["base_url_source"] == "catalog"


def test_user_models_complete_the_catalog(providers_file: Path) -> None:
    providers_file.write_text(
        json.dumps(
            {
                "providers": {
                    "openai": {
                        "models": [
                            {"id": "gpt-luna", "context_window": 128000},
                            "gpt-luna-mini",
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    models = {model["id"]: model for model in load_providers()["openai"]["models"]}
    assert models["gpt-luna"]["context_window"] == 128000
    assert "gpt-luna-mini" in models


def test_added_provider_appears_in_the_catalog(providers_file: Path) -> None:
    providers_file.write_text(
        json.dumps(
            {
                "providers": {
                    "mon-proxy": {
                        "label": "Mon proxy",
                        "base_url": "https://proxy.example/v1",
                        "api_key_env": "MON_PROXY_API_KEY",
                        "models": ["qwen4:8b"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    entry = load_providers()["mon-proxy"]
    assert entry["label"] == "Mon proxy"
    assert entry["base_url"] == "https://proxy.example/v1"
    assert entry["configured"] is False
    assert [model["id"] for model in entry["models"]] == ["qwen4:8b"]


def test_missing_or_corrupt_file_falls_back_to_the_catalog(
    providers_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # fichier absent : celui du fixture, qui n'existe pas encore
    assert load_overrides() == {}
    assert set(load_providers()) == set(PROVIDERS)

    providers_file.write_text("{ pas du json", encoding="utf-8")
    with caplog.at_level("WARNING", logger="brained_search.llm_providers"):
        assert load_overrides() == {}
        assert set(load_providers()) == set(PROVIDERS)
    assert any("providers.json invalide" in record.message for record in caplog.records)

    providers_file.write_text(json.dumps({"providers": ["openai"]}), encoding="utf-8")
    with caplog.at_level("WARNING", logger="brained_search.llm_providers"):
        assert load_overrides() == {}
    assert any("doit être un objet" in record.message for record in caplog.records)


# ---------------------------------------------------------------------------
# Fichier de surcharges
# ---------------------------------------------------------------------------


def test_save_overrides_never_writes_a_secret(providers_file: Path) -> None:
    save_overrides(
        {
            "openai": {
                "base_url": "https://proxy/v1",
                "api_key": "sk-secret",
                "API_KEY": "sk-secret",
                "token": "sk-secret",
            }
        }
    )
    text = providers_file.read_text(encoding="utf-8")
    assert "sk-secret" not in text
    assert "api_key" not in text.lower().replace("api_key_env", "")
    assert json.loads(text)["providers"]["openai"] == {"base_url": "https://proxy/v1"}


def test_update_and_reset_provider(providers_file: Path) -> None:
    update_provider("openai", {"base_url": "https://proxy/v1"})
    assert load_providers()["openai"]["base_url"] == "https://proxy/v1"
    update_provider("openai", {"base_url": "https://proxy/v2"})
    assert load_providers()["openai"]["base_url"] == "https://proxy/v2"
    assert providers_file.exists()

    reset_provider("openai")
    assert load_providers()["openai"]["base_url"] == PROVIDERS["openai"]["base_url"]


def test_add_provider_persists_only_the_env_name(providers_file: Path) -> None:
    add_provider(
        "Mon-Proxy",
        label="Mon proxy",
        base_url="https://proxy.example/v1",
        api_key_env="MON_PROXY_API_KEY",
        models="qwen4:8b, mistral-small-latest",
    )
    written = json.loads(providers_file.read_text(encoding="utf-8"))
    assert set(written["providers"]) == {"mon-proxy"}
    assert written["providers"]["mon-proxy"]["api_key_env"] == "MON_PROXY_API_KEY"
    assert [model["id"] for model in load_providers()["mon-proxy"]["models"]] == [
        "qwen4:8b",
        "mistral-small-latest",
    ]


def test_add_provider_rejects_invalid_input(providers_file: Path) -> None:
    with pytest.raises(ValueError):
        add_provider(
            "Pas Valide",
            label="x",
            base_url="https://proxy.example/v1",
            api_key_env="X_API_KEY",
        )
    with pytest.raises(ValueError):  # fournisseur du catalogue
        add_provider(
            "openai",
            label="x",
            base_url="https://proxy.example/v1",
            api_key_env="X_API_KEY",
        )
    with pytest.raises(ValueError):  # URL non http(s)
        add_provider(
            "proxy",
            label="x",
            base_url="ftp://proxy.example",
            api_key_env="X_API_KEY",
        )
    with pytest.raises(ValueError):  # nom de variable impossible
        add_provider(
            "proxy",
            label="x",
            base_url="https://proxy.example/v1",
            api_key_env="x-api-key",
        )
    assert not providers_file.exists()


def test_providers_path_can_be_overridden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit = tmp_path / "nested" / "providers.json"
    monkeypatch.setenv("BRAINED_PROVIDERS_CONFIG", str(explicit))
    assert providers_path() == explicit
    update_provider("openai", {"base_url": "https://proxy/v1"})
    assert explicit.exists()


# ---------------------------------------------------------------------------
# Test de connexion
# ---------------------------------------------------------------------------


class _ModelsHandler(BaseHTTPRequestHandler):
    """Faux ``GET /v1/models`` : code et corps réglables par le test."""

    status = 200
    body = b'{"data": [{"id": "m1"}, {"id": "m2"}]}'
    requests: list[tuple[str, dict[str, str]]] = []

    def do_GET(self) -> None:  # noqa: N802 - nom imposé par http.server
        type(self).requests.append((self.path, dict(self.headers)))
        self.send_response(self.status)
        if self.status in (301, 302, 307, 308):
            self.send_header("Location", "/ailleurs")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args: Any) -> None:
        """Silence : les tests ne veulent pas la trace HTTP sur stderr."""


class _SlowHandler(BaseHTTPRequestHandler):
    """Accepte puis ne répond jamais assez vite : cas « délai dépassé »."""

    def do_GET(self) -> None:  # noqa: N802 - nom imposé par http.server
        time.sleep(1.0)

    def log_message(self, *args: Any) -> None:
        """Silence."""


def _serve(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    """Démarre un serveur local et rend son URL de base ``…/v1``."""
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def models_server() -> Iterator[str]:
    yield from _serve(_ModelsHandler)


@pytest.fixture
def slow_server() -> Iterator[str]:
    yield from _serve(_SlowHandler)


def _configure_proxy(monkeypatch: pytest.MonkeyPatch, base_url: str) -> None:
    """Un fournisseur local qui tient le rôle d'un vrai fournisseur."""
    monkeypatch.setattr(
        "brained_search.llm_providers.PROVIDERS",
        {
            **PROVIDERS,
            "proxy": {
                "label": "Proxy",
                "api": "openai",
                "base_url": base_url,
                "api_key_env": "PROXY_API_KEY",
                "default_chat_model_env": None,
                "models": [],
            },
        },
    )


def test_connection_without_key_names_the_variable() -> None:
    result = run_connection_test("openai")
    assert result.ok is False
    assert result.retryable is False
    assert "OPENAI_API_KEY" in result.message


def test_connection_success_counts_models(
    models_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_proxy(monkeypatch, models_server)
    monkeypatch.setenv("PROXY_API_KEY", "sk-test")
    _ModelsHandler.status = 200
    _ModelsHandler.requests = []
    result = run_connection_test("proxy")
    assert result.ok is True
    assert result.status == 200
    assert result.models == 2
    # la clé part en en-tête, jamais dans l'URL ni dans le message
    path, headers = _ModelsHandler.requests[0]
    assert path == "/v1/models"
    assert headers.get("Authorization") == "Bearer sk-test"
    assert "sk-test" not in result.message


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(401, False), (403, False), (429, True), (500, True), (503, True)],
)
def test_connection_classifies_errors(
    status: int, retryable: bool, models_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_proxy(monkeypatch, models_server)
    monkeypatch.setenv("PROXY_API_KEY", "sk-test")
    _ModelsHandler.status = status
    result = run_connection_test("proxy")
    assert result.ok is False
    assert result.status == status
    assert result.retryable is retryable
    assert f"HTTP {status}" in result.message
    assert "sk-test" not in result.message


def test_connection_does_not_follow_redirects(
    models_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_proxy(monkeypatch, models_server)
    monkeypatch.setenv("PROXY_API_KEY", "sk-test")
    _ModelsHandler.status = 302
    _ModelsHandler.requests = []
    result = run_connection_test("proxy")
    assert result.ok is False
    assert result.status == 302
    # un seul appel : l'en-tête d'authentification n'est pas rejoué ailleurs
    assert len(_ModelsHandler.requests) == 1


def test_connection_timeout_is_retryable(
    slow_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_proxy(monkeypatch, slow_server)
    monkeypatch.setenv("PROXY_API_KEY", "sk-test")
    result = run_connection_test("proxy", timeout_s=0.2)
    assert result.ok is False
    assert result.retryable is True
    assert "timeout exceeded" in result.message


# ---------------------------------------------------------------------------
# Non-régression : les replis du serveur MCP
# ---------------------------------------------------------------------------

#: Les deux tables que ``mcp_server`` portait avant le catalogue. Elles sont
#: recopiées ici : c'est la référence « avant » du test de non-régression.
_HISTORICAL_ENDPOINTS = {
    "openrouter": ("OPENROUTER_API_BASE", "OPENROUTER_API_KEY"),
    "llmgateway": ("LLMGATEWAY_API_BASE", "LLMGATEWAY_API_KEY"),
    "ollama": ("OLLAMA_API_BASE", "OLLAMA_API_KEY"),
    "openai": ("OPENAI_API_BASE", "OPENAI_API_KEY"),
}
_HISTORICAL_DEFAULT_BASE = {
    "openrouter": "https://openrouter.ai/api/v1",
    "llmgateway": "https://api.llmgateway.io/v1",
    "ollama": "https://ollama.com/v1",
    "openai": "https://api.openai.com/v1",
}


def test_catalog_matches_the_historical_mcp_tables() -> None:
    assert FALLBACK_PROVIDERS == tuple(_HISTORICAL_ENDPOINTS)
    assert mcp_server.FALLBACK_PROVIDERS == FALLBACK_PROVIDERS
    for provider, (base_env, key_env) in _HISTORICAL_ENDPOINTS.items():
        resolved = resolve_provider_config(provider)
        assert resolved is not None
        assert resolved["base_url"] == _HISTORICAL_DEFAULT_BASE[provider]
        assert resolved["base_url_env"] == base_env
        assert resolved["api_key_env"] == key_env


def test_mcp_fallback_reads_the_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    # sans clé : aucun repli, comme avant
    assert mcp_server._provider_llm("openrouter", "baidu/ernie-5.5:free") is None
    # fournisseur hors de la liste acceptée (anthropic n'est pas OpenAI-compatible)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert mcp_server._provider_llm("anthropic", "claude-sonnet-5.5") is None
    # avec clé : un callable est construit, et l'URL de base vient du catalogue
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    client = mcp_server._provider_llm("openrouter", "baidu/ernie-5.5:free")
    assert callable(client)
    # une surcharge utilisateur s'applique aussi au serveur MCP
    monkeypatch.setenv("OPENROUTER_API_BASE", "https://proxy.example/v1")
    assert callable(mcp_server._provider_llm("openrouter", "baidu/ernie-5.5:free"))
