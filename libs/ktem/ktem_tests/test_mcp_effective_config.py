"""Tests de l'outil MCP ``effective_config`` (Point 2.10).

L'outil expose la configuration **effective** des réglages de recherche sur
l'endpoint MCP : mêmes sections que l'outil local de l'agent d'optimisation
(``optimizer_kit.effective_config``), calculées depuis les seuls modules de
``brained_search`` (+ ``KH_APP_DATA_DIR/profiles.json`` pour les surcharges).

Ce qui est verrouillé ici : aucune valeur secrète ne sort (une clé posée dans
l'environnement n'apparaît jamais, seul ``configured`` le dit), chaque section
a un contrat de clés stable, une section inconnue renvoie une erreur avec la
liste des sections admises, le JSON rendu est **toujours valide et borné**, et
l'outil est annoté lecture seule (pas d'auto-approbation d'un client MCP).

Côté boîte à outils du Chat : un outil local de même nom qu'une spéc MCP
remplace la spéc (doublon supprimé, le local gagne à l'appel), et sans outil
local la surface reste exactement celle de l'endpoint.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from brained_search.config import BrainedSearchConfig
from brained_search.mcp_local import ToolSpec
from brained_search.mcp_server import (
    EFFECTIVE_CONFIG_MAX_LIST,
    EFFECTIVE_CONFIG_MAX_STRING,
    EFFECTIVE_CONFIG_SECTIONS,
    create_server,
)
from ktem.brained_search_tools import ChatToolbox, LocalTool
from ktem.pages import resources

#: Sections → clés racines attendues dans la réponse.
SECTION_KEYS = {
    "": {
        "settings_fingerprint",
        "profiles_file",
        "profiles",
        "code_only",
        "overrides_applied",
        "request_options",
        "runtime",
        "deployment",
        "providers",
        "quota_mode",
        "authority_mode",
        "authority_country",
        "notes",
    },
    "profiles": {"profiles_file", "profiles", "overrides_applied"},
    "request": {"request_options"},
    "providers": {"providers"},
    "runtime": {"runtime"},
    "code_only": {"code_only"},
    "deployment": {"deployment"},
}

_SECRET_ENV = {
    "SERPAPI_API_KEY": "sk-TOP-SECRET-123",
    "DECODO_API_KEY": "decodo-SECRET-456",
    "REEFAPI_API_KEY": "reefapi-SECRET-789",
    "BRIGHTDATA_API_KEY": "brightdata-SECRET-000",
    "KEENABLE_API_KEY": "keenable-SECRET-111",
    "JINA_API_KEY": "jina-SECRET-222",
    "LANGSEARCH_API_KEY": "langsearch-SECRET-333",
    "ANYSEARCH_API_KEY": "anysearch-SECRET-444",
}


class _FakeOrchestrator:
    """Orchestrateur minimal pour ``create_server`` (aucun réseau)."""

    def __init__(self) -> None:
        self.config = BrainedSearchConfig()
        self.last_passages: dict = {}

    async def research(self, request):
        return None

    async def research_raw(self, request):
        return None


def _server():
    return create_server(_FakeOrchestrator())


def _call(server, arguments: dict) -> dict:
    text = asyncio.run(server.call_tool("effective_config", arguments))[0].text
    return json.loads(text)


def _leaves(value) -> list:
    """Toutes les valeurs feuilles d'un sous-arbre JSON."""
    if isinstance(value, dict):
        out: list = []
        for item in value.values():
            out.extend(_leaves(item))
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(_leaves(item))
        return out
    return [value]


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    """Données de l'app isolées (pas de ``profiles.json``) et clés nettoyées."""
    monkeypatch.setenv("KH_APP_DATA_DIR", str(tmp_path))
    for name in _SECRET_ENV:
        monkeypatch.delenv(name, raising=False)


def test_no_secret_value_escapes_with_a_secret_looking_config(tmp_path, monkeypatch):
    """Une clé posée dans l'environnement n'apparaît jamais, seul
    ``configured`` le dit — la valeur exacte ne fuit ni dans les valeurs ni
    dans les chaînes tronquées."""
    for name, secret in _SECRET_ENV.items():
        monkeypatch.setenv(name, secret)
    monkeypatch.setenv("KH_APP_DATA_DIR", str(tmp_path))

    payload = _call(_server(), {"section": ""})

    assert any(not item["configured"] for item in payload["providers"])
    text = json.dumps(payload, ensure_ascii=False)
    for secret in _SECRET_ENV.values():
        assert secret not in text, f"secret fuit : {secret}"
    # les noms de champs secrets restent décrits par leur état, jamais rendus
    serpapi = next(item for item in payload["providers"] if item["name"] == "serpapi")
    assert serpapi["configured"] is True
    assert serpapi["name"] == "serpapi"


def test_each_section_and_the_whole_document_have_their_contract():
    server = _server()
    for section, expected in SECTION_KEYS.items():
        payload = _call(server, {"section": section})
        assert set(payload) == expected, f"section {section!r}"
        # JSON valide et borné : le texte complet se parse sans troncature
        text = json.dumps(payload, ensure_ascii=False)
        assert json.loads(text) == payload


def test_profiles_section_reflects_every_code_profile():
    payload = _call(_server(), {"section": "profiles"})
    assert set(payload["profiles"]) == {"fast", "balanced", "extended"}
    for profile, entry in payload["profiles"].items():
        assert entry["tool"]
        assert set(entry["values"]["deadline_s"]) == {
            "value",
            "source",
            "editable",
            "bounds",
        }
        assert entry["values"]["deadline_s"]["source"] in ("profil", "surcharge")
        assert set(entry["code_only"]) <= {"stage_caps", "stage_share", "locks"}


def test_unknown_section_returns_error_and_the_section_list():
    payload = _call(_server(), {"section": "inconnue"})
    assert payload["error"].startswith("unknown section")
    assert payload["sections"] == list(EFFECTIVE_CONFIG_SECTIONS)


def test_output_is_bounded_even_with_a_hostile_override(tmp_path, monkeypatch):
    """Une surcharge énorme (pending non appliqué) reste plafonnée dans la
    structure, et le JSON complet reste parseable — jamais coupé à la chaîne."""
    monkeypatch.setenv("KH_APP_DATA_DIR", str(tmp_path))
    (tmp_path / "profiles.json").write_text(
        json.dumps(
            {
                "default": "brained_search",
                "profiles": {
                    "brained_search": {"max_urls": "x" * 5_000},
                },
            }
        ),
        encoding="utf-8",
    )

    payload = _call(_server(), {"section": "profiles"})
    pending = payload["profiles"]["balanced"]["values"]["max_urls"]["pending"]
    assert isinstance(pending, str)
    assert len(pending) <= EFFECTIVE_CONFIG_MAX_STRING
    assert pending.endswith("…")

    whole = _call(_server(), {"section": ""})
    assert len(json.dumps(whole, ensure_ascii=False)) < 200_000
    for leaf in _leaves(whole):
        if isinstance(leaf, str):
            assert len(leaf) <= EFFECTIVE_CONFIG_MAX_STRING
    assert (
        EFFECTIVE_CONFIG_MAX_LIST >= 71
    ), "le catalogue de requêtes ne doit pas être cut off"


def test_read_only_annotation():
    tools = {tool.name: tool for tool in asyncio.run(_server().list_tools())}
    annotations = tools["effective_config"].annotations
    assert annotations is not None
    assert annotations.readOnlyHint is True
    assert annotations.destructiveHint is False
    assert annotations.idempotentHint is True


# ---------------------------------------------------------------- ChatToolbox


def _specs() -> tuple[ToolSpec, ...]:
    return (
        ToolSpec(
            name="fast_search",
            description="Quick search.",
            parameters={"type": "object", "properties": {}},
        ),
        ToolSpec(
            name="effective_config",
            description="Endpoint config.",
            parameters={"type": "object", "properties": {}},
        ),
    )


def test_toolbox_dedups_a_local_tool_of_the_same_name():
    called = []

    def local_handler(arguments: dict) -> str:
        called.append(dict(arguments))
        return "LOCAL-RESULT"

    local = LocalTool(
        spec=ToolSpec(
            name="effective_config",
            description="Local config (wins).",
            parameters={"type": "object", "properties": {}},
        ),
        handler=local_handler,
    )
    toolbox = ChatToolbox(server=object(), specs=_specs(), local=(local,))

    names = toolbox.names
    assert names.count("effective_config") == 1, "doublon de schéma exposé"
    assert names == ("fast_search", "effective_config")
    assert toolbox.all_specs[1] is local.spec
    # le local prime sur l'appel comme sur le schéma
    result = toolbox.call("effective_config", {"a": 1})
    assert result.text == "LOCAL-RESULT"
    assert called == [{"a": 1}]


def test_toolbox_without_local_is_unchanged():
    specs = _specs()
    toolbox = ChatToolbox(server=object(), specs=specs)
    assert toolbox.all_specs == specs
    assert toolbox.names == tuple(spec.name for spec in specs)
    openai = toolbox.openai_tools()
    assert [tool["function"]["name"] for tool in openai] == list(toolbox.names)


def test_gui_label_is_present_and_matches_the_tool():
    assert "effective_config" in resources.MCP_TOOL_LABELS
    label = resources.MCP_TOOL_LABELS["effective_config"]
    assert "never a key" in label or "configured" in label
