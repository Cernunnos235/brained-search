"""La section « Fournisseurs » de la page Réglages se construit sans clé.

Deux choses sont vérifiées ici, qu'aucun test de logique ne peut voir : les
composants Gradio acceptent les arguments utilisés (la version installée fait
foi) et l'écran n'affiche **jamais** de clé d'API — seulement le nom de la
variable, l'état « configuré / pas de clé » et le fichier de surcharges.
"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import pytest
from brained_search.llm_providers import PROVIDERS, load_providers
from ktem.pages.providers_settings import (
    MODEL_HEADERS,
    _badge,
    _models_table,
    _save_base_url,
    _run_connection_test,
    build_providers_section,
)

#: Variables que la machine de test porterait et qui fausseraient les badges.
_KEY_ENV_VARS = tuple(
    str(entry["api_key_env"]) for entry in PROVIDERS.values() if entry["api_key_env"]
)


@pytest.fixture(autouse=True)
def no_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Aucune clé, surcharges isolées : l'écran « pas de clé » de référence."""
    path = tmp_path / "providers.json"
    monkeypatch.setenv("BRAINED_PROVIDERS_CONFIG", str(path))
    for name in _KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return path


def test_the_section_builds_without_any_key() -> None:
    # même contexte que l'application : un sous-onglet de la page Settings
    with gr.Blocks(analytics_enabled=False):
        with gr.Tab("Provider settings"):
            build_providers_section()
    # le catalogue reste entier : un fournisseur sans clé n'en retire aucun
    entries = load_providers()
    assert len(entries) == len(PROVIDERS)
    assert not any(entry["configured"] for entry in entries.values())


def test_badges_never_show_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-not-displayable")
    entry = load_providers()["openrouter"]
    badge = _badge(entry)
    assert "configuré" in badge
    assert "sk-not-displayable" not in badge
    # le nom de la variable, lui, est affiché — dans une colonne en lecture seule
    assert entry["api_key_env"] == "OPENROUTER_API_KEY"

    entry = {**entry, "configured": False}
    assert "pas de clé" in _badge(entry)
    assert "sk-not-displayable" not in _badge(entry)


def test_models_table_shows_unknown_values_as_dashes() -> None:
    table = _models_table([{"id": "m1", "context_window": 128000, "vision": True}])
    header = "| " + " | ".join(MODEL_HEADERS) + " |"
    assert header in table
    assert "`m1`" in table
    assert "128 000" in table
    assert "oui" in table
    assert "—" in _models_table([{"id": "m2"}])


def test_saving_a_base_url_is_persisted(no_keys: Path) -> None:
    message = _save_base_url("openai", "https://proxy.example/v1")
    assert message.startswith("✅")
    saved = json.loads(no_keys.read_text(encoding="utf-8"))
    assert saved["providers"]["openai"]["base_url"] == "https://proxy.example/v1"
    assert "api_key" not in no_keys.read_text(encoding="utf-8")
    assert load_providers()["openai"]["base_url"] == "https://proxy.example/v1"


def test_env_base_url_wins_and_is_announced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://env.example/v1")
    message = _save_base_url("openai", "https://proxy.example/v1")
    assert "OPENAI_API_BASE" in message
    assert load_providers()["openai"]["base_url"] == "https://env.example/v1"


def test_a_failing_callback_still_returns_a_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Une exception ne remonte jamais dans l'interface."""

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boum")

    monkeypatch.setattr("ktem.pages.providers_settings.update_provider", boom)
    assert _save_base_url("openai", "https://proxy.example/v1").startswith("❌")

    monkeypatch.setattr("ktem.pages.providers_settings.test_connection", boom)
    assert _run_connection_test("openai").startswith("❌")


def test_connection_test_without_key_is_a_message() -> None:
    message = _run_connection_test("openrouter")
    assert message.startswith("❌")
    assert "OPENROUTER_API_KEY" in message
