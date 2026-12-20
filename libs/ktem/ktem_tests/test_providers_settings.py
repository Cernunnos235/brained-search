"""La section « Fournisseurs » (sous-onglet de Settings) se construit sans clé.

Trois choses sont vérifiées ici, qu'aucun test de logique ne peut voir : les
composants Gradio acceptent les arguments utilisés (la version installée fait
foi), l'écran n'affiche **jamais** de clé d'API — seulement le nom de la
variable, l'état « configuré / pas de clé » et le fichier de surcharges — et le
tableau des modèles s'enregistre (contexte « token in » et vision).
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
    _models_grid,
    _provider_card,
    _run_connection_test,
    _save_base_url,
    _save_models,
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


def test_a_provider_card_builds() -> None:
    """La carte elle-même : un argument refusé par cette version de Gradio se voit ici.

    ``build_providers_section`` place les cartes dans un ``gr.render`` : leur
    construction n'a lieu qu'au rendu, pas à la compilation. Sans ce test, un
    argument invalide (``info=`` sur ``gr.Dataframe``, par exemple) ne casse
    qu'à l'exécution — écran vide, seuls le chapô et le formulaire d'ajout
    restant visibles.
    """
    entry = load_providers()["openai"]
    with gr.Blocks(analytics_enabled=False):
        _provider_card("openai", entry)


def test_the_models_table_is_fixed_column_and_targetable() -> None:
    """Trois colonnes imposées, donc aucun bouton « New column » ; un ``elem_id``
    par fournisseur, cible du renommage « New row » → « Add model » (main.js).
    """
    entry = load_providers()["openai"]
    with gr.Blocks(analytics_enabled=False) as demo:
        _provider_card("openai", entry)
    dataframe = next(
        block for block in demo.blocks.values() if type(block).__name__ == "Dataframe"
    )
    config = dataframe.get_config()

    assert config["elem_id"] == "provider-models-openai"
    assert config["label"] == "Models (editable)"
    # Gradio 4.39 ne rend le bouton « New column » que pour un col_count
    # dynamique : « fixed » le supprime à la source (pas de CSS à maintenir)
    assert config["col_count"] == (len(MODEL_HEADERS), "fixed")
    # le bouton d'ajout de ligne, lui, reste (renommé côté navigateur)
    assert config["row_count"][1] == "dynamic"


def test_badges_never_show_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-not-displayable")
    entry = load_providers()["openrouter"]
    badge = _badge(entry)
    assert "configured" in badge
    assert "sk-not-displayable" not in badge
    # le nom de la variable, lui, est affiché — dans une colonne en lecture seule
    assert entry["api_key_env"] == "OPENROUTER_API_KEY"

    entry = {**entry, "configured": False}
    assert "no key" in _badge(entry)
    assert "sk-not-displayable" not in _badge(entry)


def test_models_grid_leaves_unknown_values_empty() -> None:
    grid = _models_grid(
        [
            {"id": "m1", "context_window": 128000, "vision": True},
            {"id": "m2"},
        ]
    )
    assert grid == [["m1", 128000, True], ["m2", None, None]]
    assert MODEL_HEADERS[1].startswith("Context") and MODEL_HEADERS[2] == "Vision"


def test_saving_models_persists_context_and_vision(no_keys: Path) -> None:
    message = _save_models(
        "openai",
        [
            ["gpt-luna", 200000, "oui"],
            ["", None, None],  # ligne vide : ignorée
            ["gpt-luna-mini", "32 000", "non"],
        ],
    )
    assert message.startswith("✅"), message
    written = json.loads(no_keys.read_text(encoding="utf-8"))["providers"]["openai"]
    assert written["models"] == [
        {"id": "gpt-luna", "context_window": 200000, "vision": True},
        {"id": "gpt-luna-mini", "context_window": 32000, "vision": False},
    ]
    # la fusion garde le catalogue : gpt-luna est complété, pas dupliqué
    merged = load_providers()["openai"]["models"]
    assert [model["id"] for model in merged] == ["gpt-luna", "gpt-luna-mini"]
    assert merged[0]["context_window"] == 200000
    assert "sk-" not in no_keys.read_text(encoding="utf-8")


def test_saving_models_syncs_the_pool(no_keys: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un enregistrement alimente le pool ktem sans redémarrage."""
    calls: list[bool] = []

    def fake_sync(*args, **kwargs):
        calls.append(True)
        return {"added": ["acme/one:free"], "removed": [], "kept": 0, "skipped": []}

    monkeypatch.setattr(
        "ktem.pages.providers_settings.sync_provider_models", fake_sync
    )

    message = _save_models("openai", [["gpt-luna", 200000, None]])

    assert calls == [True]
    assert message.startswith("✅")
    assert "1 added to the model pool" in message


def test_saving_models_refuses_an_unreadable_cell(no_keys: Path) -> None:
    for rows in ([["gpt-luna", "beaucoup", None]], [["gpt-luna", -1, None]]):
        message = _save_models("openai", rows)
        assert message.startswith("❌"), message
    assert not no_keys.exists()


def test_saving_an_empty_grid_clears_the_override(no_keys: Path) -> None:
    _save_models("openai", [["gpt-luna", 100, None]])
    assert no_keys.exists()
    message = _save_models("openai", [])
    assert message.startswith("✅")
    # plus de surcharge de modèles : le catalogue reprend tel quel
    assert load_providers()["openai"]["models"][0]["context_window"] is None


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
    assert _save_models("openai", [["gpt-luna", 1, None]]).startswith("❌")

    monkeypatch.setattr("ktem.pages.providers_settings.test_connection", boom)
    assert _run_connection_test("openai").startswith("❌")


def test_search_api_keys_reach_the_search_page() -> None:
    """Les 7 clés vivent dans Settings mais restent des attributs de la page.

    « Unified search » les lit sous les mêmes noms qu'avant (lancement,
    réglages enregistrés, rechargement des défauts) : ce rattachement est fait
    dans ``on_register_events``, donc après la construction de Settings.
    """
    from ktem.pages.brained_search import BrainedSearchPage
    from ktem.pages.search_api_settings import SEARCH_API_KEY_NAMES

    sentinel = {name: object() for name in SEARCH_API_KEY_NAMES}

    class FakeSettings:
        search_api_keys = sentinel

    class FakeApp:
        settings_page = FakeSettings()

    page = BrainedSearchPage.__new__(BrainedSearchPage)
    page._app = FakeApp()
    page._attach_search_api_keys()
    for name in SEARCH_API_KEY_NAMES:
        assert getattr(page, name) is sentinel[name]


def test_search_api_keys_report_a_missing_field() -> None:
    from ktem.pages.brained_search import BrainedSearchPage

    class FakeApp:
        settings_page = None

    page = BrainedSearchPage.__new__(BrainedSearchPage)
    page._app = FakeApp()
    with pytest.raises(RuntimeError):
        page._attach_search_api_keys()


def test_connection_test_without_key_is_a_message() -> None:
    message = _run_connection_test("openrouter")
    assert message.startswith("❌")
    assert "OPENROUTER_API_KEY" in message
