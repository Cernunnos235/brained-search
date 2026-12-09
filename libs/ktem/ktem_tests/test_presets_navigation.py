"""Tests des presets nommés de l'onglet « Unified search ».

« Sauvegarder » écrit les réglages courants dans ``saves/unified_search/``
(côté serveur), « Exporter à ce chemin » garde le téléchargement navigateur, et
**Précédent / Suivant** parcourent les presets enregistrés en remplissant le
formulaire. Ce qui doit être vrai partout : la liste vient du disque à chaque
clic, la navigation s'arrête aux bornes sans boucler, un preset corrompu est
signalé sans casser la navigation, et un secret masqué n'est jamais réécrit
dans le formulaire.
"""

from __future__ import annotations

import json
import types
from types import SimpleNamespace

import gradio as gr
import pytest
from ktem.pages.brained_search import (
    PRESETS_KIND,
    SAVE_FIELD_COMPONENTS,
    BrainedSearchPage,
)
from ktem.saves import MASK

_METHODS = (
    "_form_update_count",
    "_next_preset",
    "_preset_indicator",
    "_preset_names",
    "_preset_view",
    "_previous_preset",
    "_refresh_presets",
    "_save_settings_file",
    "_save_settings_preset",
    "_select_preset",
    "_settings_payload",
    "_settings_updates",
    "_step_preset",
)


def _page() -> SimpleNamespace:
    """Page minimale : les callbacks testés, liés à un objet nu."""
    page = SimpleNamespace(_app=SimpleNamespace(user_id="default"))
    for name in _METHODS:
        setattr(page, name, types.MethodType(getattr(BrainedSearchPage, name), page))
    return page


def _form_values(**overrides) -> list:
    """Valeurs du formulaire dans l'ordre de ``SAVE_FIELD_COMPONENTS``."""
    values: dict = {name: "" for name in SAVE_FIELD_COMPONENTS}
    values.update(
        {
            "brief": "Un brief suffisamment long pour la sauvegarde.",
            "keyword_sets": "test\nrecherche",
            "sources": ["rag", "web"],
            "profile": "deep_brained_search",
            "deadline": 90.0,
            "max_urls": 12,
            "output": "synthesis",
            "decodo_api_key": "sk-secret",
        }
    )
    values.update(overrides)
    return [values[name] for name in SAVE_FIELD_COMPONENTS]


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path / "app_data"))
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    yield tmp_path / "saves"


def _save(page, name, overwrite=False, **overrides):
    return BrainedSearchPage._save_settings_preset(
        page, "default", name, overwrite, *_form_values(**overrides)
    )


def test_save_writes_a_preset_server_side_and_masks_secrets(isolated_dirs):
    page = _page()

    message, dropdown, indicator = _save(page, "recherche_juridique")

    path = isolated_dirs / PRESETS_KIND / "recherche_juridique.json"
    assert path.is_file(), "le preset est écrit côté serveur, pas seulement téléchargé"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["kind"] == PRESETS_KIND
    assert payload["payload"]["settings"]["deadline"] == 90.0
    assert payload["payload"]["settings"]["decodo_api_key"] == MASK
    assert "sk-secret" not in path.read_text(encoding="utf-8")
    assert "recherche_juridique" in message
    assert dropdown["choices"] == ["recherche_juridique"]
    assert indicator == "1/1 – recherche_juridique"


def test_save_needs_confirmation_before_overwriting_a_preset(isolated_dirs):
    page = _page()
    _save(page, "preset")
    message, dropdown, _ = _save(page, "preset", deadline=30.0)

    assert "existe déjà" in message
    assert dropdown == gr.update(), "la liste ne bouge pas"
    stored = json.loads(
        (isolated_dirs / PRESETS_KIND / "preset.json").read_text(encoding="utf-8")
    )
    assert stored["payload"]["settings"]["deadline"] == 90.0, "rien n'est écrasé"

    _save(_page(), "preset", overwrite=True, deadline=30.0)
    stored = json.loads(
        (isolated_dirs / PRESETS_KIND / "preset.json").read_text(encoding="utf-8")
    )
    assert stored["payload"]["settings"]["deadline"] == 30.0


def test_next_and_previous_walk_the_sorted_presets(isolated_dirs):
    page = _page()
    _save(page, "premier")
    _save(page, "second")

    # premier = plus récent (tri par date décroissante)
    message, indicator, index, *updates = BrainedSearchPage._previous_preset(page, -1)
    assert indicator == "1/2 – second"
    assert index == 0
    assert len(updates) == len(SAVE_FIELD_COMPONENTS)

    message, indicator, index, *_ = BrainedSearchPage._next_preset(page, 0)
    assert indicator == "2/2 – premier"
    assert index == 1
    by_name = dict(zip(SAVE_FIELD_COMPONENTS, updates))
    assert by_name["profile"]["value"] == "deep_brained_search"


def test_navigation_stops_at_both_ends_without_wrapping(isolated_dirs):
    page = _page()
    _save(page, "premier")
    _save(page, "second")

    message, indicator, index, *updates = BrainedSearchPage._previous_preset(page, 0)
    assert "Début de la liste" in message
    assert (indicator, index) == ("1/2 – second", 0)
    assert all(
        update == gr.update() for update in updates
    ), "le formulaire n'est pas touché"

    message, indicator, index, *updates = BrainedSearchPage._next_preset(page, 1)
    assert "Fin de la liste" in message
    assert (indicator, index) == ("2/2 – premier", 1)
    assert all(update == gr.update() for update in updates)


def test_an_empty_folder_disables_navigation_cleanly(isolated_dirs):
    page = _page()

    message, indicator, index, *updates = BrainedSearchPage._next_preset(page, -1)

    assert "Aucun preset" in message
    assert (indicator, index) == ("0/0 — aucun preset", -1)
    assert all(update == gr.update() for update in updates)
    assert BrainedSearchPage._refresh_presets(page, -1)[1] == "0/0 — aucun preset"


def test_a_corrupted_preset_is_reported_without_breaking_navigation(isolated_dirs):
    page = _page()
    _save(page, "bon")
    directory = isolated_dirs / PRESETS_KIND
    (directory / "casse.json").write_text("{ pas du json", encoding="utf-8")

    names = BrainedSearchPage._preset_names(page)
    assert names == ["bon"], "un fichier corrompu n'entre pas dans la navigation"

    message, indicator, index, *_ = BrainedSearchPage._select_preset(page, "casse")
    assert index == 0, "l'index retombe sur un preset valide"
    assert indicator == "1/1 – bon"
    assert message


def test_selecting_a_preset_fills_the_form_and_skips_masked_secrets(isolated_dirs):
    page = _page()
    _save(page, "preset", deadline=42.0, max_urls=7)

    message, indicator, index, *updates = BrainedSearchPage._select_preset(
        page, "preset"
    )

    by_name = dict(zip(SAVE_FIELD_COMPONENTS, updates))
    assert by_name["deadline"]["value"] == 42.0
    assert by_name["max_urls"]["value"] == 7
    assert "value" not in by_name["decodo_api_key"], "la clé masquée n'est pas réécrite"
    assert "1/1 – preset" == indicator
    assert index == 0
    assert "chargé" in message


def test_refresh_relists_the_folder_and_keeps_the_selection(isolated_dirs):
    page = _page()
    _save(page, "premier")
    _save(page, "second")

    dropdown, indicator, index = BrainedSearchPage._refresh_presets(page, 1)

    assert dropdown["choices"] == ["second", "premier"]
    assert dropdown["value"] == "premier"
    assert (indicator, index) == ("2/2 – premier", 1)

    # un preset ajouté à la main apparaît au rafraîchissement
    (isolated_dirs / PRESETS_KIND / "ajoute.json").write_text(
        json.dumps({"kind": PRESETS_KIND, "payload": {"settings": {"deadline": 5.0}}}),
        encoding="utf-8",
    )
    dropdown, *_ = BrainedSearchPage._refresh_presets(page, 0)
    assert "ajoute" in dropdown["choices"]


def test_export_keeps_the_file_download_path(isolated_dirs):
    """« Exporter » écrit au chemin demandé et rend le fichier téléchargeable."""
    page = _page()
    target = isolated_dirs / "export.json"

    message, downloadable = BrainedSearchPage._save_settings_file(
        page, "default", str(target), *_form_values()
    )

    assert target.is_file()
    assert downloadable == str(target)
    assert json.loads(target.read_text(encoding="utf-8"))["part"] == "Unified search"
