"""Tests des réglages du registre d'autorité dans l'onglet « Unified search ».

Deux réglages de l'accordéon « Limits, budget & web scraping » — « Official
sources (authority) » (``authority_mode``) et « Authority registry country »
(``authority_country``) — suivent le chemin des autres champs du formulaire :
sauvegarde et relecture du fichier de réglages, clé par clé, dans l'ordre de
``SAVE_FIELD_COMPONENTS``. Comme ``quota_mode``, ils valent pour **toute** la
recherche (requête → ``SearchOptions``), pas pour les limites d'un profil :
l'onglet les applique sans passer par ``profiles.json``.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
from brained_search.config import PROFILES
from ktem.pages.brained_search import SAVE_FIELD_COMPONENTS, BrainedSearchPage


class _Widget:
    """Composant Gradio minimal (seul ``.value`` est lu par les callbacks)."""

    def __init__(self, value):
        self.value = value


def _page_stub():
    import types

    page = SimpleNamespace(_app=SimpleNamespace(user_id="default"))
    for name in ("_settings_payload", "_settings_updates", "_form_update_count"):
        setattr(page, name, types.MethodType(getattr(BrainedSearchPage, name), page))
    return page


def _form_values(**overrides):
    """Valeurs du formulaire dans l'ordre de ``SAVE_FIELD_COMPONENTS``."""
    values: dict = {name: "" for name in SAVE_FIELD_COMPONENTS}
    values.update(
        {
            "brief": "Un brief suffisamment long pour la sauvegarde.",
            "keyword_sets": "test\nrecherche",
            "sources": ["rag", "web"],
            "profile": "brained_search",
            "authority_mode": "weighted",
            "authority_country": "fr",
        }
    )
    values.update(overrides)
    return [values[name] for name in SAVE_FIELD_COMPONENTS]


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))


#: Instantané pris à l'import : chaque test repart des valeurs du code.
_ORIGINAL_PROFILES = {
    name: copy.deepcopy(dict(entry)) for name, entry in PROFILES.items()
}


@pytest.fixture(autouse=True)
def restore_profiles():
    yield
    PROFILES.clear()
    PROFILES.update(copy.deepcopy(_ORIGINAL_PROFILES))


def test_both_components_are_saved_fields():
    assert "authority_mode" in SAVE_FIELD_COMPONENTS
    assert "authority_country" in SAVE_FIELD_COMPONENTS


def test_the_saved_payload_carries_both_settings(tmp_path):
    page = _page_stub()
    path = tmp_path / "saves" / "autorite.json"

    BrainedSearchPage._save_settings_file(page, "default", str(path), *_form_values())

    settings = json.loads(path.read_text(encoding="utf-8"))["data"]["settings"]
    assert settings["authority_mode"] == "weighted"
    assert settings["authority_country"] == "fr"


def test_loading_fills_both_components(tmp_path):
    page = _page_stub()
    path = tmp_path / "saves" / "autorite.json"
    BrainedSearchPage._save_settings_file(page, "default", str(path), *_form_values())

    result = BrainedSearchPage._load_settings_file(_page_stub(), str(path))

    by_name = dict(zip(SAVE_FIELD_COMPONENTS, result[1:]))
    assert by_name["authority_mode"]["value"] == "weighted"
    assert by_name["authority_country"]["value"] == "fr"


def test_a_missing_file_leaves_the_form_untouched(tmp_path):
    page = _page_stub()
    path = tmp_path / "saves" / "autorite.json"
    BrainedSearchPage._save_settings_file(page, "default", str(path), *_form_values())

    result = BrainedSearchPage._load_settings_file(
        _page_stub(), str(tmp_path / "saves" / "absent.json")
    )

    assert result[0].startswith("❌")
    assert len(result[1:]) == len(SAVE_FIELD_COMPONENTS)
