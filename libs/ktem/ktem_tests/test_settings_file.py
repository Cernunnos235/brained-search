"""Tests du fichier de réglages de l'onglet « Unified search ».

Le workflow demandé : on règle le formulaire, on teste (une recherche), puis
- « Save to file » écrit les réglages (clés masquées) et les passages de la
  dernière recherche, au chemin affiché — absolu, ou relatif au dossier des
  sauvegardes ;
- « Load from file » remplit le formulaire depuis ce fichier (une clé
  masquée ou absente garde sa valeur) ;
- « Apply to the selected MCP tool » rend les limites courantes effectives
  pour l'outil sélectionné : l'endpoint MCP et les agents du chat les
  utilisent dès l'appel suivant.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
from brained_search.config import PROFILES

from ktem.pages.brained_search import (
    SAVE_FIELD_COMPONENTS,
    BrainedSearchPage,
)


def _page_stub():
    """Une « page » minimale dont les callbacks ont besoin (méthodes liées)."""
    import types

    page = SimpleNamespace(_app=SimpleNamespace(user_id="default"))
    page._settings_payload = types.MethodType(
        BrainedSearchPage._settings_payload, page
    )
    page._save_settings_file = types.MethodType(
        BrainedSearchPage._save_settings_file, page
    )
    return page


def _form_values(**overrides):
    """Valeurs du formulaire dans l'ordre de ``SAVE_FIELD_COMPONENTS``."""
    values = {name: "" for name in SAVE_FIELD_COMPONENTS}
    values.update(
        {
            "brief": "Un brief suffisamment long pour la sauvegarde.",
            "keyword_sets": "test\nrecherche",
            "sources": ["rag", "web"],
            "profile": "deep_brained_search",
            "deadline": 90.0,
            "max_urls": 12,
            "max_passages": 45,
            "max_tokens": 60000,
            "results_per_query": 25,
            "query_variants": 2,
            "rag_top_k": 20,
            "second_pass": True,
            "use_llm2": True,
            "output": "synthesis",
            "decodo_api_key": "sk-secret",
        }
    )
    values.update(overrides)
    return [values[name] for name in SAVE_FIELD_COMPONENTS]


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))


#: Instantané pris à l'import (avant tout test) : chaque test repart des
#: valeurs du code, et ses surcharges ne fuient pas dans les autres.
_ORIGINAL_PROFILES = {
    name: copy.deepcopy(dict(entry)) for name, entry in PROFILES.items()
}


@pytest.fixture(autouse=True)
def restore_profiles():
    yield
    PROFILES.clear()
    PROFILES.update(copy.deepcopy(_ORIGINAL_PROFILES))


def test_save_writes_settings_masked_and_passages(tmp_path):
    page = _page_stub()
    path = tmp_path / "saves" / "mes-reglages.json"

    message, downloadable = BrainedSearchPage._save_settings_file(
        page, "default", str(path), *_form_values()
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["part"] == "Unified search"
    settings = payload["data"]["settings"]
    assert settings["deadline"] == 90.0
    assert settings["max_urls"] == 12
    assert settings["decodo_api_key"] == "***", "la clé est masquée"
    # les passages de la dernière recherche : une liste, vide sans recherche
    assert payload["data"]["last_search_passages"] == []
    # le chemin revient en pièce jointe cliquable (téléchargement navigateur)
    assert downloadable == str(path)
    assert "mes-reglages.json" in message


def test_load_fills_the_form_and_skips_masked_values(tmp_path):
    page = _page_stub()
    path = tmp_path / "saves" / "mes-reglages.json"
    BrainedSearchPage._save_settings_file(page, "default", str(path), *_form_values())

    result = BrainedSearchPage._load_settings_file(_page_stub(), str(path))

    message, updates = result[0], result[1:]
    assert len(updates) == len(SAVE_FIELD_COMPONENTS)
    assert "Loaded" in message
    by_name = dict(zip(SAVE_FIELD_COMPONENTS, updates))
    assert by_name["deadline"]["value"] == 90.0
    assert by_name["max_urls"]["value"] == 12
    assert by_name["keyword_sets"]["value"] == "test\nrecherche"
    assert by_name["profile"]["value"] == "deep_brained_search"
    # une clé masquée ne recharge pas : le secret ne quitte pas la machine
    assert "value" not in by_name["decodo_api_key"]


def test_load_leaves_the_form_untouched_on_error(tmp_path):
    result = BrainedSearchPage._load_settings_file(
        _page_stub(), str(tmp_path / "saves" / "absent.json")
    )

    message, updates = result[0], result[1:]
    assert message.startswith("❌")
    assert all("value" not in update for update in updates)


def test_apply_makes_the_form_limits_effective_for_the_tool(tmp_path):
    result = BrainedSearchPage._apply_settings_to_tool(
        _page_stub(),
        "deep_brained_search",
        True,  # also set as the default tool
        90.0,  # deadline
        25,  # results_per_query
        12,  # max_urls
        20,  # rag_top_k
        45,  # max_passages
        60000,  # max_tokens
        7,  # max_passages_per_url
        2,  # query_variants
        True,  # use_llm2
        False,  # second_pass
        "synthesis",  # output
    )

    assert "deep_brained_search" in result
    saved = json.loads((tmp_path / "profiles.json").read_text(encoding="utf-8"))
    assert saved["default"] == "deep_brained_search"
    assert saved["profiles"]["deep_brained_search"]["deadline_s"] == 90.0
    assert saved["profiles"]["deep_brained_search"]["max_urls"] == 12
    assert saved["profiles"]["deep_brained_search"]["query_variants"] == 2
    assert saved["profiles"]["deep_brained_search"]["second_pass"] is False
    assert saved["profiles"]["deep_brained_search"]["synthesize"] is True
    # appliqué au moteur : le profil de l'outil est changé, les autres non
    assert PROFILES["extended"]["deadline_s"] == 90.0
    assert PROFILES["extended"]["second_pass"] is False
    assert PROFILES["balanced"]["deadline_s"] == 75.0


def test_apply_without_the_default_flag_keeps_the_saved_default(tmp_path):
    BrainedSearchPage._apply_settings_to_tool(
        _page_stub(),
        "brained_search",
        False,
        80.0, 20, 10, 15, 40, 60000, 7, 0, True, False, "synthesis",
    )

    saved = json.loads((tmp_path / "profiles.json").read_text(encoding="utf-8"))
    assert saved["default"] is None
    assert "default tool" not in json.dumps(saved)


def test_apply_refuses_out_of_range_values_by_naming_them(tmp_path):
    result = BrainedSearchPage._apply_settings_to_tool(
        _page_stub(),
        "fast_search",
        False,
        0.0,  # deadline hors bornes
        20, 4, 15, 28, 45000, 7, 0, True, False, "extracts",
    )

    assert "Refused" in result
    assert "deadline_s" in result
    assert PROFILES["fast"]["deadline_s"] == 29.0
    # le reste est appliqué quand même
    assert PROFILES["fast"]["synthesize"] is False
