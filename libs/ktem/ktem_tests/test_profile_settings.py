"""Tests des réglages des outils persistés (``profiles.json``, pont ktem).

L'onglet « Unified search » écrit ``{"default": …, "profiles": {outil: {…}}}``
— les clés du fichier sont des **noms d'outils** (``brained_search``,
``deep_brained_search``, ``fast_search``), le vocabulaire de l'interface ;
les anciennes clés de profils restent traduites. Le pont relit ce fichier au
démarrage et après chaque application, et pose les valeurs par-dessus
``brained_search.config.PROFILES``. Ces tests vérifient le cycle complet :
écriture, relecture, application, fusion par outil, et présélection de
l'outil par défaut.
"""

from __future__ import annotations

import copy
import json

import pytest
from brained_search.config import PROFILES

from ktem import brained_search_bridge as bridge


@pytest.fixture
def profile_file(tmp_path, monkeypatch):
    """``profiles.json`` dans un répertoire de données isolé."""
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path))
    yield tmp_path / "profiles.json"


#: Instantané pris à l'import (avant tout test) : chaque test repart des
#: valeurs du code, et ses surcharges ne fuient pas dans les autres.
_ORIGINAL_PROFILES = {
    name: copy.deepcopy(dict(entry)) for name, entry in PROFILES.items()
}


def _restore_profiles():
    PROFILES.clear()
    PROFILES.update(copy.deepcopy(_ORIGINAL_PROFILES))


@pytest.fixture(autouse=True)
def restore_profiles():
    _restore_profiles()
    yield
    _restore_profiles()


def test_missing_file_means_code_values_and_default_tool(profile_file):
    settings = bridge.load_profile_settings()

    assert settings == {"default": None, "profiles": {}}
    assert bridge.default_profile_tool() == "brained_search"
    assert PROFILES["balanced"]["deadline_s"] == 75.0


def test_save_then_load_round_trip_with_tool_names(profile_file):
    path, rejected = bridge.save_profile_settings(
        "deep_brained_search",
        {"brained_search": {"deadline_s": 90.0, "max_urls": 10}},
    )

    assert rejected == []
    assert path == profile_file
    assert json.loads(profile_file.read_text(encoding="utf-8")) == {
        "default": "deep_brained_search",
        "profiles": {"brained_search": {"deadline_s": 90.0, "max_urls": 10}},
    }
    # appliqué immédiatement, et relu à l'identique
    assert PROFILES["balanced"]["deadline_s"] == 90.0
    assert PROFILES["balanced"]["max_urls"] == 10
    assert bridge.load_profile_settings() == {
        "default": "deep_brained_search",
        "profiles": {"brained_search": {"deadline_s": 90.0, "max_urls": 10}},
    }


def test_legacy_profile_keys_are_still_translated(profile_file):
    """Les fichiers de la passe précédente parlent « balanced »/« extended »."""
    profile_file.write_text(
        json.dumps(
            {
                "default": "extended",
                "profiles": {"balanced": {"max_urls": 12}},
            }
        ),
        encoding="utf-8",
    )

    settings = bridge.load_profile_settings()

    assert settings["default"] == "deep_brained_search"
    assert settings["profiles"] == {"brained_search": {"max_urls": 12}}
    assert bridge.default_profile_tool() == "deep_brained_search"


def test_applying_one_tool_keeps_the_other_tools_settings(profile_file):
    bridge.save_profile_settings(None, {"brained_search": {"max_urls": 10}})
    path, rejected = bridge.save_profile_settings(
        None, {"deep_brained_search": {"deadline_s": 150.0}}
    )

    assert rejected == []
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["profiles"]["brained_search"] == {"max_urls": 10}
    assert saved["profiles"]["deep_brained_search"] == {"deadline_s": 150.0}
    # les deux sont appliqués
    assert PROFILES["balanced"]["max_urls"] == 10
    assert PROFILES["extended"]["deadline_s"] == 150.0


def test_default_kept_when_applying_without_the_flag(profile_file):
    bridge.save_profile_settings("deep_brained_search", {})

    bridge.save_profile_settings(None, {"fast_search": {"max_urls": 6}})

    assert bridge.default_profile_tool() == "deep_brained_search"
    assert PROFILES["fast"]["max_urls"] == 6


def test_every_search_tool_is_persistable(profile_file):
    path, rejected = bridge.save_profile_settings(
        None,
        {
            "fast_search": {"deadline_s": 25.0},
            "turbo": {"deadline_s": 40.0},
        },
    )

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved["profiles"]) == {"fast_search"}
    assert PROFILES["fast"]["deadline_s"] == 25.0
    assert rejected == []  # « turbo » est ignoré silencieusement, pas refusé


def test_invalid_values_are_refused_and_reported(profile_file):
    _path, rejected = bridge.save_profile_settings(
        "brained_search",
        {"brained_search": {"deadline_s": 0.0, "stage_share": {"search": 0.5}}},
    )

    assert len(rejected) == 2
    assert PROFILES["balanced"]["deadline_s"] == 75.0
    assert PROFILES["balanced"]["stage_share"] == {
        "search": 0.16,
        "select": 0.10,
        "scrape": 0.30,
    }


def test_corrupt_file_is_ignored_with_code_values(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path))
    (tmp_path / "profiles.json").write_text("not json", encoding="utf-8")

    assert bridge.load_profile_settings() == {"default": None, "profiles": {}}
    assert bridge.default_profile_tool() == "brained_search"


def test_saved_settings_survive_a_fresh_process_read(profile_file, monkeypatch):
    """``apply_saved_profiles`` relit le fichier comme au démarrage."""
    bridge.save_profile_settings(
        "deep_brained_search", {"deep_brained_search": {"max_urls": 18}}
    )
    # quelqu'un réécrit le fichier à la main : seule la relecture compte
    data = json.loads(profile_file.read_text(encoding="utf-8"))
    data["profiles"]["deep_brained_search"]["deadline_s"] = 150.0
    profile_file.write_text(json.dumps(data), encoding="utf-8")

    bridge.apply_saved_profiles()

    assert PROFILES["extended"]["max_urls"] == 18
    assert PROFILES["extended"]["deadline_s"] == 150.0
