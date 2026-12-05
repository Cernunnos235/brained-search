"""Tests des sauvegardes JSON par partie de l'appli (``ktem.saves``).

Chaque partie écrit ses réglages et ses données sous ``saves/`` — par défaut
à la racine du dépôt, au chemin choisi par ``BRAINED_SAVES_DIR`` ou par le
champ de l'onglet « Unified search ». Ce qui doit être vrai partout : les
secrets sont masqués, l'écriture est atomique, le fichier se relit tel
qu'écrit, et un fichier absent ou corrompu est refusé avec un message clair.
"""

from __future__ import annotations

import json

import pytest

from ktem import saves


@pytest.fixture
def saves_directory(tmp_path, monkeypatch):
    """Dossier des sauvegardes isolé, choisi comme le fait ``BRAINED_SAVES_DIR``."""
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    yield tmp_path / "saves"


def test_default_saves_dir_is_at_the_repo_root(tmp_path, monkeypatch):
    """Sans ``BRAINED_SAVES_DIR`` : ``<racine>/saves``, pas dans ktem_app_data."""
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", "")
    monkeypatch.setattr(
        flowsettings, "KH_APP_DATA_DIR", str(tmp_path / "ktem_app_data")
    )

    assert saves.repo_root() == tmp_path
    assert saves.saves_dir() == tmp_path / "saves"


def test_saves_dir_follows_the_configured_directory(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "ailleurs"))

    assert saves.saves_dir() == tmp_path / "ailleurs"


def test_resolve_save_path_absolute_relative_and_default(saves_directory):
    absolute = saves_directory / "mes-reglages.json"
    assert saves.resolve_save_path(str(absolute)) == absolute
    assert saves.resolve_save_path("unified_search.json") == (
        saves_directory / "unified_search.json"
    )
    # chemin vide : le fichier de réglages de l'onglet, par défaut
    assert saves.resolve_save_path("") == saves_directory / "unified_search.json"
    assert saves.resolve_save_path(None) == saves_directory / "unified_search.json"


def test_is_secret_key_matches_api_keys_and_tokens_only():
    assert saves.is_secret_key("api_key")
    assert saves.is_secret_key("cohere_api_key")
    assert saves.is_secret_key("SERPAPI_API_KEY")
    assert saves.is_secret_key("token")
    assert saves.is_secret_key("access_token")
    assert saves.is_secret_key("password")
    # les pièges : un nom de réglage qui contient « key » sans en être un
    assert not saves.is_secret_key("keyword_sets")
    assert not saves.is_secret_key("keywords")
    assert not saves.is_secret_key("max_tokens")


def test_mask_secrets_hides_values_not_structure():
    spec = {
        "__type__": "kotaemon.llms.ChatOpenAI",
        "model": "baidu/ernie-5.5-flash-preview:free",
        "api_key": "sk-secret",
        "nested": {"google_api_key": "g-secret", "keep": 3},
        "env": {"SERPAPI_API_KEY": "zz"},
    }

    masked = saves.mask_secrets(spec)

    assert masked["model"] == "baidu/ernie-5.5-flash-preview:free"
    assert masked["api_key"] == saves.MASK
    assert masked["nested"]["google_api_key"] == saves.MASK
    assert masked["nested"]["keep"] == 3
    assert masked["env"]["SERPAPI_API_KEY"] == saves.MASK
    # l'original n'est pas modifié
    assert spec["api_key"] == "sk-secret"


def test_save_part_writes_an_identified_export(saves_directory):
    path = saves.save_part("llms.json", "LLMs", [{"name": "m", "api_key": "k"}])

    assert path == saves_directory / "llms.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["part"] == "LLMs"
    assert payload["saved_at"]
    assert payload["data"] == [{"name": "m", "api_key": "k"}]


def test_write_save_round_trips_through_read_save(saves_directory):
    path = saves.write_save(
        "sous-dossier/reglages.json", "Unified search", {"settings": {"deadline": 90}}
    )

    assert path == saves_directory / "sous-dossier" / "reglages.json"
    assert saves.read_save(str(path)) == {"settings": {"deadline": 90}}
    # un chemin relatif se relit aussi
    assert saves.read_save("sous-dossier/reglages.json") == {
        "settings": {"deadline": 90}
    }


def test_read_save_refuses_missing_or_broken_files(saves_directory):
    with pytest.raises(ValueError, match="not found"):
        saves.read_save("absent.json")

    broken = saves_directory / "broken.json"
    broken.write_text("not json at all", encoding="utf-8")
    with pytest.raises(ValueError):
        saves.read_save(str(broken))

    empty = saves_directory / "empty.json"
    empty.write_text(json.dumps({"part": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="data"):
        saves.read_save(str(empty))


def test_auto_download_clicks_the_rendered_file_link():
    js = saves.auto_download_js("saves-llms-json")

    assert "saves-llms-json a" in js, "le lien du fichier rendu est visé"
    assert ".click()" in js, "le téléchargement est déclenché"
    assert js.startswith("() =>")


def test_element_ids_are_stable_and_dom_safe():
    assert saves._element_id("llms.json") == "saves-llms-json"
    assert saves._element_id("index_collections.json") == (
        "saves-index-collections-json"
    )
    assert saves._element_id("tools/get_source.json") == (
        "saves-tools-get-source-json"
    )


def test_dump_llms_masks_api_keys(saves_directory):
    from ktem.saves import dump_llms

    rows = dump_llms()
    assert rows, "le pool LLM de test contient au moins une entrée"
    for row in rows:
        assert row["name"], "le nom du modèle est exporté"
        assert "sk-" not in json.dumps(row), "aucune clé en clair dans l'export"
