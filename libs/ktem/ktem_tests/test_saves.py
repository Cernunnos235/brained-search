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
    assert saves._element_id("tools/get_source.json") == ("saves-tools-get-source-json")


def test_dump_llms_masks_api_keys(saves_directory):
    from ktem.saves import dump_llms

    rows = dump_llms()
    assert rows, "le pool LLM de test contient au moins une entrée"
    for row in rows:
        assert row["name"], "le nom du modèle est exporté"
        assert "sk-" not in json.dumps(row), "aucune clé en clair dans l'export"


# ---------------------------------------------------------------------------
# Sauvegardes nommées : saves/<kind>/<nom>.json
# ---------------------------------------------------------------------------
def test_save_item_writes_the_common_envelope(saves_directory):
    path = saves.save_item(
        "optimization", "run-1", {"objective": "mesurer", "duration_s": 12}
    )

    assert path == saves_directory / "optimization" / "run-1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == saves.SCHEMA_VERSION
    assert payload["kind"] == "optimization"
    assert payload["name"] == "run-1"
    assert payload["created_at"] and payload["updated_at"]
    assert payload["metadata"] == {}
    assert payload["payload"] == {"objective": "mesurer", "duration_s": 12}


def test_save_item_uses_a_timestamp_name_when_empty(saves_directory):
    path = saves.save_item("optimization", "", {"objective": "sans nom"})

    assert path.parent == saves_directory / "optimization"
    assert saves.load_item("optimization", path.stem)["payload"]["objective"] == (
        "sans nom"
    )


def test_save_item_refuses_to_overwrite_without_being_asked(saves_directory):
    saves.save_item("optimization", "run-1", {"score": 1})

    with pytest.raises(saves.SaveExistsError):
        saves.save_item("optimization", "run-1", {"score": 2})
    # le fichier existant n'a pas bougé
    assert saves.load_item("optimization", "run-1")["payload"] == {"score": 1}

    saves.save_item("optimization", "run-1", {"score": 2}, overwrite=True)
    envelope = saves.load_item("optimization", "run-1")
    assert envelope["payload"] == {"score": 2}
    assert envelope["created_at"], "la date de création est conservée"


def test_save_item_refuses_path_traversal_and_odd_names(saves_directory):
    for name in ("../evasion", "sous/dossier", "sous\\dossier", ".cache", "a b"):
        with pytest.raises(saves.SaveError):
            saves.save_item("optimization", name, {"score": 1})
    assert not (saves_directory.parent / "evasion.json").exists()
    # un nom trop long est refusé plutôt que tronqué au hasard
    with pytest.raises(saves.SaveError, match="trop long"):
        saves.save_item("optimization", "a" * 200, {"score": 1})


def test_save_item_rejects_unknown_kinds_and_non_object_payloads(saves_directory):
    with pytest.raises(saves.SaveError, match="inconnu"):
        saves.save_item("inventé", "x", {"a": 1})
    with pytest.raises(saves.SaveError, match="objet JSON"):
        saves.save_item("optimization", "x", ["pas", "un", "objet"])


def test_save_item_masks_secrets(saves_directory):
    saves.save_item(
        "optimization",
        "run-1",
        {"api_key": "sk-secret", "params": {"token": "abc"}},
        metadata={"jina_api_key": "jina-secret", "objective": "mesurer"},
    )

    text = (saves_directory / "optimization" / "run-1.json").read_text(
        encoding="utf-8"
    )
    assert "sk-secret" not in text and "jina-secret" not in text and "abc" not in text
    envelope = saves.load_item("optimization", "run-1")
    assert envelope["payload"]["api_key"] == saves.MASK
    assert envelope["metadata"]["objective"] == "mesurer"


def test_save_writes_atomically_and_leaves_no_temporary_file(saves_directory):
    saves.save_item("plugins", "brouillon", {"url": "https://exemple.org"})

    leftovers = list((saves_directory / "plugins").glob("*.tmp"))
    assert leftovers == [], "aucun fichier temporaire ne survit à l'écriture"
    assert not list((saves_directory / "plugins").glob(".*.tmp"))


def test_load_item_reports_corrupted_files_and_wrong_kinds(saves_directory):
    directory = saves_directory / "plugins"
    directory.mkdir(parents=True)
    (directory / "casse.json").write_text("{ pas du json", encoding="utf-8")
    (directory / "autre.json").write_text(
        json.dumps({"kind": "optimization", "payload": {}}), encoding="utf-8"
    )

    with pytest.raises(saves.SaveError, match="JSON invalide"):
        saves.load_item("plugins", "casse")
    with pytest.raises(saves.SaveError, match="type"):
        saves.load_item("plugins", "autre")
    with pytest.raises(saves.SaveError, match="introuvable"):
        saves.load_item("plugins", "absent")


def test_load_item_ignores_unknown_fields_and_fills_defaults(saves_directory):
    directory = saves_directory / "plugins"
    directory.mkdir(parents=True)
    (directory / "partiel.json").write_text(
        json.dumps({"payload": {"url": "https://exemple.org"}, "extra": "ignoré"}),
        encoding="utf-8",
    )

    envelope = saves.load_item("plugins", "partiel")
    assert envelope["payload"] == {"url": "https://exemple.org"}
    assert envelope["metadata"] == {}
    assert envelope["schema_version"] == saves.SCHEMA_VERSION
    assert "extra" not in envelope


def test_list_items_is_sorted_and_reports_corrupted_files(saves_directory):
    saves.save_item("plugins", "beta", {"url": "https://b.example"})
    saves.save_item("plugins", "alpha", {"url": "https://a.example"})
    directory = saves_directory / "plugins"
    (directory / "casse.json").write_text("nope", encoding="utf-8")
    # un fichier d'un autre type ne doit pas apparaître dans la liste
    saves.save_item("optimization", "run-1", {"objective": "mesurer"})

    rows = saves.list_items("plugins")

    assert [row["name"] for row in rows] == ["alpha", "beta", "casse"]
    by_name = {row["name"]: row for row in rows}
    assert by_name["casse"]["error"], "le fichier corrompu est signalé, pas masqué"
    assert by_name["alpha"]["summary"] == "https://a.example"


def test_delete_item_removes_only_named_saves(saves_directory):
    saves.save_item("plugins", "brouillon", {"url": "https://exemple.org"})

    assert saves.delete_item("plugins", "brouillon").name == "brouillon.json"
    assert saves.list_items("plugins") == []
    with pytest.raises(saves.SaveError, match="introuvable"):
        saves.delete_item("plugins", "brouillon")


def test_legacy_export_at_the_root_stays_readable(saves_directory):
    saves.write_save(
        "unified_search.json", "Unified search", {"settings": {"deadline": 90.0}}
    )

    rows = saves.list_items("unified_search")
    assert [row["name"] for row in rows] == ["unified_search"]
    assert rows[0]["legacy"] is True

    envelope = saves.load_item("unified_search", "unified_search")
    assert envelope["payload"] == {"settings": {"deadline": 90.0}}
    assert envelope["metadata"] == {"legacy": True}
    # l'ancien export reste lisible par le chemin historique
    assert saves.read_save("unified_search.json") == {"settings": {"deadline": 90.0}}


def test_diff_payloads_reports_each_kind_of_change():
    diff = saves.diff_payloads(
        {"a": 1, "b": {"c": 2, "d": 4}, "e": [1, 2]},
        {"a": 2, "b": {"c": 2, "f": 6}, "e": [1, 2]},
    )

    assert diff["added"] == {"b.f": 6}
    assert diff["removed"] == {"b.d": 4}
    assert diff["changed"] == {"a": {"a": 1, "b": 2}}
    assert diff["unchanged_count"] == 2, "b.c et e sont identiques"
    assert "`a`" in diff["summary_md"] and "`b.f`" in diff["summary_md"]


def test_diff_payloads_on_identical_payloads_is_empty():
    diff = saves.diff_payloads({"a": [1, 2]}, {"a": [1, 2]})

    assert diff["added"] == {} and diff["removed"] == {} and diff["changed"] == {}
    assert diff["unchanged_count"] == 1
    assert "0** ajouté" in diff["summary_md"]
