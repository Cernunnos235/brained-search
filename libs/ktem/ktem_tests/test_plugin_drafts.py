"""Tests des brouillons de plugin (``saves/plugin_drafts/``) et de leur onglet.

Un brouillon est une **donnée** : la même définition que « Créer » installerait
(URL validée, nom dérivé, manifeste, configuration), écrite sous
``saves/plugin_drafts/`` — donc **hors** de la racine des plugins. Ce qui doit
être vrai : aucun dossier de plugin n'est créé, aucune allowlist n'est touchée,
un brouillon existant n'est remplacé qu'après confirmation, un secret ne sort
jamais en clair, la comparaison ne charge jamais le code d'un plugin installé,
et le chemin contrôlé brouillon → création désactivée → validation passe par
les mêmes garde-fous que « Créer ».
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import pytest
from ktem.pages import resources
from ktem.utils import plugins as plugin_api


class FakeIndexManager:
    indices: list = []


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    root = tmp_path / "brained_plugins"
    root.mkdir()
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS_DIR", str(root))
    # allowlist « aucun plugin » explicite : une variable absente laisserait
    # jouer les plugins intégrés dans les tests de câblage
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS", "")
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path / "app_data"))
    yield root


def _build_tab() -> resources.ResourcesTab:
    app = SimpleNamespace(f_user_management=False, index_manager=FakeIndexManager())
    with gr.Blocks():
        return resources.ResourcesTab(app)


def _install_plugin(root: Path, name: str, **manifest) -> Path:
    """Plugin installé minimal : manifeste lisible, code qui lève à l'import."""
    base = root / name
    base.mkdir(parents=True)
    (base / "manifest.json").write_text(
        json.dumps(
            {
                "name": name,
                "entry_point": "plugin:Plugin",
                "target": "output",
                "uses": "both",
                "max_results": 5,
                "profiles": ["fast", "balanced", "extended"],
                "local": False,
                "active_version": None,
                "version": 0,
                **manifest,
            }
        ),
        encoding="utf-8",
    )
    (base / "config.toml").write_text(
        'enabled = false\nurl = "https://exemple.org/page"\n', encoding="utf-8"
    )
    (base / "plugin.py").write_text(
        "raise RuntimeError('plugin code imported')\n", encoding="utf-8"
    )
    return base


# ---------------------------------------------------------------------------
# Définition et API
# ---------------------------------------------------------------------------
def test_a_draft_definition_is_what_create_would_install(isolated_dirs):
    definition = plugin_api.plugin_draft_definition(
        None, "", "https://exemple.org/un-chemin", "Ma source"
    )

    assert definition["name"] == "page_exemple_org_un_chemin"
    assert definition["mode"] == "page"
    assert definition["config"]["url"] == "https://exemple.org/un-chemin"
    assert definition["config"]["enabled"] is False
    assert definition["manifest"]["target"] == "output"
    assert definition["manifest"]["uses"] == "both"
    assert not any(isolated_dirs.iterdir()), "aucun dossier de plugin n'est créé"

    search = plugin_api.plugin_draft_definition(
        None, "recherche", "https://exemple.org/?q={query}"
    )
    assert search["mode"] == "search_template"
    assert search["name"] == "recherche"


def test_a_draft_is_saved_masked_and_listed_with_its_url(isolated_dirs):
    definition = plugin_api.plugin_draft_definition(
        None, "page_exemple", "https://exemple.org/page"
    )
    definition["config"]["api_key"] = "sk-secret"

    path = plugin_api.save_plugin_draft("page_exemple", definition)

    # le brouillon ne cohabite plus avec les dossiers de plugins
    assert (
        path == isolated_dirs.parent / "saves" / "plugin_drafts" / "page_exemple.json"
    )
    assert not (isolated_dirs.parent / "saves" / "plugins").exists()
    text = path.read_text(encoding="utf-8")
    assert "sk-secret" not in text, "un brouillon ne contient jamais de secret"
    rows = plugin_api.list_plugin_drafts()
    assert [row["name"] for row in rows] == ["page_exemple"]
    assert rows[0]["summary"] == "https://exemple.org/page"


def test_a_draft_is_not_overwritten_without_confirmation(isolated_dirs):
    definition = plugin_api.plugin_draft_definition(
        None, "page_exemple", "https://exemple.org/page"
    )
    plugin_api.save_plugin_draft("page_exemple", definition)

    with pytest.raises(Exception, match="existe déjà"):
        plugin_api.save_plugin_draft("page_exemple", definition)
    plugin_api.save_plugin_draft("page_exemple", definition, overwrite=True)
    assert plugin_api.load_plugin_draft("page_exemple")["payload"]["url"] == (
        "https://exemple.org/page"
    )


def test_two_drafts_are_compared_field_by_field(isolated_dirs):
    base = plugin_api.plugin_draft_definition(
        None, "page_exemple", "https://exemple.org/page"
    )
    plugin_api.save_plugin_draft("v1", base)
    plugin_api.save_plugin_draft("v2", {**base, "title": "Autre titre"})

    diff = plugin_api.compare_plugin_drafts("v1", "v2")

    assert diff["source_b"] == "draft"
    assert diff["a"] == "v1" and diff["b"] == "v2"
    assert "title" in diff["changed"]
    assert diff["summary_md"]


def test_a_draft_is_compared_with_an_installed_plugin_read_only(isolated_dirs):
    _install_plugin(isolated_dirs, "page_exemple", max_results=9)
    base = plugin_api.plugin_draft_definition(
        None, "page_exemple", "https://exemple.org/page"
    )
    # le brouillon porte un autre nom : « page_exemple » reste le plugin installé
    plugin_api.save_plugin_draft("v2", base)

    diff = plugin_api.compare_plugin_drafts("v2", "page_exemple")

    assert diff["source_b"] == "installed"
    # le manifeste du brouillon annonce 10 résultats, le plugin installé 9
    assert diff["changed"]["max_results"] == {"a": 10, "b": 9}
    # seuls les champs **publics** sont comparés : aucune valeur de config.toml
    assert set(diff["changed"]) <= {
        "name",
        "entry_point",
        "target",
        "uses",
        "max_results",
        "profiles",
        "local",
        "enabled",
        "description",
        "active_version",
    }

    with pytest.raises(ValueError, match="Aucun brouillon"):
        plugin_api.compare_plugin_drafts("v2", "inconnu")


def test_deleting_a_draft_never_touches_an_installed_plugin(isolated_dirs):
    _install_plugin(isolated_dirs, "page_exemple")
    plugin_api.save_plugin_draft(
        "page_exemple",
        plugin_api.plugin_draft_definition(
            None, "page_exemple", "https://exemple.org/page"
        ),
    )

    plugin_api.delete_plugin_draft("page_exemple")

    assert plugin_api.list_plugin_drafts() == []
    assert (isolated_dirs / "page_exemple" / "plugin.py").is_file()


def test_a_draft_written_at_the_old_place_is_still_read_and_listed(isolated_dirs):
    """Un brouillon d'une version antérieure reste lisible, sans être réécrit."""
    legacy = isolated_dirs.parent / "saves" / "plugins"
    legacy.mkdir(parents=True)
    definition = plugin_api.plugin_draft_definition(
        None, "page_exemple", "https://exemple.org/page"
    )
    (legacy / "page_exemple.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plugins",
                "name": "page_exemple",
                "created_at": "2024-01-01T00:00:00+00:00",
                "updated_at": "2024-01-01T00:00:00+00:00",
                "metadata": {"url": "https://exemple.org/page"},
                "payload": definition,
            }
        ),
        encoding="utf-8",
    )

    rows = plugin_api.list_plugin_drafts()
    assert [(row["name"], row.get("legacy")) for row in rows] == [
        ("page_exemple", True)
    ]
    assert plugin_api.load_plugin_draft("page_exemple")["legacy"] is True

    # un enregistrement du même nom passe au nouveau dossier : l'ancien fichier
    # n'est plus listé et le plugin installé du même nom reste intact
    plugin_api.save_plugin_draft("page_exemple", definition, overwrite=True)
    rows = plugin_api.list_plugin_drafts()
    assert [(row["name"], bool(row.get("legacy"))) for row in rows] == [
        ("page_exemple", False)
    ]
    assert (isolated_dirs.parent / "saves" / "plugin_drafts").is_dir()


def test_a_draft_installs_as_a_disabled_validated_plugin(isolated_dirs):
    """Chemin contrôlé : brouillon → création désactivée → validation."""
    definition = plugin_api.plugin_draft_definition(
        None, "page_exemple", "https://exemple.org/page", "Ma source"
    )
    plugin_api.save_plugin_draft("page_exemple", definition)

    result = plugin_api.install_plugin_draft("page_exemple", isolated_dirs)

    assert result["installed"]["name"] == "page_exemple"
    assert result["installed"]["enabled"] is False, "l'installation n'active jamais"
    assert result["validation"]["ok"] is True, result["validation"]["errors"]
    assert result["test_state"] == "never"
    config = (isolated_dirs / "page_exemple" / "config.toml").read_text()
    assert config.startswith("enabled = false\n"), config
    # le brouillon reste un brouillon : il n'est ni consommé ni supprimé
    assert [row["name"] for row in plugin_api.list_plugin_drafts()] == ["page_exemple"]
    # rien n'est activé : le plugin n'est pas dans l'allowlist
    assert plugin_api.safe_dashboard_state(isolated_dirs)["allowlist"] == []


def test_installing_a_draft_never_overwrites_a_plugin_folder(isolated_dirs):
    _install_plugin(isolated_dirs, "page_exemple")
    plugin_api.save_plugin_draft(
        "page_exemple",
        plugin_api.plugin_draft_definition(
            None, "page_exemple", "https://exemple.org/autre"
        ),
    )

    with pytest.raises(ValueError, match="existe déjà"):
        plugin_api.install_plugin_draft("page_exemple", isolated_dirs)

    # le dossier installé n'a pas bougé
    assert (
        "exemple.org/autre"
        not in (isolated_dirs / "page_exemple" / "config.toml").read_text()
    )


def test_installing_a_draft_without_url_is_refused(isolated_dirs):
    plugin_api.save_plugin_draft("orphelin", {"name": "orphelin", "target": "output"})

    with pytest.raises(ValueError, match="sans URL"):
        plugin_api.install_plugin_draft("orphelin", isolated_dirs)

    assert not (isolated_dirs / "orphelin").exists()


# ---------------------------------------------------------------------------
# Onglet Resources → Plugins
# ---------------------------------------------------------------------------
def test_the_tab_saves_loads_and_compares_drafts(isolated_dirs):
    tab = _build_tab()

    message, dropdown = tab.save_url_plugin_draft(
        "page_exemple", "https://exemple.org/page", "Ma source", False
    )
    assert "brouillon" in message.lower()
    assert "rien n'a été installé" in message
    assert dropdown["value"] == "page_exemple"
    assert not (isolated_dirs / "page_exemple").exists(), "rien n'est installé"

    message, name, url, title = tab.load_url_plugin_draft("page_exemple")
    assert name["value"] == "page_exemple"
    assert url["value"] == "https://exemple.org/page"
    assert title["value"] == "Ma source"
    assert "Rien n'est installé" in message

    diff = tab.compare_url_plugin_draft("page_exemple", "page_exemple")
    assert "page_exemple" in diff
    assert "identique" in diff


def test_the_tab_requires_the_overwrite_box_to_replace_a_draft(isolated_dirs):
    tab = _build_tab()
    tab.save_url_plugin_draft("page_exemple", "https://exemple.org/a", "", False)

    message, dropdown = tab.save_url_plugin_draft(
        "page_exemple", "https://exemple.org/b", "", False
    )
    assert "❌" in message
    assert dropdown == gr.update()
    assert "exemple.org/a" in json.dumps(plugin_api.load_plugin_draft("page_exemple"))

    message, dropdown = tab.save_url_plugin_draft(
        "page_exemple", "https://exemple.org/b", "", True
    )
    assert "✅" in message
    assert "exemple.org/b" in json.dumps(plugin_api.load_plugin_draft("page_exemple"))


def test_the_tab_refuses_to_save_without_a_url(isolated_dirs):
    tab = _build_tab()

    message, dropdown = tab.save_url_plugin_draft("page_exemple", "", "", False)

    assert "URL" in message
    assert dropdown == gr.update()
    assert plugin_api.list_plugin_drafts() == []


def test_the_tab_compares_a_draft_with_a_plugin_it_never_runs(isolated_dirs):
    _install_plugin(isolated_dirs, "page_exemple", max_results=9)
    tab = _build_tab()
    tab.save_url_plugin_draft("v2", "https://exemple.org/page", "", False)

    message = tab.compare_url_plugin_draft("v2", "page_exemple")

    assert "plugin installé" in message
    assert "max_results" in message


def test_the_tab_refreshes_its_draft_menu(isolated_dirs):
    tab = _build_tab()
    assert tab.refresh_plugin_drafts()["choices"] == []

    plugin_api.save_plugin_draft(
        "page_exemple",
        plugin_api.plugin_draft_definition(
            None, "page_exemple", "https://exemple.org/page"
        ),
    )

    assert tab.refresh_plugin_drafts()["choices"] == ["page_exemple"]


def test_the_tab_installs_a_draft_as_a_disabled_plugin(isolated_dirs):
    """« Installer ce brouillon » crée un dossier désactivé, jamais actif."""
    tab = _build_tab()
    tab.save_url_plugin_draft("page_exemple", "https://exemple.org/page", "", False)

    message, name_field = tab.install_url_plugin_draft("page_exemple")

    assert "désactivé" in message
    assert "Validation statique réussie" in message
    assert name_field["value"] == "page_exemple"
    config = (isolated_dirs / "page_exemple" / "config.toml").read_text()
    assert config.startswith("enabled = false\n"), config
    state = plugin_api.safe_dashboard_state(isolated_dirs)
    assert state["allowlist"] == [], "installer n'ajoute pas à la liste d'autorisation"


def test_the_tab_refuses_to_install_without_a_draft(isolated_dirs):
    tab = _build_tab()

    message, name_field = tab.install_url_plugin_draft("")

    assert "Choisissez" in message
    assert name_field == gr.update()
