"""Tests de l'onglet Resources → Plugins (interface Gradio, en français).

La racine est temporaire (variable d'environnement), le plugin est factice et
son ``plugin.py`` lève à l'import : la construction de l'onglet doit donc
réussir sans charger aucun code de plugin. Les appels de gestion sont
remplacés par des doublures nommées comme les API convenues du socle
(``apply_plugin_settings``, ``create_url_plugin``, ``create_snapshot``…), ce
qui garde les tests alignés sur le contrat même si le socle évolue.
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


def _build_tab() -> resources.ResourcesTab:
    app = SimpleNamespace(f_user_management=False, index_manager=FakeIndexManager())
    with gr.Blocks():
        return resources.ResourcesTab(app)


def _write_plugin(root: Path, name: str = "demo") -> Path:
    base = root / name
    (base / "versions").mkdir(parents=True)
    (base / "manifest.json").write_text(
        json.dumps(
            {
                "name": name,
                "entry_point": "plugin:Plugin",
                "target": "llm2",
                "uses": "brief",
                "max_results": 7,
                "profiles": ["fast", "balanced"],
                "local": False,
                "active_version": None,
                "version": 0,
            }
        ),
        encoding="utf-8",
    )
    (base / "config.toml").write_text("enabled = true\n", encoding="utf-8")
    # Si le rendu importait ce fichier, la construction du test échouerait.
    (base / "plugin.py").write_text(
        "raise RuntimeError('plugin code imported at render')\n", encoding="utf-8"
    )
    (base / "README.md").write_text("# demo\n", encoding="utf-8")
    (base / "versions" / "v0001").mkdir()
    (base / "versions" / "v0001" / "plugin.py").write_text(
        "# snapshot\n", encoding="utf-8"
    )
    return base


def _table_rows(tab) -> list:
    """Lignes du ``gr.Dataframe`` (Gradio garde ``{"data": …, "headers": …}``)."""
    value = tab.plugin_table.value
    if isinstance(value, dict):
        return value.get("data") or []
    return value or []


@pytest.fixture
def plugins_root(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    root = tmp_path / "brained_plugins"
    root.mkdir()
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS_DIR", str(root))
    # allowlist « aucun plugin » explicite : une variable absente laisserait
    # jouer les plugins intégrés (actifs par défaut) dans les tests de câblage
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS", "")
    monkeypatch.delenv("BRAINDED_PIPELINE_PLUGINS", raising=False)
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path / "app_data"))
    return root


@pytest.fixture
def tab(plugins_root):
    _write_plugin(plugins_root)
    return _build_tab()


def test_plugins_tab_sits_between_categories_and_mcp_servers(tab):
    order = tab.tab_order
    assert "Plugins" in order
    index = order.index("Plugins")
    assert order[index - 1] == "Categories"
    assert order[index + 1] == "MCP Servers"


def test_overview_is_built_from_manifests_without_importing_code(tab, plugins_root):
    # le plugin.py factice lève à l'import : la construction a réussi plus haut
    assert tab.plugin_root_display.value == str(plugins_root)
    assert tab.plugin_allowlist_display.value == ""
    assert tab.plugin_table.value["headers"] == plugin_api.TABLE_HEADERS
    rows = _table_rows(tab)
    own = [list(r) for r in rows if list(r)[0] == "demo"]
    assert len(own) == 1, "la racine testée décrit exactement son plugin"
    assert len(rows) == 1, "plus aucun plugin intégré : le paquet n'en livre pas"
    row = own[0]
    assert row[0] == "demo"
    assert row[1] == "oui", "installé"
    assert row[2] == "non", "pas dans la liste (allowlist vide)"
    assert row[3] == "non", "actif exige enabled + liste"
    assert row[4] == "llm2"
    assert row[5] == "brief"
    assert row[6] == "fast, balanced"
    assert row[7] == "fichiers de travail", "source"
    assert str(plugins_root / "demo") in row[8], "chemin effectif"
    assert row[9] == "fichiers de travail", "version active"
    assert row[10] == "v0001"
    assert row[11] == "—"


def test_active_state_requires_enabled_and_allowlist(plugins_root, monkeypatch):
    _write_plugin(plugins_root)
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS", "demo")
    built = _build_tab()
    row = list(_table_rows(built)[0])
    assert row[2] == "oui", "dans la liste"
    assert row[3] == "oui", "enabled + autorisé = actif"


def test_empty_root_shows_the_guidance_message(plugins_root, tmp_path, monkeypatch):
    """Instance neuve : plus aucun intégré, donc le message guide (4.md §4.43)."""
    from brained_search.search_plugins import BUILTIN_PLUGIN_SPECS

    assert BUILTIN_PLUGIN_SPECS == (), "le paquet ne livre plus de plugin"
    empty = tmp_path / "empty_plugins"
    empty.mkdir()
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS_DIR", str(empty))

    built = _build_tab()

    assert "Aucun plugin" in built.plugins_empty_message.value
    assert not [row for row in _table_rows(built) if row]


def test_no_plugins_at_all_shows_a_clear_message(plugins_root, tmp_path, monkeypatch):
    """Sans aucun plugin (intégrés absents du paquet) : le message guide."""
    empty = tmp_path / "empty_plugins"
    empty.mkdir()
    monkeypatch.setattr(
        plugin_api,
        "safe_dashboard_state",
        lambda root=None: {
            "root": str(empty),
            "exists": True,
            "allowlist": [],
            "plugins": [],
            "errors": [],
            "mcp": "",
        },
    )

    built = _build_tab()

    assert "Aucun plugin dans" in built.plugins_empty_message.value
    assert str(empty) in built.plugins_empty_message.value
    assert not any(row and any(row) for row in _table_rows(built))


def test_activation_adds_to_the_list_and_enables_the_plugin(tab, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        plugin_api,
        "apply_plugin_settings",
        lambda payload: captured.update(payload) or {"message": "ok", "errors": []},
    )

    warning = tab.activate_plugin("demo", False)
    assert "case de confiance" in warning
    assert captured == {}

    message = tab.activate_plugin("demo", True)
    assert "activé" in message
    assert captured["allowlist"] == ["demo"], "ajout à la liste persistée"
    assert captured["enabled"] == {"demo": True}
    assert "MCP hébergé" in message, "limite/redémarrage affiché"


def test_activation_falls_back_to_allowlist_and_enabled(tab, monkeypatch):
    calls: list[tuple[object, ...]] = []

    def unavailable(payload):
        raise plugin_api.PluginApiUnavailable("apply_plugin_settings")

    monkeypatch.setattr(plugin_api, "apply_plugin_settings", unavailable)
    monkeypatch.setattr(
        plugin_api,
        "set_pipeline_plugin_allowlist",
        lambda names: calls.append(("allowlist", list(names))),
    )
    monkeypatch.setattr(
        plugin_api,
        "set_plugin_enabled",
        lambda root, name, enabled: calls.append(("enabled", name, enabled)),
    )

    message = tab.activate_plugin("demo", True)

    assert "activé" in message
    assert calls == [("allowlist", ["demo"]), ("enabled", "demo", True)]


def test_disable_only_changes_enabled_and_unlist_removes_from_list(tab, monkeypatch):
    calls = []
    monkeypatch.setattr(
        plugin_api,
        "set_plugin_enabled",
        lambda root, name, enabled: calls.append((name, enabled)),
    )

    def _apply_settings(payload):
        calls.append(("list", payload["allowlist"]))
        return {"message": "ok", "errors": []}

    monkeypatch.setattr(plugin_api, "apply_plugin_settings", _apply_settings)

    assert "désactivé" in tab.disable_plugin("demo")
    assert calls[0] == ("demo", False)

    # hors liste, « Retirer de la liste » laisse la liste vide
    assert "retiré de la liste" in tab.unlist_plugin("demo")
    assert ("list", []) in calls


def test_enable_on_disk_is_a_separate_action(tab, monkeypatch):
    calls = []
    monkeypatch.setattr(
        plugin_api,
        "set_plugin_enabled",
        lambda root, name, enabled: calls.append((name, enabled)),
    )

    message = tab.enable_plugin_on_disk("demo")

    assert calls == [("demo", True)]
    assert "sur disque" in message
    assert "ne sera donc pas exécuté" in message


def test_root_is_resolved_at_call_not_from_the_frozen_textbox(
    tab, plugins_root, tmp_path, monkeypatch
):
    """M3 : après Apply dans Unified search, Resources écrit dans la racine courante."""
    new_root = tmp_path / "nouvelle_racine"
    new_root.mkdir()
    _write_plugin(new_root, "demo")
    plugin_api.set_pipeline_plugins_root(str(new_root))
    recorded: dict = {}
    monkeypatch.setattr(
        plugin_api,
        "set_plugin_config",
        lambda root, name, values: recorded.update(root=str(root)),
    )

    tab.save_plugin_config("demo", 5, 2.5, 0.7, "fast", False, "")

    assert tab.plugin_root_display.value == str(plugins_root), "affichage figé"
    assert recorded["root"] == str(new_root), "écriture dans la racine courante"


def test_plugin_config_is_written_through_the_agreed_api(tab, monkeypatch):
    recorded: dict = {}
    monkeypatch.setattr(
        plugin_api,
        "set_plugin_config",
        lambda root, name, values: recorded.update(name=name, values=dict(values))
        or {"name": name},
    )

    message = tab.save_plugin_config(
        "demo",
        5,
        2.5,
        0.7,
        "fast, balanced",
        True,
        "api_url = https://example.org/search",
    )

    assert "enregistrée" in message
    assert recorded["name"] == "demo"
    assert recorded["values"] == {
        "max_results": 5,
        "timeout_s": 2.5,
        "weight": 0.7,
        "profiles": ["fast", "balanced"],
        "local": True,
        "api_url": "https://example.org/search",
    }
    bad = tab.save_plugin_config("demo", 5, 2.5, 0.7, "fast", False, "ligne sans égal")
    assert bad.startswith("❌")


def test_files_can_be_read_and_written_only_with_confirmation(tab, monkeypatch):
    written: dict = {}
    monkeypatch.setattr(
        plugin_api, "read_plugin_file", lambda root, name, filename: "# demo\n"
    )
    monkeypatch.setattr(
        plugin_api,
        "write_plugin_file",
        lambda root, name, filename, content: written.update(
            name=name, filename=filename, content=content
        ),
    )

    status, update = tab.open_plugin_file("demo", "plugin.py")
    assert "chargé" in status
    assert update["value"] == "# demo\n"

    refused = tab.save_plugin_file("demo", "plugin.py", "# new\n", False)
    assert "Cochez" in refused
    assert written == {}

    saved = tab.save_plugin_file("demo", "plugin.py", "# new\n", True)
    assert "enregistré" in saved
    assert written == {
        "name": "demo",
        "filename": "plugin.py",
        "content": "# new\n",
    }


def test_test_plugin_shows_bounded_output_and_keeps_activation_state(tab, monkeypatch):
    enabled_calls = []
    monkeypatch.setattr(
        plugin_api,
        "set_plugin_enabled",
        lambda *args, **kwargs: enabled_calls.append(args),
    )
    seen: dict = {}

    def fake_test(root, name, brief, keyword_sets, languages, services=None):
        seen.update(
            root=root,
            name=name,
            brief=brief,
            sets=keyword_sets,
            languages=languages,
            services=services,
        )
        return {
            "ok": True,
            "name": name,
            "duration_ms": 12.5,
            "output": {"hits": 2},
            "errors": [],
        }

    monkeypatch.setattr(plugin_api, "test_plugin", fake_test)

    message = tab.test_plugin(
        "demo", "un brief suffisamment long", "python, version\njournal", "fr, en"
    )

    assert "testé" in message
    assert "L'état d'activation est inchangé" in message
    assert "hits" in message
    assert seen["sets"] == [["python", "version"], ["journal"]]
    assert seen["languages"] == ["fr", "en"]
    assert enabled_calls == [], "tester un plugin ne change pas son activation"

    monkeypatch.setattr(
        plugin_api,
        "test_plugin",
        lambda *args, **kwargs: {"ok": True, "output": "x" * 10_000},
    )
    long = tab.test_plugin("demo", "brief", "python", "fr")
    assert "tronqué" in long
    assert len(long) < 6_000


def test_the_tab_test_always_runs_in_the_sandbox(tab, plugins_root, monkeypatch):
    """L'essai de l'interface est isolé, même quand les services sont fournis.

    C'est le point de 2.8 : un test exécute du code fraîchement écrit, donc il
    tourne dans un sous-processus, sans les services (ni les clés) de
    l'application.
    """
    seen: dict = {}

    def fake_test(**kwargs):
        seen.update(kwargs)
        return {"ok": True, "output": {"hits": 0}, "errors": []}

    # le pont tient une référence au socle, importée une fois : c'est elle
    # qu'un essai traverse
    monkeypatch.setattr(plugin_api, "_test_plugin", fake_test)

    message = tab.test_plugin("demo", "un brief", "python", "fr")

    assert seen["isolate"] is True
    assert seen["include_disabled"] is True
    assert "testé" in message


def test_the_agent_authorization_is_issued_by_the_interface_only(tab, plugins_root):
    """Le jeton du chat ne s'obtient que par un clic, jamais dans la conversation."""
    message = tab.authorize_plugin_test(
        "demo", "un brief suffisamment long", "python, version\njournal", "fr, en"
    )

    assert "Jeton d'autorisation" in message
    token = message.split("```text\n", 1)[1].split("```", 1)[0].strip()
    assert len(token) == 32

    record = plugin_api._read_authorizations()[token]
    assert record["name"] == "demo"
    assert record["fingerprint"] == plugin_api.plugin_fingerprint(plugins_root, "demo")
    assert record["languages"] == ["fr", "en"]

    # le même jeton ouvre exactement ce test, une fois
    plugin_api.consume_test_authorization(
        plugins_root,
        "demo",
        token,
        "un brief suffisamment long",
        [["python", "version"], ["journal"]],
        ["fr", "en"],
    )
    assert "Sélectionnez" in tab.authorize_plugin_test(None, "brief", "python", "fr")


def test_snapshot_activate_and_restore_call_the_agreed_api(tab, monkeypatch):
    calls: list[tuple[object, ...]] = []

    def _create_snapshot(root, name):
        calls.append(("snapshot", name))
        return Path("/tmp/v0002")

    monkeypatch.setattr(plugin_api, "create_snapshot", _create_snapshot)

    def _activate_version(root, name, version=None):
        calls.append(("activate", name, version))
        return {"name": name}

    monkeypatch.setattr(plugin_api, "activate_version", _activate_version)

    assert "v0002" in tab.snapshot_plugin("demo")
    assert "confirmation" in tab.activate_plugin_version("demo", "v0001", False)
    assert calls == [("snapshot", "demo")]

    assert "v0001" in tab.activate_plugin_version("demo", "v0001", True)
    assert "fichiers de travail" in tab.restore_plugin_files("demo", True)
    assert calls == [
        ("snapshot", "demo"),
        ("activate", "demo", "v0001"),
        ("activate", "demo", None),
    ]


def test_export_and_import_archives(tab, monkeypatch, tmp_path):
    archive = tmp_path / "demo.zip"
    archive.write_bytes(b"PK")
    monkeypatch.setattr(plugin_api, "export_plugin_archive", lambda root, name: archive)
    imported: dict = {}

    def _import_archive(root, path, overwrite=False):
        imported.update(path=str(path), overwrite=overwrite)
        return {"name": "demo"}

    monkeypatch.setattr(plugin_api, "import_plugin_archive", _import_archive)

    status, update = tab.export_plugin("demo")
    assert str(archive) in status
    assert update["value"] == str(archive)

    message = tab.import_plugin_archive("demo", str(archive), True)
    assert "importée" in message
    assert "toujours désactivé" in message
    assert imported == {"path": str(archive), "overwrite": True}


def test_validation_runs_without_importing_the_plugin(tab):
    """Valider lit la structure ; le ``plugin.py`` du fixture lève à l'import."""
    message = tab.validate_plugin("demo")

    # la structure est jugée sans exécuter le module : l'attribut `Plugin`
    # manque dans ce fixture, mais l'erreur d'import du code n'apparaît pas
    assert "attribut « Plugin » absent de plugin.py" in message
    assert "plugin code imported at render" not in message
    assert "aucun code exécuté" in message
    assert "jamais testé" in message


def test_validation_reports_the_manifest_errors(tab, plugins_root):
    base = plugins_root / "demo"
    (base / "plugin.py").write_text("class Plugin(:\n", encoding="utf-8")

    message = tab.validate_plugin("demo")

    assert "erreur" in message
    assert "syntaxe invalide" in message
    assert "aucun code exécuté" in message


def test_validation_needs_a_selection(tab):
    assert "Sélectionnez" in tab.validate_plugin("")


def test_create_skeleton_calls_the_agreed_api(tab, monkeypatch):
    created: dict = {}

    def _create_plugin(root, name, target, uses, template="echo"):
        created.update(name=name, target=target, uses=uses, template=template)
        return {"name": name}

    monkeypatch.setattr(plugin_api, "create_plugin", _create_plugin)

    message = tab.create_plugin("demo2", "scraper", "both", "hits")

    assert "créé" in message
    assert "désactivé" in message
    assert created == {
        "name": "demo2",
        "target": "scraper",
        "uses": "both",
        "template": "hits",
    }


def test_create_url_plugin_and_its_test_activate_actions(tab, monkeypatch):
    created: dict = {}

    def _create_url_plugin(root, name, url, title):
        created.update(root=str(root), name=name, url=url, title=title)
        return {"name": name}

    monkeypatch.setattr(plugin_api, "create_url_plugin", _create_url_plugin)
    tested: dict = {}

    def _test_plugin(root, name, brief, keyword_sets, languages, services=None):
        tested.update(
            name=name,
            brief=brief,
            keywords=keyword_sets,
            languages=languages,
            services=services,
        )
        return {"ok": True, "output": "ok"}

    monkeypatch.setattr(plugin_api, "test_plugin", _test_plugin)
    monkeypatch.setattr(
        plugin_api,
        "apply_plugin_settings",
        lambda payload: {"message": "ok", "errors": []},
    )

    message, name_update = tab.create_url_plugin(
        "urlplug", "https://exemple.org/?q={query}", "Ma source"
    )
    assert "créé" in message
    assert "désactivé" in message
    assert name_update["value"] == "urlplug"
    assert created["name"] == "urlplug"
    assert created["url"] == "https://exemple.org/?q={query}"
    assert created["title"] == "Ma source"

    test_message = tab.test_url_plugin("urlplug")
    assert "testé" in test_message
    assert tested["name"] == "urlplug"
    assert tested["services"] is not None, "services du pipeline injectés"
    assert getattr(tested["services"], "fetch_url", None) is not None

    activation = tab.activate_url_plugin("urlplug", True)
    assert "activé" in activation


def test_url_plugin_name_is_derived_when_blank(tab, monkeypatch):
    created: dict = {}

    def _record_name(root, name, url, title):
        created.update(name=name)
        return {"name": name}

    monkeypatch.setattr(plugin_api, "create_url_plugin", _record_name)

    message, name_update = tab.create_url_plugin(
        "", "https://www.exemple.org/docs/page.html", ""
    )

    assert "créé" in message
    assert created["name"].startswith("page_exemple_org_docs_page")
    assert name_update["value"] == created["name"]

    message, name_update = tab.create_url_plugin(
        "", "https://exemple.org/?q={query}", ""
    )
    assert created["name"].startswith("search_exemple_org")
    assert name_update["value"] == created["name"]


def test_url_plugin_name_collision_gets_a_suffix(tab, monkeypatch):
    created: dict = {}

    def _record_name(root, name, url, title):
        created.update(name=name)
        return {"name": name}

    monkeypatch.setattr(plugin_api, "create_url_plugin", _record_name)
    monkeypatch.setattr(
        plugin_api,
        "safe_dashboard_state",
        lambda: {
            "root": "/tmp",
            "allowlist": [],
            "plugins": [{"name": "page_exemple_org_page"}],
            "errors": [],
        },
    )

    _message, name_update = tab.create_url_plugin("", "https://exemple.org/page", "")

    assert created["name"] == "page_exemple_org_page_2"
    assert name_update["value"] == created["name"]


def test_url_plugin_refuses_reserved_or_invalid_names(tab, monkeypatch):
    calls = []

    def _record_args(*args, **kwargs):
        calls.append(args)
        return {"name": "x"}

    monkeypatch.setattr(plugin_api, "create_url_plugin", _record_args)

    reserved, _ = tab.create_url_plugin("output", "https://exemple.org/page", "")
    invalid, _ = tab.create_url_plugin("Mon Plugin", "https://exemple.org/page", "")

    assert reserved.startswith("❌")
    assert "réservé" in reserved
    assert invalid.startswith("❌")
    assert "invalide" in invalid
    assert calls == []


def test_url_plugin_warns_about_userinfo_and_tokens_without_blocking(tab, monkeypatch):
    created: dict = {}

    def _record_name(root, name, url, title):
        created.update(name=name)
        return {"name": name}

    monkeypatch.setattr(plugin_api, "create_url_plugin", _record_name)

    token_message, _ = tab.create_url_plugin(
        "", "https://exemple.org/search?q=python&api_key=secret", ""
    )
    assert "ressemblent à un jeton" in token_message
    assert "api_key" in token_message
    assert "créé" in token_message

    userinfo_message, _ = tab.create_url_plugin(
        "", "https://user:pass@exemple.org/page", ""
    )
    assert "identifiants" in userinfo_message
    assert "créé" in userinfo_message

    # les paramètres de recherche légitimes ne déclenchent pas d'avertissement
    clean_message, _ = tab.create_url_plugin(
        "", "https://exemple.org/search?q=python&page=2", ""
    )
    assert "ressemblent à un jeton" not in clean_message
    assert "créé" in clean_message


def test_download_page_url_is_persisted_and_rendered_as_a_link(tab, tmp_path):
    status = tab.save_download_url("https://exemple.org/plugins")
    assert "enregistrée" in status
    saved = json.loads(
        (tmp_path / "saves" / "plugins_page.json").read_text(encoding="utf-8")
    )
    assert saved["data"]["url"] == "https://exemple.org/plugins"
    assert plugin_api.download_page_url() == "https://exemple.org/plugins"

    html_link = tab.open_download_page("https://exemple.org/plugins")
    assert '<a href="https://exemple.org/plugins"' in html_link
    assert "noopener" in html_link
    assert "<iframe" not in html_link

    assert "❌" in tab.save_download_url("javascript:alert(1)")
    assert "<a href" not in tab.open_download_page("javascript:alert(1)")


def test_every_plugin_control_is_wired(plugins_root):
    """Aucun bouton de l'onglet ne reste décoratif (callback enregistré)."""
    _write_plugin(plugins_root)
    app = SimpleNamespace(f_user_management=False, index_manager=FakeIndexManager())
    with gr.Blocks() as demo:
        built = resources.ResourcesTab(app)
        built.on_register_events()

    registered = [
        getattr(block_function.fn, "__name__", "")
        for block_function in demo.fns.values()
    ]
    expected = {
        "refresh_plugins",
        "select_plugin",
        "activate_plugin",
        "disable_plugin",
        "enable_plugin_on_disk",
        "unlist_plugin",
        "save_plugin_config",
        "open_plugin_file",
        "save_plugin_file",
        "test_plugin",
        "snapshot_plugin",
        "activate_plugin_version",
        "restore_plugin_files",
        "export_plugin",
        "import_plugin_archive",
        "create_plugin",
        "create_url_plugin",
        "test_url_plugin",
        "activate_url_plugin",
        "save_download_url",
        "open_download_page",
    }
    assert expected <= set(registered)
    # les actions qui modifient l'état enchaînent le rafraîchissement
    assert registered.count("refresh_plugins") >= 12


def test_activation_restarts_the_hosted_mcp_when_available(plugins_root, monkeypatch):
    _write_plugin(plugins_root)
    app = SimpleNamespace(
        f_user_management=False,
        index_manager=FakeIndexManager(),
        settings_state=object(),
    )
    with gr.Blocks():
        built = resources.ResourcesTab(app)
    monkeypatch.setattr(
        plugin_api,
        "apply_plugin_settings",
        lambda payload: {"message": "ok", "errors": []},
    )
    import ktem.mcp.server as mcp_server

    restarted = []

    def _restart(target):
        restarted.append(target)
        return "Serveur MCP hébergé redémarré."

    monkeypatch.setattr(mcp_server, "restart_mcp_server", _restart)

    message = built.activate_plugin("demo", True)

    assert restarted == [app]
    assert "Serveur MCP hébergé redémarré" in message


def test_mcp_selection_warning_names_excluded_plugin_tools(tab, monkeypatch):
    monkeypatch.setattr(
        tab, "_plugin_mcp_tool_names", lambda: ["plugin_demo", "plugin_url"]
    )

    all_tools = tab._plugin_mcp_warning(None)
    assert "tous les outils" in all_tools
    assert "plugin_demo" in all_tools

    excluded = tab._plugin_mcp_warning({"brained_search"})
    assert "⚠️" in excluded
    assert "plugin_demo" in excluded
    assert "plugin_url" in excluded
    assert "mcp_tools.json" in excluded

    included = tab._plugin_mcp_warning({"plugin_demo", "plugin_url"})
    assert "⚠️" not in included
    assert "plugin_demo" in included
