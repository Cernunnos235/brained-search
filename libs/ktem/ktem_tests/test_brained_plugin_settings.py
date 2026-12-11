"""Tests des réglages de plugins de pipeline côté pont ktem.

Couvre l'API de la page « Resources → Plugins » et du bloc Save/Apply de
« Unified search » : état (`plugin_dashboard_state`), persistance de
l'allowlist et de la racine (`pipeline_plugins.json`), priorité de
l'environnement, `apply_plugin_settings`, et l'empreinte de configuration
étendue aux fichiers des plugins (``plugin.py``, ``config.toml``, ``enabled``).

Tout est local : ``build_orchestrator`` n'est jamais appelé pour de vrai,
aucun LLM ni aucun réseau, et les fichiers vont dans un ``TemporaryDirectory``.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brained_search.search_plugins import (
    activate_version,
    create_snapshot,
    set_plugin_enabled,
)
from brained_search.search_plugins import settings as plugin_settings
from ktem import brained_search_bridge as bridge
from theflow.settings import settings as flowsettings


class PluginSettingsTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

        self._saved_env = {
            name: value
            for name, value in os.environ.items()
            if name in (bridge.PIPELINE_PLUGINS_ENV, bridge.PIPELINE_PLUGINS_DIR_ENV)
        }

        def restore():
            for key in (
                bridge.PIPELINE_PLUGINS_ENV,
                bridge.PIPELINE_PLUGINS_DIR_ENV,
            ):
                os.environ.pop(key, None)
            os.environ.update(self._saved_env)

        self.addCleanup(restore)
        for key in (bridge.PIPELINE_PLUGINS_ENV, bridge.PIPELINE_PLUGINS_DIR_ENV):
            os.environ.pop(key, None)
        # allowlist « aucun plugin » explicite : sans elle, les plugins intégrés
        # au paquet (actifs par défaut) apparaîtraient dans chaque état
        os.environ[bridge.PIPELINE_PLUGINS_ENV] = ""
        # Le suivi de ce qui a été posé dans l'environnement vit dans le module
        # partagé (``pipeline_plugins.json``) : on repart d'un état vierge pour
        # que les tests puissent simuler un redémarrage.
        plugin_settings._APPLIED_ENV.clear()
        # Répertoire de données de l'application : le fichier de persistance va
        # dans « saves/ » à côté, jamais dans le vrai ktem_app_data du dépôt.
        # L'environnement est posé en plus de ``flowsettings`` : le paquet
        # brained_search, lui, ne lit que la variable.
        app_data = str(self.root / "ktem_app_data")
        self._patch_attr(flowsettings, "KH_APP_DATA_DIR", app_data)
        env = mock.patch.dict(os.environ, {"KH_APP_DATA_DIR": app_data})
        env.start()
        self.addCleanup(env.stop)
        self.clear = mock.Mock()
        self._patch("clear_orchestrators", self.clear)

    def _patch(self, name, new):
        patcher = mock.patch.object(bridge, name, new)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _patch_attr(self, target, name, new):
        patcher = mock.patch.object(target, name, new)
        patcher.start()
        self.addCleanup(patcher.stop)

    @property
    def settings_file(self) -> Path:
        path = self.root / "saves" / bridge.PIPELINE_PLUGINS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_plugin(self, name="demo", *, root=None, config="enabled = true\n"):
        base = Path(root or self.root / "plugins") / name
        base.mkdir(parents=True, exist_ok=True)
        (base / "manifest.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "entry_point": "plugin:Plugin",
                    "target": "output",
                    "uses": "brief",
                    "active_version": None,
                }
            ),
            encoding="utf-8",
        )
        (base / "plugin.py").write_text(
            "from brained_search.search_plugins import PluginOutput\n"
            "class Plugin:\n"
            f'    name = "{name}"\n'
            '    target = "output"\n'
            '    uses = "brief"\n'
            "    async def search(self, ctx):\n"
            "        return PluginOutput()\n",
            encoding="utf-8",
        )
        if config is not None:
            (base / "config.toml").write_text(config, encoding="utf-8")
        return base

    def simulate_restart(self):
        """Oublie l'environnement appliqué, comme un nouveau processus."""
        os.environ.pop(bridge.PIPELINE_PLUGINS_ENV, None)
        os.environ.pop(bridge.PIPELINE_PLUGINS_DIR_ENV, None)
        plugin_settings._APPLIED_ENV.clear()


class AllowlistPersistenceTests(PluginSettingsTestCase):
    def test_allowlist_is_written_to_file_and_environment(self):
        # Les entrées sont des noms de dossiers (``^[a-z0-9_]+$``) : la forme
        # ``module:Classe`` a été retirée du chargeur, elle est donc refusée
        # ici aussi (voir test_invalid_allowlist_is_refused_without_writing).
        result = bridge.set_pipeline_plugin_allowlist(["alpha", "beta"])

        self.assertEqual(result["plugins"], ["alpha", "beta"])
        self.assertEqual(os.environ[bridge.PIPELINE_PLUGINS_ENV], "alpha,beta")
        payload = json.loads(self.settings_file.read_text(encoding="utf-8"))
        self.assertEqual(payload["plugins"], ["alpha", "beta"])
        self.clear.assert_called_once()

    def test_allowlist_survives_a_restart(self):
        bridge.set_pipeline_plugin_allowlist(["alpha"])
        self.simulate_restart()

        applied = bridge.apply_saved_pipeline_plugins()

        self.assertEqual(os.environ[bridge.PIPELINE_PLUGINS_ENV], "alpha")
        self.assertIn(bridge.PIPELINE_PLUGINS_ENV, applied["applied"])

    def test_explicit_environment_wins(self):
        self.settings_file.write_text(
            json.dumps({"plugins": ["saved"]}), encoding="utf-8"
        )
        os.environ[bridge.PIPELINE_PLUGINS_ENV] = "explicit"

        applied = bridge.apply_saved_pipeline_plugins()

        self.assertEqual(os.environ[bridge.PIPELINE_PLUGINS_ENV], "explicit")
        self.assertIn(bridge.PIPELINE_PLUGINS_ENV, applied["skipped"])

    def test_explicit_environment_wins_over_the_root_too(self):
        self.settings_file.write_text(
            json.dumps({"directory": "/saved/plugins"}), encoding="utf-8"
        )
        os.environ[bridge.PIPELINE_PLUGINS_DIR_ENV] = "/explicit/plugins"

        bridge.apply_saved_pipeline_plugins()

        self.assertEqual(
            os.environ[bridge.PIPELINE_PLUGINS_DIR_ENV], "/explicit/plugins"
        )

    def test_empty_allowlist_is_persisted_as_empty(self):
        bridge.set_pipeline_plugin_allowlist([])
        self.simulate_restart()

        bridge.apply_saved_pipeline_plugins()

        self.assertEqual(os.environ[bridge.PIPELINE_PLUGINS_ENV], "")
        self.assertEqual(bridge.plugin_dashboard_state()["allowlist"], [])

    def test_invalid_allowlist_is_refused_without_writing(self):
        bridge.set_pipeline_plugin_allowlist(["alpha"])
        before = self.settings_file.read_text(encoding="utf-8")

        for names in (["../evil"], ["searxng"], ["mod:"], ["alpha", "pas un nom"]):
            with self.assertRaises(ValueError, msg=repr(names)):
                bridge.set_pipeline_plugin_allowlist(names)
            self.assertEqual(self.settings_file.read_text(encoding="utf-8"), before)
            self.assertEqual(os.environ[bridge.PIPELINE_PLUGINS_ENV], "alpha")

    def test_root_is_made_absolute_and_persisted(self):
        result = bridge.set_pipeline_plugins_root("plugins_rel")

        expected = str(Path.cwd() / "plugins_rel")
        self.assertEqual(result["root"], expected)
        self.assertEqual(os.environ[bridge.PIPELINE_PLUGINS_DIR_ENV], expected)
        payload = json.loads(self.settings_file.read_text(encoding="utf-8"))
        self.assertEqual(payload["directory"], expected)

    def test_invalid_root_is_refused(self):
        for value in ("", "   ", "/tmp/a\x00b"):
            with self.assertRaises(ValueError, msg=repr(value)):
                bridge.set_pipeline_plugins_root(value)

    def test_saving_the_root_keeps_the_saved_allowlist(self):
        bridge.set_pipeline_plugin_allowlist(["alpha"])
        bridge.set_pipeline_plugins_root(str(self.root / "plugins"))

        payload = json.loads(self.settings_file.read_text(encoding="utf-8"))
        self.assertEqual(payload["plugins"], ["alpha"])

    def test_corrupt_settings_file_never_raises(self):
        self.settings_file.write_text("{ pas du json", encoding="utf-8")

        applied = bridge.apply_saved_pipeline_plugins()
        state = bridge.plugin_dashboard_state()

        self.assertTrue(applied["errors"])
        self.assertTrue(any("illisible" in error for error in state["errors"]))


class DashboardStateTests(PluginSettingsTestCase):
    def test_state_describes_installed_plugins(self):
        self.write_plugin("demo", config="enabled = false\n")
        bridge.set_pipeline_plugins_root(self.root / "plugins")
        bridge.set_pipeline_plugin_allowlist(["demo"])

        state = bridge.plugin_dashboard_state()

        self.assertEqual(state["root"], str(self.root / "plugins"))
        self.assertTrue(state["root_exists"])
        self.assertEqual(state["allowlist"], ["demo"])
        self.assertTrue(state["persisted"])
        self.assertEqual(state["sources"]["allowlist"], "fichier")
        # la fusion décrit aussi les intégrés : la racine testée a son entrée
        own = [e for e in state["plugins"] if not e.get("builtin")]
        self.assertEqual(len(own), 1)
        entry = own[0]
        self.assertEqual(entry["name"], "demo")
        self.assertFalse(entry["enabled"])
        self.assertTrue(entry["allowed"])
        self.assertEqual(state["errors"], [])
        self.assertIn("autre processus", state["mcp"])

    def test_state_reuses_describe_plugins(self):
        described = [{"name": "demo", "enabled": True, "errors": []}]
        with mock.patch.object(
            bridge, "describe_plugins", return_value=described
        ) as fake:
            state = bridge.plugin_dashboard_state()

        fake.assert_called_once()
        self.assertEqual(state["plugins"][0]["name"], "demo")
        self.assertFalse(state["plugins"][0]["allowed"])

    def test_invalid_allowlist_entries_are_reported(self):
        os.environ[bridge.PIPELINE_PLUGINS_ENV] = "alpha,Bad-Name"

        state = bridge.plugin_dashboard_state()

        self.assertEqual(state["allowlist_valid"], ["alpha"])
        self.assertTrue(state["invalid"])
        self.assertTrue(state["errors"])

    def test_missing_root_is_reported_not_raised(self):
        state = bridge.plugin_dashboard_state()
        self.assertFalse(state["root_exists"])
        # plus aucun plugin intégré (4.md §4.43) : la racine absente est vide
        self.assertEqual(state["plugins"], [])
        self.assertEqual(state["errors"], [])


class ApplySettingsTests(PluginSettingsTestCase):
    def test_apply_writes_allowlist_root_and_enabled(self):
        self.write_plugin("demo", config="enabled = false\n")

        result = bridge.apply_plugin_settings(
            {
                "allowlist": ["demo"],
                "root": str(self.root / "plugins"),
                "enabled": {"demo": True},
            }
        )

        self.assertEqual(result["errors"], [])
        self.assertEqual(os.environ[bridge.PIPELINE_PLUGINS_ENV], "demo")
        own = [e for e in result["state"]["plugins"] if not e.get("builtin")]
        self.assertEqual(len(own), 1)
        self.assertTrue(own[0]["enabled"])
        self.assertIn("immédiat", result["message"])
        self.clear.assert_called()
        config = (self.root / "plugins" / "demo" / "config.toml").read_text(
            encoding="utf-8"
        )
        self.assertIn("enabled = true", config)

    def test_apply_accepts_the_ui_aliases(self):
        self.write_plugin("demo")
        result = bridge.apply_plugin_settings(
            {"plugins": "demo", "directory": str(self.root / "plugins")}
        )
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["state"]["allowlist"], ["demo"])

    def test_apply_never_raises_and_reports_errors(self):
        result = bridge.apply_plugin_settings(
            {
                "allowlist": ["../evil"],
                "root": "/tmp/a\x00b",
                "enabled": {"absent": True},
            }
        )

        self.assertEqual(len(result["errors"]), 3)
        self.assertIn("erreurs", result["message"])
        self.assertIn("state", result)

    def test_empty_root_is_ignored(self):
        bridge.set_pipeline_plugins_root(str(self.root / "plugins"))
        result = bridge.apply_plugin_settings({"root": ""})

        self.assertEqual(result["errors"], [])
        self.assertEqual(
            os.environ[bridge.PIPELINE_PLUGINS_DIR_ENV],
            str(self.root / "plugins"),
        )

    def test_per_plugin_overrides_and_free_keys_are_written(self):
        self.write_plugin("demo")
        result = bridge.apply_plugin_settings(
            {
                "root": str(self.root / "plugins"),
                "allowlist": ["demo"],
                "plugins": {
                    "demo": {"max_results": 4, "free_keys": {"threshold": 2}},
                },
            }
        )

        self.assertEqual(result["errors"], [])
        config = (self.root / "plugins" / "demo" / "config.toml").read_text(
            encoding="utf-8"
        )
        self.assertIn("max_results = 4", config)
        self.assertIn("threshold = 2", config)

    def test_state_can_preview_another_root(self):
        other = self.root / "ailleurs"
        self.write_plugin("demo", root=other)

        state = bridge.plugin_dashboard_state(root=other)

        self.assertTrue(state["preview"])
        self.assertEqual(state["root"], str(other))
        own = [e for e in state["plugins"] if not e.get("builtin")]
        self.assertEqual([item["name"] for item in own], ["demo"])
        # plus aucun intégré au paquet (4.md §4.43) : la prévisualisation ne
        # montre que la racine demandée
        self.assertFalse(any(e.get("builtin") for e in state["plugins"]))

    def test_apply_tolerates_a_non_dict_payload(self):
        result = bridge.apply_plugin_settings(None)
        self.assertEqual(result["errors"], [])
        self.assertIn("state", result)


class FingerprintTests(PluginSettingsTestCase):
    def setUp(self):
        super().setUp()
        self.plugins = self.root / "plugins"
        os.environ[bridge.PIPELINE_PLUGINS_DIR_ENV] = str(self.plugins)
        os.environ[bridge.PIPELINE_PLUGINS_ENV] = "demo"
        plugin_settings._APPLIED_ENV.update(
            {
                bridge.PIPELINE_PLUGINS_ENV: "demo",
                bridge.PIPELINE_PLUGINS_DIR_ENV: str(self.plugins),
            }
        )

    def test_config_change_invalidates_the_fingerprint(self):
        self.write_plugin("demo", config="enabled = true\n")
        before = bridge.configuration_fingerprint()

        set_plugin_enabled(self.plugins, "demo", False)

        self.assertNotEqual(bridge.configuration_fingerprint(), before)

    def test_enabled_flag_alone_invalidates_the_fingerprint(self):
        self.write_plugin("demo", config="enabled = true\n")
        snapshot = bridge._pipeline_plugins_snapshot()
        self.assertTrue(snapshot["entries"][0]["enabled"])

        set_plugin_enabled(self.plugins, "demo", False)

        self.assertFalse(bridge._pipeline_plugins_snapshot()["entries"][0]["enabled"])

    def test_plugin_code_change_invalidates_the_fingerprint(self):
        base = self.write_plugin("demo")
        before = bridge.configuration_fingerprint()

        (base / "plugin.py").write_text("x = 2\n", encoding="utf-8")

        self.assertNotEqual(bridge.configuration_fingerprint(), before)

    def test_manifest_fields_and_versions_are_covered(self):
        base = self.write_plugin("demo")
        before = bridge.configuration_fingerprint()

        create_snapshot(self.plugins, "demo")
        after_snapshot = bridge.configuration_fingerprint()
        activate_version(self.plugins, "demo", None)
        after_activation = bridge.configuration_fingerprint()

        self.assertNotEqual(after_snapshot, before)
        # Le manifeste de travail garde ``version`` : revenir aux fichiers de
        # travail change ``active_version``, donc l'empreinte aussi.
        self.assertNotEqual(after_activation, after_snapshot)
        self.assertTrue((base / "versions" / "v0001").is_dir())

    def test_non_allowlisted_plugin_change_is_ignored(self):
        self.write_plugin("demo")
        self.write_plugin("autre")
        before = bridge.configuration_fingerprint()

        set_plugin_enabled(self.plugins, "autre", False)

        self.assertEqual(bridge.configuration_fingerprint(), before)

    def test_snapshot_config_is_covered(self):
        self.write_plugin("demo", config="enabled = true\nthreshold = 1\n")
        create_snapshot(self.plugins, "demo")
        before = bridge.configuration_fingerprint()

        # Le snapshot actif est la config effective : la modifier compte.
        snapshot_config = self.plugins / "demo" / "versions" / "v0001" / "config.toml"
        snapshot_config.write_text("enabled = true\nthreshold = 2\n", encoding="utf-8")

        self.assertNotEqual(bridge.configuration_fingerprint(), before)

    def test_fingerprint_never_exposes_config_values(self):
        self.write_plugin("demo", config='api_key = "s3cr3t-value"\n')

        snapshot = bridge._pipeline_plugins_snapshot()

        self.assertNotIn("s3cr3t-value", json.dumps(snapshot))
        self.assertIn("digests", snapshot["entries"][0])

    def test_missing_plugin_does_not_break_the_fingerprint(self):
        os.environ[bridge.PIPELINE_PLUGINS_ENV] = "absent"
        self.write_plugin("demo")

        snapshot = bridge._pipeline_plugins_snapshot()
        fingerprint = bridge.configuration_fingerprint()

        self.assertEqual(snapshot["entries"][0]["name"], "absent")
        self.assertEqual(len(fingerprint), 64)

    def test_orchestrator_cache_follows_a_config_change(self):
        self.write_plugin("demo", config="enabled = true\n")
        built: list = []

        def fake_build(app, user_id):
            orchestrator = mock.Mock(name=f"orchestrator-{len(built) + 1}")
            built.append(orchestrator)
            return orchestrator

        self._patch("build_orchestrator", fake_build)
        self._patch("_orchestrators", {})

        first = bridge.get_orchestrator(object(), "user-1")
        set_plugin_enabled(self.plugins, "demo", False)
        second = bridge.get_orchestrator(object(), "user-1")

        self.assertIsNot(first, second)
        self.assertEqual(len(built), 2)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


class DashboardActiveStateTests(PluginSettingsTestCase):
    """M4/M5 : l'état exposé est réel (installé, autorisé, actif, outil MCP)."""

    def test_active_plugin_is_installed_allowed_enabled_and_exposes_a_tool(self):
        self.write_plugin("demo")
        bridge.set_pipeline_plugins_root(self.root / "plugins")
        bridge.set_pipeline_plugin_allowlist(["demo"])

        entry = bridge.plugin_dashboard_state()["plugins"][0]

        self.assertTrue(entry["installed"])
        self.assertTrue(entry["allowed"])
        self.assertTrue(entry["enabled"])
        self.assertTrue(entry["active"])
        self.assertEqual(entry["tool"], "plugin_demo")
        self.assertEqual(entry["target"], "output")

    def test_disabled_plugin_is_installed_but_not_active(self):
        self.write_plugin("demo", config="enabled = false\n")
        bridge.set_pipeline_plugins_root(self.root / "plugins")
        bridge.set_pipeline_plugin_allowlist(["demo"])

        entry = bridge.plugin_dashboard_state()["plugins"][0]

        self.assertTrue(entry["installed"])
        self.assertTrue(entry["allowed"])
        self.assertFalse(entry["enabled"])
        self.assertFalse(entry["active"])
        self.assertIsNone(entry["tool"])

    def test_plugin_out_of_the_allowlist_is_not_active(self):
        self.write_plugin("demo")
        bridge.set_pipeline_plugins_root(self.root / "plugins")
        bridge.set_pipeline_plugin_allowlist([])

        entry = bridge.plugin_dashboard_state()["plugins"][0]

        self.assertFalse(entry["allowed"])
        self.assertFalse(entry["active"])
        self.assertIsNone(entry["tool"])


class WorkingConfigFingerprintTests(PluginSettingsTestCase):
    """Une désactivation après snapshot change l'empreinte (cache invalidé)."""

    def test_disable_after_snapshot_invalidates_the_fingerprint(self):
        self.write_plugin("demo")
        bridge.set_pipeline_plugins_root(self.root / "plugins")
        bridge.set_pipeline_plugin_allowlist(["demo"])
        create_snapshot(self.root / "plugins", "demo")
        activate_version(self.root / "plugins", "demo", "v0001")
        before = bridge.configuration_fingerprint()

        set_plugin_enabled(self.root / "plugins", "demo", False)

        self.assertNotEqual(bridge.configuration_fingerprint(), before)
        entry = bridge.plugin_dashboard_state()["plugins"][0]
        self.assertFalse(entry["enabled"])
        self.assertFalse(entry["active"])
