"""Tests du cache d'orchestrateurs du pont ktem (empreinte de configuration).

Le cache est indexé par ``(user_id, empreinte de configuration)`` : changer un
plugin pipeline, le manifeste d'un plugin, une catégorie, un profil, un modèle
ou une variable ``BRAINED_*`` non secrète doit reconstruire l'orchestrateur.
Changer une valeur secrète (clé, jeton) ne doit rien invalider : elle ne doit
ni fuiter dans l'empreinte ni provoquer de reconstructions inutiles.

``build_orchestrator`` est toujours simulé : aucun LLM, aucun réseau, aucun
index.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ktem import brained_search_bridge as bridge

APP = object()  # app ktem factice : build_orchestrator est remplacé


class OrchestratorCacheTests(unittest.TestCase):
    def setUp(self):
        # Isole des BRAINED_* du processus de test (fichier .env du lanceur…).
        self._saved_env = {
            name: value
            for name, value in os.environ.items()
            if name.startswith(("BRAINED_", "BRAINDED_"))
        }
        for name in self._saved_env:
            del os.environ[name]
        # Le dossier de données de l'application décide de la racine par défaut
        # des plugins (``saves/plugins``) : il est retiré pour que le répertoire
        # courant simulé par les tests gouverne.
        self._saved_app_data = os.environ.pop("KH_APP_DATA_DIR", None)
        self.addCleanup(self._restore_environment)

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

        self._patch("_orchestrators", {})
        # Fichier de catégories absent : l'empreinte ne dépend pas des réglages
        # enregistrés par l'utilisateur de cette machine.
        self._patch(
            "_category_settings_path", lambda: self.root / "category_engines.json"
        )

        self.built = []
        self.build = mock.Mock(side_effect=self._fake_build)
        self._patch("build_orchestrator", self.build)

    def _restore_environment(self):
        for name in [
            name for name in os.environ if name.startswith(("BRAINED_", "BRAINDED_"))
        ]:
            del os.environ[name]
        os.environ.update(self._saved_env)
        if self._saved_app_data is not None:
            os.environ["KH_APP_DATA_DIR"] = self._saved_app_data

    def _patch(self, name, new):
        patcher = mock.patch.object(bridge, name, new)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _fake_build(self, app, user_id):
        orchestrator = mock.Mock(name=f"orchestrator-{len(self.built) + 1}")
        self.built.append(orchestrator)
        return orchestrator

    def _write_manifest(self, name, version, entry_point="pkg.module:setup", root=None):
        path = Path(root or self.root / "plugins") / name / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"name": name, "active_version": version, "entry_point": entry_point}
            ),
            encoding="utf-8",
        )

    # -- réutilisation -----------------------------------------------------

    def test_same_configuration_reuses_the_orchestrator(self):
        first = bridge.get_orchestrator(APP, "user-1")
        second = bridge.get_orchestrator(APP, "user-1")

        self.assertIs(first, second)
        self.assertEqual(self.build.call_count, 1)
        self.assertEqual(len(bridge._orchestrators), 1)

    def test_cache_key_is_user_and_fingerprint(self):
        bridge.get_orchestrator(APP, "user-1")

        (key,) = bridge._orchestrators
        self.assertEqual(key[0], "user-1")
        self.assertEqual(key[1], bridge.configuration_fingerprint())

    # -- plugins pipeline --------------------------------------------------

    def test_pipeline_plugin_list_change_rebuilds(self):
        os.environ["BRAINED_PIPELINE_PLUGINS"] = "alpha"
        first = bridge.get_orchestrator(APP, "user-1")
        self.assertIs(bridge.get_orchestrator(APP, "user-1"), first)

        os.environ["BRAINED_PIPELINE_PLUGINS"] = "alpha,beta"

        second = bridge.get_orchestrator(APP, "user-1")

        self.assertIsNot(first, second)
        self.assertEqual(self.build.call_count, 2)
        # L'entrée de l'ancienne configuration est purgée, pas seulement ignorée.
        self.assertEqual(len(bridge._orchestrators), 1)

    def test_manifest_active_version_change_rebuilds(self):
        os.environ["BRAINED_PIPELINE_PLUGINS"] = "alpha"
        os.environ["BRAINED_PIPELINE_PLUGINS_DIR"] = str(self.root / "plugins")
        self._write_manifest("alpha", "1.0.0")
        first = bridge.get_orchestrator(APP, "user-1")
        fingerprint = bridge.configuration_fingerprint()
        self.assertIs(bridge.get_orchestrator(APP, "user-1"), first)

        self._write_manifest("alpha", "1.1.0")

        self.assertNotEqual(bridge.configuration_fingerprint(), fingerprint)
        second = bridge.get_orchestrator(APP, "user-1")
        self.assertIsNot(first, second)
        self.assertEqual(self.build.call_count, 2)

    def test_default_plugins_root_is_used_when_directory_is_unset(self):
        # Sans BRAINED_PIPELINE_PLUGINS_DIR, le chargeur documenté utilise
        # <racine de l'appli>/saves/plugins : un manifeste qui y change doit
        # invalider aussi.
        os.environ["BRAINED_PIPELINE_PLUGINS"] = "alpha"
        root = self.root / "saves" / "plugins"
        self._write_manifest("alpha", "1.0.0", root=root)

        with mock.patch.object(Path, "cwd", return_value=self.root):
            fingerprint = bridge.configuration_fingerprint()
            self._write_manifest("alpha", "2.0.0", root=root)
            self.assertNotEqual(bridge.configuration_fingerprint(), fingerprint)

    def test_plugins_root_expands_home(self):
        self.assertEqual(bridge._plugins_root("~/plugins"), Path.home() / "plugins")

    def test_missing_manifest_does_not_break_the_fingerprint(self):
        os.environ["BRAINED_PIPELINE_PLUGINS"] = "not-installed"
        os.environ["BRAINED_PIPELINE_PLUGINS_DIR"] = str(self.root / "plugins")

        self.assertEqual(len(bridge.configuration_fingerprint()), 64)
        self.assertIs(
            bridge.get_orchestrator(APP, "user-1"),
            bridge.get_orchestrator(APP, "user-1"),
        )
        self.assertEqual(self.build.call_count, 1)

    # -- variables d'environnement ----------------------------------------

    def test_secret_environment_change_does_not_change_the_fingerprint(self):
        os.environ["BRAINED_JINA_API_KEY"] = "secret-one"
        os.environ["BRAINED_MCP_TOKEN"] = "token-one"
        os.environ["BRAINDED_SERPAPI_API_KEY"] = "legacy-one"
        fingerprint = bridge.configuration_fingerprint()
        first = bridge.get_orchestrator(APP, "user-1")

        os.environ["BRAINED_JINA_API_KEY"] = "secret-two"
        os.environ["BRAINED_MCP_TOKEN"] = "token-two"
        os.environ["BRAINDED_SERPAPI_API_KEY"] = "legacy-two"

        self.assertEqual(bridge.configuration_fingerprint(), fingerprint)
        self.assertIs(bridge.get_orchestrator(APP, "user-1"), first)
        self.assertEqual(self.build.call_count, 1)

    def test_secret_variables_stay_out_of_the_snapshot(self):
        os.environ["BRAINED_JINA_API_KEY"] = "secret-value"
        os.environ["BRAINED_WEB_PASSWORD"] = "password-value"
        os.environ["BRAINED_SEARXNG_URL"] = "http://searxng:8080"

        snapshot = bridge._non_secret_environment()

        self.assertNotIn("BRAINED_JINA_API_KEY", snapshot)
        self.assertNotIn("BRAINED_WEB_PASSWORD", snapshot)
        self.assertEqual(snapshot["BRAINED_SEARXNG_URL"], "http://searxng:8080")
        self.assertNotIn("secret-value", json.dumps(snapshot))
        self.assertNotIn("password-value", json.dumps(snapshot))

    def test_non_secret_environment_change_rebuilds(self):
        os.environ["BRAINED_SEARXNG_SAFESEARCH"] = "0"
        fingerprint = bridge.configuration_fingerprint()
        first = bridge.get_orchestrator(APP, "user-1")

        os.environ["BRAINED_SEARXNG_SAFESEARCH"] = "2"

        self.assertNotEqual(bridge.configuration_fingerprint(), fingerprint)
        self.assertIsNot(bridge.get_orchestrator(APP, "user-1"), first)
        self.assertEqual(self.build.call_count, 2)

    # -- clear et TTL ------------------------------------------------------

    def test_clear_orchestrators_drops_the_cache(self):
        first = bridge.get_orchestrator(APP, "user-1")

        bridge.clear_orchestrators()

        self.assertEqual(bridge._orchestrators, {})
        self.assertIsNot(bridge.get_orchestrator(APP, "user-1"), first)
        self.assertEqual(self.build.call_count, 2)

    def test_expired_entry_is_rebuilt_after_the_kept_ttl(self):
        self.assertEqual(bridge._ORCHESTRATOR_TTL_S, 600.0)
        with mock.patch.object(bridge.time, "monotonic", return_value=100.0):
            first = bridge.get_orchestrator(APP, "user-1")
        with mock.patch.object(
            bridge.time,
            "monotonic",
            return_value=100.0 + bridge._ORCHESTRATOR_TTL_S + 1,
        ):
            second = bridge.get_orchestrator(APP, "user-1")

        self.assertIsNot(first, second)
        self.assertEqual(self.build.call_count, 2)


if __name__ == "__main__":
    unittest.main()
