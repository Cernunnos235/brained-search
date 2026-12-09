"""Tests des gabarits, de ``api_version`` et de la validation sans exécution.

Trois contrats distincts sont vérifiés ici :

- un **gabarit** crée un plugin désactivé, sans réseau, qui valide et dont le
  test réussi ne dépend d'aucune configuration ;
- ``api_version`` refuse un manifeste trop récent **au chargement**, avec un
  message explicite, au lieu d'échouer à l'exécution ;
- :func:`validate_plugin_folder` n'importe **jamais** le code du plugin : un
  ``plugin.py`` qui lève à l'import valide correctement, ce qui est justement la
  différence avec ``test_plugin``.

Comme dans les autres tests de plugins, aucun test ne part sur le réseau.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import search_plugins as sp  # noqa: E402

#: Plugin minimal valide : sert aux tests de manifeste (chargement réel).
VALID_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "both"

    async def search(self, ctx):
        return PluginOutput(data={{"brief": ctx.brief}})
"""

#: Plugin dont l'import lève : la validation doit l'ignorer, le test non.
BROKEN_IMPORT_PLUGIN = """
from brained_search.search_plugins import PluginOutput

raise RuntimeError("import interdit pendant une validation")


class Plugin:
    name = "{name}"
    target = "output"
    uses = "both"

    async def search(self, ctx):
        return PluginOutput(data={{"never": True}})
"""


def write_plugin(root: Path, name: str, source: str, **manifest) -> Path:
    """Plugin de travail minimal, sans ``config.toml``."""
    base = root / name
    base.mkdir(parents=True, exist_ok=True)
    (base / "plugin.py").write_text(source, encoding="utf-8")
    data = {
        "name": name,
        "entry_point": "plugin:Plugin",
        "target": "output",
        "uses": "both",
        "max_results": 5,
        "active_version": None,
        "version": 1,
    }
    data.update(manifest)
    (base / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return base


class TempRootTestCase(unittest.TestCase):
    """Fournit ``self.root`` et retire les variables du chargeur."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for key in ("BRAINED_PIPELINE_PLUGINS", "BRAINED_PIPELINE_PLUGINS_DIR"):
            os.environ.pop(key, None)
        self.addCleanup(self._env.stop)


class TemplateTests(TempRootTestCase):
    def test_each_template_creates_a_disabled_plugin_that_validates(self):
        cases = (
            ("gabarit_echo", "output", "both", "echo"),
            ("gabarit_data", "output", "brief", "data"),
            ("gabarit_fetch", "scraper", "keywords", "fetch"),
            ("gabarit_hits", "llm2", "keywords", "hits"),
            ("gabarit_passages", "llm1", "both", "passages"),
        )
        for name, target, uses, template in cases:
            with self.subTest(template=template):
                state = sp.create_plugin(
                    self.root, name, target, uses, template=template
                )
                self.assertFalse(state["enabled"])
                self.assertEqual(state["target"], target)
                self.assertFalse(state["errors"], state["errors"])
                validation = sp.validate_plugin_folder(self.root, name)
                self.assertTrue(validation["ok"], validation["errors"])
                self.assertEqual(validation["api_version"], sp.API_VERSION)
                # créé, donc désactivé : le chargeur l'ignore
                plugin, errors = sp.load_plugin(name, root=self.root)
                self.assertIsNone(plugin)
                self.assertIn("désactivé", errors[0])

    def test_templates_are_inert_without_configuration(self):
        # Aucune URL, aucun texte dans config.toml : la sortie est vide, sans
        # réseau, pour les trois gabarits qui lisent la configuration.
        for name, target, template in (
            ("sans_url", "scraper", "fetch"),
            ("sans_urls", "llm2", "hits"),
            ("sans_texte", "llm1", "passages"),
        ):
            with self.subTest(template=template):
                sp.create_plugin(self.root, name, target, "keywords", template=template)
                sp.set_plugin_enabled(self.root, name, True)
                report = sp.test_plugin(
                    name,
                    root=self.root,
                    brief="un brief de test",
                    keyword_sets=[["python"]],
                )
                self.assertTrue(report["ok"], report["errors"])
                self.assertEqual(report["output"]["hits"], [])
                self.assertEqual(report["output"]["passages"], [])
                self.assertIsNone(report["output"]["data"])

    def test_readme_describes_the_cycle(self):
        sp.create_plugin(self.root, "avec_readme", "output", "both", template="data")

        readme = sp.read_plugin_file(self.root, "avec_readme", "README.md")

        self.assertIn("Valider", readme)
        self.assertIn("Tester", readme)
        self.assertIn("Activer", readme)

    def test_incompatible_template_and_target_are_refused(self):
        for target, template in (
            ("llm2", "fetch"),
            ("output", "hits"),
            ("scraper", "passages"),
            ("llm1", "data"),
        ):
            with self.subTest(target=target, template=template):
                with self.assertRaises(ValueError) as caught:
                    sp.create_plugin(
                        self.root,
                        f"essai_{template}",
                        target,
                        "both",
                        template=template,
                    )
                self.assertIn("gabarit", str(caught.exception))
        self.assertFalse((self.root / "essai_fetch").exists())

    def test_render_writes_nothing(self):
        rendered = sp.render_plugin_template("output", "both", "data", "apercu")

        self.assertIn("class Plugin:", rendered["plugin_py"])
        self.assertEqual(rendered["manifest"]["api_version"], sp.API_VERSION)
        self.assertEqual(rendered["template"], "data")
        self.assertFalse((self.root / "apercu").exists())


class ApiVersionTests(TempRootTestCase):
    def test_absent_api_version_is_the_current_contract(self):
        write_plugin(self.root, "ancien", VALID_PLUGIN.format(name="ancien"))

        plugin, errors = sp.load_plugin("ancien", root=self.root)

        self.assertIsNotNone(plugin, errors)
        self.assertEqual(sp.describe_plugin(self.root, "ancien")["api_version"], 1)

    def test_future_api_version_is_refused_at_load_with_a_clear_reason(self):
        write_plugin(
            self.root,
            "futur",
            VALID_PLUGIN.format(name="futur"),
            api_version=99,
        )

        plugin, errors = sp.load_plugin("futur", root=self.root)

        self.assertIsNone(plugin)
        self.assertIn("api_version 99", errors[0])
        self.assertIn("non prise en charge", errors[0])
        validation = sp.validate_plugin_folder(self.root, "futur")
        self.assertFalse(validation["ok"])

    def test_non_integer_api_version_is_refused(self):
        write_plugin(
            self.root, "flou", VALID_PLUGIN.format(name="flou"), api_version="1"
        )

        plugin, errors = sp.load_plugin("flou", root=self.root)

        self.assertIsNone(plugin)
        self.assertIn("api_version doit être un entier", errors[0])

    def test_created_manifest_declares_the_contract_version(self):
        sp.create_plugin(self.root, "declare", "output", "both")

        manifest = json.loads(
            sp.read_plugin_file(self.root, "declare", "manifest.json")
        )

        self.assertEqual(manifest["api_version"], sp.API_VERSION)


class ValidationWithoutExecutionTests(TempRootTestCase):
    def test_validation_does_not_import_the_plugin(self):
        write_plugin(self.root, "casse", BROKEN_IMPORT_PLUGIN.format(name="casse"))

        report = sp.validate_plugin_folder(self.root, "casse")

        self.assertTrue(report["ok"], report["errors"])
        # le test, lui, exécute le code : l'erreur d'import devient une erreur
        sp.set_plugin_enabled(self.root, "casse", True)
        tested = sp.test_plugin("casse", root=self.root, brief="un brief")
        self.assertFalse(tested["ok"])
        self.assertIn("import interdit", " ".join(tested["errors"]))

    def test_syntax_error_is_reported_with_its_line(self):
        write_plugin(self.root, "syntaxe", "class Plugin(:\n")

        report = sp.validate_plugin_folder(self.root, "syntaxe")

        self.assertFalse(report["ok"])
        self.assertIn("syntaxe invalide", report["errors"][0])

    def test_missing_entry_point_attribute_is_reported(self):
        write_plugin(
            self.root,
            "sans_classe",
            '"""Rien."""\n\nVALUE = 1\n',
            entry_point="plugin:Absent",
        )

        report = sp.validate_plugin_folder(self.root, "sans_classe")

        self.assertFalse(report["ok"])
        self.assertIn("absent de plugin.py", report["errors"][0])

    def test_entry_point_must_target_plugin_module(self):
        write_plugin(
            self.root,
            "autre_module",
            BROKEN_IMPORT_PLUGIN.format(name="autre_module"),
            entry_point="ailleurs:Plugin",
        )

        report = sp.validate_plugin_folder(self.root, "autre_module")

        self.assertFalse(report["ok"])
        self.assertIn("plugin:<attribut>", report["errors"][0])

    def test_unknown_plugin_is_an_error_not_an_exception(self):
        report = sp.validate_plugin_folder(self.root, "inconnu")

        self.assertFalse(report["ok"])
        self.assertIn("dossier introuvable", report["errors"][0])

    def test_search_must_be_async(self):
        """Le chargeur attend une coroutine : une méthode synchrone est refusée."""
        write_plugin(
            self.root,
            "synchrone",
            VALID_PLUGIN.format(name="synchrone").replace(
                "    async def search(", "    def search("
            ),
        )

        report = sp.validate_plugin_folder(self.root, "synchrone")

        self.assertFalse(report["ok"])
        self.assertTrue(any("async def" in item for item in report["errors"]))

    def test_a_class_without_search_is_refused(self):
        write_plugin(
            self.root,
            "sans_recherche",
            VALID_PLUGIN.format(name="sans_recherche").replace(
                "    async def search(", "    async def fetch("
            ),
        )

        report = sp.validate_plugin_folder(self.root, "sans_recherche")

        self.assertFalse(report["ok"])
        self.assertTrue(any("`search` absente" in item for item in report["errors"]))

    def test_forbidden_calls_are_refused(self):
        """Un plugin lit les pages par ``services.fetch_url``, pas le processus."""
        write_plugin(
            self.root,
            "dangereux",
            """
import subprocess

from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "dangereux"
    target = "output"
    uses = "both"

    async def search(self, ctx):
        subprocess.run(["ls"])
        return PluginOutput(data={"ok": True})
""",
        )

        report = sp.validate_plugin_folder(self.root, "dangereux")

        self.assertFalse(report["ok"])
        self.assertTrue(any("appel interdit" in item for item in report["errors"]))

    def test_a_missing_PluginOutput_is_only_a_warning(self):
        """Le contrat de sortie ne se vérifie qu'à l'exécution : c'est un doute."""
        write_plugin(
            self.root,
            "muet",
            """
class Plugin:
    name = "muet"
    target = "output"
    uses = "both"

    async def search(self, ctx):
        return None
""",
        )

        report = sp.validate_plugin_folder(self.root, "muet")

        self.assertTrue(report["ok"], report["errors"])
        self.assertTrue(
            any("PluginOutput" in item for item in report["warnings"]), report
        )

    def test_validation_never_claims_an_import_is_available(self):
        """Un import indisponible n'est pas condamné ici : il se voit au test."""
        report_root = write_plugin(
            self.root,
            "import_absent",
            VALID_PLUGIN.format(name="import_absent").replace(
                "from brained_search.search_plugins import PluginOutput",
                "from brained_search.search_plugins import PluginOutput\n"
                "import librairie_qui_nexiste_pas",
            ),
        )
        self.assertTrue(report_root.is_dir())

        report = sp.validate_plugin_folder(self.root, "import_absent")

        self.assertTrue(report["ok"], report["errors"])

    def test_missing_description_and_config_are_warnings(self):
        base = write_plugin(self.root, "nu", VALID_PLUGIN.format(name="nu"))
        self.assertTrue(base.is_dir())

        report = sp.validate_plugin_folder(self.root, "nu")

        self.assertTrue(report["ok"], report["errors"])
        self.assertTrue(any("description" in item for item in report["warnings"]))
        self.assertTrue(
            any("config.toml absent" in item for item in report["warnings"])
        )
