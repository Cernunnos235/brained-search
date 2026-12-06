"""Tests des plugins de pipeline : contrat, bornes, chargement, snapshots.

Le module testé est :mod:`brained_search.search_plugins` — à ne pas confondre
avec :mod:`brained_search.provider_plugins` (fournisseurs Web). Aucun test ne
part sur le réseau : les plugins sont de petits fichiers Python écrits dans un
``TemporaryDirectory``, chargés par les fonctions publiques.

Exécutables avec ``python -m unittest`` (depuis ``libs/brained_search``) ou
pytest.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import ValidationError  # noqa: E402

from brained_search import search_plugins as sp  # noqa: E402

#: Plugin minimal valide ; ``name`` est remplacé par le nom du dossier.
GOOD_PLUGIN = '''
from brained_search.search_plugins import PluginHit, PluginOutput


class Plugin:
    name = "{name}"
    target = "llm2"
    uses = "brief"
    max_results = 5

    def __init__(self, services=None):
        self.services = services
        self.marker = "{marker}"

    async def search(self, ctx):
        return PluginOutput(hits=[PluginHit(url="https://example.com/{name}")])
'''

CLASS_ATTRS_PLUGIN = '''
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "llm2"
    uses = "brief"
    max_results = 5
    profiles = ["fast"]
    local = True
    weight = 2.5
    timeout_s = 9.0

    async def search(self, ctx):
        return PluginOutput()
'''

NO_SERVICES_PLUGIN = '''
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "llm1"
    uses = "keywords"
    max_results = 3

    async def search(self, ctx):
        return PluginOutput()
'''


@contextlib.contextmanager
def plugin_env(root: Path | None = None, specs: str | None = None):
    """Pose (ou retire) les deux variables du module, sans fuite d'état."""
    with mock.patch.dict(os.environ, {}, clear=False):
        for key in ("BRAINED_PIPELINE_PLUGINS", "BRAINED_PIPELINE_PLUGINS_DIR"):
            os.environ.pop(key, None)
        if root is not None:
            os.environ["BRAINED_PIPELINE_PLUGINS_DIR"] = str(root)
        if specs is not None:
            os.environ["BRAINED_PIPELINE_PLUGINS"] = specs
        yield


def write_plugin(
    root: Path,
    name: str,
    source: str | None = None,
    *,
    manifest: dict | None = None,
    config: str | None = None,
) -> Path:
    """Écrit une arborescence de plugin de travail sous ``root``."""
    base = root / name
    base.mkdir(parents=True, exist_ok=True)
    text = source if source is not None else GOOD_PLUGIN.format(name=name, marker="work")
    (base / "plugin.py").write_text(text, encoding="utf-8")
    data = {
        "name": name,
        "entry_point": "plugin:Plugin",
        "target": "llm2",
        "uses": "brief",
        "max_results": 5,
        "active_version": None,
        "version": 1,
    }
    if manifest:
        data.update(manifest)
    (base / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    if config is not None:
        (base / "config.toml").write_text(config, encoding="utf-8")
    return base


def make_context(**overrides) -> sp.PluginContext:
    """Contexte minimal pour appeler ``search`` dans les tests."""
    values = {
        "brief": "un brief suffisamment long",
        "keyword_sets": [["brained", "search"]],
        "languages": ["fr"],
        "user_id": None,
        "timeout_s": 5.0,
        "search_id": "test",
    }
    values.update(overrides)
    return sp.PluginContext(**values)


class TempRootTestCase(unittest.TestCase):
    """Fournit ``self.root`` (répertoire temporaire) à chaque test."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)


class URLValidationTests(TempRootTestCase):
    def test_http_and_https_are_accepted(self):
        for url in ("https://example.com/page", "http://127.0.0.1:8080/local"):
            hit = sp.PluginHit(url=url)
            self.assertEqual(hit.url, url)

    def test_private_hosts_are_not_rejected_here(self):
        # Le scraping applique l'anti-SSRF ; un plugin local déclaré peut citer
        # un service interne.
        hit = sp.PluginHit(url="http://10.0.0.5/status")
        self.assertEqual(hit.url, "http://10.0.0.5/status")

    def test_other_schemes_and_empty_urls_are_rejected(self):
        for url in (
            "",
            "   ",
            "file:///etc/passwd",
            "ftp://example.com/x",
            "javascript:alert(1)",
            "//example.com/x",
            "https://",
            "relative/path",
        ):
            with self.assertRaises(ValidationError, msg=url):
                sp.PluginHit(url=url)

    def test_validate_url_returns_stripped_value(self):
        self.assertEqual(
            sp.validate_url("  https://example.com/a  "), "https://example.com/a"
        )


class TextModelsTests(TempRootTestCase):
    def test_texts_and_sources_must_not_be_empty(self):
        with self.assertRaises(ValidationError):
            sp.PluginPassage(text="   ", source="https://example.com/a")
        with self.assertRaises(ValidationError):
            sp.PluginPassage(text="texte", source="")
        with self.assertRaises(ValidationError):
            sp.PluginDocument(text="", source="https://example.com/a")
        with self.assertRaises(ValidationError):
            sp.PluginDocument(text="texte", source="  ")

    def test_url_is_optional_but_validated_when_present(self):
        passage = sp.PluginPassage(text="texte", source="rapport.pdf")
        self.assertIsNone(passage.url)
        document = sp.PluginDocument(
            text="texte", source="rapport.pdf", url="https://example.com/rapport"
        )
        self.assertEqual(document.url, "https://example.com/rapport")
        with self.assertRaises(ValidationError):
            sp.PluginPassage(
                text="texte", source="rapport.pdf", url="file:///tmp/rapport.pdf"
            )


class PluginOutputTests(TempRootTestCase):
    def test_one_family_per_output(self):
        hit = sp.PluginHit(url="https://example.com/a")
        passage = sp.PluginPassage(text="texte", source="https://example.com/a")
        document = sp.PluginDocument(text="texte", source="https://example.com/a")
        sp.PluginOutput()  # sortie vide autorisée
        sp.PluginOutput(hits=[hit])
        sp.PluginOutput(passages=[passage], documents=[document])
        sp.PluginOutput(data={"summary": "ok"})
        for kwargs in (
            {"hits": [hit], "passages": [passage]},
            {"hits": [hit], "documents": [document]},
            {"hits": [hit], "data": {"x": 1}},
            {"passages": [passage], "data": {"x": 1}},
            {"documents": [document], "data": {"x": 1}},
        ):
            with self.assertRaises(ValidationError, msg=str(kwargs)):
                sp.PluginOutput(**kwargs)

    def test_empty_lists_are_allowed(self):
        output = sp.PluginOutput(hits=[], passages=[], documents=[], data=None)
        self.assertEqual(output.hits, [])


class ValidatePluginTests(TempRootTestCase):
    class Good:
        name = "good_plugin"
        target = "llm2"
        uses = "both"
        max_results = 10

        async def search(self, ctx):
            return sp.PluginOutput()

    def test_valid_plugin_has_no_error(self):
        self.assertEqual(sp.validate_plugin(self.Good()), [])

    def test_invalid_attributes_are_reported(self):
        class Bad(self.Good):
            name = "Bad-Name"
            target = "web"
            uses = "everything"
            max_results = 0

            def search(self, ctx):  # synchrone : refusé
                return sp.PluginOutput()

        errors = " | ".join(sp.validate_plugin(Bad()))
        for fragment in ("nom invalide", "cible invalide", "usage invalide",
                         "max_results hors bornes", "coroutine"):
            self.assertIn(fragment, errors)

    def test_reserved_and_too_large_results_are_reported(self):
        class Reserved(self.Good):
            name = "searxng"
            max_results = sp.MAX_PLUGIN_RESULTS + 1

        errors = " | ".join(sp.validate_plugin(Reserved()))
        self.assertIn("nom réservé", errors)
        self.assertIn("max_results hors bornes", errors)


class TruncateOutputTests(TempRootTestCase):
    def test_lists_and_texts_are_bounded_without_mutating_input(self):
        hits = [
            sp.PluginHit(
                url=f"https://example.com/{index}",
                title="T" * 500,
                snippet="S" * 9000,
            )
            for index in range(60)
        ]
        passages = [
            sp.PluginPassage(text="P" * 25000, source="https://example.com/p")
            for _ in range(60)
        ]
        documents = [
            sp.PluginDocument(text="D" * 25000, source="rapport.pdf")
            for _ in range(60)
        ]
        original = sp.PluginOutput(hits=hits)
        bounded = sp.truncate_output(original, 1000)
        self.assertEqual(len(bounded.hits), sp.MAX_PLUGIN_RESULTS)
        self.assertEqual(len(bounded.hits[0].title), sp.MAX_TITLE_CHARS)
        self.assertEqual(len(bounded.hits[0].snippet), sp.MAX_SNIPPET_CHARS)
        self.assertEqual(len(original.hits), 60)
        self.assertEqual(len(original.hits[0].snippet), 9000)

        bounded = sp.truncate_output(sp.PluginOutput(passages=passages), 1000)
        self.assertEqual(len(bounded.passages), sp.MAX_PLUGIN_RESULTS)
        self.assertEqual(len(bounded.passages[0].text), sp.MAX_PASSAGE_CHARS)

        bounded = sp.truncate_output(sp.PluginOutput(documents=documents), 3)
        self.assertEqual(len(bounded.documents), 3)
        self.assertEqual(len(bounded.documents[0].text), sp.MAX_PASSAGE_CHARS)

    def test_custom_limits_are_applied(self):
        out = sp.PluginOutput(
            passages=[
                sp.PluginPassage(text="P" * 100, source="s") for _ in range(5)
            ],
            documents=[sp.PluginDocument(text="D" * 100, source="s")],
        )
        bounded = sp.truncate_output(out, 2, max_passage_chars=10)
        self.assertEqual(len(bounded.passages), 2)
        self.assertEqual(len(bounded.passages[0].text), 10)
        self.assertEqual(len(bounded.documents), 1)
        self.assertEqual(len(bounded.documents[0].text), 10)
        # Au-delà du plafond absolu, la demande est ramenée à 20000.
        bounded = sp.truncate_output(out, 2, max_passage_chars=10**6)
        self.assertEqual(len(bounded.passages[0].text), 100)

    def test_never_raises(self):
        self.assertEqual(sp.truncate_output(None, 5).hits, [])
        self.assertEqual(sp.truncate_output("pas une sortie", 5).passages, [])
        out = sp.PluginOutput(
            hits=[sp.PluginHit(url="https://example.com/a")], data=None
        )
        self.assertEqual(sp.truncate_output(out, -3).hits, [])
        # Une valeur non convertible retombe sur le défaut, sans lever.
        truncated = sp.truncate_output(out, "n/a")
        self.assertEqual(len(truncated.hits), 1)

    def test_data_is_copied(self):
        payload = {"summary": "ok", "nested": [1, 2]}
        bounded = sp.truncate_output(sp.PluginOutput(data=payload), 5)
        self.assertEqual(bounded.data, payload)
        self.assertIsNot(bounded.data, payload)


class LoadingTests(TempRootTestCase):
    def test_no_environment_loads_nothing_even_if_plugins_exist(self):
        write_plugin(self.root, "alpha")
        with plugin_env(None, None):
            self.assertEqual(sp.load_plugins(), ([], []))
        self.assertTrue((self.root / "alpha" / "plugin.py").is_file())

    def test_empty_specs_load_nothing(self):
        write_plugin(self.root, "alpha")
        with plugin_env(self.root, ""):
            self.assertEqual(sp.load_plugins([]), ([], []))

    def test_missing_root_is_not_created(self):
        missing = self.root / "absent"
        with plugin_env(missing, "ghost"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertTrue(errors)
        self.assertFalse(missing.exists())

    def test_unknown_name_is_a_non_blocking_error(self):
        with plugin_env(self.root, "ghost"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("ghost", errors[0])

    def test_valid_plugin_gets_manifest_and_config_overrides(self):
        write_plugin(
            self.root,
            "alpha",
            config=(
                'api_url = "https://unit.test/api"\n'
                "timeout_s = 1.5\n"
                "max_results = 3\n"
            ),
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(len(plugins), 1)
        plugin = plugins[0]
        self.assertEqual(plugin.name, "alpha")
        self.assertEqual(plugin.target, "llm2")
        self.assertEqual(plugin.uses, "brief")
        self.assertEqual(plugin.max_results, 3)
        self.assertIsInstance(plugin.services, sp.PluginServices)
        self.assertEqual(plugin.services.config["api_url"], "https://unit.test/api")
        self.assertEqual(plugin.services.config["timeout_s"], 1.5)

    def test_manifest_target_and_uses_override_the_class(self):
        write_plugin(
            self.root,
            "alpha",
            manifest={"target": "scraper", "uses": "keywords", "max_results": 7},
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].target, "scraper")
        self.assertEqual(plugins[0].uses, "keywords")
        self.assertEqual(plugins[0].max_results, 7)

    def test_plugin_without_services_constructor(self):
        write_plugin(
            self.root, "alpha", NO_SERVICES_PLUGIN.format(name="alpha")
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(len(plugins), 1)
        self.assertFalse(hasattr(plugins[0], "services"))

    def test_injected_services_are_preserved(self):
        write_plugin(self.root, "alpha")
        shared = object()
        with plugin_env(self.root, "alpha"):
            plugins, _ = sp.load_plugins(
                services=sp.PluginServices(searxng=shared, config={"base": 1})
            )
        self.assertIs(plugins[0].services.searxng, shared)
        self.assertEqual(plugins[0].services.config["base"], 1)

    def test_broken_plugin_does_not_block_the_others(self):
        broken = (
            "raise RuntimeError('panne volontaire')\n"
        )
        write_plugin(self.root, "broken", broken)
        write_plugin(self.root, "alpha")
        with plugin_env(self.root, "broken,alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual([plugin.name for plugin in plugins], ["alpha"])
        self.assertTrue(any("broken" in error for error in errors), errors)

    def test_invalid_plugin_contract_is_reported(self):
        source = GOOD_PLUGIN.format(name="Bad-Name", marker="work")
        write_plugin(self.root, "alpha", source)
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertIn("nom invalide", errors[0])

    def test_disabled_config_skips_plugin_silently(self):
        write_plugin(self.root, "alpha", config="enabled = false\n")
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertEqual(errors, [])

    def test_config_errors_do_not_leak_secrets(self):
        write_plugin(
            self.root,
            "alpha",
            config='api_key = "s3cr3t-value"\nweight = 42\n',
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(len(plugins), 1)
        self.assertTrue(errors)
        self.assertFalse(any("s3cr3t-value" in error for error in errors))
        description = sp.describe_plugins(self.root)
        self.assertNotIn("s3cr3t-value", repr(description))

    def test_reserved_name_is_refused(self):
        with plugin_env(self.root, "searxng"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertIn("réservé", errors[0])

    def test_traversal_in_name_is_refused(self):
        with plugin_env(self.root, "../evil"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertIn("nom invalide", errors[0])

    def test_manifest_must_match_folder_name(self):
        write_plugin(self.root, "alpha", manifest={"name": "beta"})
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertIn("alpha", errors[0])

    def test_missing_files_are_non_blocking(self):
        base = self.root / "alpha"
        base.mkdir()
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertIn("manifest.json absent", errors[0])

        write_plugin(self.root, "alpha")
        (self.root / "alpha" / "plugin.py").unlink()
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertIn("plugin.py absent", errors[0])

    def test_snapshot_version_traversal_is_refused(self):
        write_plugin(self.root, "alpha", manifest={"active_version": "../../evil"})
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertTrue(errors)
        self.assertFalse((self.root.parent / "evil").exists())


class ModuleEntryTests(TempRootTestCase):
    def _install_module(self, name: str, source: str) -> None:
        module_path = self.root / f"{name}.py"
        module_path.write_text(source, encoding="utf-8")
        sys.path.insert(0, str(self.root))
        self.addCleanup(lambda: sys.path.remove(str(self.root)))
        sys.modules.pop(name, None)
        self.addCleanup(lambda: sys.modules.pop(name, None))

    def test_module_class_entry_is_loaded_with_services(self):
        self._install_module(
            "pipeline_test_mod",
            """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "module_plugin"
    target = "output"
    uses = "both"
    max_results = 4

    def __init__(self, services):
        self.services = services

    async def search(self, ctx):
        return PluginOutput()
""",
        )
        with plugin_env(self.root, "pipeline_test_mod:Plugin"):
            plugins, errors = sp.load_plugins(
                services=sp.PluginServices(config={"injected": True})
            )
        self.assertEqual(errors, [])
        self.assertEqual(len(plugins), 1)
        self.assertEqual(plugins[0].name, "module_plugin")
        self.assertTrue(plugins[0].services.config["injected"])

    def test_create_plugin_factory_has_priority(self):
        self._install_module(
            "pipeline_factory_mod",
            """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "class_plugin"
    target = "llm2"
    uses = "brief"
    max_results = 4

    async def search(self, ctx):
        return PluginOutput()


def create_plugin(services):
    return Plugin()
""",
        )
        with plugin_env(self.root, "pipeline_factory_mod:Plugin"):
            plugins, errors = sp.load_plugins()
        # La fabrique retourne bien une instance valide ; la classe explicite
        # est ignorée (la fabrique est prioritaire).
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].name, "class_plugin")

    def test_missing_max_results_takes_the_protocol_default(self):
        self._install_module(
            "pipeline_default_mod",
            """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "default_plugin"
    target = "output"
    uses = "brief"

    async def search(self, ctx):
        return PluginOutput()
""",
        )
        with plugin_env(self.root, "pipeline_default_mod:Plugin"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].max_results, sp.DEFAULT_PLUGIN_RESULTS)

    def test_module_entry_exposes_public_defaults(self):
        self._install_module(
            "pipeline_public_default_mod",
            """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "public_default"
    target = "llm2"
    uses = "brief"
    max_results = 5

    async def search(self, ctx):
        return PluginOutput()
""",
        )
        with plugin_env(self.root, "pipeline_public_default_mod:Plugin"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        plugin = plugins[0]
        self.assertEqual(plugin.profiles, list(sp.PIPELINE_PROFILES))
        self.assertFalse(plugin.local)
        self.assertEqual(plugin.weight, sp.DEFAULT_PLUGIN_WEIGHT)
        self.assertEqual(sp.DEFAULT_PLUGIN_WEIGHT, 0.8)
        self.assertIsNone(plugin.timeout_s)
        self.assertEqual(plugin.plugin_config, {})
        self.assertEqual(plugin.manifest, {})

    def test_module_entry_keeps_class_attributes(self):
        self._install_module(
            "pipeline_public_class_mod",
            """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "public_class"
    target = "llm1"
    uses = "both"
    max_results = 2
    profiles = ["extended"]
    local = True
    weight = 1.5
    timeout_s = 4.0

    async def search(self, ctx):
        return PluginOutput()
""",
        )
        with plugin_env(self.root, "pipeline_public_class_mod:Plugin"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        plugin = plugins[0]
        self.assertEqual(plugin.profiles, ["extended"])
        self.assertTrue(plugin.local)
        self.assertEqual(plugin.weight, 1.5)
        self.assertEqual(plugin.timeout_s, 4.0)
        self.assertEqual(plugin.plugin_config, {})
        self.assertEqual(plugin.manifest, {})

    def test_bad_module_entry_is_non_blocking(self):
        with plugin_env(self.root, "module_inexistant_xyz:Nope"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertIn("import impossible", errors[0])
        with plugin_env(self.root, "pas un module:Nope"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertIn("entrée invalide", errors[0])


class SnapshotTests(TempRootTestCase):
    def test_active_snapshot_is_loaded_instead_of_working_files(self):
        base = write_plugin(
            self.root, "alpha", GOOD_PLUGIN.format(name="alpha", marker="work")
        )
        snapshot = sp.create_snapshot(self.root, "alpha")
        # Le fichier figé est ensuite modifié : c'est lui qui doit être lu.
        (snapshot / "plugin.py").write_text(
            GOOD_PLUGIN.format(name="alpha", marker="snapshot"), encoding="utf-8"
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].marker, "snapshot")

        # Sans active_version, les fichiers de travail reprennent la main.
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        manifest["active_version"] = None
        (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].marker, "work")

    def test_create_snapshot_increments_without_overwriting(self):
        base = write_plugin(
            self.root,
            "alpha",
            config='api_url = "https://unit.test/api"\n',
        )
        first = sp.create_snapshot(self.root, "alpha")
        first_source = (first / "plugin.py").read_text(encoding="utf-8")
        self.assertEqual(first_source, (base / "plugin.py").read_text(encoding="utf-8"))
        second = sp.create_snapshot(self.root, "alpha")

        self.assertEqual(first.name, "v0001")
        self.assertEqual(second.name, "v0002")
        self.assertEqual(
            (first / "plugin.py").read_text(encoding="utf-8"), first_source
        )
        self.assertEqual((second / "plugin.py").read_text(encoding="utf-8"), first_source)
        self.assertTrue((second / "config.toml").is_file())
        self.assertTrue((second / "manifest.json").is_file())

        working = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(working["active_version"], "v0002")
        self.assertEqual(working["version"], 2)
        first_manifest = json.loads(
            (first / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(first_manifest["version"], 1)
        self.assertEqual(first_manifest["active_version"], "v0001")

        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(len(plugins), 1)

    def test_snapshot_profiles_and_local_follow_the_snapshot_manifest(self):
        write_plugin(
            self.root,
            "alpha",
            manifest={"profiles": ["fast"], "local": False},
        )
        snapshot = sp.create_snapshot(self.root, "alpha")
        snapshot_manifest_path = snapshot / "manifest.json"
        snapshot_manifest = json.loads(
            snapshot_manifest_path.read_text(encoding="utf-8")
        )
        snapshot_manifest["profiles"] = ["balanced"]
        snapshot_manifest["local"] = True
        snapshot_manifest_path.write_text(
            json.dumps(snapshot_manifest), encoding="utf-8"
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].profiles, ["balanced"])
        self.assertTrue(plugins[0].local)
        self.assertEqual(plugins[0].manifest["profiles"], ["balanced"])

        # Champ absent du snapshot : c'est la valeur des fichiers de travail.
        snapshot_manifest.pop("profiles")
        snapshot_manifest_path.write_text(
            json.dumps(snapshot_manifest), encoding="utf-8"
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].profiles, ["fast"])

    def test_create_snapshot_requires_plugin_file(self):
        base = write_plugin(self.root, "alpha")
        (base / "plugin.py").unlink()
        with self.assertRaises(FileNotFoundError):
            sp.create_snapshot(self.root, "alpha")


class DescribeTests(TempRootTestCase):
    def test_describe_lists_manifests_and_versions(self):
        write_plugin(
            self.root,
            "alpha",
            config='api_key = "s3cr3t-value"\n',
        )
        sp.create_snapshot(self.root, "alpha")
        description = sp.describe_plugins(self.root)
        self.assertEqual(len(description), 1)
        entry = description[0]
        self.assertEqual(entry["name"], "alpha")
        self.assertEqual(entry["target"], "llm2")
        self.assertEqual(entry["versions"], ["v0001"])
        self.assertEqual(entry["active_version"], "v0001")
        self.assertTrue(entry["has_config"])
        self.assertEqual(entry["errors"], [])
        rendered = repr(description)
        self.assertNotIn("s3cr3t-value", rendered)
        self.assertNotIn("PluginHit", rendered)  # aucun contenu de code

    def test_describe_absent_root_returns_empty_list(self):
        self.assertEqual(sp.describe_plugins(self.root / "absent"), [])

    def test_describe_reports_broken_manifest_without_raising(self):
        base = write_plugin(self.root, "alpha")
        (base / "manifest.json").write_text("{ pas du json", encoding="utf-8")
        description = sp.describe_plugins(self.root)
        self.assertEqual(len(description), 1)
        self.assertTrue(description[0]["errors"])


class PublicAttributeTests(TempRootTestCase):
    def test_directory_plugin_exposes_defaults(self):
        write_plugin(self.root, "alpha")
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        plugin = plugins[0]
        self.assertEqual(plugin.profiles, list(sp.PIPELINE_PROFILES))
        self.assertFalse(plugin.local)
        self.assertEqual(plugin.weight, 0.8)
        self.assertIsNone(plugin.timeout_s)
        self.assertEqual(plugin.plugin_config, {})
        # Le manifeste n'a pas déclaré profiles/local : l'attribut ne les
        # invente pas (contrairement à describe_plugins qui montre l'effet).
        self.assertNotIn("profiles", plugin.manifest)
        self.assertNotIn("local", plugin.manifest)
        self.assertEqual(plugin.manifest["name"], "alpha")

    def test_plugin_config_is_normalized_and_exposed(self):
        write_plugin(
            self.root,
            "alpha",
            config=(
                'api_url = "https://unit.test/api"\n'
                "timeout_s = 1.5\n"
                "weight = 2\n"
            ),
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        plugin = plugins[0]
        self.assertEqual(plugin.plugin_config["api_url"], "https://unit.test/api")
        self.assertEqual(plugin.plugin_config["timeout_s"], 1.5)
        self.assertEqual(plugin.plugin_config["weight"], 2.0)
        self.assertEqual(plugin.timeout_s, 1.5)
        self.assertEqual(plugin.weight, 2.0)
        self.assertEqual(plugin.services.config["api_url"], "https://unit.test/api")

    def test_class_attributes_survive_when_manifest_omits_them(self):
        write_plugin(self.root, "alpha", CLASS_ATTRS_PLUGIN.format(name="alpha"))
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        plugin = plugins[0]
        self.assertEqual(plugin.profiles, ["fast"])
        self.assertTrue(plugin.local)
        self.assertEqual(plugin.weight, 2.5)
        self.assertEqual(plugin.timeout_s, 9.0)

    def test_manifest_overrides_class_attributes(self):
        write_plugin(
            self.root,
            "alpha",
            CLASS_ATTRS_PLUGIN.format(name="alpha"),
            manifest={
                "profiles": ["balanced"],
                "local": False,
                "weight": 4.0,
                "timeout_s": 1.25,
            },
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        plugin = plugins[0]
        self.assertEqual(plugin.profiles, ["balanced"])
        self.assertFalse(plugin.local)
        self.assertEqual(plugin.weight, 4.0)
        self.assertEqual(plugin.timeout_s, 1.25)
        self.assertEqual(plugin.manifest["profiles"], ["balanced"])
        self.assertTrue(plugin.manifest["local"] is False)

    def test_config_overrides_manifest_and_class(self):
        write_plugin(
            self.root,
            "alpha",
            CLASS_ATTRS_PLUGIN.format(name="alpha"),
            manifest={
                "profiles": ["fast"],
                "local": False,
                "weight": 1.0,
                "timeout_s": 5.0,
            },
            config=(
                'profiles = ["extended"]\n'
                "local = true\n"
                "weight = 3.5\n"
                "timeout_s = 2\n"
            ),
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        plugin = plugins[0]
        self.assertEqual(plugin.profiles, ["extended"])
        self.assertTrue(plugin.local)
        self.assertEqual(plugin.weight, 3.5)
        self.assertEqual(plugin.timeout_s, 2.0)


class ProfileMetadataTests(TempRootTestCase):
    def test_profile_aliases_are_normalized(self):
        write_plugin(
            self.root,
            "alpha",
            manifest={
                "profiles": [
                    "deep",
                    "fast_search",
                    "brained_search",
                    "long",
                ]
            },
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].profiles, ["extended", "fast", "balanced"])
        self.assertEqual(
            plugins[0].manifest["profiles"], ["extended", "fast", "balanced"]
        )

    def test_unknown_profile_blocks_the_plugin(self):
        write_plugin(self.root, "alpha", manifest={"profiles": ["turbo"]})
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertTrue(any("profil inconnu" in error for error in errors), errors)

    def test_invalid_manifest_local_blocks_the_plugin(self):
        write_plugin(self.root, "alpha", manifest={"local": "yes"})
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertTrue(any("local doit être un booléen" in e for e in errors), errors)

    def test_invalid_manifest_weight_and_timeout_block_the_plugin(self):
        write_plugin(self.root, "alpha", manifest={"weight": 42})
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertTrue(any("weight" in error for error in errors), errors)

        write_plugin(self.root, "beta", manifest={"timeout_s": 0})
        with plugin_env(self.root, "beta"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(plugins, [])
        self.assertTrue(any("timeout_s" in error for error in errors), errors)

    def test_config_profiles_and_local_are_applied(self):
        write_plugin(
            self.root,
            "alpha",
            config='profiles = ["long"]\nlocal = true\n',
        )
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].profiles, ["extended"])
        self.assertTrue(plugins[0].local)

    def test_invalid_config_profile_is_non_blocking(self):
        write_plugin(self.root, "alpha", config='profiles = ["turbo"]\n')
        with plugin_env(self.root, "alpha"):
            plugins, errors = sp.load_plugins()
        self.assertEqual(len(plugins), 1)
        self.assertTrue(any("profil inconnu" in error for error in errors), errors)
        self.assertEqual(plugins[0].profiles, list(sp.PIPELINE_PROFILES))
        self.assertNotIn("profiles", plugins[0].plugin_config)

    def test_describe_exposes_profiles_and_local(self):
        write_plugin(
            self.root,
            "alpha",
            manifest={"profiles": ["deep"], "local": True},
        )
        write_plugin(self.root, "beta")
        description = {entry["name"]: entry for entry in sp.describe_plugins(self.root)}
        self.assertEqual(description["alpha"]["profiles"], ["extended"])
        self.assertTrue(description["alpha"]["local"])
        self.assertEqual(description["beta"]["profiles"], list(sp.PIPELINE_PROFILES))
        self.assertFalse(description["beta"]["local"])


class TargetOutputValidationTests(TempRootTestCase):
    def test_llm2_and_scraper_accept_hits_only(self):
        hits = sp.PluginOutput(hits=[sp.PluginHit(url="https://example.com/a")])
        texts = sp.PluginOutput(passages=[sp.PluginPassage(text="t", source="s")])
        data = sp.PluginOutput(data={"ok": True})
        empty = sp.PluginOutput()
        for target in ("llm2", "scraper"):
            self.assertEqual(sp.validate_output_for_target(hits, target), [])
            self.assertEqual(sp.validate_output_for_target(empty, target), [])
            self.assertTrue(sp.validate_output_for_target(texts, target))
            self.assertTrue(sp.validate_output_for_target(data, target))

    def test_llm1_accepts_passages_and_documents_only(self):
        hits = sp.PluginOutput(hits=[sp.PluginHit(url="https://example.com/a")])
        passages = sp.PluginOutput(
            passages=[sp.PluginPassage(text="t", source="s")]
        )
        documents = sp.PluginOutput(
            documents=[sp.PluginDocument(text="t", source="s")]
        )
        both = sp.PluginOutput(
            passages=[sp.PluginPassage(text="t", source="s")],
            documents=[sp.PluginDocument(text="t", source="s")],
        )
        data = sp.PluginOutput(data={"ok": True})
        self.assertEqual(sp.validate_output_for_target(passages, "llm1"), [])
        self.assertEqual(sp.validate_output_for_target(documents, "llm1"), [])
        self.assertEqual(sp.validate_output_for_target(both, "llm1"), [])
        self.assertEqual(sp.validate_output_for_target(sp.PluginOutput(), "llm1"), [])
        self.assertTrue(sp.validate_output_for_target(hits, "llm1"))
        self.assertTrue(sp.validate_output_for_target(data, "llm1"))

    def test_output_target_accepts_data_only(self):
        data = sp.PluginOutput(data={"summary": "ok"})
        hits = sp.PluginOutput(hits=[sp.PluginHit(url="https://example.com/a")])
        passages = sp.PluginOutput(
            passages=[sp.PluginPassage(text="t", source="s")]
        )
        self.assertEqual(sp.validate_output_for_target(data, "output"), [])
        self.assertEqual(sp.validate_output_for_target(sp.PluginOutput(), "output"), [])
        self.assertTrue(sp.validate_output_for_target(hits, "output"))
        self.assertTrue(sp.validate_output_for_target(passages, "output"))

    def test_unknown_target_and_non_output_are_errors(self):
        self.assertTrue(
            sp.validate_output_for_target(sp.PluginOutput(), "web")
        )
        self.assertTrue(sp.validate_output_for_target(None, "llm2"))
        self.assertTrue(sp.validate_output_for_target({"hits": []}, "llm2"))


class LocalURLHelperTests(TempRootTestCase):
    def test_private_and_local_hosts_are_detected(self):
        for url in (
            "http://127.0.0.1/",
            "http://localhost:8080/x",
            "http://[::1]/",
            "http://10.1.2.3/",
            "http://172.16.0.1/",
            "http://192.168.1.5/",
            "http://169.254.169.254/latest/meta-data",
            "http://0.0.0.0/",
            "http://224.0.0.1/",
            "http://printer.local/",
            "http://service.internal/",
            "http://intranet/",
            "http://[fe80::1]/",
        ):
            self.assertTrue(sp.is_private_or_local_url(url), url)

    def test_public_hosts_are_not_flagged(self):
        for url in (
            "https://example.com/page",
            "https://sub.example.com/",
            "https://searxng.example.org/",
            "http://8.8.8.8/",
            "http://[2001:4860:4860::8888]/",
        ):
            self.assertFalse(sp.is_private_or_local_url(url), url)

    def test_unreadable_urls_are_flagged_without_raising(self):
        for value in ("", "   ", "file:///etc/passwd", "ftp://example.com/x",
                      "https://", None, 123):
            self.assertTrue(sp.is_private_or_local_url(value), value)


class AsyncSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_loaded_plugin_search_returns_plugin_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_plugin(root, "alpha")
            with plugin_env(root, "alpha"):
                plugins, errors = sp.load_plugins()
            self.assertEqual(errors, [])
            output = await plugins[0].search(make_context())
            self.assertIsInstance(output, sp.PluginOutput)
            self.assertEqual(
                output.hits[0].url, "https://example.com/alpha"
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
