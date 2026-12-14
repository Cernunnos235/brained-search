"""Tests de la gestion des plugins de pipeline : état, réglages, archives.

Couvre l'API publique ajoutée pour l'interface « Resources → Plugins » :
``describe_plugins``/``describe_plugin`` (sans fuite de ``config.toml``),
``set_plugin_enabled``/``set_plugin_config``, ``activate_version``,
``create_plugin``, ``read_plugin_file``/``write_plugin_file``,
``import_plugin_archive``/``export_plugin_archive``, ``delete_snapshot``,
``remove_plugin``, ``load_plugin``/``load_plugins(root=…)`` et ``test_plugin``.

Aucun test ne part sur le réseau : les plugins sont de petits fichiers écrits
dans un ``TemporaryDirectory`` et ``services`` est vide par défaut.
"""

from __future__ import annotations

import inspect
import io
import json
import os
import stat
import sys
import tempfile
import time
import unittest
import zipfile
from collections.abc import Mapping
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import search_plugins as sp  # noqa: E402

#: Plugin ``llm2`` minimal : une URL de test, aucun appel réseau.
HITS_PLUGIN = """
from brained_search.search_plugins import PluginHit, PluginOutput


class Plugin:
    name = "{name}"
    target = "llm2"
    uses = "brief"
    max_results = {max_results}

    async def search(self, ctx):
        return PluginOutput(
            hits=[PluginHit(url=f"https://example.com/{{i}}") for i in range({count})]
        )
"""

#: Plugin ``output`` qui renvoie une donnée JSON et note le contexte reçu.
OUTPUT_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "both"

    def __init__(self, services=None):
        self.services = services
        self.seen = None

    async def search(self, ctx):
        self.seen = ctx
        return PluginOutput(data={{"brief": ctx.brief, "sets": len(ctx.keyword_sets)}})
"""

#: Plugin ``output`` dont la donnée dépasse le plafond de sérialisation.
HUGE_DATA_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "brief"

    async def search(self, ctx):
        return PluginOutput(data={{"blob": "z" * 150000}})
"""

#: Plugin ``output`` qui rend un dictionnaire brut (validé par ``PluginOutput``).
BAD_DICT_PLUGIN = """
class Plugin:
    name = "{name}"
    target = "output"
    uses = "brief"

    async def search(self, ctx):
        return {{"hits": [{{"url": "pas-une-url"}}]}}
"""


#: Plugin bloquant : ``search`` est synchrone.
BLOCKING_PLUGIN = """
import time

from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "llm1"
    uses = "keywords"
    blocking = True

    def search(self, ctx):
        time.sleep(0.01)
        return PluginOutput()
"""

#: Plugin lent (asynchrone) : sert au test de délai.
SLOW_PLUGIN = """
import asyncio

from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "llm1"
    uses = "brief"

    async def search(self, ctx):
        await asyncio.sleep(5)
        return PluginOutput()
"""

#: Plugin qui lève : l'essai doit le rapporter, jamais le propager.
ERROR_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "llm1"
    uses = "brief"

    async def search(self, ctx):
        raise RuntimeError("boum du plugin")
"""

#: Plugin qui ne respecte pas sa cible : ``data`` pour ``llm2``.
BAD_TARGET_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "llm2"
    uses = "brief"

    async def search(self, ctx):
        return PluginOutput(data={{"n": 1}})
"""

#: Plugin dont ``search`` n'est pas une coroutine : contrat invalide.
SYNC_SEARCH_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "llm1"
    uses = "brief"

    def search(self, ctx):
        return PluginOutput()
"""


def write_plugin(
    root: Path,
    name: str,
    source: str | None = None,
    *,
    manifest: dict | None = None,
    config: str | None = None,
    readme: str | None = None,
) -> Path:
    """Écrit une arborescence de plugin de travail sous ``root``."""
    base = root / name
    base.mkdir(parents=True, exist_ok=True)
    text = (
        source
        if source is not None
        else HITS_PLUGIN.format(name=name, max_results=5, count=1)
    )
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
    if readme is not None:
        (base / "README.md").write_text(readme, encoding="utf-8")
    return base


def make_zip(
    entries: Mapping[str, str | bytes], *, symlink: str | None = None
) -> bytes:
    """Construit une archive zip en mémoire (une entrée par nom)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            info = zipfile.ZipInfo(name)
            if symlink is not None and name == symlink:
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(
                info, content.encode("utf-8") if isinstance(content, str) else content
            )
    return buffer.getvalue()


def zip_names(data: bytes) -> dict[str, bytes]:
    """Contenu d'une archive, indexé par nom d'entrée."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {info.filename: archive.read(info) for info in archive.infolist()}


class TempRootTestCase(unittest.TestCase):
    """Fournit ``self.root`` et isole les deux variables du chargeur."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for key in ("BRAINED_PIPELINE_PLUGINS", "BRAINED_PIPELINE_PLUGINS_DIR"):
            os.environ.pop(key, None)
        self.addCleanup(self._env.stop)


class DescribeStateTests(TempRootTestCase):
    def test_enabled_and_files_are_exposed(self):
        write_plugin(self.root, "alpha", config="enabled = false\n")

        (entry,) = [e for e in sp.describe_plugins(self.root) if e["name"] == "alpha"]

        self.assertFalse(entry["enabled"])
        self.assertTrue(entry["has_plugin_py"])
        self.assertEqual(entry["source"], "working")
        self.assertEqual(entry["effective_path"], str(self.root / "alpha"))
        self.assertEqual(entry["versions"], [])
        self.assertEqual(entry["versions_detail"], [])

    def test_active_snapshot_is_the_effective_source(self):
        write_plugin(self.root, "alpha")
        sp.create_snapshot(self.root, "alpha")

        (entry,) = [e for e in sp.describe_plugins(self.root) if e["name"] == "alpha"]

        self.assertEqual(entry["source"], "version")
        self.assertEqual(entry["active_version"], "v0001")
        self.assertEqual(
            entry["effective_path"], str(self.root / "alpha" / "versions" / "v0001")
        )
        self.assertTrue(entry["has_plugin_py"])
        self.assertTrue(entry["has_working_plugin_py"])
        self.assertEqual(len(entry["versions_detail"]), 1)
        self.assertTrue(entry["versions_detail"][0]["active"])

    def test_config_values_are_never_exposed(self):
        write_plugin(
            self.root,
            "alpha",
            config='api_key = "s3cr3t-value"\nenabled = true\n',
        )

        (entry,) = [e for e in sp.describe_plugins(self.root) if e["name"] == "alpha"]

        self.assertTrue(entry["enabled"])
        self.assertNotIn("s3cr3t-value", repr(entry))
        self.assertFalse(any("api_key" in key for key in entry))

    def test_describe_plugin_single(self):
        write_plugin(self.root, "alpha")

        self.assertEqual(sp.describe_plugin(self.root, "alpha")["name"], "alpha")
        self.assertIsNone(sp.describe_plugin(self.root, "absent"))
        self.assertIsNone(sp.describe_plugin(self.root, "../alpha"))


class EnabledPersistenceTests(TempRootTestCase):
    def test_disabled_then_enabled_changes_the_loader(self):
        write_plugin(self.root, "alpha", config="threshold = 3\n")

        state = sp.set_plugin_enabled(self.root, "alpha", False)
        self.assertFalse(state["enabled"])
        self.assertEqual(sp.load_plugins("alpha", root=self.root), ([], []))

        state = sp.set_plugin_enabled(self.root, "alpha", True)
        self.assertTrue(state["enabled"])
        plugins, errors = sp.load_plugins("alpha", root=self.root)
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].name, "alpha")

    def test_free_keys_are_preserved(self):
        write_plugin(self.root, "alpha", config='api_key = "abc"\nthreshold = 3\n')

        sp.set_plugin_enabled(self.root, "alpha", True)

        text = (self.root / "alpha" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('api_key = "abc"', text)
        self.assertIn("threshold = 3", text)

    def test_invalid_name_and_missing_plugin_are_refused(self):
        for name in ("../alpha", "Alpha", "searxng"):
            with self.assertRaises(ValueError, msg=name):
                sp.set_plugin_enabled(self.root, name, True)
        with self.assertRaises(FileNotFoundError):
            sp.set_plugin_enabled(self.root, "absent", True)

    def test_enabled_must_be_a_boolean(self):
        write_plugin(self.root, "alpha")
        with self.assertRaises(ValueError):
            sp.set_plugin_enabled(self.root, "alpha", "yes")

    def test_symlinked_config_is_refused(self):
        outside = self.root / "outside.toml"
        outside.write_text("enabled = true\n", encoding="utf-8")
        base = write_plugin(self.root, "alpha")
        (base / "config.toml").symlink_to(outside)

        with self.assertRaises(ValueError):
            sp.set_plugin_enabled(self.root, "alpha", True)
        self.assertEqual(outside.read_text(encoding="utf-8"), "enabled = true\n")

    def test_sections_refuse_the_write_without_losing_data(self):
        base = write_plugin(
            self.root, "alpha", config="enabled = true\n\n[api]\nkey = 1\n"
        )

        with self.assertRaises(ValueError):
            sp.set_plugin_enabled(self.root, "alpha", False)

        self.assertIn("[api]", (base / "config.toml").read_text(encoding="utf-8"))

    def test_broken_config_refuses_the_write(self):
        base = write_plugin(self.root, "alpha", config="enabled =\n")
        with self.assertRaises(ValueError):
            sp.set_plugin_enabled(self.root, "alpha", True)
        self.assertEqual(
            (base / "config.toml").read_text(encoding="utf-8"), "enabled =\n"
        )


class PluginConfigTests(TempRootTestCase):
    def test_known_keys_are_written_and_applied_by_the_loader(self):
        write_plugin(self.root, "alpha")

        state = sp.set_plugin_config(
            self.root,
            "alpha",
            {
                "enabled": True,
                "max_results": 3,
                "timeout_s": 2.5,
                "weight": 1.5,
                "profiles": ["deep"],
                "local": True,
            },
        )
        self.assertEqual(state["name"], "alpha")
        plugins, errors = sp.load_plugins("alpha", root=self.root)
        self.assertEqual(errors, [])
        plugin = plugins[0]
        self.assertEqual(plugin.max_results, 3)
        self.assertEqual(plugin.timeout_s, 2.5)
        self.assertEqual(plugin.weight, 1.5)
        self.assertEqual(plugin.profiles, ["extended"])
        self.assertTrue(plugin.local)

    def test_free_keys_accept_scalars_and_lists(self):
        write_plugin(self.root, "alpha")

        sp.set_plugin_config(
            self.root,
            "alpha",
            {
                "endpoint": "https://api.example.com/v1",
                "retries": 3,
                "ratio": 0.5,
                "flag": False,
                "tags": ["a", "b"],
            },
        )

        plugins, errors = sp.load_plugins("alpha", root=self.root)
        self.assertEqual(errors, [])
        self.assertEqual(
            plugins[0].plugin_config["endpoint"], "https://api.example.com/v1"
        )
        self.assertEqual(plugins[0].plugin_config["retries"], 3)
        self.assertEqual(plugins[0].plugin_config["tags"], ["a", "b"])

    def test_state_does_not_contain_config_values(self):
        write_plugin(self.root, "alpha", config='api_key = "top-secret"\n')

        state = sp.set_plugin_config(self.root, "alpha", {"enabled": True})

        self.assertNotIn("top-secret", repr(state))

    def test_exotic_types_and_bad_keys_are_refused(self):
        write_plugin(self.root, "alpha")
        for values in (
            {"nested": {"a": 1}},
            {"empty": None},
            {"a.b": 1},
            {"../path": 1},
            {"": 1},
            {"huge": "x" * 2001},
            {"list": list(range(101))},
            {"nested_list": [[1]]},
            {"nan": float("nan")},
            {"inf": float("inf")},
            {"nul": "a\x00b"},
            {"max_results": 0},
            {"max_results": 51},
            {"max_results": True},
            {"weight": 11},
            {"timeout_s": -1},
            {"timeout_s": "slow"},
            {"profiles": ["inexistant"]},
            {"local": "yes"},
        ):
            with self.assertRaises(ValueError, msg=repr(values)):
                sp.set_plugin_config(self.root, "alpha", values)

    def test_too_many_keys_is_refused_by_the_size_cap(self):
        write_plugin(self.root, "alpha")
        values = {f"key_{index}": "y" * 1500 for index in range(20)}
        with self.assertRaises(ValueError):
            sp.set_plugin_config(self.root, "alpha", values)

    def test_empty_profiles_removes_the_key(self):
        write_plugin(self.root, "alpha", config='profiles = ["fast"]\n')

        sp.set_plugin_config(self.root, "alpha", {"profiles": []})

        text = (self.root / "alpha" / "config.toml").read_text(encoding="utf-8")
        self.assertNotIn("profiles", text)
        plugins, errors = sp.load_plugins("alpha", root=self.root)
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].profiles, list(sp.PIPELINE_PROFILES))


class VersionTests(TempRootTestCase):
    def test_activate_working_then_snapshot(self):
        base = write_plugin(
            self.root,
            "alpha",
            source=HITS_PLUGIN.format(name="alpha", max_results=5, count=1),
        )
        sp.create_snapshot(self.root, "alpha")
        # Le code de travail change : sans activation, il ne sert pas.
        (base / "plugin.py").write_text(
            HITS_PLUGIN.format(name="alpha", max_results=5, count=2), encoding="utf-8"
        )

        plugins, _ = sp.load_plugins("alpha", root=self.root)
        self.assertEqual(plugins[0].max_results, 5)

        state = sp.activate_version(self.root, "alpha", None)
        self.assertEqual(state["source"], "working")
        self.assertIsNone(state["active_version"])

        state = sp.activate_version(self.root, "alpha", "v0001")
        self.assertEqual(state["source"], "version")
        self.assertEqual(state["active_version"], "v0001")
        self.assertEqual(state["version"], 1)

    def test_manifest_other_fields_are_preserved(self):
        write_plugin(self.root, "alpha", manifest={"note": "garde-moi"})
        sp.create_snapshot(self.root, "alpha")

        sp.activate_version(self.root, "alpha", None)

        manifest = json.loads(
            (self.root / "alpha" / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["note"], "garde-moi")
        self.assertIsNone(manifest["active_version"])

    def test_unknown_and_invalid_versions_are_refused(self):
        write_plugin(self.root, "alpha")
        with self.assertRaises(FileNotFoundError):
            sp.activate_version(self.root, "alpha", "v0042")
        with self.assertRaises(ValueError):
            sp.activate_version(self.root, "alpha", "../../evil")

    def test_snapshot_without_plugin_py_is_refused(self):
        write_plugin(self.root, "alpha")
        sp.create_snapshot(self.root, "alpha")
        (self.root / "alpha" / "versions" / "v0001" / "plugin.py").unlink()

        with self.assertRaises(FileNotFoundError):
            sp.activate_version(self.root, "alpha", "v0001")

    def test_delete_snapshot_refuses_the_active_one(self):
        write_plugin(self.root, "alpha")
        sp.create_snapshot(self.root, "alpha")
        with self.assertRaises(ValueError):
            sp.delete_snapshot(self.root, "alpha", "v0001")

        sp.activate_version(self.root, "alpha", None)
        state = sp.delete_snapshot(self.root, "alpha", "v0001")

        self.assertEqual(state["versions"], [])
        self.assertFalse((self.root / "alpha" / "versions" / "v0001").exists())
        with self.assertRaises(FileNotFoundError):
            sp.delete_snapshot(self.root, "alpha", "v0001")


class WorkingConfigPriorityTests(TempRootTestCase):
    """La config de travail gagne sur celle du snapshot (sécurité)."""

    def test_disable_after_snapshot_is_effective(self):
        write_plugin(self.root, "alpha")
        sp.set_plugin_enabled(self.root, "alpha", True)
        sp.create_snapshot(self.root, "alpha")

        sp.set_plugin_enabled(self.root, "alpha", False)

        entry = sp.describe_plugin(self.root, "alpha")
        self.assertFalse(entry["enabled"])
        self.assertEqual(entry["source"], "version")  # snapshot toujours actif
        self.assertEqual(sp.load_plugins("alpha", root=self.root), ([], []))

    def test_working_overrides_max_results_and_profiles(self):
        write_plugin(self.root, "alpha")
        sp.set_plugin_config(
            self.root,
            "alpha",
            {"enabled": True, "max_results": 5, "profiles": ["fast"]},
        )
        sp.create_snapshot(self.root, "alpha")

        sp.set_plugin_config(
            self.root, "alpha", {"max_results": 2, "profiles": ["extended"]}
        )

        plugins, errors = sp.load_plugins("alpha", root=self.root)
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].max_results, 2)
        self.assertEqual(plugins[0].profiles, ["extended"])

    def test_snapshot_keys_are_kept_as_defaults(self):
        # Le snapshot fournit une clé absente du travail : elle s'applique.
        write_plugin(self.root, "alpha", config="enabled = true\nweight = 2.0\n")
        sp.create_snapshot(self.root, "alpha")
        sp.set_plugin_config(self.root, "alpha", {"timeout_s": 3.0})

        plugins, errors = sp.load_plugins("alpha", root=self.root)

        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].weight, 2.0)
        self.assertEqual(plugins[0].timeout_s, 3.0)

    def test_working_free_keys_override_snapshot(self):
        write_plugin(self.root, "alpha", config="enabled = true\nthreshold = 1\n")
        sp.create_snapshot(self.root, "alpha")
        sp.set_plugin_config(self.root, "alpha", {"threshold": 9})

        plugins, _ = sp.load_plugins("alpha", root=self.root)

        self.assertEqual(plugins[0].plugin_config["threshold"], 9)


class CreatePluginTests(TempRootTestCase):
    def test_created_plugin_is_disabled_and_complete(self):
        state = sp.create_plugin(self.root, "demo", "llm2", uses="both")

        base = self.root / "demo"
        self.assertTrue((base / "plugin.py").is_file())
        self.assertTrue((base / "manifest.json").is_file())
        self.assertEqual(
            (base / "config.toml").read_text(encoding="utf-8"), "enabled = false\n"
        )
        self.assertEqual(state["name"], "demo")
        self.assertFalse(state["enabled"])
        self.assertEqual(state["target"], "llm2")
        self.assertEqual(state["uses"], "both")
        # Désactivé : le chargeur l'ignore silencieusement.
        self.assertEqual(sp.load_plugins("demo", root=self.root), ([], []))
        plugin, errors = sp.load_plugin("demo", root=self.root)
        self.assertIsNone(plugin)
        self.assertIn("disabled", errors[0])

    def test_created_skeleton_runs_once_enabled(self):
        sp.create_plugin(self.root, "demo", "llm1")
        sp.set_plugin_enabled(self.root, "demo", True)

        report = sp.test_plugin("demo", root=self.root, brief="bonjour")

        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["output"]["hits"], [])

    def test_output_template_echoes_the_brief(self):
        sp.create_plugin(self.root, "demo", "output")
        sp.set_plugin_enabled(self.root, "demo", True)

        report = sp.test_plugin("demo", root=self.root, brief="un brief")

        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["output"]["data"]["echo"], "un brief")

    def test_invalid_names_targets_and_templates_are_refused(self):
        for name in ("../evil", "Bad-Name", "output", "searxng"):
            with self.assertRaises(ValueError, msg=name):
                sp.create_plugin(self.root, name, "llm2")
        with self.assertRaises(ValueError):
            sp.create_plugin(self.root, "demo", "inconnu")
        with self.assertRaises(ValueError):
            sp.create_plugin(self.root, "demo", "llm2", uses="tout")
        with self.assertRaises(ValueError):
            sp.create_plugin(self.root, "demo", "llm2", template="magie")

    def test_existing_plugin_is_refused_without_touching_it(self):
        write_plugin(self.root, "demo")
        before = (self.root / "demo" / "plugin.py").read_text(encoding="utf-8")

        with self.assertRaises(ValueError):
            sp.create_plugin(self.root, "demo", "llm2")

        self.assertEqual(
            (self.root / "demo" / "plugin.py").read_text(encoding="utf-8"), before
        )

    def test_root_is_created(self):
        root = self.root / "nouveaux"
        sp.create_plugin(root, "demo", "output")
        self.assertTrue((root / "demo" / "manifest.json").is_file())


class FileEditorTests(TempRootTestCase):
    def test_read_and_write_allowed_files(self):
        write_plugin(self.root, "alpha", readme="v1")

        self.assertEqual(sp.read_plugin_file(self.root, "alpha", "README.md"), "v1")
        info = sp.write_plugin_file(self.root, "alpha", "README.md", "v2")

        self.assertEqual(info["size"], 2)
        self.assertFalse(info["created"])
        self.assertEqual(sp.read_plugin_file(self.root, "alpha", "README.md"), "v2")

    def test_files_outside_the_whitelist_are_refused(self):
        write_plugin(self.root, "alpha")
        for filename in ("evil.py", "../manifest.json", "versions/v0001/plugin.py", ""):
            with self.assertRaises(ValueError, msg=filename):
                sp.read_plugin_file(self.root, "alpha", filename)
            with self.assertRaises(ValueError, msg=filename):
                sp.write_plugin_file(self.root, "alpha", filename, "x")

    def test_symlinks_are_refused(self):
        outside = self.root / "outside.py"
        outside.write_text("x = 1\n", encoding="utf-8")
        base = write_plugin(self.root, "alpha")
        (base / "plugin.py").unlink()
        (base / "plugin.py").symlink_to(outside)

        with self.assertRaises(ValueError):
            sp.read_plugin_file(self.root, "alpha", "plugin.py")
        with self.assertRaises(ValueError):
            sp.write_plugin_file(self.root, "alpha", "plugin.py", "x = 2\n")
        self.assertEqual(outside.read_text(encoding="utf-8"), "x = 1\n")

    def test_size_cap_is_enforced(self):
        base = write_plugin(self.root, "alpha")
        (base / "README.md").write_text(
            "x" * (sp.MAX_PLUGIN_FILE_BYTES + 1), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            sp.read_plugin_file(self.root, "alpha", "README.md")
        with self.assertRaises(ValueError):
            sp.write_plugin_file(
                self.root, "alpha", "README.md", "x" * (sp.MAX_PLUGIN_FILE_BYTES + 1)
            )

    def test_plugin_py_syntax_error_is_refused(self):
        base = write_plugin(self.root, "alpha")
        before = (base / "plugin.py").read_text(encoding="utf-8")

        with self.assertRaises(ValueError):
            sp.write_plugin_file(self.root, "alpha", "plugin.py", "def (:\n")

        self.assertEqual((base / "plugin.py").read_text(encoding="utf-8"), before)

    def test_manifest_must_match_the_folder_and_be_valid(self):
        write_plugin(self.root, "alpha")
        cases = (
            "{ pas du json",
            json.dumps({"name": "beta", "target": "llm2", "uses": "brief"}),
            json.dumps({"name": "alpha", "target": "ailleurs", "uses": "brief"}),
            json.dumps(["pas", "un", "objet"]),
        )
        for content in cases:
            with self.assertRaises(ValueError, msg=content):
                sp.write_plugin_file(self.root, "alpha", "manifest.json", content)

    def test_config_must_be_toml(self):
        write_plugin(self.root, "alpha")
        with self.assertRaises(ValueError):
            sp.write_plugin_file(self.root, "alpha", "config.toml", "[incomplet")

    def test_writing_plugin_py_does_not_activate_it(self):
        base = write_plugin(self.root, "alpha")
        sp.create_snapshot(self.root, "alpha")

        sp.write_plugin_file(
            self.root,
            "alpha",
            "plugin.py",
            HITS_PLUGIN.format(name="alpha", max_results=5, count=2),
        )

        (entry,) = [e for e in sp.describe_plugins(self.root) if e["name"] == "alpha"]
        self.assertEqual(entry["source"], "version")
        # Le snapshot reste actif : une seule URL, celle du code figé.
        report = sp.test_plugin("alpha", root=self.root)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(len(report["output"]["hits"]), 1)

        sp.activate_version(self.root, "alpha", None)
        report = sp.test_plugin("alpha", root=self.root)
        self.assertEqual(len(report["output"]["hits"]), 2)
        self.assertTrue(base.is_dir())

    def test_non_utf8_content_is_refused(self):
        base = write_plugin(self.root, "alpha")
        (base / "README.md").write_bytes(b"\xff\xfe")
        with self.assertRaises(ValueError):
            sp.read_plugin_file(self.root, "alpha", "README.md")


class ArchiveTests(TempRootTestCase):
    def test_export_then_import_round_trip(self):
        write_plugin(
            self.root,
            "alpha",
            config='enabled = true\napi_key = "s3cr3t"\nthreshold = 2\n',
            readme="mode d'emploi",
        )

        data = sp.export_plugin_archive(self.root, "alpha")
        entries = zip_names(data)

        self.assertEqual(
            sorted(entries),
            [
                "alpha/README.md",
                "alpha/config.toml",
                "alpha/manifest.json",
                "alpha/plugin.py",
            ],
        )
        self.assertNotIn(b"s3cr3t", entries["alpha/config.toml"])
        self.assertIn(b"threshold = 2", entries["alpha/config.toml"])
        manifest = json.loads(entries["alpha/manifest.json"])
        self.assertIsNone(manifest["active_version"])

        other = self.root / "autre"
        other.mkdir()
        state = sp.import_plugin_archive(other, data)

        self.assertEqual(state["name"], "alpha")
        # Import = jamais actif : le plugin exporté était `enabled = true`.
        self.assertFalse(state["enabled"])
        self.assertEqual(sp.load_plugins("alpha", root=other), ([], []))
        # Les autres clés sont conservées : activer explicitement suffit.
        sp.set_plugin_enabled(other, "alpha", True)
        plugins, errors = sp.load_plugins("alpha", root=other)
        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].plugin_config["threshold"], 2)
        self.assertNotIn("api_key", plugins[0].plugin_config)

    def test_export_ignores_the_active_snapshot(self):
        write_plugin(self.root, "alpha")
        sp.create_snapshot(self.root, "alpha")

        manifest = json.loads(
            zip_names(sp.export_plugin_archive(self.root, "alpha"))[
                "alpha/manifest.json"
            ]
        )

        self.assertIsNone(manifest["active_version"])

    def test_zip_slip_and_absolute_paths_are_refused(self):
        payload = zip_names(sp.export_plugin_archive(self._exportable(), "alpha"))
        for name in ("../evil/plugin.py", "/tmp/evil/plugin.py", "a/b/plugin.py"):
            entries = dict(payload)
            entries.pop("alpha/plugin.py")
            entries[name] = entries["alpha/manifest.json"]
            with self.assertRaises(ValueError, msg=name):
                sp.import_plugin_archive(self.root / "autre", make_zip(entries))

    def test_flat_archive_and_multiple_roots_are_refused(self):
        payload = zip_names(sp.export_plugin_archive(self._exportable(), "alpha"))
        flat = {name.split("/", 1)[1]: content for name, content in payload.items()}
        with self.assertRaises(ValueError):
            sp.import_plugin_archive(self.root / "autre", make_zip(flat))

        two_roots = dict(payload)
        two_roots["beta/manifest.json"] = payload["alpha/manifest.json"]
        with self.assertRaises(ValueError):
            sp.import_plugin_archive(self.root / "autre", make_zip(two_roots))

    def test_symlink_and_unknown_files_are_refused(self):
        payload = zip_names(sp.export_plugin_archive(self._exportable(), "alpha"))

        with self.assertRaises(ValueError):
            sp.import_plugin_archive(
                self.root / "autre",
                make_zip(payload, symlink="alpha/plugin.py"),
            )

        extra = dict(payload)
        extra["alpha/plugin.pyc"] = b"x"
        with self.assertRaises(ValueError):
            sp.import_plugin_archive(self.root / "autre", make_zip(extra))

        versioned = dict(payload)
        versioned["alpha/versions/v0001/plugin.py"] = payload["alpha/plugin.py"]
        with self.assertRaises(ValueError):
            sp.import_plugin_archive(self.root / "autre", make_zip(versioned))

    def test_oversized_entries_and_archives_are_refused(self):
        payload = zip_names(sp.export_plugin_archive(self._exportable(), "alpha"))
        big = dict(payload)
        big["alpha/README.md"] = b"x" * (sp.MAX_PLUGIN_FILE_BYTES + 1)
        with self.assertRaises(ValueError):
            sp.import_plugin_archive(self.root / "autre", make_zip(big))

        with self.assertRaises(ValueError):
            sp.import_plugin_archive(
                self.root / "autre", b"x" * (sp.MAX_ARCHIVE_BYTES + 1)
            )
        with self.assertRaises(ValueError):
            sp.import_plugin_archive(self.root / "autre", b"pas un zip")

    def test_manifest_is_validated_before_writing(self):
        payload = zip_names(sp.export_plugin_archive(self._exportable(), "alpha"))
        cases: tuple[dict[str, str | bytes], ...] = (
            dict(payload, **{"alpha/manifest.json": b"{ pas du json"}),
            dict(
                payload,
                **{
                    "alpha/manifest.json": json.dumps(
                        {"name": "beta", "target": "llm2", "uses": "brief"}
                    )
                },
            ),
            dict(
                payload,
                **{
                    "alpha/manifest.json": json.dumps(
                        {"name": "alpha", "target": "ailleurs", "uses": "brief"}
                    )
                },
            ),
            dict(
                payload,
                **{
                    "alpha/manifest.json": json.dumps(
                        {
                            "name": "alpha",
                            "target": "llm2",
                            "uses": "brief",
                            "active_version": "v0001",
                        }
                    )
                },
            ),
            dict(
                payload,
                **{"alpha/plugin.py": b"def (:\n"},
            ),
        )
        for entries in cases:
            target = self.root / "autre"
            with self.assertRaises(ValueError):
                sp.import_plugin_archive(target, make_zip(entries))
            self.assertFalse((target / "alpha").exists())

    def test_import_forces_enabled_false_and_keeps_other_keys(self):
        write_plugin(
            self.root,
            "alpha",
            config='enabled = true\nthreshold = 7\nendpoint = "https://ex.org"\n',
        )
        data = sp.export_plugin_archive(self.root, "alpha")

        other = self.root / "autre"
        sp.import_plugin_archive(other, data)

        text = (other / "alpha" / "config.toml").read_text(encoding="utf-8")
        self.assertIn("enabled = false", text)
        self.assertIn("threshold = 7", text)
        self.assertIn('endpoint = "https://ex.org"', text)
        self.assertFalse(sp.describe_plugin(other, "alpha")["enabled"])
        self.assertEqual(sp.load_plugins("alpha", root=other), ([], []))

    def test_import_creates_a_disabled_config_when_missing(self):
        write_plugin(self.root, "alpha")  # sans config.toml
        data = sp.export_plugin_archive(self.root, "alpha")
        self.assertNotIn("alpha/config.toml", zip_names(data))

        other = self.root / "autre"
        state = sp.import_plugin_archive(other, data)

        self.assertEqual(
            (other / "alpha" / "config.toml").read_text(encoding="utf-8"),
            "enabled = false\n",
        )
        self.assertFalse(state["enabled"])
        self.assertEqual(sp.load_plugins("alpha", root=other), ([], []))

    def test_replace_flag(self):
        source = self._exportable()
        data = sp.export_plugin_archive(source, "alpha")
        other = self.root / "autre"
        other.mkdir()
        sp.import_plugin_archive(other, data)

        with self.assertRaises(ValueError):
            sp.import_plugin_archive(other, data)

        (other / "alpha" / "README.md").write_text("ancien", encoding="utf-8")
        sp.import_plugin_archive(other, data, replace=True)
        self.assertEqual(
            (other / "alpha" / "README.md").read_text(encoding="utf-8"), "lisez-moi"
        )
        self.assertTrue((other / "alpha" / "manifest.json").is_file())

    def _exportable(self) -> Path:
        root = self.root / "source"
        write_plugin(root, "alpha", readme="lisez-moi")
        return root


class LoadApiTests(TempRootTestCase):
    def test_load_plugin_reports_explicit_reasons(self):
        write_plugin(self.root, "alpha")

        plugin, errors = sp.load_plugin("alpha", root=self.root)
        self.assertEqual(errors, [])
        self.assertEqual(plugin.name, "alpha")

        plugin, errors = sp.load_plugin("absent", root=self.root)
        self.assertIsNone(plugin)
        self.assertIn("not found", errors[0])

        plugin, errors = sp.load_plugin("../alpha", root=self.root)
        self.assertIsNone(plugin)
        self.assertIn("invalid", errors[0])

    def test_include_disabled_explains_the_reason(self):
        write_plugin(self.root, "alpha", config="enabled = false\n")

        plugin, errors = sp.load_plugin("alpha", root=self.root)
        self.assertIsNone(plugin)
        self.assertTrue(any("disabled" in error for error in errors))

        plugin, errors = sp.load_plugin("alpha", root=self.root, include_disabled=True)
        self.assertIsNotNone(plugin)
        self.assertEqual(errors, [])

    def test_load_plugins_explicit_root_does_not_need_the_environment(self):
        write_plugin(self.root, "alpha")

        plugins, errors = sp.load_plugins(["alpha"], root=self.root)

        self.assertEqual(errors, [])
        self.assertEqual(plugins[0].name, "alpha")

    def test_spec_normalization_and_validation(self):
        self.assertEqual(sp.parse_plugin_specs(" a , b,,"), ["a", "b"])
        valid, errors = sp.validate_plugin_specs("alpha, searxng, ../x, mod:Cls")
        self.assertEqual(valid, ["alpha"])
        self.assertEqual(len(errors), 3)
        self.assertEqual(sp.validate_plugin_specs("mod:Cls,mod:Cls")[0], [])


class TestPluginTests(TempRootTestCase):
    def test_async_plugin_success_is_serializable(self):
        write_plugin(
            self.root,
            "alpha",
            source=HITS_PLUGIN.format(name="alpha", max_results=5, count=2),
        )

        report = sp.test_plugin(
            "alpha",
            root=self.root,
            brief="un brief",
            keyword_sets=[["a", "b"], "c"],
            languages=["fr"],
        )

        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["name"], "alpha")
        self.assertEqual(report["target"], "llm2")
        self.assertEqual(len(report["output"]["hits"]), 2)
        self.assertEqual(report["counts"]["hits"], 2)
        self.assertFalse(report["truncated"])
        self.assertGreater(report["duration_ms"], 0.0)
        json.dumps(report)  # sérialisable sans transformation

    def test_blocking_plugin_is_accepted_by_the_loader(self):
        write_plugin(self.root, "alpha", source=BLOCKING_PLUGIN.format(name="alpha"))

        plugins, errors = sp.load_plugins("alpha", root=self.root)

        self.assertEqual(errors, [])
        self.assertTrue(getattr(plugins[0], "blocking", False))

    def test_blocking_plugin_is_executed(self):
        write_plugin(self.root, "alpha", source=BLOCKING_PLUGIN.format(name="alpha"))

        report = sp.test_plugin("alpha", root=self.root)

        self.assertTrue(report["ok"], report["errors"])

    def test_context_and_empty_services_by_default(self):
        write_plugin(
            self.root,
            "alpha",
            source=OUTPUT_PLUGIN.format(name="alpha"),
            manifest={"target": "output"},
        )
        plugin, _ = sp.load_plugin("alpha", root=self.root)

        report = sp.test_plugin(plugin=plugin, brief="question", keyword_sets=[["x"]])

        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["output"]["data"], {"brief": "question", "sets": 1})
        self.assertIsNone(plugin.seen.user_id)
        self.assertEqual(plugin.services.config, {})

    def test_plugin_exception_is_reported(self):
        write_plugin(self.root, "alpha", source=ERROR_PLUGIN.format(name="alpha"))

        report = sp.test_plugin("alpha", root=self.root)

        self.assertFalse(report["ok"])
        self.assertIn("boum du plugin", report["errors"][0])
        self.assertIsNone(report["output"])

    def test_timeout_is_reported_and_bounded(self):
        write_plugin(self.root, "alpha", source=SLOW_PLUGIN.format(name="alpha"))

        started = time.monotonic()
        report = sp.test_plugin("alpha", root=self.root, timeout_s=0.3)
        elapsed = time.monotonic() - started

        self.assertFalse(report["ok"])
        self.assertIn("timeout exceeded", report["errors"][0])
        self.assertLess(elapsed, 3.0)

    def test_target_mismatch_is_reported(self):
        write_plugin(self.root, "alpha", source=BAD_TARGET_PLUGIN.format(name="alpha"))

        report = sp.test_plugin("alpha", root=self.root)

        self.assertFalse(report["ok"])
        self.assertTrue(any("data forbidden" in error for error in report["errors"]))

    def test_contract_error_is_reported(self):
        write_plugin(self.root, "alpha", source=SYNC_SEARCH_PLUGIN.format(name="alpha"))

        report = sp.test_plugin("alpha", root=self.root)

        self.assertFalse(report["ok"])
        self.assertTrue(any("coroutine" in error for error in report["errors"]))

    def test_output_is_truncated_to_max_results(self):
        write_plugin(
            self.root,
            "alpha",
            source=HITS_PLUGIN.format(name="alpha", max_results=20, count=20),
            manifest={"max_results": 3},
        )

        report = sp.test_plugin("alpha", root=self.root)

        self.assertTrue(report["ok"], report["errors"])
        self.assertTrue(report["truncated"])
        self.assertEqual(len(report["output"]["hits"]), 3)
        self.assertEqual(report["counts"]["hits"], 20)

    def test_oversized_data_is_refused(self):
        write_plugin(
            self.root,
            "alpha",
            source=HUGE_DATA_PLUGIN.format(name="alpha"),
            manifest={"target": "output"},
        )

        report = sp.test_plugin("alpha", root=self.root)

        self.assertFalse(report["ok"])
        self.assertTrue(any("data exceeds" in error for error in report["errors"]))

    def test_invalid_dict_output_is_refused(self):
        write_plugin(
            self.root,
            "alpha",
            source=BAD_DICT_PLUGIN.format(name="alpha"),
            manifest={"target": "output"},
        )

        report = sp.test_plugin("alpha", root=self.root)

        self.assertFalse(report["ok"])
        self.assertTrue(any("invalid output" in error for error in report["errors"]))

    def test_disabled_plugin_is_reported_unless_included(self):
        write_plugin(self.root, "alpha", config="enabled = false\n")

        report = sp.test_plugin("alpha", root=self.root)
        self.assertTrue(report["ok"], report["errors"])

        report = sp.run_plugin_once("alpha", root=self.root)
        self.assertFalse(report["ok"])
        self.assertIn("disabled", report["errors"][0])

    def test_unknown_plugin_never_raises(self):
        report = sp.test_plugin("absent", root=self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["duration_ms"] >= 0.0, True)
        json.dumps(report)


class PublicApiTests(TempRootTestCase):
    """Les noms convenus avec l'interface restent exportés et appelables."""

    NAMES = (
        "activate_version",
        "create_plugin",
        "create_snapshot",
        "delete_snapshot",
        "describe_plugin",
        "describe_plugins",
        "export_plugin_archive",
        "import_plugin_archive",
        "load_plugin",
        "load_plugins",
        "parse_plugin_specs",
        "read_plugin_file",
        "remove_plugin",
        "set_plugin_config",
        "set_plugin_enabled",
        "test_plugin",
        "validate_plugin_specs",
        "write_plugin_file",
    )

    def test_names_are_exported_and_callable(self):
        for name in self.NAMES:
            self.assertIn(name, sp.__all__)
            self.assertTrue(callable(getattr(sp, name)), name)

    def test_storage_helpers_take_the_root_first(self):
        for name in (
            "activate_version",
            "create_plugin",
            "delete_snapshot",
            "export_plugin_archive",
            "read_plugin_file",
            "remove_plugin",
            "set_plugin_config",
            "set_plugin_enabled",
            "write_plugin_file",
        ):
            parameters = list(inspect.signature(getattr(sp, name)).parameters)
            self.assertEqual(parameters[0], "root", name)
            self.assertEqual(parameters[1], "name", name)
        # L'import prend les octets de l'archive en deuxième position.
        self.assertEqual(
            list(inspect.signature(sp.import_plugin_archive).parameters)[:2],
            ["root", "data"],
        )

    def test_test_plugin_accepts_named_arguments(self):
        parameters = inspect.signature(sp.test_plugin).parameters
        for name in (
            "name",
            "root",
            "plugin",
            "brief",
            "keyword_sets",
            "languages",
            "services",
            "timeout_s",
        ):
            self.assertIn(name, parameters)
        self.assertEqual(parameters["timeout_s"].default, 5.0)


class RemovePluginTests(TempRootTestCase):
    def test_removal_requires_confirmation(self):
        write_plugin(self.root, "alpha")

        with self.assertRaises(ValueError):
            sp.remove_plugin(self.root, "alpha")
        self.assertTrue((self.root / "alpha").is_dir())

        result = sp.remove_plugin(self.root, "alpha", confirm=True)

        self.assertEqual(result["removed"], "alpha")
        self.assertFalse((self.root / "alpha").exists())

    def test_removal_refuses_invalid_names(self):
        with self.assertRaises(ValueError):
            sp.remove_plugin(self.root, "../evil", confirm=True)
        with self.assertRaises(ValueError):
            sp.remove_plugin(self.root, "searxng", confirm=True)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


class UrlPluginTests(TempRootTestCase):
    """Création par URL (page fixe ou modèle ``{query}``) et exécution sûre."""

    def _allow(self, *names: str) -> None:
        os.environ["BRAINED_PIPELINE_PLUGINS"] = ",".join(names)
        os.environ["BRAINED_PIPELINE_PLUGINS_DIR"] = str(self.root)

    def _fake_fetch(self, page=None, seen=None):
        calls = seen if seen is not None else []

        async def fetch(url, timeout=None):
            calls.append({"url": url, "timeout": timeout})
            return page or {
                "url": url,
                "title": "Titre",
                "text": "Texte de page.",
                "date": None,
                "passages": [
                    {
                        "text": f"Extrait {index}",
                        "url": url,
                        "title": "Titre",
                        "date": None,
                    }
                    for index in range(20)
                ],
            }

        return fetch, calls

    def test_page_mode_is_created_disabled_and_complete(self):
        state = sp.create_url_plugin(
            self.root, "veille", "https://example.org/actualites", title="Actualités"
        )

        base = self.root / "veille"
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        config = (base / "config.toml").read_text(encoding="utf-8")
        self.assertEqual(state["target"], "output")
        self.assertEqual(state["uses"], "both")
        self.assertFalse(state["enabled"])
        self.assertEqual(manifest["target"], "output")
        self.assertEqual(manifest["uses"], "both")
        self.assertIn("not a parsed SERP", manifest["description"])
        self.assertIn("enabled = false", config)
        self.assertIn('url = "https://example.org/actualites"', config)
        self.assertIn('mode = "page"', config)
        self.assertIn('title = "Actualités"', config)
        self.assertEqual(sp.load_plugins("veille", root=self.root), ([], []))

    def test_template_mode_and_query_is_observed(self):
        state = sp.create_url_plugin(
            self.root, "rech", "https://example.org/s?q={query}&n=5"
        )
        self.assertEqual(state["target"], "output")
        config = (self.root / "rech" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('mode = "search_template"', config)
        manifest = json.loads(
            (self.root / "rech" / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertIn("URL search template", manifest["description"])
        self.assertIn("not a parsed SERP", manifest["description"])

    def test_dangerous_urls_are_refused(self):
        cases = (
            "javascript:alert(1)",
            "data:text/html;base64,PGI+",
            "file:///etc/passwd",
            "ftp://example.org/x",
            "https://",
            "https://user:passe@example.org/",
            "https://{query}.example.org/",
            "https://example.org/" + "a" * 3000,
            "https://example.org/a b",
            "",
        )
        for url in cases:
            with self.assertRaises(ValueError, msg=url):
                sp.create_url_plugin(self.root, "mauvais", url)
        self.assertFalse((self.root / "mauvais").exists())

    def test_existing_name_and_reserved_names_are_refused(self):
        write_plugin(self.root, "veille")
        with self.assertRaises(ValueError):
            sp.create_url_plugin(self.root, "veille", "https://example.org/")
        for name in ("searxng", "../evil", "Bad-Name"):
            with self.assertRaises(ValueError, msg=name):
                sp.create_url_plugin(self.root, name, "https://example.org/")

    def test_generated_plugin_executes_in_page_mode_with_a_fake_fetch(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        self._allow("veille")
        fetch, calls = self._fake_fetch()

        report = self._run("veille", fetch, brief="peu importe")

        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(calls[0]["url"], "https://example.org/page")
        data = report["output"]["data"]
        self.assertEqual(data["url"], "https://example.org/page")
        self.assertEqual(data["mode"], "page")
        self.assertEqual(len(data["items"]), 5)  # max_passages par défaut
        self.assertLessEqual(len(data["items"][0]["snippet"]), 400)
        self.assertLessEqual(len(data["items"][0]["text"]), 2000)
        self.assertGreater(calls[0]["timeout"], 0)

    def test_template_mode_encodes_the_query(self):
        sp.create_url_plugin(self.root, "rech", "https://example.org/s?q={query}")
        self._allow("rech")
        fetch, calls = self._fake_fetch()

        report = self._run("rech", fetch, brief="rag hybride & web")

        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(
            calls[0]["url"], "https://example.org/s?q=rag%20hybride%20%26%20web"
        )
        data = report["output"]["data"]
        self.assertEqual(data["query"], "rag hybride & web")
        self.assertEqual(data["matched"], 0)
        self.assertIn("aucun passage ne correspond", data["note"])

    def test_max_passages_caps_the_items(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        self._allow("veille")
        sp.set_plugin_config(self.root, "veille", {"max_passages": 2})
        fetch, _calls = self._fake_fetch()

        report = self._run("veille", fetch)

        self.assertEqual(len(report["output"]["data"]["items"]), 2)

    def test_missing_fetch_service_is_a_clean_error(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        plugin, errors = sp.load_plugin(
            "veille",
            root=self.root,
            services=sp.PluginServices(),
            include_disabled=True,
        )
        self.assertEqual(errors, [])

        report = sp.test_plugin(plugin=plugin, brief="x")

        self.assertFalse(report["ok"])
        self.assertTrue(any("fetch_url" in error for error in report["errors"]))

    def test_fetch_error_is_a_clean_error(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        self._allow("veille")

        async def failing(url, timeout=None):
            raise TimeoutError("fetch_url : délai dépassé (2 s)")

        report = self._run("veille", failing)

        self.assertFalse(report["ok"])
        self.assertTrue(any("délai dépassé" in error for error in report["errors"]))

    def test_mcp_tool_returns_the_generated_output(self):
        from brained_search import plugin_tools

        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        sp.set_plugin_enabled(self.root, "veille", True)
        self._allow("veille")
        fetch, calls = self._fake_fetch()

        result = plugin_tools.call_plugin_tool(
            "veille",
            "peu importe",
            root=self.root,
            services=sp.PluginServices(fetch_url=fetch),
        )

        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["plugin"], "veille")
        self.assertEqual(result["target"], "output")
        self.assertEqual(len(result["output"]["data"]["items"]), 5)
        self.assertEqual(calls[0]["url"], "https://example.org/page")

    def test_exported_archive_has_no_secret_and_keeps_the_url(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        sp.set_plugin_config(self.root, "veille", {"api_key": "s3cr3t"})

        entries = zip_names(sp.export_plugin_archive(self.root, "veille"))

        self.assertIn(b"example.org/page", entries["veille/config.toml"])
        self.assertNotIn(b"s3cr3t", entries["veille/config.toml"])
        other = self.root / "autre"
        state = sp.import_plugin_archive(
            other, sp.export_plugin_archive(self.root, "veille")
        )
        self.assertFalse(state["enabled"])

    def _run(self, name, fetch, brief="x", keyword_sets=None):
        # Le plugin généré est créé désactivé : on l'active ici pour l'exécuter.
        sp.set_plugin_enabled(self.root, name, True)
        plugin, errors = sp.load_plugin(
            name,
            root=self.root,
            services=sp.PluginServices(fetch_url=fetch),
        )
        self.assertEqual(errors, [])
        return sp.test_plugin(
            plugin=plugin, brief=brief, keyword_sets=keyword_sets, timeout_s=2.0
        )


class UrlPluginScoringTests(UrlPluginTests):
    """Classement lexical des passages et repli explicite."""

    def _page(self, passages):
        return {
            "url": "https://example.org/page",
            "title": "Page",
            "text": " ".join(item["text"] for item in passages),
            "date": None,
            "passages": passages,
        }

    def test_passages_are_ranked_by_lexical_overlap(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        self._allow("veille")
        fetch, _calls = self._fake_fetch(
            self._page(
                [
                    {
                        "text": "Rien à voir avec le sujet.",
                        "url": "https://example.org/a",
                    },
                    {
                        "text": (
                            "Le RAG hybride combine recherche lexicale " "et vecteurs."
                        ),
                        "url": "https://example.org/b",
                    },
                    {
                        "text": "Un paragraphe sur la météo.",
                        "url": "https://example.org/c",
                    },
                ]
            )
        )

        report = self._run("veille", fetch, brief="rag hybride")

        self.assertTrue(report["ok"], report["errors"])
        data = report["output"]["data"]
        self.assertEqual(data["items"][0]["score"], 2)
        self.assertIn("RAG hybride", data["items"][0]["text"])
        self.assertEqual(data["items"][0]["url"], "https://example.org/b")
        self.assertEqual(data["score"], 2)
        self.assertEqual(data["matched"], 1)
        self.assertEqual(data["total"], 3)
        self.assertEqual(data["note"], "")
        # Classement : meilleur score d'abord.
        self.assertGreaterEqual(data["items"][0]["score"], data["items"][-1]["score"])

    def test_keyword_sets_contribute_to_the_terms(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        self._allow("veille")
        fetch, _calls = self._fake_fetch(
            self._page(
                [
                    {
                        "text": "Le rag hybride combine tout.",
                        "url": "https://example.org/a",
                    },
                    {
                        "text": "Le rag hybride combine recherche.",
                        "url": "https://example.org/b",
                    },
                ]
            )
        )

        report = self._run(
            "veille", fetch, brief="", keyword_sets=[["rag", "recherche"]]
        )

        data = report["output"]["data"]
        # 2 termes communs pour b (rag + recherche), 1 seul pour a.
        self.assertEqual(data["items"][0]["url"], "https://example.org/b")
        self.assertEqual(data["score"], 2)

    def test_without_matching_passage_the_first_ones_are_returned_with_a_note(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        self._allow("veille")
        fetch, _calls = self._fake_fetch(
            self._page(
                [
                    {"text": "Un texte sans rapport.", "url": "https://example.org/a"},
                    {"text": "Un autre texte.", "url": "https://example.org/b"},
                ]
            )
        )

        report = self._run("veille", fetch, brief="introuvable")

        data = report["output"]["data"]
        self.assertEqual(data["matched"], 0)
        self.assertEqual(data["score"], 0)
        self.assertIn("aucun passage ne correspond", data["note"])
        self.assertEqual(data["items"][0]["url"], "https://example.org/a")

    def test_without_query_no_note_is_added(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        self._allow("veille")
        fetch, _calls = self._fake_fetch(
            self._page([{"text": "Texte neutre.", "url": "https://example.org/a"}])
        )

        report = self._run("veille", fetch, brief="")

        self.assertEqual(report["output"]["data"]["note"], "")

    def test_data_stays_bounded(self):
        huge = [
            {"text": "mot " * 1000, "url": "https://example.org/" + "a" * 100}
            for _index in range(50)
        ]
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        self._allow("veille")
        fetch, _calls = self._fake_fetch(self._page(huge))

        report = self._run("veille", fetch, brief="mot")

        data = report["output"]["data"]
        self.assertLessEqual(len(data["items"]), 5)
        for item in data["items"]:
            self.assertLessEqual(len(item["text"]), 2000)
            self.assertLessEqual(len(item["snippet"]), 400)
        self.assertLessEqual(len(json.dumps(data)), 100_000)


class UrlPluginWarningTests(UrlPluginTests):
    def test_query_parameters_are_flagged_in_the_tool_description(self):
        state = sp.create_url_plugin(self.root, "q", "https://example.org/s?q={query}")
        manifest = json.loads(
            (self.root / "q" / "manifest.json").read_text(encoding="utf-8")
        )

        self.assertIn("warning", state)
        self.assertIn("paramètres de requête", state["warning"])
        self.assertIn("Warning: URL query parameters present", manifest["description"])
        self.assertLessEqual(len(manifest["description"]), 300)

    def test_sensitive_parameters_are_not_copied_into_the_description(self):
        state = sp.create_url_plugin(
            self.root, "jeton", "https://example.org/p?token=s3cr3t&q=1"
        )
        manifest = json.loads(
            (self.root / "jeton" / "manifest.json").read_text(encoding="utf-8")
        )

        self.assertNotIn("s3cr3t", manifest["description"])
        self.assertNotIn("s3cr3t", manifest["mcp_description"])
        self.assertIn("https://example.org/p", manifest["description"])
        self.assertIn("Query string omitted", manifest["description"])
        self.assertIn("secret", state["warning"])
        # La valeur reste dans la configuration (le plugin en a besoin).
        self.assertIn(
            "s3cr3t", (self.root / "jeton" / "config.toml").read_text(encoding="utf-8")
        )

    def test_plain_url_has_no_warning(self):
        state = sp.create_url_plugin(self.root, "simple", "https://example.org/page")

        self.assertNotIn("warning", state)


class UrlPluginServiceTests(UrlPluginTests):
    """Le service ``fetch_url`` est fourni à l'essai et à l'appel direct."""

    def test_test_plugin_by_name_receives_the_guarded_fetch_service(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        self._allow("veille")
        seen = {}

        async def fake(url, **kwargs):
            seen.update(kwargs)
            return "Titre", "Un texte de page.", None

        # ``isolate=False`` : ce test vérifie le câblage des services en
        # processus (le chemin du pipeline). Un essai isolé reconstruit ses
        # propres services dans le sous-processus, donc ce mock ne le verrait
        # pas — c'est le test suivant qui couvre le bac à sable.
        with mock.patch("brained_search.fetch_service.extract_page_content", fake):
            report = sp.test_plugin(
                name="veille",
                root=self.root,
                brief="x",
                include_disabled=True,
                isolate=False,
            )

        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(seen["respect_robots"], True)
        self.assertIsNotNone(seen["robots"])
        self.assertIn("Titre", report["output"]["data"]["title"])

    def test_run_direct_plugin_is_the_mcp_call(self):
        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        sp.set_plugin_enabled(self.root, "veille", True)
        self._allow("veille")
        fetch, calls = self._fake_fetch()

        result = sp.run_direct_plugin(
            self.root,
            "veille",
            "x",
            keyword_sets=[["x"]],
            languages=["fr"],
            services=sp.PluginServices(fetch_url=fetch),
        )

        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["plugin"], "veille")
        self.assertEqual(result["target"], "output")
        self.assertEqual(calls[0]["url"], "https://example.org/page")

    def test_run_direct_plugin_is_also_available_in_plugin_tools(self):
        from brained_search import plugin_tools

        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        sp.set_plugin_enabled(self.root, "veille", True)
        self._allow("veille")
        fetch, _calls = self._fake_fetch()

        result = plugin_tools.run_direct_plugin(
            self.root, "veille", "x", services=sp.PluginServices(fetch_url=fetch)
        )

        self.assertTrue(result["ok"], result["errors"])
