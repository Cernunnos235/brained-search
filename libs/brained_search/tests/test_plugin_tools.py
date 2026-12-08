"""Tests des outils MCP dynamiques (``plugin_<name>``) et du service ``fetch_url``.

Aucun test ne part sur le réseau : les plugins sont de petits fichiers écrits
dans un ``TemporaryDirectory`` et le scraper est remplacé par un faux
``extract_page_content`` quand il est sollicité. Le listing des outils ne doit
**jamais** importer ``plugin.py`` ; l'appel, si.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import plugin_tools as tools  # noqa: E402
from brained_search import search_plugins as sp  # noqa: E402
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.search_plugins.plugin_policy import clamp_timeout  # noqa: E402

OUTPUT_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "both"

    async def search(self, ctx):
        return PluginOutput(
            data={{
                "brief": ctx.brief,
                "langs": list(ctx.languages),
                "sets": ctx.keyword_sets,
            }}
        )
"""

ERROR_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "brief"

    async def search(self, ctx):
        raise RuntimeError("boum du plugin")
"""

SLOW_PLUGIN = """
import asyncio

from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "brief"

    async def search(self, ctx):
        await asyncio.sleep(5)
        return PluginOutput(data={{"done": True}})
"""

HUGE_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "brief"

    async def search(self, ctx):
        return PluginOutput(data={{"blob": "z" * 150000}})
"""

#: Un ``plugin.py`` qui échoue à l'import : le listing ne doit pas le charger.
BROKEN_IMPORT_PLUGIN = """
raise RuntimeError("le listing ne doit jamais importer ce module")


class Plugin:
    name = "{name}"
    target = "output"
    uses = "brief"

    async def search(self, ctx):
        raise AssertionError("jamais appelé")
"""

SERVICES_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "brief"

    def __init__(self, services=None):
        self.services = services

    async def search(self, ctx):
        fetch = getattr(self.services, "fetch_url", None)
        config = dict(getattr(self.services, "config", None) or {{}})
        return PluginOutput(
            data={{"has_fetch": callable(fetch), "threshold": config.get("threshold")}}
        )
"""

HITS_PLUGIN = """
from brained_search.search_plugins import PluginHit, PluginOutput


class Plugin:
    name = "{name}"
    target = "llm2"
    uses = "brief"

    async def search(self, ctx):
        return PluginOutput(hits=[PluginHit(url="https://example.com/x")])
"""


def write_plugin(
    root: Path,
    name: str,
    source: str | None = None,
    *,
    manifest: dict | None = None,
    config: str | None = "enabled = true\n",
) -> Path:
    """Écrit un plugin de travail sous ``root`` (actif par défaut)."""
    base = root / name
    base.mkdir(parents=True, exist_ok=True)
    (base / "plugin.py").write_text(
        source or OUTPUT_PLUGIN.format(name=name), encoding="utf-8"
    )
    data = {
        "name": name,
        "entry_point": "plugin:Plugin",
        "target": "output",
        "uses": "both",
        "active_version": None,
    }
    if manifest:
        data.update(manifest)
    (base / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    if config is not None:
        (base / "config.toml").write_text(config, encoding="utf-8")
    return base


class PluginToolsTestCase(unittest.TestCase):
    """``self.root`` et un environnement de plugins isolé."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "plugins"
        self.root.mkdir()
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ("BRAINED_PIPELINE_PLUGINS", "BRAINED_PIPELINE_PLUGINS_DIR"):
            os.environ.pop(key, None)

    def allow(self, names) -> None:
        os.environ["BRAINED_PIPELINE_PLUGINS"] = ",".join(names)
        os.environ["BRAINED_PIPELINE_PLUGINS_DIR"] = str(self.root)


class ToolNameTests(PluginToolsTestCase):
    def test_clamp_timeout_uses_default_and_caps_positive_values(self):
        self.assertEqual(clamp_timeout("3", 5.0, 10.0), 3.0)
        self.assertEqual(clamp_timeout(None, 5.0, 10.0), 5.0)
        self.assertEqual(clamp_timeout("invalid", 5.0, 10.0), 5.0)
        self.assertEqual(clamp_timeout(0, 5.0, 10.0), 5.0)
        self.assertEqual(clamp_timeout(20, 5.0, 10.0), 10.0)

    def test_names_are_prefixed_and_parsed(self):
        self.assertEqual(tools.plugin_tool_name("demo"), "plugin_demo")
        self.assertEqual(tools.plugin_name_from_tool("plugin_demo"), "demo")
        self.assertIsNone(tools.plugin_name_from_tool("brained_search"))
        self.assertIsNone(tools.plugin_name_from_tool("plugin_Bad-Name"))
        self.assertIsNone(tools.plugin_name_from_tool("plugin_"))
        self.assertTrue(tools.is_plugin_tool_name("plugin_demo"))
        self.assertFalse(tools.is_plugin_tool_name("demo"))


class ListingTests(PluginToolsTestCase):
    def test_only_active_output_plugins_are_listed(self):
        write_plugin(self.root, "actif")
        write_plugin(self.root, "desactive", config="enabled = false\n")
        write_plugin(
            self.root,
            "hits",
            source=HITS_PLUGIN.format(name="hits"),
            manifest={"target": "llm2"},
        )
        write_plugin(self.root, "hors_liste")
        self.allow(["actif", "desactive", "hits"])

        specs, errors = tools.list_plugin_tools()

        self.assertEqual([spec["tool"] for spec in specs], ["plugin_actif"])
        self.assertEqual(errors, [])
        self.assertEqual(specs[0]["plugin"], "actif")
        self.assertEqual(specs[0]["target"], "output")
        self.assertEqual(specs[0]["timeout_s"], 10.0)

    def test_absent_allowlist_lists_only_builtin_output_tools(self):
        """Sans allowlist : le repli intégré, jamais un dossier de la racine.

        Une variable **présente mais vide** reste un choix explicite (aucun
        outil) ; absente, seuls les plugins intégrés — dont l'outil
        ``plugin_parallel_fast`` de cible ``output`` — sont listés.
        """
        write_plugin(self.root, "actif")
        os.environ["BRAINED_PIPELINE_PLUGINS_DIR"] = str(self.root)

        specs, errors = tools.list_plugin_tools()

        self.assertEqual([spec["tool"] for spec in specs], ["plugin_parallel_fast"])
        self.assertEqual(errors, [])

        os.environ["BRAINED_PIPELINE_PLUGINS"] = ""
        specs, errors = tools.list_plugin_tools()
        self.assertEqual((specs, errors), ([], []))

    def test_listing_never_imports_the_plugin_code(self):
        write_plugin(
            self.root, "casse", source=BROKEN_IMPORT_PLUGIN.format(name="casse")
        )
        self.allow(["casse"])

        specs, errors = tools.list_plugin_tools()

        self.assertEqual([spec["tool"] for spec in specs], ["plugin_casse"])
        self.assertEqual(errors, [])
        self.assertNotIn("casse", sys.modules)
        self.assertFalse(
            any("_brained_pipeline_plugin_casse" in name for name in sys.modules)
        )

    def test_missing_plugin_file_is_not_listed(self):
        base = write_plugin(self.root, "sanscode")
        (base / "plugin.py").unlink()
        self.allow(["sanscode"])

        specs, errors = tools.list_plugin_tools()

        self.assertEqual(specs, [])
        self.assertTrue(any("plugin.py" in message for message in errors))

    def test_reserved_names_are_refused(self):
        write_plugin(self.root, "actif")
        self.allow(["actif"])

        specs, errors = tools.list_plugin_tools(reserved={"plugin_actif"})

        self.assertEqual(specs, [])
        self.assertTrue(any("collision" in message for message in errors))

    def test_description_comes_from_the_manifest(self):
        write_plugin(
            self.root, "decrit", manifest={"description": "Ma page de veille."}
        )
        write_plugin(self.root, "mcp", manifest={"mcp_description": "Depuis mcp."})
        write_plugin(self.root, "muet")
        self.allow(["decrit", "mcp", "muet"])

        specs = {spec["plugin"]: spec for spec in tools.list_plugin_tools()[0]}

        self.assertEqual(specs["decrit"]["description"], "Ma page de veille.")
        self.assertEqual(specs["mcp"]["description"], "Depuis mcp.")
        self.assertIn("Direct output", specs["muet"]["description"])

    def test_timeout_is_bounded_like_the_runtime(self):
        write_plugin(self.root, "lent", manifest={"timeout_s": 120})
        write_plugin(self.root, "rapide", manifest={"timeout_s": 2.5})
        self.allow(["lent", "rapide"])

        specs = {spec["plugin"]: spec for spec in tools.list_plugin_tools()[0]}

        self.assertEqual(specs["lent"]["timeout_s"], tools.MAX_PLUGIN_TOOL_TIMEOUT_S)
        self.assertEqual(specs["rapide"]["timeout_s"], 2.5)

    def test_module_entries_and_invalid_entries_produce_errors_or_nothing(self):
        write_plugin(self.root, "actif")
        self.allow(["actif", "Bad-Name"])
        specs, errors = tools.list_plugin_tools()
        self.assertEqual([spec["tool"] for spec in specs], ["plugin_actif"])
        self.assertTrue(errors)

        specs, _ = tools.list_plugin_tools(specs="pkg_module_plugin")
        self.assertEqual(specs, [])

    def test_input_schema_is_documented(self):
        schema = tools.PLUGIN_TOOL_INPUT_SCHEMA
        self.assertEqual(schema["required"], ["query"])
        self.assertIn("keyword_sets", schema["properties"])
        self.assertIn("lang", schema["properties"])
        self.assertIn("languages", schema["properties"])


class CallTests(PluginToolsTestCase):
    def test_output_is_returned_with_context(self):
        write_plugin(self.root, "demo")
        self.allow(["demo"])

        result = tools.call_plugin_tool(
            "demo", "bonjour", keyword_sets=[["a", "b"]], lang=["fr"]
        )

        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["plugin"], "demo")
        self.assertEqual(result["target"], "output")
        self.assertEqual(
            result["output"]["data"],
            {"brief": "bonjour", "langs": ["fr"], "sets": [["a", "b"]]},
        )
        self.assertGreaterEqual(result["duration_ms"], 0.0)
        json.dumps(result)

    def test_keyword_sets_default_to_the_query(self):
        write_plugin(self.root, "demo")
        self.allow(["demo"])

        result = tools.call_plugin_tool("demo", "une question")

        self.assertEqual(result["output"]["data"]["sets"], [["une question"]])

    def test_plugin_error_is_returned_not_raised(self):
        write_plugin(self.root, "casse", source=ERROR_PLUGIN.format(name="casse"))
        self.allow(["casse"])

        result = tools.call_plugin_tool("casse", "x")

        self.assertFalse(result["ok"])
        self.assertIsNone(result["output"])
        self.assertIn("boum du plugin", result["errors"][0])

    def test_disabled_plugin_is_refused(self):
        write_plugin(self.root, "demo", config="enabled = false\n")
        self.allow(["demo"])

        result = tools.call_plugin_tool("demo", "x")

        self.assertFalse(result["ok"])
        self.assertTrue(any("désactivé" in error for error in result["errors"]))

    def test_hors_allowlist_is_refused_by_the_call(self):
        # L'allowlist filtre le listing **et** l'appel : retirer un plugin de
        # l'allowlist après la construction du serveur le rend inexploitable.
        write_plugin(self.root, "demo")
        self.allow(["autre"])

        result = tools.call_plugin_tool("demo", "x")

        self.assertFalse(result["ok"])
        self.assertTrue(any("allowlist" in error for error in result["errors"]))

    def test_non_output_target_is_refused(self):
        write_plugin(
            self.root,
            "hits",
            source=HITS_PLUGIN.format(name="hits"),
            manifest={"target": "llm2"},
        )
        self.allow(["hits"])

        result = tools.call_plugin_tool("hits", "x")

        self.assertFalse(result["ok"])
        self.assertTrue(any("output" in error for error in result["errors"]))

    def test_unknown_and_invalid_names(self):
        self.allow([])
        for name in ("absent", "../evil", "Bad-Name", ""):
            result = tools.call_plugin_tool(name, "x")
            self.assertFalse(result["ok"], name)
            self.assertIsNone(result["output"], name)

    def test_huge_data_is_refused_by_the_runtime_rule(self):
        write_plugin(self.root, "enorme", source=HUGE_PLUGIN.format(name="enorme"))
        self.allow(["enorme"])

        result = tools.call_plugin_tool("enorme", "x")

        self.assertFalse(result["ok"])
        self.assertTrue(any("data dépasse" in error for error in result["errors"]))

    def test_no_configuration_or_secret_in_the_result(self):
        write_plugin(self.root, "demo", config='enabled = true\napi_key = "s3cr3t"\n')
        self.allow(["demo"])

        result = tools.call_plugin_tool("demo", "x")

        rendered = json.dumps(result)
        self.assertNotIn("s3cr3t", rendered)
        self.assertNotIn("api_key", rendered)

    def test_async_call_times_out_without_raising(self):
        write_plugin(self.root, "lent", source=SLOW_PLUGIN.format(name="lent"))
        self.allow(["lent"])

        result = asyncio.run(tools.call_plugin_tool_async("lent", "x", timeout_s=0.2))

        self.assertFalse(result["ok"])
        self.assertIn("délai", result["errors"][0])


class FetchURLTests(PluginToolsTestCase):
    def test_robots_cache_is_built_from_the_config_and_honoured(self):
        from brained_search import fetch_service
        from brained_search.scrape import RefusedURLError

        calls = {}

        class _Disallow:
            async def allows(self, url):
                calls["asked"] = url
                return False

        config = BrainedSearchConfig()
        with mock.patch(
            "brained_search.fetch_service._get_robots_cache",
            lambda ua, ttl=None: (calls.update(ua=ua, ttl=ttl), _Disallow())[1],
        ):
            fetch = fetch_service.make_fetch_url(config)
            self.assertEqual(calls["ua"], config.user_agent)
            with mock.patch(
                "brained_search.scrape._resolve_public_ips",
                lambda url: _resolved(["93.184.216.34"])(url),
            ):
                with self.assertRaises(RefusedURLError) as caught:
                    asyncio.run(fetch("https://example.org/private"))

        self.assertIn("robots.txt", str(caught.exception))
        self.assertEqual(calls["asked"], "https://example.org/private")

    def test_fetch_passes_the_robots_cache_to_the_scraper(self):
        from brained_search import fetch_service

        sentinel = object()
        seen = {}

        async def fake(url, **kwargs):
            seen.update(kwargs)
            return "T", "texte", None

        fetch = fetch_service.make_fetch_url(BrainedSearchConfig())
        with mock.patch(
            "brained_search.fetch_service._get_robots_cache",
            lambda ua, ttl=None: sentinel,
        ):
            fetch = fetch_service.make_fetch_url(BrainedSearchConfig())
        with mock.patch("brained_search.fetch_service.extract_page_content", fake):
            asyncio.run(fetch("https://example.org/", timeout=2))

        self.assertIs(seen["robots"], sentinel)
        self.assertTrue(seen["respect_robots"])

    def test_timeout_helper_bounds_the_budget(self):
        from brained_search.plugin_runtime import plugin_fetch_timeout

        self.assertEqual(plugin_fetch_timeout(None), 10.0)
        self.assertEqual(plugin_fetch_timeout("2"), 2.0)
        self.assertEqual(plugin_fetch_timeout(0), 10.0)
        self.assertEqual(plugin_fetch_timeout(120), 60.0)

    def _services(self):
        from brained_search.plugin_runtime import make_fetch_url

        class _Orchestrator:
            config = BrainedSearchConfig()

        return make_fetch_url(_Orchestrator())

    def test_fetch_returns_a_bounded_serialisable_dict(self):
        page_text = "Un paragraphe utile. " * 2000

        async def fake(url, **kwargs):
            self.assertEqual(kwargs["respect_robots"], True)
            return "Titre de la page", page_text, "2024-01-01"

        fetch = self._services()
        with mock.patch("brained_search.fetch_service.extract_page_content", fake):
            page = asyncio.run(fetch("https://example.org/page", timeout=3))

        self.assertEqual(page["url"], "https://example.org/page")
        self.assertEqual(page["title"], "Titre de la page")
        self.assertLessEqual(len(page["text"]), 20000)
        self.assertTrue(page["passages"])
        self.assertLessEqual(len(page["passages"]), 20)
        json.dumps(page)

    def test_fetch_refusal_is_propagated(self):
        from brained_search.scrape import RefusedURLError

        async def refused(url, **kwargs):
            raise RefusedURLError("hôte privé")

        fetch = self._services()
        with mock.patch("brained_search.fetch_service.extract_page_content", refused):
            with self.assertRaises(RefusedURLError):
                asyncio.run(fetch("http://127.0.0.1/x", timeout=2))

    def test_fetch_timeout_is_reported_as_timeout(self):
        async def slow(url, **kwargs):
            await asyncio.sleep(5)

        fetch = self._services()
        with mock.patch("brained_search.fetch_service.extract_page_content", slow):
            with self.assertRaises(TimeoutError):
                asyncio.run(fetch("https://example.org", timeout=0.2))

    def test_fetch_rejects_empty_urls(self):
        fetch = self._services()
        for value in ("", "   ", None, 5):
            with self.assertRaises(ValueError, msg=repr(value)):
                asyncio.run(fetch(value))

    def test_build_plugin_services_exposes_fetch_url_and_shared_searxng(self):
        from brained_search.plugin_runtime import build_plugin_services

        sentinel = object()

        class _Orchestrator:
            config = BrainedSearchConfig()
            shared_searxng = sentinel

        services = build_plugin_services(_Orchestrator())

        self.assertIs(services.searxng, sentinel)
        self.assertTrue(callable(services.fetch_url))
        self.assertEqual(services.config, {})

    def test_plugin_services_fetch_url_defaults_to_none(self):
        self.assertIsNone(sp.PluginServices().fetch_url)


def _resolved(ips):
    """Faux ``_resolve_public_ips`` : aucune résolution DNS réelle."""

    async def _inner(url):
        return list(ips)

    return _inner


def _payload_of(result):
    """Charge JSON d'un retour ``call_tool`` (contenu texte du SDK)."""
    content = result[0] if isinstance(result, (tuple, list)) else result
    if isinstance(content, (tuple, list)):
        content = content[0]
    return json.loads(content.text)


class FakeOrchestrator:
    """Orchestrateur minimal : config réelle, pas de SearXNG, pas de réseau."""

    def __init__(self):
        self.config = BrainedSearchConfig()
        self.shared_searxng = None


class MCPServerTests(PluginToolsTestCase):
    """``create_server`` expose les outils des plugins actifs (métadonnées)."""

    def _server(self, **kwargs):
        from brained_search.mcp_server import create_server

        return create_server(FakeOrchestrator(), **kwargs)

    async def _names(self, server):
        return {tool.name for tool in await server.list_tools()}

    def test_active_output_plugin_gets_a_tool(self):
        write_plugin(self.root, "demo", manifest={"description": "Veille."})
        self.allow(["demo"])

        server = self._server()
        names = asyncio.run(self._names(server))

        self.assertIn("plugin_demo", names)
        # Les outils fixes restent exposés.
        self.assertIn("brained_search", names)

    def test_disabled_plugin_disappears_after_rebuilding(self):
        write_plugin(self.root, "demo")
        self.allow(["demo"])
        self.assertIn("plugin_demo", asyncio.run(self._names(self._server())))

        sp.set_plugin_enabled(self.root, "demo", False)
        names = asyncio.run(self._names(self._server()))

        self.assertNotIn("plugin_demo", names)

    def test_plugin_tools_are_not_filtered_by_the_fixed_selection(self):
        write_plugin(self.root, "demo")
        self.allow(["demo"])

        server = self._server(tools={"brained_search"})
        names = asyncio.run(self._names(server))

        self.assertIn("brained_search", names)
        self.assertIn("plugin_demo", names)
        self.assertNotIn("settings", names)

    def test_tool_call_returns_the_plugin_output(self):
        write_plugin(self.root, "demo")
        self.allow(["demo"])
        server = self._server()

        result = asyncio.run(server.call_tool("plugin_demo", {"query": "bonjour"}))
        payload = _payload_of(result)

        self.assertTrue(payload["ok"], payload["errors"])
        self.assertEqual(payload["plugin"], "demo")
        self.assertEqual(payload["target"], "output")

    def test_tool_call_accepts_languages_alias(self):
        write_plugin(self.root, "demo")
        self.allow(["demo"])
        server = self._server()

        result = asyncio.run(
            server.call_tool("plugin_demo", {"query": "bonjour", "languages": ["fr"]})
        )
        payload = _payload_of(result)

        self.assertTrue(payload["ok"], payload["errors"])
        self.assertEqual(payload["output"]["data"]["langs"], ["fr"])

    def test_tool_call_rejects_conflicting_language_aliases(self):
        write_plugin(self.root, "demo")
        self.allow(["demo"])
        server = self._server()

        result = asyncio.run(
            server.call_tool(
                "plugin_demo",
                {"query": "bonjour", "lang": ["fr"], "languages": ["en"]},
            )
        )
        payload = _payload_of(result)

        self.assertFalse(payload["ok"])
        self.assertIn("lang", payload["errors"][0])
        self.assertIn("languages", payload["errors"][0])

    def test_tool_call_on_error_plugin_does_not_break_the_server(self):
        write_plugin(self.root, "casse", source=ERROR_PLUGIN.format(name="casse"))
        self.allow(["casse"])
        server = self._server()

        result = asyncio.run(server.call_tool("plugin_casse", {"query": "x"}))

        self.assertTrue(result)
        self.assertIn("boum du plugin", str(result))

    def test_plugin_tools_selection_is_honoured(self):
        write_plugin(self.root, "demo")
        write_plugin(self.root, "autre")
        self.allow(["demo", "autre"])

        none_selected = asyncio.run(self._names(self._server(plugin_tools=set())))
        only_demo = asyncio.run(self._names(self._server(plugin_tools={"plugin_demo"})))
        unknown = asyncio.run(
            self._names(self._server(plugin_tools={"plugin_inconnu"}))
        )

        self.assertNotIn("plugin_demo", none_selected)
        self.assertNotIn("plugin_autre", none_selected)
        self.assertIn("brained_search", none_selected)
        self.assertIn("plugin_demo", only_demo)
        self.assertNotIn("plugin_autre", only_demo)
        self.assertIn("brained_search", only_demo)
        self.assertNotIn("plugin_demo", unknown)
        self.assertIn("brained_search", unknown)

    def test_default_selection_exposes_every_active_plugin(self):
        write_plugin(self.root, "demo")
        write_plugin(self.root, "autre")
        self.allow(["demo", "autre"])

        names = asyncio.run(self._names(self._server()))

        self.assertIn("plugin_demo", names)
        self.assertIn("plugin_autre", names)

    def test_public_helper_lists_dynamic_names(self):
        from brained_search.mcp_server import plugin_tool_names

        write_plugin(self.root, "demo")
        write_plugin(self.root, "hors_liste")
        self.allow(["demo"])

        self.assertEqual(plugin_tool_names(), ["plugin_demo"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


class ServicesPropagationTests(PluginToolsTestCase):
    def test_loader_keeps_fetch_url_when_merging_the_plugin_config(self):
        write_plugin(
            self.root,
            "demo",
            source=SERVICES_PLUGIN.format(name="demo"),
            config="enabled = true\nthreshold = 2\n",
        )

        async def fetch(url, timeout=None):  # pragma: no cover - jamais appelé
            return {}

        plugin, errors = sp.load_plugin(
            "demo", root=self.root, services=sp.PluginServices(fetch_url=fetch)
        )

        self.assertEqual(errors, [])
        # Le plugin reçoit le même objet services (fetch_url conservé) et sa
        # configuration fusionnée.
        report = sp.test_plugin(plugin=plugin, brief="x", timeout_s=1.0)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["output"]["data"], {"has_fetch": True, "threshold": 2})

    def test_runtime_loader_services_carry_fetch_url(self):
        from brained_search.plugin_runtime import PluginRuntime

        runtime = PluginRuntime(FakeOrchestrator())
        seen = {}

        def loader(services=None):
            seen["services"] = services
            return [], []

        runtime.call_loader(loader)

        self.assertIsNotNone(seen["services"].fetch_url)
        self.assertTrue(callable(seen["services"].fetch_url))
        self.assertIsNone(seen["services"].searxng)


class UrlPluginMCPServerTests(PluginToolsTestCase):
    def test_generated_url_plugin_is_exposed_and_called_with_fake_fetch(self):
        from brained_search.mcp_server import create_server

        sp.create_url_plugin(self.root, "veille", "https://example.org/page")
        sp.set_plugin_enabled(self.root, "veille", True)
        self.allow(["veille"])

        class _Fetch:
            def __init__(self):
                self.calls = []

            async def __call__(self, url, timeout=None):
                self.calls.append(url)
                return {
                    "url": url,
                    "title": "Titre",
                    "text": "Texte.",
                    "passages": [{"text": "Extrait", "url": url, "title": "Titre"}],
                }

        fetch = _Fetch()
        with mock.patch(
            "brained_search.mcp_server.build_plugin_services",
            lambda orchestrator: sp.PluginServices(fetch_url=fetch),
        ):
            server = create_server(FakeOrchestrator())
            result = asyncio.run(
                server.call_tool("plugin_veille", {"query": "peu importe"})
            )

        payload = _payload_of(result)
        self.assertTrue(payload["ok"], payload["errors"])
        self.assertEqual(payload["output"]["data"]["items"][0]["snippet"], "Extrait")
        self.assertEqual(fetch.calls, ["https://example.org/page"])
