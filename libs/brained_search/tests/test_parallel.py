"""Tests du service Parallel (MCP public, sans inscription) et de ses plugins.

Aucun réseau : la frontière remplacée est ``parallel_service._mcp_web_search``
(le transport MCP réel). Tout le reste est le code réel : normalisation des
requêtes, bornes et codes d'erreur, validation du contrat (``date`` des
passages), plugins livrés dans ``examples/brained_plugins``, routage du runtime
par cible et par profil, bloc ``plugin_results`` de ``fast_search`` et bloc
``<web_source plugin=…>`` de sum_LLM. Le test de bout en bout charge les
plugins livrés avec le chargeur réel et remplace le service au niveau de
``fetch_service``.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import fetch_service as bs_fetch  # noqa: E402
from brained_search import llm1 as bs_llm1  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search import parallel_service as bs_parallel  # noqa: E402
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.fetch_service import (  # noqa: E402
    build_plugin_services,
    complete_plugin_services,
    default_plugin_services,
)
from brained_search.models import Passage, SearchOptions, SearchRequest  # noqa: E402
from brained_search.parallel_service import (  # noqa: E402
    PARALLEL_MAX_QUERIES,
    ParallelSearchError,
    normalize_queries,
    parallel_timeout,
    parallel_web_search,
)
from brained_search.search_plugins import (  # noqa: E402
    BUILTIN_PLUGIN_SPECS,
    BUILTIN_PLUGINS_ROOT,
    PluginOutput,
    PluginPassage,
    PluginServices,
    describe_plugins,
    load_plugins,
    validate_plugin,
)
from brained_search.search_plugins.contract import normalize_source_date  # noqa: E402

#: Racine des plugins intégrés au paquet (celle du service, pas une copie).
_BUILTIN = BUILTIN_PLUGINS_ROOT

#: Contexte « instance neuve » : aucune variable d'allowlist, même vide.
_FRESH_ENV = (
    "BRAINED_PIPELINE_PLUGINS",
    "BRAINDED_PIPELINE_PLUGINS",
)


@contextlib.contextmanager
def _no_allowlist_env():
    """Retire l'allowlist de l'environnement (une valeur vide serait explicite)."""
    with mock.patch.dict(os.environ, {}, clear=False):
        for name in _FRESH_ENV:
            os.environ.pop(name, None)
        yield


def _load_plugin_class(folder: str):
    """Classe ``Plugin`` d'un plugin intégré, chargée depuis son fichier."""
    path = _BUILTIN / folder / "plugin.py"
    spec = importlib.util.spec_from_file_location(f"builtin_{folder}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Plugin


def _tool_result(
    results=None,
    *,
    is_error=False,
    structured=True,
    raw_text=None,
):
    """Réponse d'outil MCP factice, au format du SDK ``mcp``."""
    if raw_text is None:
        raw_text = json.dumps({"results": results})
    content = [SimpleNamespace(type="text", text=raw_text)] if raw_text else []
    return SimpleNamespace(
        content=content,
        isError=is_error,
        structuredContent={"results": results} if structured and not is_error else None,
    )


class _FakeParallel:
    """Service parallel_search factice : enregistre les appels, rend des items."""

    def __init__(self, items=None, error=None, delay=0.0):
        self.items = items or []
        self.error = error
        self.delay = delay
        self.calls: list[dict] = []

    async def __call__(self, objective, keyword_sets, timeout_s=None, max_results=None):
        self.calls.append(
            {
                "objective": objective,
                "keyword_sets": [list(s) for s in keyword_sets],
                "timeout_s": timeout_s,
                "max_results": max_results,
            }
        )
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return list(self.items)


def _items(*urls, text="extrait parallel", date="2019-07-22", title="Titre"):
    return [{"url": url, "title": title, "date": date, "text": text} for url in urls]


# --------------------------------------------------------------------- contrat


class SourceDateTests(unittest.TestCase):
    """``normalize_source_date`` : une date lisible ou rien, jamais inventée."""

    def test_plain_date_is_kept(self):
        self.assertEqual(normalize_source_date("2019-07-22"), "2019-07-22")

    def test_timestamp_is_cut_to_its_date_part(self):
        self.assertEqual(normalize_source_date("2019-07-22T10:30:00Z"), "2019-07-22")

    def test_invalid_values_give_none(self):
        for value in ("", "  ", "yesterday", "22/07/2019", "2019-13-01", None, 42):
            self.assertIsNone(normalize_source_date(value), value)

    def test_plugin_passage_normalizes_its_date(self):
        passage = PluginPassage(
            text="texte", source="https://example.com", date="2019-07-22T10:00:00Z"
        )
        self.assertEqual(passage.date, "2019-07-22")

    def test_plugin_passage_accepts_missing_date(self):
        passage = PluginPassage(text="texte", source="https://example.com")
        self.assertIsNone(passage.date)


# ------------------------------------------------------------------ normalisation


class QueryNormalizationTests(unittest.TestCase):
    """Ensembles de mots-clés → requêtes Parallel (3 à 6 mots, dédoublonnées)."""

    def test_terms_are_joined_and_capped_at_six_words(self):
        self.assertEqual(
            normalize_queries([["a", "b", "c", "d", "e", "f", "g", "h"]]),
            ["a b c d e f"],
        )

    def test_duplicates_and_empties_are_dropped(self):
        self.assertEqual(
            normalize_queries([["a", "b"], [" a ", "b"], ["", "  "], ["c"]]),
            ["a b", "c"],
        )

    def test_query_count_is_capped(self):
        sets = [[f"mot{i}"] for i in range(PARALLEL_MAX_QUERIES + 3)]
        self.assertEqual(len(normalize_queries(sets)), PARALLEL_MAX_QUERIES)

    def test_invalid_inputs_give_no_query(self):
        values: tuple[object, ...] = (None, "requete", 42, [], [[]])
        for value in values:
            self.assertEqual(normalize_queries(value), [], value)


class ParallelTimeoutTests(unittest.TestCase):
    """Le délai du service : défaut 10 s, plafond 30 s."""

    def test_defaults_and_clamps(self):
        self.assertEqual(parallel_timeout(None), 10.0)
        self.assertEqual(parallel_timeout(0), 10.0)
        self.assertEqual(parallel_timeout(-3), 10.0)
        self.assertEqual(parallel_timeout("bogue"), 10.0)
        self.assertEqual(parallel_timeout(5.0), 5.0)
        self.assertEqual(parallel_timeout(120.0), 30.0)


# ---------------------------------------------------------------------- service


class ParallelServiceTests(unittest.IsolatedAsyncioTestCase):
    """``parallel_web_search`` : parsing, bornes, dédup, erreurs sans relance."""

    def _patched(self, result=None, error=None):
        async def fake_mcp(objective, queries, timeout_s, url=None):
            if error is not None:
                raise error
            return result

        return mock.patch.object(bs_parallel, "_mcp_web_search", side_effect=fake_mcp)

    async def test_results_are_normalized_from_structured_content(self):
        result = _tool_result(
            [
                {
                    "url": "https://example.com/a",
                    "title": "Titre",
                    "publish_date": "2019-07-22T08:00:00Z",
                    "excerpts": ["Premier extrait", "Second extrait"],
                }
            ]
        )
        with self._patched(result=result):
            items = await parallel_web_search("le brief", [["a", "b"]], timeout_s=5)
        self.assertEqual(len(items), 2)
        for item in items:
            self.assertEqual(item["url"], "https://example.com/a")
            self.assertEqual(item["title"], "Titre")
            self.assertEqual(item["date"], "2019-07-22")
        self.assertEqual(
            [item["text"] for item in items],
            ["Premier extrait", "Second extrait"],
        )

    async def test_results_are_parsed_from_text_json(self):
        raw = json.dumps(
            {"results": [{"url": "https://example.com/b", "excerpts": ["texte"]}]}
        )
        result = _tool_result(raw_text=f"```json\n{raw}\n```", structured=False)
        with self._patched(result=result):
            items = await parallel_web_search("le brief", [["a"]])
        self.assertEqual(items[0]["url"], "https://example.com/b")
        self.assertIsNone(items[0]["date"])

    async def test_bounds_dedup_and_skips(self):
        many_excerpts = [f"extrait numéro {i}" for i in range(10)]
        results = [
            {
                "url": "https://example.com/keep",
                "title": "t" * 500,
                "publish_date": "pas une date",
                "excerpts": ["texte unique"] + many_excerpts,
            },
            {"url": "https://example.com/keep", "excerpts": ["texte unique"]},
            {"url": "https://example.com/no-excerpt", "excerpts": []},
            {"url": "ftp://refused.example/", "excerpts": ["refusé"]},
            {"url": "", "excerpts": ["sans url"]},
            "pas un dictionnaire",
            {
                "url": "https://example.com/last",
                "excerpts": [f"texte long {i}" for i in range(5)],
            },
        ]
        with self._patched(result=_tool_result(results)):
            items = await parallel_web_search("le brief", [["a"]], max_results=3)
        urls = [item["url"] for item in items]
        self.assertEqual(
            urls,
            [
                "https://example.com/keep",
                "https://example.com/keep",
                "https://example.com/keep",
            ],
        )
        self.assertEqual(len(items[0]["title"]), 300)
        self.assertIsNone(items[0]["date"])
        self.assertLessEqual(len(items), 3)

    async def test_no_keyword_set_means_no_call(self):
        calls: list = []

        async def fake_mcp(*_args, **_kwargs):
            calls.append(1)
            return _tool_result([])

        with mock.patch.object(bs_parallel, "_mcp_web_search", side_effect=fake_mcp):
            items = await parallel_web_search("le brief", [])
        self.assertEqual(items, [])
        self.assertEqual(calls, [])

    async def test_rate_limit_maps_to_rate_limited_without_retry(self):
        calls: list = []

        class _HTTPError(Exception):
            def __init__(self):
                super().__init__("HTTP 429")
                self.response = SimpleNamespace(status_code=429)

        async def fake_mcp(*_args, **_kwargs):
            calls.append(1)
            raise _HTTPError()

        with mock.patch.object(bs_parallel, "_mcp_web_search", side_effect=fake_mcp):
            with self.assertRaises(ParallelSearchError) as caught:
                await parallel_web_search("le brief", [["a"]])
        self.assertEqual(caught.exception.code, "rate_limited")
        self.assertIn("429", str(caught.exception))
        self.assertEqual(len(calls), 1)

    async def test_tool_error_with_rate_limit_text_is_rate_limited(self):
        result = _tool_result(
            [], is_error=True, raw_text="Rate limited by upstream API"
        )
        with self._patched(result=result):
            with self.assertRaises(ParallelSearchError) as caught:
                await parallel_web_search("le brief", [["a"]])
        self.assertEqual(caught.exception.code, "rate_limited")

    async def test_tool_error_without_rate_limit_is_mcp_error(self):
        result = _tool_result([], is_error=True, raw_text="boom côté serveur")
        with self._patched(result=result):
            with self.assertRaises(ParallelSearchError) as caught:
                await parallel_web_search("le brief", [["a"]])
        self.assertEqual(caught.exception.code, "mcp_error")

    async def test_timeout_is_reported_without_retry(self):
        calls: list = []

        async def slow_mcp(*_args, **_kwargs):
            calls.append(1)
            await asyncio.sleep(1.0)

        with mock.patch.object(bs_parallel, "_mcp_web_search", side_effect=slow_mcp):
            with self.assertRaises(ParallelSearchError) as caught:
                await parallel_web_search("le brief", [["a"]], timeout_s=0.05)
        self.assertEqual(caught.exception.code, "timeout")
        self.assertEqual(len(calls), 1)

    async def test_malformed_response_is_bad_response(self):
        for result in (
            _tool_result(raw_text="pas du json", structured=False),
            _tool_result(raw_text="", structured=False),
            SimpleNamespace(content=[], isError=False, structuredContent={"autre": 1}),
            SimpleNamespace(
                content=[], isError=False, structuredContent={"results": 3}
            ),
        ):
            with self._patched(result=result):
                with self.assertRaises(ParallelSearchError) as caught:
                    await parallel_web_search("le brief", [["a"]])
            self.assertEqual(caught.exception.code, "bad_response")

    async def test_oversized_response_is_refused(self):
        big = "x" * (bs_parallel.PARALLEL_RESPONSE_MAX_CHARS + 1)
        result = SimpleNamespace(
            content=[SimpleNamespace(type="text", text=big)],
            isError=False,
            structuredContent=None,
        )
        with self._patched(result=result):
            with self.assertRaises(ParallelSearchError) as caught:
                await parallel_web_search("le brief", [["a"]])
        self.assertEqual(caught.exception.code, "bad_response")


# ------------------------------------------------------------------- services


class ServicesWiringTests(unittest.TestCase):
    """Le service Parallel est injecté comme ``fetch_url`` : partout ou nulle part."""

    def test_runtime_services_expose_parallel_search(self):
        services = build_plugin_services()
        self.assertIs(services.parallel_search, parallel_web_search)

    def test_default_services_expose_parallel_search(self):
        self.assertIs(default_plugin_services().parallel_search, parallel_web_search)

    def test_complete_fills_missing_parallel_search_and_keeps_given(self):
        given = _FakeParallel()
        completed = complete_plugin_services(
            PluginServices(
                fetch_url=lambda url, timeout=None: {}, parallel_search=given
            )
        )
        self.assertIs(completed.parallel_search, given)
        filled = complete_plugin_services(PluginServices())
        self.assertIs(filled.parallel_search, parallel_web_search)


# -------------------------------------------------------------------- plugins


class ShippedPluginTests(unittest.IsolatedAsyncioTestCase):
    """Les plugins livrés : contrat valide, appels justes, sorties par famille."""

    def _context(self, keyword_sets=None):
        from brained_search.search_plugins import PluginContext

        return PluginContext(
            brief="brief de test parallel",
            keyword_sets=(
                keyword_sets if keyword_sets is not None else [["rust", "safety"]]
            ),
            languages=["en"],
            user_id=None,
            timeout_s=12.0,
            search_id="test123",
        )

    def test_both_plugins_pass_the_contract(self):
        for folder in ("parallel_search", "parallel_fast"):
            errors = validate_plugin(_load_plugin_class(folder)(services=None))
            self.assertEqual(errors, [], folder)

    async def test_parallel_search_maps_items_to_passages(self):
        plugin = _load_plugin_class("parallel_search")(services=None)
        service = _FakeParallel(_items("https://example.com/a"))
        plugin.services = PluginServices(parallel_search=service)
        output = await plugin.search(self._context())
        self.assertIsInstance(output, PluginOutput)
        self.assertEqual(len(output.passages), 1)
        passage = output.passages[0]
        self.assertEqual(passage.url, "https://example.com/a")
        self.assertEqual(passage.source, "https://example.com/a")
        self.assertEqual(passage.date, "2019-07-22")
        self.assertEqual(service.calls[0]["objective"], "brief de test parallel")
        self.assertEqual(service.calls[0]["keyword_sets"], [["rust", "safety"]])
        self.assertEqual(service.calls[0]["max_results"], plugin.max_results)

    async def test_parallel_search_without_service_fails_explicitly(self):
        plugin = _load_plugin_class("parallel_search")(services=None)
        with self.assertRaises(RuntimeError):
            await plugin.search(self._context())

    async def test_parallel_fast_maps_items_to_a_data_block(self):
        plugin = _load_plugin_class("parallel_fast")(services=None)
        service = _FakeParallel(_items("https://example.com/a"))
        plugin.services = PluginServices(parallel_search=service)
        output = await plugin.search(self._context())
        self.assertEqual(output.passages, [])
        block = output.data
        self.assertIn("Parallel", block["title"])
        self.assertIn("brief de test parallel", block["summary"])
        self.assertEqual(block["items"][0]["url"], "https://example.com/a")
        self.assertEqual(block["items"][0]["date"], "2019-07-22")

    async def test_parallel_fast_without_service_fails_explicitly(self):
        plugin = _load_plugin_class("parallel_fast")(services=None)
        with self.assertRaises(RuntimeError):
            await plugin.search(self._context())

    async def test_empty_items_give_an_empty_output(self):
        for folder in ("parallel_search", "parallel_fast"):
            plugin = _load_plugin_class(folder)(services=None)
            plugin.services = PluginServices(parallel_search=_FakeParallel([]))
            output = await plugin.search(self._context())
            self.assertEqual(output, PluginOutput(), folder)


# ------------------------------------------------------------------ sum_LLM


class Llm1BlockTests(unittest.TestCase):
    """Le bloc ``<web_source plugin=…>`` rend la date, échappée."""

    def _passage(self, **metadata):
        return Passage(
            id="x1",
            kind="plugin",
            text="texte du plugin",
            source="https://example.com/a",
            url="https://example.com/a",
            title='Titre "guillemets"',
            date="2019-07-22",
            metadata={"plugin": "parallel_search", **metadata},
        )

    def test_plugin_passage_renders_date_and_plugin(self):
        block = bs_llm1.build_passages_block([self._passage()])
        self.assertIn('<web_source id="x1" url="https://example.com/a"', block)
        self.assertIn('date="2019-07-22"', block)
        self.assertIn('plugin="parallel_search"', block)
        self.assertIn("texte du plugin", block)

    def test_attributes_are_escaped(self):
        block = bs_llm1.build_passages_block([self._passage()])
        self.assertIn('title="Titre &quot;guillemets&quot;"', block)

    def test_passage_without_date_has_no_date_attribute(self):
        passage = self._passage()
        passage = passage.model_copy(update={"date": None})
        block = bs_llm1.build_passages_block([passage])
        self.assertNotIn("date=", block)


# -------------------------------------------------------------------- runtime


class _EmptyProvider:
    name = "empty"

    async def search(self, *_args, **_kwargs):
        return []


class _BaseRuntime(unittest.IsolatedAsyncioTestCase):
    """Orchestrateur hors ligne, requête type, service Parallel factice."""

    def _orchestrator(self, plugins):
        config = BrainedSearchConfig(
            search_provider=_EmptyProvider(),
            llm1=None,
            llm2=None,
            rag_backend=None,
            langsearch_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.plugin_loader = self._loader(plugins)
        return orchestrator

    @staticmethod
    def _loader(plugins):
        def load(services=None):
            return list(plugins), []

        return load

    @contextlib.contextmanager
    def _offline(self, orchestrator):
        with (
            mock.patch.object(orchestrator, "langsearch_provider", return_value=None),
            mock.patch.object(orchestrator, "anysearch_provider", return_value=None),
            mock.patch.object(orchestrator, "api_providers", return_value={}),
            mock.patch.object(orchestrator, "paid_allowed", return_value=False),
        ):
            yield

    def _request(self, profile="balanced"):
        return SearchRequest(
            brief="Brief de test suffisamment long pour la validation.",
            keyword_sets=[["parallel", "search"]],
            sources=["web"],
            profile=profile,
            options=SearchOptions(
                lang=["en"],
                use_llm2=False,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
            ),
        )

    def _plugin(self, folder, service):
        plugin = _load_plugin_class(folder)(services=None)
        plugin.services = PluginServices(parallel_search=service)
        return plugin


class RuntimeRoutingTests(_BaseRuntime):
    """fast → bloc séparé ; balanced → corpus de sum_LLM ; erreurs nommées."""

    async def test_balanced_sends_parallel_passages_to_the_corpus(self):
        service = _FakeParallel(
            _items("https://parallel.example/a", text="extrait parallel balanced")
        )
        plugin = self._plugin("parallel_search", service)
        orchestrator = self._orchestrator([plugin])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request("balanced"))
        parallel_passages = [p for p in result.passages if p.kind == "plugin"]
        self.assertTrue(parallel_passages)
        self.assertEqual(parallel_passages[0].date, "2019-07-22")
        self.assertEqual(parallel_passages[0].metadata, {"plugin": "parallel_search"})
        self.assertEqual(result.plugin_results, {})

    async def test_fast_returns_the_parallel_block_beside_the_answer(self):
        service = _FakeParallel(
            _items("https://parallel.example/a", text="extrait parallel fast")
        )
        plugin = self._plugin("parallel_fast", service)
        orchestrator = self._orchestrator([plugin])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request("fast"))
        self.assertIn("parallel_fast", result.plugin_results)
        block = result.plugin_results["parallel_fast"]
        self.assertEqual(block["items"][0]["url"], "https://parallel.example/a")
        self.assertEqual(block["items"][0]["date"], "2019-07-22")
        # le bloc est séparé : rien de Parallel dans les passages ni l'answer
        self.assertFalse([p for p in result.passages if p.kind == "plugin"])
        self.assertNotIn("extrait parallel fast", result.answer)
        self.assertIsInstance(result.answer, str)

    async def test_fast_does_not_run_the_balanced_plugin_and_reciprocal(self):
        service = _FakeParallel(_items("https://parallel.example/a"))
        fast_only = self._plugin("parallel_fast", service)
        balanced_only = self._plugin("parallel_search", service)
        orchestrator = self._orchestrator([fast_only, balanced_only])
        with self._offline(orchestrator):
            fast = await orchestrator.research_raw(self._request("fast"))
            balanced = await orchestrator.research_raw(self._request("balanced"))
        self.assertIn("parallel_fast", fast.plugin_results)
        self.assertNotIn("parallel_search", fast.plugin_results)
        self.assertEqual(balanced.plugin_results, {})
        self.assertTrue([p for p in balanced.passages if p.kind == "plugin"])

    async def test_service_error_is_reported_and_search_continues(self):
        service = _FakeParallel(
            error=ParallelSearchError(
                "rate_limited",
                "parallel : limite de débit (429), sans nouvelle tentative",
            )
        )
        plugin = self._plugin("parallel_search", service)
        orchestrator = self._orchestrator([plugin])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request("balanced"))
        stages = {e.stage: e for e in result.partial_errors}
        self.assertIn("plugin:parallel_search", stages)
        self.assertIn("limite de débit", stages["plugin:parallel_search"].error)
        self.assertFalse([p for p in result.passages if p.kind == "plugin"])
        self.assertIsInstance(result.answer, str)


class ShippedPluginsEndToEndTests(_BaseRuntime):
    """Les dossiers livrés chargent avec le chargeur réel (manifestes valides).

    Le chargeur réel lit les manifestes et instancie les plugins avec les
    services du runtime ; seule la frontière réseau est remplacée (le service
    Parallel patché dans ``fetch_service``, là où le runtime le construit).
    """

    async def test_shipped_plugins_load_and_route(self):
        import shutil
        import tempfile

        service = _FakeParallel(_items("https://parallel.example/doc"))
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(bs_fetch, "parallel_web_search", new=service),
        ):
            root = Path(tmp)
            for folder in ("parallel_search", "parallel_fast"):
                shutil.copytree(_BUILTIN / folder, root / folder)
                (root / folder / "config.toml").write_text(
                    "enabled = true\n", encoding="utf-8"
                )

            def load(services=None):
                return load_plugins(
                    ["parallel_search", "parallel_fast"],
                    services=services,
                    root=root,
                )

            orchestrator = self._orchestrator([])
            orchestrator.plugin_loader = load
            with self._offline(orchestrator):
                fast = await orchestrator.research_raw(self._request("fast"))
                balanced = await orchestrator.research_raw(self._request("balanced"))
        self.assertEqual(len(service.calls), 2)
        self.assertIn("parallel_fast", fast.plugin_results)
        self.assertEqual(
            fast.plugin_results["parallel_fast"]["items"][0]["url"],
            "https://parallel.example/doc",
        )
        self.assertFalse([p for p in fast.passages if p.kind == "plugin"])
        plugin_passages = [p for p in balanced.passages if p.kind == "plugin"]
        self.assertTrue(plugin_passages)
        self.assertEqual(plugin_passages[0].url, "https://parallel.example/doc")
        self.assertEqual(plugin_passages[0].date, "2019-07-22")


class DefaultActivationTests(unittest.TestCase):
    """Plugins intégrés actifs par défaut : instance neuve = rien à faire.

    Le conftest pose ``BRAINED_PIPELINE_PLUGINS=""`` pour toute la suite (un
    choix explicite de n'autoriser rien) : ces tests retirent la variable pour
    retrouver l'état d'une instance neuve, ou la posent pour les replis.
    """

    def test_absent_allowlist_loads_the_builtin_plugins(self):
        import tempfile

        with _no_allowlist_env(), tempfile.TemporaryDirectory() as tmp:
            # aucune racine configurée : le repli intégré sert les plugins
            with mock.patch.dict(
                os.environ, {"BRAINED_PIPELINE_PLUGINS_DIR": tmp}, clear=False
            ):
                plugins, errors = load_plugins()
        self.assertEqual(errors, [])
        self.assertEqual(
            [plugin.name for plugin in plugins], list(BUILTIN_PLUGIN_SPECS)
        )
        self.assertEqual([plugin.target for plugin in plugins], ["llm1", "output"])
        self.assertEqual(
            [plugin.profiles for plugin in plugins],
            [["balanced"], ["fast"]],
        )
        self.assertTrue(all(plugin.services is not None for plugin in plugins))

    def test_present_but_empty_allowlist_is_an_explicit_none(self):
        for name in _FRESH_ENV:
            with (
                mock.patch.dict(os.environ, {name: ""}, clear=False),
                self.subTest(name=name),
            ):
                self.assertEqual(load_plugins(), ([], []))

    def test_user_root_shadows_the_builtin_copy(self):
        import shutil
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(_BUILTIN / "parallel_search", root / "parallel_search")
            (root / "parallel_search" / "config.toml").write_text(
                "enabled = true\nmax_results = 3\n", encoding="utf-8"
            )
            with _no_allowlist_env():
                plugins, errors = load_plugins(
                    ["parallel_search", "parallel_fast"], root=root
                )
            self.assertEqual(errors, [])
            by_name = {plugin.name: plugin for plugin in plugins}
            # la copie locale éclipse l'intégrée : max_results vient du config local
            self.assertEqual(by_name["parallel_search"].max_results, 3)
            # l'absente de la racine utilisateur retombe sur la version intégrée
            self.assertEqual(by_name["parallel_fast"].max_results, 10)

    def test_describe_merges_builtin_plugins_with_the_root(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            described = describe_plugins(root)
            by_name = {entry["name"]: entry for entry in described}
            self.assertEqual(
                set(by_name), set(BUILTIN_PLUGIN_SPECS), "racine vide : intégrés seuls"
            )
            self.assertTrue(all(entry["builtin"] for entry in described))
            self.assertTrue(all(entry["enabled"] for entry in described))

            # une copie locale du même nom remplace l'entrée intégrée (une seule)
            (root / "parallel_fast").mkdir()
            manifest_path = root / "parallel_fast" / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "name": "parallel_fast",
                        "version": 1,
                        "entry_point": "plugin:Plugin",
                        "target": "output",
                        "uses": "both",
                        "max_results": 7,
                        "profiles": ["fast"],
                    }
                ),
                encoding="utf-8",
            )
            described = describe_plugins(root)
            entries = [e for e in described if e["name"] == "parallel_fast"]
            self.assertEqual(len(entries), 1)
            self.assertFalse(entries[0]["builtin"])
            self.assertEqual(entries[0]["max_results"], 7)

    def test_default_specs_follow_the_environment(self):
        from brained_search.search_plugins import default_plugin_specs

        with _no_allowlist_env():
            self.assertEqual(default_plugin_specs(), list(BUILTIN_PLUGIN_SPECS))
        with mock.patch.dict(
            os.environ, {"BRAINED_PIPELINE_PLUGINS": "alpha, beta"}, clear=False
        ):
            self.assertEqual(default_plugin_specs(), ["alpha", "beta"])


if __name__ == "__main__":
    unittest.main()
