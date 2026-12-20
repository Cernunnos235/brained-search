"""Tests de Parallel : le service MCP public, le fournisseur Web, le pipeline.

Aucun réseau : la frontière remplacée est ``parallel_service._mcp_web_search``
(le transport MCP réel), soit directement, soit via ``parallel_web_search`` tel
que le fournisseur l'importe. Tout le reste est le code réel : normalisation des
requêtes, bornes et codes d'erreur, validation de la date source, conversion des
extraits en :class:`~brained_search.providers.base.SearchHit`, dédoublonnage
d'URL, cache, ``parallel_provider`` (l'interrupteur) et entrée des hits dans la
vague Web (fusion RRF, trace, ``partial_errors``). Parallel n'est **pas** un
plugin de pipeline (4.md §4.43) : aucun test ne charge de dossier de plugin ici.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import cache as bs_cache  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search import parallel_service as bs_parallel  # noqa: E402
from brained_search.config import PROFILES as bs_profiles  # noqa: E402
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
from brained_search.providers import parallel as bs_provider  # noqa: E402
from brained_search.search_plugins import (  # noqa: E402
    PluginPassage,
    PluginServices,
)
from brained_search.search_plugins.contract import normalize_source_date  # noqa: E402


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
                # le service reçoit des **requêtes** (chaînes) : le fournisseur
                # normalise les ensembles avant de l'appeler
                "keyword_sets": [
                    s if isinstance(s, str) else list(s) for s in keyword_sets
                ],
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


# --------------------------------------------------------------- fournisseur


class ParallelProviderTests(unittest.IsolatedAsyncioTestCase):
    """``providers/parallel.py`` : le MCP public ramené au contrat commun.

    La frontière remplacée est ``parallel_web_search`` **tel qu'importé par le
    fournisseur** (le transport MCP) : la conversion en ``SearchHit``, le
    dédoublonnage d'URL, le cache et la remontée d'erreur sont le code réel.
    """

    def _provider(self, service, **kwargs):
        cache = bs_cache.TTLCache(ttl_s=60)
        provider = bs_provider.ParallelProvider(cache=cache, **kwargs)
        patcher = mock.patch.object(bs_provider, "parallel_web_search", new=service)
        patcher.start()
        self.addCleanup(patcher.stop)
        return provider

    async def test_search_maps_items_to_hits(self):
        service = _FakeParallel(_items("https://parallel.example/a"))
        provider = self._provider(service)

        hits = await provider.search("rust safety", max_results=5)

        self.assertEqual(len(hits), 1)
        hit = hits[0]
        self.assertEqual(hit.url, "https://parallel.example/a")
        self.assertEqual(hit.engine, "parallel")
        self.assertEqual(hit.published, "2019-07-22")
        self.assertEqual(hit.snippet, "extrait parallel")
        self.assertEqual(hit.query, "rust safety")
        call = service.calls[0]
        self.assertEqual(call["objective"], "rust safety")
        self.assertEqual(call["keyword_sets"], ["rust safety"])
        self.assertEqual(call["max_results"], 5)
        self.assertEqual(call["timeout_s"], provider.timeout_s)

    async def test_duplicate_and_unusable_urls_are_dropped(self):
        service = _FakeParallel(
            _items(
                "https://example.com/a",
                "https://example.com/a/",
                "not-a-url",
                "ftp://example.com/fichier",
            )
        )
        provider = self._provider(service)

        hits = await provider.search("q")

        self.assertEqual([hit.url for hit in hits], ["https://example.com/a"])

    async def test_snippet_is_bounded_before_preselection(self):
        service = _FakeParallel(_items("https://example.com/a", text="x" * 5000))
        provider = self._provider(service)

        hits = await provider.search("q")

        self.assertEqual(len(hits[0].snippet), bs_provider.MAX_SNIPPET_CHARS)

    async def test_cache_spares_a_second_mcp_session(self):
        service = _FakeParallel(_items("https://example.com/a"))
        provider = self._provider(service)

        await provider.search("q")
        await provider.search("q")
        self.assertEqual(len(service.calls), 1, "le cache évite une 2ᵉ session MCP")

        await provider.search("q", use_cache=False)
        self.assertEqual(len(service.calls), 2)

    async def test_configured_max_results_wins_over_the_request(self):
        service = _FakeParallel([])
        provider = self._provider(service, max_results=3)

        await provider.search("q", max_results=40)

        self.assertEqual(service.calls[0]["max_results"], 3)

    async def test_service_error_propagates_untouched(self):
        service = _FakeParallel(
            error=ParallelSearchError("rate_limited", "parallel : limite de débit")
        )
        provider = self._provider(service)

        with self.assertRaises(ParallelSearchError) as caught:
            await provider.search("q")

        self.assertEqual(caught.exception.code, "rate_limited")


# ------------------------------------------------------------------- pipeline


class _EmptyProvider:
    """Fournisseur Web factice : aucune requête, aucun résultat (hors sujet ici)."""

    name = "empty"

    async def search(self, *_args, **_kwargs):
        return []


class ParallelBranchTests(unittest.IsolatedAsyncioTestCase):
    """Destinations des extraits de Parallel (4.md §4.43).

    Une branche à part, comme le RAG et le Web : **un** appel MCP par recherche.
    Avec synthèse, les extraits sont des passages ``web`` versés au corpus de
    sum_LLM (jamais vus par sel_LLM, jamais scrapés). Sans synthèse (profil
    ``fast``), ils sortent dans ``parallel_results``, à côté de la réponse.
    """

    def _orchestrator(self, provider):
        config = BrainedSearchConfig(
            search_provider=_EmptyProvider(),
            llm1=None,
            llm2=None,
            rag_backend=None,
            langsearch_enabled=False,
            parallel_enabled=provider is not None,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.plugin_loader = lambda services=None: ([], [])
        return orchestrator

    @contextlib.contextmanager
    def _offline(self, orchestrator, provider):
        with (
            mock.patch.object(orchestrator, "parallel_provider", return_value=provider),
            mock.patch.object(orchestrator, "langsearch_provider", return_value=None),
            mock.patch.object(orchestrator, "anysearch_provider", return_value=None),
            mock.patch.object(orchestrator, "api_providers", return_value={}),
            mock.patch.object(orchestrator, "paid_allowed", return_value=False),
        ):
            yield

    def _request(self, profile="balanced", **overrides):
        return SearchRequest(
            brief="Brief de test suffisamment long pour la validation.",
            keyword_sets=[["parallel", "search"], ["extra", "set"]],
            sources=["web"],
            profile=profile,
            options=SearchOptions(
                lang=["en"],
                use_llm2=False,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
                **overrides,
            ),
        )

    async def _retrieve(self, orchestrator, request, provider):
        """Exécute ``_retrieve`` avec le scraping remplacé (aucun réseau)."""
        settings = bs_orch.effective_settings(
            request, bs_profiles[request.profile], orchestrator.config
        )
        trace = bs_orch.Trace(queries=[])
        errors: list = []
        scraped: list = []

        async def fake_scrape(*args, **kwargs):
            all_hits = kwargs.get("all_hits")
            if all_hits is None and len(args) > 5:
                all_hits = args[5]
            scraped.extend(all_hits or [])
            return [], []

        with self._offline(orchestrator, provider), mock.patch.object(
            orchestrator, "_scrape_web_hits", new=mock.AsyncMock(side_effect=fake_scrape)
        ):
            passages = await orchestrator._retrieve(
                request,
                settings,
                trace,
                errors,
                lambda: 20.0,
                search_id="test123",
                synthesis=request.profile != "fast",
            )
        return passages, trace, errors, scraped

    async def test_synthesis_turns_extracts_into_web_passages(self):
        provider = bs_provider.ParallelProvider(cache=bs_cache.TTLCache(ttl_s=60))
        service = _FakeParallel(_items("https://parallel.example/a"))
        orchestrator = self._orchestrator(provider)
        with mock.patch.object(bs_provider, "parallel_web_search", new=service):
            passages, trace, errors, scraped = await self._retrieve(
                orchestrator, self._request("balanced"), provider
            )

        parallel = [p for p in passages if p.metadata.get("provider") == "parallel"]
        self.assertEqual(len(parallel), 1)
        passage = parallel[0]
        self.assertEqual(passage.kind, "web")
        self.assertEqual(passage.url, "https://parallel.example/a")
        self.assertEqual(passage.date, "2019-07-22")
        self.assertTrue(passage.id.startswith("w"), passage.id)
        # un seul appel MCP pour toute la recherche (deux ensembles ici)
        self.assertEqual(len(service.calls), 1)
        self.assertEqual(
            service.calls[0]["keyword_sets"], ["parallel search", "extra set"]
        )
        self.assertIn("parallel", trace.providers)
        # la branche Parallel ne signale rien : la seule erreur possible vient
        # du fournisseur Web factice, qui ne rend aucune URL
        self.assertEqual([e for e in errors if e.stage == "parallel"], [])
        # ni la présélection ni le scraping ne voient ces extraits
        self.assertFalse([hit for hit in scraped if hit.engine == "parallel"])
        self.assertEqual(orchestrator.parallel_results_for("test123"), {})

    async def test_without_synthesis_the_extracts_leave_in_a_block(self):
        provider = bs_provider.ParallelProvider(cache=bs_cache.TTLCache(ttl_s=60))
        service = _FakeParallel(_items("https://parallel.example/a", text="extrait fast"))
        orchestrator = self._orchestrator(provider)
        with mock.patch.object(bs_provider, "parallel_web_search", new=service):
            passages, _trace, _errors, _scraped = await self._retrieve(
                orchestrator, self._request("fast"), provider
            )

        # hors passages : rien de Parallel dans le corpus
        self.assertFalse([p for p in passages if p.metadata.get("provider") == "parallel"])
        block = orchestrator.parallel_results_for("test123")
        self.assertIn("Parallel", block["title"])
        self.assertEqual(block["items"][0]["url"], "https://parallel.example/a")
        self.assertEqual(block["items"][0]["date"], "2019-07-22")
        self.assertEqual(block["items"][0]["text"], "extrait fast")

    async def test_raw_search_drops_parallel_items_already_in_passages(self):
        provider = bs_provider.ParallelProvider(cache=bs_cache.TTLCache(ttl_s=60))
        orchestrator = self._orchestrator(provider)
        block = {
            "title": "Parallel",
            "summary": "extraits",
            "items": [
                {"url": "http://www.parallel.example/a/#bas", "text": "doublon"},
                {"url": "https://parallel.example/b", "text": "garde"},
            ],
        }
        passage = Passage(
            id="w1",
            kind="web",
            text="page lue",
            source="https://parallel.example/a",
            url="https://parallel.example/a",
            title="t",
        )

        async def fake_retrieve(*args, search_id=None, synthesis=False, **kwargs):
            orchestrator._store_parallel_block(search_id, block)
            return [passage]

        with mock.patch.object(orchestrator, "_retrieve", new=fake_retrieve):
            result = await orchestrator.research_raw(self._request("fast"))

        self.assertEqual(
            [item["url"] for item in result.parallel_results["items"]],
            ["https://parallel.example/b"],
        )
        self.assertEqual(result.parallel_results["items"][0]["text"], "garde")

    def test_parallel_block_is_unchanged_without_overlap(self):
        block = {
            "title": "Parallel",
            "summary": "extraits",
            "items": [
                {"url": "https://parallel.example/a", "text": "un"},
                {"url": "https://parallel.example/b", "text": "deux"},
            ],
        }
        passages = [
            Passage(
                id="w1",
                kind="web",
                text="page lue",
                source="https://autre.example/x",
                url="https://autre.example/x",
            )
        ]
        pruned = bs_orch.UnifiedSearchOrchestrator._prune_parallel_block(
            block, passages
        )
        self.assertEqual(pruned["items"], block["items"])
        self.assertEqual(pruned["title"], block["title"])

    def test_parallel_block_titles_are_unescaped(self):
        block = {
            "title": "Parallel",
            "summary": "extraits",
            "items": [
                {
                    "url": "https://parallel.example/a",
                    "title": "&quot;A&quot; &amp; &#039;B&#039;",
                    "text": "un",
                },
                {
                    "url": "https://parallel.example/b",
                    "title": "C &amp;lt; D",
                    "text": "deux",
                },
            ],
        }
        pruned = bs_orch.UnifiedSearchOrchestrator._prune_parallel_block(
            block, []
        )
        self.assertEqual(
            [item["title"] for item in pruned["items"]],
            ["\"A\" & 'B'", "C &lt; D"],
        )
        self.assertEqual(
            [item["url"] for item in pruned["items"]],
            ["https://parallel.example/a", "https://parallel.example/b"],
        )
        self.assertEqual(
            [item["text"] for item in pruned["items"]],
            ["un", "deux"],
        )

    async def test_the_switch_removes_the_branch_entirely(self):
        service = _FakeParallel(_items("https://parallel.example/a"))
        orchestrator = self._orchestrator(None)
        with mock.patch.object(bs_provider, "parallel_web_search", new=service):
            passages, trace, _errors, _scraped = await self._retrieve(
                orchestrator, self._request(parallel_enabled=False), None
            )

        self.assertFalse([p for p in passages if p.metadata.get("provider") == "parallel"])
        self.assertNotIn("parallel", trace.providers)
        self.assertEqual(service.calls, [])

    async def test_a_rate_limit_is_named_and_the_search_continues(self):
        provider = bs_provider.ParallelProvider(cache=bs_cache.TTLCache(ttl_s=60))
        service = _FakeParallel(
            error=ParallelSearchError(
                "rate_limited",
                "parallel : limite de débit (429), sans nouvelle tentative",
            )
        )
        orchestrator = self._orchestrator(provider)
        with mock.patch.object(bs_provider, "parallel_web_search", new=service):
            _passages, _trace, errors, _scraped = await self._retrieve(
                orchestrator, self._request("balanced"), provider
            )

        parallel_errors = [e for e in errors if e.stage == "parallel"]
        self.assertEqual(len(parallel_errors), 1)
        self.assertIn("limite de débit", parallel_errors[0].error)


class ParallelProviderFactoryTests(unittest.TestCase):
    """``orchestrator.parallel_provider`` : l'interrupteur, rien d'autre."""

    def _orchestrator(self, **config):
        return bs_orch.UnifiedSearchOrchestrator(
            BrainedSearchConfig(
                search_provider=None,
                llm1=None,
                llm2=None,
                rag_backend=None,
                **config,
            )
        )

    def _options(self, **kwargs):
        return SearchOptions(**kwargs)

    def test_enabled_by_default_and_configured(self):
        orchestrator = self._orchestrator(
            parallel_enabled=True,
            parallel_url="https://mcp.example/parallel",
            parallel_timeout_s=7.5,
            parallel_max_results=3,
        )
        provider = orchestrator.parallel_provider(self._options())
        self.assertIsInstance(provider, bs_provider.ParallelProvider)
        self.assertEqual(provider.url, "https://mcp.example/parallel")
        self.assertEqual(provider.timeout_s, 7.5)
        self.assertEqual(provider.max_results, 3)

    def test_instance_setting_closes_it(self):
        orchestrator = self._orchestrator(parallel_enabled=False)
        self.assertIsNone(orchestrator.parallel_provider(self._options()))

    def test_request_option_wins_over_the_instance(self):
        enabled = self._orchestrator(parallel_enabled=False)
        self.assertIsNotNone(
            enabled.parallel_provider(self._options(parallel_enabled=True))
        )
        disabled = self._orchestrator(parallel_enabled=True)
        self.assertIsNone(
            disabled.parallel_provider(self._options(parallel_enabled=False))
        )


if __name__ == "__main__":
    unittest.main()
