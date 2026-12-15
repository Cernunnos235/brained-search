"""Grouped Web queries, category routing and provider plugin contracts."""

from __future__ import annotations

import json
import unittest
from typing import get_args
from unittest import mock

import httpx
from brained_search import orchestrator as bs_orch
from brained_search.categories import (
    _CATEGORY_NAMES,
    API_ENGINES,
    CATEGORY_LABELS,
    CATEGORY_SOURCE_LABELS,
    DEFAULT_CATEGORY_SOURCES,
    SEARCH_CATEGORIES,
    CategorySourceRegistry,
    SearchCategory,
    WebQuery,
    parse_engine_list,
)
from brained_search.config import PROFILES, BrainedSearchConfig
from brained_search.mcp_server import ALL_TOOLS, create_server
from brained_search.models import SearchRequest, SearchResult
from brained_search.provider_plugins import SearchPluginRegistry
from brained_search.providers.base import SearchHit, SearchProvider
from brained_search.providers.langsearch import LangSearchProvider
from brained_search.providers.searxng import SearXNGProvider
from pydantic import ValidationError


class CategoryContractTests(unittest.TestCase):
    def test_default_engine_order_is_exact(self):
        """L'ordre est un contrat : le 1er moteur sert le 1er ensemble.

        ``general`` n'a plus ``gmx`` (moteur allemand, écarté pour les autres
        langues par ``routing.py``) et les catégories scientifiques commencent
        par ``openalex``, qui rend des métadonnées dans toutes les langues.
        """
        self.assertEqual(
            DEFAULT_CATEGORY_SOURCES,
            {
                "general": ("brave", "duckduckgo", "google", "startpage"),
                "news": ("brave.news", "duckduckgo news", "google news", "gdelt"),
                "it": (
                    "github",
                    "github_code",
                    "stackoverflow",
                    "dblp",
                    "wikipedia",
                ),
                "legal": ("openalex", "crossref", "hal", "google scholar", "wikipedia"),
                "cybersecurity": (
                    "github",
                    "github_code",
                    "stackoverflow",
                    "arxiv",
                    "openalex",
                ),
                "medical": ("europepmc", "pubmed"),
                "academic": (
                    "openalex",
                    "google scholar",
                    "semantic scholar",
                    "crossref",
                    "hal",
                    "dblp",
                ),
                "ai": ("arxiv", "semantic scholar", "openalex"),
                "astronomy": ("arxiv", "openalex", "crossref"),
                "chemistry": ("openalex", "pubmed", "crossref"),
                "coding": (
                    "stackoverflow",
                    "github",
                    "github_code",
                    "hackernews",
                    "arxiv",
                    "dblp",
                ),
                "finance": (
                    "google news",
                    "brave.news",
                    "duckduckgo news",
                    "wikipedia",
                ),
                "economy": ("openalex", "google scholar", "crossref", "hal"),
                "geopolitics": (
                    "gdelt",
                    "brave.news",
                    "google news",
                    "wikipedia",
                ),
                "history": ("wikipedia", "wikidata", "openalex", "crossref", "hal"),
                "mythology": ("wikipedia", "wikidata"),
                "physics": ("arxiv", "openalex", "crossref"),
                "psychology": ("pubmed", "openalex", "crossref"),
                "mathematics": ("arxiv", "openalex", "crossref"),
                "science_other": ("openalex", "semantic scholar", "crossref"),
                "social_media": ("reddit", "mastodon", "lemmy"),
            },
        )

    def test_one_name_list_feeds_the_literal_and_the_table(self):
        """``_CATEGORY_NAMES`` est la source : le ``Literal`` et la table en dérivent.

        Ajouter une catégorie demande une ligne dans ``_CATEGORY_NAMES``, un
        libellé et une liste de sources — l'assertion d'import du module refuse
        les deux oublis.
        """
        self.assertEqual(SEARCH_CATEGORIES, _CATEGORY_NAMES)
        self.assertEqual(get_args(SearchCategory), _CATEGORY_NAMES)

    def test_every_category_has_a_display_label(self):
        self.assertEqual(list(CATEGORY_SOURCE_LABELS), list(SEARCH_CATEGORIES))
        self.assertEqual(CATEGORY_LABELS["it"], "IT")
        self.assertEqual(CATEGORY_LABELS["ai"], "AI")
        self.assertEqual(CATEGORY_LABELS["science_other"], "Science other")
        for category in SEARCH_CATEGORIES:
            self.assertEqual(
                [value for _label, value in CATEGORY_SOURCE_LABELS[category]],
                list(DEFAULT_CATEGORY_SOURCES[category]),
            )

    def test_each_group_uses_the_next_engine_and_wraps(self):
        registry = CategorySourceRegistry()
        groups = [
            WebQuery(keywords=[f"query {i}"], language="fr", category="general")
            for i in range(3)
        ]
        self.assertEqual(
            [registry.searxng_engines("general", i) for i in range(6)],
            [
                ["brave"],
                ["duckduckgo"],
                ["google"],
                ["startpage"],
                ["brave"],
                ["duckduckgo"],
            ],
        )
        dispatch = registry.dispatch(groups[0], 0)
        self.assertEqual(dispatch[0]["engines"], ["brave"])
        self.assertEqual(dispatch[0]["language"], "fr")
        self.assertEqual(dispatch[0]["categories"], [])
        # premier ensemble : SERP Google, dans la langue de l'ensemble
        self.assertEqual(dispatch[1]["provider"], "decodo")
        self.assertEqual(dispatch[1]["language"], "fr")
        self.assertEqual(dispatch[1]["category"], "general")
        # deuxième ensemble : LangSearch, qui n'a pas de champ de langue
        second = registry.dispatch(groups[1], 1)
        self.assertEqual(second[1]["provider"], "langsearch")
        self.assertEqual(second[1]["count"], 15)
        self.assertEqual(second[1]["contents"], {"text": False})
        self.assertIsNone(second[1]["language"])

    def test_paid_providers_split_the_keyword_sets(self):
        registry = CategorySourceRegistry()
        for category in SEARCH_CATEGORIES:
            query = WebQuery(keywords=["paper"], category=category)
            # les APIs scientifiques (``openalex`` §4.35, ``semantic scholar``
            # §4.36) s'ajoutent en fin de liste pour les catégories qui les
            # citent ; elles ne prennent aucun créneau
            sources = registry.sources()[category]
            extra = [name for name in API_ENGINES if name in sources]
            first = [item["provider"] for item in registry.dispatch(query, 0)]
            second = [item["provider"] for item in registry.dispatch(query, 1)]
            # la recherche de code (10 requêtes par minute) ne sert que le
            # premier ensemble
            later = [name for name in extra if name != "github_code"]
            # AnySearch (quota gratuit illimité) sert **tous** les ensembles
            self.assertEqual(first, ["searxng", "decodo", "anysearch"] + extra)
            self.assertEqual(second, ["searxng", "langsearch", "anysearch"] + later)

    def test_ui_engine_aliases_become_canonical_searxng_names(self):
        self.assertEqual(
            parse_engine_list("Brave News, DuckDuckGo News"),
            ["brave.news", "duckduckgo news"],
        )
        self.assertEqual(parse_engine_list("Google Scholar"), ["google scholar"])

    def test_invalid_language_is_rejected(self):
        with self.assertRaises(ValidationError):
            WebQuery(keywords=["q"], language="en&format=json")


class RecordingSearx(SearXNGProvider):
    def __init__(self):
        super().__init__(engines=["brave"], max_concurrency=2)
        self.requests = []

    async def fetch_engines(self, **kwargs):
        return {
            name: ["general"]
            for values in DEFAULT_CATEGORY_SOURCES.values()
            for name in values
        }

    async def _fetch(self, query, language, params):
        self.requests.append({"query": query, "language": language, **params})
        return [
            {"url": f"https://{query.replace(' ', '-')}.example", "title": query}
        ], []


class GroupedPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_parameters_are_per_group(self):
        searx = RecordingSearx()
        lang_payloads = []
        lang = LangSearchProvider("test-key", max_retries=0)

        def handler(request):
            lang_payloads.append(json.loads(request.content))
            return httpx.Response(
                200, json={"code": 200, "data": {"webPages": {"value": []}}}
            )

        lang._client = lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
        config = BrainedSearchConfig(
            search_provider=searx,
            langsearch_api_key="test-key",
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.langsearch_provider = lambda options: lang
        request = SearchRequest(
            brief="Compare recent news with older academic sources for a report",
            keyword_sets=[["fresh news"], ["research paper"]],
            web_queries=[
                {
                    "keywords": ["fresh news"],
                    "language": "fr",
                    "category": "news",
                    "time_range": "week",
                },
                {
                    "keywords": ["research paper"],
                    "language": "en",
                    "category": "academic",
                    "time_range": "year",
                },
            ],
            sources=["web"],
            profile="extended",
        )
        settings = bs_orch.effective_settings(
            request.model_copy(
                update={
                    "options": request.options.model_copy(update={"query_variants": 0})
                }
            ),
            PROFILES["extended"],
            config,
        )
        with mock.patch.object(bs_orch, "scrape_urls", AsyncMockScrape):
            passages, errors = await orchestrator._run_grouped_web(
                request,
                settings,
                __import__("brained_search.models", fromlist=["Trace"]).Trace(),
                lambda: 100,
            )
        self.assertFalse(errors)
        self.assertEqual(
            [call["query"] for call in searx.requests], ["fresh news", "research paper"]
        )
        self.assertEqual(searx.requests[0]["language"], "fr")
        self.assertEqual(searx.requests[0]["engines"], "brave.news")
        self.assertEqual(searx.requests[0]["time_range"], "week")
        self.assertNotIn("categories", searx.requests[0])
        self.assertEqual(searx.requests[1]["language"], "en")
        # Indexing is global across keyword groups, including categories :
        # ``academic`` = openalex, google scholar, semantic scholar, crossref,
        # hal, dblp. Les sources servies par une API (``openalex`` §4.35,
        # ``semantic scholar`` §4.36, arXiv, Crossref, HAL, DBLP §4.38) ne sont
        # plus demandées à l'instance : il ne reste que Google Scholar, pour les
        # deux groupes.
        self.assertEqual(searx.requests[1]["engines"], "google scholar")
        self.assertEqual(searx.requests[1]["time_range"], "year")
        self.assertEqual(len(lang_payloads), 2)
        # Sans SERP configuré (ni clé ni zone), LangSearch sert **aussi** le
        # premier ensemble : celui-ci ne dépend plus du seul SearXNG.
        payloads = {payload["query"]: payload for payload in lang_payloads}
        self.assertEqual(sorted(payloads), ["fresh news", "research paper"])
        self.assertEqual(payloads["fresh news"]["count"], 15)
        self.assertEqual(payloads["fresh news"]["freshness"], "oneWeek")
        self.assertEqual(payloads["research paper"]["count"], 15)
        self.assertEqual(payloads["research paper"]["contents"], {"text": False})
        self.assertEqual(payloads["research paper"]["freshness"], "oneYear")
        self.assertNotIn("language", payloads["research paper"])

    async def test_plugin_is_called_only_for_assigned_category(self):
        class Plugin(SearchProvider):
            name = "my_api"

            def __init__(self, config=None):
                self.calls = []

            async def search(self, query, **kwargs):
                self.calls.append((query, kwargs))
                return [
                    SearchHit(title="Plugin", url="https://plugin.example", query=query)
                ]

        plugins = SearchPluginRegistry()
        plugin = Plugin()
        plugins.register("my_api", plugin)
        searx = RecordingSearx()
        config = BrainedSearchConfig(
            search_provider=searx,
            langsearch_enabled=False,
            provider_plugins=plugins,
            category_providers={"academic": ["my_api"]},
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = SearchRequest(
            brief="Find academic research for a literature review",
            keyword_sets=[["retrieval"]],
            web_queries=[{"keywords": ["retrieval"], "category": "academic"}],
            sources=["web"],
        )
        settings = bs_orch.effective_settings(request, PROFILES["fast"], config)
        with mock.patch.object(bs_orch, "scrape_urls", AsyncMockScrape):
            await orchestrator._run_grouped_web(
                request,
                settings,
                __import__("brained_search.models", fromlist=["Trace"]).Trace(),
                lambda: 100,
            )
        self.assertEqual(plugin.calls[0][0], "retrieval")
        self.assertEqual(plugin.calls[0][1]["lang"], ["en"])
        self.assertEqual(plugin.calls[0][1]["freshness"], None)

    async def test_empty_web_search_names_its_cause(self):
        """Un SearXNG muet ne rend plus ``passages: []`` sans explication."""

        class SilentSearx(RecordingSearx):
            async def _fetch(self, query, language, params):
                self.requests.append({"query": query, "language": language, **params})
                return [], []

        searx = SilentSearx()
        config = BrainedSearchConfig(search_provider=searx, langsearch_enabled=False)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.decodo_provider = lambda options: None
        request = SearchRequest(
            brief="Explain the replication slots of PostgreSQL for an audit",
            keyword_sets=[["postgres", "replication slots"]],
            web_queries=[{"keywords": ["postgres", "replication slots"]}],
            sources=["web"],
            profile="fast",
        )
        settings = bs_orch.effective_settings(request, PROFILES["fast"], config)
        with mock.patch.object(bs_orch, "scrape_urls", AsyncMockScrape):
            passages, errors = await orchestrator._run_grouped_web(
                request,
                settings,
                __import__("brained_search.models", fromlist=["Trace"]).Trace(),
                lambda: 100,
            )
        self.assertEqual(passages, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].stage, "web_search")
        self.assertIn("aucun fournisseur", errors[0].error)
        self.assertEqual(errors[0].target, "postgres replication slots")


async def AsyncMockScrape(urls, **kwargs):
    return [
        {"url": u, "title": "Title", "text": "Source passage", "date": None}
        for u in urls
    ], []


class _Orchestrator:
    def __init__(self):
        self.config = BrainedSearchConfig()
        self.requests = []
        self.raw_requests = []
        self.last_passages = {}

    async def research(self, request):
        self.requests.append(request)
        return SearchResult(answer="ok")

    async def research_raw(self, request):
        self.raw_requests.append(request)
        return SearchResult(answer="raw")


class MCPToolTests(unittest.IsolatedAsyncioTestCase):
    def _server(self, orchestrator=None):
        return create_server(orchestrator or _Orchestrator())

    async def test_four_search_tools_are_exposed(self):
        server = self._server()
        names = {tool.name for tool in await server.list_tools()}
        self.assertTrue(
            {"rag_search", "fast_search", "brained_search", "deep_brained_search"}
            <= set(ALL_TOOLS)
        )
        self.assertTrue(
            {"fast_search", "brained_search", "deep_brained_search"} <= names
        )

    async def test_schema_has_structured_groups_and_no_profile(self):
        tools = {tool.name: tool for tool in await self._server().list_tools()}
        for name in tools.keys() & {
            "fast_search",
            "brained_search",
            "deep_brained_search",
        }:
            schema = tools[name].inputSchema
            group = schema["$defs"]["WebQuery"]
            self.assertEqual(
                set(group["properties"]),
                {"keywords", "language", "category", "time_range"},
            )
            self.assertEqual(
                group["properties"]["category"]["enum"],
                [
                    "general",
                    "news",
                    "it",
                    "legal",
                    "cybersecurity",
                    "medical",
                    "academic",
                    "ai",
                    "astronomy",
                    "chemistry",
                    "coding",
                    "finance",
                    "economy",
                    "geopolitics",
                    "history",
                    "mythology",
                    "physics",
                    "psychology",
                    "mathematics",
                    "science_other",
                    "social_media",
                ],
            )
            self.assertNotIn("profile", schema["properties"])
            self.assertNotIn("lang", schema["properties"])
            self.assertNotIn("freshness", schema["properties"])
            self.assertNotIn("engines", schema["properties"])
            self.assertNotIn("categories", schema["properties"])

    async def test_balanced_and_deep_have_fixed_profiles(self):
        orchestrator = _Orchestrator()
        server = self._server(orchestrator)
        await server.call_tool(
            "brained_search",
            {
                "brief": "A sufficiently detailed research brief",
                "keyword_sets": [{"keywords": ["RAG"]}],
            },
        )
        await server.call_tool(
            "deep_brained_search",
            {
                "brief": "A sufficiently detailed deep research brief",
                "keyword_sets": [{"keywords": ["RAG"]}] * 4,
            },
        )
        self.assertEqual(
            [r.profile for r in orchestrator.requests], ["balanced", "extended"]
        )
        self.assertEqual(len(orchestrator.requests[1].web_queries), 4)

    async def test_group_limit_is_enforced(self):
        """Trois groupes passent (local + chinois), le quatrième est refusé."""
        orchestrator = _Orchestrator()
        server = self._server(orchestrator)
        await server.call_tool(
            "fast_search",
            {
                "brief": "A sufficiently detailed fast research brief",
                "keyword_sets": [
                    {"keywords": ["a"]},
                    {"keywords": ["b"]},
                    {"keywords": ["c"]},
                ],
            },
        )
        self.assertEqual(len(orchestrator.raw_requests[0].web_queries), 3)
        with self.assertRaises(Exception):
            await server.call_tool(
                "fast_search",
                {
                    "brief": "A sufficiently detailed fast research brief",
                    "keyword_sets": [
                        {"keywords": [name]} for name in ("a", "b", "c", "d")
                    ],
                },
            )
        self.assertEqual(len(orchestrator.raw_requests), 1)

    async def test_legacy_global_language_and_engine_parameters_are_not_accepted(self):
        server = self._server()
        with self.assertRaises(Exception):
            await server.call_tool(
                "fast_search",
                {
                    "brief": "A sufficiently detailed fast research brief",
                    "keyword_sets": [["RAG"]],
                },
            )


if __name__ == "__main__":
    unittest.main()
