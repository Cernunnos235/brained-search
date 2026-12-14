"""Tests de l'API Semantic Scholar (index scientifique, très souvent 429).

Couverture :
- le contrat de la requête (``limit`` borné 1–100, ``fields`` utiles,
  ``publicationDateOrYear`` seulement quand une fraîcheur est demandée, clé en
  en-tête ``x-api-key`` et jamais en paramètre) ;
- la normalisation (DOI préféré à la page Semantic Scholar, déduplication,
  ``year`` en repli de ``publicationDate``, résumé borné) ;
- le **cooldown** après un ``429`` : il n'y a pas de second appel réseau, et le
  type d'erreur est distinct pour que l'appelant passe au relais sans attendre ;
- une requête refusée (400) sur le filtre de date est rejouée sans lui ;
- le routage : ``semantic scholar`` est demandé pour les catégories qui le
  citent **et** pour une langue qu'il sert (l'anglais), jamais sinon ;
- l'orchestrateur : API puis relais SearXNG (option B + C, 4.md §4.36).

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import config as bs_config  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.cache import TTLCache  # noqa: E402
from brained_search.categories import (  # noqa: E402
    API_ENGINES,
    CategorySourceRegistry,
    WebQuery,
    searxng_relay_name,
)
from brained_search.models import SearchOptions, SearchRequest  # noqa: E402
from brained_search.providers import semanticscholar as s2  # noqa: E402
from brained_search.providers.base import SearchHit  # noqa: E402
from brained_search.providers.semanticscholar import (  # noqa: E402
    DEFAULT_SEMANTIC_SCHOLAR_URL,
    MAX_LIMIT,
    SemanticScholarProvider,
    SemanticScholarThrottled,
    parse_hits,
)


def _paper(**overrides) -> dict:
    paper = {
        "paperId": "abc123",
        "title": "Active retrieval",
        "abstract": "Un résumé utile.",
        "url": "https://www.semanticscholar.org/paper/abc123",
        "year": 2024,
        "publicationDate": "2024-03-07",
        "externalIds": {"DOI": "10.1/abc", "ArXiv": "2403.00001"},
    }
    paper.update(overrides)
    return paper


def _payload(papers) -> dict:
    return {"total": len(papers), "offset": 0, "data": papers}


class SemanticScholarContractTests(unittest.TestCase):
    def setUp(self):
        self.provider = SemanticScholarProvider()

    def test_default_params(self):
        params = self.provider.build_params("rag hybride", max_results=5)
        self.assertEqual(params["query"], "rag hybride")
        self.assertEqual(params["limit"], 5)
        self.assertIn("abstract", params["fields"].split(","))
        self.assertIn("externalIds", params["fields"].split(","))
        self.assertNotIn("publicationDateOrYear", params)
        self.assertNotIn("api_key", params)

    def test_limit_is_clamped(self):
        self.assertEqual(self.provider.build_params("q", max_results=0)["limit"], 10)
        self.assertEqual(
            self.provider.build_params("q", max_results=999)["limit"], MAX_LIMIT
        )

    def test_freshness_becomes_a_publication_date_filter(self):
        params = self.provider.build_params("q", freshness="week")
        self.assertTrue(params["publicationDateOrYear"].endswith(":"))
        self.assertNotIn(
            "publicationDateOrYear", self.provider.build_params("q", freshness="any")
        )

    def test_key_goes_in_the_header_never_in_the_url(self):
        provider = SemanticScholarProvider(api_key="secret-key")
        self.assertEqual(provider._headers()["x-api-key"], "secret-key")
        self.assertNotIn("api_key", provider.build_params("q"))
        self.assertNotIn("x-api-key", SemanticScholarProvider()._headers())


class SemanticScholarNormalizationTests(unittest.TestCase):
    def test_doi_is_preferred_then_the_semantic_scholar_page(self):
        hits = parse_hits(
            _payload(
                [
                    _paper(),
                    _paper(externalIds={}, title="sans DOI"),
                    # ni DOI ni page : écarté
                    _paper(externalIds={}, url=None, publicationDate=None),
                ]
            ),
            "q",
        )
        self.assertEqual(
            [h.url for h in hits],
            [
                "https://doi.org/10.1/abc",
                "https://www.semanticscholar.org/paper/abc123",
            ],
        )
        self.assertEqual(hits[0].engine, "semantic scholar")
        self.assertEqual(hits[0].published, "2024-03-07")
        self.assertEqual(hits[0].snippet, "Un résumé utile.")

    def test_year_replaces_a_missing_publication_date(self):
        hits = parse_hits(_payload([_paper(publicationDate=None)]), "q")
        self.assertEqual(hits[0].published, "2024")

    def test_duplicates_and_long_abstracts(self):
        hits = parse_hits(
            _payload(
                [
                    _paper(),
                    _paper(title="doublon"),
                    _paper(
                        title="résumé long",
                        externalIds={"DOI": "10.2/long"},
                        abstract="mot " * 900,
                    ),
                ]
            ),
            "q",
        )
        self.assertEqual(len(hits), 2)
        self.assertLessEqual(len(hits[1].snippet), 1000)
        self.assertTrue(hits[1].snippet.endswith("…"))


class SemanticScholarThrottleTests(unittest.IsolatedAsyncioTestCase):
    def _provider(self, handler, **kwargs):
        kwargs.setdefault("max_retries", 0)
        kwargs.setdefault("api_key", f"key-{id(handler)}")
        provider = SemanticScholarProvider(
            cache=TTLCache(ttl_s=60, prefix=f"test-s2-{id(handler)}"), **kwargs
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider._client = lambda: client  # type: ignore[method-assign]
        return provider

    async def test_a_429_opens_a_cooldown_and_stops_the_calls(self):
        calls: list[int] = []

        def handler(request: httpx.Request):
            calls.append(1)
            return httpx.Response(
                429, json={"message": "Too Many Requests", "code": "429"}
            )

        provider = self._provider(handler)
        with self.assertRaises(SemanticScholarThrottled):
            await provider.search("q")
        self.assertEqual(len(calls), 1)
        self.assertTrue(s2.cooldown_active(provider.api_key))
        # deuxième recherche : aucune requête réseau, l'appelant passera au relais
        with self.assertRaises(SemanticScholarThrottled):
            await provider.search("autre requête")
        self.assertEqual(len(calls), 1)
        s2.reset_cooldown(provider.api_key)
        self.assertFalse(s2.cooldown_active(provider.api_key))

    async def test_the_cooldown_is_shared_by_the_instance(self):
        def handler(request: httpx.Request):
            return httpx.Response(429, json={"message": "Too Many Requests"})

        first = self._provider(handler)
        with self.assertRaises(SemanticScholarThrottled):
            await first.search("q")
        second = SemanticScholarProvider(api_key=first.api_key, max_retries=0)
        with self.assertRaises(SemanticScholarThrottled):
            await second.search("q")

    async def test_a_refused_date_filter_is_replayed_without_it(self):
        sent: list[str] = []

        def handler(request: httpx.Request):
            url = str(request.url)
            sent.append(url)
            if "publicationDateOrYear" in url:
                return httpx.Response(
                    400,
                    json={"message": "Unrecognized parameter: publicationDateOrYear"},
                )
            return httpx.Response(200, json=_payload([_paper()]))

        provider = self._provider(handler)
        hits = await provider.search("q", freshness="year")
        self.assertEqual(len(sent), 2)
        self.assertIn("publicationDateOrYear", sent[0])
        self.assertNotIn("publicationDateOrYear", sent[1])
        self.assertEqual(len(hits), 1)

    async def test_identical_search_is_served_from_cache(self):
        calls: list[int] = []

        def handler(request: httpx.Request):
            calls.append(1)
            return httpx.Response(200, json=_payload([_paper()]))

        provider = self._provider(handler)
        await provider.search("q", max_results=10)
        await provider.search("q", max_results=10)
        self.assertEqual(len(calls), 1)
        await provider.search("q", max_results=10, use_cache=False)
        self.assertEqual(len(calls), 2)


class SemanticScholarDispatchTests(unittest.TestCase):
    def setUp(self):
        self.registry = CategorySourceRegistry()

    def _providers(self, category: str, language: str = "en") -> list[str]:
        group = WebQuery(keywords=["rag hybride"], category=category, language=language)
        return [item["provider"] for item in self.registry.dispatch(group, 0)]

    def test_english_scientific_categories_get_the_api(self):
        for category in ("academic", "ai", "science_other"):
            self.assertIn("semantic scholar", self._providers(category), category)

    def test_other_categories_do_not(self):
        for category in ("general", "news", "physics", "social_media"):
            self.assertNotIn("semantic scholar", self._providers(category), category)

    def test_a_non_english_group_does_not(self):
        """L'index est anglophone : la règle du moteur s'applique à l'API."""
        self.assertNotIn("semantic scholar", self._providers("academic", "fr"))
        self.assertNotIn("semantic scholar", self._providers("academic", "zh-Hans"))

    def test_the_apis_are_in_the_declared_tuple(self):
        self.assertEqual(
            API_ENGINES,
            (
                "openalex",
                "semantic scholar",
                "arxiv",
                "crossref",
                "hal",
                "dblp",
                "stackoverflow",
                "github",
                "github_code",
                "hackernews",
                "gdelt",
            ),
        )
        self.assertEqual(
            searxng_relay_name("semantic scholar"), "searxng:semantic scholar"
        )


async def _fake_scrape(urls, **kwargs):
    return (
        [{"text": f"passage {u}", "url": u, "title": "t", "date": None} for u in urls],
        [],
    )


class _BaseProvider:
    name = "searxng"

    def __init__(self, hits):
        self.hits = list(hits)
        self.calls: list[str] = []
        self.kwargs: list[dict] = []

    async def search(self, query, *, max_results=20, **kwargs):
        self.calls.append(query)
        self.kwargs.append(kwargs)
        return list(self.hits)


BASE_HITS = [
    SearchHit(
        title="A", url="https://alpha.example/a", snippet="rag hybride", engine="brave"
    ),
]
S2_HITS = [
    SearchHit(
        title="P",
        url="https://doi.org/10.9/paper",
        snippet="retrieval",
        engine="semantic scholar",
    ),
]


def _s2_class(hits, *, error: Exception | None = None):
    instances: list = []

    class _SemanticScholar:
        name = "semantic scholar"
        instances: list

        def __init__(self, api_key="", base_url="", timeout_s=10.0, **kwargs):
            self.api_key = api_key
            self.base_url = base_url
            self.kwargs = kwargs
            self.calls: list[tuple[str, dict]] = []
            instances.append(self)

        async def search(self, query, **kwargs):
            self.calls.append((query, kwargs))
            if error is not None:
                raise error
            return [
                SearchHit(
                    title=h.title,
                    url=h.url,
                    snippet=h.snippet,
                    engine=self.name,
                    query=query,
                )
                for h in hits
            ]

    _SemanticScholar.instances = instances
    return _SemanticScholar


class SemanticScholarOrchestrationTests(unittest.IsolatedAsyncioTestCase):
    def _orchestrator(self, provider=None, **overrides):
        overrides.setdefault("semantic_scholar_enabled", True)
        overrides.setdefault("openalex_enabled", False)
        config = bs_config.BrainedSearchConfig(
            search_provider=provider or _BaseProvider(BASE_HITS),
            llm1=lambda p: '{"answer": "ok"}',
            llm2=None,
            **overrides,
        )
        return bs_orch.UnifiedSearchOrchestrator(config)

    def _request(self, category: str = "academic", language: str = "en", **options):
        return SearchRequest(
            brief="état de l'art de la recherche hybride pour un usage interne",
            keyword_sets=[["retrieval augmented generation"]],
            web_queries=[
                WebQuery(
                    keywords=["retrieval augmented generation"],
                    category=category,
                    language=language,
                )
            ],
            sources=["web"],
            options=SearchOptions(
                max_urls=2, use_llm2=False, query_variants=0, **options
            ),
        )

    async def test_grouped_path_queries_the_api_without_the_searxng_engine(self):
        s2_class = _s2_class(S2_HITS)
        searx = _BaseProvider(BASE_HITS)
        with mock.patch.object(bs_orch, "SemanticScholarProvider", s2_class):
            orchestrator = self._orchestrator(provider=searx)
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(self._request())

        self.assertEqual(len(s2_class.instances), 1)
        self.assertEqual(len(s2_class.instances[0].calls), 1)
        self.assertIn("semantic scholar", result.trace.providers)
        # le moteur homonyme n'est pas demandé à l'instance (option B)
        engines = [kw["engines"] for kw in searx.kwargs]
        self.assertEqual(engines, [["google scholar"]])
        self.assertIn("https://doi.org/10.9/paper", result.trace.urls_selected)

    async def test_a_failing_api_is_relayed_by_the_searxng_engine(self):
        s2_class = _s2_class(S2_HITS, error=SemanticScholarThrottled("429"))
        searx = _BaseProvider(BASE_HITS)
        with mock.patch.object(bs_orch, "SemanticScholarProvider", s2_class):
            orchestrator = self._orchestrator(provider=searx)
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(self._request())

        engines = [kw["engines"] for kw in searx.kwargs]
        self.assertEqual(engines, [["google scholar"], ["semantic scholar"]])
        self.assertIn("searxng:semantic scholar", result.trace.providers)
        self.assertFalse([e for e in result.partial_errors if e.stage == "web_search"])

    async def test_a_non_english_group_skips_the_api(self):
        s2_class = _s2_class(S2_HITS)
        with mock.patch.object(bs_orch, "SemanticScholarProvider", s2_class):
            orchestrator = self._orchestrator()
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(self._request(language="fr"))

        self.assertEqual(s2_class.instances[0].calls, [])
        self.assertNotIn("semantic scholar", result.trace.providers)

    async def test_tab_path_queries_the_api_for_a_scientific_search(self):
        s2_class = _s2_class(S2_HITS)
        with mock.patch.object(bs_orch, "SemanticScholarProvider", s2_class):
            orchestrator = self._orchestrator()
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["retrieval augmented generation"]],
                sources=["web"],
                options=SearchOptions(
                    max_urls=2,
                    use_llm2=False,
                    query_variants=0,
                    categories=["science"],
                    lang=["fr"],
                ),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        # ``lang=["fr"]`` : la requête n'est pas anglophone, donc pas d'API
        self.assertEqual(s2_class.instances[0].calls, [])
        self.assertNotIn("semantic scholar", result.trace.providers)


class SemanticScholarConfigTests(unittest.TestCase):
    def test_defaults(self):
        clean = {k: v for k, v in os.environ.items() if "SEMANTIC" not in k}
        with mock.patch.dict(os.environ, clean, clear=True):
            config = bs_config.BrainedSearchConfig()
        self.assertTrue(config.semantic_scholar_enabled)
        self.assertEqual(config.semantic_scholar_url, DEFAULT_SEMANTIC_SCHOLAR_URL)
        self.assertEqual(config.semantic_scholar_cooldown_s, 900.0)

    def test_the_key_is_read_without_prefix(self):
        with mock.patch.dict(
            os.environ,
            {
                "SEMANTIC_SCHOLAR_API_KEY": "s2-key",
                "BRAINED_SEMANTIC_SCHOLAR_ENABLED": "false",
            },
        ):
            config = bs_config.BrainedSearchConfig()
        self.assertEqual(config.semantic_scholar_api_key, "s2-key")
        self.assertFalse(config.semantic_scholar_enabled)


if __name__ == "__main__":
    unittest.main()
