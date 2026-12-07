"""Tests de l'API OpenAlex (index scientifique gratuit) et de son branchement.

Couverture :
- les paramètres respectent le contrat de l'API (``per-page`` borné 1–200,
  ``select`` des seuls champs utiles, ``from_publication_date`` pour la
  fraîcheur, ``language`` pour la langue, langue ramenée à deux lettres) ;
- la réponse est normalisée comme celle des autres fournisseurs (titre, URL
  citable, résumé reconstruit depuis l'index inversé, date, moteur) ;
- les erreurs sont classées : 400/401 non rejoués, 429/5xx rejoués ;
- un filtre de langue qui vide la réponse est rejoué sans lui — un ensemble
  scientifique n'est jamais muet à cause d'une métadonnée de langue ;
- le cache évite un second appel identique ;
- la catégorie ``academic`` (qui cite ``openalex``) reçoit l'API dans
  ``dispatch``, la catégorie ``general`` non, et l'onglet l'obtient sur la
  catégorie SearXNG ``science`` ;
- l'orchestrateur interroge SearXNG **et** OpenAlex en parallèle, en nommant le
  fournisseur dans la trace.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import os
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import config as bs_config  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.cache import TTLCache  # noqa: E402
from brained_search.categories import (  # noqa: E402
    OPENALEX_RELAY,
    CategorySourceRegistry,
    WebQuery,
    apis_requested,
    without_api_engines,
)
from brained_search.models import SearchOptions, SearchRequest  # noqa: E402
from brained_search.providers.base import SearchHit  # noqa: E402
from brained_search.providers.openalex import (  # noqa: E402
    DEFAULT_OPENALEX_URL,
    MAX_PER_PAGE,
    OpenAlexProvider,
    abstract_of,
    language_filter,
    parse_hits,
    since_date,
)


def _work(**overrides) -> dict:
    work = {
        "id": "https://openalex.org/W1",
        "doi": "https://doi.org/10.1/abc",
        "title": "Hybrid retrieval",
        "publication_date": "2024-03-07",
        "language": "en",
        "primary_location": {"landing_page_url": "https://alpha.example/paper"},
        "abstract_inverted_index": {"Retrieval": [0], "hybride": [1], "utile": [2]},
    }
    work.update(overrides)
    return work


def _payload(works) -> dict:
    return {"meta": {"count": len(works)}, "results": works}


class OpenAlexContractTests(unittest.TestCase):
    """Ce que la requête envoie à l'API."""

    def setUp(self):
        self.provider = OpenAlexProvider(mailto="dev@example.org")

    def test_default_params_ask_for_relevance_and_few_fields(self):
        params = self.provider.build_params("rag hybride", max_results=20)
        self.assertEqual(params["search"], "rag hybride")
        self.assertEqual(params["per-page"], 20)
        self.assertIn("title", params["select"].split(","))
        self.assertNotIn("authorships", params["select"])
        self.assertEqual(params["mailto"], "dev@example.org")
        self.assertNotIn("filter", params)
        self.assertNotIn("api_key", params)

    def test_per_page_is_clamped_to_the_api_limit(self):
        self.assertEqual(self.provider.build_params("q", max_results=0)["per-page"], 10)
        self.assertEqual(
            self.provider.build_params("q", max_results=999)["per-page"], MAX_PER_PAGE
        )

    def test_freshness_becomes_a_publication_date_filter(self):
        today = date(2026, 12, 5)
        self.assertEqual(since_date("week", today), "2026-11-28")
        self.assertEqual(since_date("year", today), "2025-12-05")
        self.assertIsNone(since_date("any", today))
        self.assertIsNone(since_date(None, today))
        self.assertIsNone(since_date("nonsense", today))
        params = self.provider.build_params("q", freshness="month")
        self.assertIn("from_publication_date:", params["filter"])

    def test_language_filter_uses_two_letter_codes(self):
        self.assertEqual(language_filter("fr-CA"), "fr")
        self.assertEqual(language_filter("zh_Hans"), "zh")
        self.assertIsNone(language_filter("english"))
        self.assertIsNone(language_filter(None))
        params = self.provider.build_params("q", language="fr-FR")
        self.assertIn("language:fr", params["filter"])

    def test_api_key_is_sent_when_configured(self):
        provider = OpenAlexProvider(api_key="secret")
        self.assertEqual(provider.build_params("q")["api_key"], "secret")


class OpenAlexNormalizationTests(unittest.TestCase):
    """Normalisation de la réponse, sans réseau."""

    def test_abstract_is_rebuilt_from_the_inverted_index(self):
        self.assertEqual(abstract_of(_work()), "Retrieval hybride utile")
        self.assertEqual(abstract_of({"abstract_inverted_index": {}}), "")
        self.assertEqual(abstract_of({}), "")
        # positions dupliquées : le premier mot vu gagne, aucune exception
        self.assertEqual(
            abstract_of({"abstract_inverted_index": {"a": [0], "b": [0, 1]}}), "a b"
        )

    def test_url_preference_and_deduplication(self):
        hits = parse_hits(
            _payload(
                [
                    _work(),
                    # même URL, doublon écarté
                    _work(title="bis"),
                    # sans page d'accueil : le DOI sert d'URL
                    _work(
                        id="https://openalex.org/W2",
                        doi="https://doi.org/10.2/def",
                        primary_location={},
                    ),
                    # ni page ni DOI : la notice OpenAlex reste citable
                    _work(id="https://openalex.org/W3", doi=None, primary_location={}),
                    # ni l'un ni l'autre : écarté
                    _work(id=None, doi=None, primary_location={}),
                ]
            ),
            "rag hybride",
        )
        self.assertEqual(
            [h.url for h in hits],
            [
                "https://alpha.example/paper",
                "https://doi.org/10.2/def",
                "https://openalex.org/W3",
            ],
        )
        self.assertEqual(hits[0].engine, "openalex")
        self.assertEqual(hits[0].published, "2024-03-07")
        self.assertEqual(hits[0].query, "rag hybride")
        self.assertEqual(hits[0].snippet, "Retrieval hybride utile")

    def test_display_name_replaces_a_missing_title(self):
        hits = parse_hits(
            _payload([_work(title=None, display_name="Titre affiché")]), "q"
        )
        self.assertEqual(hits[0].title, "Titre affiché")

    def test_long_abstract_is_clipped(self):
        abstract = {"mot": list(range(4000))}
        hits = parse_hits(_payload([_work(abstract_inverted_index=abstract)]), "q")
        self.assertLessEqual(len(hits[0].snippet), 1000)
        self.assertTrue(hits[0].snippet.endswith("…"))


class OpenAlexProviderTests(unittest.IsolatedAsyncioTestCase):
    def _provider(self, handler, **kwargs):
        """Fournisseur branché sur un transport simulé (aucun réseau)."""
        kwargs.setdefault("max_retries", 0)
        provider = OpenAlexProvider(
            cache=TTLCache(ttl_s=60, prefix=f"test-openalex-{id(handler)}"),
            **kwargs,
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider._client = lambda: client  # type: ignore[method-assign]
        return provider

    async def test_search_sends_the_expected_query(self):
        requests: list[str] = []

        def handler(request: httpx.Request):
            requests.append(str(request.url))
            return httpx.Response(200, json=_payload([_work()]))

        provider = self._provider(handler, mailto="dev@example.org")
        hits = await provider.search("rag hybride", max_results=5, lang=["fr"])

        self.assertEqual(requests[0].split("?")[0], DEFAULT_OPENALEX_URL)
        self.assertIn("search=rag+hybride", requests[0])
        self.assertIn("per-page=5", requests[0])
        self.assertIn("mailto=dev%40example.org", requests[0])
        self.assertEqual([h.url for h in hits], ["https://alpha.example/paper"])

    async def test_empty_language_filtered_answer_is_retried_without_filter(self):
        calls: list[str] = []

        def handler(request: httpx.Request):
            calls.append(str(request.url))
            if "filter=" in str(request.url):
                return httpx.Response(200, json=_payload([]))
            return httpx.Response(
                200, json=_payload([_work(primary_location={}, doi=None)])
            )

        provider = self._provider(handler)
        hits = await provider.search("q", lang=["fr"])

        self.assertEqual(len(calls), 2)
        self.assertIn("language%3Afr", calls[0])
        self.assertNotIn("filter=", calls[1])
        self.assertEqual([h.url for h in hits], ["https://openalex.org/W1"])

    async def test_a_bad_request_is_not_retried(self):
        calls: list[int] = []

        def handler(request: httpx.Request):
            calls.append(1)
            return httpx.Response(
                400,
                json={"error": "Invalid query parameters error.", "message": "bogus"},
            )

        provider = self._provider(handler, max_retries=2)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("q")
        self.assertEqual(len(calls), 1)
        self.assertIn("400", str(ctx.exception))
        self.assertIn("bogus", str(ctx.exception))

    async def test_rate_limit_is_retried(self):
        calls: list[int] = []

        def handler(request: httpx.Request):
            calls.append(1)
            if len(calls) == 1:
                return httpx.Response(429, json={"error": "rate limited"})
            return httpx.Response(200, json=_payload([_work()]))

        provider = self._provider(handler, max_retries=1)
        hits = await provider.search("q")
        self.assertEqual(len(calls), 2)
        self.assertEqual([h.url for h in hits], ["https://alpha.example/paper"])

    async def test_identical_search_is_served_from_cache(self):
        calls: list[int] = []

        def handler(request: httpx.Request):
            calls.append(1)
            return httpx.Response(200, json=_payload([_work()]))

        provider = self._provider(handler)
        await provider.search("q", max_results=10)
        await provider.search("q", max_results=10)
        self.assertEqual(len(calls), 1)
        await provider.search("q", max_results=10, use_cache=False)
        self.assertEqual(len(calls), 2)


class OpenAlexDispatchTests(unittest.TestCase):
    """Le routage : quelle catégorie interroge l'API, et quand."""

    def setUp(self):
        self.registry = CategorySourceRegistry()

    def _providers(self, category: str, index: int = 0) -> list[str]:
        group = WebQuery(keywords=["rag hybride"], category=category)
        return [item["provider"] for item in self.registry.dispatch(group, index)]

    def test_scientific_categories_get_the_api(self):
        for category in ("academic", "physics", "chemistry", "science_other"):
            self.assertIn("openalex", self._providers(category), category)

    def test_other_categories_do_not(self):
        for category in ("general", "news", "social_media", "mythology"):
            self.assertNotIn("openalex", self._providers(category), category)

    def test_trace_names_the_provider(self):
        group = WebQuery(keywords=["rag hybride"], category="academic")
        self.assertIn("openalex", self.registry.trace(group, 0))

    def test_the_api_replaces_the_searxng_engine_of_the_same_name(self):
        """Option B : le moteur ``openalex`` n'est plus transmis à l'instance."""
        group = WebQuery(keywords=["rag hybride"], category="academic")
        for index in (0, 1, 2):
            engines = self.registry.dispatch(group, index)[0]["engines"]
            self.assertNotIn("openalex", engines)
        # les moteurs restants gardent leur ordre : ``academic`` = google
        # scholar, semantic scholar, crossref, hal, dblp — les sources servies
        # par une API (``openalex`` §4.35, ``semantic scholar`` §4.36, arXiv,
        # Crossref, HAL, DBLP §4.38) sont retirées, il ne reste que Google
        # Scholar
        self.assertEqual(
            self.registry.searxng_engines("academic", 0), ["google scholar"]
        )
        self.assertEqual(
            self.registry.searxng_engines("academic", 1), ["google scholar"]
        )
        self.assertEqual(
            without_api_engines(["openalex", "crossref", "google scholar"]),
            ["google scholar"],
        )
        self.assertEqual(
            without_api_engines(
                ["openalex", "semantic scholar", "arxiv", "crossref", "hal", "dblp"]
            ),
            [],
        )

    def test_a_category_listing_only_openalex_falls_back_on_the_language(self):
        registry = CategorySourceRegistry(
            config=type("C", (), {"category_engines": {"academic": ["openalex"]}})()
        )
        # sans langue : l'instance garde ses moteurs par défaut
        self.assertEqual(registry.searxng_engines("academic", 0), [])
        # avec une langue : les moteurs généraux de la langue (règle 3 de
        # ``routing``), jamais un ensemble muet
        self.assertEqual(registry.searxng_engines("academic", 0, "fr"), ["qwant"])

    def test_the_tab_signal_is_the_category_or_the_engine(self):
        self.assertTrue(apis_requested(["science"], None))
        self.assertTrue(apis_requested(None, ["openalex"]))
        # les nouvelles catégories de l'onglet ouvrent leurs propres API (§4.39)
        self.assertEqual(
            apis_requested(["it"], None), {"github", "stackoverflow", "hackernews"}
        )
        self.assertEqual(apis_requested(["news"], None), {"gdelt"})
        self.assertFalse(apis_requested(["general"], ["brave"]))
        self.assertFalse(apis_requested(None, None))


async def _fake_scrape(urls, **kwargs):
    return (
        [{"text": f"passage {u}", "url": u, "title": "t", "date": None} for u in urls],
        [],
    )


class _BaseProvider:
    """Fournisseur principal simulé (tient le rôle de SearXNG)."""

    name = "searxng"

    def __init__(self, hits, *, error: Exception | None = None):
        self.hits = list(hits)
        self.error = error
        self.calls: list[str] = []
        self.kwargs: list[dict] = []

    async def search(self, query, *, max_results=20, **kwargs):
        self.calls.append(query)
        self.kwargs.append(kwargs)
        if self.error is not None:
            raise self.error
        return list(self.hits)


def _openalex_class(hits, *, error: Exception | None = None):
    """Classe de remplacement d'OpenAlexProvider, avec fuite d'état."""
    instances: list = []

    class _OpenAlex:
        name = "openalex"
        instances: list

        def __init__(
            self, mailto="", api_key="", base_url="", timeout_s=10.0, **kwargs
        ):
            self.mailto = mailto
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
                    engine="openalex",
                    query=query,
                )
                for h in hits
            ]

    _OpenAlex.instances = instances
    return _OpenAlex


BASE_HITS = [
    SearchHit(
        title="A", url="https://alpha.example/a", snippet="rag hybride", engine="bing"
    ),
    SearchHit(
        title="B", url="https://beta.example/b", snippet="fusion rrf", engine="google"
    ),
]
PAPER_HITS = [
    SearchHit(
        title="C",
        url="https://paper.example/c",
        snippet="hybrid retrieval",
        engine="openalex",
    ),
]


class OpenAlexOrchestrationTests(unittest.IsolatedAsyncioTestCase):
    """L'API est interrogée en parallèle et ses URL entrent dans la sélection."""

    def _orchestrator(self, provider=None, **overrides):
        # ``conftest.py`` désactive les APIs scientifiques par défaut (aucun test
        # ne part sur le réseau) : ce fichier-ci teste OpenAlex, donc il la
        # réactive explicitement — et laisse Semantic Scholar éteinte, pour que
        # les assertions ne dépendent pas d'un second fournisseur.
        overrides.setdefault("openalex_enabled", True)
        overrides.setdefault("semantic_scholar_enabled", False)
        config = bs_config.BrainedSearchConfig(
            search_provider=provider or _BaseProvider(BASE_HITS),
            llm1=lambda p: '{"answer": "ok"}',
            llm2=None,
            **overrides,
        )
        return bs_orch.UnifiedSearchOrchestrator(config)

    async def test_grouped_path_queries_openalex_for_a_scientific_category(self):
        openalex_class = _openalex_class(PAPER_HITS)
        with mock.patch.object(bs_orch, "OpenAlexProvider", openalex_class):
            orchestrator = self._orchestrator(openalex_mailto="dev@example.org")
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                web_queries=[
                    WebQuery(
                        keywords=["rag hybride"], category="academic", language="en"
                    )
                ],
                sources=["web"],
                options=SearchOptions(max_urls=2, use_llm2=False, query_variants=0),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(len(openalex_class.instances), 1)
        instance = openalex_class.instances[0]
        self.assertEqual(instance.mailto, "dev@example.org")
        self.assertEqual(len(instance.calls), 1)
        self.assertEqual(instance.calls[0][1]["lang"], ["en"])
        self.assertIn("openalex", result.trace.providers)
        self.assertIn("https://paper.example/c", result.trace.urls_selected)

    async def test_grouped_path_ignores_openalex_for_a_general_category(self):
        openalex_class = _openalex_class(PAPER_HITS)
        with mock.patch.object(bs_orch, "OpenAlexProvider", openalex_class):
            orchestrator = self._orchestrator()
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                web_queries=[WebQuery(keywords=["rag hybride"], category="general")],
                sources=["web"],
                options=SearchOptions(max_urls=2, use_llm2=False, query_variants=0),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(openalex_class.instances[0].calls, [])
        self.assertNotIn("openalex", result.trace.providers)

    async def test_tab_path_queries_openalex_when_science_is_selected(self):
        openalex_class = _openalex_class(PAPER_HITS)
        with mock.patch.object(bs_orch, "OpenAlexProvider", openalex_class):
            orchestrator = self._orchestrator()
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(
                    max_urls=2, use_llm2=False, query_variants=0, categories=["science"]
                ),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(len(openalex_class.instances[0].calls), 1)
        self.assertIn("openalex", result.trace.providers)
        self.assertIn("https://paper.example/c", result.trace.urls_selected)

    async def test_tab_path_leaves_openalex_out_without_the_signal(self):
        openalex_class = _openalex_class(PAPER_HITS)
        with mock.patch.object(bs_orch, "OpenAlexProvider", openalex_class):
            orchestrator = self._orchestrator()
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(max_urls=2, use_llm2=False, query_variants=0),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        # le fournisseur existe (rien à configurer) mais n'est pas interrogé
        self.assertEqual(openalex_class.instances[0].calls, [])
        self.assertEqual(result.trace.providers, ["searxng"])

    async def test_the_switch_disables_the_api(self):
        openalex_class = _openalex_class(PAPER_HITS)
        with mock.patch.object(bs_orch, "OpenAlexProvider", openalex_class):
            orchestrator = self._orchestrator(openalex_enabled=False)
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(
                    max_urls=2, use_llm2=False, query_variants=0, categories=["science"]
                ),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(openalex_class.instances, [])
        self.assertEqual(result.trace.providers, ["searxng"])

    async def test_a_failing_api_is_relayed_by_the_searxng_engine(self):
        """Option C : l'API échoue, le moteur ``openalex`` de l'instance répond."""
        openalex_class = _openalex_class(PAPER_HITS, error=RuntimeError("HTTP 429"))
        searx = _BaseProvider(BASE_HITS)
        with mock.patch.object(bs_orch, "OpenAlexProvider", openalex_class):
            orchestrator = self._orchestrator(provider=searx)
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(
                    max_urls=2, use_llm2=False, query_variants=0, categories=["science"]
                ),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        # pas d'erreur : le relais a répondu, et la trace le dit
        self.assertFalse([e for e in result.partial_errors if e.stage == "web_search"])
        self.assertIn("openalex", result.trace.providers)
        self.assertIn(OPENALEX_RELAY, result.trace.providers)
        # deux appels SearXNG : la recherche principale (sans le moteur
        # ``openalex``, servi par l'API) puis le relais, lui seul avec le moteur
        engines = [kw["engines"] for kw in searx.kwargs]
        self.assertEqual(len(engines), 2)
        self.assertNotIn("openalex", engines[0] or [])
        self.assertEqual(engines[1], ["openalex"])
        self.assertTrue(searx.kwargs[1]["strict_engines"])
        self.assertTrue(result.passages)

    async def test_an_empty_api_answer_is_relayed_too(self):
        openalex_class = _openalex_class([])
        searx = _BaseProvider(BASE_HITS)
        with mock.patch.object(bs_orch, "OpenAlexProvider", openalex_class):
            orchestrator = self._orchestrator(provider=searx)
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(
                    max_urls=2, use_llm2=False, query_variants=0, categories=["science"]
                ),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual([kw["engines"] for kw in searx.kwargs][1], ["openalex"])
        self.assertIn(OPENALEX_RELAY, result.trace.providers)
        self.assertIn("https://alpha.example/a", result.trace.urls_selected)

    async def test_no_relay_when_the_api_answers(self):
        openalex_class = _openalex_class(PAPER_HITS)
        searx = _BaseProvider(BASE_HITS)
        with mock.patch.object(bs_orch, "OpenAlexProvider", openalex_class):
            orchestrator = self._orchestrator(provider=searx)
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(
                    max_urls=2, use_llm2=False, query_variants=0, categories=["science"]
                ),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(len(searx.calls), 1, "un seul appel SearXNG : pas de relais")
        self.assertNotIn(OPENALEX_RELAY, result.trace.providers)
        self.assertIn("openalex", result.trace.providers)

    async def test_two_failures_are_named_together(self):
        """API en panne **et** relais en panne : une erreur, les deux causes."""
        openalex_class = _openalex_class(PAPER_HITS, error=RuntimeError("HTTP 429"))

        class _RelayDown(_BaseProvider):
            """Instance qui sert les moteurs habituels mais pas ``openalex``."""

            async def search(self, query, *, max_results=20, **kwargs):
                if kwargs.get("engines") == ["openalex"]:
                    self.calls.append(query)
                    self.kwargs.append(kwargs)
                    raise RuntimeError("None of the engines is loaded by SearXNG")
                return await super().search(query, max_results=max_results, **kwargs)

        searx = _RelayDown(BASE_HITS)
        with mock.patch.object(bs_orch, "OpenAlexProvider", openalex_class):
            orchestrator = self._orchestrator(provider=searx)
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(
                    max_urls=2, use_llm2=False, query_variants=0, categories=["science"]
                ),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        errors = [e for e in result.partial_errors if e.stage == "web_search"]
        self.assertEqual(len(errors), 1)
        self.assertIn("[openalex]", errors[0].target)
        self.assertIn("429", errors[0].error)
        self.assertIn("relais SearXNG impossible", errors[0].error)
        # les résultats du moteur principal restent utilisés
        self.assertIn("https://alpha.example/a", result.trace.urls_selected)


class OpenAlexConfigTests(unittest.TestCase):
    def test_defaults(self):
        # ``conftest.py`` désactive l'API pour tous les tests : le défaut se lit
        # donc dans un environnement vidé de ces variables
        clean = {k: v for k, v in os.environ.items() if "OPENALEX" not in k}
        with mock.patch.dict(os.environ, clean, clear=True):
            config = bs_config.BrainedSearchConfig()
        self.assertTrue(config.openalex_enabled)
        self.assertEqual(config.openalex_url, DEFAULT_OPENALEX_URL)
        self.assertEqual(config.openalex_timeout_s, 10.0)
        self.assertEqual(config.openalex_api_key, "")

    def test_environment_overrides(self):
        with mock.patch.dict(
            os.environ,
            {
                "BRAINED_OPENALEX_ENABLED": "false",
                "BRAINED_OPENALEX_MAILTO": "dev@example.org",
            },
        ):
            config = bs_config.BrainedSearchConfig()
        self.assertFalse(config.openalex_enabled)
        self.assertEqual(config.openalex_mailto, "dev@example.org")


if __name__ == "__main__":
    unittest.main()
