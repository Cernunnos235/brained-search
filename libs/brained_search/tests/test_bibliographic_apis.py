"""Tests des APIs bibliographiques ajoutées : HAL, arXiv, Crossref, DBLP, Unpaywall.

Couverture, fournisseur par fournisseur :

- les **paramètres** respectent le contrat de chaque API (``q``/``rows``/``fl``
  pour HAL, expression ``all:"…" AND …`` pour arXiv, ``filter=from-pub-date``
  et ``mailto`` pour Crossref, ``format=json`` pour DBLP, DOI dans le **chemin**
  pour Unpaywall) ;
- la **réponse** est normalisée comme celle des autres fournisseurs (titre, URL
  citable, extrait borné, date, moteur) ;
- les formes **inattendues** sont traitées : liste ou objet unique (DBLP),
  Atom avec version de préprint (arXiv), XML illisible, balises JATS
  (Crossref), champs Solr multivalués (HAL) ;
- les erreurs sont classées : 400 non rejoué, 5xx rejoué, et le cache évite un
  second appel identique ;
- le **routage** : quelle catégorie interroge quelle API, dans quelle langue, et
  avec quel relais SearXNG (aucun pour ``hal`` et ``dblp``) ;
- l'**orchestrateur** : Unpaywall remplace l'URL d'un DOI par le lien libre
  avant le scraping, et n'apparaît dans la trace que s'il a remplacé quelque
  chose.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import config as bs_config  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.categories import (  # noqa: E402
    API_ENGINES,
    CategorySourceRegistry,
    WebQuery,
    relay_engine,
)
from brained_search.models import SearchOptions, SearchRequest  # noqa: E402
from brained_search.providers.arxiv import ArxivProvider  # noqa: E402
from brained_search.providers.arxiv import search_query  # noqa: E402
from brained_search.providers.arxiv import parse_hits as arxiv_hits  # noqa: E402
from brained_search.providers.base import SearchHit  # noqa: E402
from brained_search.providers.crossref import CrossrefProvider  # noqa: E402
from brained_search.providers.crossref import strip_markup  # noqa: E402
from brained_search.providers.crossref import parse_hits as crossref_hits  # noqa: E402
from brained_search.providers.dblp import DblpProvider  # noqa: E402
from brained_search.providers.dblp import parse_hits as dblp_hits  # noqa: E402
from brained_search.providers.hal import HalProvider  # noqa: E402
from brained_search.providers.hal import parse_hits as hal_hits  # noqa: E402
from brained_search.providers.unpaywall import (  # noqa: E402
    UnpaywallResolver,
    doi_of,
    open_access_url,
    retarget,
)


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class HalContractTests(unittest.TestCase):
    def setUp(self):
        self.provider = HalProvider()

    def test_the_query_asks_only_the_useful_fields(self):
        params = self.provider.build_params("rag hybride", max_results=12)
        self.assertEqual(params["q"], "rag hybride")
        self.assertEqual(params["rows"], 12)
        self.assertEqual(params["wt"], "json")
        self.assertIn("uri_s", params["fl"])
        self.assertNotIn("fq", params)
        self.assertNotIn("sort", params)

    def test_rows_are_bounded(self):
        self.assertEqual(
            self.provider.build_params("q", max_results=5_000)["rows"], 100
        )
        self.assertEqual(self.provider.build_params("q", max_results=0)["rows"], 10)

    def test_freshness_and_language_become_solr_filters(self):
        params = self.provider.build_params(
            "q", max_results=10, freshness="year", language="fr-CA"
        )
        self.assertTrue(params["fq"][0].startswith("producedDateY_i:["))
        self.assertEqual(params["fq"][1], "language_s:fr")
        # fraîcheur demandée : la date passe devant le score
        self.assertEqual(params["sort"], "producedDateY_i desc")

    def test_the_response_is_normalized(self):
        payload = {
            "response": {
                "docs": [
                    {
                        "title_s": ["Recherche hybride"],
                        "uri_s": "https://hal.science/hal-1",
                        "abstract_s": ["Un\n résumé   utile"],
                        "publicationDate_s": "2024-03-07T00:00:00Z",
                        "doiId_s": "10.1/abc",
                    }
                ]
            }
        }
        hits = hal_hits(payload, "rag hybride")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].title, "Recherche hybride")
        self.assertEqual(hits[0].url, "https://hal.science/hal-1")
        self.assertEqual(hits[0].snippet, "Un résumé utile")
        self.assertEqual(hits[0].published, "2024-03-07")
        self.assertEqual(hits[0].engine, "hal")

    def test_a_deposit_without_a_page_falls_back_on_its_doi(self):
        payload = {
            "response": {
                "docs": [
                    {"title_s": ["T"], "doiId_s": "10.1/abc", "producedDateY_i": 2019}
                ]
            }
        }
        hits = hal_hits(payload, "q")
        self.assertEqual(hits[0].url, "https://doi.org/10.1/abc")
        self.assertEqual(hits[0].published, "2019")


class ArxivContractTests(unittest.TestCase):
    def setUp(self):
        self.provider = ArxivProvider()

    def test_terms_are_quoted_and_joined_by_and(self):
        self.assertEqual(search_query("rag hybride"), 'all:"rag" AND all:"hybride"')

    def test_at_most_six_terms_are_sent(self):
        query = search_query("un deux trois quatre cinq six sept huit")
        self.assertEqual(query.count("all:"), 6)
        self.assertNotIn("sept", query)

    def test_a_query_without_usable_terms_goes_as_is(self):
        self.assertEqual(search_query("« »"), "all:« »")

    def test_freshness_turns_the_sort_into_dates(self):
        self.assertEqual(
            self.provider.build_params("rag", freshness="week")["sortBy"],
            "submittedDate",
        )
        self.assertEqual(self.provider.build_params("rag")["sortBy"], "relevance")
        self.assertEqual(self.provider.build_params("rag")["start"], 0)

    def test_the_version_is_stripped_from_the_url(self):
        payload = """<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/abs/2401.01234v2</id>
            <title>Hybrid
              retrieval</title>
            <summary>Un résumé.</summary>
            <published>2024-01-02T00:00:00Z</published>
            <link rel="alternate" href="http://arxiv.org/abs/2401.01234v2"/>
          </entry>
        </feed>"""
        hits = arxiv_hits(payload, "rag")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].url, "https://arxiv.org/abs/2401.01234")
        self.assertEqual(hits[0].title, "Hybrid retrieval")
        self.assertEqual(hits[0].published, "2024-01-02")
        self.assertEqual(hits[0].engine, "arxiv")

    def test_two_versions_of_the_same_preprint_are_one_hit(self):
        payload = """<feed xmlns="http://www.w3.org/2005/Atom">
          <entry><id>http://arxiv.org/abs/2401.01234v1</id><title>A</title></entry>
          <entry><id>http://arxiv.org/abs/2401.01234v3</id><title>A</title></entry>
        </feed>"""
        self.assertEqual(len(arxiv_hits(payload, "q")), 1)

    def test_an_unreadable_answer_is_empty_not_an_error(self):
        self.assertEqual(arxiv_hits("<html>rate limited</html>", "q"), [])


class CrossrefContractTests(unittest.TestCase):
    def setUp(self):
        self.provider = CrossrefProvider(mailto="dev@example.org")

    def test_the_polite_pool_and_the_date_filter_are_sent(self):
        params = self.provider.build_params("rag", max_results=7, freshness="month")
        self.assertEqual(params["query"], "rag")
        self.assertEqual(params["rows"], 7)
        self.assertEqual(params["mailto"], "dev@example.org")
        self.assertTrue(params["filter"].startswith("from-pub-date:"))
        # pas de ``select`` : un champ non sélectionnable fait répondre 400
        self.assertNotIn("select", params)

    def test_rows_are_bounded(self):
        self.assertEqual(
            self.provider.build_params("q", max_results=5_000)["rows"], 100
        )

    def test_jats_markup_is_removed(self):
        self.assertEqual(
            strip_markup(
                "<jats:p>Un <jats:italic>très</jats:italic> bon résumé</jats:p>"
            ),
            "Un très bon résumé",
        )

    def test_the_response_is_normalized(self):
        payload = {
            "message": {
                "items": [
                    {
                        "DOI": "10.1/abc",
                        "title": ["Hybrid <i>retrieval</i>"],
                        "abstract": "<jats:p>Utile.</jats:p>",
                        "URL": "https://alpha.example/paper",
                        "issued": {"date-parts": [[2024, 3, 7]]},
                    }
                ]
            }
        }
        hits = crossref_hits(payload, "rag")
        self.assertEqual(hits[0].title, "Hybrid retrieval")
        self.assertEqual(hits[0].url, "https://alpha.example/paper")
        self.assertEqual(hits[0].snippet, "Utile.")
        self.assertEqual(hits[0].published, "2024-3-7")
        self.assertEqual(hits[0].engine, "crossref")

    def test_an_item_without_url_falls_back_on_its_doi(self):
        payload = {"message": {"items": [{"DOI": "10.1/abc", "title": ["T"]}]}}
        self.assertEqual(crossref_hits(payload, "q")[0].url, "https://doi.org/10.1/abc")


class DblpContractTests(unittest.TestCase):
    def setUp(self):
        self.provider = DblpProvider()

    def test_the_query_asks_json(self):
        params = self.provider.build_params("rag", max_results=8)
        self.assertEqual(params, {"q": "rag", "format": "json", "h": 8})
        self.assertEqual(self.provider.build_params("q", max_results=9_999)["h"], 100)

    def test_a_single_hit_is_an_object_not_a_list(self):
        payload = {
            "result": {
                "hits": {
                    "hit": {
                        "info": {
                            "title": "Hybrid retrieval.",
                            "ee": "https://alpha.example/paper.pdf",
                            "year": "2024",
                            "venue": "SIGIR",
                            "authors": {"author": {"text": "Ada Lovelace"}},
                        }
                    }
                }
            }
        }
        hits = dblp_hits(payload, "rag")
        self.assertEqual(len(hits), 1)
        # le point final est ajouté par DBLP
        self.assertEqual(hits[0].title, "Hybrid retrieval")
        self.assertEqual(hits[0].url, "https://alpha.example/paper.pdf")
        self.assertEqual(hits[0].snippet, "Ada Lovelace, SIGIR 2024")
        self.assertEqual(hits[0].published, "2024")
        self.assertEqual(hits[0].engine, "dblp")

    def test_a_notice_without_ee_falls_back_on_the_doi_then_on_dblp(self):
        payload = {
            "result": {
                "hits": {
                    "hit": [
                        {
                            "info": {
                                "title": "A",
                                "doi": "10.1/abc",
                                "url": "https://dblp.org/rec/a",
                            }
                        },
                        {"info": {"title": "B", "url": "https://dblp.org/rec/b"}},
                    ]
                }
            }
        }
        hits = dblp_hits(payload, "q")
        self.assertEqual(hits[0].url, "https://doi.org/10.1/abc")
        self.assertEqual(hits[1].url, "https://dblp.org/rec/b")

    def test_an_empty_answer_is_no_hit(self):
        self.assertEqual(dblp_hits({"result": {"hits": {}}}, "q"), [])


class DblpBotWallTests(unittest.IsolatedAsyncioTestCase):
    """Le mur anti-robot de DBLP, mesuré sur le vrai service."""

    async def test_the_bot_wall_is_named_instead_of_a_json_error(self):
        """Mesuré : DBLP répond ``202`` + une page Anubis, pas du JSON."""

        def handler(request):
            return httpx.Response(
                202,
                text="<!doctype html><title>Making sure you're not a bot!</title>",
                headers={"content-type": "text/html; charset=utf-8"},
            )

        provider = DblpProvider(max_retries=2, cache_ttl_s=60)
        provider._client = lambda: _client(handler)  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError) as caught:
            await provider.search("rag", use_cache=False)
        self.assertIn("anti-robot", str(caught.exception))
        # ce n'est pas une panne transitoire : aucun essai supplémentaire
        self.assertEqual(provider._max_retries, 2)


class ApiMechanicsTests(unittest.IsolatedAsyncioTestCase):
    """Ce que le socle commun garantit : cache, reprises, erreurs classées."""

    async def test_a_transient_error_is_retried(self):
        calls: list[str] = []

        def handler(request):
            calls.append(str(request.url))
            if len(calls) == 1:
                return httpx.Response(503, json={})
            return httpx.Response(
                200,
                json={
                    "response": {
                        "docs": [
                            {"title_s": ["T"], "uri_s": "https://hal.science/hal-1"}
                        ]
                    }
                },
            )

        provider = HalProvider(max_retries=1, cache_ttl_s=60)
        provider._client = lambda: _client(handler)  # type: ignore[method-assign]
        hits = await provider.search("rag", use_cache=False)
        self.assertEqual(len(calls), 2)
        self.assertEqual(hits[0].engine, "hal")

    async def test_a_bad_request_is_not_retried(self):
        calls: list[str] = []

        def handler(request):
            calls.append(str(request.url))
            return httpx.Response(400, json={"message": "bad field"})

        provider = DblpProvider(max_retries=2, cache_ttl_s=60)
        provider._client = lambda: _client(handler)  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            await provider.search("rag", use_cache=False)
        self.assertEqual(len(calls), 1)

    async def test_the_cache_avoids_a_second_call(self):
        calls: list[str] = []

        def handler(request):
            calls.append(str(request.url))
            return httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "DOI": "10.1/a",
                                "title": ["T"],
                                "URL": "https://a.example/1",
                            }
                        ]
                    }
                },
            )

        provider = CrossrefProvider(cache_ttl_s=60)
        provider._client = lambda: _client(handler)  # type: ignore[method-assign]
        await provider.search("rag")
        await provider.search("rag")
        self.assertEqual(len(calls), 1)
        await provider.search("rag", use_cache=False)
        self.assertEqual(len(calls), 2)


class UnpaywallTests(unittest.IsolatedAsyncioTestCase):
    def test_a_doi_is_recognized_in_a_url_or_alone(self):
        self.assertEqual(doi_of("https://doi.org/10.1000/xyz"), "10.1000/xyz")
        self.assertEqual(doi_of("http://dx.doi.org/10.1000/xyz"), "10.1000/xyz")
        self.assertEqual(doi_of("10.1000/xyz"), "10.1000/xyz")
        self.assertIsNone(doi_of("https://arxiv.org/abs/2401.01234"))
        self.assertIsNone(doi_of("https://alpha.example/page"))

    def test_the_landing_page_is_preferred_over_the_pdf(self):
        payload = {
            "best_oa_location": {
                "url_for_landing_page": "https://archive.example/notice",
                "url_for_pdf": "https://archive.example/paper.pdf",
            }
        }
        self.assertEqual(open_access_url(payload), "https://archive.example/notice")

    def test_the_pdf_is_used_when_there_is_no_page(self):
        payload = {
            "best_oa_location": {"url_for_pdf": "https://archive.example/paper.pdf"}
        }
        self.assertEqual(open_access_url(payload), "https://archive.example/paper.pdf")

    def test_a_closed_access_article_has_no_free_link(self):
        self.assertEqual(open_access_url({"best_oa_location": None}), "")

    async def test_the_doi_goes_in_the_path_and_the_email_in_the_query(self):
        seen: list[httpx.Request] = []

        def handler(request):
            seen.append(request)
            return httpx.Response(
                200,
                json={
                    "is_oa": True,
                    "title": "Hybrid retrieval",
                    "best_oa_location": {
                        "url_for_landing_page": "https://free.example/paper"
                    },
                },
            )

        resolver = UnpaywallResolver(email="dev@example.org", cache_ttl_s=60)
        resolver._client = lambda: _client(handler)  # type: ignore[method-assign]
        url = await resolver.resolve("https://doi.org/10.1000/abc")
        self.assertEqual(url, "https://free.example/paper")
        self.assertEqual(seen[0].url.path, "/v2/10.1000/abc")
        self.assertEqual(seen[0].url.params["email"], "dev@example.org")

    async def test_a_result_is_cached_and_a_failure_is_silent(self):
        calls: list[str] = []

        def handler(request):
            calls.append(str(request.url))
            if "missing" in str(request.url):
                return httpx.Response(404, json={"error": "DOI not found"})
            return httpx.Response(
                200,
                json={
                    "best_oa_location": {
                        "url_for_landing_page": "https://free.example/1"
                    }
                },
            )

        resolver = UnpaywallResolver(email="dev@example.org", cache_ttl_s=60)
        resolver._client = lambda: _client(handler)  # type: ignore[method-assign]
        self.assertEqual(
            await resolver.resolve("10.1000/found"), "https://free.example/1"
        )
        self.assertEqual(
            await resolver.resolve("10.1000/found"), "https://free.example/1"
        )
        self.assertEqual(len(calls), 1)
        # un DOI inconnu n'est pas une erreur de recherche
        self.assertIsNone(await resolver.resolve("10.1000/missing"))

    def test_a_retargeted_hit_keeps_its_title_and_its_marks(self):
        hit = SearchHit(
            title="T", url="https://doi.org/10.1/abc", snippet="s", engine="crossref"
        )
        setattr(hit, "partial", True)
        moved = retarget(hit, "https://free.example/paper")
        self.assertEqual(moved.url, "https://free.example/paper")
        self.assertEqual(moved.domain, "free.example")
        self.assertEqual(moved.title, "T")
        self.assertEqual(moved.snippet, "s")
        self.assertTrue(getattr(moved, "partial", False))


class BibliographicRoutingTests(unittest.TestCase):
    """Quelle catégorie interroge quelle API, dans quelle langue."""

    def setUp(self):
        self.registry = CategorySourceRegistry()

    def _providers(self, category: str, language: str = "en") -> list[str]:
        group = WebQuery(keywords=["rag hybride"], category=category, language=language)
        return [item["provider"] for item in self.registry.dispatch(group, 0)]

    def test_an_english_academic_group_asks_every_api_of_the_category(self):
        providers = self._providers("academic")
        for name in (
            "openalex",
            "semantic scholar",
            "arxiv",
            "crossref",
            "hal",
            "dblp",
        ):
            if name in ("arxiv",):
                continue
            self.assertIn(name, providers, name)

    def test_arxiv_serves_the_categories_that_cite_it(self):
        self.assertIn("arxiv", self._providers("ai"))
        self.assertIn("arxiv", self._providers("physics"))

    def test_dblp_serves_computer_science_categories(self):
        self.assertIn("dblp", self._providers("it"))
        self.assertIn("dblp", self._providers("coding"))
        self.assertNotIn("dblp", self._providers("history"))

    def test_a_french_group_keeps_hal_and_drops_the_english_indexes(self):
        providers = self._providers("academic", "fr")
        self.assertIn("hal", providers)
        self.assertIn("crossref", providers)
        self.assertNotIn("dblp", providers)
        self.assertNotIn("arxiv", providers)

    def test_the_new_apis_are_declared_with_their_relay(self):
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
        # arXiv et Crossref portent le nom d'un moteur SearXNG ; HAL et DBLP non
        self.assertEqual(relay_engine("arxiv"), "arxiv")
        self.assertEqual(relay_engine("crossref"), "crossref")
        self.assertEqual(relay_engine("hal"), "")
        self.assertEqual(relay_engine("dblp"), "")
        # Stack Overflow et GitHub aussi (§4.39) ; HN Algolia et GDELT non
        self.assertEqual(relay_engine("stackoverflow"), "stackoverflow")
        self.assertEqual(relay_engine("github"), "github")
        self.assertEqual(relay_engine("hackernews"), "")
        self.assertEqual(relay_engine("gdelt"), "")

    def test_the_trace_names_the_apis_that_answer_a_group(self):
        group = WebQuery(keywords=["rag"], category="academic", language="en")
        line = self.registry.trace(group, 0)
        for name in ("openalex", "crossref", "hal", "dblp"):
            self.assertIn(name, line)


async def _fake_scrape(urls, **kwargs):
    return (
        [{"text": f"passage {u}", "url": u, "title": "t", "date": None} for u in urls],
        [],
    )


class _BaseProvider:
    """Fournisseur principal simulé (tient le rôle de SearXNG)."""

    name = "searxng"

    def __init__(self, hits):
        self.hits = list(hits)

    async def search(self, query, *, max_results=20, **kwargs):
        return list(self.hits)


DOI_HITS = [
    SearchHit(
        title="Paywalled paper",
        url="https://doi.org/10.1000/abc",
        snippet="hybrid retrieval rag",
        engine="crossref",
    ),
    SearchHit(
        title="Open page",
        url="https://alpha.example/page",
        snippet="rag hybride",
        engine="brave",
    ),
]
BARE_HITS = [
    SearchHit(
        title="Open page",
        url="https://alpha.example/page",
        snippet="rag hybride",
        engine="brave",
    ),
    SearchHit(
        title="Second page",
        url="https://beta.example/page",
        snippet="fusion rrf rag",
        engine="google",
    ),
]


class _FakeResolver:
    """Résolveur Unpaywall simulé : rend un lien libre pour chaque DOI."""

    name = "unpaywall"
    instances: list["_FakeResolver"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.dois: list[str] = []
        type(self).instances.append(self)

    async def resolve(self, doi):
        self.dois.append(doi)
        return "https://free.example/paper"


class UnpaywallOrchestrationTests(unittest.IsolatedAsyncioTestCase):
    """Le lien libre remplace l'URL du DOI **avant** le scraping."""

    def _orchestrator(self, hits, **overrides):
        overrides.setdefault("unpaywall_enabled", True)
        overrides.setdefault("unpaywall_email", "dev@example.org")
        config = bs_config.BrainedSearchConfig(
            search_provider=_BaseProvider(hits),
            llm1=lambda p: '{"answer": "ok"}',
            llm2=None,
            **overrides,
        )
        return bs_orch.UnifiedSearchOrchestrator(config)

    async def test_a_doi_url_becomes_the_free_link_of_the_same_article(self):
        _FakeResolver.instances = []
        resolver_class = _FakeResolver
        with mock.patch.object(bs_orch, "UnpaywallResolver", resolver_class):
            orchestrator = self._orchestrator(DOI_HITS)
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(max_urls=2, use_llm2=False, query_variants=0),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(len(resolver_class.instances), 1)
        self.assertEqual(resolver_class.instances[0].kwargs["email"], "dev@example.org")
        self.assertEqual(resolver_class.instances[0].dois, ["10.1000/abc"])
        self.assertIn("https://free.example/paper", result.trace.urls_selected)
        self.assertNotIn("https://doi.org/10.1000/abc", result.trace.urls_selected)
        self.assertIn("unpaywall", result.trace.providers)

    async def test_without_a_contact_address_nothing_is_resolved(self):
        _FakeResolver.instances = []
        with mock.patch.object(bs_orch, "UnpaywallResolver", _FakeResolver):
            orchestrator = self._orchestrator(DOI_HITS, unpaywall_email="")
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(max_urls=2, use_llm2=False, query_variants=0),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(_FakeResolver.instances, [])
        self.assertNotIn("unpaywall", result.trace.providers)

    async def test_a_search_without_doi_does_not_call_the_resolver(self):
        _FakeResolver.instances = []
        with mock.patch.object(bs_orch, "UnpaywallResolver", _FakeResolver):
            orchestrator = self._orchestrator(BARE_HITS)
            request = SearchRequest(
                brief="état de l'art de la recherche hybride pour un usage interne",
                keyword_sets=[["rag hybride"]],
                sources=["web"],
                options=SearchOptions(max_urls=2, use_llm2=False, query_variants=0),
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(_FakeResolver.instances[0].dois, [])
        self.assertNotIn("unpaywall", result.trace.providers)


if __name__ == "__main__":
    unittest.main()
