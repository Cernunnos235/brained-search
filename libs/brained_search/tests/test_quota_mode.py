"""Tests du réglage d'usage des fournisseurs à quota (4.md §4.24).

Deux valeurs, aucun compteur local :

- ``light`` (défaut) : le plan ``general`` s'exécute tel qu'il est écrit — un
  seul ensemble paie (le SERP du créneau), les autres interrogeant AnySearch,
  Keenable, Baidu ou LangSearch ; le chemin sans groupes sollicite le
  fournisseur à quota sur toutes ses requêtes ;
- ``frequent`` : les sources **facturées** (Decodo/ReefAPI, Baidu) sont
  fermées : en catégorie ``general`` les sources gratuites répondent seules
  (SearXNG, AnySearch, Keenable public, LangSearch), et dans les autres
  catégories le fournisseur à quota n'est sollicité que s'il apporte ce que le
  reste n'apporte pas (vue verticale, localisation, SearXNG muet ou faible).

Aucun réseau : les fournisseurs sont simulés.
"""

from __future__ import annotations

import unittest
from unittest import mock

from brained_search import orchestrator as bs_orch
from brained_search.categories import WebQuery
from brained_search.config import PROFILES, BrainedSearchConfig, normalize_quota_mode
from brained_search.models import SearchOptions, SearchRequest, Trace
from brained_search.providers.base import SearchHit


class FakeSearx:
    """SearXNG simulé : rend les hits fournis."""

    name = "searxng"

    def __init__(self, hits=None):
        self.hits = list(hits or [])
        self.calls: list[str] = []

    async def search(self, query, *, max_results=20, **kwargs):
        self.calls.append(query)
        return [
            SearchHit(title=h.title, url=h.url, engine="searxng") for h in self.hits
        ]


class FakeSerp:
    """Fournisseur à quota simulé : note les requêtes reçues.

    ``uule`` imite la localisation du vrai fournisseur
    (``BRAINED_DECODO_UULE``) : sa présence suffit à ouvrir le créneau en mode
    ``frequent``.
    """

    name = "decodo"

    def __init__(self, hits=None, uule=""):
        self.hits = list(hits or [])
        self.uule = uule
        self.calls: list[str] = []

    async def search(self, query, **kwargs):
        self.calls.append(query)
        return [SearchHit(title="S", url=h.url, engine="decodo") for h in self.hits]


class FakeLang:
    name = "langsearch"

    def __init__(self):
        self.calls: list[str] = []

    async def search(self, query, **kwargs):
        self.calls.append(query)
        return [SearchHit(title="L", url="https://lang.example/l", engine="langsearch")]


SERP_HIT = SearchHit(title="S", url="https://serp.example/s")


def _hits(count: int) -> list[SearchHit]:
    return [
        SearchHit(title=f"A{i}", url=f"https://alpha.example/{i}") for i in range(count)
    ]


def _orchestrator(searx_hits, *, quota_mode, uule="", langsearch=True):
    config = BrainedSearchConfig(
        search_provider=FakeSearx(searx_hits),
        decodo_api_key="key",
        decodo_uule=uule,
        langsearch_enabled=langsearch,
        quota_mode=quota_mode,
    )
    orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
    serp = FakeSerp([SERP_HIT], uule=uule)
    lang = FakeLang()
    orchestrator.decodo_provider = lambda options: serp
    orchestrator.langsearch_provider = lambda options: lang
    return orchestrator, serp, lang


def _request(groups):
    return SearchRequest(
        brief="état de l'art du RAG hybride pour un usage interne",
        keyword_sets=[["rag hybride"], ["fusion rrf"]],
        web_queries=[WebQuery(**group) for group in groups],
        sources=["web"],
        options=SearchOptions(deadline_s=60.0),
    )


TWO_GROUPS = [
    {"keywords": ["rag hybride"], "language": "fr"},
    {"keywords": ["fusion rrf"], "language": "en"},
]


async def _run(orchestrator, request):
    settings = bs_orch.effective_settings(
        request, PROFILES["fast"], orchestrator.config
    )
    with mock.patch.object(bs_orch, "scrape_urls", _scrape):
        return await orchestrator._run_grouped_web(
            request, settings, Trace(), lambda: 60.0
        )


async def _scrape(urls, **kwargs):
    return (
        [{"url": u, "title": "t", "text": "passage", "date": None} for u in urls],
        [],
    )


class NormalisationTests(unittest.TestCase):
    """Un réglage mal saisi ne doit pas changer le comportement en silence."""

    def test_default_is_light(self):
        self.assertEqual(BrainedSearchConfig().quota_mode, "light")

    def test_labels_and_typos_fall_back_to_a_known_mode(self):
        self.assertEqual(normalize_quota_mode("light"), "light")
        self.assertEqual(normalize_quota_mode("légère"), "light")
        self.assertEqual(normalize_quota_mode("frequent"), "frequent")
        self.assertEqual(normalize_quota_mode("Fréquente"), "frequent")
        self.assertEqual(normalize_quota_mode("freq"), "frequent")
        # une valeur inconnue ou vide ne devient pas « frequent » par accident
        self.assertEqual(normalize_quota_mode(""), "light")
        self.assertEqual(normalize_quota_mode(None), "light")
        self.assertEqual(normalize_quota_mode("economie"), "light")


class LightModeTests(unittest.IsolatedAsyncioTestCase):
    """Mode par défaut : le plan ``general`` s'exécute tel qu'il est écrit."""

    async def test_the_first_group_asks_the_provider_with_a_quota(self):
        orchestrator, serp, lang = _orchestrator(_hits(6), quota_mode="light")
        request = _request(TWO_GROUPS)

        await _run(orchestrator, request)

        # le premier ensemble seulement paie, dans sa langue
        self.assertEqual(serp.calls, ["rag hybride"])
        # LangSearch sert le dernier ensemble (il n'a pas de quota)
        self.assertEqual(lang.calls, ["fusion rrf"])

    async def test_the_request_option_overrides_the_environment(self):
        orchestrator, serp, _lang = _orchestrator(_hits(6), quota_mode="frequent")
        request = _request(TWO_GROUPS)
        request.options.quota_mode = "light"

        await _run(orchestrator, request)

        self.assertEqual(serp.calls, ["rag hybride"])

    async def test_the_trace_names_the_providers_of_the_plan(self):
        orchestrator, _serp, _lang = _orchestrator(_hits(6), quota_mode="light")
        request = _request([TWO_GROUPS[0]])
        settings = bs_orch.effective_settings(
            request, PROFILES["fast"], orchestrator.config
        )
        trace = Trace()

        with mock.patch.object(bs_orch, "scrape_urls", _scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 60.0)

        # un seul ensemble : il est aussi le dernier, donc LangSearch s'ajoute
        self.assertEqual(trace.providers, ["searxng", "decodo", "langsearch"])
        self.assertTrue(
            trace.queries[0].endswith(
                "searxng(15) engines=brave,duckduckgo; decodo(15); langsearch(10)]"
            )
        )

    async def test_a_failing_quota_call_is_named_without_landing_the_wave(self):
        orchestrator, _serp, _lang = _orchestrator(_hits(6), quota_mode="light")

        class Broken:
            name = "decodo"

            async def search(self, query, **kwargs):
                raise RuntimeError("SERP HTTP 401: Customer not found")

        orchestrator.decodo_provider = lambda options: Broken()
        # aucun relais (ni ReefAPI ni Keenable) : la panne est nommée
        orchestrator.reefapi_provider = lambda options: None
        orchestrator.keenable_provider = lambda options: None
        request = _request(TWO_GROUPS)

        _passages, errors = await _run(orchestrator, request)

        self.assertTrue(any("[decodo]" in e.target for e in errors))
        self.assertTrue(any("401" in e.error for e in errors))


class FrequentModeTests(unittest.IsolatedAsyncioTestCase):
    """Mode « utilisation fréquente » : rien de facturé n'est appelé."""

    async def test_frequent_closes_the_metered_sources(self):
        orchestrator, serp, lang = _orchestrator(_hits(6), quota_mode="frequent")
        request = _request(TWO_GROUPS)

        await _run(orchestrator, request)

        # le SERP du plan (Decodo) n'est pas appelé du tout
        self.assertEqual(serp.calls, [])
        # le dernier ensemble reste servi par LangSearch
        self.assertEqual(lang.calls, ["fusion rrf"])

    async def test_a_vertical_view_opens_the_quota_in_the_wave(self):
        orchestrator, serp, _lang = _orchestrator(_hits(6), quota_mode="frequent")
        request = _request(
            [{"keywords": ["greve"], "language": "fr", "category": "news"}]
        )

        await _run(orchestrator, request)

        # SearXNG a pourtant rendu six URL : seul un SERP sait rendre la vue
        self.assertEqual(serp.calls, ["greve"])

    async def test_a_general_group_in_a_mixed_search_opens_the_quota(self):
        """Hors plan (catégories mixtes), la localisation ouvre encore le créneau."""
        orchestrator, serp, _lang = _orchestrator(
            _hits(6), quota_mode="frequent", uule="Paris,IDF,France"
        )
        request = _request(
            [
                {"keywords": ["rag hybride"], "language": "fr"},
                {"keywords": ["greve"], "language": "fr", "category": "news"},
            ]
        )

        await _run(orchestrator, request)

        # le plan ne s'applique pas (les catégories diffèrent) : la règle de
        # localisation décide, et le créneau ne sert qu'un ensemble
        self.assertEqual(serp.calls, ["rag hybride"])

    def test_the_relevance_rules_are_pure(self):
        """Les deux règles du mode ``frequent``, sans réseau ni recherche."""
        orchestrator = bs_orch.UnifiedSearchOrchestrator(BrainedSearchConfig())
        # vue verticale : toute catégorie applicative autre que ``general``
        self.assertTrue(orchestrator.quota_is_relevant("news"))
        # localisation : seulement si le SERP en porte une
        self.assertTrue(orchestrator.quota_is_relevant("general", located=True))
        self.assertFalse(orchestrator.quota_is_relevant("general", located=False))
        # SearXNG muet ou faible : moins de cinq URL uniques
        self.assertTrue(bs_orch.UnifiedSearchOrchestrator.quota_opens_after_gap([]))
        self.assertTrue(
            bs_orch.UnifiedSearchOrchestrator.quota_opens_after_gap(_hits(4))
        )
        self.assertFalse(
            bs_orch.UnifiedSearchOrchestrator.quota_opens_after_gap(
                _hits(bs_orch.QUOTA_WEAK_SEARXNG_URLS)
            )
        )


class UngroupedWebTests(unittest.IsolatedAsyncioTestCase):
    """Le chemin sans groupes suit le même réglage."""

    def _request(self, queries):
        return SearchRequest(
            brief="Compare two search APIs for a report on paid SERPs",
            keyword_sets=[queries],
            web_queries=[{"keywords": [q]} for q in queries],
            sources=["web"],
            profile="fast",
        )

    async def _run(self, orchestrator, request):
        settings = bs_orch.effective_settings(
            request, PROFILES["fast"], orchestrator.config
        )
        with mock.patch.object(bs_orch, "scrape_urls", _scrape):
            return await orchestrator._run_web(request, settings, Trace(), lambda: 60.0)

    async def test_light_asks_the_quota_for_every_query(self):
        orchestrator, serp, _lang = _orchestrator(_hits(6), quota_mode="light")
        request = self._request(["rag hybride", "fusion rrf"])

        await self._run(orchestrator, request)

        self.assertEqual(serp.calls, ["rag hybride", "fusion rrf"])

    async def test_frequent_asks_once_when_searxng_is_empty(self):
        orchestrator, serp, _lang = _orchestrator([], quota_mode="frequent")
        request = self._request(["rag hybride", "fusion rrf"])

        await self._run(orchestrator, request)

        self.assertEqual(serp.calls, ["rag hybride"])

    async def test_frequent_skips_the_quota_when_searxng_answers(self):
        orchestrator, serp, _lang = _orchestrator(_hits(6), quota_mode="frequent")
        request = self._request(["rag hybride", "fusion rrf"])

        await self._run(orchestrator, request)

        self.assertEqual(serp.calls, [])
