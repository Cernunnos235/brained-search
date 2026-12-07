"""Tests du plan de la catégorie ``general`` (``categories.general_specs``).

Le contrat, tel que les trois outils Web l'appliquent :

- ensemble 1 : SearXNG (Brave **et** DuckDuckGo, une seule requête) + le SERP à
  quota (Decodo → Google), 15 résultats chacun ;
- ensemble 2 : AnySearch, 12 résultats ;
- ensemble 3 (``deep``) : Keenable + AnySearch, 17 résultats chacun ;
- dernier ensemble : Baidu (12) si l'ensemble est chinois, LangSearch (10)
  sinon — quel que soit son rang ;
- ``medium`` (taille de sel_LLM) relève chaque plafond de moitié.

Aucun réseau : les fournisseurs sont simulés, ou seule la table est lue.
"""

from __future__ import annotations

import unittest
from unittest import mock

from brained_search import orchestrator as bs_orch
from brained_search.categories import (
    GENERAL_SLOTS,
    WebQuery,
    general_specs,
    slot_count,
)
from brained_search.config import PROFILES, BrainedSearchConfig
from brained_search.models import SearchOptions, SearchRequest, Trace
from brained_search.providers.base import SearchHit


class PlanTableTests(unittest.TestCase):
    """La table elle-même, sans exécution."""

    def test_the_four_groups_of_deep(self):
        names = [
            [spec["provider"] for spec in general_specs(index, 3)] for index in range(4)
        ]
        self.assertEqual(
            names,
            [
                ["searxng", "decodo"],
                ["anysearch"],
                ["keenable", "anysearch"],
                ["langsearch"],
            ],
        )

    def test_a_chinese_last_group_goes_to_baidu(self):
        specs = general_specs(1, 1, language="zh-Hans", chinese=True)
        self.assertEqual(
            [(spec["provider"], spec["count"]) for spec in specs],
            [("anysearch", 12), ("baidu", 12)],
        )

    def test_the_last_group_is_the_last_one_even_in_a_short_search(self):
        # deux ensembles : le second est aussi le dernier
        self.assertEqual(
            [spec["provider"] for spec in general_specs(1, 1)],
            ["anysearch", "langsearch"],
        )
        # un seul ensemble : les deux créneaux du premier, plus le dernier
        self.assertEqual(
            [spec["provider"] for spec in general_specs(0, 0)],
            ["searxng", "decodo", "langsearch"],
        )

    def test_searxng_asks_brave_and_duckduckgo_in_one_call(self):
        first = general_specs(0, 3)[0]
        self.assertEqual(first["engines"], ["brave", "duckduckgo"])
        self.assertEqual(first["count"], 15)

    def test_medium_raises_every_cap_by_half(self):
        little = [
            tuple((spec["provider"], spec["count"]) for spec in general_specs(i, 3))
            for i in range(4)
        ]
        medium = [
            tuple(
                (spec["provider"], spec["count"])
                for spec in general_specs(i, 3, factor=1.5)
            )
            for i in range(4)
        ]
        self.assertEqual(
            little,
            [
                (("searxng", 15), ("decodo", 15)),
                (("anysearch", 12),),
                (("keenable", 17), ("anysearch", 17)),
                (("langsearch", 10),),
            ],
        )
        self.assertEqual(
            medium,
            [
                (("searxng", 23), ("decodo", 23)),
                (("anysearch", 18),),
                (("keenable", 26), ("anysearch", 26)),
                (("langsearch", 15),),
            ],
        )

    def test_slot_count_rounds_half_up(self):
        self.assertEqual(slot_count(15), 15)
        self.assertEqual(slot_count(15, 1.5), 23)
        self.assertEqual(slot_count(17, 1.5), 26)
        self.assertEqual(slot_count(1, 0.1), 1)

    def test_the_plan_is_the_documented_one(self):
        #: une ligne par ensemble, dans l'ordre
        self.assertEqual(len(GENERAL_SLOTS), 3)


SERP_HIT = SearchHit(title="S", url="https://serp.example/s")


class _Searx:
    name = "searxng"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return [SearchHit(title="A", url="https://alpha.example/a", query=query)]


class _Serp:
    name = "decodo"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return [SERP_HIT]


class _Any:
    name = "anysearch"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return []


class _Keen:
    name = "keenable"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return []


class _Lang:
    name = "langsearch"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return []


def _orchestrator(*, anysearch=True):
    config = BrainedSearchConfig(search_provider=_Searx(), decodo_api_key="key")
    orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
    serp, any_, keen, lang = _Serp(), _Any(), _Keen(), _Lang()
    orchestrator.decodo_provider = lambda options: serp
    orchestrator.anysearch_provider = lambda options: any_ if anysearch else None
    orchestrator.keenable_provider = lambda options: keen
    orchestrator.langsearch_provider = lambda options: lang
    return orchestrator, serp, any_, keen, lang


def _request(groups, **options):
    return SearchRequest(
        brief="un brief de recherche suffisamment long pour le test",
        keyword_sets=[[group["keywords"][0]] for group in groups],
        web_queries=[WebQuery(**group) for group in groups],
        sources=["web"],
        profile="extended",
        options=SearchOptions(deadline_s=60.0, **options),
    )


async def _scrape(urls, **kwargs):
    return [], []


FOUR = [
    {"keywords": ["rag hybride"], "language": "fr"},
    {"keywords": ["vector store"], "language": "en"},
    {"keywords": ["indexation"], "language": "fr"},
    {"keywords": ["greve"], "language": "fr", "category": "general"},
]


class PlanWiringTests(unittest.IsolatedAsyncioTestCase):
    """Le plan est vraiment exécuté, avec ses plafonds, jusqu'au dernier ensemble."""

    async def _run(self, orchestrator, request):
        settings = bs_orch.effective_settings(
            request, PROFILES["extended"], orchestrator.config
        )
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 60.0)
        return trace

    async def test_each_group_asks_its_own_sources_and_nothing_else(self):
        orchestrator, serp, any_, keen, lang = _orchestrator()
        await self._run(orchestrator, _request(FOUR))

        # aucun fournisseur hors plan n'est sollicité, et le dernier ensemble
        # ne repart pas chez AnySearch
        self.assertEqual([c["query"] for c in serp.calls], ["rag hybride"])
        self.assertEqual(
            [c["query"] for c in any_.calls], ["vector store", "indexation"]
        )
        self.assertEqual([c["query"] for c in keen.calls], ["indexation"])
        self.assertEqual([c["query"] for c in lang.calls], ["greve"])
        self.assertEqual(serp.calls[0]["max_results"], 15)
        self.assertEqual(any_.calls[0]["max_results"], 12)
        self.assertEqual(any_.calls[1]["max_results"], 17)
        self.assertEqual(keen.calls[0]["max_results"], 17)
        self.assertEqual(lang.calls[0]["max_results"], 10)

    async def test_medium_raises_the_plafonds(self):
        orchestrator, serp, any_, _keen, lang = _orchestrator()
        await self._run(orchestrator, _request(FOUR, llm2_size="medium"))

        self.assertEqual(serp.calls[0]["max_results"], 23)
        self.assertEqual(any_.calls[0]["max_results"], 18)
        self.assertEqual(lang.calls[0]["max_results"], 15)

    async def test_the_chinese_last_group_goes_to_baidu(self):
        orchestrator, _serp, _any, _keen, lang = _orchestrator()
        baidu = _Any()
        orchestrator.brightdata_provider = lambda options: baidu
        groups = [
            {"keywords": ["rag hybride"], "language": "fr"},
            {"keywords": ["向量库"], "language": "zh-Hans"},
        ]
        await self._run(orchestrator, _request(groups))

        # le dernier ensemble est chinois : il part chez Baidu, pas chez LangSearch
        self.assertEqual([c["query"] for c in baidu.calls], ["向量库"])
        self.assertEqual(lang.calls, [])

    async def test_a_group_without_its_source_falls_back_to_searxng(self):
        orchestrator, _serp, _any, _keen, _lang = _orchestrator(anysearch=False)
        orchestrator.langsearch_provider = lambda options: None
        await self._run(orchestrator, _request(FOUR))

        # l'ensemble 2 n'a plus personne : SearXNG reprend ses moteurs généraux
        # plutôt que de rendre un ensemble muet
        self.assertEqual(len(orchestrator.base_web_provider().calls), 3)

    async def test_the_trace_names_the_sources_of_each_group(self):
        orchestrator, _serp, _any, _keen, _lang = _orchestrator()
        trace = await self._run(orchestrator, _request(FOUR))

        self.assertEqual(
            trace.providers,
            ["searxng", "decodo", "anysearch", "keenable", "langsearch"],
        )
        self.assertTrue(
            trace.queries[0].endswith(
                "searxng(15) engines=brave,duckduckgo; decodo(15)]"
            )
        )
        self.assertTrue(trace.queries[1].endswith("anysearch(12)]"))
        self.assertTrue(trace.queries[2].endswith("keenable(17); anysearch(17)]"))
        self.assertTrue(trace.queries[3].endswith("langsearch(10)]"))


if __name__ == "__main__":
    unittest.main()
