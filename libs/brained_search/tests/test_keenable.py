"""Tests de Keenable : contrat, chemin sans clé, erreurs et créneau à quota.

Ce que ces tests fixent :

- **le corps** envoyé à ``POST /v1/search`` : ``query``, ``mode``,
  ``max_results`` (borné à 50), ``exclude_domains`` pour les domaines écartés,
  ``published_after`` pour la fraîcheur, et les ``site:`` des domaines demandés
  (le champ ``site`` de l'API n'accepte qu'un site) ;
- **le chemin public** : sans clé, l'appel part sur ``/search/public`` et nomme
  l'application dans ``X-Keenable-Title`` — c'est ce qui rend l'API gratuite et
  utilisable sans rien configurer ; avec une clé, sur ``/v1/search`` avec
  ``X-API-Key`` ;
- **les réponses** : ``results[]`` normalisés (``snippet``, jamais
  ``description`` qui est déprécié), URL inutilisable écartée, date tronquée au
  jour ;
- **les erreurs** : ``402`` (compte sans crédit) n'est pas rejoué et son message
  ne contient jamais la clé, ``429`` est rejoué une fois ;
- **le créneau à quota** : Keenable prend le créneau quand ni Decodo ni ReefAPI
  n'ont de clé, il passe après eux sinon, il relaie leur panne, et son
  interrupteur le retire entièrement.

Aucun réseau : le transport HTTP est simulé.
"""

from __future__ import annotations

import unittest

import httpx
from brained_search import orchestrator as bs_orch
from brained_search.config import BrainedSearchConfig
from brained_search.models import SearchOptions
from brained_search.providers.keenable import KeenableProvider

KEENABLE_BODY = {
    "query": "rag hybride",
    "mode": "realtime",
    "results": [
        {
            "title": "Hybrid RAG",
            "url": "https://docs.example/hybrid-rag",
            "snippet": "Combine BM25 and dense vectors.",
            "description": "",
            "published_at": "2026-11-02T09:00:00Z",
        },
        {
            "title": "Doublon",
            "url": "https://docs.example/hybrid-rag#section",
            "snippet": "…",
        },
        {"title": "Sans hôte", "url": "http:///go/v1/promo", "snippet": "…"},
    ],
}


def _provider(handler=None, **kwargs) -> KeenableProvider:
    provider = KeenableProvider(max_retries=0, **kwargs)

    def _default(request):
        return httpx.Response(200, json=KEENABLE_BODY)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler or _default))
    provider._client = lambda: client  # type: ignore[method-assign]
    return provider


# --------------------------------------------------------------------- requête
class PayloadTests(unittest.TestCase):
    def setUp(self):
        self.provider = KeenableProvider()

    def test_the_body_carries_the_query_the_mode_and_the_count(self):
        payload = self.provider.build_payload("rag hybride", max_results=12)
        self.assertEqual(payload["query"], "rag hybride")
        self.assertEqual(payload["mode"], "realtime")
        self.assertEqual(payload["max_results"], 12)
        self.assertNotIn("exclude_domains", payload)
        self.assertNotIn("published_after", payload)

    def test_the_count_is_bounded_by_the_api(self):
        self.assertEqual(
            self.provider.build_payload("q", max_results=500)["max_results"], 50
        )
        self.assertEqual(
            self.provider.build_payload("q", max_results=0)["max_results"], 1
        )

    def test_an_unknown_mode_falls_back_on_realtime(self):
        self.assertEqual(KeenableProvider(mode="turbo").mode, "realtime")
        self.assertEqual(KeenableProvider(mode="pro").mode, "pro")

    def test_domains_become_operators_and_exclusions(self):
        payload = self.provider.build_payload(
            "rag",
            max_results=8,
            include_domains=["arxiv.org"],
            exclude_domains=["pinterest.com"],
        )
        self.assertEqual(payload["query"], "rag site:arxiv.org")
        self.assertEqual(payload["exclude_domains"], ["pinterest.com"])

    def test_freshness_becomes_a_publication_date(self):
        payload = self.provider.build_payload("rag", max_results=8, freshness="week")
        self.assertIn("published_after", payload)


# ------------------------------------------------------------ chemin sans clé
class KeylessPathTests(unittest.TestCase):
    def test_without_a_key_the_public_path_names_the_app(self):
        provider = KeenableProvider(title="Brained Search")
        self.assertTrue(provider.endpoint.endswith("/v1/search/public"))
        headers = provider.headers()
        self.assertEqual(headers["X-Keenable-Title"], "Brained Search")
        self.assertNotIn("X-API-Key", headers)

    def test_with_a_key_the_keyed_path_is_used(self):
        provider = KeenableProvider(api_key="keen_x")
        self.assertTrue(provider.endpoint.endswith("/v1/search"))
        self.assertFalse(provider.endpoint.endswith("/public"))
        headers = provider.headers()
        self.assertEqual(headers["X-API-Key"], "keen_x")
        self.assertNotIn("X-Keenable-Title", headers)


# --------------------------------------------------------------------- réponses
class ResponseTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_results_are_normalized_and_deduplicated(self):
        provider = _provider()
        hits = await provider.search("rag hybride", max_results=5, use_cache=False)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].title, "Hybrid RAG")
        self.assertEqual(hits[0].url, "https://docs.example/hybrid-rag")
        self.assertEqual(hits[0].snippet, "Combine BM25 and dense vectors.")
        self.assertEqual(hits[0].published, "2026-11-02")
        self.assertEqual(hits[0].engine, "keenable")

    async def test_a_second_identical_call_does_not_leave(self):
        calls: list[dict] = []

        def handler(request):
            calls.append({"url": str(request.url)})
            return httpx.Response(200, json=KEENABLE_BODY)

        provider = _provider(handler)
        await provider.search("rag hybride", max_results=5)
        await provider.search("rag hybride", max_results=5)
        self.assertEqual(len(calls), 1)

    async def test_a_broken_response_is_a_named_error(self):
        provider = _provider(
            lambda request: httpx.Response(200, text="<html>nope</html>")
        )
        with self.assertRaises(RuntimeError) as caught:
            await provider.search("rag", max_results=5, use_cache=False)
        self.assertIn("réponse illisible", str(caught.exception))


# ---------------------------------------------------------------------- erreurs
class ErrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_402_is_not_retried_and_hides_the_key(self):
        calls: list[str] = []

        def handler(request):
            calls.append(str(request.url))
            return httpx.Response(
                402,
                json={
                    "error": {
                        "code": "insufficient_credits",
                        "message": "no credits for keen_secret",
                    }
                },
            )

        provider = _provider(handler, api_key="keen_secret")
        with self.assertRaises(RuntimeError) as caught:
            await provider.search("rag", max_results=5, use_cache=False)
        self.assertEqual(len(calls), 1, "402 ne se rejoue pas")
        self.assertIn("402", str(caught.exception))
        self.assertNotIn("keen_secret", str(caught.exception))

    async def test_a_429_is_retried_once(self):
        calls: list[str] = []

        def handler(request):
            calls.append(str(request.url))
            if len(calls) == 1:
                return httpx.Response(
                    429, headers={"Retry-After": "0"}, text="slow down"
                )
            return httpx.Response(200, json=KEENABLE_BODY)

        provider = KeenableProvider(max_retries=1)
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider._client = lambda: client  # type: ignore[method-assign]
        hits = await provider.search("rag", max_results=5, use_cache=False)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(hits), 1)


# ----------------------------------------------------------------- créneau quota
class QuotaSlotTests(unittest.TestCase):
    def _orchestrator(self, **kwargs) -> bs_orch.UnifiedSearchOrchestrator:
        return bs_orch.UnifiedSearchOrchestrator(BrainedSearchConfig(**kwargs))

    def test_keenable_takes_the_slot_when_no_one_else_has_a_key(self):
        orchestrator = self._orchestrator(
            decodo_api_key="", reefapi_api_key="", keenable_enabled=True
        )
        name, provider = orchestrator.paid_web_provider(SearchOptions())
        self.assertEqual(name, "keenable")
        self.assertIsInstance(provider, KeenableProvider)
        # sans clé, c'est le chemin public (gratuit) qui sert le créneau
        self.assertFalse(provider.api_key)

    def test_a_configured_decodo_keeps_the_slot_and_keenable_relays(self):
        orchestrator = self._orchestrator(
            decodo_api_key="dec-key", keenable_enabled=True
        )
        self.assertEqual(
            [name for name, _ in orchestrator.paid_web_providers(SearchOptions())],
            ["decodo", "keenable"],
        )

    def test_the_switch_removes_it_from_the_chain(self):
        orchestrator = self._orchestrator(
            decodo_api_key="", reefapi_api_key="", keenable_enabled=False
        )
        self.assertEqual(orchestrator.paid_web_providers(SearchOptions()), [])
        self.assertEqual(orchestrator.paid_web_provider(SearchOptions()), ("", None))

    def test_the_api_key_comes_from_the_environment(self):
        orchestrator = self._orchestrator(
            keenable_enabled=True, keenable_api_key="keen_env"
        )
        _name, provider = orchestrator.paid_web_provider(SearchOptions())
        self.assertEqual(provider.api_key, "keen_env")


class _SilentSearx:
    """SearXNG simulé : aucun hit, aucun réseau."""

    name = "searxng"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append(kwargs)
        return []

    async def fetch_engines(self, **kwargs):
        return {}


class _FakeKeenable:
    """Keenable simulé : rend un hit et note les arguments reçus."""

    name = "keenable"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        from brained_search.providers.base import SearchHit

        return [SearchHit(title="keen", url="https://keen.example/a", query=query)]


class _FakeAnySearch:
    """AnySearch simulé : rend un hit et note les arguments reçus."""

    name = "anysearch"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        from brained_search.providers.base import SearchHit

        return [SearchHit(title="any", url="https://any.example/a", query=query)]


class SlotWiringTests(unittest.IsolatedAsyncioTestCase):
    """Le plan ``general`` appelle vraiment Keenable, avec les arguments des SERP."""

    def _setup(self, keen, groups):
        """Orchestrateur sans Decodo ni ReefAPI : Keenable est le SERP du plan."""
        from unittest import mock as _mock

        from brained_search.config import PROFILES
        from brained_search.models import SearchRequest

        config = BrainedSearchConfig(
            search_provider=_SilentSearx(), langsearch_enabled=False
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.decodo_provider = lambda options: None
        orchestrator.reefapi_provider = lambda options: None
        orchestrator.keenable_provider = lambda options: keen
        request = SearchRequest(
            brief="Compare two search APIs for a report on paid SERPs",
            keyword_sets=[[group["keywords"][0]] for group in groups],
            web_queries=groups,
            sources=["web"],
            profile="fast",
            options=SearchOptions(quota_mode="light"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["fast"], config)
        return orchestrator, request, settings, _mock

    async def test_the_first_group_asks_the_configured_serp(self):
        from brained_search.models import Trace

        keen = _FakeKeenable()
        groups = [{"keywords": ["rag hybride"]}, {"keywords": ["vector store"]}]
        orchestrator, request, settings, _mock = self._setup(keen, groups)

        async def no_scrape(urls, **kwargs):
            return [], []

        trace = Trace()
        with _mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        # le plan ne paie qu'un ensemble : Keenable prend le premier, le second
        # reste sur SearXNG (LangSearch est désactivé)
        self.assertEqual([call["query"] for call in keen.calls], ["rag hybride"])
        # les arguments d'un SERP sont acceptés (langue, catégorie, domaines)
        for key in ("lang", "category", "max_results", "use_cache"):
            self.assertIn(key, keen.calls[0])
        self.assertEqual(keen.calls[0]["max_results"], 15)
        self.assertIn("https://keen.example/a", trace.urls_selected)
        self.assertEqual(trace.providers, ["searxng", "keenable"])
        self.assertTrue(
            trace.queries[0].endswith(
                "searxng(15) engines=brave,duckduckgo; keenable(15)]"
            )
        )

    async def test_the_third_group_asks_keenable_and_anysearch(self):
        """Troisième ensemble du plan ``general`` : Keenable **et** AnySearch."""
        from brained_search.models import Trace

        keen = _FakeKeenable()
        anysearch = _FakeAnySearch()
        groups = [
            {"keywords": ["rag hybride"]},
            {"keywords": ["vector store"]},
            {"keywords": ["indexation"]},
        ]
        orchestrator, request, settings, _mock = self._setup(keen, groups)
        orchestrator.anysearch_provider = lambda options: anysearch

        async def no_scrape(urls, **kwargs):
            return [], []

        trace = Trace()
        with _mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        # l'ensemble 2 va à AnySearch seul, l'ensemble 3 à Keenable **et**
        # AnySearch ; Keenable sert aussi le premier ensemble comme SERP du
        # créneau (ni Decodo ni ReefAPI ici)
        self.assertEqual(
            [call["query"] for call in anysearch.calls], ["vector store", "indexation"]
        )
        self.assertEqual(
            [call["query"] for call in keen.calls], ["rag hybride", "indexation"]
        )
        self.assertEqual(anysearch.calls[0]["max_results"], 12)
        self.assertEqual(anysearch.calls[1]["max_results"], 17)
        self.assertEqual([c["max_results"] for c in keen.calls], [15, 17])
        self.assertTrue(trace.queries[2].endswith("keenable(17); anysearch(17)]"))


if __name__ == "__main__":
    unittest.main()
