"""Tests de ReefAPI : contrat, enveloppe, cache et routage.

Trois propriétés sont vérifiées ici :

- **la requête** : ``q`` seul, plus ``count``/``hl``/``gl``/``safe``/
  ``freshness`` chez Bing et ``country``/``safesearch``/``freshness`` chez
  Brave — un moteur ne reçoit jamais le paramètre de l'autre, l'API répondant
  ``INVALID_PARAM`` à un nom inconnu ;
- **le parsing** : ``data.results`` (Bing) et ``data.organic_results`` (Brave)
  sont normalisés, dédupliqués, et une URL non utilisable est écartée ;
  ``NOT_FOUND`` est un résultat vide, pas une panne ; aucun quota n'est suivi
  localement, un cache hit n'émet aucun appel ;
- **le routage** : Bright Data et ReefAPI occupent le **même** créneau (le
  premier ensemble de mots-clés) — Bright Data passe d'abord, ReefAPI prend le
  créneau quand Bright Data n'a ni clé ni zone.

Aucun réseau : le transport HTTP est simulé.
"""

from __future__ import annotations

import unittest
from unittest import mock

import httpx
from brained_search import orchestrator as bs_orch
from brained_search.config import PROFILES, BrainedSearchConfig
from brained_search.models import SearchRequest
from brained_search.providers.reefapi import ReefApiProvider

BING_ENVELOPE = {
    "ok": True,
    "data": {
        "engine": "bing",
        "query": "rag hybride",
        "results": [
            {
                "position": 1,
                "title": "Alpha",
                "url": "https://alpha.example/a",
                "snippet": "rag hybride",
                "date": "2026-03-01",
            },
            {"position": 2, "title": "Doublon", "url": "https://alpha.example/a#s"},
            {"position": 3, "title": "Sans hôte", "url": "http:///go/v1/promo"},
            {"position": 4, "title": "Beta", "url": "https://beta.example/b"},
        ],
    },
    "meta": {"record_count": 4, "charged_credits": 1},
    "error": None,
}

BRAVE_ENVELOPE = {
    "ok": True,
    "data": {
        "organic_results": [
            {"position": 1, "title": "Alpha", "url": "https://alpha.example/a"},
            {"position": 2, "title": "Beta", "url": "https://beta.example/b"},
        ]
    },
    "error": None,
}


def _provider(handler=None, **kwargs):
    """Fournisseur branché sur un transport simulé."""
    provider = ReefApiProvider("test-key", max_retries=0, **kwargs)

    def _default(request):
        return httpx.Response(200, json=BING_ENVELOPE)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler or _default))
    provider._client = lambda: client  # type: ignore[method-assign]
    return provider


# --------------------------------------------------------------------- requête
def test_bing_payload_carries_language_country_and_safe():
    provider = ReefApiProvider("k", engine="bing")
    payload = provider.build_payload(
        "rag hybride",
        lang="fr-CA",
        freshness="month",
        safesearch="1",
        max_results=12,
    )
    assert payload == {
        "q": "rag hybride",
        "count": 12,
        "hl": "fr",
        "gl": "ca",
        "freshness": "month",
        "safe": "moderate",
    }


def test_bing_count_is_clamped_and_year_is_dropped():
    provider = ReefApiProvider("k", engine="bing")
    assert provider.build_payload("q", max_results=999)["count"] == 50
    assert provider.build_payload("q", max_results=0)["count"] == 10
    # Bing ne connaît que day/week/month : « year » ne doit pas partir
    assert "freshness" not in provider.build_payload("q", freshness="year")


def test_brave_payload_has_no_count_and_keeps_year():
    provider = ReefApiProvider("k", engine="brave", country="FR")
    payload = provider.build_payload(
        "rag hybride", lang="de-DE", freshness="year", safesearch="2", max_results=20
    )
    assert payload == {
        "q": "rag hybride",
        "country": "de",
        "freshness": "year",
        "safesearch": "strict",
    }
    assert "count" not in payload


def test_endpoint_follows_the_configured_engine():
    assert ReefApiProvider("k").endpoint == "https://api.reefapi.com/bing/v1/search"
    assert (
        ReefApiProvider(
            "k", engine="brave", base_url="https://api.reefapi.com/"
        ).endpoint
        == "https://api.reefapi.com/brave/v1/search"
    )


# --------------------------------------------------------------------- parsing
def test_envelope_results_are_normalised_and_deduplicated():
    hits = ReefApiProvider.parse_hits(BING_ENVELOPE, "rag hybride")
    assert [h.url for h in hits] == [
        "https://alpha.example/a",
        "https://beta.example/b",
    ]
    assert hits[0].engine == "reefapi"
    assert hits[0].published == "2026-03-01"
    assert hits[0].snippet == "rag hybride"


def test_brave_organic_results_are_read_too():
    hits = ReefApiProvider.parse_hits(BRAVE_ENVELOPE, "rag hybride")
    assert [h.url for h in hits] == [
        "https://alpha.example/a",
        "https://beta.example/b",
    ]


def test_error_envelope_yields_no_hit():
    failed = {"ok": False, "data": None, "error": {"code": "NOT_FOUND"}}
    assert ReefApiProvider.parse_hits(failed, "q") == []
    assert ReefApiProvider.parse_hits({}, "q") == []


# ------------------------------------------------------------------------ cache
class ReefCallTests(unittest.IsolatedAsyncioTestCase):
    """Un appel réel par requête, aucun pour un cache hit, erreurs nommées."""

    async def test_a_cache_hit_does_not_issue_a_second_http_request(self):
        calls: list = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, json=BING_ENVELOPE)

        provider = _provider(handler)

        self.assertEqual(len(await provider.search("rag hybride", lang=["fr"])), 2)
        self.assertEqual(len(calls), 1)

        # même corps de requête : servie par le cache, sans second appel réseau
        self.assertEqual(len(await provider.search("rag hybride", lang=["fr"])), 2)
        self.assertEqual(len(calls), 1)

    async def test_a_failing_call_is_named(self):
        def handler(request):
            raise httpx.ConnectError("réseau coupé", request=request)

        provider = _provider(handler)

        with self.assertRaises(httpx.ConnectError):
            await provider.search("rag hybride")

    async def test_an_error_envelope_is_reported_without_retry(self):
        calls: list = []

        def handler(request):
            calls.append(request)
            return httpx.Response(
                401,
                json={
                    "ok": False,
                    "error": {"code": "AUTH_FAILED", "message": "bad key"},
                },
            )

        provider = _provider(handler)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("rag hybride", use_cache=False)
        self.assertIn("AUTH_FAILED", str(ctx.exception))
        self.assertIn("bad key", str(ctx.exception))
        self.assertEqual(len(calls), 1)

    async def test_not_found_is_an_empty_result_not_a_failure(self):
        def handler(request):
            return httpx.Response(
                404, json={"ok": False, "error": {"code": "NOT_FOUND"}}
            )

        provider = _provider(handler)
        self.assertEqual(await provider.search("inexistant", use_cache=False), [])

    async def test_missing_key_is_reported(self):
        provider = ReefApiProvider("")
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("q")
        self.assertIn("BRAINED_REEFAPI_API_KEY", str(ctx.exception))


# --------------------------------------------------------------------- routage
class _SilentSearx:
    """SearXNG qui ne rend rien : laisse le champ libre aux fournisseurs payants."""

    name = "searxng"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append(query)
        return []


class _FakePaid:
    """Fournisseur payant factice qui note son nom dans les hits."""

    def __init__(self, name):
        self.name = name
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append(kwargs)
        from brained_search.providers.base import SearchHit

        return [
            SearchHit(
                title=self.name, url=f"https://{self.name}.example/a", query=query
            )
        ]


class PaidSlotTests(unittest.IsolatedAsyncioTestCase):
    async def test_decodo_wins_and_reefapi_is_unused(self):
        config = BrainedSearchConfig(
            search_provider=_SilentSearx(),
            langsearch_enabled=False,
            decodo_api_key="serp-key",
            reefapi_api_key="reef-key",
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        serp = _FakePaid("decodo")
        reef = _FakePaid("reefapi")
        orchestrator.decodo_provider = lambda options: serp
        orchestrator.reefapi_provider = lambda options: reef

        name, provider = orchestrator.paid_web_provider(
            config
            and SearchRequest(
                brief="Compare two search APIs for a report on paid SERPs",
                keyword_sets=[["rag hybride"]],
            ).options
        )
        self.assertEqual(name, "decodo")
        self.assertIs(provider, serp)

    async def test_reefapi_takes_the_slot_when_decodo_is_not_configured(self):
        config = BrainedSearchConfig(
            search_provider=_SilentSearx(),
            langsearch_enabled=False,
            decodo_api_key="",  # sans clé, Decodo ne part pas
            reefapi_api_key="reef-key",
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        reef = _FakePaid("reefapi")
        orchestrator.reefapi_provider = lambda options: reef

        request = SearchRequest(
            brief="Compare two search APIs for a report on paid SERPs",
            keyword_sets=[["rag hybride"]],
            sources=["web"],
        )
        name, provider = orchestrator.paid_web_provider(request.options)
        self.assertEqual(name, "reefapi")
        self.assertIs(provider, reef)

    async def test_the_first_group_routes_to_the_chosen_paid_provider(self):
        config = BrainedSearchConfig(
            search_provider=_SilentSearx(),
            langsearch_enabled=False,
            reefapi_api_key="reef-key",
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        reef = _FakePaid("reefapi")
        orchestrator.reefapi_provider = lambda options: reef
        request = SearchRequest(
            brief="Compare two search APIs for a report on paid SERPs",
            keyword_sets=[["rag hybride"], ["rrf fusion"]],
            web_queries=[
                {"keywords": ["rag hybride"]},
                {"keywords": ["rrf fusion"]},
            ],
            sources=["web"],
            profile="fast",
        )
        settings = bs_orch.effective_settings(request, PROFILES["fast"], config)
        from brained_search.models import Trace

        async def no_scrape(urls, **kwargs):
            return [], []

        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        # Le plan ``general`` ne paie qu'un ensemble : le second n'a pas de
        # fournisseur payant (LangSearch est désactivé) et reste sur SearXNG.
        self.assertEqual(len(reef.calls), 1)
        # l'URL du fournisseur payant entre bien dans la sélection
        self.assertIn("https://reefapi.example/a", trace.urls_selected)
        self.assertEqual(trace.providers, ["searxng", "reefapi"])


# ------------------------------------------- relais et dernier recours (§4.23)
class _BrokenPaid:
    """API facturée en panne : elle lève avant tout appel HTTP facturé."""

    def __init__(self, name, error="SERP HTTP 401: Customer not found"):
        self.name = name
        self.error = error
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append(kwargs)
        raise RuntimeError(self.error)


class _FakeLangSearch:
    """LangSearch factice : rend un hit unique, ou rien, et note ses appels."""

    name = "langsearch"

    def __init__(self, hits: bool = True):
        self.hits = hits
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        if not self.hits:
            return []
        from brained_search.providers.base import SearchHit

        return [
            SearchHit(title="langsearch", url="https://lang.example/a", query=query)
        ]


class PaidRelayTests(unittest.IsolatedAsyncioTestCase):
    """Le créneau payant ne tombe pas muet quand sa première API est en panne."""

    def _request(self):
        return SearchRequest(
            brief="Compare two search APIs for a report on paid SERPs",
            keyword_sets=[["rag hybride"]],
            web_queries=[{"keywords": ["rag hybride"]}],
            sources=["web"],
            profile="fast",
        )

    def _orchestrator(self, langsearch=None, with_reef=True):
        config = BrainedSearchConfig(
            search_provider=_SilentSearx(),
            langsearch_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.decodo_provider = lambda options: _BrokenPaid("decodo")
        orchestrator.reefapi_provider = (
            (lambda options: _FakePaid("reefapi"))
            if with_reef
            else (lambda options: None)
        )
        if langsearch is not None:
            orchestrator.langsearch_provider = lambda options: langsearch
        return orchestrator

    async def test_a_broken_paid_api_is_relayed_to_the_next_one(self):
        orchestrator = self._orchestrator()
        request = self._request()
        settings = bs_orch.effective_settings(
            request, PROFILES["fast"], orchestrator.config
        )
        from brained_search.models import Trace

        async def no_scrape(urls, **kwargs):
            return [], []

        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            _passages, errors = await orchestrator._run_grouped_web(
                request, settings, trace, lambda: 100
            )
        # l'URL du relais est celle qui est retenue
        self.assertIn("https://reefapi.example/a", trace.urls_selected)
        # la trace nomme les deux API, la panne est nommée avec son relais
        self.assertEqual(trace.providers, ["searxng", "decodo", "reefapi"])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].target, "rag hybride [decodo]")
        self.assertIn("relais reefapi", errors[0].error)
        # la ligne de requête nomme l'API qui a répondu, pas celle qui a échoué,
        # avec le plafond que le plan lui demande
        self.assertTrue(
            trace.queries[0].endswith(
                "searxng(15) engines=brave,duckduckgo; reefapi(15)]"
            )
        )

    async def test_a_working_paid_api_is_never_relayed(self):
        orchestrator = self._orchestrator()
        serp = _FakePaid("decodo")
        reef = _FakePaid("reefapi")
        orchestrator.decodo_provider = lambda options: serp
        orchestrator.reefapi_provider = lambda options: reef
        request = self._request()
        settings = bs_orch.effective_settings(
            request, PROFILES["fast"], orchestrator.config
        )
        from brained_search.models import Trace

        async def no_scrape(urls, **kwargs):
            return [], []

        with mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            await orchestrator._run_grouped_web(request, settings, Trace(), lambda: 100)
        self.assertEqual(len(serp.calls), 1)
        self.assertEqual(reef.calls, [])

    async def test_relay_failure_is_named_and_left_empty(self):
        orchestrator = self._orchestrator(with_reef=False)
        request = self._request()
        settings = bs_orch.effective_settings(
            request, PROFILES["fast"], orchestrator.config
        )
        from brained_search.models import Trace

        async def no_scrape(urls, **kwargs):
            return [], []

        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            passages, errors = await orchestrator._run_grouped_web(
                request, settings, trace, lambda: 100
            )
        self.assertEqual(passages, [])
        # pas de relais configuré : la panne d'origine est rapportée telle quelle
        self.assertEqual(
            [error.error for error in errors], ["SERP HTTP 401: Customer not found"]
        )
        self.assertEqual(errors[0].target, "rag hybride [decodo]")

    async def test_the_last_group_asks_langsearch(self):
        lang = _FakeLangSearch()
        orchestrator = self._orchestrator(langsearch=lang, with_reef=False)
        request = self._request()
        settings = bs_orch.effective_settings(
            request, PROFILES["fast"], orchestrator.config
        )
        from brained_search.models import Trace

        async def no_scrape(urls, **kwargs):
            return [], []

        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        self.assertEqual(len(lang.calls), 1)
        # le dernier ensemble du plan reçoit LangSearch (10 résultats)
        self.assertEqual(lang.calls[0]["max_results"], 10)
        self.assertEqual(trace.providers, ["searxng", "decodo", "langsearch"])
        self.assertIn("https://lang.example/a", trace.urls_selected)
        self.assertTrue(trace.queries[0].endswith("langsearch(10)]"))

    async def test_langsearch_is_not_a_rescue_when_searxng_answers(self):
        class _AnsweringSearx(_SilentSearx):
            async def search(self, query, **kwargs):
                self.calls.append(query)
                from brained_search.providers.base import SearchHit

                return [
                    SearchHit(title="searx", url="https://searx.example/a", query=query)
                ]

        lang = _FakeLangSearch()
        orchestrator = self._orchestrator(langsearch=lang, with_reef=False)
        orchestrator.config.search_provider = _AnsweringSearx()
        request = self._request()
        settings = bs_orch.effective_settings(
            request, PROFILES["fast"], orchestrator.config
        )
        from brained_search.models import Trace

        async def no_scrape(urls, **kwargs):
            return [], []

        with mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            await orchestrator._run_grouped_web(request, settings, Trace(), lambda: 100)
        # le plan l'appelle pour le dernier ensemble, sans qu'il soit un secours
        self.assertEqual(len(lang.calls), 1)

    async def test_langsearch_is_the_last_resort_outside_the_general_plan(self):
        """Hors catégorie ``general``, LangSearch reste le filet du vide total.

        Le plan ``general`` le sollicite d'office : ce test garde la couverture
        de ``_langsearch_last_resort``, qui répond quand **rien** n'a rendu
        d'URL (SearXNG muet, API facturée en panne).
        """
        lang = _FakeLangSearch()
        orchestrator = self._orchestrator(langsearch=lang, with_reef=False)
        request = self._request()
        request.web_queries = [
            request.web_queries[0].model_copy(update={"category": "medical"})
        ]
        settings = bs_orch.effective_settings(
            request, PROFILES["fast"], orchestrator.config
        )
        from brained_search.models import Trace

        async def no_scrape(urls, **kwargs):
            return [], []

        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        self.assertEqual(len(lang.calls), 1)
        self.assertIn("web last resort: rag hybride [langsearch]", trace.queries)

    async def test_the_ungrouped_path_relays_too(self):
        orchestrator = self._orchestrator()
        request = SearchRequest(
            brief="Compare two search APIs for a report on paid SERPs",
            keyword_sets=[["rag hybride"]],
            sources=["web"],
            profile="fast",
        )
        settings = bs_orch.effective_settings(
            request, PROFILES["fast"], orchestrator.config
        )
        from brained_search.models import Trace

        async def no_scrape(urls, **kwargs):
            return [], []

        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", no_scrape):
            await orchestrator._run_web(request, settings, trace, lambda: 100)
        self.assertIn("reefapi", trace.providers)
        self.assertIn("https://reefapi.example/a", trace.urls_selected)
