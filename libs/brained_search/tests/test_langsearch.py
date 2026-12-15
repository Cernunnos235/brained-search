"""Tests du second fournisseur Web (LangSearch) et de sa mise en parallèle.

Couverture :
- le corps de requête respecte le contrat de l'API (``count`` borné 1–50,
  fraîcheur traduite, domaines, mode texte) ;
- la réponse est normalisée comme celle de SearXNG (URL, extrait, date) ;
- les erreurs sont classées : 400/401 non rejoués, 429/5xx rejoués, code
  d'enveloppe non nul traité comme une erreur ;
- le cache évite un second appel identique ;
- l'orchestrateur interroge SearXNG **et** LangSearch en parallèle, additionne
  les résultats et les envoie à sel_LLM en **un seul** appel ;
- un fournisseur en échec n'annule pas les résultats de l'autre.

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
from brained_search.models import SearchOptions, SearchRequest  # noqa: E402
from brained_search.providers.base import SearchHit  # noqa: E402
from brained_search.providers.langsearch import (  # noqa: E402
    DEFAULT_LANGSEARCH_URL,
    MAX_COUNT,
    LangSearchProvider,
    freshness_param,
)


def _envelope(pages, *, code=0, msg=None) -> dict:
    return {
        "code": code,
        "msg": msg,
        "log_id": "log-1",
        "data": {"webPages": {"value": pages}},
        "usage": {"input_tokens": 12, "output_tokens": 34},
    }


class LangSearchContractTests(unittest.TestCase):
    """Le corps envoyé à l'API et la fraîcheur demandée."""

    def setUp(self):
        self.provider = LangSearchProvider("test-key")

    def test_default_payload_asks_for_snippets(self):
        payload = self.provider.build_payload("rag hybride", max_results=20)
        self.assertEqual(
            payload,
            {"query": "rag hybride", "count": 20, "contents": {"text": False}},
        )

    def test_count_is_clamped_to_the_api_limit(self):
        self.assertEqual(self.provider.build_payload("q", max_results=0)["count"], 10)
        self.assertEqual(
            self.provider.build_payload("q", max_results=80)["count"], MAX_COUNT
        )

    def test_request_freshness_is_translated(self):
        payload = self.provider.build_payload("q", max_results=5, freshness="week")
        self.assertEqual(payload["freshness"], "oneWeek")

    def test_preset_freshness_is_forwarded_and_no_limit_omitted(self):
        self.assertEqual(
            self.provider.build_payload("q", freshness="oneMonth")["freshness"],
            "oneMonth",
        )
        # "noLimit" est le défaut de l'API : inutile de l'envoyer
        self.assertNotIn(
            "freshness", self.provider.build_payload("q", freshness="noLimit")
        )

    def test_domain_filters_are_forwarded_only_when_set(self):
        payload = self.provider.build_payload(
            "q", include_domains=["langsearch.com"], exclude_domains=["reddit.com"]
        )
        self.assertEqual(payload["includeDomains"], ["langsearch.com"])
        self.assertEqual(payload["excludeDomains"], ["reddit.com"])
        self.assertNotIn("includeDomains", self.provider.build_payload("q"))

    def test_text_mode_sends_the_character_limit(self):
        provider = LangSearchProvider("test-key", text_max_chars=3000)
        payload = provider.build_payload("q")
        self.assertEqual(payload["contents"], {"text": {"maxCharacters": 3000}})

    def test_freshness_helper(self):
        self.assertEqual(freshness_param("day"), "oneDay")
        self.assertEqual(freshness_param("oneYear"), "oneYear")
        self.assertIsNone(freshness_param("noLimit"))
        self.assertIsNone(freshness_param(""))
        self.assertIsNone(freshness_param(None))
        self.assertIsNone(freshness_param("nonsense"))


class LangSearchProviderTests(unittest.IsolatedAsyncioTestCase):
    def _provider(self, handler, **kwargs):
        """Fournisseur branché sur un transport simulé (aucun réseau)."""
        kwargs.setdefault("max_retries", 0)
        provider = LangSearchProvider(
            "test-key",
            cache=TTLCache(ttl_s=60, prefix=f"test-langsearch-{id(handler)}"),
            **kwargs,
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider._client = lambda: client  # type: ignore[method-assign]
        return provider

    async def test_response_is_normalized_like_searxng(self):
        requests: list[dict] = []

        def handler(request: httpx.Request):
            requests.append(
                {
                    "url": str(request.url),
                    "auth": request.headers.get("authorization"),
                    "body": httpx.Response(200, content=request.content).json(),
                }
            )
            return httpx.Response(
                200,
                json=_envelope(
                    [
                        {
                            "name": "Hybrid RAG",
                            "url": "https://alpha.example/a?utm_source=x",
                            "snippet": "  un   extrait  ",
                            "datePublished": "2025-02-03",
                        },
                        {
                            "name": "Texte complet",
                            "url": "https://beta.example/b",
                            "text": "corps de page",
                        },
                        # doublon et URL sans hôte : écartés
                        {"name": "bis", "url": "https://alpha.example/a"},
                        {"name": "pub", "url": "http:///go/v1/redirect"},
                    ]
                ),
            )

        provider = self._provider(handler)
        hits = await provider.search("rag hybride", max_results=10)

        self.assertEqual(requests[0]["url"], DEFAULT_LANGSEARCH_URL)
        self.assertEqual(requests[0]["auth"], "Bearer test-key")
        self.assertEqual(requests[0]["body"]["query"], "rag hybride")
        self.assertEqual(
            [h.url for h in hits],
            [
                "https://alpha.example/a",
                "https://beta.example/b",
            ],
        )
        self.assertEqual(hits[0].title, "Hybrid RAG")
        self.assertEqual(hits[0].snippet, "un extrait")
        self.assertEqual(hits[0].published, "2025-02-03")
        self.assertEqual(hits[0].engine, "langsearch")
        self.assertEqual(hits[1].snippet, "corps de page")
        self.assertIsNone(hits[1].published)

    async def test_empty_body_is_not_an_error(self):
        provider = self._provider(lambda request: httpx.Response(200, json={"code": 0}))
        self.assertEqual(await provider.search("rien"), [])

    async def test_error_code_in_the_envelope_raises(self):
        provider = self._provider(
            lambda request: httpx.Response(
                200, json=_envelope([], code=1001, msg="quota épuisé")
            )
        )
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("q")
        self.assertIn("1001", str(ctx.exception))
        self.assertIn("quota épuisé", str(ctx.exception))

    async def test_auth_error_is_not_retried(self):
        calls: list[int] = []

        def handler(request):
            calls.append(1)
            return httpx.Response(401, json={"message": "invalid key"})

        provider = self._provider(handler, max_retries=2)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("q")
        self.assertEqual(len(calls), 1)
        self.assertIn("401", str(ctx.exception))
        self.assertIn("invalid key", str(ctx.exception))

    async def test_rate_limit_is_retried(self):
        calls: list[int] = []

        def handler(request):
            calls.append(1)
            if len(calls) == 1:
                return httpx.Response(429, json={"message": "too many requests"})
            return httpx.Response(
                200,
                json=_envelope(
                    [{"name": "A", "url": "https://a.example/1", "snippet": "x"}]
                ),
            )

        provider = self._provider(handler, max_retries=1)
        hits = await provider.search("q")
        self.assertEqual(len(calls), 2)
        self.assertEqual([h.url for h in hits], ["https://a.example/1"])

    async def test_identical_search_is_served_from_cache(self):
        calls: list[int] = []

        def handler(request):
            calls.append(1)
            return httpx.Response(
                200,
                json=_envelope(
                    [{"name": "A", "url": "https://a.example/1", "snippet": "x"}]
                ),
            )

        provider = self._provider(handler)
        await provider.search("q", max_results=10)
        await provider.search("q", max_results=10)
        self.assertEqual(len(calls), 1)
        # use_cache=False doit repartir à l'API
        await provider.search("q", max_results=10, use_cache=False)
        self.assertEqual(len(calls), 2)

    async def test_missing_key_is_reported(self):
        provider = LangSearchProvider("")
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("q")
        self.assertIn("LANGSEARCH_API_KEY", str(ctx.exception))


def _request(**options) -> SearchRequest:
    return SearchRequest(
        brief="état de l'art du RAG hybride pour un usage interne",
        # Deux ensembles : le premier part chez Bright Data (SERP), le second
        # chez LangSearch — les deux API facturées ne doublent jamais une requête.
        keyword_sets=[["RAG hybride"], ["fusion RRF"]],
        sources=["web"],
        options=SearchOptions(**options),
    )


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
        self.calls: list[str] = []

    async def search(self, query, *, max_results=20, **kwargs):
        self.calls.append(query)
        return list(self.hits)


def _langsearch_class(hits, *, error: Exception | None = None):
    """Classe de remplacement de LangSearchProvider, avec fuite d'état."""
    instances: list = []

    class _Lang:
        name = "langsearch"
        instances: list

        def __init__(self, api_key, base_url, timeout_s, **kwargs):
            self.api_key = api_key
            self.base_url = base_url
            self.timeout_s = timeout_s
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
                    engine="langsearch",
                    query=query,
                )
                for h in hits
            ]

    _Lang.instances = instances
    return _Lang


class ParallelWebSearchTests(unittest.IsolatedAsyncioTestCase):
    """LangSearch tourne en parallèle de SearXNG et alimente le même sel_LLM."""

    BASE_HITS = [
        SearchHit(
            title="A",
            url="https://alpha.example/a",
            snippet="rag hybride",
            engine="bing",
        ),
        SearchHit(
            title="B",
            url="https://beta.example/b",
            snippet="fusion rrf",
            engine="google",
        ),
    ]
    LANG_HITS = [
        SearchHit(title="C", url="https://gamma.example/c", snippet="rag hybride"),
        SearchHit(title="D", url="https://delta.example/d", snippet="rrf"),
    ]

    def _orchestrator(self, lang_class, *, llm2=None, provider=None):
        config = bs_config.BrainedSearchConfig(
            search_provider=provider or _BaseProvider(self.BASE_HITS),
            llm1=lambda p: '{"answer": "ok"}',
            llm2=llm2,
            langsearch_enabled=True,
            # la clé vient de l'environnement dans l'application : ici explicite
            langsearch_api_key="test-key",
        )
        return bs_orch.UnifiedSearchOrchestrator(config)

    async def test_both_providers_are_queried_and_results_added(self):
        lang_class = _langsearch_class(self.LANG_HITS)
        with mock.patch.object(bs_orch, "LangSearchProvider", lang_class):
            orchestrator = self._orchestrator(lang_class)
            request = _request(max_urls=4, use_llm2=False, query_variants=0)
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(result.trace.providers, ["searxng", "langsearch"])
        self.assertEqual(len(lang_class.instances), 1)
        lang = lang_class.instances[0]
        self.assertEqual(lang.api_key, "test-key")
        self.assertEqual(len(lang.calls), 1)
        # les URL des deux fournisseurs sont candidates
        selected = set(result.trace.urls_selected)
        self.assertTrue(
            {"https://alpha.example/a", "https://beta.example/b"} <= selected
        )
        self.assertTrue(
            {"https://gamma.example/c", "https://delta.example/d"} <= selected
        )

    async def test_llm2_receives_the_union_in_one_call(self):
        prompts: list[str] = []

        def llm2(prompt: str) -> str:
            prompts.append(prompt)
            return "pas du json"  # repli par règles : seule la présence compte

        lang_class = _langsearch_class(self.LANG_HITS)
        with mock.patch.object(bs_orch, "LangSearchProvider", lang_class):
            orchestrator = self._orchestrator(lang_class, llm2=llm2)
            request = _request(max_urls=4, use_llm2=True, query_variants=0)
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(len(prompts), 1, "une seule présélection sel_LLM")
        # le vivier est rendu « domaine/chemin » (sans schéma) : le modèle répond
        # par des numéros, l'URL complète ne sert qu'à ré-apparier le choix
        self.assertIn("alpha.example/a", prompts[0])
        self.assertIn("gamma.example/c", prompts[0])
        self.assertEqual(result.trace.providers, ["searxng", "langsearch"])

    async def test_langsearch_failure_keeps_searxng_results(self):
        lang_class = _langsearch_class(self.LANG_HITS, error=RuntimeError("HTTP 429"))
        with mock.patch.object(bs_orch, "LangSearchProvider", lang_class):
            orchestrator = self._orchestrator(lang_class)
            request = _request(max_urls=4, use_llm2=False, query_variants=0)
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertTrue(result.passages)
        errors = [e for e in result.partial_errors if e.stage == "web_search"]
        self.assertEqual(len(errors), 1)
        self.assertIn("[langsearch]", errors[0].target)
        self.assertIn("429", errors[0].error)
        self.assertIn("https://alpha.example/a", result.trace.urls_selected)

    async def test_without_api_key_searxng_is_queried_alone(self):
        lang_class = _langsearch_class(self.LANG_HITS)
        config = bs_config.BrainedSearchConfig(
            search_provider=_BaseProvider(self.BASE_HITS),
            llm1=lambda p: '{"answer": "ok"}',
            langsearch_enabled=True,
            langsearch_api_key="",
        )
        with mock.patch.dict(os.environ, {"LANGSEARCH_API_KEY": ""}), mock.patch.object(
            bs_orch, "LangSearchProvider", lang_class
        ):
            orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
            request = _request(max_urls=2, use_llm2=False, query_variants=0)
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(lang_class.instances, [])
        self.assertEqual(result.trace.providers, ["searxng"])

    async def test_option_can_disable_langsearch(self):
        lang_class = _langsearch_class(self.LANG_HITS)
        with mock.patch.object(bs_orch, "LangSearchProvider", lang_class):
            orchestrator = self._orchestrator(lang_class)
            request = _request(
                max_urls=2, use_llm2=False, query_variants=0, langsearch_enabled=False
            )
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(lang_class.instances, [])
        self.assertEqual(result.trace.providers, ["searxng"])

    def test_request_options_reach_the_langsearch_call(self):
        """Fraîcheur, domaines et nombre de résultats viennent des options."""

        async def run():
            lang_class = _langsearch_class(self.LANG_HITS)
            with mock.patch.object(bs_orch, "LangSearchProvider", lang_class):
                orchestrator = self._orchestrator(lang_class)
                request = _request(
                    max_urls=2,
                    use_llm2=False,
                    query_variants=0,
                    freshness="month",
                    include_domains=["langsearch.com"],
                    exclude_domains=["reddit.com"],
                    langsearch_count=7,
                    langsearch_freshness="oneWeek",
                    langsearch_text_max_chars=1500,
                )
                with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                    await orchestrator.research(request)
            return lang_class.instances[0]

        lang = self._run_async(run())
        query, kwargs = lang.calls[0]
        self.assertEqual(kwargs["max_results"], 7)
        self.assertEqual(kwargs["freshness"], "oneWeek")
        self.assertEqual(kwargs["include_domains"], ["langsearch.com"])
        self.assertEqual(kwargs["exclude_domains"], ["reddit.com"])
        # le mode texte est un réglage du fournisseur, pas de l'appel
        self.assertEqual(lang.kwargs["text_max_chars"], 1500)

    @staticmethod
    def _run_async(coro):
        import asyncio

        return asyncio.run(coro)


if __name__ == "__main__":
    unittest.main()


class EndToEndPipelineTests(unittest.IsolatedAsyncioTestCase):
    """Chaîne complète : options GUI → requête HTTP → union → présélection."""

    async def test_langsearch_results_join_the_pipeline(self):
        import json

        sent: list[dict] = []

        def handler(request: httpx.Request):
            sent.append(json.loads(request.content))
            return httpx.Response(
                200,
                json=_envelope(
                    [
                        {
                            "name": "LangSearch hit",
                            "url": "https://langsearch.example/page",
                            "snippet": "rag hybride",
                            "datePublished": "2025-04-05",
                        }
                    ]
                ),
            )

        class _InjectedProvider(LangSearchProvider):
            """Vrai fournisseur, client HTTP simulé (aucun réseau)."""

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
                self._client = lambda: client  # type: ignore[method-assign]

        prompts: list[str] = []

        def llm2(prompt: str) -> str:
            prompts.append(prompt)
            return "{}"

        base = _BaseProvider(ParallelWebSearchTests.BASE_HITS)
        config = bs_config.BrainedSearchConfig(
            search_provider=base,
            llm1=lambda p: '{"answer": "ok"}',
            llm2=llm2,
            langsearch_enabled=True,
            langsearch_api_key="test-key",
            langsearch_count=12,
            # "noLimit" est le défaut de l'API : il ne doit pas être envoyé
            langsearch_freshness="noLimit",
        )
        with mock.patch.object(bs_orch, "LangSearchProvider", _InjectedProvider):
            orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
            request = _request(max_urls=4, use_llm2=True, query_variants=0)
            with mock.patch.object(bs_orch, "scrape_urls", _fake_scrape):
                result = await orchestrator.research(request)

        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["count"], 12)
        # LangSearch reçoit le **deuxième** ensemble de mots-clés
        self.assertEqual(sent[0]["query"], "fusion RRF")
        self.assertNotIn("freshness", sent[0])
        self.assertIn("https://langsearch.example/page", result.trace.urls_selected)
        self.assertIn("langsearch.example/page", prompts[0])
        self.assertIn("alpha.example/a", prompts[0])
        self.assertEqual(result.trace.providers, ["searxng", "langsearch"])
