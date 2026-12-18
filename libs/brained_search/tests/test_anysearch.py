"""Tests du fournisseur Web AnySearch (17 domaines, quota gratuit illimité).

Couverture :
- le corps de requête respecte le contrat de ``POST /v1/search`` : ``query``,
  ``max_results`` borné 1–10, ``tag`` (le domaine), ``language``, ``zone``
  (``cn`` pour un ensemble chinois, ``intl`` sinon) ;
- la réponse est normalisée comme celle des autres fournisseurs, ``content``
  servant d'extrait seulement quand ``snippet`` manque ;
- une enveloppe ``code`` non nulle est une erreur, et un ``tag`` refusé
  (paramètres obligatoires) est **rejoué une fois sans tag** au lieu de rendre
  l'ensemble muet ;
- un ``402`` ne fuit jamais le corps de la réponse (il peut contenir des
  identifiants) ;
- la table catégorie → domaine couvre les 20 catégories, ne cite que des tags
  connus, et laisse la recherche générale là où aucun index vertical ne répond
  à des mots-clés ;
- ``dispatch`` demande AnySearch pour **tous** les ensembles, avec le domaine de
  chacun, et la trace ne le nomme que s'il est réellement interrogé.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import json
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
    ANYSEARCH_CATEGORY_TAGS,
    ANYSEARCH_DOMAINS,
    ANYSEARCH_PROVIDER,
    ANYSEARCH_TAGS,
    SEARCH_CATEGORIES,
    CategorySourceRegistry,
    WebQuery,
    anysearch_params,
    anysearch_tag,
    anysearch_tag_for_searxng,
)
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.models import SearchRequest, Trace  # noqa: E402
from brained_search.providers.anysearch import (  # noqa: E402
    MAX_RESULTS,
    AnySearchProvider,
    wants_chinese_zone,
)
from brained_search.providers.base import SearchHit, SearchProvider  # noqa: E402


def _envelope(results, *, code=0, message="success", error_code=None) -> dict:
    body = {
        "code": code,
        "message": message,
        "request_id": "req-1",
        "data": {
            "results": results,
            "metadata": {"total_results": len(results), "search_time_ms": 42},
        },
    }
    if error_code:
        body["error_code"] = error_code
    return body


def _result(url="https://example.com/a", **kwargs) -> dict:
    item = {"title": "Example", "url": url, "snippet": "A short summary."}
    item.update(kwargs)
    return item


class AnySearchContractTests(unittest.TestCase):
    """Le corps envoyé à l'API et la zone demandée."""

    def setUp(self):
        self.provider = AnySearchProvider("test-key")

    def test_max_results_is_bounded_by_the_api(self):
        """``max_results`` va de 1 à 10 : au-delà, l'API répond 400."""
        payload = self.provider.build_payload("q", max_results=50)
        self.assertEqual(payload["max_results"], MAX_RESULTS)
        self.assertEqual(
            self.provider.build_payload("q", max_results=0)["max_results"], 10
        )
        self.assertEqual(
            self.provider.build_payload("q", max_results=-3)["max_results"], 1
        )

    def test_tag_language_and_zone_follow_the_group(self):
        payload = self.provider.build_payload(
            "graphene membranes", tag="academic.paper", lang=["fr-CA"], max_results=8
        )
        self.assertEqual(payload["tag"], "academic.paper")
        self.assertEqual(payload["language"], "fr-CA")
        self.assertEqual(payload["zone"], "intl")
        self.assertEqual(payload["max_results"], 8)

    def test_a_free_text_group_is_a_general_search(self):
        """Sans tag, la recherche est générale : l'API route par intention."""
        payload = self.provider.build_payload("any topic", max_results=5)
        self.assertNotIn("tag", payload)
        self.assertEqual(payload["query"], "any topic")

    def test_the_mandatory_parameters_ride_with_the_tag(self):
        """``params`` n'est envoyé qu'avec un tag, et seulement s'il est rempli."""
        payload = self.provider.build_payload(
            "log4j", tag="cybersecurity.threat_intel", params={"target": "log4j"}
        )
        self.assertEqual(payload["tag"], "cybersecurity.threat_intel")
        self.assertEqual(payload["params"], {"target": "log4j"})
        # un paramètre vide ou sans tag n'est pas envoyé
        self.assertNotIn(
            "params",
            self.provider.build_payload("q", tag="code.qa", params={"target": "  "}),
        )
        self.assertNotIn(
            "params", self.provider.build_payload("q", params={"target": "log4j"})
        )

    def test_a_chinese_group_asks_the_chinese_index(self):
        self.assertTrue(wants_chinese_zone(["zh-Hans"], "量子计算"))
        self.assertTrue(wants_chinese_zone([], "量子计算"))
        self.assertFalse(wants_chinese_zone(["en"], "quantum computing"))
        payload = self.provider.build_payload("量子计算", lang=["zh"], tag="academic.paper")
        self.assertEqual(payload["zone"], "cn")

    def test_the_configured_zone_wins(self):
        forced = AnySearchProvider("k", zone="cn")
        self.assertEqual(forced.build_payload("quantum", lang=["en"])["zone"], "cn")

    def test_an_invalid_language_code_is_dropped(self):
        payload = self.provider.build_payload("q", lang=["fr FR; drop"])
        self.assertNotIn("language", payload)


class AnySearchParsingTests(unittest.TestCase):
    def test_results_are_normalized_and_deduplicated(self):
        hits = AnySearchProvider.parse_hits(
            _envelope(
                [
                    _result("https://example.com/a?utm_source=x"),
                    _result("https://example.com/a"),
                    _result("https://example.com/b", snippet=""),
                ]
            ),
            "query",
        )
        self.assertEqual(
            [h.url for h in hits], ["https://example.com/a", "https://example.com/b"]
        )
        self.assertEqual(hits[0].engine, "anysearch")
        self.assertEqual(hits[0].snippet, "A short summary.")

    def test_content_serves_as_snippet_when_snippet_is_missing(self):
        hits = AnySearchProvider.parse_hits(
            _envelope(
                [{"title": "", "url": "https://example.com/c", "content": "Page text."}]
            ),
            "query",
        )
        self.assertEqual(hits[0].snippet, "Page text.")
        # un titre vide est remplacé par l'URL : jamais un passage sans titre
        self.assertEqual(hits[0].title, "https://example.com/c")

    def test_a_non_zero_code_is_an_error_even_on_http_200(self):
        with self.assertRaises(RuntimeError) as ctx:
            AnySearchProvider.parse_hits(
                _envelope([], code=-1, message="Query is required."), "query"
            )
        self.assertIn("Query is required.", str(ctx.exception))


class _FakePost:
    """Remplace ``AnySearchProvider._post`` et enregistre les corps envoyés."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.payloads: list[dict] = []

    async def __call__(self, payload):
        self.payloads.append(dict(payload))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class AnySearchSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_refused_tag_is_replayed_once_without_it(self):
        """Un tag dont les paramètres manquent rend la recherche générale.

        ``cybersecurity.threat_intel`` exige ``target`` : une table ne peut pas
        le deviner, donc l'ensemble est rejoué sans tag plutôt que muet.
        """
        provider = AnySearchProvider("k", cache=TTLCache(prefix="t"))
        fake = _FakePost(
            _envelope(
                [],
                code=-1,
                message=(
                    "Missing required params for tag "
                    "'cybersecurity.threat_intel': target."
                ),
                error_code="MISSING_REQUIRED_PARAMS",
            ),
            _envelope([_result()]),
        )
        with mock.patch.object(provider, "_post", fake):
            hits = await provider.search(
                "xz backdoor", tag="cybersecurity.threat_intel"
            )
        self.assertEqual(len(hits), 1)
        self.assertEqual(fake.payloads[0]["tag"], "cybersecurity.threat_intel")
        self.assertNotIn("tag", fake.payloads[1])

    async def test_a_silent_vertical_index_falls_back_to_the_general_one(self):
        """Un index vertical muet ne doit pas appauvrir l'ensemble (§4.37)."""
        provider = AnySearchProvider("k", cache=TTLCache(prefix="t"))
        fake = _FakePost(_envelope([]), _envelope([_result()]))
        with mock.patch.object(provider, "_post", fake):
            hits = await provider.search(
                "log4j CVE-2021-44228",
                tag="cybersecurity.threat_intel",
                params={"target": "log4j CVE-2021-44228"},
            )
        self.assertEqual(len(hits), 1)
        self.assertIn("tag", fake.payloads[0])
        self.assertIn("params", fake.payloads[0])
        # le second appel est la recherche générale : ni tag ni params
        self.assertNotIn("tag", fake.payloads[1])
        self.assertNotIn("params", fake.payloads[1])

    async def test_a_quota_error_is_not_replayed_as_a_general_search(self):
        """Un ``402`` est une panne de quota, pas un tag fautif : aucun rejeu."""
        provider = AnySearchProvider("k", cache=TTLCache(prefix="t"))
        fake = _FakePost(
            _envelope(
                [],
                code=-1,
                message="Free quota exhausted. A valid API key is required.",
                error_code="daily_free_quota_exhausted",
            )
        )
        with mock.patch.object(provider, "_post", fake):
            with self.assertRaises(RuntimeError):
                await provider.search("q", tag="academic.paper")
        self.assertEqual(len(fake.payloads), 1)

    async def test_a_transport_error_is_not_replayed_as_a_general_search(self):
        provider = AnySearchProvider("k", cache=TTLCache(prefix="t"))
        fake = _FakePost(RuntimeError("AnySearch HTTP 401: Invalid Authorization"))
        with mock.patch.object(provider, "_post", fake):
            with self.assertRaises(RuntimeError):
                await provider.search("q", tag="academic.paper")
        self.assertEqual(len(fake.payloads), 1)

    async def test_a_cached_query_does_not_emit_a_second_call(self):
        provider = AnySearchProvider("k", cache=TTLCache(prefix="t"))
        fake = _FakePost(_envelope([_result()]))
        with mock.patch.object(provider, "_post", fake):
            first = await provider.search("q", tag="academic.paper")
            second = await provider.search("q", tag="academic.paper")
        self.assertEqual(len(fake.payloads), 1)
        self.assertEqual([h.url for h in first], [h.url for h in second])

    async def test_the_402_body_is_never_leaked(self):
        """Le corps d'un ``402`` peut contenir identifiant et clé : jamais cité."""
        provider = AnySearchProvider("k")
        request = httpx.Request("POST", "https://api.anysearch.com/v1/search")
        response = httpx.Response(
            402,
            request=request,
            json={
                "code": -1,
                "message": "username=dev\npassword=secret\napi_key=as_sk_leaked",
            },
        )
        detail = provider._error_detail(response)
        self.assertIn("402", detail)
        self.assertIn("quota gratuit", detail)
        self.assertNotIn("as_sk_leaked", detail)
        self.assertNotIn("secret", detail)


class AnySearchRoutingTests(unittest.TestCase):
    """La table catégorie → domaine, et ce qu'elle garantit."""

    def test_the_domain_catalogue_has_the_seventeen_domains(self):
        self.assertEqual(len(ANYSEARCH_DOMAINS), 17)
        self.assertEqual(sorted(ANYSEARCH_TAGS), sorted(ANYSEARCH_DOMAINS))

    def test_every_category_has_a_domain_decision(self):
        self.assertEqual(set(ANYSEARCH_CATEGORY_TAGS), set(SEARCH_CATEGORIES))

    def test_every_mapped_tag_is_a_known_capability(self):
        for category, tag in ANYSEARCH_CATEGORY_TAGS.items():
            if not tag:
                continue
            self.assertIn(tag.split(".")[0], ANYSEARCH_DOMAINS, category)
            self.assertIn(tag, ANYSEARCH_TAGS[tag.split(".")[0]], category)

    def test_the_category_decides_the_domain(self):
        self.assertEqual(anysearch_tag("coding"), "code.snippet")
        self.assertEqual(anysearch_tag("academic"), "academic.paper")
        self.assertEqual(anysearch_tag("social_media"), "social_media.social_media")
        # les catégories de l'application qui portent le nom d'un domaine
        self.assertEqual(anysearch_tag("cybersecurity"), "cybersecurity.threat_intel")
        self.assertEqual(anysearch_tag("finance"), "finance.news")
        # aucun index vertical ne répond à des mots-clés : recherche générale
        self.assertEqual(anysearch_tag("general"), "")
        self.assertEqual(anysearch_tag("news"), "")

    def test_a_category_can_fill_a_mandatory_parameter(self):
        """``cybersecurity`` envoie ses mots-clés comme ``target``.

        Les quatre capacités du domaine exigent un identifiant ; ``target`` est
        la seule que la requête peut remplir sans rien inventer.
        """
        self.assertEqual(
            anysearch_params("cybersecurity", "log4j CVE-2021-44228"),
            {"target": "log4j CVE-2021-44228"},
        )
        # ``finance.news`` exige ``type`` : la valeur est fixe, jamais devinée
        self.assertEqual(
            anysearch_params("finance", "AAPL earnings"), {"type": "general"}
        )
        # aucune catégorie n'envoie de paramètre sans capacité qui l'exige
        self.assertEqual(anysearch_params("academic", "graph theory"), {})
        self.assertEqual(
            anysearch_params("academic", "graph theory", {"type": "paper"}),
            {"type": "paper"},
        )

    def test_an_explicit_tag_wins_and_general_disables_it(self):
        self.assertEqual(anysearch_tag("coding", "code.doc"), "code.doc")
        self.assertEqual(anysearch_tag("coding", "general"), "")

    def test_the_environment_overrides_one_category(self):
        with mock.patch.dict(os.environ, {"BRAINED_ANYSEARCH_CODING_TAG": "ip.global"}):
            self.assertEqual(anysearch_tag("coding"), "ip.global")
            # les autres catégories ne bougent pas
            self.assertEqual(anysearch_tag("academic"), "academic.paper")
        with mock.patch.dict(os.environ, {"BRAINED_ANYSEARCH_CODING_TAG": "none"}):
            self.assertEqual(anysearch_tag("coding"), "")

    def test_the_searxng_categories_choose_a_domain_too(self):
        """Chemin sans catégorie applicative (l'onglet) : ``science`` → articles."""
        self.assertEqual(anysearch_tag_for_searxng(["science"]), "academic.paper")
        self.assertEqual(anysearch_tag_for_searxng(["general"]), "")
        self.assertEqual(anysearch_tag_for_searxng(["science"], "code.qa"), "code.qa")


class AnySearchDispatchTests(unittest.TestCase):
    """``dispatch`` demande AnySearch pour **tous** les ensembles."""

    def test_every_keyword_set_asks_anysearch_with_its_own_domain(self):
        registry = CategorySourceRegistry()
        for index in (0, 1, 2):
            specs = registry.dispatch(
                WebQuery(keywords=["q"], category="coding"), index
            )
            names = [spec["provider"] for spec in specs]
            self.assertIn(ANYSEARCH_PROVIDER, names)
            spec = next(s for s in specs if s["provider"] == ANYSEARCH_PROVIDER)
            self.assertEqual(spec["tag"], "code.snippet")

    def test_the_trace_names_the_domain(self):
        registry = CategorySourceRegistry()
        line = registry.trace(WebQuery(keywords=["graph"], category="academic"), 0)
        self.assertIn("anysearch tag=academic.paper", line)

    def test_the_trace_skips_a_provider_that_was_not_queried(self):
        """Sans clé, AnySearch ne part pas : la trace ne doit pas l'annoncer."""
        registry = CategorySourceRegistry()
        line = registry.trace(
            WebQuery(keywords=["graph"], category="academic"),
            0,
            skip=(ANYSEARCH_PROVIDER,),
        )
        self.assertNotIn("anysearch", line)


class _RecordingProvider(SearchProvider):
    name = "anysearch"

    def __init__(self):
        self.calls: list[dict] = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        tag = kwargs.get("tag") or ""
        return [
            SearchHit(
                title=tag or "general",
                url=f"https://example.com/{len(self.calls)}",
                snippet="t",
                engine=self.name,
            )
        ]


class _FakeSearx(SearchProvider):
    name = "searxng"

    async def search(self, query, **kwargs):
        return [
            SearchHit(
                title="searx",
                url="https://searx.example/1",
                snippet="s",
                engine="searxng",
            )
        ]


async def _no_scrape(urls, **kwargs):
    return [
        {"url": u, "title": "Title", "text": "Source passage", "date": None}
        for u in urls
    ], []


class AnySearchOrchestrationTests(unittest.IsolatedAsyncioTestCase):
    """Le fournisseur est interrogé pour chaque ensemble, sans créneau."""

    def _orchestrator(self, provider, **config):
        orchestrator = bs_orch.UnifiedSearchOrchestrator(
            BrainedSearchConfig(
                search_provider=_FakeSearx(), langsearch_enabled=False, **config
            )
        )
        orchestrator.anysearch_provider = lambda options: provider
        orchestrator.decodo_provider = lambda options: None
        return orchestrator

    async def test_every_group_is_asked_with_the_domain_of_its_category(self):
        provider = _RecordingProvider()
        orchestrator = self._orchestrator(provider)
        config = orchestrator.config
        request = SearchRequest(
            brief="Explain quantum error correction for a general audience",
            keyword_sets=[["qubit"], ["surface code"]],
            web_queries=[
                {"keywords": ["qubit"], "category": "academic"},
                {"keywords": ["surface code"], "category": "coding"},
            ],
            sources=["web"],
            profile="fast",
        )
        settings = bs_orch.effective_settings(
            request, bs_config.PROFILES["fast"], config
        )
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        tags = sorted(call["tag"] for call in provider.calls)
        self.assertEqual(tags, ["academic.paper", "code.snippet"])
        self.assertIn("anysearch", trace.providers)
        self.assertTrue(any("anysearch tag=academic.paper" in q for q in trace.queries))

    async def test_a_failing_provider_is_named_and_lost_nothing(self):
        class Broken(_RecordingProvider):
            async def search(self, query, **kwargs):
                raise RuntimeError("AnySearch HTTP 402 : quota gratuit épuisé")

        orchestrator = self._orchestrator(Broken())
        request = SearchRequest(
            brief="Summarise the state of the art on vector databases",
            keyword_sets=[["vector database"]],
            web_queries=[{"keywords": ["vector database"], "category": "coding"}],
            sources=["web"],
            profile="fast",
        )
        settings = bs_orch.effective_settings(
            request, bs_config.PROFILES["fast"], orchestrator.config
        )
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            passages, errors = await orchestrator._run_grouped_web(
                request, settings, Trace(), lambda: 100
            )
        # le fournisseur en panne est nommé, les hits de SearXNG sont conservés
        self.assertTrue(any("[anysearch]" in (e.target or "") for e in errors))
        self.assertTrue(passages)

    async def test_the_cybersecurity_group_asks_the_cybersecurity_domain(self):
        """La catégorie ``cybersecurity`` est servie par son domaine homonyme."""
        provider = _RecordingProvider()
        orchestrator = self._orchestrator(provider)
        request = SearchRequest(
            brief="Trace the exploitation of the xz backdoor",
            keyword_sets=[["xz", "backdoor"]],
            web_queries=[{"keywords": ["xz", "backdoor"], "category": "cybersecurity"}],
            sources=["web"],
            profile="fast",
        )
        settings = bs_orch.effective_settings(
            request, bs_config.PROFILES["fast"], orchestrator.config
        )
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_grouped_web(request, settings, Trace(), lambda: 100)
        self.assertEqual(provider.calls[0]["tag"], "cybersecurity.threat_intel")
        self.assertEqual(provider.calls[0]["params"], {"target": "xz backdoor"})

    async def test_a_finance_group_is_served_by_the_financial_index(self):
        provider = _RecordingProvider()
        orchestrator = self._orchestrator(provider)
        request = SearchRequest(
            brief="What moved the European banks this quarter",
            keyword_sets=[["european banks", "quarterly results"]],
            web_queries=[
                {
                    "keywords": ["european banks", "quarterly results"],
                    "category": "finance",
                }
            ],
            sources=["web"],
            profile="fast",
        )
        settings = bs_orch.effective_settings(
            request, bs_config.PROFILES["fast"], orchestrator.config
        )
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_grouped_web(request, settings, Trace(), lambda: 100)
        self.assertEqual(provider.calls[0]["tag"], "finance.news")
        self.assertEqual(provider.calls[0]["params"], {"type": "general"})

    async def test_the_ungrouped_path_follows_the_searxng_category(self):
        """L'onglet n'a pas de catégorie applicative : ``science`` → articles."""
        provider = _RecordingProvider()
        orchestrator = self._orchestrator(provider)
        request = SearchRequest(
            brief="Summarise recent work on quantum error correction",
            keyword_sets=[["quantum", "error correction"]],
            sources=["web"],
            profile="fast",
        )
        request.options.categories = ["science"]
        settings = bs_orch.effective_settings(
            request, bs_config.PROFILES["fast"], orchestrator.config
        )
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_web(request, settings, Trace(), lambda: 100)
        self.assertTrue(provider.calls)
        self.assertEqual(provider.calls[0]["tag"], "academic.paper")
        self.assertEqual(provider.calls[0]["query"], "quantum error correction")

    def test_without_a_key_the_provider_is_simply_absent(self):
        """Sans clé, aucune requête ne part : l'API ne rend que quelques anonymes."""
        orchestrator = bs_orch.UnifiedSearchOrchestrator(
            BrainedSearchConfig(search_provider=_FakeSearx(), anysearch_api_key="")
        )
        options = bs_config.BrainedSearchConfig()
        self.assertIsNone(
            orchestrator.anysearch_provider(
                SearchRequest(
                    brief="A brief long enough to validate",
                    keyword_sets=[["q"]],
                ).options
            )
        )
        # la clé de la requête ou de l'environnement suffit
        request = SearchRequest(
            brief="A brief long enough to validate",
            keyword_sets=[["q"]],
            options={"anysearch_api_key": "key"},
        )
        self.assertIsNotNone(orchestrator.anysearch_provider(request.options))
        self.assertTrue(options.anysearch_enabled)


class _FakeOrchestrator:
    """Orchestrateur minimal : juste ce que ``create_server`` utilise."""

    def __init__(self, config):
        self.config = config
        self.last_passages: dict = {}

    async def research(self, request):  # pragma: no cover - pas appelé ici
        raise AssertionError("cette surface ne recherche pas")

    async def research_raw(self, request):  # pragma: no cover - pas appelé ici
        raise AssertionError("cette surface ne recherche pas")


class AnySearchMCPSurfaceTests(unittest.IsolatedAsyncioTestCase):
    """La surface MCP dit quel domaine suit quelle catégorie."""

    async def test_settings_describes_the_category_domains(self):
        from brained_search.mcp_server import create_server

        server = create_server(
            _FakeOrchestrator(BrainedSearchConfig(anysearch_api_key="k"))
        )
        result = await server.call_tool("settings", {})
        payload = json.loads(result[0].text)["anysearch"]
        self.assertTrue(payload["configured"])
        self.assertEqual(payload["domains"], 17)
        self.assertEqual(payload["categories"]["academic"], "academic.paper")

    async def test_the_search_tools_accept_a_forced_tag(self):
        from brained_search.mcp_server import create_server

        server = create_server(_FakeOrchestrator(BrainedSearchConfig()))
        tools = {tool.name: tool for tool in await server.list_tools()}
        for name in ("brained_search", "deep_brained_search"):
            properties = tools[name].inputSchema["properties"]
            self.assertIn("anysearch_enabled", properties, name)
            self.assertIn("anysearch_tag", properties, name)
        # ``fast_search`` ne garde que l'intention de recherche : le domaine
        # AnySearch vient de la catégorie du groupe ou du GUI
        fast = tools["fast_search"].inputSchema["properties"]
        self.assertNotIn("anysearch_enabled", fast)
        self.assertNotIn("anysearch_tag", fast)
