"""Tests du canal chinois (SerpApi/Baidu) et du filtrage de pollution (§4.25).

Trois propriétés sont vérifiées ici :

- **la requête** : le moteur ``baidu`` reçoit ``q`` (requête + ``site:`` /
  ``-site:`` de l'appelant + exclusions de la liste noire), ``ct`` (chinois
  simplifié), ``rn`` plafonné et ``gpc`` pour la fraîcheur — la clé ne part
  jamais dans un message ;
- **le filtrage** : la même liste sert aux opérateurs ``-site:`` et au rejet
  après parsing (开发者搜索/kaifa, CSDN, Zhihu, Juejin, 百家号…), plus les
  redirections de Baidu ; un fichier uBlacklist étend la liste de départ ;
- **le routage** : seul l'ensemble **chinois** d'une catégorie technique ou
  scientifique part chez SerpApi, et il ne part ni chez Bright Data ni chez
  ReefAPI — un seul quota consommé par ensemble. Un ensemble chinois d'une
  autre catégorie, ou latin, ne paie rien.

Aucun réseau : le transport HTTP est simulé, comme pour Bright Data/ReefAPI.
"""

from __future__ import annotations

import unittest
from unittest import mock

import httpx
from brained_search import orchestrator as bs_orch
from brained_search.categories import WebQuery, is_baidu_group, is_chinese_group
from brained_search.config import PROFILES, BrainedSearchConfig
from brained_search.models import SearchRequest, Trace
from brained_search.providers.base import SearchHit
from brained_search.providers.blocklist import (
    DomainBlocklist,
    baidu_query,
    normalize_domain,
    parse_ublacklist,
)
from brained_search.providers.serpapi import SerpApiBaiduProvider

BAIDU_BODY = {
    "search_information": {"query_displayed": "量子计算 退相干", "source": "baidu"},
    "organic_results": [
        {
            "position": 1,
            "title": "离子阱量子计算 - 百度百科",
            "link": "https://baike.baidu.com/item/离子阱量子计算",
            "snippet": "离子阱是一种量子比特实现方式。",
        },
        {
            "position": 2,
            "title": "博客园文摘",
            "link": "https://blog.csdn.net/x/article/details/1",
            "snippet": "recopie de la documentation",
        },
        {
            "position": 3,
            "title": "开发者搜索",
            "link": "https://kaifa.baidu.com/searchPage?wd=%E9%87%8F%E5%AD%90",
            "snippet": "agrégateur",
        },
        {
            "position": 4,
            "title": "知乎回答",
            "link": "https://zhuanlan.zhihu.com/p/123456",
            "snippet": "réponse recopiée",
        },
        {
            "position": 5,
            "title": "Redirection Baidu",
            "link": "https://www.baidu.com/link?url=abc123",
            "snippet": "rebond",
        },
        {
            "position": 6,
            "title": "Doublon",
            "link": "https://baike.baidu.com/item/离子阱量子计算#top",
        },
        {
            "position": 7,
            "title": "Documentation officielle",
            "link": "https://help.aliyun.com/zh/mse/user-guide/ai-agent",
            "snippet": "service managé",
        },
    ],
}


def _provider(handler=None, **kwargs) -> SerpApiBaiduProvider:
    """Fournisseur branché sur un transport simulé."""
    provider = SerpApiBaiduProvider("test-key", **{"max_retries": 0, **kwargs})

    def _default(request):
        return httpx.Response(200, json=BAIDU_BODY)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler or _default))
    provider._client = lambda: client  # type: ignore[method-assign]
    return provider


# --------------------------------------------------------------------- requête
def test_params_carry_the_baidu_contract():
    provider = SerpApiBaiduProvider("k")
    params = provider.build_params("量子计算", max_results=10)
    assert params["engine"] == "baidu"
    assert params["ct"] == "2"  # chinois simplifié
    assert params["rn"] == "10"
    assert params["pn"] == "0"
    assert params["output"] == "json"
    assert "api_key" not in params, "la clé part à l'appel, jamais dans le cache"
    assert params["q"].startswith("量子计算")
    # les exclusions de la liste noire sont dans la requête
    assert "-site:kaifa.baidu.com" in params["q"]
    assert "-site:csdn.net" in params["q"]


def test_results_are_clamped_and_freshness_becomes_a_date_window():
    provider = SerpApiBaiduProvider("k")
    assert provider.build_params("q", max_results=999)["rn"] == "50"
    # 0 = valeur absente : le défaut de l'API (10) s'applique, comme chez ReefAPI
    assert provider.build_params("q", max_results=0)["rn"] == "10"
    params = provider.build_params("q", freshness="week")
    start, end = params["gpc"].removeprefix("stf=").split("|")[0].split(",")
    assert int(end) - int(start) == 7 * 86400
    assert params["gpc"].endswith("|stftype=1")
    assert "gpc" not in provider.build_params("q", freshness="any")


def test_caller_domains_become_operators():
    provider = SerpApiBaiduProvider("k", blocklist=DomainBlocklist([]))
    params = provider.build_params(
        "rag", include_domains=["python.org"], exclude_domains=["spam.example"]
    )
    assert params["q"] == "rag site:python.org -site:spam.example"


# --------------------------------------------------------------------- parsing
def test_blocked_hosts_redirects_and_duplicates_are_dropped():
    provider = SerpApiBaiduProvider("k")
    hits, dropped = provider.parse_hits(BAIDU_BODY, "量子计算 退相干")
    assert [h.url for h in hits] == [
        "https://baike.baidu.com/item/离子阱量子计算",
        "https://help.aliyun.com/zh/mse/user-guide/ai-agent",
    ]
    assert dropped == 5  # csdn, kaifa, zhihu, redirection, doublon
    assert hits[0].engine == "baidu"
    assert hits[0].query == "量子计算 退相干"


def test_an_empty_list_blocks_nothing():
    provider = SerpApiBaiduProvider("k", blocklist=DomainBlocklist([]))
    hits, _dropped = provider.parse_hits(BAIDU_BODY, "q")
    assert any("csdn.net" in h.url for h in hits)


def test_a_payload_without_organic_results_is_an_empty_result():
    assert SerpApiBaiduProvider("k").parse_hits({}, "q") == ([], 0)
    assert SerpApiBaiduProvider("k").parse_hits({"organic_results": "x"}, "q") == (
        [],
        0,
    )


# ------------------------------------------------------------------------ cache
class SerpApiCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_cache_hit_does_not_issue_a_second_http_request(self):
        calls: list = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, json=BAIDU_BODY)

        provider = _provider(handler)
        self.assertEqual(len(await provider.search("量子计算")), 2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(await provider.search("量子计算")), 2)
        self.assertEqual(len(calls), 1)

    async def test_the_key_never_appears_in_an_error(self):
        def handler(request):
            return httpx.Response(401, json={"error": "Invalid API key: test-key"})

        provider = _provider(handler)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("量子计算", use_cache=False)
        message = str(ctx.exception)
        self.assertIn("SerpApi 401", message)
        self.assertNotIn("test-key", message)
        self.assertIn("<clé masquée>", message)

    async def test_a_server_error_is_retried_then_named(self):
        calls: list = []

        def handler(request):
            calls.append(request)
            return httpx.Response(500, text="boom")

        provider = _provider(handler, max_retries=1)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("量子计算", use_cache=False)
        self.assertEqual(len(calls), 2)
        self.assertIn("HTTP 500", str(ctx.exception))

    async def test_a_timeout_is_named(self):
        def handler(request):
            raise httpx.ReadTimeout("muet", request=request)

        provider = _provider(handler)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("量子计算", use_cache=False)
        self.assertIn("pas de réponse", str(ctx.exception))
        self.assertIn("ReadTimeout", str(ctx.exception))

    async def test_missing_key_is_reported(self):
        with self.assertRaises(RuntimeError) as ctx:
            await SerpApiBaiduProvider("").search("q", use_cache=False)
        self.assertIn("SERPAPI_API_KEY", str(ctx.exception))


# -------------------------------------------------------------------- liste noire
def test_ublacklist_patterns_are_normalised():
    text = """
    # liste publique
    ! commentaire uBlacklist
    site:csdn.net
    *.zhihu.com
    *://*.juejin.cn/*
    example.com/path
    example.com##.ad
    /regex\\.example/
    www.blog.example
    """
    assert parse_ublacklist(text) == [
        "csdn.net",
        "zhihu.com",
        "juejin.cn",
        "example.com",
        "blog.example",
    ]
    assert normalize_domain("*://*.CSDN.net/*") == "csdn.net"
    assert normalize_domain("site:kaifa.baidu.com") == "kaifa.baidu.com"
    assert normalize_domain("##.ad") == ""


def test_a_ublacklist_file_extends_the_default_list(tmp_path):
    path = tmp_path / "list.txt"
    path.write_text("media.example\nsite:spam.example\n", encoding="utf-8")
    blocklist = DomainBlocklist(["csdn.net"], [str(path)])
    assert blocklist.domains == ["csdn.net", "media.example", "spam.example"]
    assert blocklist.blocks("https://blog.csdn.net/a")
    assert blocklist.blocks("cdn.media.example/b")
    assert not blocklist.blocks("https://notcsdn.net/a")
    assert blocklist.query_suffix() == (
        " -site:csdn.net -site:media.example -site:spam.example"
    )


def test_an_existing_operator_is_not_duplicated_by_the_query():
    blocklist = DomainBlocklist(["csdn.net"])
    assert baidu_query("rag -site:csdn.net", blocklist) == "rag -site:csdn.net"
    assert baidu_query("rag", blocklist) == "rag -site:csdn.net"


def test_chinese_detection_needs_both_category_and_language():
    assert is_chinese_group(
        WebQuery(keywords=["量子计算"], language="en", category="physics")
    )
    assert is_chinese_group(WebQuery(keywords=["q"], language="zh-Hans", category="ai"))
    assert is_baidu_group(
        WebQuery(keywords=["量子计算"], language="zh-Hans", category="ai")
    )
    # catégorie sans intérêt chinois : le canal n'est pas payé
    assert not is_baidu_group(
        WebQuery(keywords=["量子计算"], language="zh", category="news")
    )
    # ensemble latin dans une catégorie technique : rien à demander à Baidu
    assert not is_baidu_group(
        WebQuery(keywords=["rust"], language="en", category="coding")
    )


# --------------------------------------------------- hors routage (§4.26)
class SerpApiIsNotWiredTests(unittest.IsolatedAsyncioTestCase):
    """SerpApi est conservé pour un autre usage : plus aucun canal ne l'appelle."""

    def test_serpapi_is_disabled_by_default(self):
        assert BrainedSearchConfig().serpapi_enabled is False

    async def test_a_chinese_search_never_builds_a_serpapi_provider(self):
        calls: list = []

        def factory(options):
            calls.append(options)
            return _FakeBaidu()

        config = BrainedSearchConfig(
            search_provider=_SilentSearx(),
            langsearch_enabled=False,
            serpapi_api_key="serp-key",
            serpapi_enabled=True,  # même activé, personne ne le demande
            # l'API OpenAlex (4.md §4.35) a son propre fichier de tests
            # (test_openalex.py) : ici on isole le créneau payant, et aucun test
            # ne doit partir sur le réseau
            openalex_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.serpapi_provider = factory
        orchestrator.brightdata_provider = lambda options: _FakeBaidu()
        orchestrator.decodo_provider = lambda options: None
        orchestrator.reefapi_provider = lambda options: None
        request = SearchRequest(
            brief="Comprendre la décohérence des qubits supraconducteurs",
            keyword_sets=[["量子退相干"]],
            web_queries=[
                WebQuery(keywords=["量子退相干"], language="zh-Hans", category="physics")
            ],
            sources=["web"],
            profile="balanced",
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], config)
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        # le canal chinois est Bright Data, et SerpApi n'est même pas construit
        self.assertEqual(calls, [])
        self.assertIn("brightdata", trace.providers)
        self.assertNotIn("serpapi", trace.providers)


class _SilentSearx:
    name = "searxng"

    async def search(self, query, **kwargs):
        return []


class _FakeBaidu:
    name = "brightdata"

    async def search(self, query, **kwargs):
        return [
            SearchHit(title="Baidu", url="https://brightdata.example/a", query=query)
        ]


async def _no_scrape(urls, **kwargs):
    return [], []
