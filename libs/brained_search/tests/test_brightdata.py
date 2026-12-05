"""Tests du canal chinois : Bright Data, moteur Baidu (§4.25, §4.26).

Trois propriétés sont vérifiées ici :

- **la requête** : ``{"zone", "url", "format": "raw"}``, l'URL Baidu portant
  ``wd`` (requête + ``site:`` / ``-site:`` de l'appelant et de la liste noire) ;
- **le parsing du HTML brut** : l'URL réelle est l'attribut **``mu``** du bloc
  (le ``href`` est une redirection ``www.baidu.com/link``), le titre vient du
  ``h3``, et la pollution est écartée — 开发者搜索/kaifa, CSDN, Zhihu, Juejin,
  百家号, plus les doublons et les URL inutilisables ;
- **le routage** : seul l'ensemble **chinois** d'une catégorie technique ou
  scientifique part chez Bright Data, et il ne part ni chez Decodo ni chez
  ReefAPI ; une variante sel_LLM ne le paie jamais, et deux ensembles chinois n'en
  paient qu'un.

Aucun réseau : le transport HTTP est simulé.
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
from brained_search.providers.blocklist import DomainBlocklist
from brained_search.providers.brightdata import BrightDataProvider, baidu_url

#: Extrait de SERP Baidu réel (structure mesurée le 2026-12-04) : deux résultats
#: organiques, une redirection publicitaire sans ``mu``, un panneau latéral.
BAIDU_HTML = """
<!doctype html><html><body>
<div id="content_left">
  <div class="result c-container xpath-log new-pmd" mu="https://baike.baidu.com/item/量子退相干">
    <h3 class="t"><a href="http://www.baidu.com/link?url=5br0m1nQYo06SBDla2NkA">量子退相干 - 百度百科</a></h3>
    <div class="c-abstract">量子退相干是量子系统与环境相互作用导致的相干性丧失。</div>
  </div>
  <div class="result c-container xpath-log new-pmd" mu="https://blog.csdn.net/x/article/details/1">
    <h3 class="t"><a href="http://www.baidu.com/link?url=autre">CSDN 博客</a></h3>
    <div class="c-abstract">recopie de la documentation officielle</div>
  </div>
  <div class="result c-container" mu="https://kaifa.baidu.com/searchPage?wd=量子">
    <h3 class="t"><a href="http://www.baidu.com/link?url=kaifa">开发者搜索</a></h3>
  </div>
  <div class="result c-container" mu="https://zhuanlan.zhihu.com/p/123456">
    <h3 class="t"><a href="http://www.baidu.com/link?url=zhihu">知乎回答</a></h3>
  </div>
  <div class="result c-container" mu="https://juejin.cn/post/7000000">
    <h3 class="t"><a href="http://www.baidu.com/link?url=juejin">稀土掘金</a></h3>
  </div>
  <div class="result c-container" mu="https://baijiahao.baidu.com/s?id=1844416957619485102">
    <h3 class="t"><a href="http://www.baidu.com/link?url=bjh">百家号文章</a></h3>
  </div>
  <div class="result-op cr-content" mu="http://28616.recommend_list.baidu.com">
    <h3 class="t"><a href="http://www.baidu.com/link?url=reco">Créneau de recommandation Baidu</a></h3>
  </div>
  <div class="result-op" mu="https://top.baidu.com/board">
    <h3 class="t"><a href="http://www.baidu.com/link?url=top">Tableau des tendances</a></h3>
  </div>
  <div class="result c-container" mu="https://www.baidu.com/link?url=abc123">
    <h3 class="t"><a href="http://www.baidu.com/link?url=abc123">Rebond</a></h3>
  </div>
  <div class="result c-container" mu="https://baike.baidu.com/item/量子退相干">
    <h3 class="t"><a href="http://www.baidu.com/link?url=doublon">Doublon</a></h3>
  </div>
  <div class="result c-container" mu="https://help.aliyun.com/zh/mse/user-guide/ai-agent">
    <h3 class="t"><a href="http://www.baidu.com/link?url=aliyun">阿里云帮助中心</a></h3>
    <span>微服务引擎 MSE 的 AI 代理文档。</span>
  </div>
  <div class="result-op c-container" mu="http:///go/v1/promo">
    <h3 class="t"><a href="#">Sans hôte</a></h3>
  </div>
  <div class="c-container" id="ad">
    <h3 class="t"><a href="https://ads.example/promo">Annonce sans mu</a></h3>
  </div>
</div>
</body></html>
"""


def _provider(handler=None, **kwargs) -> BrightDataProvider:
    """Fournisseur branché sur un transport simulé."""
    options = {"zone": "serp_api1", "max_retries": 0}
    options.update(kwargs)
    provider = BrightDataProvider("test-key", **options)

    def _default(request):
        return httpx.Response(200, text=BAIDU_HTML)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler or _default))
    provider._client = lambda: client  # type: ignore[method-assign]
    return provider


# --------------------------------------------------------------------- requête
def test_payload_targets_the_baidu_serp_in_raw_html():
    provider = BrightDataProvider("k", "serp_api1")
    payload = provider.build_payload("量子计算 退相干")
    assert payload["zone"] == "serp_api1"
    assert payload["format"] == "raw", "la zone rend du HTML : pas de data_format"
    assert "data_format" not in payload
    assert payload["url"].startswith("https://www.baidu.com/s?wd=")
    assert "ie=utf-8" in payload["url"]
    assert "pn=0" in payload["url"]
    # les exclusions de la liste noire sont dans la requête
    assert "-site%3Akaifa.baidu.com" in payload["url"]
    assert "-site%3Acsdn.net" in payload["url"]


def test_caller_domains_become_operators():
    provider = BrightDataProvider("k", "z", blocklist=DomainBlocklist([]))
    payload = provider.build_payload(
        "rag", include_domains=["python.org"], exclude_domains=["spam.example"]
    )
    from urllib.parse import unquote_plus

    assert unquote_plus(payload["url"]).endswith(
        "wd=rag site:python.org -site:spam.example&ie=utf-8&pn=0"
    )


def test_baidu_url_is_utf8_encoded():
    url = baidu_url("量子 退相干")
    assert url == (
        "https://www.baidu.com/s?wd=%E9%87%8F%E5%AD%90+%E9%80%80%E7%9B%B8%E5%B9%B2"
        "&ie=utf-8&pn=0"
    )


# --------------------------------------------------------------------- parsing
def test_the_real_url_comes_from_the_mu_attribute():
    provider = BrightDataProvider("k", "z")
    hits, dropped = provider.parse_hits(BAIDU_HTML, "量子退相干")
    # le href des liens est une redirection Baidu : seule ``mu`` donne l'URL
    assert [h.url for h in hits] == [
        "https://baike.baidu.com/item/量子退相干",
        "https://help.aliyun.com/zh/mse/user-guide/ai-agent",
    ]
    assert dropped == 10  # csdn, kaifa, zhihu, juejin, 百家号, deux créneaux
    # Baidu (recommandation, tendances), rebond, doublon, sans hôte
    assert hits[0].engine == "baidu"
    assert hits[0].title == "量子退相干 - 百度百科"
    assert "相干性丧失" in hits[0].snippet
    assert hits[0].query == "量子退相干"


def test_a_block_without_abstract_falls_back_to_its_text():
    """Baidu ne publie pas d'extrait pour tous les résultats : le texte du
    bloc, titre retiré, sert de repli (sinon sel_LLM présélectionne à l'aveugle)."""
    provider = BrightDataProvider("k", "z", blocklist=DomainBlocklist([]))
    hits, _dropped = provider.parse_hits(BAIDU_HTML, "q")
    aliyun = [h for h in hits if "aliyun" in h.url][0]
    assert aliyun.snippet == "微服务引擎 MSE 的 AI 代理文档。"
    assert len(aliyun.snippet) <= 300


def test_an_empty_or_broken_page_is_an_empty_result():
    provider = BrightDataProvider("k", "z")
    assert provider.parse_hits("", "q") == ([], 0)
    assert provider.parse_hits("   ", "q") == ([], 0)


# ------------------------------------------------------------------------ cache
class BrightDataCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_cache_hit_does_not_issue_a_second_http_request(self):
        calls: list = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, text=BAIDU_HTML)

        provider = _provider(handler)
        self.assertEqual(len(await provider.search("量子计算")), 2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(await provider.search("量子计算")), 2)
        self.assertEqual(len(calls), 1)

    async def test_a_missing_zone_is_named_before_any_call(self):
        provider = BrightDataProvider("k", "")
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("量子计算", use_cache=False)
        self.assertIn("BRAINED_BRIGHTDATA_ZONE", str(ctx.exception))

    async def test_missing_key_is_reported(self):
        with self.assertRaises(RuntimeError) as ctx:
            await BrightDataProvider("", "z").search("q", use_cache=False)
        self.assertIn("BRAINED_BRIGHTDATA_API_KEY", str(ctx.exception))

    async def test_a_bad_zone_error_names_the_zone_without_the_key(self):
        def handler(request):
            return httpx.Response(401, text="Customer not found")

        provider = _provider(handler)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("量子计算", use_cache=False)
        message = str(ctx.exception)
        self.assertIn("Bright Data HTTP 401", message)
        self.assertIn("serp_api1", message)
        self.assertNotIn("test-key", message)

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


# ---------------------------------------------------------------------- routage
class _SilentSearx:
    """SearXNG qui ne rend rien : laisse le champ libre aux fournisseurs payants."""

    name = "searxng"

    def __init__(self):
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append(query)
        return []


class _FakePaid:
    """Fournisseur factice qui note ses appels et son nom dans ses hits."""

    def __init__(self, name):
        self.name = name
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return [SearchHit(title=self.name, url=f"https://{self.name}.example/a", query=query)]


class _BrokenPaid:
    def __init__(self, name, error="Bright Data HTTP 401 (zone serp_api1): Customer not found"):
        self.name = name
        self.error = error
        self.calls: list = []

    async def search(self, query, **kwargs):
        self.calls.append(query)
        raise RuntimeError(self.error)


async def _no_scrape(urls, **kwargs):
    return [], []


class BaiduChannelTests(unittest.IsolatedAsyncioTestCase):
    """Un seul quota par ensemble : Baidu prend le sien, le SERP garde le sien."""

    def _orchestrator(self, baidu=None):
        config = BrainedSearchConfig(
            search_provider=_SilentSearx(),
            langsearch_enabled=False,
            decodo_api_key="decodo-key",
            # l'API OpenAlex (4.md §4.35) a son propre fichier de tests
            # (test_openalex.py) : ici on isole le créneau payant, et aucun test
            # ne doit partir sur le réseau
            openalex_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.decodo = _FakePaid("decodo")
        orchestrator.decodo_provider = lambda options: orchestrator.decodo
        orchestrator.reefapi_provider = lambda options: None
        orchestrator.brightdata_provider = lambda options: baidu
        return orchestrator

    def _request(self, *queries, profile="balanced"):
        return SearchRequest(
            brief="Trouver des documents techniques sur les qubits",
            keyword_sets=[group.keywords for group in queries],
            web_queries=list(queries),
            sources=["web"],
            profile=profile,
        )

    async def test_the_chinese_group_goes_to_baidu_and_the_latin_one_to_decodo(self):
        baidu = _FakePaid("brightdata")
        orchestrator = self._orchestrator(baidu)
        request = self._request(
            WebQuery(keywords=["ion trap qubit"], language="en", category="physics"),
            WebQuery(keywords=["离子阱量子比特"], language="zh-Hans", category="physics"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            _passages, errors = await orchestrator._run_grouped_web(
                request, settings, trace, lambda: 100
            )
        self.assertEqual(len(baidu.calls), 1)
        self.assertIn("离子阱量子比特", baidu.calls[0]["query"])
        # un seul appel payant par ensemble : Decodo ne voit que le latin
        self.assertEqual(len(orchestrator.decodo.calls), 1)
        self.assertIn("ion trap qubit", orchestrator.decodo.calls[0]["query"])
        self.assertEqual(errors, [])
        self.assertEqual(trace.providers, ["searxng", "decodo", "brightdata"])
        self.assertIn("https://brightdata.example/a", trace.urls_selected)

    async def test_a_chinese_group_outside_baidu_categories_pays_nothing(self):
        baidu = _FakePaid("brightdata")
        orchestrator = self._orchestrator(baidu)
        request = self._request(
            WebQuery(keywords=["量子计算"], language="zh-Hans", category="news"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        self.assertEqual(baidu.calls, [])
        self.assertNotIn("brightdata", trace.providers)

    async def test_brightdata_is_not_configured_no_quota_is_spent(self):
        orchestrator = self._orchestrator(None)
        request = self._request(
            WebQuery(keywords=["离子阱量子比特"], language="zh-Hans", category="physics"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        self.assertNotIn("brightdata", trace.providers)

    async def test_a_baidu_failure_is_named_without_relay(self):
        orchestrator = self._orchestrator(_BrokenPaid("brightdata"))
        request = self._request(
            WebQuery(keywords=["离子阱量子比特"], language="zh-Hans", category="physics"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            _passages, errors = await orchestrator._run_grouped_web(
                request, settings, trace, lambda: 100
            )
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].target, "离子阱量子比特 [brightdata]")
        self.assertIn("Customer not found", errors[0].error)
        # aucun relais facturé sur un autre compte pour une requête chinoise
        self.assertEqual(orchestrator.decodo.calls, [])

    async def test_baidu_is_never_called_twice_for_two_chinese_groups(self):
        baidu = _FakePaid("brightdata")
        orchestrator = self._orchestrator(baidu)
        request = self._request(
            WebQuery(keywords=["离子阱量子比特"], language="zh-Hans", category="physics"),
            WebQuery(keywords=["超导量子比特"], language="zh-Hans", category="physics"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_grouped_web(request, settings, Trace(), lambda: 100)
        self.assertEqual(len(baidu.calls), 1)

    async def test_the_trace_line_names_the_provider_that_answered(self):
        orchestrator = self._orchestrator(_FakePaid("brightdata"))
        request = self._request(
            WebQuery(keywords=["离子阱量子比特"], language="zh-Hans", category="physics"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_grouped_web(request, settings, trace, lambda: 100)
        # la ligne de trace ne doit pas annoncer un SERP qui n'a pas répondu
        self.assertTrue(trace.queries[0].endswith("; brightdata]"), trace.queries[0])

    async def test_a_llm2_variant_never_pays_the_chinese_channel(self):
        baidu = _FakePaid("brightdata")
        orchestrator = self._orchestrator(baidu)
        orchestrator.resolve_llm2 = lambda *args, **kwargs: (
            lambda prompt, **kw: '{"variants": ["qubit decoherence review"]}'
        )
        request = self._request(
            WebQuery(keywords=["离子阱量子比特"], language="zh-Hans", category="physics"),
            profile="extended",
        )
        settings = bs_orch.effective_settings(request, PROFILES["extended"], orchestrator.config)
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_grouped_web(request, settings, Trace(), lambda: 100)
        # un seul appel Baidu : l'ensemble, jamais ses variantes
        self.assertEqual(len(baidu.calls), 1)


class KeywordSetPathTests(unittest.IsolatedAsyncioTestCase):
    """Chemin sans groupes (onglet) : la langue demandée décide."""

    def _orchestrator(self, baidu=None):
        config = BrainedSearchConfig(
            search_provider=_SilentSearx(),
            langsearch_enabled=False,
            # l'API OpenAlex (4.md §4.35) a son propre fichier de tests
            # (test_openalex.py) : ici on isole le créneau payant, et aucun test
            # ne doit partir sur le réseau
            openalex_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.decodo = _FakePaid("decodo")
        orchestrator.decodo_provider = lambda options: None
        orchestrator.reefapi_provider = lambda options: None
        orchestrator.brightdata_provider = lambda options: baidu
        return orchestrator

    async def test_a_chinese_language_asks_baidu_once(self):
        baidu = _FakePaid("brightdata")
        orchestrator = self._orchestrator(baidu)
        request = SearchRequest(
            brief="Trouver des documents techniques sur les qubits",
            keyword_sets=[["量子计算", "退相干"], ["ion trap qubit"]],
            sources=["web"],
            options={"lang": ["zh-Hans", "en"]},
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_web(request, settings, trace, lambda: 100)
        self.assertEqual(len(baidu.calls), 1)
        self.assertIn("brightdata", trace.providers)

    async def test_a_latin_search_never_asks_baidu(self):
        baidu = _FakePaid("brightdata")
        orchestrator = self._orchestrator(baidu)
        request = SearchRequest(
            brief="Trouver des documents techniques sur les qubits",
            keyword_sets=[["ion trap qubit"]],
            sources=["web"],
            options={"lang": ["en"]},
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        trace = Trace()
        with mock.patch.object(bs_orch, "scrape_urls", _no_scrape):
            await orchestrator._run_web(request, settings, trace, lambda: 100)
        self.assertEqual(baidu.calls, [])
        self.assertNotIn("brightdata", trace.providers)


class ChineseGroupFallbackTests(unittest.IsolatedAsyncioTestCase):
    """Consigne MCP + repli sel_LLM : l'ensemble chinois manquant est écrit (§4.25)."""

    def _request(self, profile="balanced", *queries):
        return SearchRequest(
            brief="Comprendre la décohérence des qubits supraconducteurs",
            keyword_sets=[group.keywords for group in queries],
            web_queries=list(queries),
            sources=["web"],
            profile=profile,
        )

    def _orchestrator(self, llm2_output='{"queries": ["量子退相干", "超导量子比特"]}'):
        config = BrainedSearchConfig(search_provider=_SilentSearx(), langsearch_enabled=False)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.resolve_llm2 = lambda *args, **kwargs: (
            lambda prompt, **kw: llm2_output
        )
        return orchestrator

    async def test_a_missing_chinese_group_is_asked_of_llm2(self):
        orchestrator = self._orchestrator()
        request = self._request(
            "balanced",
            WebQuery(keywords=["decoherence"], language="en", category="physics"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        trace = Trace()
        updated = await orchestrator._with_chinese_group(request, settings, trace, lambda: 60)
        self.assertEqual(len(updated.web_queries), 2)
        added = updated.web_queries[-1]
        self.assertEqual(added.language, "zh-Hans")
        self.assertEqual(added.category, "physics")
        self.assertEqual(added.keywords, ["量子退相干", "超导量子比特"])
        self.assertTrue(is_baidu_group(added))
        self.assertTrue(any("brightdata" in q for q in trace.queries))

    async def test_fast_search_is_never_slowed_down(self):
        orchestrator = self._orchestrator()
        request = self._request(
            "fast",
            WebQuery(keywords=["decoherence"], language="en", category="physics"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["fast"], orchestrator.config)
        trace = Trace()
        updated = await orchestrator._with_chinese_group(request, settings, trace, lambda: 20)
        self.assertEqual(len(updated.web_queries), 1)
        self.assertEqual(trace.queries, [])

    async def test_a_latin_answer_from_llm2_is_discarded(self):
        orchestrator = self._orchestrator('{"queries": ["quantum decoherence"]}')
        request = self._request(
            "balanced",
            WebQuery(keywords=["decoherence"], language="en", category="physics"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        updated = await orchestrator._with_chinese_group(request, settings, Trace(), lambda: 60)
        self.assertEqual(len(updated.web_queries), 1)

    async def test_an_existing_chinese_group_costs_no_llm_call(self):
        calls: list = []
        orchestrator = self._orchestrator()
        orchestrator.resolve_llm2 = lambda *args, **kwargs: (
            lambda prompt, **kw: calls.append(prompt) or '{"queries": ["量子退相干"]}'
        )
        request = self._request(
            "balanced",
            WebQuery(keywords=["decoherence"], language="en", category="physics"),
            WebQuery(keywords=["量子退相干"], language="zh-Hans", category="physics"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        updated = await orchestrator._with_chinese_group(request, settings, Trace(), lambda: 60)
        self.assertEqual(len(updated.web_queries), 2)
        self.assertEqual(calls, [])

    async def test_a_category_without_chinese_interest_costs_no_llm_call(self):
        calls: list = []
        orchestrator = self._orchestrator()
        orchestrator.resolve_llm2 = lambda *args, **kwargs: (
            lambda prompt, **kw: calls.append(prompt) or '{"queries": ["量子退相干"]}'
        )
        request = self._request(
            "balanced",
            WebQuery(keywords=["elections"], language="en", category="news"),
        )
        settings = bs_orch.effective_settings(request, PROFILES["balanced"], orchestrator.config)
        updated = await orchestrator._with_chinese_group(request, settings, Trace(), lambda: 60)
        self.assertEqual(len(updated.web_queries), 1)
        self.assertEqual(calls, [])


def test_chinese_detection_needs_both_category_and_language():
    assert is_chinese_group(WebQuery(keywords=["量子计算"], language="en", category="physics"))
    assert is_chinese_group(WebQuery(keywords=["q"], language="zh-Hans", category="ai"))
    assert is_baidu_group(WebQuery(keywords=["量子计算"], language="zh-Hans", category="ai"))
    # catégorie sans intérêt chinois : le canal n'est pas payé
    assert not is_baidu_group(WebQuery(keywords=["量子计算"], language="zh", category="news"))
    # ensemble latin dans une catégorie technique : rien à demander à Baidu
    assert not is_baidu_group(WebQuery(keywords=["rust"], language="en", category="coding"))
