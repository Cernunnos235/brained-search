"""Tests du filtre et du facteur de période dans le pipeline de recherche."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import memory_store as bs_memory  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.cache import TTLCache  # noqa: E402
from brained_search.categories import WebQuery  # noqa: E402
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.memory_store import (  # noqa: E402
    MemoryStore,
    _WriteEntry,
    _fresh_enough,
)
from brained_search.models import (  # noqa: E402
    Passage,
    SearchOptions,
    SearchRequest,
    Trace,
)
from brained_search.providers.base import SearchHit  # noqa: E402
from brained_search.providers.unpaywall import retarget  # noqa: E402


class _FakeProvider:
    name = "fake"

    def __init__(self, by_query):
        self.by_query = by_query

    async def search(self, query, *, max_results=20, **kwargs):
        return [
            SearchHit(
                title=item["title"],
                url=item["url"],
                published=item.get("published"),
            )
            for item in self.by_query.get(query, [])
        ]


def _settings(request, config):
    return bs_orch.effective_settings(
        request, config.profile_settings("fast"), config
    )


def _request_with_groups(groups, brief="brief de recherche assez long"):
    return SearchRequest(
        brief=brief,
        keyword_sets=[[group.keywords[0]] for group in groups],
        web_queries=groups,
        sources=["web"],
        options=SearchOptions(
            use_llm2=False, anysearch_enabled=False, paid_web=False
        ),
    )


class GroupTimeRangeFilterTests(unittest.TestCase):
    def _run_grouped(self, groups, provider_hits):
        provider = _FakeProvider(provider_hits)
        config = BrainedSearchConfig(search_provider=provider, llm1=None, llm2=None)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request_with_groups(groups)
        settings = _settings(request, config)
        trace = Trace()
        captured: list[SearchHit] = []

        async def fake_scrape_web_hits(
            request, settings, trace, errors, remaining, all_hits, **kwargs
        ):
            captured.extend(all_hits)
            return [], []

        with mock.patch.object(
            orchestrator, "_scrape_web_hits", fake_scrape_web_hits
        ):
            asyncio.run(
                orchestrator._run_grouped_web(
                    request,
                    settings,
                    trace,
                    lambda: 10.0,
                    plugin_outputs=None,
                )
            )
        return captured, trace

    def test_week_group_drops_old_hit_and_keeps_undated_hit(self):
        hits, trace = self._run_grouped(
            [WebQuery(keywords=["recent"], time_range="week")],
            {
                "recent": [
                    {
                        "title": "vieux",
                        "url": "https://old.example/2015",
                        "published": "2015-01-01",
                    },
                    {
                        "title": "sans date",
                        "url": "https://undated.example/page",
                        "published": None,
                    },
                ]
            },
        )
        self.assertEqual([h.url for h in hits], ["https://undated.example/page"])
        self.assertEqual(hits[0].time_range, "week")
        self.assertEqual(trace.date_filter["dropped"], 1)
        self.assertEqual(trace.date_filter["unknown_kept"], 1)
        self.assertEqual(
            trace.date_filter["by_group"]["recent"]["dropped"], 1
        )

    def test_any_group_hit_is_not_filtered_by_another_group(self):
        hits, trace = self._run_grouped(
            [
                WebQuery(keywords=["jour"], time_range="day"),
                WebQuery(keywords=["tout"], time_range="any"),
            ],
            {
                "jour": [
                    {
                        "title": "vieux jour",
                        "url": "https://old-day.example/2015",
                        "published": "2015-01-01",
                    },
                    {
                        "title": "recent jour",
                        "url": "https://recent-day.example/",
                        "published": date.today().isoformat(),
                    },
                ],
                "tout": [
                    {
                        "title": "vieux any",
                        "url": "https://old-any.example/2015",
                        "published": "2015-01-01",
                    },
                ],
            },
        )
        urls = {h.url for h in hits}
        self.assertNotIn("https://old-day.example/2015", urls)
        self.assertIn("https://recent-day.example/", urls)
        self.assertIn("https://old-any.example/2015", urls)
        any_hit = next(h for h in hits if h.url == "https://old-any.example/2015")
        self.assertEqual(any_hit.time_range, "any")
        self.assertEqual(trace.date_filter["dropped"], 1)

    def test_date_filter_trace_absent_without_period_and_counts_bad_date(self):
        hits, trace = self._run_grouped(
            [WebQuery(keywords=["tout"], time_range="any")],
            {
                "tout": [
                    {
                        "title": "sans periode",
                        "url": "https://old-any.example/2015",
                        "published": "2015-01-01",
                    }
                ]
            },
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(trace.date_filter, {})

        hits, trace = self._run_grouped(
            [WebQuery(keywords=["recent"], time_range="week")],
            {
                "recent": [
                    {
                        "title": "date illisible",
                        "url": "https://bad-date.example/",
                        "published": "pas une date",
                    }
                ]
            },
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(trace.date_filter["unknown_kept"], 1)

    def test_select_urls_receives_all_group_periods(self):
        request = _request_with_groups(
            [
                WebQuery(keywords=["jour"], time_range="day"),
                WebQuery(keywords=["semaine"], time_range="week"),
            ]
        )
        config = BrainedSearchConfig(
            llm1=None,
            llm2=None,
            keenable_enabled=False,
            unpaywall_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        settings = _settings(request, config)
        captured: dict = {}

        async def fake_select_urls(*args, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                selected=[],
                rejected=[],
                used_fallback=True,
                cached=False,
                fallback_reason=None,
                model_count=0,
                overlap_with_rules=None,
            )

        hit = SearchHit(
            title="x",
            url="https://x.example/",
            published=date.today().isoformat(),
        )
        with mock.patch.object(bs_orch, "select_urls", fake_select_urls):
            asyncio.run(
                orchestrator._scrape_web_hits(
                    request,
                    settings,
                    Trace(),
                    [],
                    lambda: 10.0,
                    [hit],
                    plugin_scraper_hits=[],
                    plugin_scraper_names={},
                )
            )
        self.assertEqual(captured.get("time_ranges"), ["day", "week"])


class FreshnessFusionTests(unittest.TestCase):
    def test_out_of_window_passage_ranks_behind_recent_with_bm25(self):
        request = SearchRequest(
            brief="sujet de recherche quelconque sans autre terme commun",
            keyword_sets=[["alpha"]],
            sources=["web"],
        )
        config = BrainedSearchConfig()
        settings = _settings(request, config)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        old = Passage(
            id="w1",
            kind="web",
            text="alpha ancient one two three four five",
            source="https://old.example/",
            url="https://old.example/",
            date="2019-01-01",
            metadata={"time_range": "week"},
        )
        recent = Passage(
            id="w2",
            kind="web",
            text="alpha recent six seven eight nine ten",
            source="https://new.example/",
            url="https://new.example/",
            date=date.today().isoformat(),
            metadata={"time_range": "week"},
        )
        fused = orchestrator._fuse_and_rerank(
            request, settings, [], [old, recent], freshness="week"
        )
        self.assertEqual([p.id for p in fused], ["w2", "w1"])


    def test_rag_passage_ignores_web_freshness_and_web_without_metadata_uses_it(self):
        request = SearchRequest(
            brief="sujet de recherche quelconque sans autre terme commun",
            keyword_sets=[["alpha"]],
            sources=["web"],
        )
        config = BrainedSearchConfig()
        settings = _settings(request, config)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)

        def passage(kind, **metadata):
            return Passage(
                id="p1",
                kind=kind,
                text="alpha ancient one two three four five",
                source="https://doc.example/",
                url="https://doc.example/",
                date="2019-01-01",
                metadata=metadata,
            )

        rag_plain = orchestrator._fuse_and_rerank(
            request, settings, [passage("rag")], [], freshness=None
        )[0]
        rag_week = orchestrator._fuse_and_rerank(
            request, settings, [passage("rag")], [], freshness="week"
        )[0]
        self.assertAlmostEqual(rag_week.rerank_score, rag_plain.rerank_score)
        web_plain = orchestrator._fuse_and_rerank(
            request, settings, [], [passage("web")], freshness=None
        )[0]
        web_week = orchestrator._fuse_and_rerank(
            request, settings, [], [passage("web")], freshness="week"
        )[0]
        self.assertAlmostEqual(web_week.rerank_score, web_plain.rerank_score * 0.2)


class MemoryTimeRangeTests(unittest.TestCase):
    def test_recall_and_urls_honour_freshness(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "web_memory.db")
            now = datetime.now(timezone.utc)
            old_url = "https://old.example/budget"
            recent_url = "https://recent.example/budget"
            store.write_entries(
                [
                    _WriteEntry(
                        kind="passage",
                        category="history",
                        url=old_url,
                        text="ancien budget publique",
                        published_at=datetime(2019, 1, 1, tzinfo=timezone.utc),
                        fetched_at=now,
                    ),
                    _WriteEntry(
                        kind="passage",
                        category="history",
                        url=recent_url,
                        text="budget recent sans publication",
                        fetched_at=now,
                    ),
                ]
            )
            without = {h.url for h in store.recall("budget")}
            self.assertIn(old_url, without)
            self.assertIn(recent_url, without)
            with_day = {h.url for h in store.recall("budget", freshness="day")}
            self.assertNotIn(old_url, with_day)
            self.assertIn(recent_url, with_day)
            self.assertIn(
                old_url, store.passages_for_urls([old_url])
            )
            self.assertEqual(
                store.passages_for_urls([old_url], freshness="day"), {}
            )
            kept = store.passages_for_urls([recent_url], freshness="day")
            self.assertIn(recent_url, kept)


    def test_fresh_enough_uses_utc_today(self):
        seen: dict = {}

        def fake_start(value, *, today=None):
            seen["today"] = today
            return None

        with mock.patch.object(
            bs_memory, "time_range_start", side_effect=fake_start
        ):
            self.assertTrue(_fresh_enough("2026-12-20", "", "day"))
        self.assertEqual(seen["today"], datetime.now(timezone.utc).date())


class PageCacheFreshnessTests(unittest.TestCase):
    def test_scrape_page_cache_ttl_is_bounded_by_freshness(self):
        config = BrainedSearchConfig(
            page_cache_ttl_s=7200,
            llm2=None,
            keenable_enabled=False,
            unpaywall_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        seen_kwargs: list[dict] = []

        async def fake_scrape(urls, **kwargs):
            seen_kwargs.append(dict(kwargs))
            return (
                [
                    {
                        "url": url,
                        "text": "contenu de page suffisamment long",
                        "title": "t",
                        "date": date.today().isoformat(),
                    }
                    for url in urls
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            for time_range, expected in (("day", 900), ("any", 7200)):
                seen_kwargs.clear()
                request = SearchRequest(
                    brief="brief de recherche assez long",
                    keyword_sets=[["page"]],
                    web_queries=[WebQuery(keywords=["page"], time_range=time_range)],
                    sources=["web"],
                    options=SearchOptions(use_llm2=False),
                )
                settings = _settings(request, config)
                asyncio.run(
                    orchestrator._scrape_web_hits(
                        request,
                        settings,
                        Trace(),
                        [],
                        lambda: 10.0,
                        [SearchHit(title="page", url="https://page.example/")],
                        plugin_scraper_hits=[],
                        plugin_scraper_names={},
                    )
                )
                self.assertTrue(seen_kwargs)
                for kwargs in seen_kwargs:
                    self.assertEqual(kwargs.get("page_cache_ttl_s"), expected)


class ScrapedPageTimeWindowTests(unittest.IsolatedAsyncioTestCase):
    async def _scrape(self, page_date, published=None, chunks=1):
        config = BrainedSearchConfig(
            llm1=None,
            llm2=None,
            keenable_enabled=False,
            unpaywall_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request_with_groups(
            [WebQuery(keywords=["page"], time_range="week")]
        )
        settings = _settings(request, config)
        hit = SearchHit(
            title="page",
            url="https://old.example/page",
            published=published,
        )

        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {
                        "url": url,
                        "text": "contenu de page suffisamment long " * 5,
                        "title": "t",
                        "date": page_date,
                    }
                    for url in urls
                    for _ in range(chunks)
                ],
                [],
            )

        errors = []
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            passages, _ = await orchestrator._scrape_web_hits(
                request,
                settings,
                Trace(),
                errors,
                lambda: 10.0,
                [hit],
                plugin_scraper_hits=[],
                plugin_scraper_names={},
            )
        return passages, errors

    async def test_scraped_page_before_the_window_is_skipped(self):
        passages, errors = await self._scrape("2024-01-01", chunks=4)
        self.assertEqual(passages, [])
        # une seule erreur par URL, même avec 4 chunks pour la page
        self.assertEqual(
            sum(
                1
                for e in errors
                if e.stage == "scrape"
                and e.target == "https://old.example/page"
                and e.code == "out_of_window"
            ),
            1,
            errors,
        )

    async def test_undated_scraped_page_is_kept(self):
        passages, errors = await self._scrape(None)
        self.assertEqual([p.url for p in passages], ["https://old.example/page"])
        self.assertFalse(
            any(e.code == "out_of_window" for e in errors), errors
        )

    async def test_engine_dated_hit_keeps_page_with_old_page_date(self):
        engine_date = (date.today() - timedelta(days=2)).isoformat()
        passages, errors = await self._scrape(
            "2025-01-01", published=engine_date
        )
        self.assertEqual([p.url for p in passages], ["https://old.example/page"])
        # la date moteur, dans la fenêtre, l'emporte sur la date de page
        self.assertEqual(passages[0].date, engine_date)
        self.assertEqual(passages[0].date_source, "engine")
        self.assertFalse(
            any(e.code == "out_of_window" for e in errors), errors
        )

    async def test_page_date_more_recent_than_engine_date_wins(self):
        engine_date = (date.today() - timedelta(days=2)).isoformat()
        page_date = date.today().isoformat()
        passages, errors = await self._scrape(
            page_date, published=engine_date
        )
        self.assertEqual(passages[0].date, page_date)
        self.assertEqual(passages[0].date_source, "page")
        self.assertFalse(
            any(e.code == "out_of_window" for e in errors), errors
        )


class RunWebTimeRangeTests(unittest.TestCase):
    def _run_web_capture(self, request, config, *, paid=None, lang=None):
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        settings = _settings(request, config)
        trace = Trace()
        captured: list[SearchHit] = []

        async def fake_scrape_web_hits(
            request, settings, trace, errors, remaining, all_hits, **kwargs
        ):
            captured.extend(all_hits)
            return [], []

        patches = [
            mock.patch.object(orchestrator, "_scrape_web_hits", fake_scrape_web_hits)
        ]
        if paid is not None:
            patches.append(
                mock.patch.object(
                    orchestrator, "paid_web_providers", lambda opts: paid
                )
            )
        if lang is not None:
            patches.append(
                mock.patch.object(
                    orchestrator,
                    "langsearch_provider",
                    lambda opts: SimpleNamespace(name="langsearch"),
                )
            )
            patches.append(
                mock.patch.object(
                    orchestrator, "_langsearch_last_resort", lang
                )
            )
        for patcher in patches:
            patcher.start()
        try:
            asyncio.run(
                orchestrator._run_web(
                    request,
                    settings,
                    trace,
                    lambda: 10.0,
                    plugin_outputs=None,
                )
            )
        finally:
            for patcher in reversed(patches):
                patcher.stop()
        return captured, trace

    def test_frequent_serp_relay_hits_are_filtered(self):
        class _Serp:
            name = "serp"

            async def search(self, query, **kwargs):
                return [
                    SearchHit(
                        title="vieux serp",
                        url="https://serp-old.example/",
                        published="2015-01-01",
                    ),
                    SearchHit(
                        title="recent serp",
                        url="https://serp-recent.example/",
                        published=date.today().isoformat(),
                    ),
                ]

        base = _FakeProvider(
            {
                "page": [
                    {
                        "title": "base",
                        "url": "https://base.example/",
                        "published": date.today().isoformat(),
                    }
                ]
            }
        )
        config = BrainedSearchConfig(
            search_provider=base,
            llm1=None,
            llm2=None,
            keenable_enabled=False,
            unpaywall_enabled=False,
        )
        request = SearchRequest(
            brief="brief de recherche assez long",
            keyword_sets=[["page"]],
            sources=["web"],
            options=SearchOptions(
                use_llm2=False,
                freshness="week",
                quota_mode="frequent",
                anysearch_enabled=False,
            ),
        )
        hits, trace = self._run_web_capture(
            request, config, paid=[("serp", _Serp())]
        )
        urls = {hit.url for hit in hits}
        self.assertNotIn("https://serp-old.example/", urls)
        self.assertIn("https://serp-recent.example/", urls)
        self.assertEqual(trace.date_filter["dropped"], 1)

    def test_langsearch_rescue_filters_with_opts_freshness(self):
        base = _FakeProvider({})
        config = BrainedSearchConfig(
            search_provider=base,
            llm1=None,
            llm2=None,
            keenable_enabled=False,
            unpaywall_enabled=False,
        )
        request = SearchRequest(
            brief="brief de recherche assez long",
            keyword_sets=[["page"]],
            sources=["web"],
            options=SearchOptions(
                use_llm2=False,
                freshness="day",
                langsearch_freshness="oneYear",
                anysearch_enabled=False,
                paid_web=False,
            ),
        )
        provider_freshness: list[str] = []

        async def fake_rescue(provider, query, freshness, settings, opts):
            provider_freshness.append(freshness)
            return [
                SearchHit(
                    title="vieux rescue",
                    url="https://rescue-old.example/",
                    published=(date.today() - timedelta(days=30)).isoformat(),
                ),
                SearchHit(
                    title="recent rescue",
                    url="https://rescue-recent.example/",
                    published=date.today().isoformat(),
                ),
            ]

        hits, trace = self._run_web_capture(
            request, config, lang=fake_rescue
        )
        self.assertEqual(provider_freshness, ["oneYear"])
        urls = {hit.url for hit in hits}
        self.assertNotIn("https://rescue-old.example/", urls)
        self.assertIn("https://rescue-recent.example/", urls)
        kept = next(h for h in hits if h.url == "https://rescue-recent.example/")
        self.assertEqual(kept.time_range, "day")
        self.assertEqual(trace.date_filter["dropped"], 1)


class RetargetAndCacheTimeRangeTests(unittest.TestCase):
    def test_retarget_keeps_hit_time_range(self):
        hit = SearchHit(
            title="doi",
            url="https://publisher.example/doi",
            time_range="month",
        )
        moved = retarget(hit, "https://free.example/article")
        self.assertEqual(moved.time_range, "month")

    def test_page_cache_key_depends_on_ttl(self):
        long_ttl = TTLCache(url="", ttl_s=3600, prefix="brained_page")
        short_ttl = TTLCache(url="", ttl_s=900, prefix="brained_page")
        obj = {"url": "https://page.example/"}
        self.assertNotEqual(
            long_ttl._key("page", obj), short_ttl._key("page", obj)
        )
        self.assertEqual(
            long_ttl._key("page", obj),
            TTLCache(url="", ttl_s=3600, prefix="brained_page")._key("page", obj),
        )


if __name__ == "__main__":
    unittest.main()
