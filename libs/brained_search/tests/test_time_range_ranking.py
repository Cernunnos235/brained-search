"""Période demandée : helpers de fenêtre, classement par règles et sel_LLM."""

import asyncio
import unittest
from datetime import date, timedelta
from types import SimpleNamespace

from brained_search import llm2 as bs_llm2
from brained_search.fusion import (
    FRESHNESS_FACTOR_IN_WINDOW,
    FRESHNESS_FACTOR_OUT_OF_WINDOW,
    FRESHNESS_FACTOR_UNKNOWN,
    date_from_url,
    freshness_factor,
    is_before_time_range,
    most_restrictive_time_range,
    normalize_time_range,
    split_by_time_range,
    time_range_start,
)
from brained_search.llm2 import candidate_line, rule_based_select, select_urls
from brained_search.providers.base import SearchHit


def _hit(url: str, published=None, time_range=None, **kwargs) -> SearchHit:
    hit = SearchHit(
        title=kwargs.pop("title", "T"),
        url=url,
        snippet=kwargs.pop("snippet", "rag hybride"),
        published=published,
        **kwargs,
    )
    if time_range is not None:
        hit.time_range = time_range
    return hit


class TimeRangeHelperTests(unittest.TestCase):
    def test_normalize_time_range(self):
        self.assertEqual(normalize_time_range("week"), "week")
        self.assertEqual(normalize_time_range(" MONTH "), "month")
        for value in ("any", "", None, "decade"):
            self.assertIsNone(normalize_time_range(value))

    def test_most_restrictive_time_range(self):
        self.assertEqual(most_restrictive_time_range(["month", "week"]), "week")
        self.assertEqual(most_restrictive_time_range(["year", "day", "month"]), "day")
        self.assertIsNone(most_restrictive_time_range(["any", None]))
        self.assertIsNone(most_restrictive_time_range([]))

    def test_time_range_start_includes_tolerance(self):
        today = date(2026, 12, 20)
        self.assertEqual(time_range_start("day", today=today), date(2026, 12, 18))
        self.assertEqual(time_range_start("week", today=today), date(2026, 12, 12))
        self.assertEqual(time_range_start("month", today=today), date(2026, 11, 18))
        self.assertEqual(time_range_start("year", today=today), date(2025, 12, 19))
        self.assertIsNone(time_range_start("any", today=today))

    def test_is_before_time_range(self):
        today = date(2026, 12, 20)
        self.assertTrue(
            is_before_time_range("2026-12-01", "week", today=today)
        )
        # la date exacte du début de fenêtre (tolérance comprise) est gardée
        self.assertFalse(
            is_before_time_range("2026-12-12", "week", today=today)
        )
        self.assertFalse(
            is_before_time_range("2026-12-19", "week", today=today)
        )
        self.assertFalse(
            is_before_time_range("2027-01-01", "week", today=today)
        )
        self.assertIsNone(is_before_time_range(None, "week", today=today))
        self.assertIsNone(
            is_before_time_range("2026-12-01", "any", today=today)
        )

    def test_split_by_time_range_keeps_undated_and_future(self):
        today = date(2026, 12, 20)
        old = SimpleNamespace(published="2015-01-01")
        undated = SimpleNamespace(published=None)
        future = SimpleNamespace(published="2027-01-01")
        recent = SimpleNamespace(published="2026-12-19")
        kept, dropped = split_by_time_range(
            [old, undated, future, recent], "week", today=today
        )
        self.assertEqual(kept, [undated, future, recent])
        self.assertEqual(dropped, [old])

        kept_any, dropped_any = split_by_time_range(
            [old, undated, future, recent], "any", today=today
        )
        self.assertEqual(kept_any, [old, undated, future, recent])
        self.assertEqual(dropped_any, [])

    def test_freshness_factor(self):
        today = date(2024, 5, 2)
        self.assertEqual(
            freshness_factor("2015-01-01", "any", today=today),
            FRESHNESS_FACTOR_IN_WINDOW,
        )
        self.assertEqual(
            freshness_factor("2024-05-01", "week", today=today),
            FRESHNESS_FACTOR_IN_WINDOW,
        )
        self.assertEqual(
            freshness_factor(None, "week", today=today),
            FRESHNESS_FACTOR_UNKNOWN,
        )
        self.assertEqual(
            freshness_factor("2024-05-10", "week", today=today),
            FRESHNESS_FACTOR_UNKNOWN,
        )
        self.assertEqual(
            freshness_factor("2015-01-01", "week", today=today),
            FRESHNESS_FACTOR_OUT_OF_WINDOW,
        )

    def test_date_from_url(self):
        self.assertEqual(
            date_from_url("https://news.example/2026/12/19/article.html"),
            "2026-12-19",
        )
        self.assertEqual(
            date_from_url("https://news.example/2026-12-19/article"),
            "2026-12-19",
        )
        self.assertIsNone(date_from_url("https://news.example/article/12"))
        self.assertIsNone(date_from_url("https://news.example/2026/13/40/x"))


class RuleBasedTimeRangeTests(unittest.TestCase):
    def test_week_time_range_orders_recent_then_undated_then_old(self):
        today = date.today()
        recent = (today - timedelta(days=2)).isoformat()
        hits = [
            _hit("https://old.example/1", published="2015-01-01", time_range="week"),
            _hit("https://recent.example/2", published=recent, time_range="week"),
            _hit("https://undated.example/3", time_range="week"),
        ]
        selection = rule_based_select(hits, "rag hybride", 3)
        urls = [item["url"] for item in selection.selected]
        self.assertEqual(
            urls,
            [
                "https://recent.example/2",
                "https://undated.example/3",
                "https://old.example/1",
            ],
        )
        self.assertTrue(all(item["time_range"] == "week" for item in selection.selected))

    def test_without_period_keeps_the_old_additive_ranking(self):
        today = date.today()
        recent = (today - timedelta(days=2)).isoformat()
        hits = [
            _hit("https://old.example/1", published="2015-01-01"),
            _hit("https://recent.example/2", published=recent),
            _hit("https://undated.example/3"),
        ]
        selection = rule_based_select(hits, "rag hybride", 3)
        urls = [item["url"] for item in selection.selected]
        # ancien classement : BM25 + rang, puis bonus additif de 0.3
        self.assertEqual(
            urls,
            [
                "https://recent.example/2",
                "https://old.example/1",
                "https://undated.example/3",
            ],
        )
        self.assertEqual(selection.selected[0]["score"], 9.0)
        self.assertTrue(all(item["time_range"] == "any" for item in selection.selected))

    def test_explicit_any_time_range_does_not_fall_back_to_freshness(self):
        """``time_range="any"`` explicite : aucune période, même via freshness."""
        hits = [
            _hit(
                "https://any.example/1",
                published="2015-01-01",
                time_range="any",
            )
        ]
        selection = rule_based_select(hits, "rag hybride", 1, freshness="day")
        self.assertEqual(selection.selected[0]["time_range"], "any")
        # ancien bonus additif (0 pour 2015) : score de base 0.7, pas de facteur
        self.assertEqual(selection.selected[0]["score"], 7.0)

    def test_freshness_parameter_applies_when_hit_has_no_time_range(self):
        today = date.today()
        recent = (today - timedelta(days=2)).isoformat()
        # objets sans attribut time_range : le repli sur ``freshness`` s'applique
        hits = [
            SimpleNamespace(
                title="T",
                url="https://a.example/1",
                snippet="rag hybride",
                published="2015-01-01",
            ),
            SimpleNamespace(
                title="T",
                url="https://b.example/2",
                snippet="rag hybride",
                published=recent,
            ),
        ]
        selection = rule_based_select(hits, "rag hybride", 1, freshness="month")
        self.assertEqual(selection.selected[0]["url"], "https://b.example/2")
        self.assertEqual(selection.selected[0]["time_range"], "month")


class SelectionTimeRangeTests(unittest.TestCase):
    def setUp(self):
        bs_llm2._SELECTION_CACHE = None

    def test_candidate_line_with_and_without_date(self):
        without = candidate_line(
            "https://www.conseilutil.fr/truc", "Titre", "extrait"
        )
        self.assertEqual(without, "conseilutil.fr/truc | Titre | extrait")
        with_date = candidate_line(
            "https://www.conseilutil.fr/truc", "Titre", "extrait", "2026-12-19"
        )
        self.assertEqual(
            with_date, "conseilutil.fr/truc | 2026-12-19 | Titre | extrait"
        )

    def test_select_urls_without_llm_carries_time_range_metadata(self):
        hits = [
            _hit("https://a.example/1", published="2015-01-01", time_range="week"),
            _hit("https://b.example/2", time_range="week"),
        ]
        selection = asyncio.run(
            select_urls(None, "rag hybride", hits, 2, use_llm2=False)
        )
        self.assertEqual(len(selection.selected), 2)
        self.assertTrue(all(item["time_range"] == "week" for item in selection.selected))

    def test_prompt_contains_period_line_and_candidate_date(self):
        seen: list[str] = []

        def fake_llm(prompt: str) -> str:
            seen.append(prompt)
            return "1"

        published = (date.today() - timedelta(days=1)).isoformat()
        hits = [
            _hit("https://a.example/1", published=published, time_range="week"),
            _hit("https://b.example/2", time_range="week"),
        ]
        asyncio.run(
            select_urls(
                fake_llm,
                "rag hybride",
                hits,
                1,
                freshness="week",
                time_ranges=["week"],
                llm2_timeout_s=2,
            )
        )
        prompt = seen[0]
        self.assertIn("Period requested: last 7 days (since ", prompt)
        self.assertIn(f" | {published} | ", prompt)
        # pas de ligne vide entre la date du jour et la ligne de période
        self.assertNotIn("\n\nPeriod requested:", prompt)

    def test_candidate_line_date_comes_from_rfc2822_published(self):
        seen: list[str] = []

        def fake_llm(prompt: str) -> str:
            seen.append(prompt)
            return "1"

        hits = [
            _hit(
                "https://a.example/1",
                published="Sat, 20 Dec 2026 10:00:00 +0000",
            )
        ]
        asyncio.run(
            select_urls(fake_llm, "rag hybride", hits, 1, llm2_timeout_s=2)
        )
        self.assertIn(" | 2026-12-20 | ", seen[0])

    def test_prompt_lists_multiple_periods_and_prefers_recent(self):
        seen: list[str] = []

        def fake_llm(prompt: str) -> str:
            seen.append(prompt)
            return "1"

        hits = [_hit("https://a.example/1")]
        asyncio.run(
            select_urls(
                fake_llm,
                "rag hybride",
                hits,
                1,
                time_ranges=["month", "week"],
                llm2_timeout_s=2,
            )
        )
        prompt = seen[0]
        self.assertIn(
            "Period requested: last 7 days (since ", prompt
        )
        self.assertIn(", last 31 days (since ", prompt)
        self.assertIn("prefer the most recent", prompt)

    def test_prompt_has_no_period_line_without_period(self):
        seen: list[str] = []

        def fake_llm(prompt: str) -> str:
            seen.append(prompt)
            return "1"

        asyncio.run(
            select_urls(
                fake_llm,
                "rag hybride",
                [_hit("https://a.example/1")],
                1,
                llm2_timeout_s=2,
            )
        )
        self.assertNotIn("Period requested", seen[0])

    def test_selection_cache_distinguishes_periods(self):
        calls: list[str] = []

        def fake_llm(prompt: str) -> str:
            calls.append(prompt)
            return "1"

        hits = [_hit("https://a.example/1"), _hit("https://b.example/2")]
        asyncio.run(
            select_urls(
                fake_llm, "rag hybride", hits, 1, time_ranges=["week"], llm2_timeout_s=2
            )
        )
        asyncio.run(
            select_urls(
                fake_llm, "rag hybride", hits, 1, time_ranges=["month"], llm2_timeout_s=2
            )
        )
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
