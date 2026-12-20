"""Filtrage des moteurs SearXNG quand une période est demandée."""

from __future__ import annotations

import unittest

from brained_search.providers.searxng import SearXNGProvider


class RecordingSearx(SearXNGProvider):
    """Faux SearXNG : enregistre les paramètres de chaque requête."""

    def __init__(self):
        super().__init__(engines=["brave"], max_concurrency=2)
        self.requests = []

    async def fetch_engines(self, **kwargs):
        return {
            name: ["general"]
            for name in ("google", "wikipedia", "brave", "duckduckgo")
        }

    async def _fetch(self, query, language, params):
        self.requests.append({"query": query, "language": language, **params})
        return [
            {"url": "https://example.test/result", "title": query}
        ], []


class TimeRangeEnginesTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_engines_supporting_time_range_are_requested(self):
        searx = RecordingSearx()
        await searx.search(
            "actualité",
            engines=["google", "wikipedia"],
            freshness="week",
            lang=["en"],
            use_cache=False,
        )
        self.assertEqual(len(searx.requests), 1)
        self.assertEqual(searx.requests[0]["engines"], "google")
        self.assertEqual(searx.requests[0]["time_range"], "week")

    async def test_empty_intersection_keeps_original_selection(self):
        searx = RecordingSearx()
        with self.assertLogs(
            "brained_search.providers.searxng", level="INFO"
        ) as logs:
            await searx.search(
                "actualité",
                engines=["wikipedia"],
                freshness="week",
                lang=["en"],
                use_cache=False,
                strict_engines=True,
            )
        self.assertEqual(len(searx.requests), 1)
        self.assertEqual(searx.requests[0]["engines"], "wikipedia")
        self.assertEqual(searx.requests[0]["time_range"], "week")
        self.assertTrue(any("sélection d'origine conservée" in line for line in logs.output))

    async def test_no_freshness_keeps_all_selected_engines(self):
        searx = RecordingSearx()
        await searx.search(
            "actualité",
            engines=["google", "wikipedia"],
            freshness=None,
            lang=["en"],
            use_cache=False,
        )
        self.assertEqual(len(searx.requests), 1)
        self.assertEqual(searx.requests[0]["engines"], "google,wikipedia")
        self.assertNotIn("time_range", searx.requests[0])
