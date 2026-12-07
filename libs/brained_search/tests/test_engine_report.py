"""Remontée des moteurs en échec jusqu'à la réponse (``Trace.engines_failed``).

Cas mesuré le 2026-12-02 : une recherche en catégorie ``arxiv`` revenait en
0,4 s avec **0 URL**, ``urls_selected`` vide et ``partial_errors`` vide. La
cause était côté instance : SearXNG suspendait le moteur après un
``HTTP error 403 (suspended_time=180)``. L'outil lisait bien ce signal pour
suspendre le moteur, mais ne le rendait jamais à l'appelant : un corpus vide
était indistinguable d'un « aucun résultat ».
"""

import asyncio
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import config as bs_config  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.models import Trace  # noqa: E402
from brained_search.providers.base import EngineReport, SearchHit  # noqa: E402
from brained_search.providers.searxng import (  # noqa: E402
    SearXNGProvider,
    _unresponsive,
)

BLOCKED = ("arxiv", "HTTP error 403 (suspended_time=180)")


class UnresponsiveParsingTests(unittest.TestCase):
    def test_reasons_are_kept(self):
        data = {"unresponsive_engines": [list(BLOCKED), ["duckduckgo", "timeout"]]}
        self.assertEqual(_unresponsive(data), [BLOCKED, ("duckduckgo", "timeout")])

    def test_bare_string_form_still_works(self):
        self.assertEqual(
            _unresponsive({"unresponsive_engines": ["brave"]}), [("brave", "")]
        )

    def test_missing_key_is_empty(self):
        self.assertEqual(_unresponsive({}), [])


class EngineReportTests(unittest.TestCase):
    def test_all_failed_compares_requested_with_failures(self):
        report = EngineReport(requested=["arxiv"], failed=[BLOCKED])
        self.assertTrue(report.all_failed)
        self.assertEqual(
            report.as_dicts(),
            [{"engine": "arxiv", "reason": "HTTP error 403 (suspended_time=180)"}],
        )

    def test_partial_failure_is_not_all_failed(self):
        report = EngineReport(requested=["arxiv", "brave"], failed=[BLOCKED])
        self.assertFalse(report.all_failed)

    def test_no_requested_engine_means_unknown_not_all_failed(self):
        # sélection laissée à SearXNG : on ne peut pas conclure « tout a échoué »
        self.assertFalse(EngineReport(requested=[], failed=[BLOCKED]).all_failed)

    def test_dedup_keeps_first_reason(self):
        report = EngineReport()
        report.add([BLOCKED, ("arxiv", "autre raison")])
        self.assertEqual(report.failed, [BLOCKED])


class ProviderReportTests(unittest.TestCase):
    def test_report_is_empty_when_engines_answer(self):
        provider = SearXNGProvider("http://searxng:8080", max_retries=0)
        provider._fetch = mock.AsyncMock(  # type: ignore[method-assign]
            return_value=(
                [
                    {
                        "url": "https://a.example/1",
                        "title": "A",
                        "content": "x",
                        "engine": "brave",
                    }
                ],
                [],
            )
        )
        asyncio.run(
            provider.search("q", lang=["fr"], use_cache=False, engines=["brave"])
        )
        self.assertEqual(provider.last_engine_report.failed, [])

    def test_report_stale_on_cache_hit_is_dropped(self):
        provider = SearXNGProvider("http://searxng:8080", max_retries=0)
        provider._fetch = mock.AsyncMock(  # type: ignore[method-assign]
            return_value=([], [BLOCKED])
        )
        asyncio.run(provider.search("meme", lang=["fr"], engines=["arxiv"]))
        self.assertTrue(provider.last_engine_report.failed)
        # même requête, servie par le cache : les moteurs n'ont pas été
        # interrogés, donc rien à rapporter
        asyncio.run(provider.search("meme", lang=["fr"], engines=["arxiv"]))
        self.assertEqual(provider.last_engine_report.failed, [])


class OrchestratorTraceTests(unittest.TestCase):
    """Le rapport du fournisseur arrive dans ``Trace`` et dans les erreurs."""

    class _MuteProvider:
        name = "searxng"

        def __init__(self, failed):
            self.last_engine_report = EngineReport(requested=["arxiv"], failed=failed)

        async def search(self, query, **kwargs):
            return []

    class _PartialProvider(_MuteProvider):
        async def search(self, query, **kwargs):
            return [SearchHit(title="A", url="https://a.example/1", engine="brave")]

    def _run(self, provider):
        trace = Trace(queries=[])
        errors = []
        bs_orch.UnifiedSearchOrchestrator._report_failed_engines(
            provider, [], mock.Mock(query="benchmarks"), trace, errors
        )
        return trace, errors

    def test_failures_reach_the_trace(self):
        trace, errors = self._run(self._MuteProvider([BLOCKED]))
        self.assertEqual(
            trace.engines_failed,
            [{"engine": "arxiv", "reason": BLOCKED[1], "query": "benchmarks"}],
        )
        # aucun hit + toute la sélection en échec : l'erreur est nommée
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].stage, "web_search")
        self.assertIn("arxiv", errors[0].error)
        self.assertIn("403", errors[0].error)

    def test_silent_when_no_engine_failed(self):
        trace, errors = self._run(self._MuteProvider([]))
        self.assertEqual(trace.engines_failed, [])
        self.assertEqual(errors, [])

    def test_no_error_when_some_hits_came_back(self):
        trace = Trace(queries=[])
        errors = []
        bs_orch.UnifiedSearchOrchestrator._report_failed_engines(
            self._PartialProvider([BLOCKED]),
            [SearchHit(title="A", url="https://a.example/1")],
            mock.Mock(query="q"),
            trace,
            errors,
        )
        # le moteur en échec est signalé, mais la recherche n'a pas échoué
        self.assertEqual(len(trace.engines_failed), 1)
        self.assertEqual(errors, [])

    def test_provider_without_report_is_ignored(self):
        class _Plain:
            name = "langsearch"

            async def search(self, query, **kwargs):
                return []

        trace, errors = self._run(_Plain())
        self.assertEqual((trace.engines_failed, errors), ([], []))


class TraceSerializationTests(unittest.TestCase):
    def test_engines_failed_is_exposed_in_the_payload(self):
        trace = Trace(engines_failed=[{"engine": "arxiv", "reason": "HTTP 403"}])
        payload = trace.model_dump()
        self.assertEqual(payload["engines_failed"][0]["engine"], "arxiv")

    def test_absent_by_default(self):
        self.assertEqual(Trace().engines_failed, [])


if __name__ == "__main__":
    unittest.main()
