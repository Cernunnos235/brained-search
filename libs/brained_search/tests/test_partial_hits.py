"""Option A (§4.16) : un hit déjà reçu survit à la coupure de l'étape.

Le fournisseur publie son tampon ``last_partial_hits`` au fil de l'eau ;
l'orchestrateur le lit au moment d'annuler la tâche et réinjecte ces hits
dans la présélection, en priorité basse.
"""

import asyncio
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.fusion import rrf  # noqa: E402
from brained_search.providers.base import SearchHit  # noqa: E402
from brained_search.providers.searxng import SearXNGProvider  # noqa: E402


def _hit(url, partial=False):
    hit = SearchHit(title=url, url=url)
    if partial:
        setattr(hit, "partial", True)
    return hit


class ProviderBufferTests(unittest.TestCase):
    def _provider(self):
        return SearXNGProvider("http://searxng:8080", max_retries=0)

    def test_buffer_survives_a_cut(self):
        """Coupure en cours de recherche : le tampon garde ce qui est arrivé."""
        provider = self._provider()

        async def slow_fetch(query, lang, params):
            if lang == "en":
                return ([{"url": "https://a.example/1", "title": "A"}], [])
            await asyncio.sleep(60)
            return ([], [])

        provider._fetch = mock.AsyncMock(side_effect=slow_fetch)  # type: ignore

        async def run():
            return await provider.search(
                "q", lang=["fr", "en"], use_cache=False, max_results=5
            )

        with self.assertRaises(asyncio.TimeoutError):
            asyncio.run(asyncio.wait_for(run(), timeout=1.0))
        # après la coupure, l'appelant lit encore ce que l'instance avait rendu
        self.assertEqual(
            [h.url for h in provider.last_partial_hits], ["https://a.example/1"]
        )

    def test_buffer_is_reset_between_searches(self):
        provider = self._provider()
        provider._fetch = mock.AsyncMock(  # type: ignore
            return_value=([{"url": "https://a.example/1", "title": "A"}], [])
        )
        asyncio.run(provider.search("un", lang=["fr"], use_cache=True))
        self.assertEqual(len(provider.last_partial_hits), 1)
        calls_before = provider._fetch.await_count
        # même requête, servie par le cache : les moteurs ne sont pas
        # interrogés, donc le tampon de la requête précédente ne doit pas fuiter
        asyncio.run(provider.search("un", lang=["fr"], use_cache=True))
        self.assertEqual(provider._fetch.await_count, calls_before)
        self.assertEqual(provider.last_partial_hits, [])

    def test_completed_search_publishes_its_hits(self):
        provider = self._provider()
        provider._fetch = mock.AsyncMock(  # type: ignore
            return_value=([{"url": "https://a.example/1", "title": "A"}], [])
        )
        hits = asyncio.run(provider.search("q", lang=["fr"], use_cache=False))
        self.assertEqual(len(hits), 1)
        self.assertEqual([h.url for h in provider.last_partial_hits], [hits[0].url])

    def test_malformed_urls_are_dropped_from_the_buffer(self):
        provider = self._provider()
        provider._fetch = mock.AsyncMock(  # type: ignore
            return_value=(
                [
                    {"url": "http:///go/v1/ads", "title": "pub"},
                    {"url": "https://a.example/1", "title": "A"},
                ],
                [],
            )
        )
        asyncio.run(provider.search("q", lang=["fr"], use_cache=False))
        self.assertEqual(
            [h.url for h in provider.last_partial_hits], ["https://a.example/1"]
        )


class SalvageHelperTests(unittest.TestCase):
    def test_provider_without_buffer_yields_nothing(self):
        class _Plain:
            name = "langsearch"

        self.assertEqual(
            bs_orch.UnifiedSearchOrchestrator._partial_hits_of(_Plain()), []
        )

    def test_buffer_is_copied_not_aliased(self):
        class _Buffered:
            name = "searxng"
            last_partial_hits = [_hit("https://a.example/1")]

        got = bs_orch.UnifiedSearchOrchestrator._partial_hits_of(_Buffered())
        got.append(_hit("https://b.example/2"))
        self.assertEqual(len(_Buffered.last_partial_hits), 1)


class PartialSearchTimeoutTests(unittest.TestCase):
    def test_carries_hits_and_stays_a_timeout(self):
        err = bs_orch.PartialSearchTimeout("coupé", hits=[_hit("https://a.example/1")])
        self.assertIsInstance(err, TimeoutError)
        self.assertEqual(len(err.hits), 1)

    def test_defaults_to_no_hits(self):
        self.assertEqual(bs_orch.PartialSearchTimeout("coupé").hits, [])


class WeightingTests(unittest.TestCase):
    def test_a_complete_list_beats_a_partial_one(self):
        complete = [_hit("https://good.example/1")]
        partial = [_hit("https://cut.example/1")]
        fused = rrf(
            [complete, partial],
            id_of=lambda h: h.url,
            weights=[1.0, bs_orch.PARTIAL_HIT_WEIGHT],
        )
        self.assertEqual(fused[0][0].url, "https://good.example/1")

    def test_partial_weight_is_low_but_not_zero(self):
        self.assertGreater(bs_orch.PARTIAL_HIT_WEIGHT, 0)
        self.assertLess(bs_orch.PARTIAL_HIT_WEIGHT, 1)


if __name__ == "__main__":
    unittest.main()
