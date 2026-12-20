"""Relais payants « hedged » et jitter du cooldown de SearXNG.

Deux réglages de latence, sans réseau :

- :data:`brained_search.orchestrator.PAID_HEDGE_DELAY_S` : au bout de ce délai
  sans réponse, le relais payant suivant part **en parallèle** ; le premier
  relais qui répond **réussit** est retenu, l'autre est annulé. Un relais qui
  répond dans le délai ne coûte donc jamais un second appel, et ``0`` rend la
  chaîne strictement sérielle (comportement d'avant).
- ``ENGINE_COOLDOWN_JITTER`` : une suspension de moteur SearXNG dure le
  cooldown ±10 %, pour que des moteurs suspendus ensemble ne reviennent pas
  tous à la même seconde.
"""

from __future__ import annotations

import asyncio
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.providers.base import SearchHit  # noqa: E402
from brained_search.providers.searxng import (  # noqa: E402
    ENGINE_COOLDOWN_JITTER,
    SearXNGProvider,
)

FAILURE = RuntimeError("decodo est en panne")
FAILED_NAME = "decodo"


class FakeRelay:
    """Relais payant simulé : délai, panne ou hits, et trace des appels."""

    def __init__(self, name, *, hits=None, delay=0.0, error=None):
        self.name = name
        self.hits = list(hits or [])
        self.delay = delay
        self.error = error
        self.calls = 0
        self.cancelled = False
        self.started_at: float | None = None
        self.finished_at: float | None = None

    async def search(self, query, **kwargs):
        self.calls += 1
        self.started_at = time.monotonic()
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        finally:
            self.finished_at = time.monotonic()
        if self.error is not None:
            raise self.error
        return [
            SearchHit(title=h.title, url=h.url, engine=self.name) for h in self.hits
        ]


def _hits(url: str) -> list[SearchHit]:
    return [SearchHit(title="T", url=url)]


def _orchestrator() -> bs_orch.UnifiedSearchOrchestrator:
    return bs_orch.UnifiedSearchOrchestrator(BrainedSearchConfig())


async def _relay(orchestrator, relays, delay_s):
    """Appelle ``_relay_paid_call`` avec le délai de hedge demandé."""
    errors: list = []
    with mock.patch.object(bs_orch, "PAID_HEDGE_DELAY_S", delay_s):
        hits, name = await orchestrator._relay_paid_call(
            "rag hybride", {}, relays, errors, FAILED_NAME, FAILURE
        )
    return hits, name, errors


class HedgedRelayTests(unittest.IsolatedAsyncioTestCase):
    """Le second relais part après le délai, jamais avant."""

    async def test_a_hung_relay_is_hedged_and_cancelled(self):
        first = FakeRelay("reefapi", delay=30.0)
        second = FakeRelay("keenable", hits=_hits("https://k.example/1"))
        started = time.monotonic()

        with self.assertLogs("brained_search.orchestrator", level="DEBUG") as logs:
            hits, name, errors = await _relay(
                _orchestrator(), [("reefapi", first), ("keenable", second)], 0.1
            )
        elapsed = time.monotonic() - started

        self.assertTrue(any("hedge" in line for line in logs.output))
        self.assertEqual(name, "keenable")
        self.assertEqual([h.url for h in hits], ["https://k.example/1"])
        self.assertEqual(first.calls, 1)
        self.assertEqual(second.calls, 1)
        self.assertTrue(first.cancelled)
        self.assertGreaterEqual(elapsed, 0.1)
        self.assertLess(elapsed, 1.0)
        # le relais annulé n'a pas échoué : seule la panne d'origine est nommée
        self.assertEqual([e.target for e in errors], ["rag hybride [decodo]"])
        relay_error = errors[0]
        self.assertIn("relais keenable", relay_error.error)

    async def test_a_quick_first_relay_never_calls_the_second(self):
        first = FakeRelay("reefapi", hits=_hits("https://r.example/1"))
        second = FakeRelay("keenable", hits=_hits("https://k.example/1"))

        hits, name, errors = await _relay(
            _orchestrator(), [("reefapi", first), ("keenable", second)], 0.5
        )

        self.assertEqual(name, "reefapi")
        self.assertEqual([h.url for h in hits], ["https://r.example/1"])
        self.assertEqual(second.calls, 0)
        self.assertFalse(second.cancelled)
        self.assertEqual(errors[0].target, "rag hybride [decodo]")

    async def test_an_immediate_failure_falls_through_to_the_next_relay(self):
        first = FakeRelay("reefapi", error=RuntimeError("clé révoquée"))
        second = FakeRelay("keenable", hits=_hits("https://k.example/1"))

        hits, name, errors = await _relay(
            _orchestrator(), [("reefapi", first), ("keenable", second)], 0.5
        )

        self.assertEqual(name, "keenable")
        self.assertEqual([h.url for h in hits], ["https://k.example/1"])
        self.assertEqual(first.calls, 1)
        self.assertEqual(second.calls, 1)
        targets = [e.target for e in errors]
        self.assertIn("rag hybride [reefapi]", targets)
        self.assertIn("rag hybride [decodo]", targets)

    async def test_a_relay_that_fails_after_the_hedge_keeps_the_other(self):
        first = FakeRelay("reefapi", error=RuntimeError("5xx"), delay=0.2)
        second = FakeRelay("keenable", hits=_hits("https://k.example/1"), delay=0.3)

        hits, name, errors = await _relay(
            _orchestrator(), [("reefapi", first), ("keenable", second)], 0.05
        )

        # le hedge est lancé, le premier échoue, le second répond : il gagne
        self.assertEqual(name, "keenable")
        self.assertEqual(second.calls, 1)
        self.assertIn("rag hybride [reefapi]", [e.target for e in errors])

    async def test_no_relay_answer_returns_empty(self):
        first = FakeRelay("reefapi", error=RuntimeError("5xx"))
        second = FakeRelay("keenable", error=RuntimeError("quota"))

        hits, name, errors = await _relay(
            _orchestrator(), [("reefapi", first), ("keenable", second)], 0.05
        )

        self.assertEqual((hits, name), ([], ""))
        self.assertEqual(
            [e.target for e in errors],
            ["rag hybride [reefapi]", "rag hybride [keenable]"],
        )


class SerialRelayTests(unittest.IsolatedAsyncioTestCase):
    """``PAID_HEDGE_DELAY_S == 0`` : la chaîne sérielle d'avant."""

    async def test_zero_delay_calls_the_second_only_after_the_first_failed(self):
        first = FakeRelay("reefapi", error=RuntimeError("5xx"), delay=0.1)
        second = FakeRelay("keenable", hits=_hits("https://k.example/1"))

        hits, name, _errors = await _relay(
            _orchestrator(), [("reefapi", first), ("keenable", second)], 0
        )

        self.assertEqual(name, "keenable")
        self.assertEqual(second.calls, 1)
        self.assertGreaterEqual(second.started_at, first.finished_at)

    async def test_a_single_relay_is_not_hedged(self):
        only = FakeRelay("reefapi", hits=_hits("https://r.example/1"))

        hits, name, _errors = await _relay(_orchestrator(), [("reefapi", only)], 0.05)

        self.assertEqual(name, "reefapi")
        self.assertEqual(only.calls, 1)


class CooldownJitterTests(unittest.TestCase):
    """Une suspension dure le cooldown ±10 %, tirée à chaque fois."""

    def test_suspension_stays_within_ten_percent(self):
        provider = SearXNGProvider("http://searxng:8080", engine_cooldown_s=100.0)
        durations = []
        for index in range(25):
            provider._note_unresponsive([(f"engine{index}", "timeout")])
            until = provider._suspended_until[f"engine{index}"]
            durations.append(until - time.monotonic())

        for duration in durations:
            self.assertGreaterEqual(
                duration, 100.0 * (1 - ENGINE_COOLDOWN_JITTER) - 0.5
            )
            self.assertLessEqual(duration, 100.0 * (1 + ENGINE_COOLDOWN_JITTER) + 0.5)
        # les tirages ne sont pas tous identiques : le troupeau est dispersé
        self.assertGreater(len({round(d, 6) for d in durations}), 1)

    def test_engines_suspended_together_do_not_return_together(self):
        provider = SearXNGProvider("http://searxng:8080", engine_cooldown_s=3600.0)
        provider._note_unresponsive([("arxiv", "403"), ("brave", "timeout")])

        arxiv = provider._suspended_until["arxiv"]
        brave = provider._suspended_until["brave"]
        self.assertNotEqual(arxiv, brave)
        self.assertLess(abs(arxiv - brave), 3600.0 * 2 * ENGINE_COOLDOWN_JITTER)


if __name__ == "__main__":
    unittest.main()
