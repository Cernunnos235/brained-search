"""Tests de la cascade sum_LLM/sel_LLM et de l'enveloppe des appels LLM.

Deux défauts mesurés en production sont couverts ici :

- trois tentatives à 30 s consommaient les 60 s de la synthèse avant qu'un
  modèle ne réponde : chaque tentative est désormais plafonnée, et un modèle
  lent cède la place au suivant ;
- le budget d'un appel (15 s pour sel_LLM) était mangé par la seule première
  tentative : l'enveloppe gagne un pas par repli disponible.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import config as bs_config  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.cascade import LLMCascade, attempts_of  # noqa: E402
from brained_search.models import SearchRequest, Trace  # noqa: E402


def _cascade(*steps, attempt_timeout_s: float = 15.0) -> LLMCascade:
    return LLMCascade(list(steps), attempt_timeout_s=attempt_timeout_s)


class _Silent:
    """Modèle muet : dépasse le plafond d'une tentative sans jamais répondre."""

    def __init__(self):
        self.calls = 0

    async def __call__(self, prompt: str) -> str:
        self.calls += 1
        await asyncio.sleep(30)
        return "trop tard"


class _Failing:
    def __init__(self, message: str = "404 model unavailable"):
        self.message = message
        self.calls = 0

    async def __call__(self, prompt: str) -> str:
        self.calls += 1
        raise RuntimeError(self.message)


class _Answering:
    def __init__(self, answer: str, sync: bool = False):
        self.answer = answer
        self.sync = sync
        self.calls = 0

    async def __call__(self, prompt: str) -> str:
        self.calls += 1
        return self.answer


class _Recording:
    """Étape qui enregistre les réglages de génération reçus."""

    def __init__(self, answer: str = "1"):
        self.answer = answer
        self.received: list[dict] = []

    async def __call__(self, prompt: str, **overrides) -> str:
        self.received.append(overrides)
        return self.answer


def _sync_answer(answer: str):
    """Étape synchrone, comme un modèle du pool ktem."""

    def _call(prompt: str) -> str:
        return answer

    return _call


class CascadeTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_silent_model_is_abandoned_for_the_next_one(self):
        silent, backup = _Silent(), _Answering("réponse du repli")
        chain = _cascade(
            ("primaire", silent), ("repli", backup), attempt_timeout_s=0.05
        )

        self.assertEqual(await chain("prompt"), "réponse du repli")
        self.assertEqual(silent.calls, 1)
        self.assertEqual(backup.calls, 1)

    async def test_a_failing_model_does_not_stop_the_chain(self):
        failing, backup = _Failing(), _Answering("ok")
        chain = _cascade(("primaire", failing), ("repli", backup))

        self.assertEqual(await chain("prompt"), "ok")
        self.assertEqual(failing.calls, 1)

    async def test_the_sync_step_runs_and_its_answer_wins(self):
        chain = _cascade(("primaire", _sync_answer("ok du pool")))

        self.assertEqual(await chain("prompt"), "ok du pool")

    async def test_a_chain_where_every_model_times_out_names_the_attempts(self):
        chain = _cascade(
            ("a", _Silent()), ("b", _Silent()), ("c", _Silent()), attempt_timeout_s=0.05
        )

        with self.assertRaises(asyncio.TimeoutError) as caught:
            await chain("prompt")
        # un TimeoutError nu n'a pas de texte : le message doit porter le
        # nombre de modèles essayés et le plafond, seule information utile
        self.assertIn("3 modèles", str(caught.exception))
        self.assertIn("0.05 s", str(caught.exception))

    async def test_the_last_failure_is_raised_when_it_is_not_a_timeout(self):
        chain = _cascade(("a", _Failing("429 saturé")))

        with self.assertRaises(RuntimeError) as caught:
            await chain("prompt")
        self.assertIn("429", str(caught.exception))

    async def test_a_per_call_attempt_budget_overrides_the_default(self):
        """Le plan de recherche garde son budget entier par modèle."""
        silent = _Silent()
        chain = _cascade(("primaire", silent), attempt_timeout_s=10.0)

        with self.assertRaises(asyncio.TimeoutError):
            await chain("prompt", attempt_timeout_s=0.05)

    async def test_attempts_counts_the_models_of_the_chain(self):
        chain = _cascade(("a", _Answering("x")), ("b", _Answering("y")))

        self.assertEqual(chain.attempts, 2)
        self.assertEqual(chain.labels(), ["a", "b"])
        self.assertEqual(attempts_of(chain), 2)
        # un appelable simple vaut une seule tentative
        self.assertEqual(attempts_of(_sync_answer("x")), 1)

    async def test_per_call_overrides_are_merged_over_the_preset_for_that_call(self):
        """La présélection retire le plafond : le plan garde celui du preset."""
        model = _Recording()
        chain = LLMCascade(
            [("modèle", model)],
            generation={"reasoning_effort": "high", "max_tokens": 4000},
        )

        # ``None`` remplace la valeur du preset pour cet appel : c'est le client
        # qui écarte ensuite la clé (aucun plafond envoyé)
        await chain("prompt", max_tokens=None, temperature=None)
        await chain("prompt")

        self.assertEqual(
            model.received,
            [
                {"reasoning_effort": "high", "max_tokens": None, "temperature": None},
                {"reasoning_effort": "high", "max_tokens": 4000},
            ],
        )

    async def test_a_numeric_override_replaces_the_preset_value(self):
        model = _Recording()
        chain = LLMCascade([("modèle", model)], generation={"max_tokens": 4000})

        await chain("prompt", max_tokens=800)

        self.assertEqual(model.received, [{"max_tokens": 800}])

    async def test_max_attempts_one_tries_a_single_model(self):
        """Un 429, un délai ou une réponse vide ne déclenchent pas un second modèle."""
        failing, backup = _Failing("429 saturé"), _Answering("ok")
        chain = _cascade(("primaire", failing), ("repli", backup))

        with self.assertRaises(RuntimeError):
            await chain("prompt", max_attempts=1)

        self.assertEqual(failing.calls, 1)
        self.assertEqual(backup.calls, 0)

    def test_the_default_attempt_timeout_covers_a_real_synthesis(self):
        """45 s : mesuré, un modèle de synthèse répond en ~30 s sur un gros prompt.

        À 15 s, le modèle principal (30,6 s mesurées) était éliminé avant sa
        réponse et la synthèse revenait systématiquement vide.
        """
        self.assertEqual(bs_config.DEFAULT_LLM_ATTEMPT_TIMEOUT_S, 45.0)
        self.assertEqual(LLMCascade().attempt_timeout_s, 45.0)


class LlmBudgetTests(unittest.IsolatedAsyncioTestCase):
    """Enveloppe d'un appel : budget de référence + un pas par repli."""

    def _orchestrator(self, step: float = 15.0) -> bs_orch.UnifiedSearchOrchestrator:
        return bs_orch.UnifiedSearchOrchestrator(
            bs_config.BrainedSearchConfig(
                search_provider=None,
                rag_backend=None,
                llm_attempt_timeout_s=step,
            )
        )

    def test_each_fallback_adds_one_attempt_to_the_envelope(self):
        orchestrator = self._orchestrator()
        chain = _cascade(("a", _Answering("x")), ("b", _Answering("y")))

        self.assertEqual(orchestrator._llm_budget(15.0, chain, lambda: 1000.0), 30.0)
        three = _cascade(
            ("a", _Answering("x")), ("b", _Answering("y")), ("c", _Answering("z"))
        )
        self.assertEqual(orchestrator._llm_budget(15.0, three, lambda: 1000.0), 45.0)

    def test_a_single_model_keeps_the_reference_budget(self):
        orchestrator = self._orchestrator()

        self.assertEqual(
            orchestrator._llm_budget(60.0, _sync_answer("x"), lambda: 1000.0), 60.0
        )

    def test_the_remaining_deadline_still_caps_the_envelope(self):
        orchestrator = self._orchestrator()
        chain = _cascade(
            ("a", _Answering("x")), ("b", _Answering("y")), ("c", _Answering("z"))
        )

        self.assertEqual(orchestrator._llm_budget(60.0, chain, lambda: 25.0), 25.0)

    def test_the_configured_step_is_used(self):
        orchestrator = self._orchestrator(step=5.0)
        chain = _cascade(("a", _Answering("x")), ("b", _Answering("y")))

        self.assertEqual(orchestrator._llm_budget(15.0, chain, lambda: 1000.0), 20.0)


class SynthesisEnvelopeTests(unittest.IsolatedAsyncioTestCase):
    """``_synthesize`` demande l'enveloppe calculée, et nomme un dépassement."""

    def _request(self) -> SearchRequest:
        return SearchRequest(
            brief="un brief suffisamment long pour passer la validation",
            keyword_sets=[["terme"]],
            sources=["web"],
        )

    def _settings(self, config: bs_config.BrainedSearchConfig):
        request = self._request()
        return bs_orch.effective_settings(
            request, bs_config.PROFILES["balanced"], config
        )

    async def test_the_synthesis_envelope_covers_every_fallback(self):
        seen: dict = {}

        async def _fake_synthesize(
            llm1, brief, passages, *, output, timeout_s, next_sets=0, quota_mode="light"
        ):
            seen["timeout_s"] = timeout_s
            seen["next_sets"] = next_sets
            return {"answer": "ok"}

        chain = _cascade(
            ("a", _Answering("x")), ("b", _Answering("y")), ("c", _Answering("z"))
        )
        config = bs_config.BrainedSearchConfig(
            llm1=chain, search_provider=None, rag_backend=None
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        settings = self._settings(config)

        with unittest.mock.patch.object(bs_orch, "synthesize", _fake_synthesize):
            await orchestrator._synthesize(
                self._request(), settings, [], [], Trace(), lambda: 1000.0
            )

        # 60 s de référence + 2 replis x 45 s (pas par défaut)
        self.assertEqual(seen["timeout_s"], 150.0)
        # profil ``balanced`` : pas de second tour, donc aucune demande d'ensembles
        self.assertEqual(seen["next_sets"], 0)

    async def test_a_silent_chain_reports_a_deadline_and_the_attempt_count(self):
        chain = _cascade(
            ("a", _Silent()), ("b", _Silent()), ("c", _Silent()), attempt_timeout_s=0.05
        )
        config = bs_config.BrainedSearchConfig(
            llm1=chain, search_provider=None, rag_backend=None
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        settings = self._settings(config)
        errors: list = []

        (
            answer,
            claims,
            contradictions,
            missing,
            _coverage,
        ) = await orchestrator._synthesize(
            self._request(), settings, [], errors, Trace(), lambda: 1000.0
        )

        self.assertEqual(answer, "")
        self.assertEqual(errors[0].stage, "synthesis")
        self.assertIn("synthesis timeout exceeded", errors[0].error)
        self.assertIn("3 model", errors[0].error)
        # le message ne doit jamais être vide ni réduit au nom de la classe
        self.assertNotEqual(errors[0].error, "TimeoutError")
        self.assertTrue(missing and "timeout exceeded" in missing[0])


if __name__ == "__main__":
    unittest.main()
