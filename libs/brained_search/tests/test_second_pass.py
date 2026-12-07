"""Second tour piloté par sum_LLM et borné par le réglage d'usage (4.md §4.34).

Demande : « pour l'outil deep search, sum_LLM doit, après avoir fait son
travail, dire s'il a suffisamment d'informations par rapport au brief ; si non
il écrit des ensembles de mots-clés, et c'est ici que l'option Light use /
Frequent use agit ».

Ce que ces tests protègent :

- sum_LLM juge le brief **couvert** → aucun second tour (au lieu de relancer
  sur des manques de forme) ;
- sum_LLM juge le brief **non couvert** → ses ensembles de mots-clés partent
  tels quels, par la voie groupée, donc avec le routage langue × catégorie ;
- `light` garde tous les ensembles et peut payer ; `frequent` n'en garde que
  :data:`SECOND_PASS_SETS_FREQUENT` et n'ouvre **aucun** fournisseur à quota ;
- un sum_LLM muet sur la couverture garde le comportement historique (manques →
  sel_LLM), tracé dans `trace.tokens["second_pass"]`.
"""

from __future__ import annotations

import json
import unittest
from unittest import mock

from brained_search import config as bs_config
from brained_search import orchestrator as bs_orch
from brained_search.llm1 import SECOND_PASS_SETS_FREQUENT, SECOND_PASS_SETS_LIGHT
from brained_search.models import SearchOptions, SearchRequest
from brained_search.providers.base import SearchHit


def _request(**options) -> SearchRequest:
    return SearchRequest(
        brief="coût réel et limites du RAG hybride en production interne",
        keyword_sets=[["RAG hybride"]],
        sources=["web"],
        profile="deep_brained_search",
        options=SearchOptions(**options),
    )


class _Provider:
    name = "fake"

    def __init__(self):
        self.calls: list[str] = []
        self.kwargs: list[dict] = []

    async def search(self, query, *, max_results=20, **kwargs):
        self.calls.append(query)
        self.kwargs.append(kwargs)
        return [
            SearchHit(
                title=query,
                url=f"https://{abs(hash(query)) % 10**6}.example/page",
                snippet=f"extrait {query}",
                engine="brave",
            )
        ]


async def _scrape(urls, **kwargs):
    """Un passage par URL : le second tour doit pouvoir re-synthétiser."""
    return (
        [
            {
                "text": f"passage de {url} sur le coût du RAG hybride",
                "url": url,
                "title": "page",
                "date": None,
            }
            for url in urls
        ],
        [],
    )


def _llm1(answers: list[dict]):
    """sum_LLM simulé : une réponse par appel, la dernière étant répétée."""
    prompts: list[str] = []
    queue = list(answers)

    def call(prompt: str) -> str:
        prompts.append(prompt)
        payload = queue.pop(0) if len(queue) > 1 else queue[0]
        return json.dumps(payload)

    call.prompts = prompts  # type: ignore[attr-defined]
    return call


def _sel_llm(prompt: str) -> str:
    """sel_LLM : aucune URL retenue, aucune variante, aucune requête de manque."""
    return json.dumps({"selected": [], "rejected": [], "variants": [], "queries": []})


def _spy_paid_allowed(orchestrator) -> list:
    """Note la valeur de ``paid_web`` à chaque fois que le quota est interrogé."""
    seen: list = []
    original = orchestrator.paid_allowed

    def spy(opts):
        seen.append(getattr(opts, "paid_web", None))
        return original(opts)

    orchestrator.paid_allowed = spy
    return seen


class SecondPassTests(unittest.IsolatedAsyncioTestCase):
    def _orchestrator(self, provider, llm1, **config_kwargs):
        config = bs_config.BrainedSearchConfig(
            search_provider=provider, llm1=llm1, llm2=_sel_llm, **config_kwargs
        )
        return bs_orch.UnifiedSearchOrchestrator(config)

    async def _research(self, orchestrator, request):
        with mock.patch.object(bs_orch, "scrape_urls", _scrape):
            return await orchestrator.research(request)

    async def test_a_covered_brief_skips_the_second_pass(self):
        provider = _Provider()
        llm1 = _llm1(
            [
                {
                    "answer": "réponse suffisante",
                    "sufficient": True,
                    "missing": ["formulation à préciser"],
                }
            ]
        )
        orchestrator = self._orchestrator(provider, llm1)
        result = await self._research(orchestrator, _request())

        # un seul tour de recherche : la requête demandée, rien d'autre
        self.assertEqual(provider.calls, ["RAG hybride"])
        self.assertEqual(
            result.trace.tokens["second_pass"]["skipped"], "sum_LLM brief couvert"
        )
        # le prompt a bien demandé le jugement de couverture
        self.assertIn("couverture du brief", llm1.prompts[0])
        self.assertIn("mots-clés", llm1.prompts[0])

    async def test_sum_llm_keyword_sets_drive_the_second_pass(self):
        provider = _Provider()
        llm1 = _llm1(
            [
                {
                    "answer": "première réponse partielle",
                    "sufficient": False,
                    "gaps": ["le coût réel n'est pas dans les passages"],
                    "next_sets": [
                        {
                            "keywords": ["coût", "RAG hybride"],
                            "language": "fr",
                            "category": "general",
                        },
                        {
                            "keywords": ["hybrid retrieval cost"],
                            "language": "en",
                            "category": "it",
                        },
                    ],
                },
                {"answer": "réponse complète", "sufficient": True},
            ]
        )
        orchestrator = self._orchestrator(provider, llm1)
        result = await self._research(orchestrator, _request())

        self.assertEqual(
            provider.calls,
            ["RAG hybride", "coût RAG hybride", "hybrid retrieval cost"],
        )
        # la voie groupée applique le routage langue × catégorie : le moteur
        # anglais du groupe anglais n'est pas celui du groupe français
        engines = [kwargs["engines"] for kwargs in provider.kwargs]
        self.assertEqual(engines[1], ["brave"], "groupe français")
        # l'index des moteurs est global : le 2ᵉ ensemble tombe sur le 2ᵉ moteur
        # ``it`` en anglais : github et stackoverflow sont servis par leur API
        # (§4.39), l'instance ne garde que le moteur suivant de la liste
        self.assertEqual(engines[2], ["wikipedia"], "catégorie it, en anglais")
        self.assertEqual(provider.kwargs[1]["lang"], ["fr"])
        self.assertEqual(provider.kwargs[2]["lang"], ["en"])
        self.assertEqual(result.trace.tokens["second_pass"]["origin"], "sum_LLM")
        self.assertEqual(result.trace.tokens["second_pass"]["sets"], 2)
        self.assertEqual(result.answer, "réponse complète")

    async def test_frequent_usage_keeps_fewer_sets_and_never_pays(self):
        provider = _Provider()
        sets = [
            {"keywords": [f"angle {i}"], "language": "fr", "category": "general"}
            for i in range(4)
        ]
        llm1 = _llm1(
            [
                {"answer": "partiel", "sufficient": False, "next_sets": sets},
                {"answer": "final", "sufficient": True},
            ]
        )
        orchestrator = self._orchestrator(provider, llm1)
        seen_paid = _spy_paid_allowed(orchestrator)

        result = await self._research(orchestrator, _request(quota_mode="frequent"))

        # quatre ensembles écrits, deux utilisés : les autres ne sont pas lancés
        self.assertEqual(len(provider.calls), 1 + SECOND_PASS_SETS_FREQUENT)
        self.assertEqual(provider.calls[1:], ["angle 0", "angle 1"])
        # le prompt annonce le quota comme indisponible
        self.assertIn("ne seront **pas** réutilisés", llm1.prompts[0])
        self.assertEqual(result.trace.tokens["second_pass"]["paid_web"], False)
        self.assertIn(False, seen_paid, "le second tour ne sollicite aucun quota")

    async def test_light_usage_keeps_every_set_the_model_wrote(self):
        provider = _Provider()
        sets = [
            {"keywords": [f"angle {i}"], "language": "en", "category": "general"}
            for i in range(4)
        ]
        llm1 = _llm1(
            [
                {"answer": "partiel", "sufficient": False, "next_sets": sets},
                {"answer": "final", "sufficient": True},
            ]
        )
        orchestrator = self._orchestrator(provider, llm1)
        seen_paid = _spy_paid_allowed(orchestrator)

        result = await self._research(orchestrator, _request(quota_mode="light"))

        self.assertEqual(len(provider.calls), 1 + SECOND_PASS_SETS_LIGHT)
        self.assertEqual(SECOND_PASS_SETS_LIGHT, 4)
        self.assertEqual(result.trace.tokens["second_pass"]["paid_web"], True)
        self.assertNotIn(False, seen_paid)

    async def test_bad_sets_are_dropped_not_searched(self):
        provider = _Provider()
        llm1 = _llm1(
            [
                {
                    "answer": "partiel",
                    "sufficient": False,
                    "next_sets": [
                        {"keywords": [], "language": "fr"},
                        {"keywords": ["ok"], "language": "en&&format=json"},
                        {
                            "keywords": ["requête valide"],
                            "language": "fr",
                            "category": "inconnue",
                        },
                    ],
                },
                {"answer": "final", "sufficient": True},
            ]
        )
        orchestrator = self._orchestrator(provider, llm1)
        result = await self._research(orchestrator, _request())

        # seul l'ensemble valide part, et sa catégorie inconnue est ramenée à
        # ``general`` plutôt que d'inventer une catégorie
        self.assertEqual(provider.calls, ["RAG hybride", "requête valide"])
        self.assertEqual(result.trace.tokens["second_pass"]["sets"], 1)

    async def test_a_silent_model_keeps_the_historical_followup(self):
        provider = _Provider()
        llm1 = _llm1(
            [
                {"answer": "partiel", "missing": ["il manque le coût réel du RRF"]},
                {"answer": "final"},
            ]
        )
        orchestrator = self._orchestrator(provider, llm1)
        result = await self._research(orchestrator, _request())

        self.assertEqual(len(provider.calls), 2, provider.calls)
        self.assertEqual(result.trace.tokens["second_pass"]["origin"], "sel_LLM")
        self.assertIsNone(result.trace.tokens["coverage"]["sufficient"])


if __name__ == "__main__":
    unittest.main()
