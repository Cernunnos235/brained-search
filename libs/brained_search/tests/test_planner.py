"""Tests du plan de recherche déduit du brief par sel_LLM (planner).

Couverture :
- un plan complet est lu tel quel (requêtes, langues, fraîcheur, catégorie) ;
- les formes que rendent les petits modèles sont tolérées (fences Markdown,
  requêtes en chaîne à virgules, noms de langues, alias de fraîcheur) ;
- les bornes du contrat sont appliquées (4 requêtes, 8 termes, 3 langues) ;
- une réponse inexploitable rend ``None`` : l'interface redemande les mots-clés ;
- le module reste hors du serveur MCP (port 8765) : ses clients choisissent
  leurs requêtes explicitement, aucun plan n'y est déduit.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import planner  # noqa: E402
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.models import MAX_LANGUAGES, MAX_TERMS_PER_SET  # noqa: E402
from brained_search.orchestrator import UnifiedSearchOrchestrator  # noqa: E402
from brained_search.planner import (  # noqa: E402
    MAX_QUERIES,
    ResearchPlan,
    parse_plan,
    plan_research,
)


class ParsePlanTest(unittest.TestCase):
    """Lecture de la sortie JSON de sel_LLM."""

    def test_full_plan(self):
        raw = """{
          "queries": [["hybrid RAG", "BM25"], ["RRF", "fusion"]],
          "lang": ["fr", "en"],
          "freshness": "month",
          "category": "science"
        }"""
        plan = parse_plan(raw)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.keyword_sets, [["hybrid RAG", "BM25"], ["RRF", "fusion"]])
        self.assertEqual(plan.lang, ["fr", "en"])
        self.assertEqual(plan.freshness, "month")
        self.assertEqual(plan.categories, ["science"])

    def test_tolerates_markdown_fences_and_comma_strings(self):
        raw = """Voici le plan :
```json
{"queries": ["kotaemon, hybride", "  RRF , fusion "], "lang": "fr, en, de, it",
 "freshness": "last 7 days", "categories": ["news", "science"]}
```"""
        plan = parse_plan(raw)
        self.assertIsNotNone(plan)
        self.assertEqual(
            plan.keyword_sets, [["kotaemon", "hybride"], ["RRF", "fusion"]]
        )
        # borné au nombre de langues qu'une requête peut interroger
        self.assertEqual(plan.lang, ["fr", "en", "de"][:MAX_LANGUAGES])
        # alias de fraîcheur accepté, une seule catégorie retenue
        self.assertEqual(plan.freshness, "week")
        self.assertEqual(plan.categories, ["news"])

    def test_language_names_and_quotes(self):
        raw = '{"queries": [["\\"RAG hybride\\""]], "lang": ["French", "English"]}'
        plan = parse_plan(raw)
        self.assertEqual(plan.keyword_sets, [["RAG hybride"]])
        self.assertEqual(plan.lang, ["fr", "en"])

    def test_unknown_values_are_dropped(self):
        raw = (
            '{"queries": [["a"]], "lang": ["xx", "klingon"],'
            ' "freshness": "eternity", "category": "images"}'
        )
        plan = parse_plan(raw)
        self.assertEqual(plan.lang, [])
        self.assertIsNone(plan.freshness)
        self.assertEqual(plan.categories, [])

    def test_bounded_queries_and_terms(self):
        queries = [[f"terme{i}"] for i in range(MAX_QUERIES + 3)]
        plan = parse_plan(json.dumps({"queries": queries}))
        self.assertEqual(len(plan.keyword_sets), MAX_QUERIES)
        terms = [f"t{i}" for i in range(MAX_TERMS_PER_SET + 4)]
        plan = parse_plan(json.dumps({"queries": [terms]}))
        self.assertEqual(len(plan.keyword_sets[0]), MAX_TERMS_PER_SET)

    def test_duplicates_are_removed(self):
        raw = '{"queries": [["RAG", "rag"], ["RAG"]]}'
        plan = parse_plan(raw)
        self.assertEqual(plan.keyword_sets, [["RAG"]])

    def test_no_usable_query_is_rejected(self):
        self.assertIsNone(parse_plan(""))
        self.assertIsNone(parse_plan("pas de json"))
        self.assertIsNone(parse_plan('{"queries": []}'))
        self.assertIsNone(parse_plan('{"queries": [["  "]], "lang": ["fr"]}'))


class PlanResearchTest(unittest.TestCase):
    """Appel sel_LLM : prompt, plan rendu, et raison d'un échec."""

    def test_no_llm2(self):
        plan, reason = asyncio.run(plan_research(None, "un brief assez long"))
        self.assertIsNone(plan)
        self.assertEqual(reason, "no sel_LLM configured")

    def test_empty_brief(self):
        calls: list[str] = []

        def llm(prompt: str) -> str:
            calls.append(prompt)
            return '{"queries": [["a"]]}'

        plan, reason = asyncio.run(plan_research(llm, "   "))
        self.assertIsNone(plan)
        self.assertEqual(reason, "empty brief")
        self.assertEqual(calls, [])

    def test_prompt_announces_the_contract(self):
        prompts: list[str] = []

        def llm(prompt: str) -> str:
            prompts.append(prompt)
            return (
                '{"queries": [["a"], ["b"]], "lang": ["fr"], '
                '"freshness": "week", "category": "news"}'
            )

        plan, reason = asyncio.run(
            plan_research(llm, "Actualité du RAG hybride en France")
        )
        self.assertEqual(reason, "")
        self.assertIsInstance(plan, ResearchPlan)
        self.assertEqual(plan.keyword_sets, [["a"], ["b"]])
        self.assertEqual(plan.lang, ["fr"])
        self.assertEqual(plan.freshness, "week")
        self.assertEqual(plan.categories, ["news"])
        prompt = prompts[0]
        self.assertIn("Actualité du RAG hybride en France", prompt)
        self.assertIn(str(planner.MIN_QUERIES), prompt)
        self.assertIn(str(planner.MAX_QUERIES), prompt)
        for category in planner.PLAN_CATEGORIES:
            self.assertIn(category, prompt)

    def test_invalid_answer_reports_the_output(self):
        plan, reason = asyncio.run(plan_research(lambda _p: "bavardage", "brief"))
        self.assertIsNone(plan)
        self.assertIn("not a usable plan", reason)
        self.assertIn("bavardage", reason)
        plan, reason = asyncio.run(plan_research(lambda _p: '{"queries": []}', "brief"))
        self.assertIsNone(plan)
        self.assertIn("not a usable plan", reason)

    def test_llm_error_is_reported(self):
        def boom(_prompt: str) -> str:
            raise RuntimeError("quota")

        plan, reason = asyncio.run(plan_research(boom, "brief"))
        self.assertIsNone(plan)
        self.assertIn("quota", reason)

    def test_timeout_is_reported_with_its_budget(self):
        async def slow(_prompt: str) -> str:
            await asyncio.sleep(5)
            return '{"queries": [["a"]]}'

        plan, reason = asyncio.run(plan_research(slow, "brief", timeout_s=0.05))
        self.assertIsNone(plan)
        self.assertIn("no answer within", reason)

    def test_default_budget_outlives_the_llm2_search_budget(self):
        """Le plan a son propre budget : 45 s par défaut, pas les 15 s de sel_LLM."""
        self.assertEqual(BrainedSearchConfig().plan_timeout_s, 45.0)
        self.assertLess(BrainedSearchConfig().llm2_timeout_s, 45.0)

    def test_plan_budget_reads_the_environment(self):
        with mock.patch.dict(os.environ, {"BRAINED_PLAN_TIMEOUT_S": "90"}):
            self.assertEqual(BrainedSearchConfig().plan_timeout_s, 90.0)


class PlanHelpersTest(unittest.TestCase):
    """Résumé et forme « une requête par ligne » du plan."""

    def test_summary_and_keyword_text(self):
        plan = ResearchPlan(
            keyword_sets=[["hybrid RAG", "BM25"], ["RRF"]],
            lang=["fr"],
            freshness="week",
            categories=["news"],
        )
        self.assertEqual(plan.keyword_text(), "hybrid RAG, BM25\nRRF")
        summary = plan.summary()
        self.assertIn("queries: hybrid RAG, BM25 | RRF", summary)
        self.assertIn("lang: fr", summary)
        self.assertIn("freshness: week", summary)
        self.assertIn("category: news", summary)

    def test_summary_defaults(self):
        summary = ResearchPlan(keyword_sets=[["a"]]).summary()
        self.assertIn("freshness: any", summary)
        self.assertIn("category: general", summary)


class ResolveLLM2Test(unittest.TestCase):
    """L'interface planifie avec le sel_LLM de la requête (nom + replis)."""

    def test_named_model_wins(self):
        seen: list[tuple] = []

        def resolver(name, role, fallbacks, sel=None):
            seen.append((name, role, fallbacks, sel))
            return lambda prompt: "réponse"

        orchestrator = UnifiedSearchOrchestrator(
            BrainedSearchConfig(llm2=lambda prompt: "défaut", llm_resolver=resolver)
        )
        llm2 = orchestrator.resolve_llm2(
            "petit-modèle", [{"provider": "openrouter", "model": "x"}]
        )
        self.assertEqual(
            seen,
            [
                (
                    "petit-modèle",
                    "llm2",
                    [{"provider": "openrouter", "model": "x"}],
                    None,
                )
            ],
        )
        self.assertEqual(llm2("peu importe"), "réponse")

    def test_sel_settings_reach_the_resolver(self):
        """Un preset (raisonnement, plafonds) suit la résolution du modèle."""
        from brained_search.llm2 import SelLLMSettings

        seen: list = []

        def resolver(name, role, fallbacks, sel=None):
            seen.append(sel)
            return lambda prompt, **kwargs: "réponse"

        orchestrator = UnifiedSearchOrchestrator(
            BrainedSearchConfig(llm2=lambda prompt: "défaut", llm_resolver=resolver)
        )
        sel = SelLLMSettings(reasoning="high", max_output_tokens=800)
        orchestrator.resolve_llm2("petit-modèle", [], sel)

        self.assertEqual(seen, [sel])
        self.assertEqual(
            sel.generation_kwargs(), {"reasoning_effort": "high", "max_tokens": 800}
        )

    def test_a_disabled_reasoning_is_sent_as_openrouter_syntax(self):
        """``disabled`` demande explicitement aucun raisonnement, ``off`` rien."""
        from brained_search.llm2 import SelLLMSettings

        self.assertEqual(
            SelLLMSettings(reasoning="disabled").generation_kwargs(),
            {"reasoning": {"enabled": False}},
        )
        self.assertEqual(SelLLMSettings(reasoning="off").generation_kwargs(), {})

    def test_falls_back_to_configuration(self):
        default = lambda prompt: "défaut"  # noqa: E731
        orchestrator = UnifiedSearchOrchestrator(BrainedSearchConfig(llm2=default))
        self.assertIs(orchestrator.resolve_llm2("modèle", []), default)

    def test_resolver_returning_none_keeps_default(self):
        default = lambda prompt: "défaut"  # noqa: E731
        orchestrator = UnifiedSearchOrchestrator(
            BrainedSearchConfig(llm2=default, llm_resolver=lambda *a: None)
        )
        self.assertIs(orchestrator.resolve_llm2("modèle", []), default)

    def test_sel_llm_settings_merge_request_over_configuration(self):
        """Réglages d'appel : la requête (preset) l'emporte, sinon la config."""
        from brained_search.models import SearchOptions, SearchRequest

        orchestrator = UnifiedSearchOrchestrator(
            BrainedSearchConfig(
                llm2_system_prompt="consigne de la config",
                llm2_reasoning="low",
                llm2_max_input_tokens=1000,
                llm2_max_output_tokens=200,
            )
        )
        request = SearchRequest(
            brief="Un brief suffisamment long pour valider la requête.",
            keyword_sets=[["test"]],
            options=SearchOptions(
                llm2_reasoning="high",
                # un plafond explicitement nul veut dire « aucun plafond » : il
                # ne retombe pas sur la valeur de la configuration
                llm2_max_output_tokens=0,
            ),
        )

        sel = orchestrator.sel_llm_settings(request)

        self.assertEqual(sel.system_prompt, "consigne de la config")
        self.assertEqual(sel.reasoning, "high")
        self.assertEqual(sel.max_input_tokens, 1000)
        self.assertEqual(sel.max_output_tokens, 0)
        self.assertEqual(sel.generation_kwargs(), {"reasoning_effort": "high"})


class GuiOnlyTest(unittest.TestCase):
    """Le plan est un réglage d'interface : le serveur MCP ne le cite jamais."""

    def test_mcp_server_does_not_plan(self):
        source = (
            Path(__file__).resolve().parents[1] / "brained_search" / "mcp_server.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("planner", source)
        self.assertNotIn("plan_research", source)


if __name__ == "__main__":
    unittest.main()
