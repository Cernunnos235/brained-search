"""Tests du client MCP « en processus » (brained_search.mcp_local).

Ces tests vérifient le contrat de parité : ce que les agents du Chat lisent et
appellent doit être exactement ce qu'un client MCP obtient de l'endpoint — mêmes
noms, mêmes descriptions, mêmes schémas, mêmes erreurs — sans redéclaration.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.mcp_local import call_tool, list_tools  # noqa: E402
from brained_search.mcp_server import create_server  # noqa: E402
from brained_search.models import SearchResult  # noqa: E402

try:  # pragma: no cover - dépend de l'extra `mcp`
    import mcp  # noqa: F401

    HAVE_MCP = True
except ImportError:  # pragma: no cover
    HAVE_MCP = False


class _FakeOrchestrator:
    """Orchestrateur minimal : ce que `create_server` utilise réellement."""

    def __init__(self) -> None:
        self.config = BrainedSearchConfig()
        self.last_passages: dict = {}
        self.requests: list = []

    async def research(self, request):
        self.requests.append(request)
        return SearchResult(answer="synthèse", claims=[], passages=[])

    async def research_raw(self, request):
        self.requests.append(request)
        return SearchResult(answer="extraits", claims=[], passages=[])


@unittest.skipUnless(HAVE_MCP, "paquet mcp absent (extra 'mcp')")
class SurfaceParityTests(unittest.IsolatedAsyncioTestCase):
    async def test_specs_are_the_server_tools_list(self):
        server = create_server(_FakeOrchestrator())
        specs = list_tools(server)
        published = await server.list_tools()

        self.assertEqual(
            [spec.name for spec in specs], [tool.name for tool in published]
        )
        for spec, tool in zip(specs, published):
            self.assertEqual(spec.description, tool.description)
            self.assertEqual(spec.parameters, tool.inputSchema)

    async def test_selection_limits_the_surface(self):
        server = create_server(_FakeOrchestrator(), tools={"fast_search", "get_source"})
        self.assertEqual(
            [spec.name for spec in list_tools(server)], ["fast_search", "get_source"]
        )

    async def test_openai_schema_wraps_the_parameters(self):
        server = create_server(_FakeOrchestrator())
        spec = next(
            spec for spec in list_tools(server) if spec.name == "brained_search"
        )
        schema = spec.openai_schema()

        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["name"], "brained_search")
        self.assertEqual(schema["function"]["description"], spec.description)
        self.assertEqual(schema["function"]["parameters"], spec.parameters)


@unittest.skipUnless(HAVE_MCP, "paquet mcp absent (extra 'mcp')")
class CallTests(unittest.IsolatedAsyncioTestCase):
    async def test_call_reaches_the_same_execution_path(self):
        orchestrator = _FakeOrchestrator()
        server = create_server(orchestrator)
        result = call_tool(
            server,
            "fast_search",
            {"brief": "délai SearXNG", "keyword_sets": [{"keywords": ["searxng"]}]},
        )

        self.assertFalse(result.is_error)
        self.assertEqual(len(orchestrator.requests), 1)
        self.assertEqual(orchestrator.requests[0].keyword_sets, [["searxng"]])
        payload = json.loads(result.text)
        # recherche brute : les passages sont la réponse, sans texte recopié,
        # sans trace ni écho de la requête (voir mcp_server.llm_payload)
        self.assertIn("passages", payload)
        self.assertNotIn("answer", payload)
        self.assertNotIn("trace", payload)

    async def test_result_is_the_text_a_client_receives(self):
        server = create_server(_FakeOrchestrator())
        result = call_tool(server, "settings")

        self.assertFalse(result.is_error)
        payload = json.loads(result.text)
        # deux vocabulaires distincts : les valeurs admises par `category`, et
        # les catégories SearXNG (moteurs), qui ne sont pas des valeurs de
        # `category` — d'où les deux clés séparées
        self.assertTrue(payload["search_categories"])
        self.assertTrue(payload["searxng_categories"])
        # les réglages de pipeline ne sont plus exposés aux outils : ils ne
        # sont plus documentés non plus, seuls les paramètres acceptés le sont
        self.assertIn("max_tokens", payload["advanced_parameters"])
        for gone in (
            "max_passages",
            "use_reranker",
            "verify_citations",
            "llm1_name",
            "safesearch",
        ):
            self.assertNotIn(gone, payload["advanced_parameters"])

    async def test_invalid_arguments_are_reported_as_content(self):
        server = create_server(_FakeOrchestrator())
        result = call_tool(server, "brained_search", {"brief": "x", "keyword_sets": []})

        self.assertTrue(result.is_error)
        self.assertIn("keyword_sets", result.text)
        self.assertIn("validation error", result.text)

    async def test_unknown_tool_is_reported_as_content(self):
        server = create_server(_FakeOrchestrator())
        result = call_tool(server, "does_not_exist", {})

        self.assertTrue(result.is_error)
        self.assertIn("Unknown tool", result.text)

    async def test_rag_tools_only_exist_with_a_backend(self):
        server = create_server(_FakeOrchestrator())
        self.assertNotIn("rag_search", [spec.name for spec in list_tools(server)])
        result = call_tool(server, "rag_search", {"query": "rag"})
        self.assertTrue(result.is_error)


if __name__ == "__main__":
    unittest.main()
