"""Tests unitaires du serveur MCP `brained_search` (brained_search.mcp_server).

Couverture : lecture des paramètres HTTP (jeton obligatoire, désactivation) et
surface d'outils. La surface est le cœur du point ouvert : un serveur sans
backend RAG ne sert que le web, un serveur avec backend RAG doit exposer
``rag_search``, ``list_collections`` et un ``get_source`` qui resservent les
passages documentaires.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
Les tests de surface nécessitent le paquet ``mcp`` (extra ``mcp`` du paquet) et
sont ignorés sans lui.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import sys
import unittest
import unittest.mock
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import mcp_server as bs_mcp  # noqa: E402
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.mcp_server import (  # noqa: E402
    ADVANCED_PARAMETER_DOCS,
    DEFAULT_BRAINED_SEARCH_DEADLINE_S,
    DEFAULT_MCP_DEADLINE_S,
    DEFAULT_MCP_HOST,
    DEFAULT_MCP_PORT,
    MCPOAuthClient,
    MCPOAuthConfig,
    MCPSettings,
    _issue_access_token,
    _verify_access_token,
    create_server,
    http_app,
    http_settings,
    oauth_config_from_env,
    parse_tools,
    search_rag,
)
from brained_search.rag import ListRAGBackend, RAGHit  # noqa: E402

try:  # pragma: no cover - dépend de l'extra `mcp`
    import mcp  # noqa: F401

    HAVE_MCP = True
except ImportError:  # pragma: no cover
    HAVE_MCP = False


def _hits() -> list[RAGHit]:
    return [
        RAGHit(
            text="Le RAG hybride combine BM25 et recherche vectorielle.",
            doc_id="doc-1",
            file_name="rag.pdf",
            page_label="3",
            score=0.9,
            metadata={"collection": "default"},
        ),
        RAGHit(
            text="SearXNG agrège les moteurs de recherche.",
            doc_id="doc-2",
            file_name="searxng.md",
            page_label=None,
            score=0.4,
            metadata={"collection": "web"},
        ),
    ]


class _RecordingBackend:
    """Backend RAG qui enregistre les paramètres reçus."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def search(self, query, *, collections=None, top_k=15, mode="hybrid"):
        self.calls.append(
            {"query": query, "collections": collections, "top_k": top_k, "mode": mode}
        )
        return _hits()

    def list_collections(self):
        return [{"id": "1", "name": "default"}]


class _FakeOrchestrator:
    """Orchestrateur minimal : juste ce que `create_server` utilise."""

    def __init__(self, rag_backend=None):
        self.config = BrainedSearchConfig(rag_backend=rag_backend)
        self.last_passages: dict = {}
        self.requests: list = []
        self.raw_requests: list = []

    async def research(self, request):
        from brained_search.models import SearchResult

        self.requests.append(request)
        return SearchResult(answer="ok")

    async def research_raw(self, request):
        from brained_search.models import SearchResult

        self.raw_requests.append(request)
        return SearchResult(answer="raw ok")


class HttpSettingsTests(unittest.TestCase):
    def test_requires_token(self):
        self.assertIsNone(http_settings({}))
        self.assertIsNone(http_settings({"BRAINDED_MCP_TOKEN": "   "}))

    def test_disabled_by_env(self):
        env = {"BRAINDED_MCP_TOKEN": "secret", "BRAINDED_MCP_ENABLED": "false"}
        self.assertIsNone(http_settings(env))

    def test_defaults_and_overrides(self):
        settings = http_settings({"BRAINDED_MCP_TOKEN": "secret"})
        self.assertEqual(
            settings, MCPSettings(DEFAULT_MCP_HOST, DEFAULT_MCP_PORT, "secret")
        )

        settings = http_settings(
            {
                "BRAINDED_MCP_TOKEN": "secret",
                "BRAINDED_MCP_HOST": "0.0.0.0",
                "BRAINDED_MCP_PORT": "9000",
            }
        )
        self.assertEqual(settings.host, "0.0.0.0")
        self.assertEqual(settings.port, 9000)

    def test_http_app_refuses_empty_token(self):
        with self.assertRaises(ValueError):
            http_app(object(), "")


class SearchRagTests(unittest.TestCase):
    def test_hits_are_numbered_and_parameters_forwarded(self):
        backend = _RecordingBackend()
        result = asyncio.run(
            search_rag(
                backend,
                "rag hybride",
                collections=["default"],
                top_k=3,
                mode="text",
            )
        )
        self.assertEqual(backend.calls[0]["query"], "rag hybride")
        self.assertEqual(backend.calls[0]["collections"], ["default"])
        self.assertEqual(backend.calls[0]["top_k"], 3)
        self.assertEqual(backend.calls[0]["mode"], "text")

        self.assertEqual(result["query"], "rag hybride")
        self.assertEqual([hit["id"] for hit in result["hits"]], ["r1", "r2"])
        self.assertEqual(result["hits"][0]["file_name"], "rag.pdf")
        self.assertEqual(result["hits"][1]["doc_id"], "doc-2")

    def test_no_hits(self):
        result = asyncio.run(search_rag(ListRAGBackend([]), "rien"))
        self.assertEqual(result, {"query": "rien", "hits": []})


@unittest.skipUnless(HAVE_MCP, "paquet mcp absent (extra 'mcp')")
class ToolSurfaceTests(unittest.IsolatedAsyncioTestCase):
    async def _tool_names(self, server) -> set[str]:
        return {tool.name for tool in await server.list_tools()}

    async def test_web_only_without_rag_backend(self):
        server = create_server(_FakeOrchestrator())
        self.assertEqual(
            await self._tool_names(server),
            {
                "brained_search",
                "deep_brained_search",
                "fast_search",
                "get_source",
                "scrape_urls",
                "list_repo_files",
                "settings",
                "effective_config",
                # les trois outils mémoire font partie de la surface de base
                # (Mémoire/12.md, étape 5) : la mémoire de recherche est
                # interne, les faits personnels refusés sans consentement
                "memory_recall",
                "memory_save_fact",
                "memory_forget",
            },
        )

    async def test_rag_surface_with_backend(self):
        backend = _RecordingBackend()
        server = create_server(_FakeOrchestrator(backend))
        self.assertEqual(
            await self._tool_names(server),
            {
                "brained_search",
                "deep_brained_search",
                "fast_search",
                "rag_search",
                "list_collections",
                "get_source",
                "scrape_urls",
                "list_repo_files",
                "settings",
                "effective_config",
                "memory_recall",
                "memory_save_fact",
                "memory_forget",
            },
        )

    async def test_explicit_backend_overrides_config(self):
        server = create_server(_FakeOrchestrator(), rag_backend=_RecordingBackend())
        self.assertIn("rag_search", await self._tool_names(server))

    async def test_read_only_tools_declare_read_only_annotations(self):
        """``settings``, ``effective_config`` et ``list_collections`` seules
        lisent sans effet : sans annotation, un client MCP applique
        ``destructiveHint: true``."""
        server = create_server(_FakeOrchestrator(_RecordingBackend()))
        tools = {tool.name: tool for tool in await server.list_tools()}

        for name in ("list_collections", "settings", "effective_config"):
            annotations = tools[name].annotations
            self.assertIsNotNone(annotations, f"{name} sans annotation MCP")
            self.assertTrue(annotations.readOnlyHint, name)
            self.assertFalse(annotations.destructiveHint, name)
            self.assertTrue(annotations.idempotentHint, name)

    async def test_no_other_tool_claims_to_be_read_only(self):
        """Recherche, scraping, ``get_source`` et plugins sortent sur le réseau
        ou exécutent du code : pas d'annotation lecture seule (donc pas
        d'auto-approbation côté client)."""
        server = create_server(_FakeOrchestrator(_RecordingBackend()))
        tools = {tool.name: tool for tool in await server.list_tools()}

        for name in (
            "brained_search",
            "deep_brained_search",
            "fast_search",
            "rag_search",
            "get_source",
            "scrape_urls",
        ):
            annotations = tools[name].annotations
            self.assertTrue(
                annotations is None or annotations.readOnlyHint is not True,
                f"{name} ne doit pas être annoncé lecture seule",
            )

    async def test_search_tools_do_not_claim_to_be_read_only(self):
        """Les outils de recherche sortent sur le réseau : pas d'auto-approbation."""
        server = create_server(_FakeOrchestrator())
        tools = {tool.name: tool for tool in await server.list_tools()}

        for name in ("brained_search", "deep_brained_search", "fast_search"):
            annotations = tools[name].annotations
            if annotations is None:
                continue
            self.assertIsNot(annotations.readOnlyHint, True, name)

    async def test_sources_are_not_a_parameter_any_more(self):
        """``sources`` a été retiré des outils : la recherche interroge
        toujours le web **et** le RAG (web seul sans backend RAG)."""
        orchestrator = _FakeOrchestrator(_RecordingBackend())
        server = create_server(orchestrator)
        tools = {tool.name: tool for tool in await server.list_tools()}
        for name in ("brained_search", "deep_brained_search", "fast_search"):
            self.assertNotIn("sources", tools[name].inputSchema["properties"], name)
        await server.call_tool(
            "brained_search",
            {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
        )
        self.assertEqual(orchestrator.requests[0].sources, ["rag", "web"])

        web_only = _FakeOrchestrator()
        server = create_server(web_only)
        await server.call_tool(
            "brained_search",
            {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
        )
        self.assertEqual(web_only.requests[0].sources, ["web"])

    async def test_fast_search_default_deadline_below_client_timeout(self):
        """Sans `deadline_s`, l'outil vise 25 s : les clients coupent à 30 s."""
        orchestrator = _FakeOrchestrator()
        server = create_server(orchestrator)
        await server.call_tool(
            "fast_search",
            {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
        )
        options = orchestrator.raw_requests[0].options
        self.assertEqual(options.deadline_s, DEFAULT_MCP_DEADLINE_S)
        self.assertLess(options.deadline_s, 30.0)

    async def test_no_tool_exposes_a_deadline_parameter(self):
        """L'agent ne règle pas le timeout : c'est un réglage d'instance.

        Un modèle demandait 45 s alors que son transport coupait à 30 s : la
        recherche était tuée par le client et ne rendait rien. Le paramètre est
        donc retiré du schéma, pas seulement ignoré.
        """
        server = create_server(_FakeOrchestrator())
        tools = {tool.name: tool for tool in await server.list_tools()}
        for name in ("brained_search", "deep_brained_search", "fast_search"):
            self.assertNotIn("deadline_s", tools[name].inputSchema["properties"], name)

    async def test_fast_search_deadline_cannot_be_changed_by_the_caller(self):
        """Un `deadline_s` glissé dans l'appel est ignoré, pas honoré."""
        orchestrator = _FakeOrchestrator()
        server = create_server(orchestrator)
        await server.call_tool(
            "fast_search",
            {
                "brief": "état de l'art",
                "keyword_sets": [{"keywords": ["rag"]}],
                "deadline_s": 12,
            },
        )
        self.assertEqual(
            orchestrator.raw_requests[0].options.deadline_s, DEFAULT_MCP_DEADLINE_S
        )

    async def test_hard_guard_returns_a_partial_answer(self):
        """Passé ``deadline + marge`` : réponse partielle, jamais rien."""

        class _Slow(_FakeOrchestrator):
            async def research_raw(self, request):
                self.raw_requests.append(request)
                await asyncio.sleep(5)
                from brained_search.models import SearchResult

                return SearchResult(answer="trop tard")

        orchestrator = _Slow()
        from brained_search.models import Passage

        orchestrator.last_passages = {
            "w1": Passage(
                id="w1",
                kind="web",
                text="un extrait déjà lu",
                quote="un extrait déjà lu",
                source="https://a.example/page",
                url="https://a.example/page",
                title="T",
            )
        }
        server = create_server(orchestrator)
        with unittest.mock.patch.dict(os.environ, {"BRAINED_MCP_DEADLINE_S": "0.05"}):
            with unittest.mock.patch.object(bs_mcp, "MCP_RESPONSE_MARGIN_S", 0.05):
                payload = await server.call_tool(
                    "fast_search",
                    {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
                )
        body = json.loads(payload[0].text)
        self.assertEqual(body["error_code"], "deadline_exceeded")
        self.assertTrue(body["partial"])
        self.assertEqual([p["id"] for p in body["passages"]], ["w1"])
        self.assertEqual(body["partial_errors"][0]["stage"], "deadline")
        # recherche brute : pas de texte de réponse ni de doublons, la raison
        # d'une liste vide est dans ``partial_errors``
        self.assertNotIn("answer", body)
        self.assertNotIn("trace", body)
        self.assertNotIn("quote", body["passages"][0])

    async def test_hard_guard_keeps_parallel_extracts(self):
        """La garde d'échéance rend aussi les extraits Parallel déjà reçus.

        Ils ne sont pas des passages (contrat §4.43) : sans ce report, une
        lecture de pages coupée les emportait avec elle.
        """

        class _Slow(_FakeOrchestrator):
            async def research_raw(self, request):
                self.raw_requests.append(request)
                await asyncio.sleep(5)
                from brained_search.models import SearchResult

                return SearchResult(answer="trop tard")

        block = {
            "title": "Parallel",
            "summary": "extraits",
            "items": [{"url": "https://a.example/x", "excerpts": ["un extrait"]}],
        }
        orchestrator = _Slow()
        orchestrator.last_passages = {}
        orchestrator.last_parallel_results = block
        server = create_server(orchestrator)
        with unittest.mock.patch.dict(os.environ, {"BRAINED_MCP_DEADLINE_S": "0.05"}):
            with unittest.mock.patch.object(bs_mcp, "MCP_RESPONSE_MARGIN_S", 0.05):
                payload = await server.call_tool(
                    "fast_search",
                    {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
                )
        body = json.loads(payload[0].text)
        self.assertEqual(body["error_code"], "deadline_exceeded")
        self.assertEqual(body["passages"], [])
        self.assertEqual(body["parallel_results"]["items"], block["items"])

    async def test_hard_guard_drops_parallel_items_already_in_passages(self):
        """Un item Parallel dont l'URL est déjà un passage n'est pas resservi."""

        class _Slow(_FakeOrchestrator):
            async def research_raw(self, request):
                await asyncio.sleep(5)
                from brained_search.models import SearchResult

                return SearchResult(answer="trop tard")

        from brained_search.models import Passage

        block = {
            "title": "Parallel",
            "summary": "extraits",
            "items": [
                {"url": "http://a.example/x/#frag", "text": "doublon"},
                {"url": "https://b.example/y", "text": "garde"},
            ],
        }
        orchestrator = _Slow()
        orchestrator.last_passages = {
            "w1": Passage(
                id="w1",
                kind="web",
                text="déjà lu",
                source="https://www.a.example/x",
                url="https://www.a.example/x",
            )
        }
        orchestrator.last_parallel_results = block
        server = create_server(orchestrator)
        with unittest.mock.patch.dict(os.environ, {"BRAINED_MCP_DEADLINE_S": "0.05"}):
            with unittest.mock.patch.object(bs_mcp, "MCP_RESPONSE_MARGIN_S", 0.05):
                payload = await server.call_tool(
                    "fast_search",
                    {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
                )
        body = json.loads(payload[0].text)
        self.assertEqual(body["error_code"], "deadline_exceeded")
        self.assertEqual(
            [item["url"] for item in body["parallel_results"]["items"]],
            ["https://b.example/y"],
        )
        self.assertEqual(body["parallel_results"]["items"][0]["text"], "garde")

    async def test_hard_guard_without_parallel_block_renders_nothing(self):
        """Pas de bloc Parallel connu : clé vide, jamais une erreur."""

        class _Slow(_FakeOrchestrator):
            async def research_raw(self, request):
                await asyncio.sleep(5)
                from brained_search.models import SearchResult

                return SearchResult(answer="trop tard")

        orchestrator = _Slow()
        server = create_server(orchestrator)
        with unittest.mock.patch.dict(os.environ, {"BRAINED_MCP_DEADLINE_S": "0.05"}):
            with unittest.mock.patch.object(bs_mcp, "MCP_RESPONSE_MARGIN_S", 0.05):
                payload = await server.call_tool(
                    "fast_search",
                    {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
                )
        body = json.loads(payload[0].text)
        self.assertEqual(body["parallel_results"], {})

    async def test_fast_search_deadline_from_env(self):
        with unittest.mock.patch.dict(os.environ, {"BRAINED_MCP_DEADLINE_S": "18"}):
            orchestrator = _FakeOrchestrator()
            server = create_server(orchestrator)
            await server.call_tool(
                "fast_search",
                {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
            )
        self.assertEqual(orchestrator.raw_requests[0].options.deadline_s, 18)

    async def test_brained_search_shares_the_instance_deadline(self):
        """La synthèse suit le plafond d'instance, relevable côté humain."""
        orchestrator = _FakeOrchestrator()
        server = create_server(orchestrator)
        await server.call_tool(
            "brained_search",
            {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
        )
        self.assertEqual(
            orchestrator.requests[0].options.deadline_s,
            DEFAULT_BRAINED_SEARCH_DEADLINE_S,
        )
        self.assertEqual(
            orchestrator.requests[0].options.deadline_s, DEFAULT_MCP_DEADLINE_S
        )

    async def test_synthesis_deadline_can_be_raised_by_the_instance(self):
        with unittest.mock.patch.dict(
            os.environ, {"BRAINED_MCP_SYNTHESIS_DEADLINE_S": "60"}
        ):
            orchestrator = _FakeOrchestrator()
            server = create_server(orchestrator)
            await server.call_tool(
                "brained_search",
                {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
            )
        self.assertEqual(orchestrator.requests[0].options.deadline_s, 60.0)

    async def test_query_variants_only_on_deep_brained_search(self):
        """`query_variants` n'existe plus que sur `deep_brained_search` :
        `brained_search` et `fast_search` n'en génèrent aucune."""
        server = create_server(_FakeOrchestrator())
        tools = {tool.name: tool for tool in await server.list_tools()}
        for name in ("brained_search", "fast_search"):
            self.assertNotIn(
                "query_variants", tools[name].inputSchema["properties"], name
            )
        self.assertIn(
            "query_variants", tools["deep_brained_search"].inputSchema["properties"]
        )

        for tool_name, requests in (
            ("brained_search", "requests"),
            ("fast_search", "raw_requests"),
        ):
            orchestrator = _FakeOrchestrator()
            server = create_server(orchestrator)
            await server.call_tool(
                tool_name,
                {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
            )
            options = getattr(orchestrator, requests)[0].options
            self.assertEqual(options.query_variants, 0, tool_name)

    async def test_fast_search_skips_llm1_synthesis(self):
        """fast_search passe par research_raw, jamais par brained_search."""
        orchestrator = _FakeOrchestrator(_RecordingBackend())
        server = create_server(orchestrator)
        result = await server.call_tool(
            "fast_search",
            {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
        )
        self.assertEqual(
            orchestrator.requests, [], "brained_search (synthèse sum_LLM) non appelé"
        )
        self.assertEqual(len(orchestrator.raw_requests), 1)
        raw_request = orchestrator.raw_requests[0]
        self.assertEqual(raw_request.sources, ["rag", "web"])
        self.assertEqual(raw_request.profile, "fast", "profil fast par défaut")
        body = json.loads(result[0].text)
        self.assertIn("passages", body)
        self.assertNotIn(
            "answer", body, "recherche brute : les passages sont la réponse"
        )

        web_only = _FakeOrchestrator()
        server = create_server(web_only)
        await server.call_tool(
            "fast_search",
            {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
        )
        self.assertEqual(web_only.raw_requests[0].sources, ["web"])

    async def test_fast_search_applies_per_group_parameters(self):
        """Language, category and recency belong to each structured group."""
        orchestrator = _FakeOrchestrator()
        server = create_server(orchestrator)
        await server.call_tool(
            "fast_search",
            {
                "brief": "état de l'art",
                "keyword_sets": [
                    {
                        "keywords": ["rag"],
                        "language": "fr",
                        "category": "news",
                        "time_range": "week",
                    }
                ],
                "include_domains": "example.com",
            },
        )
        request = orchestrator.raw_requests[0]
        self.assertEqual(request.options.lang, ["fr"])
        self.assertIsNone(request.options.engines)
        self.assertEqual(request.options.categories, [])
        self.assertEqual(request.options.langsearch_count, 15)
        self.assertEqual(request.options.langsearch_text_max_chars, 0)
        self.assertEqual(request.web_queries[0].category, "news")
        self.assertEqual(request.web_queries[0].time_range, "week")
        self.assertEqual(request.options.include_domains, ["example.com"])
        # pas de backend RAG sur cet orchestrateur : web seul
        self.assertEqual(request.sources, ["web"])

    async def test_lexical_check_is_on_semantic_and_strict_stay_off(self):
        """Sans paramètre de vérification exposé, les défauts s'appliquent :
        le contrôle lexical (gratuit) reste actif, les modes qui coûtent ou
        réécrivent (juge sémantique, strict, reranker) restent opt-in — et ne
        s'activent que depuis le GUI."""
        orchestrator = _FakeOrchestrator()
        server = create_server(orchestrator)
        await server.call_tool(
            "brained_search",
            {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
        )
        options = orchestrator.requests[0].options
        self.assertFalse(options.use_reranker)
        self.assertTrue(options.verify_citations)
        self.assertFalse(options.semantic_verify)
        self.assertFalse(options.strict_citations)

    async def test_pipeline_settings_are_not_exposed_to_mcp(self):
        """Les réglages de pipeline et de synthèse (plafonds, scraping, caches,
        robots, reranker, safesearch, format de sortie, vérification des
        citations, modèles et replis LLM) ne se règlent plus que depuis le
        GUI ou l'environnement : aucun outil de recherche ne les accepte."""
        server = create_server(_FakeOrchestrator())
        tools = {tool.name: tool for tool in await server.list_tools()}
        hidden = (
            "max_passages",
            "results_per_query",
            "rag_top_k",
            "page_timeout_s",
            "max_page_bytes",
            "max_urls_per_domain",
            "max_passages_per_url",
            "max_passages_per_domain",
            "use_llm2",
            "use_cache",
            "respect_robots",
            "use_jina_fallback",
            "use_reranker",
            "reranker_name",
            "safesearch",
            "output",
            "verify_citations",
            "semantic_verify",
            "strict_citations",
            "llm1_name",
            "llm1_fallbacks",
            "llm2_name",
            "llm2_fallbacks",
        )
        for name in ("brained_search", "deep_brained_search", "fast_search"):
            properties = tools[name].inputSchema["properties"]
            for setting in hidden:
                self.assertNotIn(setting, properties, f"{name}.{setting}")
        # le schéma rendu par ``settings`` ne les documente plus non plus
        payload = json.loads((await server.call_tool("settings", {}))[0].text)
        for setting in hidden:
            self.assertNotIn(setting, payload["advanced_parameters"], setting)

    async def test_fast_search_schema_is_the_search_intent(self):
        """``fast_search`` n'expose que l'intention de recherche.

        Les interrupteurs de fournisseurs (Decodo, ReefAPI, Bright Data,
        LangSearch, AnySearch, Parallel, Keenable, SerpApi) et le réglage
        d'usage se règlent dans le GUI : les exposer payait leur description à
        chaque ``tools/list`` et laissait un modèle croire qu'il devait choisir
        un fournisseur. ``brained_search`` et ``deep_brained_search`` gardent
        les paramètres avancés, documentés à la demande par ``settings``.
        """
        server = create_server(_FakeOrchestrator())
        tools = {tool.name: tool for tool in await server.list_tools()}
        self.assertEqual(
            sorted(tools["fast_search"].inputSchema["properties"]),
            [
                "brief",
                "collections",
                "exclude_domains",
                "include_domains",
                "keyword_sets",
                "max_urls",
            ],
        )
        for name in ("brained_search", "deep_brained_search"):
            self.assertIn("quota_mode", tools[name].inputSchema["properties"], name)

    async def test_result_payload_drops_debug_and_duplicates(self):
        """La réponse ne porte ni trace, ni écho de la requête, ni doublon.

        Mesuré sur ``fast_search`` (26 extraits) : ``answer`` recopiait en texte
        les passages, ``quote`` répétait les 300 premiers caractères de
        ``text``, ``trace`` et ``request`` sont les données de debug de l'onglet
        « Unified search ». ``search_id`` reste : c'est lui qui ouvre
        ``get_source``.
        """

        class _Rich(_FakeOrchestrator):
            def _result(self, answer: str):
                from brained_search.models import Passage, SearchResult, Trace

                return SearchResult(
                    search_id="abc123",
                    answer=answer,
                    passages=[
                        Passage(
                            id="w1",
                            kind="web",
                            text="un extrait complet",
                            quote="un extrait",
                            source="https://a.example/page",
                            url="https://a.example/page",
                            rerank_score=0.7,
                            metadata={
                                "provenance": {"provider": "searxng"},
                                "scoring": {"kind": "bm25"},
                                "selection": {
                                    "score": 0.9,
                                    "page_type": "article",
                                    "date": "2024-01-02",
                                    "reason": "pertinent",
                                },
                            },
                        )
                    ],
                    trace=Trace(queries=["rag"]),
                    request={"profile": "fast", "raw": True},
                )

            async def research(self, request):
                self.requests.append(request)
                return self._result("synthèse")

            async def research_raw(self, request):
                self.raw_requests.append(request)
                return self._result("liste textuelle des extraits")

        server = create_server(_Rich())
        arguments = {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]}
        for tool_name in ("fast_search", "brained_search"):
            body = json.loads((await server.call_tool(tool_name, arguments))[0].text)
            self.assertEqual(body["search_id"], "abc123", tool_name)
            passage = body["passages"][0]
            self.assertEqual(passage["text"], "un extrait complet", tool_name)
            self.assertNotIn("quote", passage, tool_name)
            self.assertNotIn("source", passage, tool_name)
            self.assertNotIn("rerank_score", passage, tool_name)
            self.assertNotIn("provenance", passage["metadata"], tool_name)
            self.assertNotIn(
                "reason", passage["metadata"]["selection"], tool_name
            )
            self.assertEqual(passage["metadata"]["selection"]["score"], 0.9)
            self.assertEqual(passage["metadata"]["selection"]["page_type"], "article")
            self.assertEqual(passage["metadata"]["selection"]["date"], "2024-01-02")
            self.assertEqual(passage["provenance"]["provider"], "searxng")
            self.assertEqual(passage["score"], 0.7)
            self.assertEqual(passage["score_kind"], "bm25")
            self.assertNotIn("trace", body, tool_name)
            self.assertNotIn("request", body, tool_name)
        # une synthèse reste une réponse : seul le chemin brut la retire
        raw = json.loads((await server.call_tool("fast_search", arguments))[0].text)
        self.assertNotIn("answer", raw)
        synthesised = json.loads(
            (await server.call_tool("brained_search", arguments))[0].text
        )
        self.assertEqual(synthesised["answer"], "synthèse")

    async def test_rag_search_results_served_by_get_source(self):
        orchestrator = _FakeOrchestrator(_RecordingBackend())
        server = create_server(orchestrator)
        await server.call_tool("rag_search", {"query": "rag hybride"})
        passages = await server.call_tool("get_source", {"id": "r2"})
        self.assertIn("SearXNG agrège", str(passages))

        unknown = await server.call_tool("get_source", {"id": "r99"})
        self.assertIn("source inconnue", str(unknown))

    async def test_settings_falls_back_to_standard(self):
        """Sans fournisseur Web configuré, l'outil propose les catégories standard."""
        server = create_server(_FakeOrchestrator())
        result = await server.call_tool("settings", {})
        self.assertIn("news", str(result))
        self.assertIn("general", str(result))

    async def test_settings_separates_the_two_category_vocabularies(self):
        """``category`` d'un groupe n'accepte que les 5 catégories applicatives :
        l'outil les nomme, et range les catégories SearXNG à part (moteurs)."""
        server = create_server(_FakeOrchestrator())
        blocks = await server.call_tool("settings", {})
        data = json.loads(blocks[0].text)
        self.assertEqual(
            data["search_categories"],
            [
                "general",
                "news",
                "it",
                "legal",
                "cybersecurity",
                "medical",
                "academic",
                "ai",
                "astronomy",
                "chemistry",
                "coding",
                "finance",
                "economy",
                "geopolitics",
                "history",
                "mythology",
                "physics",
                "psychology",
                "mathematics",
                "science_other",
                "social_media",
            ],
        )
        # ``arxiv`` a laissé la place à ``it`` : la liste applicative n'a plus
        # de vocabulaire SearXNG en son sein
        self.assertNotIn("arxiv", data["search_categories"])
        self.assertEqual(
            data["search_categories_labeled"]["science_other"], "Science other"
        )
        self.assertEqual(data["search_categories_labeled"]["ai"], "AI")
        self.assertEqual(
            data["search_categories_labeled"]["social_media"], "Social media"
        )
        self.assertIn("searxng_categories", data)
        self.assertIn("category_hint", data)
        self.assertIn("search_category_engines", data)

    async def test_old_tool_names_translate_to_the_current_ones(self):
        """``searxng_settings`` a été renommé ``settings`` : une sélection
        existante (env, fichier de la GUI) doit continuer d'exposer l'outil."""
        self.assertEqual(parse_tools("searxng_settings"), {"settings"})
        self.assertEqual(
            parse_tools("brained_search,searxng_settings"),
            {"brained_search", "settings"},
        )
        server = create_server(_FakeOrchestrator(), tools=["searxng_settings"])
        self.assertEqual(await self._tool_names(server), {"settings"})

    async def test_llm_models_and_fallbacks_come_from_the_instance(self):
        """Modèles et replis sum_LLM/sel_LLM ne sont plus des paramètres MCP :
        la requête part avec les défauts (None, listes vides) et
        l'orchestrateur choisit selon l'instance (GUI/env) — un modèle retiré
        chez son fournisseur est couvert par les replis de l'instance."""
        orchestrator = _FakeOrchestrator()
        server = create_server(orchestrator)
        await server.call_tool(
            "brained_search",
            {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]},
        )
        request = orchestrator.requests[0]
        self.assertIsNone(request.llm1_name)
        self.assertIsNone(request.llm2_name)
        self.assertEqual(request.llm1_fallbacks, [])
        self.assertEqual(request.llm2_fallbacks, [])

    async def test_advanced_parameters_documented_by_settings(self):
        """La description des outils de recherche ne garde que les paramètres
        utiles : les paramètres avancés restants sont décrits à la demande par
        ``settings`` (chaque description part à chaque ``tools/list``), et
        chaque paramètre documenté reste accepté par l'outil concerné. Le
        plafond laisse la place au guide des catégories usuelles (général, IT,
        legal, cybersecurity, AI, coding, academic, social media) demandé dans
        chaque outil — « GitHub code » y ajoute une source dans trois
        catégories —, et continue de borner le reste."""
        server = create_server(_FakeOrchestrator())
        tools = {tool.name: tool for tool in await server.list_tools()}
        brained = tools["brained_search"].inputSchema["properties"]
        fast = tools["fast_search"].inputSchema["properties"]
        deep = tools["deep_brained_search"].inputSchema["properties"]
        self.assertTrue(
            set(ADVANCED_PARAMETER_DOCS) <= (set(brained) | set(fast) | set(deep)),
            "Every documented parameter is accepted by the relevant tool",
        )
        for name in ("brained_search", "fast_search", "deep_brained_search"):
            description = tools[name].description or ""
            properties = tools[name].inputSchema["properties"]
            self.assertIn("keyword_sets", description, name)
            # 3700 : le guide des catégories a grossi avec les sources ajoutées
            # (AnySearch, GitHub code, HAL, DBLP, HN Algolia, finance), mesuré à
            # 3 628-3 631 caractères ; la borne reste un garde-fou de tools/list
            self.assertLess(len(description), 3700, name)
            # le guide des catégories usuelles est bien dans chaque outil
            for category in (
                "general",
                "it",
                "legal",
                "cybersecurity",
                "finance",
                "ai",
                "coding",
                "academic",
                "social_media",
            ):
                self.assertIn(category, description, name)
            # et le renvoi vers ``settings`` pour les autres catégories
            self.assertIn("`settings`", description, name)
            for advanced in ("langsearch_enabled", "use_reranker", "use_cache"):
                self.assertNotIn(advanced, description, name)
                if advanced == "langsearch_enabled":
                    # ``fast_search`` ne l'accepte plus (schéma d'intention seule,
                    # voir ``test_fast_search_schema_is_the_search_intent``)
                    if name != "fast_search":
                        self.assertIn(advanced, properties, name)
        self.assertNotIn("verify_citations", tools["brained_search"].description or "")

        settings_description = tools["settings"].description or ""
        self.assertIn("advanced_parameters", settings_description)
        payload = str(await server.call_tool("settings", {}))
        for advanced in ("second_pass", "langsearch_enabled", "max_tokens"):
            self.assertIn(advanced, payload, advanced)
        # ``query_variants`` n'est documenté que pour l'outil qui l'accepte
        self.assertIn("deep_brained_search only", payload)

    async def test_settings_lists_the_instance_engines(self):
        """Les moteurs disponibles ne se limitent pas aux quatre par défaut :
        ``settings`` les donne, en liste complète et par catégorie."""

        class _Provider:
            async def fetch_engines(self):
                return {
                    "brave": ["general", "web"],
                    "arxiv": ["science"],
                    "stackoverflow": ["it", "q&a"],
                }

        orchestrator = _FakeOrchestrator()
        orchestrator.config = BrainedSearchConfig(search_provider=_Provider())
        server = create_server(orchestrator)
        blocks = await server.call_tool("settings", {})
        data = json.loads(blocks[0].text)
        self.assertEqual(data["searxng_engines"], ["arxiv", "brave", "stackoverflow"])
        # la vue « par catégorie » remplace le filtre `category` de l'ancien outil
        self.assertEqual(data["searxng_engines_by_category"]["it"], ["stackoverflow"])
        self.assertEqual(data["searxng_engines_by_category"]["science"], ["arxiv"])
        self.assertNotIn("arxiv", data["searxng_engines_by_category"]["it"])

    async def test_settings_without_provider_claims_no_engine(self):
        """Sans fournisseur Web, l'outil ne prétend aucun moteur disponible."""
        server = create_server(_FakeOrchestrator())
        blocks = await server.call_tool("settings", {})
        data = json.loads(blocks[0].text)
        self.assertEqual(data["searxng_engines"], [])
        self.assertEqual(data["searxng_engines_by_category"], {})

    async def test_searxng_engines_is_no_longer_a_tool(self):
        """L'outil a été supprimé : ses informations vivent dans les réglages."""
        server = create_server(_FakeOrchestrator())
        self.assertNotIn("searxng_engines", await self._tool_names(server))

    async def test_get_source_serves_research_passages(self):
        from brained_search.models import Passage, SearchResult

        class _WithPassages(_FakeOrchestrator):
            async def research(self, request):
                passage = Passage(
                    id="p1",
                    kind="web",
                    text="texte complet du passage",
                    source="https://example.com",
                )
                self.last_passages = {"p1": passage}
                return SearchResult(answer="ok", passages=[passage])

        server = create_server(_WithPassages(_RecordingBackend()))
        await server.call_tool(
            "brained_search",
            {
                "brief": "brief de recherche",
                "keyword_sets": [{"keywords": ["k"]}],
            },
        )
        passages = await server.call_tool("get_source", {"id": "p1"})
        self.assertIn("texte complet du passage", str(passages))

    async def test_get_source_never_falls_back_to_another_search(self):
        """Un ``search_id`` explicite est strict : inconnu, il renvoie une erreur.

        Régression : ``passages_for`` retombait sur ``last_passages``, donc un
        identifiant périmé resservait les passages de la dernière recherche —
        potentiellement ceux d'un autre utilisateur.
        """
        from brained_search.models import Passage
        from brained_search.orchestrator import UnifiedSearchOrchestrator

        orchestrator = UnifiedSearchOrchestrator(BrainedSearchConfig())
        orchestrator.register_passages(
            "aaaa",
            [Passage(id="p1", kind="web", text="texte", source="https://a.example")],
        )
        orchestrator.register_passages(
            "bbbb",
            [Passage(id="p2", kind="web", text="autre", source="https://b.example")],
        )
        server = create_server(orchestrator)

        found = await server.call_tool("get_source", {"id": "p1", "search_id": "aaaa"})
        self.assertIn("texte", str(found))

        # le passage existe, mais pas dans cette recherche : aucun repli
        other = await server.call_tool("get_source", {"id": "p1", "search_id": "bbbb"})
        self.assertIn("error", str(other))
        self.assertNotIn("texte complet", str(other))

        unknown = await server.call_tool(
            "get_source", {"id": "p1", "search_id": "zzzz"}
        )
        self.assertIn("unknown search_id", str(unknown))

        # sans search_id, la dernière recherche reste servie (compatibilité)
        last = await server.call_tool("get_source", {"id": "p2"})
        self.assertIn("autre", str(last))


#: Page locale plausible : phrases réelles, donc ni habillage de site ni miette
#: de moins de 40 caractères (``html_to_passages``).
_PAGE_TEXT = (
    "Le protocole MCP expose des outils appelables par un agent. "
    "Chaque outil publie son schéma JSON, lu à chaque connexion. "
    "Un serveur peut donc ajouter une capacité sans modifier le client. "
) * 2


def _local_pages(pages, calls=None):
    """Remplace ``extract_page_content`` : le scraper local rend ``pages``."""

    async def fake(url, **kwargs):
        calls.append({"url": url, **kwargs})
        title, text = pages[url]
        return title, text, None

    if calls is None:
        calls = []
    return fake, calls


@unittest.skipUnless(HAVE_MCP, "paquet mcp absent (extra 'mcp')")
class ScrapeUrlsToolTests(unittest.IsolatedAsyncioTestCase):
    """``scrape_urls`` : plusieurs URL lues sans recherche, repli Jina compris.

    L'outil n'accepte que ``urls`` et ``max_chars_per_url`` : robots, cache,
    repli Jina, délai et plafonds viennent des réglages de l'instance
    (``config``), plus la deadline MCP."""

    async def _call(self, arguments, *, tools=None, orchestrator=None):
        server = create_server(orchestrator or _FakeOrchestrator(), tools=tools)
        blocks = await server.call_tool("scrape_urls", arguments)
        return json.loads(blocks[0].text)

    async def test_reads_every_url_locally_and_keeps_the_requested_order(self):
        urls = ["https://a.example/article", "https://b.example/doc"]
        fake, calls = _local_pages(
            {
                urls[0]: ("Titre A", _PAGE_TEXT),
                urls[1]: ("Titre B", _PAGE_TEXT.replace("protocole", "second")),
            }
        )
        with unittest.mock.patch("brained_search.scrape.extract_page_content", fake):
            data = await self._call({"urls": urls})

        self.assertEqual([page["url"] for page in data["pages"]], urls)
        self.assertEqual((data["requested"], data["read"], data["failed"]), (2, 2, 0))
        self.assertEqual(data["errors"], [])
        self.assertIn("protocole MCP", data["pages"][0]["text"])
        self.assertIn("second MCP", data["pages"][1]["text"])
        self.assertEqual(data["pages"][0]["title"], "Titre A")
        self.assertTrue(all(page["chars"] > 0 for page in data["pages"]))
        # le scraper local est bien celui du pipeline : mêmes réglages
        self.assertEqual(sorted(call["url"] for call in calls), sorted(urls))
        self.assertTrue(calls[0]["use_jina_fallback"])

    async def test_only_urls_and_max_chars_are_parameters(self):
        """``deadline_s``, ``respect_robots``, ``use_cache`` et
        ``use_jina_fallback`` ont été retirés : l'outil se règle par
        l'instance, pas par l'appelant."""
        server = create_server(_FakeOrchestrator())
        tools = {tool.name: tool for tool in await server.list_tools()}
        self.assertEqual(
            sorted(tools["scrape_urls"].inputSchema["properties"]),
            ["max_chars_per_url", "urls"],
        )

    async def test_instance_settings_drive_the_scraping(self):
        """Le repli Jina suit le réglage de l'instance, robots reste honoring."""
        urls = ["https://c.example/flags"]
        fake, calls = _local_pages({urls[0]: ("T", _PAGE_TEXT)})
        orchestrator = _FakeOrchestrator()
        orchestrator.config.use_jina_fallback = False
        with unittest.mock.patch("brained_search.scrape.extract_page_content", fake):
            await self._call({"urls": urls}, orchestrator=orchestrator)
        self.assertFalse(calls[0]["use_jina_fallback"])
        self.assertTrue(calls[0]["respect_robots"])
        self.assertTrue(calls[0]["use_cache"])

    async def test_jina_reader_covers_a_failed_local_read(self):
        """Repli Jina : le local échoue, la page est quand même rendue."""
        url = "https://d.example/spa"
        jina_text = "Rendu JavaScript de la page cible. " + _PAGE_TEXT

        async def broken_fetch(url, **kwargs):
            raise TimeoutError("délai de lecture dépassé")

        async def fake_jina(url, **kwargs):
            return jina_text, "2026-01-02", "Titre Jina"

        with (
            unittest.mock.patch("brained_search.scrape.fetch_document", broken_fetch),
            unittest.mock.patch("brained_search.scrape.extract_via_jina", fake_jina),
        ):
            data = await self._call({"urls": [url]})

        self.assertEqual((data["read"], data["failed"]), (1, 0))
        self.assertEqual(data["pages"][0]["title"], "Titre Jina")
        self.assertEqual(data["pages"][0]["date"], "2026-01-02")
        self.assertIn("Rendu JavaScript", data["pages"][0]["text"])
        self.assertTrue(data["jina_fallback"])

    async def test_without_the_fallback_a_failed_page_is_reported(self):
        """Repli coupé côté instance : la page en échec est nommée, pas
        silencieusement perdue."""
        url = "https://e.example/spa"
        orchestrator = _FakeOrchestrator()
        orchestrator.config.use_jina_fallback = False

        async def broken_fetch(url, **kwargs):
            raise TimeoutError("délai de lecture dépassé")

        async def never_jina(url, **kwargs):  # pragma: no cover - ne doit pas partir
            raise AssertionError("repli Jina appelé alors qu'il est désactivé")

        with (
            unittest.mock.patch("brained_search.scrape.fetch_document", broken_fetch),
            unittest.mock.patch("brained_search.scrape.extract_via_jina", never_jina),
        ):
            data = await self._call({"urls": [url]}, orchestrator=orchestrator)

        self.assertEqual((data["read"], data["failed"]), (0, 1))
        self.assertIn(url, data["errors"][0]["url"])
        self.assertIn("délai de lecture dépassé", data["errors"][0]["error"])
        self.assertFalse(data["jina_fallback"])

    async def test_private_hosts_are_refused_before_any_read(self):
        """SSRF : une IP privée n'est ni lue, ni envoyée à Jina."""
        public = "https://f.example/page"
        fake, calls = _local_pages({public: ("T", _PAGE_TEXT)})
        with unittest.mock.patch("brained_search.scrape.extract_page_content", fake):
            data = await self._call(
                {
                    "urls": [
                        public,
                        "http://127.0.0.1:8080/secret",
                        "http://169.254.169.254/latest/meta-data/",
                        public,
                    ]
                }
            )

        self.assertEqual([call["url"] for call in calls], [public])
        self.assertEqual(data["requested"], 4)
        self.assertEqual(data["read"], 1)
        # doublon ignoré, deux refus nommés
        self.assertEqual(data["failed"], 2)
        self.assertTrue(all("refusée" in err["error"] for err in data["errors"]))

    async def test_a_page_without_content_does_not_hide_the_others(self):
        good = "https://g.example/article"
        empty = "https://g.example/vide"
        fake, _ = _local_pages({good: ("Bien", _PAGE_TEXT), empty: ("Vide", "menu")})
        with unittest.mock.patch("brained_search.scrape.extract_page_content", fake):
            data = await self._call({"urls": [empty, good]})

        self.assertEqual([page["url"] for page in data["pages"]], [good])
        self.assertEqual(data["failed"], 1)
        self.assertEqual(data["errors"][0]["url"], empty)

    async def test_text_is_capped_per_url(self):
        url = "https://h.example/long"
        fake, _ = _local_pages({url: ("Long", _PAGE_TEXT * 6)})
        with unittest.mock.patch("brained_search.scrape.extract_page_content", fake):
            data = await self._call({"urls": [url], "max_chars_per_url": 300})

        page = data["pages"][0]
        self.assertEqual(len(page["text"]), 300)
        self.assertTrue(page["truncated"])
        self.assertGreater(page["chars"], 300)

    async def test_tool_is_not_read_only(self):
        """``scrape_urls`` sort sur le réseau : aucune annotation lecture
        seule, la décision d'approbation reste au client."""
        server = create_server(_FakeOrchestrator())
        tools = {tool.name: tool for tool in await server.list_tools()}
        annotations = tools["scrape_urls"].annotations
        self.assertTrue(
            annotations is None or annotations.readOnlyHint is not True,
            "scrape_urls ne doit pas être annoncé lecture seule",
        )

    async def test_tool_can_be_selected_alone(self):
        server = create_server(_FakeOrchestrator(), tools={"scrape_urls"})
        self.assertEqual(
            [tool.name for tool in await server.list_tools()], ["scrape_urls"]
        )


class ListRepoFilesToolTests(unittest.IsolatedAsyncioTestCase):
    """``list_repo_files`` : branchement MCP seulement.

    La logique (URL, appels, filtre, plafond, erreurs) est testée sans réseau
    dans ``test_repo_files.py`` ; ici : la sélection de l'outil et les réglages
    d'instance qu'il transmet.
    """

    async def test_tool_can_be_selected_alone(self):
        server = create_server(_FakeOrchestrator(), tools={"list_repo_files"})
        tools = {tool.name: tool for tool in await server.list_tools()}

        self.assertEqual(list(tools), ["list_repo_files"])
        self.assertEqual(
            sorted(tools["list_repo_files"].inputSchema["properties"]),
            ["max_files", "pattern", "ref", "repo"],
        )

    async def test_instance_token_and_timeout_are_forwarded(self):
        orchestrator = _FakeOrchestrator()
        orchestrator.config.github_token = "secret-token"
        orchestrator.config.github_timeout_s = 7.5
        server = create_server(orchestrator)
        calls = []

        async def fake(repo, pattern="", ref="", max_files=200, **kwargs):
            calls.append((repo, pattern, ref, max_files, kwargs))
            return {
                "repo": repo,
                "ref": ref,
                "files": [],
                "total": 0,
                "returned": 0,
                "truncated": False,
                "error": "",
            }

        with unittest.mock.patch.object(bs_mcp, "fetch_repo_files", fake):
            blocks = await server.call_tool(
                "list_repo_files", {"repo": "octo/hello", "pattern": "*.py"}
            )

        self.assertEqual(json.loads(blocks[0].text)["error"], "")
        self.assertEqual(calls[0][:2], ("octo/hello", "*.py"))
        self.assertEqual(calls[0][4], {"token": "secret-token", "timeout_s": 7.5})
        self.assertNotIn("secret-token", blocks[0].text)


def _asgi_request(app, method, path, headers=None, body=b"", query_string=b""):
    """Appelle une app ASGI en mémoire ; retourne (status, headers, body)."""
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": query_string,
        "headers": [
            (k.lower().encode(), v.encode()) for k, v in (headers or {}).items()
        ],
    }
    messages = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    sent = []

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    body_out = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    return start["status"], dict(start["headers"]), body_out


def _oauth_app(client_secret="s3cret", dcr=False, public_url="https://mcp.example.com"):
    cfg = MCPOAuthConfig(
        clients={
            "mammouth": MCPOAuthClient("mammouth", client_secret, set()),
        },
        allow_dcr=dcr,
        public_url=public_url,
    )
    return http_app(_FakeServer(), "master-token", oauth=cfg)


class _FakeServer:
    """Serveur MCP factice : /mcp répond 200 si le middleware a laissé passer."""

    def streamable_http_app(self):
        async def app(scope, receive, send):
            body = json.dumps({"ok": True}).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": body})

        return app


class OAuthConfigTests(unittest.TestCase):
    def test_inactive_without_env(self):
        self.assertIsNone(oauth_config_from_env({}))
        self.assertIsNone(oauth_config_from_env({"BRAINED_MCP_OAUTH_DCR": "false"}))

    def test_client_from_env(self):
        cfg = oauth_config_from_env(
            {
                "BRAINED_MCP_OAUTH_CLIENT_ID": "mammouth",
                "BRAINED_MCP_OAUTH_CLIENT_SECRET": "s3cret",
                "BRAINED_MCP_PUBLIC_URL": "https://mcp.example.com/",
            }
        )
        self.assertIn("mammouth", cfg.clients)
        self.assertEqual(cfg.clients["mammouth"].client_secret, "s3cret")
        self.assertFalse(cfg.allow_dcr)
        self.assertEqual(cfg.public_url, "https://mcp.example.com")

    def test_dcr_from_env(self):
        cfg = oauth_config_from_env({"BRAINED_MCP_OAUTH_DCR": "true"})
        self.assertTrue(cfg.allow_dcr)
        self.assertEqual(cfg.clients, {})

    def test_public_client_has_no_secret(self):
        cfg = oauth_config_from_env({"BRAINED_MCP_OAUTH_CLIENT_ID": "public"})
        self.assertIsNone(cfg.clients["public"].client_secret)


class OAuthEndpointTests(unittest.TestCase):
    def test_well_known_metadata(self):
        app = _oauth_app(dcr=True)
        status, _, body = _asgi_request(
            app, "GET", "/.well-known/oauth-authorization-server"
        )
        self.assertEqual(status, 200)
        meta = json.loads(body)
        self.assertEqual(meta["issuer"], "https://mcp.example.com")
        self.assertEqual(meta["token_endpoint"], "https://mcp.example.com/oauth/token")
        self.assertIn("authorization_code", meta["grant_types_supported"])
        self.assertIn("client_credentials", meta["grant_types_supported"])
        self.assertEqual(
            meta["registration_endpoint"],
            "https://mcp.example.com/oauth/register",
        )

        status, _, body = _asgi_request(
            app, "GET", "/.well-known/oauth-protected-resource"
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["resource"], "https://mcp.example.com")

    def test_no_registration_endpoint_without_dcr(self):
        app = _oauth_app(dcr=False)
        _, _, body = _asgi_request(
            app, "GET", "/.well-known/oauth-authorization-server"
        )
        self.assertNotIn("registration_endpoint", json.loads(body))

    def test_client_credentials_ok(self):
        app = _oauth_app()
        body = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "client_id": "mammouth",
                "client_secret": "s3cret",
            }
        ).encode()
        status, _, resp = _asgi_request(
            app,
            "POST",
            "/oauth/token",
            headers={"content-type": "application/x-www-form-urlencoded"},
            body=body,
        )
        self.assertEqual(status, 200)
        token = json.loads(resp)["access_token"]
        payload = _verify_access_token("master-token", token)
        self.assertEqual(payload["sub"], "mammouth")
        self.assertEqual(payload["scope"], "mcp")

    def test_client_credentials_basic_auth(self):
        app = _oauth_app()
        basic = base64.b64encode(b"mammouth:s3cret").decode()
        body = urllib.parse.urlencode({"grant_type": "client_credentials"}).encode()
        status, _, resp = _asgi_request(
            app,
            "POST",
            "/oauth/token",
            headers={
                "content-type": "application/x-www-form-urlencoded",
                "authorization": f"Basic {basic}",
            },
            body=body,
        )
        self.assertEqual(status, 200)
        self.assertIn("access_token", json.loads(resp))

    def test_client_credentials_bad_secret(self):
        app = _oauth_app()
        body = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "client_id": "mammouth",
                "client_secret": "mauvais",
            }
        ).encode()
        status, headers, resp = _asgi_request(
            app,
            "POST",
            "/oauth/token",
            headers={"content-type": "application/x-www-form-urlencoded"},
            body=body,
        )
        self.assertEqual(status, 401)
        self.assertEqual(json.loads(resp)["error"], "invalid_client")
        self.assertIn(b"www-authenticate", {k.lower() for k in headers})

    def test_unknown_client(self):
        app = _oauth_app()
        body = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "client_id": "inconnu",
                "client_secret": "x",
            }
        ).encode()
        status, _, _ = _asgi_request(
            app,
            "POST",
            "/oauth/token",
            headers={"content-type": "application/x-www-form-urlencoded"},
            body=body,
        )
        self.assertEqual(status, 401)

    def test_authorization_code_flow_with_pkce(self):
        app = _oauth_app(client_secret=None)  # client public : PKCE requis
        verifier = "v" * 64
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        qs = urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": "mammouth",
                "redirect_uri": "https://app.mammouth.ai/oauth/callback",
                "state": "xyz",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        ).encode()
        status, headers, _ = _asgi_request(
            app, "GET", "/oauth/authorize", query_string=qs
        )
        self.assertEqual(status, 302)
        location = headers[b"location"].decode()
        self.assertTrue(
            location.startswith("https://app.mammouth.ai/oauth/callback?code=")
        )
        self.assertIn("state=xyz", location)
        code = urllib.parse.parse_qs(urllib.parse.urlparse(location).query)["code"][0]

        def token_call(verifier_value):
            body = urllib.parse.urlencode(
                {
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": "https://app.mammouth.ai/oauth/callback",
                    "client_id": "mammouth",
                    "code_verifier": verifier_value,
                }
            ).encode()
            return _asgi_request(
                app,
                "POST",
                "/oauth/token",
                headers={"content-type": "application/x-www-form-urlencoded"},
                body=body,
            )

        # mauvais verifier -> invalid_grant, le code reste consommé ? non :
        # le code n'est consommé que si tout est valide -> on consomme avant PKCE,
        # donc un mauvais verifier consomme le code (usage unique, sûr).
        status, _, resp = token_call("mauvais-verifier")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(resp)["error"], "invalid_grant")
        # le code a été consommé : rejoué -> invalid_grant
        status, _, _ = token_call(verifier)
        self.assertEqual(status, 400)

    def test_authorization_code_flow_ok(self):
        app = _oauth_app()  # client confidentiel
        verifier = "v" * 64
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        qs = urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": "mammouth",
                "redirect_uri": "https://app.mammouth.ai/cb",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        ).encode()
        _, headers, _ = _asgi_request(app, "GET", "/oauth/authorize", query_string=qs)
        code = urllib.parse.parse_qs(
            urllib.parse.urlparse(headers[b"location"].decode()).query
        )["code"][0]
        body = urllib.parse.urlencode(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": "https://app.mammouth.ai/cb",
                "client_id": "mammouth",
                "client_secret": "s3cret",
                "code_verifier": verifier,
            }
        ).encode()
        status, _, resp = _asgi_request(
            app,
            "POST",
            "/oauth/token",
            headers={"content-type": "application/x-www-form-urlencoded"},
            body=body,
        )
        self.assertEqual(status, 200)
        payload = _verify_access_token("master-token", json.loads(resp)["access_token"])
        self.assertEqual(payload["sub"], "mammouth")

    def test_authorize_rejects_http_redirect(self):
        app = _oauth_app()
        qs = urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": "mammouth",
                "redirect_uri": "http://evil.example.com/cb",
            }
        ).encode()
        status, _, _ = _asgi_request(app, "GET", "/oauth/authorize", query_string=qs)
        self.assertEqual(status, 400)

    def test_authorize_accepts_loopback_http_redirect(self):
        # client natif (Claude Code, inspecteur MCP) : RFC 8252 §7.3
        app = _oauth_app(client_secret=None)
        qs = urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": "mammouth",
                "redirect_uri": "http://127.0.0.1:42123/callback",
                "code_challenge": "x" * 43,
                "code_challenge_method": "S256",
            }
        ).encode()
        status, headers, _ = _asgi_request(
            app, "GET", "/oauth/authorize", query_string=qs
        )
        self.assertEqual(status, 302)
        self.assertIn(b"location", {k.lower() for k in headers})

    def test_protected_resource_metadata_suffixed_path(self):
        # RFC 9728 §3.1 : le client peut suffixer le chemin de la ressource
        app = _oauth_app(dcr=True)
        status, _, body = _asgi_request(
            app, "GET", "/.well-known/oauth-protected-resource/mcp"
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(body)["authorization_servers"], ["https://mcp.example.com"]
        )

    def test_public_client_requires_pkce(self):
        app = _oauth_app(client_secret=None)
        qs = urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": "mammouth",
                "redirect_uri": "https://app.mammouth.ai/cb",
            }
        ).encode()
        status, _, resp = _asgi_request(app, "GET", "/oauth/authorize", query_string=qs)
        self.assertEqual(status, 400)
        self.assertIn("PKCE", json.loads(resp)["error_description"])

    def test_dynamic_client_registration(self):
        app = _oauth_app(dcr=True)
        body = json.dumps(
            {
                "client_name": "Mammouth",
                "redirect_uris": ["https://app.mammouth.ai/cb"],
            }
        ).encode()
        status, _, resp = _asgi_request(
            app,
            "POST",
            "/oauth/register",
            headers={"content-type": "application/json"},
            body=body,
        )
        self.assertEqual(status, 201)
        reg = json.loads(resp)
        self.assertTrue(reg["client_id"])
        self.assertTrue(reg["client_secret"])
        # le client enregistré peut obtenir un token en client_credentials
        body = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "client_id": reg["client_id"],
                "client_secret": reg["client_secret"],
            }
        ).encode()
        status, _, resp = _asgi_request(
            app,
            "POST",
            "/oauth/token",
            headers={"content-type": "application/x-www-form-urlencoded"},
            body=body,
        )
        self.assertEqual(status, 200)

    def test_dcr_disabled(self):
        app = _oauth_app(dcr=False)
        status, _, _ = _asgi_request(
            app,
            "POST",
            "/oauth/register",
            headers={"content-type": "application/json"},
            body=b"{}",
        )
        self.assertEqual(status, 404)

    def test_unsupported_grant(self):
        app = _oauth_app()
        body = urllib.parse.urlencode(
            {
                "grant_type": "password",
                "client_id": "mammouth",
                "client_secret": "s3cret",
            }
        ).encode()
        status, _, resp = _asgi_request(
            app,
            "POST",
            "/oauth/token",
            headers={"content-type": "application/x-www-form-urlencoded"},
            body=body,
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(resp)["error"], "unsupported_grant_type")


class BearerAcceptanceTests(unittest.TestCase):
    """Le middleware /mcp accepte le bearer statique ET les JWT du mini AS."""

    def _app(self):
        return _oauth_app()

    def test_static_token_accepted(self):
        status, _, _ = _asgi_request(
            self._app(),
            "POST",
            "/mcp",
            headers={"authorization": "Bearer master-token"},
        )
        self.assertEqual(status, 200)

    def test_oauth_jwt_accepted(self):
        token = _issue_access_token(
            "master-token", "https://mcp.example.com", "mammouth", 3600
        )
        status, _, _ = _asgi_request(
            self._app(), "POST", "/mcp", headers={"authorization": f"Bearer {token}"}
        )
        self.assertEqual(status, 200)

    def test_forged_jwt_rejected(self):
        token = _issue_access_token(
            "autre-master", "https://mcp.example.com", "mammouth", 3600
        )
        status, _, resp = _asgi_request(
            self._app(), "POST", "/mcp", headers={"authorization": f"Bearer {token}"}
        )
        self.assertEqual(status, 401)
        self.assertEqual(json.loads(resp), {"error": "unauthorized"})

    def test_expired_jwt_rejected(self):
        token = _issue_access_token(
            "master-token", "https://mcp.example.com", "mammouth", -10
        )
        status, _, _ = _asgi_request(
            self._app(), "POST", "/mcp", headers={"authorization": f"Bearer {token}"}
        )
        self.assertEqual(status, 401)

    def test_no_token_rejected(self):
        status, _, _ = _asgi_request(self._app(), "POST", "/mcp")
        self.assertEqual(status, 401)

    def test_unauthorized_advertises_resource_metadata(self):
        # sans cet en-tête, un client OAuth (connecteur « custom ») ne découvre
        # pas l'authorization server et échoue à l'authentification
        status, headers, _ = _asgi_request(self._app(), "POST", "/mcp")
        self.assertEqual(status, 401)
        self.assertEqual(
            headers[b"www-authenticate"],
            b'Bearer resource_metadata="https://mcp.example.com'
            b'/.well-known/oauth-protected-resource"',
        )

    def test_unauthorized_issuer_from_host_when_no_public_url(self):
        cfg = MCPOAuthConfig(clients={}, allow_dcr=True, public_url="")
        app = http_app(_FakeServer(), "master-token", oauth=cfg)
        status, headers, _ = _asgi_request(
            app,
            "POST",
            "/mcp",
            headers={
                "host": "poste-brained.tail112782.ts.net",
                "x-forwarded-proto": "https",
            },
        )
        self.assertEqual(status, 401)
        self.assertEqual(
            headers[b"www-authenticate"],
            b'Bearer resource_metadata="https://poste-brained.tail112782.ts.net'
            b'/.well-known/oauth-protected-resource"',
        )

    def test_unauthorized_without_oauth_has_no_hint(self):
        with unittest.mock.patch.dict(
            os.environ,
            {"BRAINED_MCP_OAUTH_CLIENT_ID": "", "BRAINED_MCP_OAUTH_DCR": "false"},
        ):
            app = http_app(_FakeServer(), "master-token")
        status, headers, _ = _asgi_request(app, "POST", "/mcp")
        self.assertEqual(status, 401)
        self.assertNotIn(b"www-authenticate", headers)

    def test_oauth_routes_public(self):
        # /.well-known/* et /oauth/* passent sans bearer (testé partout au-dessus)
        status, _, _ = _asgi_request(
            self._app(), "GET", "/.well-known/oauth-authorization-server"
        )
        self.assertEqual(status, 200)

    def test_inactive_oauth_keeps_bearer_only(self):
        with unittest.mock.patch.dict(
            os.environ,
            {"BRAINED_MCP_OAUTH_CLIENT_ID": "", "BRAINED_MCP_OAUTH_DCR": "false"},
        ):
            app = http_app(_FakeServer(), "master-token")
        # sans mini AS, /.well-known/* retombe sur le middleware bearer -> 401
        status, _, _ = _asgi_request(
            app, "GET", "/.well-known/oauth-authorization-server"
        )
        self.assertEqual(status, 401)
        status, _, _ = _asgi_request(
            app, "POST", "/mcp", headers={"authorization": "Bearer master-token"}
        )
        self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()
