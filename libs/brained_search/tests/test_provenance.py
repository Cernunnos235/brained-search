"""Provenance des passages et scores honnêtes, de la fusion jusqu'au serveur MCP.

Trois contrats vérifiés ici :

- chaque hit fusionné porte le détail de sa fusion (fournisseur, rang dans le
  moteur, familles d'index, corroboration), que le passage publie en
  ``metadata["provenance"]`` ;
- une erreur de scraping garde son ``code`` (403, timeout…) quand le scraper
  le connaît ;
- la sérialisation MCP ajoute ``provenance``, ``rank`` et ``score_kind``, et ne
  rend plus ``0.0`` pour un passage non noté.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import config as bs_config  # noqa: E402
from brained_search import mcp_server as bs_mcp  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.models import (  # noqa: E402
    Passage,
    SearchOptions,
    SearchRequest,
    SearchResult,
)
from brained_search.providers.base import SearchHit  # noqa: E402

try:  # pragma: no cover - dépend de l'extra `mcp`
    import mcp  # noqa: F401

    HAVE_MCP = True
except ImportError:  # pragma: no cover
    HAVE_MCP = False


def _request(**options) -> SearchRequest:
    return SearchRequest(
        brief="état de l'art du RAG hybride pour un usage interne",
        keyword_sets=[["RAG hybride"], ["fusion RRF"]],
        sources=["web"],
        options=SearchOptions(**options),
    )


def _tag(hit: SearchHit, provider: str, rank: int = 1) -> SearchHit:
    setattr(hit, "provider", provider)
    setattr(hit, "engine_rank", rank)
    return hit


class _Provider:
    """Fournisseur minimal : deux moteurs, mêmes URL à chaque requête."""

    name = "searxng"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def search(self, query, *, max_results=20, **kwargs):
        self.calls.append(query)
        return [
            SearchHit(
                title="A", url="https://alpha.example/a", snippet="rag", engine="google"
            ),
            SearchHit(
                title="B",
                url="https://beta.example/b",
                snippet="rrf",
                engine="startpage",
            ),
        ]


class MergeTagsTests(unittest.TestCase):
    """``_merge_web_hits`` compte les index et étiquette chaque hit retenu."""

    def test_mirrors_of_one_index_get_one_vote(self):
        orchestrator = bs_orch.UnifiedSearchOrchestrator(bs_config.BrainedSearchConfig())
        fused = orchestrator._merge_web_hits(
            [
                [_tag(SearchHit(title="G", url="https://a.example/x", engine="google"), "google")],
                [
                    _tag(
                        SearchHit(title="S", url="https://a.example/x", engine="startpage"),
                        "startpage",
                    )
                ],
                [
                    _tag(SearchHit(title="B", url="https://b.example/y", engine="brave"), "brave"),
                    _tag(SearchHit(title="M", url="https://b.example/y", engine="mojeek"), "mojeek", 2),
                ],
            ],
            [1.0, 1.0, 1.0],
        )
        by_url = {hit.url: hit for hit in fused}
        self.assertEqual(len(fused), 2)
        # Google + Startpage = une seule famille ; Brave + Mojeek = deux
        self.assertEqual(by_url["https://a.example/x"].fusion["families"], ["google"])
        self.assertEqual(by_url["https://a.example/x"].fusion["corroboration"], 1)
        self.assertEqual(
            by_url["https://b.example/y"].fusion["families"], ["brave", "mojeek"]
        )
        self.assertEqual(by_url["https://b.example/y"].fusion["corroboration"], 2)
        # deux familles passent devant une : c'est le but de la correction
        self.assertEqual(fused[0].url, "https://b.example/y")
        self.assertEqual(by_url["https://b.example/y"].fusion["rank"], 1)
        self.assertEqual(by_url["https://a.example/x"].fusion["rank"], 2)
        self.assertAlmostEqual(by_url["https://a.example/x"].fusion["score"], 1 / 61)

    def test_untagged_hits_fall_back_to_plain_rrf(self):
        orchestrator = bs_orch.UnifiedSearchOrchestrator(bs_config.BrainedSearchConfig())
        hits = [
            SearchHit(title="A", url="https://a.example/1", engine=""),
            SearchHit(title="B", url="https://b.example/2", engine=""),
        ]
        fused = orchestrator._merge_web_hits([hits], [1.0])
        self.assertEqual([hit.url for hit in fused], [hit.url for hit in hits])
        for hit in fused:
            self.assertEqual(hit.fusion["families"], [])
            self.assertEqual(hit.fusion["corroboration"], 0)
        # même classement et même score que ``rrf`` (k du config, rang 1 puis 2)
        k = orchestrator.config.rrf_k
        self.assertAlmostEqual(fused[0].fusion["score"], 1 / (k + 1))
        self.assertAlmostEqual(fused[1].fusion["score"], 1 / (k + 2))


class WebPassageProvenanceTests(unittest.IsolatedAsyncioTestCase):
    async def _research(self, fake_scrape):
        config = bs_config.BrainedSearchConfig(
            search_provider=_Provider(), llm1=lambda p: '{"answer": "ok"}'
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(max_urls=2).model_copy(update={"profile": "fast"})
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            return await orchestrator.research(request)

    async def test_web_passage_publishes_the_provenance_of_its_hit(self):
        async def fake_scrape(urls, **kwargs):
            pages = []
            for url in urls:
                page = {"text": f"passage {url}", "url": url, "title": "t", "date": None}
                if url.endswith("/a"):
                    # clés optionnelles du scraper : consommées si présentes
                    page["page_label"] = "p. 3"
                    page["content_type"] = "application/pdf"
                pages.append(page)
            return pages, []

        result = await self._research(fake_scrape)
        by_url = {p.url: p for p in result.passages if p.kind == "web"}
        alpha = by_url["https://alpha.example/a"]
        provenance = alpha.metadata["provenance"]
        self.assertEqual(provenance["provider"], "searxng")
        self.assertEqual(provenance["engine"], "google")
        self.assertEqual(provenance["engine_rank"], 1)
        # la famille est l'index lu, pas le fournisseur qui l'a interrogé
        self.assertEqual(provenance["index_families"], ["google"])
        self.assertEqual(provenance["corroboration_count"], 1)
        self.assertEqual(provenance["fusion_rank"], 1)
        self.assertIsInstance(provenance["fusion_score"], float)
        self.assertEqual(provenance["content_type"], "application/pdf")
        self.assertEqual(provenance["page_label"], "p. 3")
        # la page_label remonte aussi sur le passage lui-même
        self.assertEqual(alpha.page_label, "p. 3")
        # la sélection est inchangée à côté
        self.assertIn("selection", alpha.metadata)

        beta = by_url["https://beta.example/b"]
        self.assertEqual(beta.metadata["provenance"]["engine"], "startpage")
        # Startpage lit l'index Google : une seule famille, comme ci-dessus
        self.assertEqual(beta.metadata["provenance"]["index_families"], ["google"])
        self.assertEqual(beta.metadata["provenance"]["engine_rank"], 2)
        self.assertEqual(beta.metadata["provenance"]["fusion_rank"], 2)
        self.assertIsNone(beta.metadata["provenance"]["content_type"])
        self.assertIsNone(beta.metadata["provenance"]["page_label"])
        self.assertIsNone(beta.page_label)

    async def test_scrape_error_keeps_its_code(self):
        async def fake_scrape(urls, **kwargs):
            # tous les appels échouent, avec le code du scraper
            return [], [{"url": u, "error": "HTTP 403", "code": "403"} for u in urls]

        captured: list[dict] = []
        real = bs_orch.PartialError

        def spy(**kwargs):
            captured.append(kwargs)
            return real(**kwargs)

        config = bs_config.BrainedSearchConfig(search_provider=_Provider())
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(max_urls=2).model_copy(update={"profile": "fast"})
        with mock.patch.object(bs_orch, "PartialError", spy), mock.patch.object(
            bs_orch, "scrape_urls", fake_scrape
        ):
            result = await orchestrator.research(request)

        scrape_errors = [kw for kw in captured if kw.get("stage") == "scrape"]
        self.assertTrue(scrape_errors)
        self.assertEqual(scrape_errors[0]["code"], "403")
        # la trace garde le dictionnaire du scraper, code compris
        self.assertEqual(result.trace.pages_failed[0]["code"], "403")
        # et le ``PartialError`` le conserve jusqu'à la réponse
        error = next(e for e in result.partial_errors if e.stage == "scrape")
        self.assertEqual(error.code, "403")


class MemoryProvenanceTests(unittest.TestCase):
    def test_memory_passages_name_their_provider(self):
        class _Hit:
            id = "m1"
            text = "un souvenir"
            quote = "un souvenir"
            url = "https://memory.example/1"
            title = "t"
            published_at = "2026-01-01"
            fetched_at = "2026-01-02"
            score = 0.5

        orchestrator = bs_orch.UnifiedSearchOrchestrator(bs_config.BrainedSearchConfig())
        passage = orchestrator._memory_passages([_Hit()])[0]
        self.assertEqual(passage.metadata["provenance"], {"provider": "memory"})


class _SearchOrchestrator:
    """Orchestrateur minimal : rend le ``SearchResult`` préparé."""

    def __init__(self) -> None:
        self.config = bs_config.BrainedSearchConfig()
        self.last_passages: dict = {}
        self.result = SearchResult(
            search_id="s1",
            answer="ok",
            passages=[
                Passage(
                    id="w1",
                    kind="web",
                    text="page notée par le reranker",
                    source="https://a.example/page",
                    url="https://a.example/page",
                    rerank_score=0.7,
                    metadata={
                        "provenance": {
                            "provider": "searxng",
                            "engine": "google",
                            "engine_rank": 1,
                            "index_families": ["google", "brave"],
                            "fusion_rank": 1,
                            "fusion_score": 0.03,
                            "corroboration_count": 2,
                            "content_type": None,
                            "page_label": None,
                        }
                    },
                ),
                Passage(
                    id="r1",
                    kind="rag",
                    text="document interne",
                    source="rag.pdf",
                    score=0.42,
                ),
                Passage(
                    id="w2",
                    kind="web",
                    text="page non notée",
                    source="https://b.example/page",
                    url="https://b.example/page",
                ),
            ],
        )

    async def research(self, request):
        return self.result

    async def research_raw(self, request):
        return self.result


_FAST_ARGUMENTS = {"brief": "état de l'art", "keyword_sets": [{"keywords": ["rag"]}]}


@unittest.skipUnless(HAVE_MCP, "paquet mcp absent (extra 'mcp')")
class McpPassagePayloadTests(unittest.IsolatedAsyncioTestCase):
    async def _fast_search(self):
        server = bs_mcp.create_server(_SearchOrchestrator())
        body = await server.call_tool("fast_search", _FAST_ARGUMENTS)
        return json.loads(body[0].text)

    async def test_passages_carry_provenance_rank_and_an_honest_score(self):
        body = await self._fast_search()
        passages = body["passages"]
        self.assertEqual([p["rank"] for p in passages], [1, 2, 3])

        reranked = passages[0]
        self.assertEqual(reranked["score"], 0.7)
        self.assertEqual(reranked["score_kind"], "rerank")
        self.assertEqual(reranked["provenance"]["engine"], "google")
        self.assertEqual(reranked["provenance"]["index_families"], ["google", "brave"])

        rag = passages[1]
        self.assertEqual(rag["score"], 0.42)
        self.assertEqual(rag["score_kind"], "rag")
        self.assertEqual(rag["provenance"], {})

        unscored = passages[2]
        self.assertIsNone(unscored["score"])
        self.assertEqual(unscored["score_kind"], "none")

    async def test_get_source_exposes_the_provenance(self):
        # même instance : ``get_source`` ressert les passages de la recherche
        server = bs_mcp.create_server(_SearchOrchestrator())
        await server.call_tool("fast_search", _FAST_ARGUMENTS)
        body = json.loads((await server.call_tool("get_source", {"id": "w1"}))[0].text)
        self.assertEqual(body["provenance"]["provider"], "searxng")
        self.assertEqual(body["provenance"]["fusion_rank"], 1)
        self.assertEqual(body["rank"], 1)
        self.assertEqual(body["score_kind"], "rerank")
        self.assertEqual(body["score"], 0.7)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
