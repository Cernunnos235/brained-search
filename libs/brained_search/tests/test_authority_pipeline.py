"""Registre d'autorité dans le pipeline : fusion, rerank, plafond et présélection.

Quatre contrats vérifiés ici (``authority.py`` branché sur l'orchestrateur) :

- en mode ``weighted``, une page officielle remonte **avant** la présélection de
  sel_LLM (bonus de fusion) ; en mode ``registry`` la fusion ne bouge pas ;
- au rerank, les pages Web officielles remontent (``registry`` comme
  ``weighted``), ``off`` ne départage rien ;
- en mode ``weighted``, au moins deux pages officielles figurent dans les dix
  premières, sans promotion sous le plancher de 20 % ;
- chaque passage Web publie son niveau dans ``provenance["authority_tier"]``.
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import config as bs_config  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.categories import WebQuery  # noqa: E402
from brained_search.fusion import rrf_by_family  # noqa: E402
from brained_search.models import (  # noqa: E402
    Passage,
    SearchOptions,
    SearchRequest,
    Trace,
)
from brained_search.providers.base import SearchHit  # noqa: E402

#: Domaine du registre (France) : ``official`` quel que soit l'ordre.
OFFICIAL = "https://www.service-public.fr/particuliers/vosdroits/F123"
#: Domaine inconnu du registre : aucun niveau.
UNKNOWN = "https://alpha.example/a"


def _hit(url: str, engine: str, rank: int = 1) -> SearchHit:
    hit = SearchHit(title=url, url=url, snippet="extrait", engine=engine)
    setattr(hit, "provider", engine)
    setattr(hit, "engine_rank", rank)
    return hit


def _request(**options) -> SearchRequest:
    return SearchRequest(
        brief="état de l'art du RAG hybride pour un usage interne",
        keyword_sets=[["RAG hybride"]],
        sources=["web"],
        options=SearchOptions(**options),
    )


def _settings(request: SearchRequest, config: bs_config.BrainedSearchConfig):
    return bs_orch.effective_settings(request, bs_config.PROFILES["balanced"], config)


class WeightedFusionBoostTests(unittest.TestCase):
    """``_merge_web_hits`` : bonus de fusion en ``weighted``, rien en ``registry``."""

    @staticmethod
    def _lists():
        # l'officielle arrive dernière dans chaque classement de fournisseur
        first = [_hit(f"https://d{i}.example/x", "google", i) for i in (1, 2, 3)]
        first.append(_hit(OFFICIAL, "google", 4))
        second = [_hit(f"https://d{i}.example/x", "brave", i) for i in (1, 2, 3)]
        second.append(_hit(OFFICIAL, "brave", 4))
        return [first, second]

    def _merge(self, mode: str):
        orchestrator = bs_orch.UnifiedSearchOrchestrator(
            bs_config.BrainedSearchConfig()
        )
        lists = self._lists()
        fused = orchestrator._merge_web_hits(
            lists, [1.0, 1.0], authority_mode=mode, country="fr"
        )
        return orchestrator, fused

    def test_official_url_moves_above_the_others_in_weighted_mode(self):
        _orchestrator, fused = self._merge("weighted")
        self.assertEqual(fused[0].url, OFFICIAL)
        self.assertEqual(
            [hit.url for hit in fused[1:]],
            [
                "https://d1.example/x",
                "https://d2.example/x",
                "https://d3.example/x",
            ],
        )
        self.assertEqual(fused[0].authority_tier, "official")
        self.assertEqual(fused[1].authority_tier, "")
        self.assertEqual(fused[0].fusion["rank"], 1)

    def test_registry_mode_keeps_the_fusion_order(self):
        orchestrator, fused = self._merge("registry")
        expected, _families = rrf_by_family(
            self._lists(),
            k=orchestrator.config.rrf_k,
            id_of=lambda hit: hit.url,
            weights=[1.0, 1.0],
            family_of=lambda hit: hit.engine,
        )
        self.assertEqual([hit.url for hit in fused], [h.url for h, _ in expected])
        # l'officielle reste dernière : le registre ne réordonne pas la fusion
        self.assertEqual(fused[-1].url, OFFICIAL)
        self.assertEqual(fused[-1].authority_tier, "official")


def _passage(pid: str, tier: str, url: str, text: str, score: float) -> Passage:
    provenance = {"provider": "searxng", "authority_tier": tier or None}
    return Passage(
        id=pid,
        kind="web",
        text=text,
        source=url,
        url=url,
        rerank_score=score,
        metadata={"provenance": provenance},
    )


def _fixed_reranker(scores: dict[str, float]):
    def reranker(query, passages):
        for passage in passages:
            passage.rerank_score = scores[passage.id]
        return passages

    return reranker


class RerankBoostTests(unittest.TestCase):
    """``_fuse_and_rerank`` : le niveau officiel départage le rerank."""

    def _fuse(self, mode: str, scores: dict[str, float], passages: list[Passage]):
        config = bs_config.BrainedSearchConfig(reranker=_fixed_reranker(scores))
        request = _request(use_reranker=True, authority_mode=mode)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        return orchestrator._fuse_and_rerank(
            request, _settings(request, config), [], passages
        )

    @staticmethod
    def _tied() -> list[Passage]:
        # scores égaux : seul le registre peut départager, et le tri est stable
        return [
            _passage("w1", "", "https://alpha.example/a", "page quelconque", 0.5),
            _passage(
                "w2",
                "official",
                "https://www.service-public.fr/b",
                "page officielle",
                0.5,
            ),
        ]

    def test_registry_mode_puts_the_official_page_first(self):
        fused = self._fuse("registry", {"w1": 0.5, "w2": 0.5}, self._tied())
        self.assertEqual([p.id for p in fused], ["w2", "w1"])

    def test_off_mode_keeps_the_tie_break(self):
        fused = self._fuse("off", {"w1": 0.5, "w2": 0.5}, self._tied())
        self.assertEqual([p.id for p in fused], ["w1", "w2"])


class TopNConstraintTests(unittest.TestCase):
    """``weighted`` : deux pages officielles dans les dix premières."""

    @staticmethod
    def _passages() -> list[Passage]:
        passages = [
            _passage(
                f"w{i}",
                "",
                f"https://d{i}.example/x",
                f"page non officielle {i}",
                1.0 - 0.05 * (i - 1),
            )
            for i in range(1, 11)
        ]
        # officielles classées au-delà de la dixième place
        passages += [
            _passage("w11", "official", OFFICIAL, "page officielle une", 0.30),
            _passage(
                "w12",
                "official",
                "https://www.ameli.fr/x",
                "page officielle deux",
                0.25,
            ),
            _passage(
                "w13",
                "official",
                "https://www.urssaf.fr/x",
                "page officielle trois",
                0.20,
            ),
        ]
        return passages

    def _fuse(self, mode: str, passages: list[Passage]):
        scores = {p.id: p.rerank_score for p in passages}
        config = bs_config.BrainedSearchConfig(reranker=_fixed_reranker(scores))
        request = _request(use_reranker=True, authority_mode=mode)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        return orchestrator._fuse_and_rerank(
            request, _settings(request, config), [], passages
        )

    def test_two_official_pages_enter_the_top_ten(self):
        fused = self._fuse("weighted", self._passages())
        top = fused[:10]
        self.assertEqual(
            sum(
                1
                for p in top
                if p.metadata["provenance"]["authority_tier"] == "official"
            ),
            2,
        )

    def test_scores_below_the_floor_promote_nothing(self):
        passages = self._passages()
        for index, score in zip(("w11", "w12", "w13"), (0.07, 0.06, 0.05)):
            next(p for p in passages if p.id == index).rerank_score = score
        fused = self._fuse("weighted", passages)
        self.assertEqual(
            [
                p.id
                for p in fused[:10]
                if p.metadata["provenance"]["authority_tier"] == "official"
            ],
            [],
        )

    def test_registry_mode_promotes_nothing(self):
        fused = self._fuse("registry", self._passages())
        self.assertEqual(
            [
                p.id
                for p in fused[:10]
                if p.metadata["provenance"]["authority_tier"] == "official"
            ],
            [],
        )


class PreferAuthorityTests(unittest.TestCase):
    """``prefer_authority`` n'est vrai qu'en mode ``weighted``."""

    def _captured(self, mode: str) -> dict:
        request = _request(max_urls=1, authority_mode=mode)
        config = bs_config.BrainedSearchConfig(llm1=None, llm2=None)
        settings = _settings(request, config)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        captured: dict = {}

        async def fake_select_urls(*args, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                selected=[],
                rejected=[],
                used_fallback=True,
                cached=False,
                fallback_reason=None,
                model_count=0,
                overlap_with_rules=None,
            )

        hit = _hit(OFFICIAL, "google")
        with mock.patch.object(bs_orch, "select_urls", fake_select_urls):
            asyncio.run(
                orchestrator._scrape_web_hits(
                    request,
                    settings,
                    Trace(),
                    [],
                    lambda: 10.0,
                    [hit],
                    plugin_scraper_hits=[],
                    plugin_scraper_names={},
                )
            )
        return captured

    def test_weighted_mode_prefers_the_authority_registry(self):
        self.assertIs(self._captured("weighted").get("prefer_authority"), True)

    def test_other_modes_do_not(self):
        for mode in ("registry", "off"):
            self.assertIs(self._captured(mode).get("prefer_authority"), False, mode)


class _Provider:
    """Fournisseur minimal : une page officielle et une page inconnue."""

    name = "searxng"

    def __init__(self, hits):
        self._hits = hits

    async def search(self, query, *, max_results=20, **kwargs):
        return list(self._hits)


class _SearchProvider(_Provider):
    def __init__(self):
        super().__init__(
            [
                SearchHit(
                    title="officielle",
                    url=OFFICIAL,
                    snippet="rag",
                    engine="google",
                ),
                SearchHit(
                    title="inconnue", url=UNKNOWN, snippet="rrf", engine="google"
                ),
            ]
        )


class WebPassageAuthorityTests(unittest.IsolatedAsyncioTestCase):
    """La provenance du passage porte le niveau du registre (ou ``None``)."""

    async def test_web_passage_publishes_its_authority_tier(self):
        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {"text": f"passage {url}", "url": url, "title": "t", "date": None}
                    for url in urls
                ],
                [],
            )

        config = bs_config.BrainedSearchConfig(
            search_provider=_SearchProvider(), llm1=lambda p: '{"answer": "ok"}'
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(max_urls=2).model_copy(update={"profile": "fast"})
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(request)

        by_url = {p.url: p for p in result.passages if p.kind == "web"}
        self.assertEqual(
            by_url[OFFICIAL].metadata["provenance"]["authority_tier"], "official"
        )
        self.assertIsNone(by_url[UNKNOWN].metadata["provenance"]["authority_tier"])


class ScrapeQueryTests(unittest.TestCase):
    """Le lot lu reçoit la requête du premier ensemble (pages de PDF par BM25)."""

    def test_scrape_calls_receive_the_group_query(self):
        request = SearchRequest(
            brief="état de l'art du RAG hybride pour un usage interne",
            keyword_sets=[["RAG hybride"]],
            web_queries=[WebQuery(keywords=["RAG hybride"])],
            sources=["web"],
            options=SearchOptions(max_urls=1),
        )
        config = bs_config.BrainedSearchConfig(llm1=None, llm2=None)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        calls: list[dict] = []

        async def fake_select_urls(*args, **kwargs):
            return SimpleNamespace(
                selected=[
                    {
                        "url": UNKNOWN,
                        "score": 0.5,
                        "page_type": "page",
                        "date": None,
                        "reason": "",
                    }
                ],
                rejected=[],
                used_fallback=True,
                cached=False,
                fallback_reason=None,
                model_count=0,
                overlap_with_rules=None,
            )

        async def fake_scrape(urls, **kwargs):
            calls.append({"urls": list(urls), **kwargs})
            return (
                [
                    {"text": f"passage {url}", "url": url, "title": "t", "date": None}
                    for url in urls
                ],
                [],
            )

        with (
            mock.patch.object(bs_orch, "select_urls", fake_select_urls),
            mock.patch.object(bs_orch, "scrape_urls", fake_scrape),
        ):
            asyncio.run(
                orchestrator._scrape_web_hits(
                    request,
                    _settings(request, config),
                    Trace(),
                    [],
                    lambda: 10.0,
                    [_hit(OFFICIAL, "google")],
                    plugin_scraper_hits=[],
                    plugin_scraper_names={},
                )
            )
        # la vague principale a bien lu l'URL sélectionnée, avec la requête
        self.assertIn([UNKNOWN], [call["urls"] for call in calls])
        self.assertEqual({call.get("query") for call in calls}, {"RAG hybride"})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
