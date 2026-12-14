"""Tests de la chaîne de recherche unifiée (fusion, sel_LLM, options, orchestrateur).

Couverture des corrections à fort effet sur les résultats :
- les valeurs explicites (curseurs, appels MCP) l'emportent sur le profil ;
- les expressions de plusieurs mots restent un seul terme (citées) ;
- les URL rendues par sel_LLM sont normalisées puis rattachées aux résultats du
  moteur, et la sélection est complétée par le repli par règles ;
- la fusion RRF fait remonter une URL trouvée par plusieurs requêtes ;
- une page ne peut plus remplir tout le contexte (plafond par URL/domaine) ;
- le cache de recherche se réutilise quand l'état des moteurs change, et les
  réponses vides ne repartent pas à chaque appel.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import config as bs_config  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.fusion import (  # noqa: E402
    cap_per_source,
    dedupe_near_duplicates,
    freshness_bonus,
    jaccard_estimate,
    minhash_signature,
    ranking_key,
    rrf,
)
from brained_search.llm1 import build_passages_block, synthesize  # noqa: E402
from brained_search.llm2 import (  # noqa: E402
    clean_variant,
    expand_queries,
    guess_page_type,
    parse_llm2_json,
    queries_for_gaps,
    rule_based_select,
    select_urls,
)
from brained_search.models import (  # noqa: E402
    MAX_LANGUAGES,
    LLMFallback,
    Passage,
    SearchOptions,
    SearchRequest,
    limit_languages,
)
from brained_search.providers.base import SearchHit  # noqa: E402
from brained_search.providers.searxng import (  # noqa: E402
    MAX_LANGUAGES as searxng_max_languages,
)
from brained_search.providers.searxng import STANDARD_CATEGORIES  # noqa: E402
from brained_search.providers.searxng import SearXNGProvider  # noqa: E402


def _request(**options) -> SearchRequest:
    return SearchRequest(
        brief="état de l'art du RAG hybride pour un usage interne",
        keyword_sets=[["RAG hybride"], ["fusion RRF"]],
        sources=["web"],
        options=SearchOptions(**options),
    )


def _hits() -> list[SearchHit]:
    return [
        SearchHit(
            title="A",
            url="https://alpha.example/a",
            snippet="rag hybride",
            engine="bing",
        ),
        SearchHit(
            title="B",
            url="https://beta.example/b",
            snippet="fusion rrf",
            engine="google",
        ),
        SearchHit(
            title="C", url="https://gamma.example/c", snippet="autre", engine="mojeek"
        ),
        SearchHit(
            title="D",
            url="https://www.alpha.example/d",
            snippet="alpha bis",
            engine="bing",
        ),
        SearchHit(
            title="E", url="https://alpha.example/e", snippet="alpha ter", engine="bing"
        ),
        SearchHit(
            title="F", url="https://delta.example/f", snippet="delta", engine="brave"
        ),
    ]


class OptionsTests(unittest.TestCase):
    def test_profile_only_provides_defaults(self):
        profile = bs_config.PROFILES["balanced"]
        settings = bs_orch.effective_settings(
            _request(), profile, bs_config.BrainedSearchConfig()
        )
        self.assertEqual(settings.max_urls, profile["max_urls"])
        self.assertEqual(settings.max_passages, profile["max_passages"])
        self.assertEqual(settings.results_per_query, profile["results_per_query"])

    def test_explicit_values_win_even_above_profile(self):
        profile = bs_config.PROFILES["fast"]  # max_urls = 4, max_passages = 28
        settings = bs_orch.effective_settings(
            _request(
                max_urls=20,
                max_passages=90,
                deadline_s=120,
                results_per_query=40,
                rag_top_k=30,
            ),
            profile,
            bs_config.BrainedSearchConfig(),
        )
        self.assertEqual(settings.max_urls, 20)
        self.assertEqual(settings.max_passages, 90)
        self.assertEqual(settings.deadline_s, 120)
        self.assertEqual(settings.results_per_query, 40)
        self.assertEqual(settings.rag_top_k, 30)

    def test_locked_options_are_locked_by_the_ui_only(self):
        """``locks`` décrit ce que l'interface désactive, pas ce que le moteur impose.

        Le serveur MCP expose ces paramètres : un appelant garde la main.
        """
        fast = bs_config.PROFILES["fast"]
        self.assertEqual(fast["locks"], {"query_variants": 0, "second_pass": False})
        settings = bs_orch.effective_settings(
            _request(second_pass=True),
            fast,
            bs_config.BrainedSearchConfig(),
        )
        self.assertTrue(settings.second_pass)

    def test_config_supplies_scraping_defaults(self):
        config = bs_config.BrainedSearchConfig(
            max_page_bytes=123_456, use_jina_fallback=False
        )
        settings = bs_orch.effective_settings(
            _request(), bs_config.PROFILES["balanced"], config
        )
        self.assertEqual(settings.max_page_bytes, 123_456)
        self.assertFalse(settings.use_jina_fallback)


class PresetAndToggleTests(unittest.TestCase):
    """Réglages par défaut : reranking désactivé, vérification lexicale active.

    Les valeurs sont celles des trois outils de recherche (``PROFILE_TOOLS``) :
    délais globaux 29/75/135 s, aucune variante de requête hors
    ``deep_brained_search``, et ``max_passages_per_url`` de 4 / 6 / 7 pour
    ``fast`` / ``balanced`` / ``extended``. ``semantic_verify`` et
    ``strict_citations`` restent opt-in.
    """

    def test_lexical_check_is_free_and_on_semantic_and_strict_stay_opt_in(self):
        options = SearchOptions()
        self.assertFalse(options.use_reranker)
        self.assertTrue(options.verify_citations)
        self.assertFalse(options.semantic_verify)
        self.assertFalse(options.strict_citations)

    def test_profile_deadlines(self):
        self.assertEqual(bs_config.PROFILES["fast"]["deadline_s"], 29.0)
        self.assertEqual(bs_config.PROFILES["balanced"]["deadline_s"], 87.0)
        self.assertEqual(bs_config.PROFILES["extended"]["deadline_s"], 159.0)

    def test_profiles_mirror_the_mcp_tools(self):
        """Chaque profil porte le nom et les valeurs de l'outil équivalent."""
        self.assertEqual(
            bs_config.PROFILE_TOOLS,
            {
                "fast": "fast_search",
                "balanced": "brained_search",
                "extended": "deep_brained_search",
            },
        )
        self.assertEqual(bs_config.resolve_profile("deep_brained_search"), "extended")
        # anciens noms du profil ``extended`` (``deep``, puis ``long``) :
        # traduits, pas de repli silencieux sur ``balanced``
        self.assertEqual(bs_config.resolve_profile("deep"), "extended")
        self.assertEqual(bs_config.resolve_profile("long"), "extended")
        self.assertEqual(
            bs_config.BrainedSearchConfig().profile_settings("deep")["deadline_s"],
            159.0,
        )
        self.assertFalse(bs_config.profile_synthesizes("fast_search"))
        self.assertTrue(bs_config.profile_synthesizes("brained_search"))
        self.assertEqual(bs_config.profile_max_keyword_sets("fast_search"), 3)
        self.assertEqual(bs_config.profile_max_keyword_sets("brained_search"), 3)
        self.assertEqual(bs_config.profile_max_keyword_sets("deep_brained_search"), 4)

    def test_fast_profile_limits(self):
        fast = bs_config.PROFILES["fast"]
        self.assertEqual(fast["results_per_query"], 24)
        self.assertEqual(fast["rag_top_k"], 15)  # 10 × 1,5
        self.assertEqual(fast["max_passages"], 26)
        self.assertEqual(fast["max_tokens"], 42_000)
        # le profil alimente bien les réglages effectifs
        settings = bs_orch.effective_settings(
            _request(), fast, bs_config.BrainedSearchConfig()
        )
        self.assertEqual(settings.results_per_query, 24)
        self.assertEqual(settings.rag_top_k, 15)
        self.assertEqual(settings.max_passages, 26)
        self.assertEqual(settings.max_tokens, 42_000)

    def test_reading_target_and_reserve_follow_the_profile(self):
        """Pages lues et réserve par profil (4.md §4.47).

        ``balanced`` et ``extended`` gardent une réserve d'une page et demie les
        pages lues ; ``fast`` s'en tient à deux pages de secours : la
        présélection demande ``max_urls + reserve_urls`` URL au modèle, et
        raccourcir cette liste est le seul levier qui réduise vraiment son
        délai.
        """
        expected = {"fast": (8, 2), "balanced": (8, 4), "extended": (10, 6)}
        for profile, (read, reserve) in expected.items():
            settings = bs_orch.effective_settings(
                _request(), bs_config.PROFILES[profile], bs_config.BrainedSearchConfig()
            )
            self.assertEqual(settings.max_urls, read, f"profil {profile}")
            self.assertEqual(settings.reserve_urls, reserve, f"profil {profile}")
        for profile in ("balanced", "extended"):
            read, reserve = expected[profile]
            self.assertGreaterEqual(
                read + reserve,
                int(read * 1.5),
                f"profil {profile} : réserve trop courte pour un remplacement",
            )

    def test_the_fast_stage_caps_fit_in_its_deadline(self):
        """Ce sont des plafonds, pas des réservations : l'échéance arbitre.

        La somme peut dépasser la deadline (4.md §4.46) ; ce qui doit tenir,
        c'est la recherche plus la présélection, en laissant de quoi lire.
        """
        fast = bs_config.PROFILES["fast"]
        caps = fast["stage_caps"]
        self.assertEqual(caps, {"search": 9.5, "select": 17.0, "scrape": 7.0})
        self.assertLessEqual(
            caps["search"] + caps["select"], fast["deadline_s"] - 2.5,
            "la lecture garde au moins 2,5 s sur une deadline de 29 s",
        )

    def test_max_passages_per_url_follows_the_profile(self):
        expected = {"fast": 4, "balanced": 6, "extended": 7}
        for profile, per_url in expected.items():
            settings = bs_orch.effective_settings(
                _request(), bs_config.PROFILES[profile], bs_config.BrainedSearchConfig()
            )
            self.assertEqual(
                settings.max_passages_per_url,
                per_url,
                f"profil {profile} : {per_url} passages max par URL",
            )

    def test_explicit_max_passages_per_url_wins(self):
        settings = bs_orch.effective_settings(
            _request(max_passages_per_url=3),
            bs_config.PROFILES["balanced"],
            bs_config.BrainedSearchConfig(),
        )
        self.assertEqual(settings.max_passages_per_url, 3)

    def test_profile_deadline_reaches_effective_settings(self):
        for profile in ("fast", "balanced", "extended"):
            settings = bs_orch.effective_settings(
                _request(), bs_config.PROFILES[profile], bs_config.BrainedSearchConfig()
            )
            self.assertEqual(
                settings.deadline_s, bs_config.PROFILES[profile]["deadline_s"]
            )

    def test_explicit_deadline_still_wins(self):
        settings = bs_orch.effective_settings(
            _request(deadline_s=200),
            bs_config.PROFILES["fast"],
            bs_config.BrainedSearchConfig(),
        )
        self.assertEqual(settings.deadline_s, 200)


class RerankerToggleTests(unittest.TestCase):
    """Le reranker n'est appelé que si ``use_reranker`` est vrai."""

    @staticmethod
    def _passages() -> list[Passage]:
        return [
            Passage(
                id="w1",
                kind="web",
                text="fusion RRF et recherche hybride",
                source="https://alpha.example/1",
                url="https://alpha.example/1",
            ),
            Passage(
                id="w2",
                kind="web",
                text="sujet sans rapport avec la requête",
                source="https://beta.example/2",
                url="https://beta.example/2",
            ),
        ]

    def _run_fuse(self, **options):
        calls: list[str] = []

        def reranker(query, passages):
            calls.append(query)
            return list(reversed(passages))

        config = bs_config.BrainedSearchConfig(reranker=reranker)
        request = _request(**options)
        settings = bs_orch.effective_settings(
            request, bs_config.PROFILES["balanced"], config
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        fused = orchestrator._fuse_and_rerank(request, settings, self._passages(), [])
        return calls, fused

    def test_reranker_is_skipped_by_default(self):
        calls, fused = self._run_fuse()
        self.assertEqual(calls, [], "aucun appel au reranker sans use_reranker")
        self.assertEqual({p.id for p in fused}, {"w1", "w2"})

    def test_reranker_runs_when_enabled(self):
        calls, fused = self._run_fuse(use_reranker=True)
        self.assertEqual(len(calls), 1)
        # le reranker a rendu les passages inversés : l'ordre est conservé
        self.assertEqual([p.id for p in fused], ["w2", "w1"])


class ConfigEnvTests(unittest.TestCase):
    def test_new_prefix_is_read(self):
        with mock.patch.dict(
            "os.environ", {"BRAINED_MAX_PAGE_BYTES": "1500"}, clear=False
        ):
            self.assertEqual(bs_config._env_int("MAX_PAGE_BYTES", 2_000_000), 1500)

    def test_legacy_prefix_still_accepted(self):
        with mock.patch.dict(
            "os.environ", {"BRAINDED_JINA_FALLBACK": "false"}, clear=False
        ):
            self.assertFalse(bs_config._env_bool("JINA_FALLBACK", True))

    def test_documented_env_vars_are_actually_read(self):
        env = {"BRAINED_MAX_PAGE_BYTES": "999000", "BRAINED_JINA_FALLBACK": "false"}
        with mock.patch.dict("os.environ", env, clear=False):
            config = bs_config.BrainedSearchConfig()
        self.assertEqual(config.max_page_bytes, 999_000)
        self.assertFalse(config.use_jina_fallback)


class ModelTests(unittest.TestCase):
    def test_multi_word_expression_is_not_quoted_automatically(self):
        """Régression : les guillemets d'office forçaient une correspondance exacte.

        Une expression de plusieurs mots reste un seul terme côté requête, mais
        sans guillemets ajoutés : SearXNG applique alors un ET implicite, bien
        moins restrictif qu'une expression exacte.
        """
        request = SearchRequest(
            brief="un brief suffisamment long",
            keyword_sets=[["RAG hybride", "RRF"]],
        )
        self.assertEqual(request.queries(), ["RAG hybride RRF"])

    def test_quotes_typed_by_the_caller_are_preserved(self):
        request = SearchRequest(
            brief="un brief suffisamment long",
            keyword_sets=[['"RAG hybride"']],
        )
        self.assertEqual(request.queries(), ['"RAG hybride"'])

    def test_query_hint_combines_brief_and_keywords(self):
        request = SearchRequest(
            brief="un brief suffisamment long",
            keyword_sets=[["kotaemon", "RRF"]],
        )
        hint = request.query_hint()
        self.assertIn("kotaemon", hint)
        self.assertIn("un brief", hint)


class LanguageSelectionTests(unittest.TestCase):
    """Chaque langue cochée coûte une requête SearXNG : la sélection est bornée."""

    def test_selection_within_the_limit_is_untouched(self):
        self.assertEqual(limit_languages(["fr", "en"]), (["fr", "en"], None))

    def test_selection_above_the_limit_is_trimmed_and_reported(self):
        kept, warning = limit_languages(["fr", "en", "de", "it", "es"])
        self.assertEqual(kept, ["fr", "en", "de"])
        self.assertEqual(len(kept), MAX_LANGUAGES)
        self.assertIn("it", warning)
        self.assertIn("es", warning)

    def test_empty_language_codes_do_not_count(self):
        self.assertEqual(limit_languages(["", "fr", None]), (["fr"], None))

    def test_provider_cap_is_the_contract_cap(self):
        self.assertEqual(searxng_max_languages, MAX_LANGUAGES)


class FusionTests(unittest.TestCase):
    def test_rrf_rewards_urls_found_by_several_queries(self):
        hits = _hits()
        first = [hits[0], hits[1], hits[2]]
        second = [hits[1], hits[3]]
        fused = rrf([first, second], k=60, id_of=lambda h: h.url)
        self.assertEqual(fused[0][0].url, hits[1].url)

    def test_rrf_weights_favour_primary_queries(self):
        hits = _hits()
        fused = rrf(
            [[hits[0]], [hits[1]]],
            k=60,
            id_of=lambda h: h.url,
            weights=[1.0, 0.5],
        )
        self.assertEqual(fused[0][0].url, hits[0].url)

    def test_rrf_tie_order_does_not_depend_on_list_order(self):
        """À scores égaux, l'ordre des sources ne doit pas changer la sortie :
        c'est ce qui rend le RRF reproductible quand un plugin s'ajoute."""
        for permutation in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            hits = _hits()
            lists = [[hits[i]] for i in permutation]
            fused = rrf(lists, id_of=lambda h: h.url)
            self.assertEqual(
                [hit.url for hit, _score in fused],
                [hits[0].url, hits[1].url, hits[2].url],
            )
            self.assertEqual(
                {hit.url for hit, _ in fused}, {hits[i].url for i in permutation}
            )

    def test_rrf_tie_breaks_on_alphabetical_url(self):
        hits = _hits()
        fused = rrf([[hits[5]], [hits[3]]], id_of=lambda h: h.url)
        self.assertEqual(
            [hit.url for hit, _score in fused],
            ["https://delta.example/f", "https://www.alpha.example/d"],
        )

    def test_rrf_tie_breaks_on_tuple_identifier(self):
        """L'identifiant tuple ``(doc_id, extrait)`` de l'orchestrateur est
        aussi départagé par sa représentation texte."""
        a = ("doc-b", "texte commun")
        b = ("doc-a", "texte commun")
        fused = rrf([[a], [b]], id_of=lambda x: x)
        self.assertEqual([item for item, _score in fused], [b, a])

    def test_rrf_accumulation_still_beats_the_tie_break(self):
        hits = _hits()
        # gamma cumule deux listes : son score passe devant, même si son URL
        # est la dernière alphabétiquement parmi les ex æquo.
        fused = rrf(
            [[hits[2]], [hits[2]], [hits[0]], [hits[3]], [hits[5]]],
            id_of=lambda h: h.url,
        )
        self.assertEqual(fused[0][0].url, hits[2].url)
        self.assertGreater(fused[0][1], fused[1][1])
        self.assertEqual(
            [hit.url for hit, _score in fused[1:]],
            sorted([hits[i].url for i in (0, 3, 5)]),
        )

    def test_rrf_zero_weight_list_is_ignored(self):
        hits = _hits()
        fused = rrf([[hits[0]], [hits[1]]], id_of=lambda h: h.url, weights=[1.0, 0.0])
        self.assertEqual([hit.url for hit, _score in fused], [hits[0].url])

    def test_rrf_keeps_the_first_object_and_its_attributes(self):
        hits = _hits()
        first = hits[0]
        same_url = SearchHit(
            title="autre", url=first.url, snippet="doublon", engine="autre"
        )
        fused = rrf([[first], [same_url]], id_of=lambda h: h.url)
        self.assertEqual(len(fused), 1)
        item, score = fused[0]
        self.assertIs(item, first)
        self.assertIs(item, fused[0][0])
        self.assertEqual(
            (item.title, item.snippet, item.engine), ("A", "rag hybride", "bing")
        )
        self.assertAlmostEqual(score, 1 / 61 + 1 / 61)

    def test_rrf_mixed_identifiers_do_not_raise(self):
        """Des identifiants de types différents (non comparables) passent par
        leur texte : le tri ne lève pas."""
        fused = rrf([["b"], [3]], id_of=lambda x: x)
        self.assertEqual([item for item, _score in fused], [3, "b"])
        self.assertEqual(ranking_key(("doc", "x")), "('doc', 'x')")
        self.assertEqual(ranking_key("https://a.example/a"), "https://a.example/a")

    def test_near_duplicates_are_dropped(self):
        base = (
            "le rag hybride combine bm25 et recherche vectorielle "
            "pour classer les passages"
        )
        items = [
            Passage(id="w1", kind="web", text=base, source="https://a"),
            Passage(id="w2", kind="web", text=base + " copie", source="https://b"),
            Passage(
                id="w3",
                kind="web",
                text="sujet totalement différent sur la météo",
                source="https://c",
            ),
        ]
        kept = dedupe_near_duplicates(items)
        self.assertEqual([p.id for p in kept], ["w1", "w3"])
        self.assertEqual(
            jaccard_estimate(minhash_signature(base), minhash_signature(base)), 1.0
        )
        self.assertLess(
            jaccard_estimate(
                minhash_signature(base),
                minhash_signature("sujet totalement différent sur la météo"),
            ),
            0.8,
        )

    def test_cap_per_source_limits_url_and_domain(self):
        passages = [
            Passage(
                id=f"w{i}",
                kind="web",
                text=f"t{i}",
                source=f"https://a.example/{i % 2}",
                url=f"https://a.example/{i % 2}",
            )
            for i in range(8)
        ] + [
            Passage(
                id="w9",
                kind="web",
                text="t9",
                source="https://b.example/x",
                url="https://b.example/x",
            ),
        ]
        kept = cap_per_source(passages, max_per_url=2, max_per_domain=3)
        by_url: dict[str, int] = {}
        for p in kept:
            by_url[p.url] = by_url.get(p.url, 0) + 1
        self.assertTrue(all(count <= 2 for count in by_url.values()), by_url)
        self.assertIn("https://b.example/x", by_url)

    def test_default_caps_keep_seven_passages_from_one_url(self):
        """Le plafond par domaine (10) ne doit pas rendre inopérant celui par
        URL (7) : une URL seule dans son domaine peut fournir 7 passages."""
        passages = [
            Passage(
                id=f"w{i}",
                kind="web",
                text=f"t{i}",
                source="https://a.example/x",
                url="https://a.example/x",
            )
            for i in range(12)
        ]
        kept = cap_per_source(passages)
        self.assertEqual(len(kept), 7)

    def test_freshness_bonus(self):
        today = date(2024, 5, 2)
        self.assertGreater(freshness_bonus("2024-05-01", "year", today=today), 0.9)
        self.assertEqual(freshness_bonus(None, "day"), 0.0)
        # hors fenêtre : plus aucun bonus
        self.assertLess(freshness_bonus("2015-01-01", "year", today=today), 0.01)


class LLM2Tests(unittest.TestCase):
    def test_parse_accepts_markdown_fences(self):
        raw = (
            '```json\n{"selected": [{"url": "https://a/1", "reason": "ok"}], '
            '"rejected": []}\n```'
        )
        sel = parse_llm2_json(raw, 3)
        self.assertIsNotNone(sel)
        self.assertEqual(sel.selected[0]["url"], "https://a/1")

    def test_parse_rejects_garbage(self):
        self.assertIsNone(parse_llm2_json("pas de json ici", 3))

    def test_llm2_urls_are_reconciled_not_dropped(self):
        """Régression : un slash final ou http au lieu de https vidait la sélection."""

        def llm2(prompt: str) -> str:
            return json.dumps(
                {
                    "selected": [
                        {"url": "http://alpha.example/a/", "reason": "pertinent"},
                        {"url": "https://beta.example/b", "reason": "ok"},
                    ],
                    "rejected": [],
                }
            )

        selection = asyncio.run(
            select_urls(llm2, "rag hybride", _hits(), 2, llm2_timeout_s=2)
        )
        self.assertEqual(
            [s["url"] for s in selection.selected],
            ["https://alpha.example/a", "https://beta.example/b"],
        )

    def test_unknown_urls_are_replaced_by_rule_based_fallback(self):
        def llm2(prompt: str) -> str:
            return json.dumps(
                {"selected": [{"url": "https://invente.example/x", "reason": "?"}]}
            )

        selection = asyncio.run(
            select_urls(llm2, "rag hybride", _hits(), 3, llm2_timeout_s=2)
        )
        self.assertEqual(len(selection.selected), 3)
        self.assertNotIn(
            "https://invente.example/x", [s["url"] for s in selection.selected]
        )
        self.assertTrue(selection.used_fallback)
        self.assertTrue(any("inconnue" in r["reason"] for r in selection.rejected))

    def test_partial_llm2_selection_is_completed(self):
        def llm2(prompt: str) -> str:
            return json.dumps(
                {"selected": [{"url": "https://alpha.example/a", "reason": "ok"}]}
            )

        selection = asyncio.run(
            select_urls(llm2, "rag hybride", _hits(), 3, llm2_timeout_s=2)
        )
        self.assertEqual(len(selection.selected), 3)
        self.assertEqual(selection.selected[0]["url"], "https://alpha.example/a")

    def test_invalid_json_falls_back_to_rules(self):
        selection = asyncio.run(
            select_urls(lambda prompt: "n'importe quoi", "rag hybride", _hits(), 2)
        )
        self.assertEqual(len(selection.selected), 2)
        self.assertTrue(selection.used_fallback)

    def test_llm2_size_sets_the_candidate_pool(self):
        """``little`` envoie 4 × k candidats à sel_LLM, ``medium`` 7 × k.

        Le quota rendu ne change pas : seule la taille du vivier classé bouge,
        et une taille absente ou inconnue retombe sur ``little``.
        """
        hits = [
            SearchHit(
                title=f"T{i}",
                url=f"https://d{i}.example/{i}",
                snippet="rag hybride",
                engine="bing",
            )
            for i in range(20)
        ]

        def candidates(size) -> int:
            seen: list[str] = []

            def llm2(prompt: str) -> str:
                seen.append(prompt)
                return json.dumps(
                    {"selected": [{"url": "https://d0.example/0"}], "rejected": []}
                )

            asyncio.run(
                select_urls(
                    llm2,
                    "rag hybride",
                    hits,
                    2,
                    llm2_timeout_s=2,
                    llm2_size=size,
                )
            )
            return seen[0].count("- url: ")

        self.assertEqual(candidates("little"), 8)
        self.assertEqual(candidates("medium"), 14)
        self.assertEqual(candidates(None), 8)
        self.assertEqual(candidates("inconnue"), 8)

    def test_system_prompt_is_prepended_to_the_preselection_prompt(self):
        """Le preset ajoute ses instructions devant le prompt, sans le remplacer."""
        seen: list[str] = []

        def llm2(prompt: str) -> str:
            seen.append(prompt)
            return json.dumps({"selected": [], "rejected": []})

        asyncio.run(
            select_urls(
                llm2,
                "rag hybride",
                _hits(),
                2,
                llm2_timeout_s=2,
                system_prompt="Réponds uniquement par le JSON demandé.",
            )
        )

        self.assertTrue(seen[0].startswith("Réponds uniquement par le JSON demandé."))
        # le contrat de sortie reste entier : c'est un ajout, pas un remplacement
        self.assertIn("You are a web source preselection assistant", seen[0])
        self.assertIn('"selected"', seen[0])

    def test_max_input_tokens_drops_the_last_candidates_only(self):
        """Plafond d'entrée : les derniers candidats partent, les consignes restent."""
        hits = [
            SearchHit(
                title=f"T{i}",
                url=f"https://d{i}.example/{i}",
                snippet="rag hybride",
                engine="bing",
            )
            for i in range(20)
        ]
        seen: list[str] = []

        def llm2(prompt: str) -> str:
            seen.append(prompt)
            return json.dumps({"selected": [], "rejected": []})

        asyncio.run(
            select_urls(
                llm2,
                "rag hybride",
                hits,
                2,
                llm2_timeout_s=2,
                max_input_tokens=700,
            )
        )

        prompt = seen[0]
        self.assertLess(prompt.count("- url: "), 8)
        self.assertGreaterEqual(prompt.count("- url: "), 1)
        # les consignes et le schéma JSON ne sont jamais coupés
        self.assertIn("Select at most", prompt)
        self.assertIn('"selected"', prompt)
        self.assertIn("https://d0.example/0", prompt)

    def test_no_cap_keeps_the_whole_candidate_pool(self):
        """``max_input_tokens=0`` : comportement inchangé, tout le vivier part."""
        seen: list[str] = []

        def llm2(prompt: str) -> str:
            seen.append(prompt)
            return json.dumps({"selected": [], "rejected": []})

        asyncio.run(
            select_urls(
                llm2,
                "rag hybride",
                _hits(),
                2,
                llm2_timeout_s=2,
                max_input_tokens=0,
            )
        )

        self.assertEqual(seen[0].count("- url: "), len(_hits()))

    def test_rule_based_select_counts_www_and_bare_domain_together(self):
        """Régression : domain_count utilisait « www.alpha » alors que le filtre
        utilisait « alpha »."""
        selection = rule_based_select(_hits(), "rag hybride", 6, max_per_domain=1)
        roots = [
            hit.split("//")[1].split("/")[0].removeprefix("www.")
            for hit in [s["url"] for s in selection.selected]
        ]
        self.assertEqual(len(roots), len(set(roots)), roots)

    def test_rule_based_select_uses_freshness(self):
        recent = (date.today() - timedelta(days=3)).isoformat()
        hits = [
            SearchHit(
                title="vieux",
                url="https://a.example/1",
                snippet="rag hybride",
                published="2015-01-01",
            ),
            SearchHit(
                title="récent",
                url="https://b.example/2",
                snippet="rag hybride",
                published=recent,
            ),
        ]
        selection = rule_based_select(hits, "rag hybride", 1, freshness="month")
        self.assertEqual(selection.selected[0]["url"], "https://b.example/2")

    def test_clean_variant_removes_unsupported_operators(self):
        self.assertEqual(
            clean_variant("after:2024 filetype:pdf inurl:x rag hybride"),
            "rag hybride",
        )

    def test_expand_queries_cleans_variants(self):
        def llm2(prompt: str) -> str:
            return json.dumps(
                {"variants": ["after:2024 rag hybride", "hybrid retrieval"]}
            )

        variants = asyncio.run(expand_queries(llm2, "brief", ["rag hybride"], 2))
        # la variante nettoyée retombe sur la requête d'origine (doublon écarté)
        self.assertEqual(variants, ["hybrid retrieval"])

    def test_variant_prompt_forbids_unsupported_operators(self):
        from brained_search.llm2 import QUERY_VARIANTS_PROMPT

        self.assertIn("after:", QUERY_VARIANTS_PROMPT)  # mentionné comme interdit
        # le prompt est passé en anglais ; la consigne, elle, doit y rester
        self.assertIn("other operator", QUERY_VARIANTS_PROMPT)

    def test_gap_queries_are_cleaned_deduped_and_bounded(self):
        """Les manques deviennent des requêtes ciblées, nettoyées et bornées."""

        def llm2(prompt: str) -> str:
            self.assertIn("information manquante sur le coût du RRF", prompt)
            return json.dumps(
                {
                    "queries": [
                        "coût réel RRF 2024",
                        "filetype:pdf benchmark RRF",
                        "  benchmark RRF  ",  # doublon après nettoyage
                        "  benchmark RRF  ",
                        "lucene",
                        "troisieme requete",
                    ]
                }
            )

        queries = asyncio.run(
            queries_for_gaps(
                llm2,
                "état de l'art du RRF",
                ["information manquante sur le coût du RRF"],
                2,
            )
        )
        self.assertEqual(queries, ["coût réel RRF 2024", "benchmark RRF"])

    def test_gap_queries_fall_back_to_empty_on_garbage(self):
        self.assertEqual(
            asyncio.run(
                queries_for_gaps(lambda p: "pas de json", "brief", ["manque X"], 3)
            ),
            [],
        )
        self.assertEqual(
            asyncio.run(queries_for_gaps(None, "brief", ["manque X"], 3)), []
        )
        self.assertEqual(
            asyncio.run(
                queries_for_gaps(lambda p: '{"queries": []}', "brief", ["manque X"], 3)
            ),
            [],
        )


class TodayDateTests(unittest.IsolatedAsyncioTestCase):
    """La date du jour est écrite dans les prompts de sum_LLM et de sel_LLM.

    Sans elle, un modèle ne peut pas juger la fraîcheur d'une page : une source
    de 2023 et une source de la semaine se lisent de la même façon.
    """

    async def test_llm2_selection_prompt_carries_today(self):
        seen: list[str] = []

        def llm2(prompt: str) -> str:
            seen.append(prompt)
            return json.dumps({"selected": [], "rejected": []})

        await select_urls(llm2, "rag hybride", _hits(), 2, read_count=1)
        self.assertIn(date.today().isoformat(), seen[0])
        # deux nombres : les URL classées et celles qui seront lues
        self.assertIn("Rank 2 URL", seen[0], seen[0])
        self.assertIn("first 1 will be read", seen[0], seen[0])

    async def test_llm1_synthesis_prompt_carries_today(self):
        seen: list[str] = []

        def llm1(prompt: str) -> str:
            seen.append(prompt)
            return '{"answer": "ok"}'

        passages = [
            Passage(
                id="w1",
                kind="web",
                text="texte du passage",
                source="https://a.example/x",
                url="https://a.example/x",
            )
        ]
        await synthesize(llm1, "brief", passages)
        self.assertIn(f"Date du jour : {date.today().isoformat()}", seen[0])


class SearXNGTests(unittest.TestCase):
    def setUp(self):
        self.provider = SearXNGProvider("http://searxng:8080", max_retries=0)
        self.provider._fetch = mock.AsyncMock(  # type: ignore[method-assign]
            return_value=(
                [
                    {"url": "https://a.example/1", "title": "A", "content": "x"},
                ],
                [],
            )
        )

    def test_freshness_bounds_cache_ttl(self):
        self.assertEqual(self.provider._cache_ttl("day", None), 900)
        self.assertEqual(self.provider._cache_ttl("year", 86400), 6 * 3600)
        self.assertEqual(self.provider._cache_ttl(None, 60), 60)

    def test_cache_is_reused_when_engine_state_changes(self):
        """Régression : la liste des moteurs suspendus faisait partie de la clé."""
        asyncio.run(self.provider.search("rag", lang=["fr"]))
        self.provider._suspended_until["duckduckgo"] = 10**12
        hits = asyncio.run(self.provider.search("rag", lang=["fr"]))
        self.assertEqual(len(hits), 1)
        self.assertEqual(self.provider._fetch.await_count, 1)

    def test_empty_results_are_cached_briefly(self):
        self.provider._fetch = mock.AsyncMock(  # type: ignore[method-assign]
            return_value=([], [])
        )
        asyncio.run(self.provider.search("sujet pointu", lang=["fr"]))
        asyncio.run(self.provider.search("sujet pointu", lang=["fr"]))
        self.assertEqual(self.provider._fetch.await_count, 1)

    def test_unresponsive_engines_are_suspended(self):
        self.provider._fetch = mock.AsyncMock(  # type: ignore[method-assign]
            return_value=([], [("duckduckgo", "HTTP error 403 (suspended_time=180)")])
        )
        asyncio.run(self.provider.search("rag", lang=["fr"], use_cache=False))
        self.assertIn("duckduckgo", self.provider._disabled_engines_param() or "")
        # la raison est conservée et publiée pour l'appelant
        report = self.provider.last_engine_report
        self.assertEqual(
            report.as_dicts(),
            [{"engine": "duckduckgo", "reason": "HTTP error 403 (suspended_time=180)"}],
        )

    def test_quiet_engine_is_not_suspended(self):
        """Un moteur muet sur un sujet pointu (Wikipedia) n'est plus puni."""
        self.provider._fetch = mock.AsyncMock(  # type: ignore[method-assign]
            return_value=(
                [
                    {
                        "url": "https://a.example/1",
                        "title": "A",
                        "content": "x",
                        "engine": "bing",
                    }
                ],
                [],
            )
        )
        for i in range(6):
            asyncio.run(
                self.provider.search(f"requête {i}", lang=["fr"], use_cache=False)
            )
        self.assertIsNone(self.provider._disabled_engines_param())

    def test_ads_redirect_urls_are_dropped(self):
        """Régression : brave renvoie des URL « http:///go/v1/… » sans hôte, qui
        consommaient un emplacement d'URL puis échouaient au scraping."""
        self.provider._fetch = mock.AsyncMock(  # type: ignore[method-assign]
            return_value=(
                [
                    {"url": "http:///go/v1/abc", "title": "pub", "content": "x"},
                    {"url": "https://a.example/1", "title": "A", "content": "x"},
                ],
                [],
            )
        )
        hits = asyncio.run(self.provider.search("rag", lang=["fr"], use_cache=False))
        self.assertEqual([h.url for h in hits], ["https://a.example/1"])

    def test_query_parameters_carry_engine_selection(self):
        # les moteurs nommés sont validés contre /config : on simule une
        # instance qui les charge tous les deux
        self.provider.fetch_engines = mock.AsyncMock(  # type: ignore[method-assign]
            return_value={"bing": ["general"], "mojeek": ["general"]}
        )
        asyncio.run(
            self.provider.search(
                "rag",
                lang=["fr"],
                engines=["bing", "mojeek"],
                categories=["news"],
                safesearch="0",
                freshness="day",
            )
        )
        params = self.provider._fetch.await_args.args[2]
        self.assertEqual(params["engines"], "bing,mojeek")
        self.assertEqual(params["categories"], "news")
        self.assertEqual(params["safesearch"], "0")
        self.assertEqual(params["time_range"], "day")

    def test_default_engines_are_sent_without_any_category(self):
        """Défaut = les moteurs de l'application qui servent la langue, sans catégorie.

        Envoyer « categories=general » avec les moteurs ferait l'union avec la
        cinquantaine de moteurs que cette catégorie active sur l'instance. Et un
        moteur germanophone (``gmx``) n'est pas envoyé pour un ensemble
        français : il ne rend rien dans cette langue (``routing.py``).
        """
        asyncio.run(self.provider.search("rag", lang=["fr"], use_cache=False))
        params = self.provider._fetch.await_args.args[2]
        self.assertEqual(params["engines"], "brave,duckduckgo,google,startpage")
        self.assertNotIn("categories", params)

    def test_explicit_category_alone_selects_its_engines(self):
        """Une catégorie demandée seule décide : les moteurs par défaut ne s'y
        ajoutent pas (une recherche « science » ne doit pas ramener du web
        généraliste)."""
        asyncio.run(
            self.provider.search(
                "rag", lang=["fr"], categories=["science"], use_cache=False
            )
        )
        params = self.provider._fetch.await_args.args[2]
        self.assertEqual(params["categories"], "science")
        self.assertNotIn("engines", params)

    def test_general_category_does_not_widen_the_selection(self):
        """« general » est la portée par défaut de SearXNG, pas une sélection."""
        defaults: tuple = (["brave", "duckduckgo", "google", "startpage", "gmx"], [])
        self.assertEqual(self.provider.select_scope(None, ["general"]), defaults)
        self.assertEqual(self.provider.select_scope(None, ["General", " "]), defaults)
        self.assertEqual(
            self.provider.select_scope(["google"], ["general"]), (["google"], [])
        )

    def test_named_engines_win_over_defaults(self):
        self.assertEqual(
            self.provider.select_scope(["arxiv", "wikipedia"], ["science"]),
            (["arxiv", "wikipedia"], ["science"]),
        )

    def test_names_are_lowercased(self):
        """SearXNG compare les noms tels quels : « Google » n'existe pas."""
        self.assertEqual(
            self.provider.select_scope(["Google", " Startpage "], ["News"]),
            (["google", "startpage"], ["news"]),
        )

    def test_unknown_engines_fall_back_to_defaults(self):
        """Un nom inconnu laisserait SearXNG retomber sur toute la catégorie
        « general » : on revient plutôt aux moteurs par défaut."""
        self.provider.fetch_engines = mock.AsyncMock(  # type: ignore[method-assign]
            return_value={"brave": ["general"], "google": ["general"]}
        )
        asyncio.run(
            self.provider.search(
                "rag", lang=["fr"], engines=["googel", "bing"], use_cache=False
            )
        )
        params = self.provider._fetch.await_args.args[2]
        self.assertEqual(params["engines"], "brave,google")

    def test_only_known_engines_are_kept(self):
        self.provider.fetch_engines = mock.AsyncMock(  # type: ignore[method-assign]
            return_value={"brave": ["general"], "arxiv": ["general"]}
        )
        asyncio.run(
            self.provider.search(
                "rag", lang=["fr"], engines=["arxiv", "bing"], use_cache=False
            )
        )
        params = self.provider._fetch.await_args.args[2]
        self.assertEqual(params["engines"], "arxiv")

    def test_unreadable_config_keeps_the_requested_engines(self):
        """/config injoignable : sans liste de référence, on transmet tel quel."""
        self.provider.fetch_engines = mock.AsyncMock(  # type: ignore[method-assign]
            return_value={}
        )
        asyncio.run(
            self.provider.search("rag", lang=["fr"], engines=["bing"], use_cache=False)
        )
        params = self.provider._fetch.await_args.args[2]
        self.assertEqual(params["engines"], "bing")

    def test_several_categories_are_joined(self):
        asyncio.run(
            self.provider.search(
                "rag",
                lang=["fr"],
                categories=["news", "science", "it"],
                use_cache=False,
            )
        )
        params = self.provider._fetch.await_args.args[2]
        self.assertEqual(params["categories"], "news,science,it")

    def test_no_category_leaves_the_service_default(self):
        asyncio.run(self.provider.search("rag", lang=["fr"], use_cache=False))
        params = self.provider._fetch.await_args.args[2]
        self.assertNotIn("categories", params)


class CategorySelectionTests(unittest.TestCase):
    def test_selection_is_normalized(self):
        options = SearchOptions(categories=[" News ", "science", "news,  science "])
        self.assertEqual(options.categories, ["news", "science"])

    def test_multi_word_category_is_preserved(self):
        self.assertEqual(
            SearchOptions(categories=["Social Media"]).categories, ["social media"]
        )

    def test_standard_categories_cover_the_ui_choices(self):
        for category in ("general", "news", "science", "it", "files"):
            self.assertIn(category, STANDARD_CATEGORIES)


class SearXNGCategoriesTests(unittest.IsolatedAsyncioTestCase):
    """La sélection de catégories vient de l'instance (/config), pas du code."""

    def _provider(self, handler):
        provider = SearXNGProvider("http://searxng:8080", max_retries=0)
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider._client = lambda: client  # type: ignore[method-assign]
        return provider

    async def test_categories_are_read_from_instance_config(self):
        urls: list[str] = []

        def handler(request):
            urls.append(str(request.url))
            return httpx.Response(
                200, json={"categories": ["general", "News", "science"]}
            )

        provider = self._provider(handler)
        self.assertEqual(
            await provider.fetch_categories(), ["general", "news", "science"]
        )
        self.assertTrue(urls[0].endswith("/config"), urls)

    async def test_standard_categories_when_instance_fails(self):
        provider = self._provider(lambda request: httpx.Response(500))
        self.assertEqual(await provider.fetch_categories(), list(STANDARD_CATEGORIES))

    async def test_instance_config_is_cached(self):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(200, json={"categories": ["general"]})

        provider = self._provider(handler)
        await provider.fetch_categories()
        await provider.fetch_categories()
        self.assertEqual(calls["n"], 1)

    async def test_engines_are_read_from_instance_config(self):
        """Tous les moteurs chargés par l'instance sont joignables, pas
        seulement les quatre par défaut."""

        def handler(request):
            return httpx.Response(
                200,
                json={
                    "engines": [
                        {"name": "brave", "categories": ["general", "web"]},
                        {"name": "arxiv", "categories": "science"},
                        {"name": ""},
                        "bruit",
                    ]
                },
            )

        provider = self._provider(handler)
        self.assertEqual(
            await provider.fetch_engines(),
            {"brave": ["general", "web"], "arxiv": ["science"]},
        )


class SelectionMetadataTests(unittest.TestCase):
    """sel_LLM rend une note, un type de page et une date : normalisés puis transmis."""

    def test_score_type_and_date_are_normalized(self):
        raw = json.dumps(
            {
                "selected": [
                    {
                        "url": "https://a.example/x",
                        "score": 12,
                        "page_type": "Presse",
                        "date": "2024/05/12",
                        "reason": "r",
                    },
                    {
                        "url": "https://b.example/y",
                        "score": "illisible",
                        "page_type": "bizarre",
                        "date": "",
                        "reason": "r",
                    },
                ]
            }
        )
        selection = parse_llm2_json(raw, 5)
        first, second = selection.selected
        self.assertEqual(first["score"], 10.0)
        self.assertEqual(first["page_type"], "press")
        self.assertEqual(first["date"], "2024-05-12")
        self.assertIsNone(second["score"])
        self.assertEqual(second["page_type"], "unknown")
        self.assertIsNone(second["date"])

    def test_page_type_is_guessed_from_the_url(self):
        self.assertEqual(
            guess_page_type("https://www.legifrance.gouv.fr/x"), "official"
        )
        self.assertEqual(guess_page_type("https://www.reddit.com/r/x"), "forum")
        self.assertEqual(guess_page_type("https://www.amazon.fr/dp/x"), "commercial")
        self.assertEqual(guess_page_type("https://www.lemonde.fr/article"), "press")
        self.assertEqual(guess_page_type("https://example.com/a"), "unknown")

    def test_rule_based_fallback_carries_the_same_metadata(self):
        hits = [
            SearchHit(
                title="A",
                url="https://www.legifrance.gouv.fr/x",
                snippet="rag hybride",
                engine="bing",
                published="2024-01-02",
            )
        ]
        selection = rule_based_select(hits, "rag hybride", 3)
        chosen = selection.selected[0]
        self.assertIsNotNone(chosen["score"])
        self.assertEqual(chosen["page_type"], "official")
        self.assertEqual(chosen["date"], "2024-01-02")

    def test_prompt_asks_for_score_type_and_date(self):
        """Le prompt doit réclamer les trois métadonnées, pas seulement une raison."""
        from brained_search.llm2 import LLM2_PROMPT

        for field in ('"score"', '"page_type"', '"date"'):
            self.assertIn(field, LLM2_PROMPT)


class PassagesBlockTests(unittest.TestCase):
    def _passage(self, **metadata) -> Passage:
        return Passage(
            id="w1",
            kind="web",
            text="texte du passage",
            quote="texte du passage",
            source="https://a.example/x",
            url="https://a.example/x",
            title="T",
            metadata={"selection": metadata} if metadata else {},
        )

    def test_web_source_carries_score_type_and_date(self):
        block = build_passages_block(
            [self._passage(score=7.5, page_type="press", date="2024-03-04", reason="r")]
        )
        self.assertIn('type="press"', block)
        self.assertIn('selection_score="7.5"', block)
        self.assertIn('date="2024-03-04"', block)

    def test_missing_metadata_is_explicit(self):
        block = build_passages_block([self._passage()])
        self.assertIn('type="unknown"', block)
        self.assertIn('selection_score="none"', block)
        self.assertIn('date="inconnue"', block)


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
    def _provider(self):
        hits = _hits()

        class _Provider:
            name = "fake"

            def __init__(self):
                self.calls: list[str] = []

            async def search(self, query, *, max_results=20, **kwargs):
                self.calls.append(query)
                return list(hits)

        return _Provider()

    async def test_slider_above_profile_is_honoured(self):
        provider = self._provider()
        config = bs_config.BrainedSearchConfig(
            search_provider=provider, llm1=lambda p: '{"answer": "ok"}'
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(max_urls=12, max_urls_per_domain=3)
        request.profile = "fast"

        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {"text": f"passage {u}", "url": u, "title": "t", "date": None}
                    for u in urls
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(request)
        self.assertEqual(len(result.trace.urls_selected), 6)  # 6 hits distincts
        self.assertTrue(result.passages)

    async def test_fast_profile_skips_llm1_like_fast_search(self):
        """Profil ``fast`` = ``fast_search`` : extraits bruts, aucun appel sum_LLM."""
        provider = self._provider()
        prompts: list[str] = []

        def llm1(prompt: str) -> str:
            prompts.append(prompt)
            return '{"answer": "ok"}'

        config = bs_config.BrainedSearchConfig(search_provider=provider, llm1=llm1)

        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {"text": f"passage {u}", "url": u, "title": "t", "date": None}
                    for u in urls
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            fast = await bs_orch.UnifiedSearchOrchestrator(config).research(
                _request().model_copy(update={"profile": "fast_search"})
            )
            self.assertEqual(prompts, [], "sum_LLM ne doit pas être appelé")
            self.assertTrue(fast.answer.startswith("Raw results"))
            self.assertEqual(fast.trace.tokens, {"synthesis": "skipped (raw)"})

            deep = await bs_orch.UnifiedSearchOrchestrator(config).research(
                _request().model_copy(update={"profile": "deep_brained_search"})
            )
        self.assertEqual(len(prompts), 1, "deep_brained_search synthétise")
        self.assertEqual(deep.answer, "ok")

    async def test_passages_are_registered_per_search(self):
        provider = self._provider()
        config = bs_config.BrainedSearchConfig(
            search_provider=provider, llm1=lambda p: '{"answer": "ok"}'
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(max_urls=2)

        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {"text": f"passage {u}", "url": u, "title": "t", "date": None}
                    for u in urls
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            first = await orchestrator.research(request)
            second = await orchestrator.research(request)
        self.assertNotEqual(first.search_id, second.search_id)
        self.assertTrue(orchestrator.passages_for(first.search_id))
        self.assertEqual(
            set(orchestrator.passages_for(first.search_id)),
            set(orchestrator.passages_for(second.search_id)),
        )

    async def test_passages_for_is_strict_about_the_search_id(self):
        """Un identifiant inconnu ne rend pas les passages de la dernière recherche."""
        provider = self._provider()
        config = bs_config.BrainedSearchConfig(
            search_provider=provider, llm1=lambda p: '{"answer": "ok"}'
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)

        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {"text": f"passage {u}", "url": u, "title": "t", "date": None}
                    for u in urls
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(_request(max_urls=2))

        self.assertIsNone(orchestrator.passages_for("inconnu"))
        self.assertTrue(orchestrator.passages_for(result.search_id))
        self.assertTrue(orchestrator.passages_for())
        # la trace de la dernière recherche reste consultable après coup
        self.assertIs(orchestrator.last_trace, result.trace)

    async def test_failed_pages_are_replaced_by_reserve_urls(self):
        """Régression : deux pages en échec rendaient 2 pages au lieu de 4."""
        urls = [f"https://site{i}.example/page" for i in range(1, 10)]

        class _ManyProvider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return [
                    SearchHit(title=f"T{i}", url=url, snippet="rag", engine="bing")
                    for i, url in enumerate(urls)
                ]

        config = bs_config.BrainedSearchConfig(
            search_provider=_ManyProvider(), llm1=lambda p: '{"answer": "ok"}'
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        # profil explicite : sans lui, la requête tombe sur ``balanced`` et le
        # compte de réserve attendu ne serait plus celui de ``fast``
        request = _request(max_urls=4, use_llm2=False).model_copy(
            update={"profile": "fast"}
        )
        failing = set(urls[:2])

        async def fake_scrape(targets, **kwargs):
            passages, errors = [], []
            for url in targets:
                if url in failing:
                    errors.append({"url": url, "error": "HTTP 503"})
                else:
                    # le texte dépend de l'URL, pas du rang dans l'appel : la
                    # vague spéculative décale les rangs et deux pages
                    # distinctes ne doivent pas devenir des quasi-doublons
                    passages.append(
                        {
                            "text": f"mot {url} " * 30,
                            "url": url,
                            "title": "t",
                            "date": None,
                        }
                    )
            return passages, errors

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(request)

        pages = {p.url for p in result.passages}
        self.assertEqual(len(pages), 4)
        self.assertTrue(failing.isdisjoint(pages))
        # la sélection vise k + reserve_urls du profil, et seules les réserves
        # utiles sont scrapées
        self.assertEqual(
            len(result.trace.urls_selected),
            4 + bs_config.PROFILES["fast"]["reserve_urls"],
        )
        self.assertEqual(len(result.trace.urls_reserve), 2)

    async def test_reserve_replaces_every_failure_until_it_is_exhausted(self):
        """La réserve repart à chaque place perdue, pas une seule fois.

        Rien ne réussit ici : le déficit de pages reste entier, donc la réserve
        est consommée vague après vague, du nombre de places manquantes à
        chaque fois, jusqu'à épuisement (4.md §8.2).
        """
        urls = [f"https://site{i}.example/page" for i in range(1, 12)]

        class _ManyProvider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return [
                    SearchHit(title=f"T{i}", url=url, snippet="rag", engine="bing")
                    for i, url in enumerate(urls)
                ]

        config = bs_config.BrainedSearchConfig(
            search_provider=_ManyProvider(), llm1=lambda p: '{"answer": "ok"}'
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        # ``balanced`` : sa réserve de 4 pages part en deux vagues de 2. ``fast``
        # n'en a plus que 2 (4.md §4.47) et l'épuise donc d'un coup — c'est
        # vérifié juste après.
        request = _request(max_urls=2, use_llm2=False)
        waves: list[list[str]] = []

        async def fake_scrape(targets, **kwargs):
            waves.append(list(targets))
            return [], [{"url": url, "error": "HTTP 500"} for url in targets]

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(request)

        # une vague spéculative peut précéder ; ensuite la réserve part par
        # paquets du nombre de places manquantes (2 ici), jusqu'à épuisement
        reserve = set(urls[2:])
        reserve_waves = [w for w in waves if reserve & set(w)]
        self.assertGreater(len(reserve_waves), 1, waves)
        self.assertTrue(all(len(w) <= 2 for w in reserve_waves), waves)
        # la réserve entière y passe, personne n'ayant réussi
        self.assertEqual(
            sum(len(w) for w in reserve_waves),
            bs_config.PROFILES["balanced"]["reserve_urls"],
            waves,
        )
        self.assertEqual(result.passages, [])
        self.assertTrue(
            any("HTTP 500" in e.error for e in result.partial_errors),
            result.partial_errors,
        )

    async def test_fast_reserve_is_spent_in_one_wave(self):
        """``fast`` n'a que deux pages de secours : une seule vague suffit.

        C'est le prix de la présélection plus courte (4.md §4.47) : un refus
        isolé est remplacé, trois refus laissent des places vides.
        """
        urls = [f"https://site{i}.example/page" for i in range(1, 12)]

        class _ManyProvider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return [
                    SearchHit(title=f"T{i}", url=url, snippet="rag", engine="bing")
                    for i, url in enumerate(urls)
                ]

        config = bs_config.BrainedSearchConfig(
            search_provider=_ManyProvider(), llm1=lambda p: '{"answer": "ok"}'
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(max_urls=4, use_llm2=False).model_copy(
            update={"profile": "fast"}
        )
        waves: list[list[str]] = []

        async def fake_scrape(targets, **kwargs):
            waves.append(list(targets))
            return [], [{"url": url, "error": "HTTP 500"} for url in targets]

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            await orchestrator.research(request)

        reserve = set(urls[4:])
        reserve_waves = [w for w in waves if reserve & set(w)]
        self.assertEqual(len(reserve_waves), 1, waves)
        self.assertEqual(
            len(reserve_waves[0]),
            bs_config.PROFILES["fast"]["reserve_urls"],
            waves,
        )

    async def test_reserve_is_not_scraped_when_nothing_fails(self):
        urls = [f"https://site{i}.example/page" for i in range(1, 10)]

        class _ManyProvider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return [
                    SearchHit(title=f"T{i}", url=url, snippet="rag", engine="bing")
                    for i, url in enumerate(urls)
                ]

        config = bs_config.BrainedSearchConfig(
            search_provider=_ManyProvider(), llm1=lambda p: '{"answer": "ok"}'
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(max_urls=4, use_llm2=False)
        waves: list[list[str]] = []

        async def fake_scrape(targets, **kwargs):
            waves.append(list(targets))
            return (
                [
                    {
                        "text": f"mot{index} " * 30,
                        "url": url,
                        "title": "t",
                        "date": None,
                    }
                    for index, url in enumerate(targets)
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(request)

        # aucune URL de réserve n'est demandée quand rien n'échoue (la vague
        # spéculative peut, elle, en avoir aspiré une par avance)
        self.assertTrue(all(set(w) <= set(urls[:4]) for w in waves), waves)
        self.assertEqual(set().union(*map(set, waves)), set(urls[:4]))
        self.assertEqual(result.trace.urls_reserve, [])

    async def test_llm2_selection_metadata_reaches_llm1(self):
        hit = SearchHit(
            title="A",
            url="https://www.lemonde.fr/article",
            snippet="rag hybride",
            engine="bing",
            published="2024-04-05",
        )

        class _Provider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return [hit]

        captured: dict[str, str] = {}

        def llm1(prompt: str) -> str:
            captured["prompt"] = prompt
            return '{"answer": "ok"}'

        config = bs_config.BrainedSearchConfig(search_provider=_Provider(), llm1=llm1)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(max_urls=1)

        async def fake_scrape(targets, **kwargs):
            return (
                [
                    {
                        "text": "contenu de l'article " * 20,
                        "url": url,
                        "title": "A",
                        "date": None,
                    }
                    for url in targets
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            await orchestrator.research(request)

        prompt = captured["prompt"]
        self.assertIn('type="press"', prompt)
        self.assertIn('date="2024-04-05"', prompt)
        self.assertIn("selection_score=", prompt)
        self.assertNotIn('selection_score="none"', prompt)

    async def test_original_queries_run_before_variants_arrive(self):
        provider = self._provider()
        seen: list[str] = []

        def llm2(prompt: str) -> str:
            # les requêtes d'origine ont déjà été lancées quand les variantes
            # sont demandées
            seen.extend(provider.calls)
            return json.dumps({"variants": ["hybrid retrieval"]})

        config = bs_config.BrainedSearchConfig(
            search_provider=provider,
            llm1=lambda p: '{"answer": "ok"}',
            llm2=llm2,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        # les variantes ne sont générées que par le profil deep_brained_search :
        # brained_search les verrouille à 0, comme l'outil MCP
        request = _request(query_variants=1, max_urls=1).model_copy(
            update={"profile": "deep_brained_search"}
        )

        async def fake_scrape(urls, **kwargs):
            return ([], [])

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            await orchestrator.research(request)
        self.assertTrue(
            seen, "les requêtes d'origine doivent partir avant les variantes"
        )
        self.assertIn("hybrid retrieval", provider.calls)

    async def test_second_pass_does_not_replay_query_variants(self):
        """Le second tour met ``query_variants=0`` : plus aucune variante.

        Les réglages effectifs étaient calculés une seule fois, pour la requête
        d'origine ; ``_run_web`` relisait donc l'ancien ``query_variants`` et
        chaque variante du premier tour repartait en recherche supplémentaire.
        """
        provider = self._provider()
        variant_prompts: list[str] = []

        def llm2(prompt: str) -> str:
            # repère de forme et non de langue : le prompt des variantes est le
            # seul qui demande des ``variants``
            if '"variants"' in prompt:
                variant_prompts.append(prompt)
                return json.dumps({"variants": ["variante ciblée"]})
            return json.dumps({"selected": [], "rejected": []})

        config = bs_config.BrainedSearchConfig(
            search_provider=provider,
            llm1=lambda p: json.dumps(
                {"answer": "ok", "missing": ["information manquante sur RRF"]}
            ),
            llm2=llm2,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        # variantes + second passage : le profil qui les porte est
        # deep_brained_search (les deux autres les verrouillent à zéro)
        request = _request(query_variants=2, second_pass=True, max_urls=1).model_copy(
            update={"profile": "deep_brained_search"}
        )

        async def fake_scrape(urls, **kwargs):
            return ([], [])

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            await orchestrator.research(request)

        # un seul appel aux variantes : celui du premier tour
        self.assertEqual(len(variant_prompts), 1, provider.calls)
        # le second tour a bien cherché sur les manques
        self.assertIn("information manquante sur RRF", provider.calls, provider.calls)

    async def test_second_pass_asks_llm2_for_targeted_queries(self):
        """Le second tour cherche les requêtes reformulées par sel_LLM, pas les
        8 premiers mots du manque."""
        provider = self._provider()
        gap_prompts: list[str] = []

        def llm2(prompt: str) -> str:
            # repère de forme et non de langue : seul le prompt des manques
            # demande des ``queries``
            if '"queries"' in prompt:
                gap_prompts.append(prompt)
                return json.dumps(
                    {"queries": ["coût budget RRF 2024", "benchmark RRF"]}
                )
            return json.dumps({"selected": [], "rejected": []})

        config = bs_config.BrainedSearchConfig(
            search_provider=provider,
            llm1=lambda p: json.dumps(
                {"answer": "ok", "missing": ["il manque le coût réel du RRF en 2024"]}
            ),
            llm2=llm2,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(second_pass=True, max_urls=1).model_copy(
            update={"profile": "deep_brained_search"}
        )

        async def fake_scrape(urls, **kwargs):
            return ([], [])

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            await orchestrator.research(request)

        self.assertEqual(len(gap_prompts), 1)
        self.assertIn("il manque le coût réel du RRF en 2024", gap_prompts[0])
        self.assertIn("coût budget RRF 2024", provider.calls, provider.calls)
        self.assertIn("benchmark RRF", provider.calls, provider.calls)
        # plus de requête fabriquée en coupant la phrase du manque
        self.assertNotIn(
            "il manque le coût réel du RRF en", provider.calls, provider.calls
        )

    async def test_jina_fallback_applies_to_web_pages_of_a_mixed_search(self):
        """Le repli Jina suit les **pages Web**, y compris en recherche mixte.

        Il ne peut rien envoyer des documents internes : les passages RAG
        viennent du backend RAG, et le scraping n'est appelé que pour les hits
        Web. Le drapeau reste donc vrai, et les URL reçues par le scraping sont
        exactement celles du moteur Web.
        """
        provider = self._provider()
        calls: list[tuple[list[str], bool]] = []

        def llm2(prompt: str) -> str:
            return json.dumps({"selected": [], "rejected": []})

        config = bs_config.BrainedSearchConfig(
            search_provider=provider, llm1=lambda p: '{"answer": "ok"}', llm2=llm2
        )

        async def fake_scrape(urls, **kwargs):
            calls.append((list(urls), kwargs["use_jina_fallback"]))
            return ([], [])

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            web_only = _request(max_urls=1, use_jina_fallback=True, use_llm2=False)
            await bs_orch.UnifiedSearchOrchestrator(config).research(web_only)
            web_only_flags = [flag for _, flag in calls]
            calls.clear()
            mixed = _request(
                max_urls=1, use_jina_fallback=True, use_llm2=False
            ).model_copy(update={"sources": ["rag", "web"]})
            await bs_orch.UnifiedSearchOrchestrator(config).research(mixed)

        self.assertTrue(
            web_only_flags and all(web_only_flags), "recherche purement Web"
        )
        self.assertTrue(calls, "la recherche mixte scrape ses pages Web")
        self.assertTrue(
            all(flag for _, flag in calls),
            "le repli reste actif sur les pages Web d'une recherche mixte",
        )
        web_urls = {hit.url for hit in _hits()}
        for urls, _ in calls:
            self.assertTrue(
                set(urls) <= web_urls,
                f"le scraping ne reçoit que des URL Web : {urls}",
            )

    async def test_request_fallbacks_reach_the_llm_resolver(self):
        """Les replis (fournisseur + modèle) de la requête arrivent au résolveur."""
        provider = self._provider()
        seen: list[tuple] = []

        def resolver(name, role, fallbacks):
            seen.append((name, role, [(f.provider, f.model) for f in fallbacks]))
            return lambda prompt: '{"answer": "ok"}'

        config = bs_config.BrainedSearchConfig(
            search_provider=provider, llm_resolver=resolver
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(max_urls=1)
        request.llm1_name = "or-particle-ai/particle-1:free"
        request.llm1_fallbacks = [
            LLMFallback(provider="openrouter", model="tencent/hy4-flash"),
            LLMFallback(provider="openai", model="gpt-luna"),
        ]

        async def fake_scrape(urls, **kwargs):
            return ([], [])

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            await orchestrator.research(request)

        self.assertIn(
            (
                "or-particle-ai/particle-1:free",
                "llm1",
                [("openrouter", "tencent/hy4-flash"), ("openai", "gpt-luna")],
            ),
            seen,
        )


class StrictModeTests(unittest.IsolatedAsyncioTestCase):
    """Mode strict : la réponse affichée ne garde que les affirmations vérifiées."""

    async def test_unverified_claim_disappears_from_the_answer(self):
        hits = [
            SearchHit(
                title="A",
                url="https://alpha.example/a",
                snippet="rag hybride",
                engine="bing",
            )
        ]

        class _SingleHitProvider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return list(hits)

        passage_text = "le RAG hybride combine BM25 et une recherche dense"

        def llm1(p):
            return json.dumps(
                {
                    "answer": (
                        "Le RAG hybride combine BM25 et une recherche dense [w1]. "
                        "Une affirmation inventée sans source."
                    ),
                    "claims": [
                        {"text": "le RAG hybride combine BM25", "evidence": ["w1"]},
                        {
                            "text": "affirmation inventée sans source",
                            "evidence": ["w1"],
                        },
                    ],
                }
            )

        config = bs_config.BrainedSearchConfig(
            search_provider=_SingleHitProvider(), llm1=llm1
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(
            max_urls=1,
            use_llm2=False,
            verify_citations=True,
            strict_citations=True,
        )

        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {
                        "text": passage_text,
                        "url": urls[0],
                        "title": "A",
                        "date": None,
                    }
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(request)

        self.assertEqual(
            [c.text for c in result.claims], ["le RAG hybride combine BM25"]
        )
        # la réponse est reconstruite : ni l'affirmation rejetée, ni la phrase
        # de synthèse non rattachée à une claim vérifiée
        self.assertNotIn("inventée", result.answer)
        self.assertNotIn("Une affirmation", result.answer)
        self.assertIn("le RAG hybride combine BM25 [w1]", result.answer)
        self.assertTrue(any("inventée" in m for m in result.missing))
        self.assertEqual(result.trace.tokens["strict_answer"]["claims_dropped"], 1)

    async def test_verified_claims_only_are_not_cited_by_unconfirmed_passages(self):
        """La réponse stricte ne référence que les passages confirmés."""
        hits = [
            SearchHit(title="A", url="https://a.example/x", snippet="x", engine="bing"),
            SearchHit(title="B", url="https://b.example/y", snippet="y", engine="bing"),
        ]

        class _TwoHitProvider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return list(hits)

        def llm1(p):
            return json.dumps(
                {
                    "answer": "réponse",
                    "claims": [
                        {
                            "text": "le RAG hybride combine BM25",
                            # w2 ne contient pas l'affirmation : non citable
                            "evidence": ["w1", "w2"],
                        }
                    ],
                }
            )

        config = bs_config.BrainedSearchConfig(
            search_provider=_TwoHitProvider(), llm1=llm1
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(
            max_urls=2,
            use_llm2=False,
            verify_citations=True,
            strict_citations=True,
        )

        async def fake_scrape(urls, **kwargs):
            # l'ordre des passages fixe les ids : w1 porte l'affirmation, w2 non
            return (
                [
                    {
                        "text": (
                            "le RAG hybride combine BM25"
                            if index == 0
                            else "une page sans rapport"
                        ),
                        "url": url,
                        "title": url,
                        "date": None,
                    }
                    for index, url in enumerate(urls)
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(request)

        self.assertIn("[w1]", result.answer)
        self.assertNotIn("[w2]", result.answer)


class CitationUnitTests(unittest.TestCase):
    """Vérification lexicale des affirmations (gratuite, sans LLM)."""

    def test_negation_is_symmetric(self):
        from brained_search.citations import verify_quote

        source = "Le protocole ne chiffre pas les échanges."
        self.assertFalse(
            verify_quote("Le protocole chiffre les échanges.", source, 0.6)
        )
        self.assertFalse(
            verify_quote("Le protocole ne chiffre pas les échanges.", source, 0.6)
            is False
        )

    def test_an_unrelated_negation_does_not_invalidate_support(self):
        from brained_search.citations import verify_quote

        source = (
            "Le protocole chiffre les échanges. "
            "Ce composant ne gère pas les journaux."
        )
        self.assertTrue(verify_quote("Le protocole chiffre les échanges.", source, 0.6))

    def test_numbers_must_match(self):
        from brained_search.citations import verify_quote

        self.assertFalse(
            verify_quote(
                "Le taux est de 12 pour cent en 2024.",
                "Le taux est de 13 pour cent en 2024.",
                0.6,
            )
        )
        self.assertTrue(
            verify_quote(
                "Le taux est de 12,5 pour cent en 2024.",
                "En 2024, le taux atteint 12.50 pour cent.",
                0.6,
            )
        )

    def test_every_probative_sentence_must_be_supported(self):
        from brained_search.citations import verify_claim

        claim = (
            "Le RAG combine BM25 et une recherche dense. Il utilise aussi un reranker."
        )
        sources = [
            "Le RAG combine BM25 et une recherche dense.",
            "Il utilise aussi un reranker.",
        ]
        self.assertTrue(verify_claim(claim, sources))
        self.assertFalse(verify_claim(claim, sources[:1]))

    def test_the_end_of_a_claim_is_not_ignored(self):
        from brained_search.citations import verify_claim

        claim = (
            "Le produit est conforme au cahier des charges fonctionnel. "
            "En 2024, le taux mesuré est de 12 pour cent."
        )
        self.assertTrue(verify_claim(claim, [claim]))
        self.assertFalse(
            verify_claim(
                claim, ["Le produit est conforme au cahier des charges fonctionnel."]
            )
        )


class ClaimVerificationTests(unittest.IsolatedAsyncioTestCase):
    """Affirmations : preuves réelles, statut lisible, juge sémantique."""

    async def _run(self, *, claims, passage_text, verifier=None, **option_overrides):
        hits = [
            SearchHit(
                title="A",
                url="https://a.example/x",
                snippet="x",
                engine="bing",
            ),
            SearchHit(
                title="B",
                url="https://b.example/y",
                snippet="y",
                engine="bing",
            ),
        ]

        class _Provider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return list(hits)

        def llm1(p):
            return json.dumps({"answer": "réponse", "claims": claims})

        config = bs_config.BrainedSearchConfig(
            search_provider=_Provider(), llm1=llm1, claim_verifier=verifier
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        options = {"max_urls": 2, "use_llm2": False, **option_overrides}
        request = _request(**options)

        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {
                        "text": passage_text if index == 0 else "page sans rapport",
                        "url": url,
                        "title": url,
                        "date": None,
                    }
                    for index, url in enumerate(urls)
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            return await orchestrator.research(request)

    async def test_only_real_supporting_evidence_is_kept(self):
        result = await self._run(
            claims=[
                {
                    "text": "le RAG hybride combine BM25",
                    "evidence": ["w1", "w2"],
                }
            ],
            passage_text="le RAG hybride combine BM25",
        )
        claim = result.claims[0]
        self.assertTrue(claim.verified)
        self.assertEqual(claim.verification, "verified")
        self.assertEqual(claim.evidence, ["w1"])
        self.assertTrue(result.passages[0].verified)
        self.assertFalse(result.passages[1].verified)

    async def test_no_evidence_is_uncheckable_not_false(self):
        result = await self._run(
            claims=[{"text": "le RAG hybride combine BM25", "evidence": []}],
            passage_text="le RAG hybride combine BM25",
        )
        claim = result.claims[0]
        self.assertFalse(claim.verified)
        self.assertEqual(claim.verification, "uncheckable")

    async def test_lexical_verification_is_on_by_default(self):
        # « le » + « combine » (et non une simple copie de la source) : le test
        # porte sur le défaut de l'option, pas sur la couverture lexicale.
        result = await self._run(
            claims=[
                {
                    "text": "le RAG hybride combine BM25",
                    "evidence": ["w1"],
                }
            ],
            passage_text="le RAG hybride combine BM25 et une recherche dense",
        )
        self.assertTrue(result.claims[0].verified)
        self.assertEqual(result.claims[0].verification, "verified")

    async def test_semantic_judge_receives_one_prompt_and_marks_passage(self):
        prompts = []

        async def judge(prompt):
            prompts.append(prompt)
            return "SUPPORTED"

        result = await self._run(
            claims=[
                {
                    "text": "l'approche améliore la pertinence",
                    "evidence": ["w1"],
                }
            ],
            passage_text="cette architecture augmente la précision des résultats",
            semantic_verify=True,
            verifier=judge,
        )
        claim = result.claims[0]
        self.assertTrue(prompts)
        self.assertIn("l'approche améliore la pertinence", prompts[0])
        self.assertIn("cette architecture augmente la précision", prompts[0])
        self.assertTrue(claim.verified)
        self.assertEqual(claim.verification, "verified")
        self.assertEqual(claim.evidence, ["w1"])


class RawResearchTests(unittest.IsolatedAsyncioTestCase):
    """``research_raw`` : récupération + fusion, mais aucun appel à sum_LLM."""

    def _orchestrator(self, llm1):
        hits = _hits()

        class _Provider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return list(hits)

        config = bs_config.BrainedSearchConfig(search_provider=_Provider(), llm1=llm1)
        return bs_orch.UnifiedSearchOrchestrator(config)

    async def test_no_llm1_call_and_raw_answer(self):
        def forbidden_llm1(prompt):  # tout appel à sum_LLM fait échouer le test
            raise AssertionError("sum_LLM ne doit pas être appelé en mode raw")

        orchestrator = self._orchestrator(forbidden_llm1)
        request = _request(max_urls=3)

        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {"text": f"passage {u}", "url": u, "title": "t", "date": None}
                    for u in urls
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research_raw(request)
        self.assertTrue(result.passages, "les passages sont la réponse")
        self.assertIn("without synthesis", result.answer)
        self.assertIn(result.passages[0].source, result.answer)
        self.assertEqual(result.claims, [])
        self.assertEqual(result.trace.tokens, {"synthesis": "skipped (raw)"})
        # les passages restent consultables par get_source
        self.assertTrue(orchestrator.passages_for(result.search_id))

    async def test_raw_search_without_any_llm_configured(self):
        orchestrator = self._orchestrator(llm1=None)
        request = _request(max_urls=2)

        async def fake_scrape(urls, **kwargs):
            return (
                [
                    {"text": f"passage {u}", "url": u, "title": "t", "date": None}
                    for u in urls
                ],
                [],
            )

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research_raw(request)
        self.assertTrue(result.passages)
        self.assertNotIn("sum_LLM non configuré", result.answer)


class SpeculativeScrapeTests(unittest.IsolatedAsyncioTestCase):
    """Le scraping des meilleures URL par règles court pendant l'appel sel_LLM.

    Défaut mesuré (4.md §4.29) : la présélection sel_LLM était un étage **sérialisé**
    entre la recherche et le scraping, donc son délai s'ajoutait à l'étape Web
    entière. Le classement par règles, lui, ne dépend d'aucun modèle : il est
    disponible tout de suite, et ses premières URL peuvent être aspirées
    pendant que le petit modèle réfléchit.
    """

    @staticmethod
    def _provider(urls):
        class _Provider:
            name = "fake"

            async def search(self, query, *, max_results=20, **kwargs):
                return [
                    SearchHit(
                        title=f"T{i}", url=url, snippet="rag hybride", engine="bing"
                    )
                    for i, url in enumerate(urls)
                ]

        return _Provider()

    async def test_scraping_starts_before_the_preselection_returns(self):
        urls = [f"https://site{i}.example/page" for i in range(1, 10)]
        started = time.monotonic()
        events: list[tuple[str, float]] = []

        def llm2(prompt: str) -> str:
            time.sleep(0.4)  # un petit modèle lent : 0,4 s de présélection
            events.append(("llm2", time.monotonic() - started))
            selected = ", ".join(
                json.dumps({"url": u, "reason": "r", "score": 9}) for u in urls[:2]
            )
            return '{"selected": [' + selected + "]}"

        async def fake_scrape(targets, **kwargs):
            events.append(("scrape", time.monotonic() - started))
            return (
                [
                    {"text": f"mot {u} " * 30, "url": u, "title": "t", "date": None}
                    for u in targets
                ],
                [],
            )

        config = bs_config.BrainedSearchConfig(
            search_provider=self._provider(urls),
            llm1=lambda p: '{"answer": "ok"}',
            llm2=llm2,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(_request(max_urls=2))

        scrapes = [t for kind, t in events if kind == "scrape"]
        selections = [t for kind, t in events if kind == "llm2"]
        self.assertTrue(scrapes and selections, events)
        self.assertLess(
            scrapes[0],
            selections[0],
            "le premier scraping doit partir avant la fin de la présélection",
        )
        self.assertTrue(result.passages)

    async def test_pages_scraped_for_nothing_are_dropped(self):
        """Le pari ne change pas la sélection : une page écartée n'entre pas."""
        urls = [f"https://site{i}.example/page" for i in range(1, 10)]
        waves: list[list[str]] = []

        def llm2(prompt: str) -> str:
            # le modèle retient les deux dernières, à l'opposé du classement par
            # règles (qui pointe les trois premières)
            selected = ", ".join(
                json.dumps({"url": u, "reason": "r", "score": 9}) for u in urls[-2:]
            )
            return '{"selected": [' + selected + "]}"

        async def fake_scrape(targets, **kwargs):
            waves.append(list(targets))
            return (
                [
                    {"text": f"mot {u} " * 30, "url": u, "title": "t", "date": None}
                    for u in targets
                ],
                [],
            )

        config = bs_config.BrainedSearchConfig(
            search_provider=self._provider(urls),
            llm1=lambda p: '{"answer": "ok"}',
            llm2=llm2,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research(_request(max_urls=2))

        speculative = set(waves[0])
        self.assertTrue(speculative & set(urls[:3]), waves)
        kept = {p.url for p in result.passages}
        self.assertEqual(kept, set(urls[-2:]), [p.url for p in result.passages])
        self.assertTrue(speculative.isdisjoint(kept), waves)


class SharedEnvTests(unittest.TestCase):
    """Régressions de lecture de l'environnement (config.BrainedSearchConfig).

    ``SEARXNG_URL`` et ``SEARXNG_TIMEOUT_S`` sont partagés avec le @WebSearch de
    kotaemon : ils sont documentés et exportés sans préfixe. Les lire uniquement
    en ``BRAINED_`` faisait retomber l'application sur ``http://searxng:8080``
    (hôte Docker) et échouer toute recherche web en local.
    """

    def test_searxng_url_is_read_without_prefix(self):
        with mock.patch.dict(os.environ, {"SEARXNG_URL": "http://127.0.0.1:8888"}):
            config = bs_config.BrainedSearchConfig()
        self.assertEqual(config.searxng_url, "http://127.0.0.1:8888")

    def test_prefixed_name_wins_over_shared_name(self):
        env = {
            "SEARXNG_URL": "http://shared:8888",
            "BRAINED_SEARXNG_URL": "http://specific:9999",
        }
        with mock.patch.dict(os.environ, env):
            config = bs_config.BrainedSearchConfig()
        self.assertEqual(config.searxng_url, "http://specific:9999")

    def test_default_stays_the_compose_host(self):
        env = {k: v for k, v in os.environ.items() if "SEARXNG_URL" not in k}
        with mock.patch.dict(os.environ, env, clear=True):
            config = bs_config.BrainedSearchConfig()
        self.assertEqual(config.searxng_url, "http://searxng:8080")


if __name__ == "__main__":
    unittest.main()


class SynthesisFailureMessageTests(unittest.IsolatedAsyncioTestCase):
    """Un échec de synthèse doit être lisible, même sans texte d'exception."""

    async def test_timeout_error_reports_a_deadline_not_an_empty_message(self):
        from brained_search.models import SearchRequest

        class _TimeoutLLM:
            def __call__(self, prompt):
                raise TimeoutError()

        async def _slow_llm(prompt):
            raise TimeoutError()

        config = bs_config.BrainedSearchConfig(
            llm1=_slow_llm, search_provider=None, rag_backend=None
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = SearchRequest(
            brief="un brief suffisamment long pour passer la validation",
            keyword_sets=[["terme"]],
            sources=["web"],
        )
        settings = bs_orch.effective_settings(
            request, bs_config.PROFILES["fast"], config
        )
        Trace = __import__("brained_search.models", fromlist=["Trace"]).Trace

        errors: list = []
        (
            answer,
            claims,
            contradictions,
            missing,
            _coverage,
        ) = await orchestrator._synthesize(
            request,
            settings,
            [],
            errors,
            Trace(),
            lambda: 5.0,
        )
        self.assertEqual(answer, "")
        self.assertTrue(errors, "l'échec doit être tracé")
        self.assertIn("synthesis timeout exceeded", errors[0].error)
        self.assertTrue(missing and "timeout exceeded" in missing[0])
