"""Budget de temps de ``fast_search`` : réponse avant la coupure du client.

Ces tests couvrent trois défauts mesurés, tous dans le chemin « rapide » :

- la deadline était attentiste : la première étape lente (SearXNG à 25 s de
  délai, deux reprises) mangeait les 25 s, et la recherche rendait **zéro**
  passage à l'échéance, précisément au moment où le client coupait ;
- une branche interrompue faisait perdre l'autre (le RAG déjà prêt partait avec
  la branche Web coupée) ;
- une résolution DNS encore en vol à l'échéance retenait ``asyncio.run()`` :
  ``asyncio.to_thread`` utilise le pool par défaut, que la fermeture de la
  boucle attend. Mesuré 43 s pour une deadline de 25 s (25 s de pipeline + 18 s
  de résolutions), d'où un ``fast_search`` au-delà des 30 s que coupent la
  plupart des chatbots.

Exécutables avec ``python -m unittest`` (depuis ``libs/brained_search``) ou
pytest.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import config as bs_config  # noqa: E402
from brained_search import llm2 as bs_llm2  # noqa: E402
from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search import scrape as bs_scrape  # noqa: E402
from brained_search.models import (  # noqa: E402
    PartialError,
    Passage,
    SearchOptions,
    SearchRequest,
    WebQuery,
)
from brained_search.providers.base import SearchHit  # noqa: E402


def _slow_extract_worker(html: str, url: str) -> dict:
    """Extraction Trafilatura simulée (0,3 s) dans le processus ouvrier."""
    time.sleep(0.3)
    return {"title": url, "text": "x" * 600, "date": None}


def _request(deadline_s: float = None, grouped: bool = True) -> SearchRequest:
    if deadline_s is None:
        deadline_s = bs_config.PROFILES["fast"]["deadline_s"]
    return SearchRequest(
        brief="état de l'art du RAG hybride pour un usage interne",
        keyword_sets=[["RAG hybride"]],
        web_queries=[WebQuery(keywords=["RAG hybride"])] if grouped else [],
        sources=["web"],
        profile="fast_search",
        options=SearchOptions(deadline_s=deadline_s),
    )


def _isolated_request() -> SearchRequest:
    """Requête ``fast`` sans fournisseur payant : seuls les hits du faux
    fournisseur comptent, donc le classement par règles est déterministe."""
    request = _request()
    request.options.paid_web = False
    request.options.langsearch_enabled = False
    request.options.anysearch_enabled = False
    return request


def _profile_request(profile: str, deadline_s: float = None) -> SearchRequest:
    """Requête d'un profil nommé, pour lire ses plafonds d'étape."""
    return SearchRequest(
        brief="état de l'art du RAG hybride pour un usage interne",
        keyword_sets=[["RAG hybride"]],
        sources=["web"],
        profile=profile,
        options=SearchOptions(deadline_s=deadline_s),
    )


def _hits() -> list[SearchHit]:
    return [
        SearchHit(
            title=f"T{i}",
            url=f"https://alpha{i}.example/page",
            snippet="rag hybride",
            engine="bing",
        )
        for i in range(4)
    ]


class StageCapsTests(unittest.TestCase):
    """Les plafonds d'étape sont déclarés, lus et respectés."""

    def test_fast_profile_caps_every_stage_inside_its_deadline(self):
        fast = bs_config.PROFILES["fast"]
        caps = fast["stage_caps"]
        self.assertEqual(set(caps), {"search", "select", "scrape"})
        # plafonds et non réservations : c'est ``search + select`` qui doit
        # laisser du temps de lecture (4.md §4.46) ; la présélection prend 6 s,
        # la lecture garde 12,5 s au pire et tout le reste de l'échéance quand
        # la recherche rend vite
        self.assertLessEqual(
            caps["search"] + caps["select"],
            fast["deadline_s"] - 2.5,
            "la lecture garde au moins 2,5 s sur une deadline de 27 s",
        )
        # la lecture reçoit le **reste** de l'échéance : le quota de scraping
        # n'est pas une réserve à part, c'est 27 − 8,5 − 6
        self.assertAlmostEqual(
            caps["scrape"],
            fast["deadline_s"] - caps["search"] - caps["select"],
        )
        # le pari spéculatif (40 % du quota de lecture) doit avoir rendu la main
        # avant la fin du plafond de présélection : c'est ce qui permet de
        # réutiliser ses pages quand les règles classent à la place du modèle
        self.assertLessEqual(
            caps["scrape"] * bs_orch.SPECULATIVE_SHARE, caps["select"]
        )
        # la deadline reste sous la coupure des clients (30 s), avec 1 s de marge
        self.assertEqual(fast["deadline_s"], 27.0)
        self.assertLessEqual(fast["deadline_s"], 29.0)

    def test_balanced_and_deep_reserve_the_synthesis_time(self):
        """§4.29 : sans plafond, l'étape Web prenait 56,8 s sur 75.

        ``sum_LLM`` était alors coupé avant de répondre.
        """
        for name in ("balanced", "extended"):
            profile = bs_config.PROFILES[name]
            self.assertEqual(
                set(profile["stage_share"]), {"search", "select", "scrape"}
            )
            settings = bs_orch.effective_settings(
                _profile_request(name), profile, bs_config.BrainedSearchConfig()
            )
            self.assertEqual(set(settings.stage_caps), {"search", "select", "scrape"})
            spent = sum(settings.stage_caps.values())
            self.assertLessEqual(
                spent,
                0.6 * profile["deadline_s"],
                f"{name} : les étapes Web gardent la majorité de la deadline",
            )
            # la synthèse garde au moins 30 s : le modèle principal (ernie)
            # en coûte 31 s sur un prompt réaliste (config.py)
            self.assertGreaterEqual(profile["deadline_s"] - spent, 30.0, name)

    def test_shares_follow_the_deadline_asked_by_the_caller(self):
        """Une deadline plus large agrandit les étapes, pas la part de sum_LLM."""
        settings = bs_orch.effective_settings(
            _profile_request("balanced", deadline_s=100.0),
            bs_config.PROFILES["balanced"],
            bs_config.BrainedSearchConfig(),
        )
        self.assertEqual(settings.stage_caps["search"], 16.0)
        self.assertEqual(settings.stage_caps["select"], 12.0)
        self.assertEqual(settings.stage_caps["scrape"], 30.0)
        self.assertGreaterEqual(100.0 - sum(settings.stage_caps.values()), 30.0)

    def test_searxng_attempts_fit_in_the_search_share(self):
        """8,5 s : une tentative par SearXNG tient dans la part de recherche."""
        config = bs_config.BrainedSearchConfig()
        self.assertEqual(config.searxng_timeout_s, 8.5)
        self.assertEqual(config.searxng_max_retries, 1)
        attempt = config.searxng_timeout_s + 0.7
        settings = bs_orch.effective_settings(
            _profile_request("balanced"),
            bs_config.PROFILES["balanced"],
            bs_config.BrainedSearchConfig(),
        )
        self.assertLess(attempt, settings.stage_caps["search"], "backoff compris")
        # la reprise, elle, ne tient que dans le mou restant : à 8,5 s du client
        # (17,7 s pour deux tentatives) le plafond d'étape la coupe, c'est le
        # compromis assumé — le serveur rend ses résultats partiels à 4 s.
        self.assertGreater(
            config.searxng_timeout_s * (config.searxng_max_retries + 1) + 0.7,
            settings.stage_caps["search"],
        )

    def test_caps_reach_the_effective_settings(self):
        settings = bs_orch.effective_settings(
            _request(), bs_config.PROFILES["fast"], bs_config.BrainedSearchConfig()
        )
        self.assertEqual(
            settings.stage_caps, {"search": 8.5, "select": 6.0, "scrape": 12.5}
        )

    def test_a_stage_cap_is_one_envelope_not_a_cap_per_call(self):
        """Deux ensembles de mots-clés partagent les 8,5 s de la recherche.

        Sans cela, chaque appel de la même étape recevait le plafond entier et
        l'étape durait un multiple de son quota — la présélection héritait
        alors d'un reste dérisoire (4.md §4.46).
        """
        settings = bs_orch.effective_settings(
            _request(), bs_config.PROFILES["fast"], bs_config.BrainedSearchConfig()
        )
        with mock.patch.object(bs_orch.time, "monotonic") as now:
            now.side_effect = [100.0, 100.0, 106.0, 108.0]
            clock = bs_orch.UnifiedSearchOrchestrator._stage_clock(
                settings, "search", lambda: 27.0
            )
            first, second, third = clock(), clock(), clock()
        self.assertAlmostEqual(first, 8.5)
        self.assertAlmostEqual(second, 2.5)
        self.assertAlmostEqual(third, 0.5)

    def test_the_wave_stops_waiting_once_it_has_enough(self):
        """Un fournisseur rapide suffit : la vague ne suit pas le plus lent.

        Mesuré : 5,0 s de vague en médiane pour un fournisseur à 4,5 s alors
        qu'un autre rendait en 3,6 s (4.md §4.47).
        """

        async def _run():
            fast = asyncio.sleep(0, result=[{"u": 1}] * 20)
            slow = asyncio.sleep(5, result=[{"u": 2}] * 20)
            tasks = {asyncio.create_task(fast), asyncio.create_task(slow)}
            started = time.monotonic()
            done, pending = await bs_orch.UnifiedSearchOrchestrator._wait_enough(
                tasks, 8.5, 16
            )
            elapsed = time.monotonic() - started
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            return done, pending, elapsed

        done, pending, elapsed = asyncio.run(_run())
        self.assertEqual(len(done), 1)
        self.assertEqual(len(pending), 1)
        self.assertLess(elapsed, 1.0, "la tâche lente ne doit pas être attendue")

    def test_the_wave_waits_when_it_does_not_have_enough(self):
        async def _run():
            small = asyncio.sleep(0, result=[{"u": 1}] * 4)
            slow = asyncio.sleep(0.2, result=[{"u": 2}] * 20)
            tasks = {asyncio.create_task(small), asyncio.create_task(slow)}
            return await bs_orch.UnifiedSearchOrchestrator._wait_enough(tasks, 8.5, 16)

        done, pending = asyncio.run(_run())
        self.assertEqual(len(done), 2)
        self.assertFalse(pending)

    def test_stage_budget_takes_the_smallest_of_cap_and_remaining_time(self):
        settings = bs_orch.effective_settings(
            _request(), bs_config.PROFILES["fast"], bs_config.BrainedSearchConfig()
        )
        budget = bs_orch.UnifiedSearchOrchestrator._stage_budget
        self.assertEqual(budget(settings, "search", lambda: 27.0), 8.5)
        # moins de temps restant que le plafond : le restant gagne
        self.assertEqual(budget(settings, "search", lambda: 2.0), 2.0)
        # étape sans plafond : tout le temps restant (comportement historique)
        self.assertEqual(budget(settings, "rerank", lambda: 12.0), 12.0)


class SlowStageTests(unittest.IsolatedAsyncioTestCase):
    """Un fournisseur ou une page lente ne consomme plus la deadline entière."""

    def _config(self, provider) -> bs_config.BrainedSearchConfig:
        config = bs_config.BrainedSearchConfig(search_provider=provider)
        config.rag_backend = None
        config.llm2 = None
        config.langsearch_api_key = ""
        return config

    async def test_slow_search_is_cut_and_the_reason_is_named(self):
        class _HangingProvider:
            name = "lent"

            async def search(self, query, **kwargs):
                await asyncio.sleep(30)
                return _hits()

        async def fake_scrape(urls, **kwargs):
            return ([], [])

        orchestrator = bs_orch.UnifiedSearchOrchestrator(
            self._config(_HangingProvider())
        )
        start = time.monotonic()
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research_raw(_request())
        elapsed = time.monotonic() - start
        cap = bs_config.PROFILES["fast"]["stage_caps"]["search"]
        self.assertLess(
            elapsed,
            cap + 1.5,
            f"recherche coupée au plafond de l'étape ({cap} s), pas à la deadline",
        )
        messages = [f"{e.target}: {e.error}" for e in result.partial_errors]
        self.assertEqual(len(messages), 1, messages)
        self.assertIn("interrompue", messages[0])
        self.assertIn("lent", messages[0])

    async def test_completed_branch_survives_a_cut_web_branch(self):
        """Le RAG déjà prêt ne part plus avec la branche Web interrompue."""

        class _Rag:
            def search(self, query, *, collections=None, top_k=10, mode="hybrid"):
                return [
                    bs_orch.RAGHit(
                        doc_id="d1",
                        text=f"passage interne pour {query}",
                        score=0.9,
                        file_name="notes.md",
                        page_label=1,
                        metadata={},
                    )
                ]

        class _HangingProvider:
            name = "lent"

            async def search(self, query, **kwargs):
                await asyncio.sleep(30)
                return _hits()

        config = self._config(_HangingProvider())
        config.rag_backend = _Rag()
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request(deadline_s=2.0)
        request.sources = ["rag", "web"]
        request.web_queries = []

        start = time.monotonic()
        result = await orchestrator.research_raw(request)
        self.assertLess(time.monotonic() - start, 4.0)
        self.assertTrue(
            [p for p in result.passages if p.kind == "rag"],
            "les passages RAG terminés doivent être rendus",
        )
        stages = {e.target for e in result.partial_errors if e.stage == "retrieval"}
        self.assertEqual(stages, {"web"})

    async def test_scrape_budget_stops_the_wave_and_keeps_fetched_pages(self):
        pages = {"https://a.example/1": "x" * 800}

        async def fake_fetch(url, **kwargs):
            if url in pages:
                return "t", pages[url], None
            await asyncio.sleep(30)
            return "t", "y" * 800, None

        start = time.monotonic()
        with mock.patch.object(bs_scrape, "extract_page_content", fake_fetch):
            passages, errors = await bs_scrape.scrape_urls(
                ["https://a.example/1", "https://b.example/2"], budget_s=0.4
            )
        self.assertLess(time.monotonic() - start, 2.0)
        self.assertEqual([p["url"] for p in passages], ["https://a.example/1"])
        # une seule erreur agrégée : la page coupée n'occupe plus une ligne
        self.assertEqual(len(errors), 1, errors)
        self.assertEqual(errors[0]["url"], "")
        self.assertIn("budget de scraping épuisé", errors[0]["error"])
        self.assertIn("1 page(s) sur 2", errors[0]["error"])

    async def test_pages_with_no_budget_left_are_not_launched(self):
        """Le budget épuisé saute la page au lieu de la tenter et d'échouer."""
        attempted: list[str] = []

        async def slow_fetch(url, **kwargs):
            attempted.append(url)
            await asyncio.sleep(30)
            return "t", "z" * 800, None

        # première page lente : elle consomme tout le budget ; les suivantes
        # (série 2 = même sémaphore saturé) ne doivent jamais partir
        with mock.patch.object(bs_scrape, "extract_page_content", slow_fetch):
            passages, errors = await bs_scrape.scrape_urls(
                [f"https://slow.example/{i}" for i in range(4)],
                budget_s=0.3,
                max_concurrency=1,
            )
        self.assertEqual(passages, [])
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("4 page(s) sur 4", errors[0]["error"])
        # une seule page a été lancée : les trois autres n'ont pas coûté de requête
        self.assertEqual(len(attempted), 1, attempted)


def _pari_and_main(test, waves):
    """Sépare les appels du pari (une tâche par URL) de la vague principale.

    Le pari ne fait plus attendre la vague principale : chaque URL pariée part
    dans sa propre tâche, donc ses appels ne portent qu'une URL. Les rendre
    lisibles évite de figer ce découpage dans chaque test.
    """
    pari = [w[0] for w in waves if len(w) == 1]
    main = [w for w in waves if len(w) > 1]
    test.assertEqual(len(pari), bs_orch.SPECULATIVE_URLS, waves)
    test.assertEqual(len(main), 1, waves)
    return pari, main[0]


class ScrapeWaveBudgetTests(unittest.IsolatedAsyncioTestCase):
    """Budget de la vague principale et attente du scraping spéculatif.

    Défaut mesuré : quand sel_LLM dépassait son plafond (repli par règles) puis
    que l'attente du pari spéculatif consommait le reste, les huit pages
    recevaient le plancher de 1 s et échouaient toutes. Le pari ne prend donc
    qu'une fraction du quota, l'attente qui le joint est bornée, et le chemin
    sans synthèse rend à la lecture le temps qu'aucune synthèse ne prendra.
    """

    def _config(self, provider) -> bs_config.BrainedSearchConfig:
        config = bs_config.BrainedSearchConfig(search_provider=provider)
        config.rag_backend = None
        config.llm2 = None
        config.langsearch_api_key = ""
        return config

    def _provider(self, urls):
        class _Provider:
            name = "essai"

            async def search(self, query, **kwargs):
                return [
                    SearchHit(
                        title=f"T{i}", url=u, snippet="rag hybride", engine="bing"
                    )
                    for i, u in enumerate(urls)
                ]

        return _Provider()

    def _isolated_config(self, urls) -> bs_config.BrainedSearchConfig:
        """Configuration sans autre fournisseur que le faux.

        ``parallel`` est activé par défaut (``PARALLEL_ENABLED``) et joindrait
        un vrai service : ses hits rendraient le classement par règles — donc
        l'ordre du pari — imprévisible.
        """
        config = self._config(self._provider(urls))
        config.parallel_enabled = False
        return config

    async def test_speculative_wave_cannot_eat_the_main_wave(self):
        urls = [f"https://site{i}.example/page" for i in range(1, 10)]
        waves: list[tuple[list[str], float]] = []

        def llm2(prompt: str) -> str:
            # présélection lente : le pari a de l'avance et a le temps de bloquer
            time.sleep(2.0)
            selected = ", ".join(
                json.dumps({"url": u, "reason": "r", "score": 9}) for u in urls[:3]
            )
            return '{"selected": [' + selected + "]}"

        async def fake_scrape(targets, budget_s=None, **kwargs):
            waves.append((list(targets), budget_s))
            if len(targets) == 1:
                await asyncio.sleep(30)  # pari bloqué : annulé, jamais attendu
            return (
                [
                    {"text": f"mot {u} " * 30, "url": u, "title": "t", "date": None}
                    for u in targets
                ],
                [],
            )

        config = self._config(self._provider(urls))
        config.llm2 = llm2
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _request()
        request.options.max_urls = 3

        started = time.monotonic()
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research_raw(request)
        elapsed = time.monotonic() - started

        self.assertTrue(result.passages, "les pages lues doivent être rendues")
        self.assertLess(elapsed, 10.0, "le pari bloqué ne retient pas la recherche")
        # une tâche par URL pariée, puis la vague principale ; ``max_urls = 3``
        # borne le pari à trois pages
        pari = [b for targets, b in waves if len(targets) == 1]
        self.assertEqual(len(pari), 3, waves)
        main = [b for targets, b in waves if len(targets) > 1]
        self.assertEqual(len(main), 1, waves)
        speculative_budget = pari[0]
        main_budget = main[0]
        cap = bs_config.PROFILES["fast"]["stage_caps"]["scrape"]
        self.assertLess(
            speculative_budget,
            cap,
            "le pari ne reçoit qu'une fraction du quota de l'étape",
        )
        self.assertGreater(
            main_budget,
            2.0,
            f"la vague principale garde un vrai budget ({main_budget} s)",
        )

    async def test_rules_fallback_reuses_the_speculative_pages(self):
        """Repli par règles : les pages du pari **sont** les premières lues.

        Le pari lit la tête du classement par règles pendant la présélection
        (``SPECULATIVE_URLS``). Quand sel_LLM est coupé, les règles classent à
        sa place et rendent ces mêmes pages en tête : elles doivent être
        rendues telles quelles, ni annulées ni relues (4.md §4.29).
        """
        urls = [f"https://site{i}.example/page" for i in range(1, 10)]
        waves: list[list[str]] = []

        def llm2(prompt: str) -> str:
            # plus lent que le plafond de présélection : repli par règles
            time.sleep(2.0)
            return '{"selected": []}'

        async def fake_scrape(targets, budget_s=None, **kwargs):
            waves.append(list(targets))
            return (
                [
                    {"text": f"mot {u} " * 30, "url": u, "title": "t", "date": None}
                    for u in targets
                ],
                [],
            )

        config = self._isolated_config(urls)
        config.llm2 = llm2
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _isolated_request()
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape), mock.patch.dict(
            bs_config.PROFILES["fast"]["stage_caps"], {"select": 0.2}
        ):
            result = await orchestrator.research_raw(request)

        speculative, rest = _pari_and_main(self, waves)
        self.assertEqual(
            speculative,
            urls[: bs_orch.SPECULATIVE_URLS],
            "le pari lit la tête du classement par règles",
        )
        self.assertEqual(
            rest,
            [u for u in urls[:8] if u not in speculative],
            "les pages lues pendant la présélection ne sont pas relues",
        )
        read = {p.url for p in result.passages}
        self.assertEqual(read, set(urls[:8]))

    async def test_a_fallback_slower_than_the_wave_still_reuses_it(self):
        """Le cas courant : la présélection dure plus que le budget du pari.

        sel_LLM est coupé à son plafond, donc bien après la fin du pari : la
        tâche est alors terminée et ses pages sont rendues telles quelles. Une
        annulation à cet instant relirait les quatre pages du pari — c'est le
        défaut que ce test tient.
        """
        urls = [f"https://site{i}.example/page" for i in range(1, 10)]
        waves: list[list[str]] = []

        def llm2(prompt: str) -> str:
            time.sleep(2.0)  # plus lent que le plafond de présélection (1 s)
            return '{"selected": []}'

        async def fake_scrape(targets, budget_s=None, **kwargs):
            waves.append(list(targets))
            return (
                [
                    {"text": f"mot {u} " * 30, "url": u, "title": "t", "date": None}
                    for u in targets
                ],
                [],
            )

        config = self._isolated_config(urls)
        config.llm2 = llm2
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        # plafonds resserrés pour que le test reste court : le pari reçoit
        # ``max(SPECULATIVE_MIN_BUDGET_S, 40 % de 2,5 s)`` = 1,5 s et la
        # présélection est coupée à 2 s, donc après lui
        caps = {"select": 2.0, "scrape": 2.5}
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape), mock.patch.dict(
            bs_config.PROFILES["fast"]["stage_caps"], caps
        ):
            await orchestrator.research_raw(_isolated_request())

        speculative, rest = _pari_and_main(self, waves)
        self.assertEqual(speculative, urls[: bs_orch.SPECULATIVE_URLS])
        self.assertEqual(
            rest,
            [u for u in urls[:8] if u not in speculative],
            "le pari terminé n'est pas annulé : ses pages ne sont pas relues",
        )

    async def test_model_selection_fetches_only_the_pages_not_already_read(self):
        """Le modèle choisit hors du pari : seule la page manquante est lue.

        Le pari a lancé les 4 premières pages du classement par règles ; le
        modèle en retient 3 et 5 autres. Ces 5-là sont lues, les 3 pages du
        pari sont réutilisées, et la page du pari qu'il n'a pas retenue n'est
        pas rendue (le pari ne peut pas changer la sélection).
        """
        urls = [f"https://site{i}.example/page" for i in range(1, 10)]
        waves: list[list[str]] = []
        # le modèle retient 3 pages du pari (urls[0..2]) et 5 autres, jamais
        # urls[3] : l'ordre de sa liste est celui des pages à lire
        chosen = [
            urls[0],
            urls[1],
            urls[4],
            urls[5],
            urls[6],
            urls[7],
            urls[8],
            urls[2],
        ]

        async def fake_select(*args, **kwargs):
            return bs_llm2.URLSelection(
                selected=[{"url": u, "reason": "modèle", "score": 9} for u in chosen],
                rejected=[],
                used_fallback=False,
            )

        async def fake_scrape(targets, budget_s=None, **kwargs):
            waves.append(list(targets))
            return (
                [
                    {"text": f"mot {u} " * 30, "url": u, "title": "t", "date": None}
                    for u in targets
                ],
                [],
            )

        config = self._isolated_config(urls)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        with mock.patch.object(bs_orch, "select_urls", fake_select), mock.patch.object(
            bs_orch, "scrape_urls", fake_scrape
        ):
            result = await orchestrator.research_raw(_isolated_request())

        speculative = urls[: bs_orch.SPECULATIVE_URLS]
        pari, rest = _pari_and_main(self, waves)
        self.assertEqual(pari, speculative, "le pari lit la tête des règles")
        self.assertEqual(
            rest,
            [u for u in chosen if u not in speculative],
            "seules les pages absentes du pari sont lues",
        )
        read = {p.url for p in result.passages}
        self.assertEqual(read, set(chosen))
        self.assertNotIn(
            urls[3],
            read,
            "une page du pari non retenue par le modèle n'est pas rendue",
        )

    async def test_a_slow_reserve_wave_returns_its_pages_before_the_deadline(
        self,
    ):
        """La dernière vague rend ses pages **avant** l'échéance, pas après.

        Défaut mesuré (run de l'agent, 27 s) : sur le chemin brut la lecture
        recevait tout le restant de l'échéance, donc la dernière vague se
        terminait *sur* l'échéance. La branche Web était alors encore en vol,
        ``_retrieve`` l'annulait et la réponse ne gardait aucun des passages
        déjà lus (« étape interrompue à l'échéance »). La lecture s'arrête
        maintenant à ``remaining() - SCRAPE_RETURN_MARGIN_S``.
        """
        urls = [f"https://site{i}.example/page" for i in range(1, 6)]
        budgets: list[float] = []

        async def fake_scrape(targets, budget_s=None, **kwargs):
            # une page aussi lente que son budget : sans marge, la vague rend
            # la main à l'échéance exactement
            budgets.append(budget_s)
            await asyncio.sleep(budget_s or 0.0)
            return (
                [
                    {"text": f"mot {u} " * 30, "url": u, "title": "t", "date": None}
                    for u in targets[:1]  # une page rendue, le reste en échec
                ],
                [],
            )

        deadline = 3.0
        request = _isolated_request()
        request.options.deadline_s = deadline
        config = self._isolated_config(urls)
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)

        started = time.monotonic()
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research_raw(request)
        elapsed = time.monotonic() - started

        self.assertLess(
            elapsed,
            deadline,
            "la branche rend la main avant l'échéance, sinon elle est annulée",
        )
        self.assertTrue(result.passages, "les pages lues avant l'arrêt sont rendues")
        self.assertLessEqual(
            max(budgets),
            deadline - bs_orch.SCRAPE_RETURN_MARGIN_S + 0.3,
            f"la lecture garde une marge sous l'échéance ({budgets})",
        )
        self.assertFalse(
            [e for e in result.partial_errors if e.stage == "retrieval"],
            result.partial_errors,
        )

    async def test_a_fast_selection_does_not_wait_for_the_speculative_wave(self):
        """sel_LLM revenu vite : le pari déjà lu est gardé, le reste est annulé.

        Défaut mesuré : le modèle répondait en 1,3 s, le pari courait 5 s, et la
        présélection l'**attendait** — 4 s de lecture perdues, puis la vague
        principale relisait les pages du pari. Désormais la vague principale
        part tout de suite : les pages du pari déjà lues sont réutilisées, ses
        pages en vol sont annulées et relues par la vague principale.
        """
        urls = [f"https://site{i}.example/page" for i in range(1, 10)]
        waves: list[list[str]] = []
        pari_rapide = set(urls[:2])  # ces deux pages finissent avant le modèle

        def llm2(prompt: str) -> str:
            # 0,15 s : deux pages du pari ont le temps de finir, pas les autres
            # ni le budget du pari (5 s) — c'est tout l'écart que ce test tient
            time.sleep(0.15)
            return "1 2 3 4 5 6 7 8 9 10"

        async def fake_scrape(targets, budget_s=None, **kwargs):
            waves.append(list(targets))
            if len(targets) == 1:
                if targets[0] in pari_rapide:
                    await asyncio.sleep(0.01)
                else:
                    await asyncio.sleep(30)  # en vol : doit être annulé
            return (
                [
                    {"text": f"mot {u} " * 30, "url": u, "title": "t", "date": None}
                    for u in targets
                ],
                [],
            )

        config = self._isolated_config(urls)
        config.llm2 = llm2
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        request = _isolated_request()

        started = time.monotonic()
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            result = await orchestrator.research_raw(request)
        elapsed = time.monotonic() - started

        self.assertLess(
            elapsed,
            2.0,
            "la présélection n'attend pas le budget du pari (5 s ici)",
        )
        pari, rest = _pari_and_main(self, waves)
        self.assertEqual(sorted(pari), sorted(urls[: bs_orch.SPECULATIVE_URLS]))
        self.assertEqual(
            rest,
            [u for u in urls[:8] if u not in pari_rapide],
            "le pari déjà lu n'est pas relu, ses pages en vol le sont",
        )
        read = {p.url for p in result.passages}
        self.assertTrue(
            pari_rapide <= read, "les pages du pari déjà lues sont rendues"
        )

    async def test_raw_path_gives_the_read_the_time_no_synthesis_will_take(self):
        urls = [f"https://site{i}.example/page" for i in range(1, 6)]
        budgets: list[float] = []

        async def fake_scrape(targets, budget_s=None, **kwargs):
            budgets.append(budget_s)
            return (
                [
                    {"text": f"mot {u} " * 30, "url": u, "title": "t", "date": None}
                    for u in targets
                ],
                [],
            )

        # profil qui synthétise (``balanced``) : la part de ``scrape`` y est une
        # fraction de la deadline, donc nettement plus petite que le restant
        request = _profile_request("balanced", deadline_s=29.0)
        settings = bs_orch.effective_settings(
            request, bs_config.PROFILES["balanced"], bs_config.BrainedSearchConfig()
        )
        cap = settings.stage_caps["scrape"]
        self.assertLess(cap, 20.0, "la part de scrape réserve la synthèse")

        config = self._config(self._provider(urls))
        config.llm1 = lambda prompt: '{"answer": "ok"}'
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)

        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            await orchestrator.research_raw(request)
        raw_max = max(budgets)
        self.assertGreater(
            raw_max,
            1.5 * cap,
            f"sans synthèse, la lecture prend le temps restant ({raw_max} s)",
        )

        budgets.clear()
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape):
            await orchestrator.research(request)
        self.assertLessEqual(
            max(budgets),
            cap + 0.1,
            "avec synthèse, le quota de l'étape reste la borne",
        )


class RawAnswerTests(unittest.TestCase):
    """« No passages retained » dit **pourquoi**, au lieu de laisser deviner."""

    def test_empty_search_names_its_reasons(self):
        errors = [
            PartialError(
                stage="web_search",
                target="RAG hybride",
                error="aucun fournisseur n'a rendu d'URL",
            ),
            PartialError(
                stage="scrape",
                target="",
                error="budget de scraping épuisé (1 s) : 8 page(s) sur 8 non lues",
            ),
        ]
        answer = bs_orch._format_raw_answer("RAG hybride", [], errors)
        self.assertIn("No passages retained for: RAG hybride", answer)
        self.assertIn("Why nothing was retained:", answer)
        self.assertIn("web_search", answer)
        self.assertIn("budget de scraping épuisé", answer)
        bullets = [line for line in answer.splitlines() if line.startswith("- ")]
        self.assertEqual(len(bullets), 2, answer)

    def test_answer_with_passages_keeps_its_shape(self):
        passage = Passage(
            id="w1",
            kind="web",
            text="un texte utile",
            quote="un texte utile",
            source="https://a.example/page",
            url="https://a.example/page",
            title="T",
        )
        answer = bs_orch._format_raw_answer("RAG hybride", [passage], [])
        self.assertTrue(answer.startswith("Raw results (without synthesis) for:"))
        self.assertNotIn("Why nothing was retained", answer)


class LoopShutdownTests(unittest.TestCase):
    """Une résolution DNS en vol ne retient plus la fin de ``asyncio.run()``."""

    def test_pending_resolution_does_not_delay_asyncio_run(self):
        def slow_resolve(url, **kwargs):
            time.sleep(3)
            return ("93.184.216.34",)

        async def go():
            # la résolution est abandonnée à l'échéance, comme au deadline d'une
            # recherche, mais son thread tourne encore
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    bs_scrape._resolve_public_ips("https://slow.example/p"), 0.05
                )

        with mock.patch.object(bs_scrape, "resolve_public_ips", slow_resolve):
            start = time.monotonic()
            asyncio.run(go())
            elapsed = time.monotonic() - start

        self.assertLess(
            elapsed,
            1.0,
            "asyncio.run() a attendu le thread de résolution (pool par défaut)",
        )


class ParseOffloadTests(unittest.IsolatedAsyncioTestCase):
    """L'extraction du texte ne bloque plus la boucle (les trois profils).

    Trafilatura est du calcul pur : exécuté dans la coroutine, il immobilisait
    la boucle et les autres pages du même scraping n'avançaient plus (ni
    téléchargement ni lecture). Le scraping devenait séquentiel sans que rien ne
    le signale — sur ``brained_search`` et ``deep_brained_search`` (8 à 15
    pages), c'est du temps perdu sans aucune perte de qualité en échange.
    """

    async def test_pages_are_fetched_and_parsed_in_parallel(self):
        urls = [f"https://ex{i}.example/p" for i in range(4)]

        async def fake_fetch_page(url, **kwargs):
            html = f"<html><title>{url}</title><p>{'x' * 600}</p></html>"
            return html.encode("utf-8"), "text/html; charset=utf-8", {}

        with mock.patch.object(
            bs_scrape, "fetch_document", fake_fetch_page
        ), mock.patch.object(
            bs_scrape, "_extract_html_worker", _slow_extract_worker
        ):
            # démarre les deux processus ouvriers (contexte « spawn ») et
            # importe le module de test dans l'ouvrier hors du chronomètre :
            # seule la parallélisation des 4 extractions est mesurée
            await asyncio.gather(
                bs_scrape._parse_html("<html></html>", "https://warm1.example/"),
                bs_scrape._parse_html("<html></html>", "https://warm2.example/"),
            )
            start = time.monotonic()
            passages, errors = await bs_scrape.scrape_urls(
                urls, respect_robots=False, use_jina_fallback=False, use_cache=False
            )
            elapsed = time.monotonic() - start

        self.assertEqual(len(passages), 4, errors)
        # 4 extractions de 0,3 s : 1,2 s si elles s'exécutaient l'une après
        # l'autre, ~0,6 s avec deux processus ouvriers
        self.assertLess(
            elapsed,
            0.95,
            "les extractions se sont sérialisées : la boucle était bloquée",
        )


class PartialSearchHitsTests(unittest.IsolatedAsyncioTestCase):
    """Un hit déjà reçu n'est plus jeté par la coupure du quota d'étape.

    Comportement avant la correction (mesuré sur `fast_search`, deadline 12 s) :
    l'étape `search` était annulée à son quota, ses hits abandonnés, et la
    réponse sortait **sans aucun passage** alors que des URL existaient.
    Option A (§4.16) : le fournisseur publie son tampon ``last_partial_hits``
    et l'orchestrateur récupère ce tampon au moment d'annuler.
    """

    def _config(self, provider) -> bs_config.BrainedSearchConfig:
        config = bs_config.BrainedSearchConfig(search_provider=provider)
        config.rag_backend = None
        config.llm2 = None
        config.langsearch_api_key = ""
        return config

    async def test_hits_rendered_before_the_cut_are_kept(self):
        called: dict = {"scrape": []}
        saved = _hits()

        class _ProviderThatAnswersThenHangs:
            """Rend ses hits dans son tampon, puis ne se termine jamais."""

            name = "lent-mais-parlant"

            def __init__(self):
                self.last_partial_hits = []

            async def search(self, query, **kwargs):
                self.last_partial_hits = list(saved)
                await asyncio.sleep(60)
                return list(saved)

        async def fake_scrape(urls, **kwargs):
            called["scrape"].append(list(urls))
            return ([], [])

        provider = _ProviderThatAnswersThenHangs()
        orchestrator = bs_orch.UnifiedSearchOrchestrator(self._config(provider))
        # fournisseurs payants coupés : un second fournisseur en vol ajoutait un
        # ``PartialError`` sans hit conservé, et le test lisait la mauvaise ligne
        request = _isolated_request()
        request.options.deadline_s = 15.0
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape), mock.patch.dict(
            bs_config.PROFILES["fast"]["stage_caps"], {"search": 0.3}
        ):
            result = await orchestrator.research_raw(request)

        # la coupure est toujours signalée, et dit combien de hits survivent
        messages = [f"{e.stage}: {e.error}" for e in result.partial_errors]
        self.assertTrue(
            any(
                e.stage == "web_search" and "interrompue" in (e.error or "")
                for e in result.partial_errors
            ),
            messages,
        )
        salvaged = [e for e in result.partial_errors if e.stage == "web_search"]
        self.assertIn("conservé", salvaged[0].error)
        # les hits récupérés partent bien au scraping (donc vers des passages)
        scraped = [u for urls in called["scrape"] for u in urls]
        self.assertTrue(scraped, "les hits récupérés n'ont pas atteint le scraping")
        self.assertTrue(
            any(h.url in scraped for h in saved),
            f"aucune URL d'origine retrouvée dans {scraped}",
        )

    async def test_a_silent_provider_still_reports_the_cut(self):
        """Sans aucun hit reçu, le motif reste nu (rien à conserver)."""

        class _MuteProvider:
            name = "muet"
            last_partial_hits: list = []

            async def search(self, query, **kwargs):
                await asyncio.sleep(60)
                return []

        async def fake_scrape(urls, **kwargs):
            return ([], [])

        orchestrator = bs_orch.UnifiedSearchOrchestrator(self._config(_MuteProvider()))
        request = _request()
        request.options.deadline_s = 15.0
        with mock.patch.object(bs_orch, "scrape_urls", fake_scrape), mock.patch.dict(
            bs_config.PROFILES["fast"]["stage_caps"], {"search": 0.3}
        ):
            result = await orchestrator.research_raw(request)

        cut = [e for e in result.partial_errors if e.stage == "web_search"]
        self.assertTrue(cut and "interrompue" in cut[0].error)
        self.assertNotIn("conservé", cut[0].error)
