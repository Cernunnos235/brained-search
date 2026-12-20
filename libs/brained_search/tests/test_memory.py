"""Tests de la mémoire de recherche et de la mémoire personnelle (Mémoire/12.md).

Couverture des contrats qui, s'ils cassent, corrompent la mémoire en silence :

- les **5 classes de fraîcheur** couvrent les 21 catégories, les fenêtres
  ont les ordres de grandeur attendus, et l'« archive permanente » n'est
  accordée qu'aux classes général/stable avec une date explicite ancienne ;
- le **socle SQLite** rappelle lexicalement sans embedder (hors-ligne),
  filtre par fenêtre, réécrit de façon idempotente (id déterministe) et
  connaît les impasses d'URL ;
- le **worker threadé** applique les règles d'admission (cités sur le
  chemin avec synthèse, top-N sur le chemin brut, url_seen, anti-boucle) ;
- l'**orchestrateur** sert une page connue **sans réseau** (court-circuit
  physique de l'étape 4) et pèse la branche mémoire moins qu'une source
  fraîche ;
- le **serveur MCP** expose les trois outils et refuse les faits
  personnels quand le consentement n'est pas donné.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.llm1 import build_passages_block  # noqa: E402
from brained_search.memory_freshness import (  # noqa: E402
    CATEGORY_CLASSES,
    CLASS_WINDOWS,
    PERMANENT_ALLOWED_CLASSES,
    parse_iso_date,
    recency_weight,
    validity_window,
)
from brained_search.memory_store import (  # noqa: E402
    MemoryStore,
    entry_id,
    store_path_for,
)
from brained_search.memory_writer import (  # noqa: E402
    MemoryWriter,
    SearchMemory,
    build_search_job,
)
from brained_search.models import (  # noqa: E402
    Claim,
    Passage,
    PartialError,
    SearchOptions,
    SearchRequest,
    SearchResult,
    Trace,
)
from brained_search.categories import SEARCH_CATEGORIES  # noqa: E402
from brained_search.providers.base import SearchHit  # noqa: E402


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


class FreshnessMappingTests(unittest.TestCase):
    def test_every_category_has_a_class(self):
        self.assertEqual(
            set(CATEGORY_CLASSES), set(SEARCH_CATEGORIES), "21 catégories couvertes"
        )

    def test_five_classes_with_expected_orders(self):
        # périssable < conjoncture < technique ≤ général < stable
        self.assertLess(
            CLASS_WINDOWS["perishable"]["passage_ttl_s"],
            CLASS_WINDOWS["conjuncture"]["passage_ttl_s"],
        )
        self.assertLess(
            CLASS_WINDOWS["conjuncture"]["passage_ttl_s"],
            CLASS_WINDOWS["technical"]["passage_ttl_s"],
        )
        self.assertLess(
            CLASS_WINDOWS["general"]["passage_ttl_s"],
            CLASS_WINDOWS["stable"]["passage_ttl_s"],
        )
        # la synthèse vit plus longtemps que l'extrait, dans chaque classe
        for windows in CLASS_WINDOWS.values():
            self.assertGreaterEqual(
                windows["synthesis_ttl_s"], windows["passage_ttl_s"]
            )

    def test_recency_weight_stays_a_tiebreak(self):
        for category in SEARCH_CATEGORIES:
            weight = recency_weight(category)
            self.assertGreaterEqual(weight, 0.1)
            self.assertLessEqual(weight, 0.2, category)

    def test_technical_categories_map_correctly(self):
        for category in ("it", "coding", "ai", "cybersecurity"):
            self.assertEqual(CATEGORY_CLASSES[category], "technical")

    def test_permanent_archive_never_for_perishable_classes(self):
        self.assertNotIn("perishable", PERMANENT_ALLOWED_CLASSES)
        self.assertNotIn("conjuncture", PERMANENT_ALLOWED_CLASSES)
        self.assertNotIn("technical", PERMANENT_ALLOWED_CLASSES)


class DateParsingTests(unittest.TestCase):
    def test_accepts_iso_date_datetime_and_year(self):
        self.assertEqual(parse_iso_date("2026-03-01"), _utc(2026, 3, 1))
        parsed = parse_iso_date("2026-03-01T10:30:00")
        self.assertIsNotNone(parsed)
        self.assertEqual((parsed.year, parsed.month, parsed.day), (2026, 3, 1))
        self.assertEqual(parse_iso_date("2023"), _utc(2023, 1, 1))

    def test_refuses_ambiguous_text(self):
        for value in ("il y a 3 jours", "© 2021 Foo", "", None, "mars 2026", "12/03/26"):
            self.assertIsNone(parse_iso_date(value), value)


class ValidityWindowTests(unittest.TestCase):
    def test_passage_and_synthesis_windows_use_class_ttls(self):
        now = _utc(2026, 12, 10)
        _, until = validity_window(
            kind="passage",
            category="news",
            published_at=None,
            fetched_at=now,
            now=now,
        )
        self.assertEqual(until, now + timedelta(seconds=24 * 3600))
        _, until = validity_window(
            kind="synthesis",
            category="mathematics",
            published_at=None,
            fetched_at=now,
            now=now,
        )
        self.assertEqual(until, now + timedelta(days=365))

    def test_permanent_archive_needs_old_explicit_date_and_stable_class(self):
        old = _utc(2020, 1, 1)
        now = _utc(2026, 12, 10)
        # stable + date explicite ancienne : archive sans expiration
        _, until = validity_window(
            kind="passage",
            category="history",
            published_at=old,
            fetched_at=now,
            now=now,
        )
        self.assertIsNone(until)
        # technique avec la même vieille date : TTL de la classe, pas d'archive
        _, until = validity_window(
            kind="passage",
            category="coding",
            published_at=old,
            fetched_at=now,
            now=now,
        )
        self.assertEqual(until, old + timedelta(days=30))
        # date récente en classe stable : fenêtre normale (la page est « jeune »)
        _, until = validity_window(
            kind="passage",
            category="history",
            published_at=now - timedelta(days=10),
            fetched_at=now,
            now=now,
        )
        self.assertIsNotNone(until)

    def test_anchor_is_publication_when_known(self):
        published = _utc(2026, 6, 1)
        fetched = _utc(2026, 12, 10)
        valid_from, until = validity_window(
            kind="passage",
            category="general",
            published_at=published,
            fetched_at=fetched,
        )
        self.assertEqual(valid_from, published)
        self.assertEqual(until, published + timedelta(days=14))


def _store(tmp: str, *, personal: bool = False, **kwargs) -> MemoryStore:
    return MemoryStore(
        Path(tmp) / ("personal_memory.db" if personal else "web_memory.db"),
        personal=personal,
        **kwargs,
    )


def _entry(text: str, url: str = "https://a.example/page", category: str = "it"):
    from brained_search.memory_store import _WriteEntry

    return _WriteEntry(
        kind="passage",
        category=category,
        url=url,
        text=text,
        quote=text[:50],
        title="Titre",
        published_at=None,
        fetched_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
    )


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = _store(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_recall_is_lexical_without_any_embedder(self):
        self.store.write_entries([_entry("La fusion RRF combine les rangs de plusieurs listes.")])
        hits = self.store.recall("comment fonctionne la fusion RRF des rangs ?")
        self.assertTrue(hits)
        self.assertIn("RRF", hits[0].text)

    def test_vector_only_hit_below_min_similarity_is_dropped(self):
        stored = [1.0, 0.0]
        query_vec = [0.14, 0.99]  # cosinus ≈ 0,14 avec le vecteur stocké
        self.store.write_entries(
            [_entry("recette de cuisine aux pommes")],
            embedder=lambda texts: [stored] * len(texts),
            embed_model="test",
        )
        hits = self.store.recall(
            "orbite des planètes",
            embedder=lambda texts: [query_vec] * len(texts),
            embed_model="test",
        )
        self.assertEqual(hits, [])

    def test_low_cosine_hit_kept_when_it_matches_lexically(self):
        stored = [1.0, 0.0]
        query_vec = [0.14, 0.99]  # cosinus ≈ 0,14 avec le vecteur stocké
        self.store.write_entries(
            [_entry("recette de cuisine aux pommes")],
            embedder=lambda texts: [stored] * len(texts),
            embed_model="test",
        )
        hits = self.store.recall(
            "recette pommes orbite des planètes",
            embedder=lambda texts: [query_vec] * len(texts),
            embed_model="test",
        )
        self.assertEqual(len(hits), 1)
        self.assertIn("pommes", hits[0].text)

    def test_single_stopword_lexical_hit_is_not_returned(self):
        self.store.write_entries(
            [_entry(
                "Quel que soit le cadre, le règlement européen sur "
                "l'intelligence artificielle impose des obligations.",
                url="https://ai-act.example/",
            )]
        )
        hits = self.store.recall("Quel robot aspirateur choisir ?")
        self.assertEqual(hits, [])

    def test_passage_sharing_two_significant_terms_is_returned(self):
        self.store.write_entries(
            [_entry(
                "Un robot aspirateur autonome nettoie les sols.",
                url="https://robot.example/",
            )]
        )
        hits = self.store.recall("Quel robot aspirateur choisir ?")
        self.assertEqual(len(hits), 1)
        self.assertIn("robot aspirateur", hits[0].text)

    def test_stopword_only_query_returns_no_lexical_hit(self):
        self.store.write_entries(
            [_entry("Un passage avec des mots et le reste.", url="https://stop.example/")]
        )
        self.assertEqual(self.store.recall("le la les de des et ou quel"), [])

    def test_expired_entries_are_excluded_archives_are_kept(self):
        from brained_search.memory_store import _WriteEntry

        expired = _WriteEntry(
            kind="passage",
            category="news",
            url="https://old.example/",
            text="vieille actualité périmée sur le budget",
            fetched_at=datetime.now(timezone.utc) - timedelta(days=30),
        )
        permanent = _WriteEntry(
            kind="passage",
            category="history",
            url="https://hist.example/",
            text="histoire ancienne du budget de l'État",
            published_at=_utc(2019, 1, 1),
        )
        self.store.write_entries([expired, permanent])
        hits = self.store.recall("budget")
        urls = {hit.url for hit in hits}
        self.assertNotIn("https://old.example/", urls)
        self.assertIn("https://hist.example/", urls)

    def test_deterministic_id_makes_rewrites_idempotent(self):
        entry = _entry("texte identique réécrit deux fois")
        self.store.write_entries([entry])
        self.store.write_entries([entry])
        self.assertEqual(self.store.stats()["passages"], 1)
        self.assertEqual(entry_id("passage", "it", entry.url, entry.text), entry_id("passage", "it", entry.url, "texte identique réécrit deux fois"))

    def test_passages_for_urls_serves_only_fresh_entries(self):
        self.store.write_entries([_entry("contenu frais et utile", url="https://fresh.example/x")])
        found = self.store.passages_for_urls(["https://fresh.example/x"])
        self.assertIn("https://fresh.example/x", list(found.values())[0].url)
        self.assertEqual(found, self.store.passages_for_urls(["https://fresh.example/x"]))
        # une URL jamais vue n'est pas servie
        self.assertEqual(self.store.passages_for_urls(["https://new.example/y"]), {})

    def test_url_seen_failures_become_dead_ends_only_when_repeated(self):
        url = "https://dead.example/404"
        self.store.record_url_seen(url, status="failed")
        self.assertEqual(self.store.recent_url_failures(), set())
        self.store.record_url_seen(url, status="failed")
        self.assertEqual(self.store.recent_url_failures(), {url})
        # un succès referme l'impasse (la page a répondu entre-temps)
        self.store.record_url_seen(url, status="ok")
        self.assertEqual(self.store.recent_url_failures(), set())

    def test_tracking_param_variants_share_one_canonical_url(self):
        self.store.write_entries(
            [_entry("même page avec paramètres de tracking", url="https://a.example/page?utm_source=x")]
        )
        found = self.store.passages_for_urls(["https://a.example/page"])
        self.assertEqual(len(found), 1)

    def test_purge_removes_expired_physically(self):
        from brained_search.memory_store import _WriteEntry

        self.store.write_entries(
            [
                _WriteEntry(
                    kind="passage",
                    category="news",
                    url="https://gone.example/",
                    text="actualité très datée",
                    fetched_at=datetime.now(timezone.utc) - timedelta(days=30),
                )
            ]
        )
        self.assertEqual(self.store.purge_expired(), 1)
        self.assertEqual(self.store.stats()["passages"], 0)
        self.assertEqual(self.store.recall("actualité"), [])

    def test_hit_count_grows_on_recall(self):
        self.store.write_entries([_entry("un passage sur les modèles de reranking")])
        self.store.recall("reranking des modèles")
        self.store.recall("modèles de reranking")
        conn = self.store._connect()
        count = conn.execute("SELECT hit_count FROM passages").fetchone()["hit_count"]
        self.assertEqual(count, 2)


class PersonalStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = _store(self._tmp.name, personal=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_save_list_forget_cycle(self):
        self.store.save_fact(subject="mon VPN", relation="expiration", value="mars 2027")
        facts = self.store.list_facts()
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["subject"], "mon VPN")
        self.assertEqual(self.store.forget_fact(facts[0]["id"])["deleted"], 1)
        self.assertEqual(self.store.list_facts(), [])

    def test_contradiction_closes_the_old_fact_not_erases_it(self):
        first = self.store.save_fact(subject="abonnement", relation="prix", value="10 €")
        self.store.save_fact(
            subject="abonnement", relation="prix", value="12 €", replaces=first["id"]
        )
        open_facts = self.store.list_facts()
        self.assertEqual(len(open_facts), 1)
        self.assertEqual(open_facts[0]["value"], "12 €")
        closed = self.store.list_facts(include_closed=True)
        self.assertEqual(len(closed), 2)

    def test_recall_facts_matches_names_and_identifiers(self):
        self.store.save_fact(subject="imprimante", relation="référence", value="HP LaserJet 4010")
        self.assertTrue(self.store.recall_facts("quelle est ma référence d'imprimante ?"))
        # repli exact : un identifiant hors du vocabulaire FTS reste trouvé
        self.assertTrue(self.store.recall_facts("HP LaserJet 4010"))


def _result(passages: list[Passage], *, claims=None, failed=None, raw=False) -> SearchResult:
    claims = claims or []
    return SearchResult(
        answer="réponse de synthèse sur le sujet" if not raw else "",
        claims=claims,
        passages=passages,
        trace=Trace(pages_failed=failed or []),
        request={
            "web_queries": [{"keywords": ["x"], "language": "en", "category": "it", "time_range": "any"}],
            "raw": raw,
        },
    )


def _passage(pid: str, url: str, text: str, *, memory: bool = False) -> Passage:
    metadata: dict = {"selection": {}}
    if memory:
        metadata["memory"] = {"hit_id": "h", "url": url, "fetched_at": "2026-12-10"}
    return Passage(id=pid, kind="web", text=text, quote=text[:50], source=url, url=url, metadata=metadata)


class AdmissionRulesTests(unittest.TestCase):
    def test_synthesis_path_writes_cited_passages_and_a_synthesis(self):
        cited = _passage("w1", "https://a.example/1", "extrait cité par une affirmation")
        uncited = _passage("w2", "https://b.example/2", "extrait retenu mais jamais cité")
        claim = Claim(text="affirmation vérifiée", evidence=["w1"], verification="verified")
        result = _result([cited, uncited], claims=[claim], failed=[{"url": "https://c.example/3", "error": "HTTP error 404"}])
        job = build_search_job(result, raw=False, top_n=5)
        kinds = [entry.kind for entry in job.entries]
        self.assertIn("synthesis", kinds)
        self.assertEqual(kinds.count("passage"), 1)
        self.assertEqual(job.entries[0].url, "https://a.example/1")
        self.assertIn("https://a.example/1", job.urls_ok)
        self.assertIn("https://b.example/2", job.urls_ok)
        self.assertIn("https://c.example/3", job.urls_failed)
        self.assertEqual(job.cited_ids, ["w1"])

    def test_raw_path_writes_the_top_n_without_citation_counts(self):
        passages = [
            _passage(f"w{i}", f"https://r.example/{i}", f"passage classé numéro {i}") for i in range(1, 8)
        ]
        job = build_search_job(_result(passages, raw=True), raw=True, top_n=5)
        self.assertEqual(len(job.entries), 5)
        self.assertEqual({entry.kind for entry in job.entries}, {"passage"})
        self.assertEqual(job.cited_ids, [])

    def test_memory_served_passages_are_never_rewritten(self):
        # anti-boucle : un rappel qui se réécrirait doublerait la base
        fresh = _passage("w1", "https://a.example/1", "passage venu du web")
        souvenir = _passage("m1", "https://a.example/1", "passage servi par la mémoire", memory=True)
        job = build_search_job(_result([fresh, souvenir], raw=True), raw=True, top_n=5)
        self.assertEqual(len(job.entries), 1)

    def test_rag_passages_are_not_web_memory(self):
        rag = Passage(id="p1", kind="rag", text="document interne", source="doc.pdf")
        job = build_search_job(_result([rag], raw=True), raw=True, top_n=5)
        self.assertEqual(job.entries, [])


class WriterThreadTests(unittest.TestCase):
    def setUp(self):
        # ignore_cleanup_errors : le worker démon peut garder les fichiers
        # WAL ouverts au cleanup ; le répertoire part avec le processus de test
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store = _store(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _drain(self, writer, expected: int, timeout: float = 5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.store.stats()["passages"] >= expected:
                return
            time.sleep(0.02)
        self.fail("le worker n'a pas écrit à temps")

    def test_submit_writes_entries_and_urls_without_blocking(self):
        writer = MemoryWriter(self.store, queue_size=8)
        started = time.monotonic()
        submitted = writer.submit(
            build_search_job(
                _result([_passage("w1", "https://a.example/1", "texte mémorisable")], raw=True),
                raw=True,
                top_n=5,
            )
        )
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertTrue(submitted)
        self._drain(writer, 1)
        self.assertEqual(writer.stats["written"], 1)
        self.assertEqual(writer.stats["urls_ok"], 1)
        writer.close()

    def test_full_queue_drops_instead_of_blocking(self):
        writer = MemoryWriter(self.store, queue_size=1, retries=0)
        # occuper la file puis noyer : les soumissions en trop sont jetées
        for _ in range(10):
            writer.submit(
                build_search_job(
                    _result([_passage("w1", "https://a.example/1", "texte")], raw=True),
                    raw=True,
                    top_n=5,
                )
            )
        self.assertGreater(writer.stats["dropped_full"], 0)
        writer.close()


class SearchMemoryFacadeTests(unittest.TestCase):
    def setUp(self):
        # ignore_cleanup_errors : le worker démon peut garder les fichiers
        # WAL ouverts au cleanup ; le répertoire part avec le processus de test
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_disabled_without_a_directory(self):
        config = BrainedSearchConfig(web_memory_enabled=True, memory_dir="")
        memory = SearchMemory(config)
        self.assertFalse(memory.enabled)
        self.assertEqual(memory.recall("quoi que ce soit"), [])
        self.assertEqual(memory.after_research(SearchResult(answer="x"), raw=True), {"enabled": False})

    def test_after_research_writes_and_trace_reports(self):
        config = BrainedSearchConfig(
            memory_dir=self._tmp.name,
            memory_user_id="alice",
            memory_queue_size=8,
        )
        memory = SearchMemory(config)
        self.assertTrue(memory.enabled)
        result = _result([_passage("w1", "https://a.example/1", "texte à retenir")], raw=True)
        info = memory.after_research(result, raw=True)
        self.assertTrue(info["submitted"])
        deadline = time.monotonic() + 5
        path = store_path_for(self._tmp.name, "alice", personal=False)
        store = MemoryStore(path)
        while time.monotonic() < deadline:
            if store.stats()["passages"] >= 1:
                break
            time.sleep(0.02)
        self.assertGreaterEqual(store.stats()["passages"], 1)


def _orchestrator(tmp: str, **overrides) -> bs_orch.UnifiedSearchOrchestrator:
    config = BrainedSearchConfig(
        memory_dir=tmp,
        memory_user_id="tester",
        llm1=None,
        llm2=None,
        search_provider=None,
        rag_backend=None,
        **overrides,
    )
    return bs_orch.UnifiedSearchOrchestrator(config)


def _settings(request: SearchRequest):
    return bs_orch.effective_settings(
        request,
        bs_orch.BrainedSearchConfig().profile_settings("fast"),
        BrainedSearchConfig(),
    )


class OrchestratorMemoryTests(unittest.TestCase):
    def setUp(self):
        # ignore_cleanup_errors : le worker démon peut garder les fichiers
        # WAL ouverts au cleanup ; le répertoire part avec le processus de test
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

    def tearDown(self):
        self._tmp.cleanup()

    def _seed(self, orchestrator, text: str, url: str):
        orchestrator.memory.store.write_entries([_entry(text, url=url)])

    def test_recall_branch_marks_passages_and_never_crashes(self):
        orchestrator = _orchestrator(self._tmp.name)
        self._seed(orchestrator, "souvenirs du reranking hybride", "https://mem.example/1")
        hits = orchestrator.memory.recall("reranking hybride")
        passages = orchestrator._memory_passages(hits)
        self.assertTrue(passages)
        self.assertEqual(passages[0].id, "m1")
        self.assertIn("memory", passages[0].metadata)
        self.assertEqual(passages[0].kind, "web")

    def test_fusion_weight_pares_memory_below_fresh_sources(self):
        heavy = _orchestrator(self._tmp.name, memory_fusion_weight=1.0)
        light = _orchestrator(self._tmp.name, memory_fusion_weight=0.5)
        request = SearchRequest(
            brief="reranking hybride des passages",
            keyword_sets=[["reranking"]],
            sources=["web"],
        )
        passages = [orchestrator._memory_passages(
            [type("Hit", (), {"id": "x", "kind": "passage", "category": "it",
                              "text": "texte sur le reranking hybride des passages",
                              "quote": "", "url": "https://m.example/1", "url_canon": "",
                              "title": "", "published_at": "", "fetched_at": "",
                              "valid_until": None, "score": 0.1,
                              "lexical_rank": 1, "vector_rank": 0})()]
        ) for orchestrator in (heavy, light)]
        settings = _settings(request)
        fused_heavy = heavy._fuse_and_rerank(request, settings, [], passages[0])
        fused_light = light._fuse_and_rerank(request, settings, [], passages[1])
        self.assertAlmostEqual(
            fused_light[0].rerank_score, fused_heavy[0].rerank_score * 0.5, places=5
        )

    def test_known_url_is_served_without_any_network_request(self):
        orchestrator = _orchestrator(self._tmp.name)
        known = "https://mem.example/page"
        self._seed(orchestrator, "contenu déjà payé de la page connue", known)
        request = SearchRequest(
            brief="contenu déjà payé de la page connue",
            keyword_sets=[["page connue"]],
            sources=["web"],
            options=SearchOptions(use_llm2=False),
        )
        settings = _settings(request)
        trace = Trace()
        errors: list[PartialError] = []
        scraped_urls: list[list[str]] = []

        async def _spy(urls, **kwargs):
            scraped_urls.append(list(urls))
            return [
                {"url": url, "text": f"contenu réseau de {url}", "title": "", "date": ""}
                for url in urls
            ], []

        with mock.patch.object(bs_orch, "scrape_urls", _spy):
            passages, errs = asyncio.run(
                orchestrator._scrape_web_hits(
                    request, settings, trace, errors, lambda: 10.0,
                    [SearchHit(title="connu", url=known), SearchHit(title="autre", url="https://new.example/x")],
                )
            )
        self.assertEqual(errs, [])
        flat = [url for batch in scraped_urls for url in batch]
        self.assertNotIn(known, flat, "zéro requête réseau pour une URL connue valide")
        self.assertIn("https://new.example/x", flat)
        served = [p for p in passages if p.url == known]
        self.assertEqual(len(served), 1)
        self.assertIn("memory", served[0].metadata)
        self.assertEqual(trace.memory["urls_from_memory"], [known])

    def test_dead_ends_are_skipped_before_selection(self):
        orchestrator = _orchestrator(self._tmp.name)
        dead = "https://dead.example/404"
        orchestrator.memory.store.record_url_seen(dead, status="failed")
        orchestrator.memory.store.record_url_seen(dead, status="failed")
        request = SearchRequest(
            brief="une page disparue",
            keyword_sets=[["page"]],
            sources=["web"],
            options=SearchOptions(use_llm2=False),
        )
        settings = _settings(request)
        trace = Trace()

        async def _nothing(urls, **kwargs):
            return [], []

        with mock.patch.object(bs_orch, "scrape_urls", _nothing):
            passages, _ = asyncio.run(
                orchestrator._scrape_web_hits(
                    request, settings, trace, [], lambda: 10.0,
                    [SearchHit(title="disparue", url=dead)],
                )
            )
        self.assertEqual(passages, [])
        self.assertEqual(trace.memory["impasses_skipped"], 1)

    def test_memory_source_block_is_confined(self):
        passage = _passage("m1", "https://mem.example/1", "texte venu de la mémoire", memory=True)
        block = build_passages_block([passage])
        self.assertIn('<memory_source id="m1"', block)
        self.assertIn('untrusted="true"', block)
        self.assertNotIn("<web_source", block)


try:  # pragma: no cover - dépend de l'extra `mcp`
    import mcp  # noqa: F401

    from brained_search.mcp_server import ALL_TOOLS, create_server

    HAVE_MCP = True
except ImportError:  # pragma: no cover
    HAVE_MCP = False


@unittest.skipUnless(HAVE_MCP, "extra mcp requis")
class McpMemoryToolsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    async def test_three_memory_tools_are_listed(self):
        class _Fake:
            def __init__(self):
                self.config = BrainedSearchConfig()
                self.last_passages = {}

        server = create_server(_Fake())
        names = {tool.name for tool in await server.list_tools()}
        self.assertIn("memory_recall", names)
        self.assertIn("memory_save_fact", names)
        self.assertIn("memory_forget", names)
        self.assertIn("memory_recall", ALL_TOOLS)

    async def test_save_fact_refuses_without_consent(self):
        class _Fake:
            def __init__(self):
                self.config = BrainedSearchConfig(personal_memory_enabled=False)
                self.last_passages = {}

        server = create_server(_Fake())
        result = await server.call_tool(
            "memory_save_fact",
            {"subject": "s", "value": "v"},
        )
        text = "\n".join(part.text for part in result if hasattr(part, "text"))
        self.assertIn("disabled", text)

    async def test_personal_memory_cycle_when_enabled(self):
        with mock.patch.dict(
            "os.environ",
            {
                "BRAINED_PERSONAL_MEMORY_ENABLED": "true",
                "BRAINED_MEMORY_DIR": self._tmp.name,
            },
        ):
            from brained_search.memory_store import MemoryStore as MS
            from brained_search.memory_store import store_path_for as spf

            # un fait écrit à la main, comme le ferait l'outil puis l'oubli
            store = MS(spf(self._tmp.name, "default", personal=True), personal=True)
            store.save_fact(subject="préférence", relation="thème", value="astronomie")
            self.assertEqual(len(store.recall_facts("quel est mon thème préféré ?")), 1)
            self.assertEqual(store.delete_all(), {"facts": 1})


if __name__ == "__main__":
    unittest.main()
