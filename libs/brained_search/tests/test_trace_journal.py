"""Le journal des recherches : écrit par une vraie recherche, borné, sans contenu.

Ce que ces tests protègent :

- une recherche **réelle** (fournisseur factice, aucun réseau) écrit une ligne,
  même quand la synthèse échoue : sans cela, l'agent d'optimisation n'a aucune
  mesure à lire ;
- la ligne ne contient **aucun contenu** (ni brief, ni extrait, ni réponse) ;
- les compteurs de fournisseurs sont ceux de la recherche, pas ceux du processus ;
- le journal est borné : les plus anciennes lignes partent.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from unittest import mock

from brained_search import orchestrator as bs_orch
from brained_search import usage
from brained_search.config import BrainedSearchConfig
from brained_search.models import SearchOptions, SearchRequest
from brained_search.providers.base import SearchHit, SearchProvider
from brained_search.trace_journal import TraceJournal


class _CountingProvider(SearchProvider):
    """Fournisseur factice : deux URL, un appel compté par recherche."""

    name = "searxng"

    async def search(self, *_args, **_kwargs):
        return [
            SearchHit(
                title="Décohérence quantique",
                url="https://web.example/decoherence",
                snippet="Un extrait de page qui ne doit pas finir dans le journal.",
                engine="searxng",
            ),
            SearchHit(
                title="Quantic",
                url="https://web.example/quantic",
                snippet="Autre extrait de page.",
                engine="searxng",
            ),
        ]


def _request(**options) -> SearchRequest:
    return SearchRequest(
        brief="Brief de test suffisamment long pour la validation.",
        keyword_sets=[["decoherence"]],
        sources=["web"],
        profile="balanced",
        options=SearchOptions(
            lang=["en"],
            use_llm2=False,
            use_cache=False,
            use_jina_fallback=False,
            deadline_s=20,
            **options,
        ),
    )


@contextlib.contextmanager
def _offline(orchestrator):
    """Aucun fournisseur payant ou gratuit ne part sur le réseau."""
    with mock.patch.object(
        orchestrator, "langsearch_provider", return_value=None
    ), mock.patch.object(
        orchestrator, "anysearch_provider", return_value=None
    ), mock.patch.object(
        orchestrator, "api_providers", return_value={}
    ), mock.patch.object(
        orchestrator, "paid_allowed", return_value=False
    ):
        yield


def _orchestrator(path: Path, *, llm1=None) -> bs_orch.UnifiedSearchOrchestrator:
    config = BrainedSearchConfig(
        search_provider=_CountingProvider(),
        llm1=llm1,
        llm2=None,
        rag_backend=None,
        langsearch_enabled=False,
        trace_journal_path=str(path),
        config_fingerprint="empreinte-de-test",
    )
    return bs_orch.UnifiedSearchOrchestrator(config)


def test_a_raw_search_writes_one_journal_line(tmp_path):
    path = tmp_path / "traces.jsonl"
    orchestrator = _orchestrator(path)
    usage.reset()

    with _offline(orchestrator), mock.patch.object(
        bs_orch,
        "scrape_urls",
        new=mock.AsyncMock(return_value=([], [])),
    ):
        result = asyncio.run(orchestrator.research_raw(_request()))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["profile"] == "balanced"
    assert record["config"] == "empreinte-de-test"
    assert record["search_id"] == result.search_id
    assert record["counts"]["queries"] >= 1
    assert record["provider_calls"]["searxng"]["calls"] >= 1
    assert record["claims"]["total"] == 0

    # aucun contenu : ni brief, ni extrait, ni réponse
    text = lines[0]
    assert "Brief de test" not in text
    assert "extrait de page" not in text


def test_a_synthesised_search_records_both_passes(tmp_path):
    path = tmp_path / "traces.jsonl"
    payload = json.dumps(
        {
            "answer": "Réponse de test.",
            "claims": [
                {
                    "text": "Une affirmation.",
                    "type": "fact",
                    "confidence": "high",
                    "evidence": ["w1"],
                }
            ],
            "contradictions": [],
            "missing": [],
            "sufficient": True,
            "next_sets": [],
        }
    )
    orchestrator = _orchestrator(path, llm1=lambda _prompt: payload)
    usage.reset()

    with _offline(orchestrator), mock.patch.object(
        bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
    ):
        asyncio.run(orchestrator.research(_request()))

    records = TraceJournal(path).records()
    assert records, "une recherche synthétisée doit laisser une ligne"
    record = records[0]
    assert "first_pass" in record
    assert record["claims"]["total"] >= 1
    assert "answer" not in record, "la réponse n'est jamais journalisée"


def test_the_journal_is_bounded(tmp_path):
    path = tmp_path / "traces.jsonl"
    journal = TraceJournal(path, max_records=3)

    for index in range(10):
        journal.append({"profile": "balanced", "search_id": str(index)})

    records = journal.records()
    assert [item["search_id"] for item in records] == ["9", "8", "7"]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
    assert journal.summary()["records"] == 3


def test_a_corrupted_line_is_ignored(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text('{"profile": "balanced"}\n{ pas du json\n', encoding="utf-8")

    records = TraceJournal(path).records()
    assert records == [{"profile": "balanced"}]


def test_build_record_records_only_safe_memory_metrics(tmp_path):
    """La mémoire n'entre au journal que par compteurs : jamais d'URL ni de texte."""
    from brained_search.trace_journal import build_record

    class _Result:
        search_id = "abc"
        request = {}
        trace = type("_Trace", (), {})()
        trace.memory = {
            "enabled": True,
            "recall_ms": 42.0,
            "hits": 3,
            "urls_from_memory": [
                "https://web.example/souvenir-a",
                "https://web.example/souvenir-b",
            ],
            "impasses_skipped": 1,
            "wrote": {
                "enabled": True,
                "submitted": True,
                "entries": 2,
                "urls_ok": 2,
                "urls_failed": 0,
                "origin": "https://web.example/origin-secrete",
            },
        }

    record = build_record(_Result(), profile="balanced")

    memory = record["memory"]
    assert memory["enabled"] is True
    assert memory["recall_ms"] == 42.0
    assert memory["hits"] == 3
    # la liste d'URL devient un compteur, et le texte d'origine disparaît
    assert memory["urls_from_memory"] == 2
    assert memory["impasses_skipped"] == 1
    assert memory["wrote"] == {
        "enabled": True,
        "submitted": True,
        "entries": 2,
        "urls_ok": 2,
        "urls_failed": 0,
    }
    serialized = json.dumps(record)
    assert "web.example/souvenir" not in serialized
    assert "origin-secrete" not in serialized


def test_summary_aggregates_memory_with_legacy_records(tmp_path):
    """Le résumé agglomère la mémoire et ignore les anciennes lignes sans champ."""
    path = tmp_path / "traces.jsonl"
    journal = TraceJournal(path)
    journal.append(
        {
            "search_id": "a",
            "profile": "balanced",
            "memory": {"enabled": True, "recall_ms": 10.0, "urls_from_memory": 2},
        }
    )
    journal.append(
        {
            "search_id": "b",
            "profile": "balanced",
            "memory": {"enabled": True, "recall_ms": 20.0, "urls_from_memory": 1},
        }
    )
    journal.append(
        {
            "search_id": "c",
            "profile": "balanced",
            "memory": {"enabled": True, "recall_ms": 30.0, "urls_from_memory": 0},
        }
    )
    # ligne « héritée » sans champ memory : ignorée, pas comptée comme zéro
    journal.append({"search_id": "d", "profile": "balanced"})

    summary = journal.summary()

    assert summary["memory"]["with_memory"] == 3
    assert summary["memory"]["recall_ms_median"] == 20.0
    assert summary["memory"]["urls_from_memory_total"] == 3


def test_summary_without_any_memory_records(tmp_path):
    """Pas de données mémoire : médiane à None, jamais un zéro fabriqué."""
    path = tmp_path / "traces.jsonl"
    journal = TraceJournal(path)
    journal.append({"search_id": "legacy", "profile": "balanced"})

    summary = journal.summary()

    assert summary["memory"]["with_memory"] == 0
    assert summary["memory"]["recall_ms_median"] is None
    assert summary["memory"]["urls_from_memory_total"] == 0
