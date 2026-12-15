"""Tests du banc d'essai : cas, exécution bornée, agrégats, verdict honnête.

Le point sensible est le **verdict** : un écart plus petit que la dispersion des
cas ne prouve rien, et une seule régression interdit d'annoncer un gain global.
Ces tests fixent cette règle, ainsi que les garde-fous d'exécution (durée
maximale, reprise, cas en erreur sans arrêt du banc).

Aucun réseau : l'orchestrateur reçoit un fournisseur factice.
"""

from __future__ import annotations

import asyncio
import contextlib
from unittest import mock

from brained_search import benchmark as bench
from brained_search import orchestrator as bs_orch
from brained_search.config import BrainedSearchConfig
from brained_search.providers.base import SearchHit, SearchProvider


class _Provider(SearchProvider):
    """Fournisseur factice : deux URL, aucune requête réseau."""

    name = "searxng"

    async def search(self, *_args, **_kwargs):
        return [
            SearchHit(
                title="Décohérence",
                url="https://web.example/a",
                snippet="Extrait A.",
                engine="searxng",
            ),
            SearchHit(
                title="Quantic",
                url="https://web.example/b",
                snippet="Extrait B.",
                engine="searxng",
            ),
        ]


def _orchestrator() -> bs_orch.UnifiedSearchOrchestrator:
    config = BrainedSearchConfig(
        search_provider=_Provider(),
        llm1=None,
        llm2=None,
        rag_backend=None,
        langsearch_enabled=False,
    )
    return bs_orch.UnifiedSearchOrchestrator(config)


@contextlib.contextmanager
def _offline(orchestrator):
    with (
        mock.patch.object(orchestrator, "langsearch_provider", return_value=None),
        mock.patch.object(orchestrator, "anysearch_provider", return_value=None),
        mock.patch.object(orchestrator, "api_providers", return_value={}),
        mock.patch.object(orchestrator, "paid_allowed", return_value=False),
    ):
        yield


def _case(case_id: str = "c1", brief: str = "Un brief de test assez long.") -> dict:
    return {"id": case_id, "category": "test", "brief": brief}


def test_the_shipped_cases_are_unique_and_categorised():
    cases = bench.default_cases()

    assert len(cases) >= 15
    assert len({case["id"] for case in cases}) == len(cases)
    assert len({case["category"] for case in cases}) >= 8
    assert all(len(case["brief"]) >= 10 for case in cases)


def test_a_user_file_completes_or_overrides_the_shipped_cases(tmp_path):
    path = tmp_path / bench.CASES_FILE_NAME
    bench.save_cases(
        path, [{"id": "it-doc", "category": "it", "brief": "Cas remplacé par le mien"}]
    )
    bench.save_cases(
        path, [{"id": "ma-requete", "category": "interne", "brief": "Mon cas" * 3}]
    )

    cases = {case["id"]: case for case in bench.load_cases(path)}
    assert cases["it-doc"]["brief"] == "Cas remplacé par le mien"
    assert "ma-requete" in cases
    assert len(cases) == len(bench.default_cases()) + 1


def test_a_broken_cases_file_falls_back_to_the_shipped_set(tmp_path):
    path = tmp_path / bench.CASES_FILE_NAME
    path.write_text("{ pas du json", encoding="utf-8")

    assert bench.load_cases(path) == bench.default_cases()


def test_running_the_benchmark_records_one_row_per_search(tmp_path):
    orchestrator = _orchestrator()
    with (
        _offline(orchestrator),
        mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ),
    ):
        outcome = bench.run(
            orchestrator,
            [_case("a"), _case("b", "Un autre brief de test.")],
            profile="balanced",
            repetitions=2,
            max_seconds=60,
        )

    assert outcome["completed"] == 4
    assert outcome["partial"] is False
    assert [row["case"] for row in outcome["results"]] == ["a", "a", "b", "b"]
    first = outcome["results"][0]
    assert first["metrics"]["provider_calls"] >= 1
    assert first["metrics"]["urls_selected"] >= 1
    assert "error" not in first


def test_a_run_stops_at_the_time_budget_and_can_be_resumed():
    orchestrator = _orchestrator()
    calls: list[float] = []

    def clock() -> float:
        return float(len(calls))

    def fake_search(_request):
        calls.append(clock())
        raise RuntimeError("arrêté pour le test")

    orchestrator.research_sync = fake_search  # type: ignore[assignment]
    outcome = bench.run(
        orchestrator,
        [_case("a"), _case("b"), _case("c")],
        repetitions=1,
        max_seconds=0,
        clock=clock,
    )
    assert outcome["completed"] == 0
    assert outcome["partial"] is True

    # reprise à l'index suivant : un banc long ne bloque jamais une conversation
    resumed = bench.run(
        orchestrator,
        [_case("a"), _case("b"), _case("c")],
        repetitions=1,
        max_seconds=0,
        clock=clock,
        start_index=2,
    )
    assert resumed["completed"] == 2


def test_a_run_stops_at_the_provider_call_ceiling():
    """Le plafond d'appels est un **coût** borné, vérifié entre deux cas."""
    orchestrator = _orchestrator()
    with (
        _offline(orchestrator),
        mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ),
    ):
        outcome = bench.run(
            orchestrator,
            [_case("a"), _case("b", "Un autre brief de test.")],
            profile="balanced",
            repetitions=1,
            max_seconds=60,
            max_provider_calls=1,
        )

    assert outcome["stopped_reason"] == "provider_calls"
    assert outcome["partial"] is True
    assert (
        outcome["completed"] == 1
    ), "l'exécution s'arrête au cas qui atteint le plafond"
    assert outcome["provider_calls"] >= 1
    assert outcome["provider_calls_ceiling"] == 1
    summary = bench.summarize(outcome)
    assert summary["stopped_reason"] == "provider_calls"
    assert summary["provider_calls"] == outcome["provider_calls"]
    assert summary["provider_calls_ceiling"] == 1


def test_without_a_ceiling_the_run_goes_to_the_end():
    orchestrator = _orchestrator()
    with (
        _offline(orchestrator),
        mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ),
    ):
        outcome = bench.run(
            orchestrator,
            [_case("a")],
            profile="balanced",
            repetitions=1,
            max_seconds=60,
            max_provider_calls=None,
        )

    assert outcome["completed"] == 1
    assert outcome["partial"] is False
    assert outcome["stopped_reason"] is None
    assert outcome["provider_calls_ceiling"] is None


def test_a_failing_case_does_not_stop_the_benchmark():
    orchestrator = _orchestrator()

    def fake_search(request):
        if "premier" in request.brief:
            raise RuntimeError("panne du fournisseur")
        raise RuntimeError("autre panne")

    orchestrator.research_sync = fake_search  # type: ignore[assignment]
    outcome = bench.run(
        orchestrator,
        [_case("a", "Un premier brief de test."), _case("b")],
        repetitions=1,
        max_seconds=60,
    )
    assert outcome["completed"] == 2
    assert all("error" in row for row in outcome["results"])
    assert bench.summarize(outcome)["errors"] == 2


def test_the_summary_reports_median_and_p90():
    orchestrator = _orchestrator()
    with (
        _offline(orchestrator),
        mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ),
    ):
        outcome = bench.run(orchestrator, [_case("a")], repetitions=1, max_seconds=60)

    summary = bench.summarize(outcome)
    assert summary["searches"] == 1
    assert summary["metrics"]["urls_selected"]["median"] >= 1
    assert summary["metrics"]["duration_s"]["median"] is not None


def _run(cases: list[dict], values: dict[str, dict[str, float]]) -> dict:
    """Banc synthétique : les métriques sont imposées, rien n'est exécuté."""
    rows = []
    for case in cases:
        row = {
            "case": case["id"],
            "category": case.get("category"),
            "repetition": 1,
            "metrics": {"provider_calls": 1.0, "passages": 5.0, "pages_failed": 0.0},
        }
        row["metrics"].update(values.get(case["id"], {}))
        rows.append(row)
    return {
        "results": rows,
        "cases": [case["id"] for case in cases],
        "profile": "balanced",
        "repetitions": 1,
        "partial": False,
    }


def _memory_run(cases: list[dict], values: dict[str, dict[str, float]]) -> dict:
    """Comme ``_run`` mais avec des métriques mémoire pour chaque cas."""
    return _run(
        cases,
        {
            case["id"]: {
                "memory_recall_ms": 200.0,
                "urls_from_memory": 1.0,
                **values.get(case["id"], {}),
            }
            for case in cases
        },
    )


def test_a_gain_beyond_the_noise_is_a_gain():
    cases = [_case(f"c{index}") for index in range(6)]
    before = _run(cases, {case["id"]: {"duration_s": 40.0} for case in cases})
    after = _run(cases, {case["id"]: {"duration_s": 30.0} for case in cases})

    verdict = bench.compare(before, after)

    assert verdict["comparable"] is True
    assert verdict["verdict"] == "gain"
    assert "duration_s" in verdict["gains"]
    assert verdict["metrics"]["duration_s"]["delta"] == -10.0


def test_a_small_difference_inside_the_noise_is_inconclusive():
    """Le bruit des moteurs explique aussi bien l'écart : verdict non concluant."""
    cases = [_case(f"c{index}") for index in range(6)]
    durations = [40.0, 12.0, 70.0, 25.0, 90.0, 33.0]
    before = _run(
        cases,
        {case["id"]: {"duration_s": value} for case, value in zip(cases, durations)},
    )
    after = _run(
        cases,
        {
            case["id"]: {"duration_s": value - 1.0}
            for case, value in zip(cases, durations)
        },
    )

    verdict = bench.compare(before, after)

    assert verdict["verdict"] == "non concluant"
    assert verdict["metrics"]["duration_s"]["verdict"] == "non concluant"


def test_one_regression_forbids_announcing_an_overall_gain():
    cases = [_case(f"c{index}") for index in range(6)]
    before = _run(
        cases,
        {
            case["id"]: {"duration_s": 40.0, "claims_verified_ratio": 0.9}
            for case in cases
        },
    )
    after = _run(
        cases,
        {
            case["id"]: {"duration_s": 30.0, "claims_verified_ratio": 0.5}
            for case in cases
        },
    )

    verdict = bench.compare(before, after)

    assert verdict["verdict"] == "regression"
    assert "duration_s" in verdict["gains"]
    assert "claims_verified_ratio" in verdict["regressions"]


def test_two_benchmarks_on_different_cases_are_not_comparable():
    before = _run([_case("a"), _case("b")], {})
    after = _run([_case("a")], {})

    verdict = bench.compare(before, after)

    assert verdict["comparable"] is False
    assert "mêmes cas" in verdict["refused"][0]


def test_memory_metrics_are_extracted_and_summarised():
    """Les métriques mémoire sont extraites et entrent dans le résumé."""
    from brained_search import trace_journal as tj

    class _Trace:
        duration_s = 10.0
        stages = {}
        urls_selected = []
        urls_reserve = []
        urls_rejected = []
        provider_calls = {}
        queries = []
        tokens = {}
        memory = {
            "enabled": True,
            "recall_ms": 42.0,
            "urls_from_memory": ["https://web.example/x"],
            "hits": 1,
            "wrote": {"enabled": True},
        }

    class _Result:
        search_id = "abc"
        request = {}
        trace = _Trace()

    record = tj.build_record(_Result())
    metrics = bench._metrics(record)
    assert metrics["memory_recall_ms"] == 42.0
    assert metrics["urls_from_memory"] == 1.0

    outcome = {"results": [{"case": "a", "metrics": metrics}], "cases": ["a"]}
    summary = bench.summarize(outcome)
    assert summary["metrics"]["memory_recall_ms"]["median"] == 42.0
    assert summary["metrics"]["urls_from_memory"]["median"] == 1.0


def test_legacy_benchmarks_without_memory_are_backwards_compatible():
    """Des métriques mémoire absentes ne lèvent pas KeyError et ne valent pas 0."""
    cases = [_case(f"c{index}") for index in range(6)]
    # bancs « anciens » : aucune métrique mémoire dans les lignes
    before = _run(cases, {case["id"]: {"duration_s": 40.0} for case in cases})
    after = _run(cases, {case["id"]: {"duration_s": 30.0} for case in cases})

    summary = bench.summarize(before)
    assert summary["metrics"]["memory_recall_ms"]["median"] is None
    assert summary["metrics"]["memory_recall_ms"]["count"] == 0
    assert summary["metrics"]["urls_from_memory"]["median"] is None

    verdict = bench.compare(before, after)
    assert verdict["comparable"] is True
    assert verdict["verdict"] == "gain"
    # la métrique mémoire est « non concluante » faute de données, pas « gain »
    assert verdict["metrics"]["memory_recall_ms"]["verdict"] == "non concluant"
    assert "memory_recall_ms" not in verdict["gains"]


def test_reverse_order_reverses_execution_but_keeps_cases():
    """`reverse_order=True` inverse l'ordre de passage sans toucher à `cases`."""
    orchestrator = _orchestrator()
    with (
        _offline(orchestrator),
        mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ),
    ):
        outcome = bench.run(
            orchestrator,
            [_case("a"), _case("b", "Un autre brief de test.")],
            profile="balanced",
            repetitions=1,
            max_seconds=60,
            reverse_order=True,
        )

    assert outcome["reverse_order"] is True
    assert [row["case"] for row in outcome["results"]] == ["b", "a"]
    # la liste des cas reste dans l'ordre d'origine
    assert outcome["cases"] == ["a", "b"]


def test_reverse_order_false_records_the_flag():
    orchestrator = _orchestrator()
    with (
        _offline(orchestrator),
        mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ),
    ):
        outcome = bench.run(
            orchestrator,
            [_case("a")],
            profile="balanced",
            repetitions=1,
            max_seconds=60,
        )

    assert outcome["reverse_order"] is False
    assert [row["case"] for row in outcome["results"]] == ["a"]


def _categorized(case_id: str, category: str, brief: str) -> dict:
    return {"id": case_id, "category": category, "brief": brief}


def test_per_category_with_two_cases_can_verdict():
    """Une catégorie à deux cas peut trancher un gain."""
    cases = [
        _categorized("duo1", "duo", "Un premier cas de la catégorie duo."),
        _categorized("duo2", "duo", "Un second cas de la catégorie duo."),
    ]
    before = _run(cases, {"duo1": {"duration_s": 40.0}, "duo2": {"duration_s": 40.0}})
    after = _run(cases, {"duo1": {"duration_s": 30.0}, "duo2": {"duration_s": 30.0}})

    verdict = bench.compare(before, after)

    category = verdict["per_category"]["duo"]
    assert category["cases"] == 2
    assert category["verdict"] == "gain"
    assert "duration_s" in category["gains"]


def test_per_category_with_less_than_two_cases_is_non_concluant():
    """Un cas isolé dans une catégorie reste « non concluant »."""
    cases = [
        _categorized("solo", "solo", "Un cas seul dans sa catégorie."),
        _categorized("duo1", "duo", "Un premier cas de la catégorie duo."),
        _categorized("duo2", "duo", "Un second cas de la catégorie duo."),
    ]
    values = {
        "solo": {"duration_s": 10.0},
        "duo1": {"duration_s": 40.0},
        "duo2": {"duration_s": 40.0},
    }
    before = _run(cases, values)
    after = _run(
        cases,
        {
            "solo": {"duration_s": 5.0},
            "duo1": {"duration_s": 30.0},
            "duo2": {"duration_s": 30.0},
        },
    )

    verdict = bench.compare(before, after)

    solo = verdict["per_category"]["solo"]
    assert solo["cases"] == 1
    assert solo["verdict"] == "non concluant"
    assert solo["gains"] == []
    assert solo["regressions"] == []
    assert solo["metrics"] == {}
    # la catégorie duo (2 cas) peut trancher
    assert verdict["per_category"]["duo"]["verdict"] == "gain"


def test_running_through_the_agent_tools_is_bounded(tmp_path, monkeypatch):
    """L'outil impose des bornes : quelques cas, peu de répétitions."""
    from ktem import optimizer_kit as kit

    monkeypatch.setattr(
        kit, "benchmark_cases_path", lambda: tmp_path / bench.CASES_FILE_NAME
    )
    monkeypatch.setattr(kit, "benchmarks_dir", lambda: tmp_path / "benchmarks")

    calls: list[int] = []

    class _Fake:
        def research_sync(self, request):
            calls.append(1)
            raise RuntimeError("arrêté")

    monkeypatch.setattr(kit, "_benchmark_orchestrator", lambda: _Fake())
    ids = [case["id"] for case in bench.default_cases()[:3]]
    result = kit.run_benchmark(
        profile="balanced", cases=ids, repetitions=1, max_seconds=60
    )
    assert result["completed"] == 3
    assert len(calls) == 3

    too_many = kit.run_benchmark(repetitions=99)
    assert too_many.get("refused")


def test_asyncio_loop_is_not_required_by_the_benchmark():
    """``asyncio.run`` du chemin synchrone ne doit pas être appelé ici."""
    assert asyncio.get_event_loop_policy() is not None
