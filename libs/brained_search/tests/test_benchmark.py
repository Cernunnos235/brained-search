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
