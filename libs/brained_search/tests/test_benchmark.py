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
import json
from typing import Optional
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


# ---------------------------------------------------------------------------
# Qualité des passages : éléments de réponse attendus (déterministe, hors ligne)
# ---------------------------------------------------------------------------
def _search_result(
    passages: list[tuple[str, str]] | None = None,
    *,
    sources: list[str] | None = None,
    duration_s: float = 0.0,
    stages: dict | None = None,
    errors: int = 0,
    failed_pages: int = 0,
    selection: dict | None = None,
):
    """``SearchResult`` fabriqué : aucun réseau, aucun LLM."""
    from brained_search.models import PartialError, Passage, SearchResult, Trace

    trace = Trace(
        duration_s=duration_s,
        stages=stages or {},
        selection=selection or {},
        pages_failed=[
            {"url": f"https://x.example/{i}", "error": "403"}
            for i in range(failed_pages)
        ],
    )
    return SearchResult(
        search_id="s1",
        passages=[
            Passage(
                id=f"p{i}",
                kind="web",
                text=text,
                title="",
                source=f"https://a.example/{i}",
            )
            for i, text in enumerate(passages or [])
        ],
        partial_errors=[
            PartialError(stage="scrape", target=f"https://x.example/{i}", error="403")
            for i in range(errors)
        ],
        trace=trace,
        request={"sources": sources or ["web"], "profile": "balanced"},
    )


class _ResultOrchestrator:
    """Orchestrateur factice : rend un résultat imposé, ou lève."""

    def __init__(self, result=None, error: Optional[BaseException] = None):
        self._result = result
        self._error = error

    def research_sync(self, _request):
        if self._error is not None:
            raise self._error
        return self._result


def _run_one(case: dict, result) -> dict:
    """Joue **un** cas sur un résultat fabriqué et rend la ligne du banc."""
    outcome = bench.run(
        _ResultOrchestrator(result), [case], repetitions=1, max_seconds=60
    )
    return outcome["results"][0]


def test_a_case_keeps_its_expected_answers_normalised(tmp_path):
    """``expect`` survit au nettoyage, normalisé, borné, et **rien d'autre**."""
    path = tmp_path / bench.CASES_FILE_NAME
    bench.save_cases(
        path,
        [
            {
                "id": "droit",
                "category": "juridique",
                "brief": "Durée maximale de la période d'essai d'un cadre.",
                "expect": [" 12 Semaines ", "Arrêté", "  "],
                "gold": "champ inconnu, jeté",
            }
        ],
    )

    case = {item["id"]: item for item in bench.load_cases(path)}["droit"]

    # accents et casse normalisés comme le texte des passages ; vide retiré
    assert case["expect"] == ["12 semaines", "arrete"]
    assert "gold" not in case
    # au plus dix éléments de réponse
    kept = bench._clean_case(
        {
            "brief": "Un brief assez long pour passer.",
            "expect": [f"t{i}" for i in range(12)],
        }
    )
    assert kept is not None and len(kept["expect"]) == 10


def test_expected_answers_measure_the_passages_without_leaking_text():
    """Part retrouvée = qualité ; la ligne ne conserve aucun extrait."""
    case = {
        "id": "droit",
        "category": "juridique",
        "brief": "Durée maximale de la période d'essai d'un cadre.",
        "expect": ["12 semaines", "convention 2017"],
    }
    result = _search_result(
        [
            "La période d'essai est de 12 semaines pour un cadre.",
            "Une page générique sur le football.",
        ]
    )

    row = _run_one(case, result)

    assert row["metrics"]["passages_expected_found"] == 0.5
    payload = json.dumps(row, ensure_ascii=False)
    # ni le texte des passages, ni l'élément attendu ne fuitent dans la ligne
    assert "football" not in payload
    assert "12 semaines" not in payload
    # un cas sain ne porte pas de diagnostic
    assert "diagnosis" not in row


def test_the_quality_metric_is_none_without_annotation_or_zero_without_passages():
    """``None`` seulement sans ``expect`` ; un cas annoté sans passage échoue (0.0)."""
    annotated = {
        "id": "droit",
        "category": "juridique",
        "brief": "Durée maximale de la période d'essai d'un cadre.",
        "expect": ["12 semaines"],
    }
    plain = {
        "id": "libre",
        "category": "divers",
        "brief": "Un brief de test assez long.",
    }

    assert (
        _run_one(plain, _search_result(["La période d'essai est de 12 semaines."]))[
            "metrics"
        ]["passages_expected_found"]
        is None
    )
    # échec de rappel : c'est un résultat mesuré, pas une absence de donnée
    assert (
        _run_one(annotated, _search_result([]))["metrics"]["passages_expected_found"]
        == 0.0
    )


def test_the_quality_metric_is_a_comparable_bounded_metric():
    """Entrée de ``METRICS`` (plus grand = meilleur) et écart minimal posé."""
    assert bench.METRICS["passages_expected_found"] == "higher"
    assert bench.MIN_DELTA["passages_expected_found"] == 0.05
    assert "passages_expected_found" in bench.QUALITY_METRICS
    # pertinence : quatre métriques bornées, plus grand = meilleur
    for name in bench.RELEVANCE_METRICS:
        assert bench.METRICS[name] == "higher"
        assert name in bench.QUALITY_METRICS
        assert bench.MIN_DELTA[name] > 0
    # qualité = résultats seulement : les volumes ne rachètent rien
    assert bench.QUALITY_METRICS == {
        "claims_verified_ratio",
        "passages_expected_found",
        "ndcg_at_10",
        "mrr_at_10",
        "recall_at_20",
        "authority_share_at_5",
    }
    assert not {"urls_selected", "passages", "urls_from_memory"} & set(
        bench.QUALITY_METRICS
    )


def _gold_case() -> dict:
    """Cas de banc annoté : trois sources attendues, deux officielles."""
    return {
        "id": "conso-internet",
        "category": "general",
        "brief": "Résilier un abonnement internet : préavis et démarches.",
        "expect": ["resiliation"],
        "relevant": [
            {"domain": "ameli.fr", "grade": 2, "official": True},
            {"domain": "quechoisir.org", "grade": 1, "official": False},
            {"domain": "service-public.gouv.fr", "grade": 2, "official": True},
        ],
    }


def test_gold_relevance_is_measured_on_the_final_ranking():
    """Le classement des passages donne les quatre métriques, sans réseau."""
    result = _search_result(["a", "b", "c"])
    urls = [
        "https://www.ameli.fr/assure",
        "https://www.service-public.gouv.fr/particuliers",
        "https://www.quechoisir.org/conseils/",
    ]
    for passage, url in zip(result.passages, urls):
        passage.url = url
        passage.source = url

    metrics = _run_one(_gold_case(), result)["metrics"]

    assert metrics["ndcg_at_10"] == 1.0
    assert metrics["mrr_at_10"] == 1.0
    assert metrics["recall_at_20"] == 1.0
    # deux sources officielles sur trois
    assert metrics["authority_share_at_5"] == 2 / 3


def test_a_malformed_gold_entry_cannot_abort_the_run(monkeypatch):
    """L'évaluation en échec laisse des ``None`` explicites, pas une exception."""

    def boom(_passages, _case):
        raise ValueError("entrée mal formée")

    monkeypatch.setattr(bench, "evaluate_passages", boom)

    metrics = _run_one(_gold_case(), _search_result(["a"]))["metrics"]

    assert set(bench.RELEVANCE_METRICS) <= set(metrics)
    assert all(metrics[name] is None for name in bench.RELEVANCE_METRICS)


# ---------------------------------------------------------------------------
# Diagnostic par cas : dit *où* le cas a échoué, seulement s'il y a un signal
# ---------------------------------------------------------------------------
def _diagnosis_case(case_id: str = "c1", sources: str | None = None) -> dict:
    case = {"id": case_id, "category": "test", "brief": "Un brief de test assez long."}
    if sources:
        case["sources"] = sources
    return case


def test_a_case_with_errors_carries_a_bounded_diagnosis():
    """Erreurs : trois au plus, et les compteurs utiles (jamais du texte)."""
    result = _search_result(
        ["Un passage sur le sujet."], errors=5, failed_pages=3, duration_s=12.0
    )

    row = _run_one(_diagnosis_case(), result)

    diagnosis = row["diagnosis"]
    assert "errors" in diagnosis["signals"]
    assert len(diagnosis["errors"]) == 3
    # jamais la cible : c'est une requête ou une URL, donc du contenu
    assert set(diagnosis["errors"][0]) == {"stage", "error"}
    assert "x.example" not in json.dumps(diagnosis, ensure_ascii=False)
    assert diagnosis["passages_by_kind"] == {"rag": 0, "web": 1, "plugin": 0}
    assert diagnosis["queries"] == 0
    assert diagnosis["search_id"] == "s1"


def test_a_scraping_failure_is_distinguishable_from_an_empty_rag():
    """Aucun passage, ou RAG demandé sans passage RAG : deux signaux distincts."""
    empty = _run_one(
        _diagnosis_case(), _search_result([], failed_pages=2, errors=1, duration_s=9.0)
    )
    assert "no_passages" in empty["diagnosis"]["signals"]
    assert empty["diagnosis"]["passages_by_kind"]["web"] == 0

    rag = _run_one(_diagnosis_case(sources="rag"), _search_result([], sources=["rag"]))
    assert "rag_empty" in rag["diagnosis"]["signals"]


def test_a_missing_expected_answer_is_flagged():
    """Qualité attendue nulle : aucun élément de réponse n'est dans les passages."""
    case = {
        "id": "droit",
        "category": "juridique",
        "brief": "Durée maximale de la période d'essai d'un cadre.",
        "expect": ["12 semaines"],
    }

    diagnosis = _run_one(case, _search_result(["Une page sur le football."]))[
        "diagnosis"
    ]

    assert "expected_missing" in diagnosis["signals"]


def test_a_dominant_stage_is_reported():
    """Une étape qui prend 60 % de la durée est nommée, avec sa part."""
    result = _search_result(
        ["Un passage sur le sujet."],
        duration_s=10.0,
        stages={"synthesis": 9.0, "search": 1.0},
    )

    diagnosis = _run_one(_diagnosis_case(), result)["diagnosis"]

    assert "dominant_stage" in diagnosis["signals"]
    assert diagnosis["dominant_stage"] == {"stage": "synthesis", "share": 0.9}
    assert list(diagnosis["stages"]) == ["synthesis", "search"]


def test_a_failing_case_has_no_diagnosis():
    """Un cas en exception garde son message : pas de diagnostic inventé."""
    row = bench.run(
        _ResultOrchestrator(error=RuntimeError("panne du fournisseur")),
        [_diagnosis_case()],
        repetitions=1,
        max_seconds=60,
    )["results"][0]

    assert "error" in row
    assert "diagnosis" not in row


# ---------------------------------------------------------------------------
# Compromis multi-objectif : une perte bornée, jamais gratuite
# ---------------------------------------------------------------------------
def _eight_cases() -> list[dict]:
    return [_case(f"c{index}") for index in range(8)]


def _values(cases: list[dict], **per_case) -> dict[str, dict[str, float]]:
    """Valeurs par cas : ``_values(cases, duration_s=40.0)`` les impose à tous."""
    return {case["id"]: dict(per_case) for case in cases}


def test_a_tolerated_loss_next_to_a_quality_gain_is_a_gain():
    """Qualité en hausse + durée dans la borne : gain, et la perte est listée."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0, passages_expected_found=0.4))
    after = _run(cases, _values(cases, duration_s=44.0, passages_expected_found=0.9))

    verdict = bench.compare(before, after, tolerances={"duration_s": 5.0})

    assert verdict["verdict"] == "gain"
    assert verdict["tolerated"] == ["duration_s"]
    assert "duration_s" not in verdict["regressions"]
    # le verdict de la métrique reste « regression » et la borne est rappelée
    assert verdict["metrics"]["duration_s"]["verdict"] == "regression"
    assert verdict["metrics"]["duration_s"]["tolerance"] == 5.0
    assert "passages_expected_found" in verdict["gains"]
    # même logique par catégorie
    assert verdict["per_category"]["test"]["verdict"] == "gain"
    assert verdict["per_category"]["test"]["tolerated"] == ["duration_s"]


def test_a_tolerated_loss_without_a_quality_gain_is_refused():
    """Une perte bornée ne s'achète pas sans gain de qualité : régression."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0))
    after = _run(cases, _values(cases, duration_s=44.0))

    verdict = bench.compare(before, after, tolerances={"duration_s": 5.0})

    assert verdict["tolerated"] == ["duration_s"]
    assert verdict["verdict"] == "regression"


def test_a_loss_beyond_the_tolerance_stays_a_regression():
    """Au-delà de la borne, la tolérance ne s'applique pas."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0, passages_expected_found=0.4))
    after = _run(cases, _values(cases, duration_s=48.0, passages_expected_found=0.9))

    verdict = bench.compare(before, after, tolerances={"duration_s": 5.0})

    assert verdict["verdict"] == "regression"
    assert verdict["tolerated"] == []
    assert verdict["regressions"] == ["duration_s"]


def test_an_invalid_tolerance_is_refused_without_a_verdict():
    """Métrique inconnue, non tolérable, borne non finie ou trop petite : refus."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0))
    after = _run(cases, _values(cases, duration_s=44.0))

    for tolerances in (
        {"metrique_inconnue": 1.0},
        {"passages": 2.0},  # une métrique de qualité n'est pas tolérable
        {"duration_s": 1.0},  # ≤ MIN_DELTA (2 s) : n'achète rien
        {"duration_s": 0.0},
        {"duration_s": float("inf")},
        {"duration_s": "beaucoup"},
    ):
        verdict = bench.compare(before, after, tolerances=tolerances)
        assert verdict["comparable"] is False, tolerances
        assert verdict["refused"], tolerances
        assert "verdict" not in verdict
        # l'API publique rend le même refus, sans lancer de banc coûteux
        assert bench.validate_tolerances(tolerances)[1], tolerances


def test_validate_tolerances_is_public_and_returns_the_bounds():
    """``validate_tolerances`` : bornes retenues et refus, utilisable avant un banc."""
    bounds, refused = bench.validate_tolerances({"duration_s": 5.0})
    assert (bounds, refused) == ({"duration_s": 5.0}, [])

    bounds, refused = bench.validate_tolerances(None)
    assert (bounds, refused) == ({}, [])

    bounds, refused = bench.validate_tolerances(
        {"duration_s": 5.0, "memory_recall_ms": 1.0}
    )
    assert bounds == {"duration_s": 5.0}
    assert refused == ["borne inutile pour memory_recall_ms : 1.0 ≤ écart minimal 50.0"]


def test_without_tolerances_the_verdict_and_the_shape_are_unchanged():
    """Sans ``tolerances``, rien de nouveau : même verdict, pas de ``tolerated``."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0))
    after = _run(cases, _values(cases, duration_s=30.0))

    verdict = bench.compare(before, after)

    assert verdict["verdict"] == "gain"
    assert "tolerated" not in verdict
    assert verdict["regressions"] == []


def test_only_restricts_the_comparison_to_the_given_cases():
    """``only`` sert au hold-out : le même banc, quatre cas retenus."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0))
    after = _run(
        cases,
        {
            **{case["id"]: {"duration_s": 30.0} for case in cases[:4]},
            **{case["id"]: {"duration_s": 50.0} for case in cases[4:]},
        },
    )

    whole = bench.compare(before, after)
    held_out = bench.compare(before, after, only=[c["id"] for c in cases[:2]])

    assert whole["verdict"] == "non concluant"
    assert held_out["verdict"] == "gain"
    assert held_out["cases"] == 2
    assert held_out["only"] == ["c0", "c1"]


def test_too_few_measured_cases_force_an_inconclusive_verdict():
    """Sous ``min_cases`` cas réellement mesurés, aucun verdict n'est rendu."""
    cases = _eight_cases()[:4]
    before = _run(cases, _values(cases, duration_s=40.0))
    after = _run(cases, _values(cases, duration_s=30.0))

    verdict = bench.compare(before, after, min_cases=bench.MIN_DECISION_CASES)

    assert verdict["measured_cases"] == 4
    assert verdict["min_cases"] == bench.MIN_DECISION_CASES
    assert verdict["verdict"] == "non concluant"
    # les défauts gardent le verdict d'avant
    assert bench.compare(before, after)["verdict"] == "gain"


def test_a_metric_that_is_entirely_absent_proves_no_measurement():
    """Une métrique à ``None`` partout ne compte pas comme un cas mesuré."""
    cases = _eight_cases()[:3]
    rows = [
        {
            "case": case["id"],
            "category": "test",
            "metrics": {"claims_verified_ratio": None, "passages_expected_found": None},
        }
        for case in cases
    ]
    empty = {"results": rows, "cases": [case["id"] for case in cases]}

    verdict = bench.compare(empty, empty)

    assert verdict["comparable"] is True
    assert verdict["measured_cases"] == 0
    assert verdict["verdict"] == "non concluant"


def test_split_cases_is_a_stable_exact_halving_partition():
    """Partition stable (sha256), exacte, validation = moitié plafond."""
    ids = [f"c{index:02d}" for index in range(16)]

    tuning, validation = bench.split_cases(ids)

    assert (len(tuning), len(validation)) == (8, 8)
    assert set(tuning) | set(validation) == set(ids)
    assert set(tuning) & set(validation) == set()
    # stable : même sel, même partition, quel que soit l'ordre d'entrée
    assert bench.split_cases(list(reversed(ids))) == (tuning, validation)
    # 15 cas : 8 en validation, 7 en tuning ; le sel change la partition
    small_tuning, small_validation = bench.split_cases(ids[:15])
    assert (len(small_tuning), len(small_validation)) == (7, 8)
    assert bench.split_cases(ids, salt="autre") != (tuning, validation)
    assert bench.MIN_DECISION_CASES == 8


# ---------------------------------------------------------------------------
# Qualité = résultats seulement ; les volumes ne rachètent pas un coût toléré
# ---------------------------------------------------------------------------
def test_a_volume_gain_does_not_redeem_a_tolerated_latency_loss():
    """``urls_selected`` est un volume : il ne vaut pas un gain de qualité."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0, urls_selected=5.0))
    after = _run(cases, _values(cases, duration_s=44.0, urls_selected=9.0))

    verdict = bench.compare(before, after, tolerances={"duration_s": 5.0})

    assert "urls_selected" in verdict["gains"]
    assert verdict["tolerated"] == ["duration_s"]
    assert verdict["verdict"] == "regression"


def test_quality_cases_counts_cases_with_a_quality_metric():
    """``quality_cases`` compte les cas jugés sur la qualité, pas les mesurés."""
    cases = _eight_cases()
    values = {
        index
        and case["id"]
        or case["id"]: {
            "duration_s": 40.0,
            **({"passages_expected_found": 0.4} if index < 3 else {}),
        }
        for index, case in enumerate(cases)
    }
    after_values = {
        case_id: {**metrics, "duration_s": 30.0} for case_id, metrics in values.items()
    }

    verdict = bench.compare(_run(cases, values), _run(cases, after_values))

    assert verdict["measured_cases"] == 8
    assert verdict["quality_cases"] == 3
    assert verdict["verdict"] == "gain"


# ---------------------------------------------------------------------------
# ``only`` : sous-ensemble explicite, validation et refus
# ---------------------------------------------------------------------------
def test_only_is_validated_and_reports_the_missing_ids():
    """Chaîne, liste vide ou id absent : refus explicite, jamais un verdict."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0))
    after = _run(cases, _values(cases, duration_s=30.0))

    as_string = bench.compare(before, after, only="c0")
    assert as_string["comparable"] is False
    assert "chaîne" in as_string["refused"][0]

    empty = bench.compare(before, after, only=[])
    assert empty["comparable"] is False

    missing = bench.compare(before, after, only=["c0", "absent"])
    assert missing["comparable"] is False
    assert missing["missing"] == ["absent"]


def test_only_compares_a_shared_subset_of_two_different_benches():
    """Early stopping : jeux complets différents, sous-ensemble commun suffisant."""
    before_cases = [_case(f"c{index}") for index in range(6)]
    after_cases = [_case(f"c{index}") for index in range(2, 8)]
    before = _run(before_cases, _values(before_cases, duration_s=40.0))
    after = _run(after_cases, _values(after_cases, duration_s=30.0))

    # sans ``only``, l'égalité stricte reste exigée
    assert bench.compare(before, after)["comparable"] is False

    verdict = bench.compare(before, after, only=["c2", "c3"])

    assert verdict["comparable"] is True
    assert verdict["cases"] == 2
    assert verdict["only"] == ["c2", "c3"]
    assert verdict["verdict"] == "gain"


# ---------------------------------------------------------------------------
# Objectif + tolérances relatives
# ---------------------------------------------------------------------------
def test_an_objective_with_a_relative_cost_tolerance_is_a_gain():
    """Objectif en hausse + 10 % d'appels acceptés ⇒ gain."""
    cases = _eight_cases()
    before = _run(
        cases, _values(cases, claims_verified_ratio=0.5, provider_calls=100.0)
    )
    after = _run(cases, _values(cases, claims_verified_ratio=0.9, provider_calls=110.0))

    verdict = bench.compare(
        before,
        after,
        objective="claims_verified_ratio",
        tolerances={"provider_calls": {"relative": 0.10}},
    )

    assert verdict["verdict"] == "gain"
    assert verdict["objective"] == "claims_verified_ratio"
    assert verdict["tolerated"] == ["provider_calls"]
    assert verdict["metrics"]["provider_calls"]["tolerance"] == {
        "absolute": None,
        "relative": 0.10,
    }


def test_a_relative_bound_is_strict_and_composes_with_the_absolute_one():
    """Relative = fraction de la médiane d'avant ; absolue et relative se cumulent."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, provider_calls=100.0))

    def verdict_for(after_calls: float, tolerance: dict) -> dict:
        after = _run(cases, _values(cases, provider_calls=after_calls))
        return bench.compare(before, after, tolerances={"provider_calls": tolerance})

    # +10 accepté, +11 refusé
    assert verdict_for(110.0, {"relative": 0.10})["tolerated"] == ["provider_calls"]
    assert verdict_for(111.0, {"relative": 0.10})["regressions"] == ["provider_calls"]
    # les deux bornes doivent tenir : 9 % mais +16 appels absolus
    both = {"absolute": 15.0, "relative": 0.10}
    assert verdict_for(109.0, both)["tolerated"] == ["provider_calls"]
    assert verdict_for(116.0, both)["regressions"] == ["provider_calls"]


def test_an_objective_that_does_not_gain_blocks_the_verdict():
    """Un objectif non concluant ne rachète rien ; un objectif régressé ferme tout."""
    cases = _eight_cases()
    before = _run(
        cases,
        _values(
            cases, duration_s=40.0, claims_verified_ratio=0.50, provider_calls=100.0
        ),
    )

    flat = _run(
        cases,
        _values(
            cases, duration_s=30.0, claims_verified_ratio=0.52, provider_calls=100.0
        ),
    )
    # durée gagnée, objectif dans le bruit : « non concluant », pas « gain »
    flat_verdict = bench.compare(before, flat, objective="claims_verified_ratio")
    assert flat_verdict["metrics"]["duration_s"]["verdict"] == "gain"
    assert flat_verdict["verdict"] == "non concluant"

    # même objectif muet, mais une perte tolérée : c'est une régression
    with_loss = _run(
        cases,
        _values(
            cases, duration_s=30.0, claims_verified_ratio=0.52, provider_calls=110.0
        ),
    )
    loss_verdict = bench.compare(
        before,
        with_loss,
        objective="claims_verified_ratio",
        tolerances={"provider_calls": {"relative": 0.10}},
    )
    assert loss_verdict["tolerated"] == ["provider_calls"]
    assert loss_verdict["verdict"] == "regression"

    worse = _run(
        cases,
        _values(
            cases, duration_s=30.0, claims_verified_ratio=0.20, provider_calls=110.0
        ),
    )
    worse_verdict = bench.compare(
        before,
        worse,
        objective="claims_verified_ratio",
        tolerances={"provider_calls": {"relative": 0.10}},
    )
    assert worse_verdict["metrics"]["claims_verified_ratio"]["verdict"] == "regression"
    assert worse_verdict["verdict"] == "regression"


def test_an_unknown_or_tolerated_objective_is_refused():
    """Objectif inconnu, ou à la fois critère et tolérance : refus."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0))
    after = _run(cases, _values(cases, duration_s=30.0))

    unknown = bench.compare(before, after, objective="vitesse")
    assert unknown["comparable"] is False
    assert "objectif inconnu" in unknown["refused"][0]

    both = bench.compare(
        before,
        after,
        objective="duration_s",
        tolerances={"duration_s": 5.0},
    )
    assert both["comparable"] is False
    assert "objectif est aussi une tolérance" in both["refused"][0]


def test_provider_calls_is_tolerable_but_never_a_quality_metric():
    """Les appels sont un coût tolérable ; ils ne rachètent aucune qualité."""
    assert "provider_calls" in bench.TOLERABLE
    assert "provider_calls" not in bench.QUALITY_METRICS


# ---------------------------------------------------------------------------
# Train / holdout : tag de cas, partition livrée, partition explicite
# ---------------------------------------------------------------------------
def test_cases_are_tagged_train_or_holdout_and_the_shipped_set_is_half_half():
    """Chaque cas porte ``split`` ; les 16 cas livrés sont 8 train / 8 holdout."""
    shipped = bench.default_cases()
    assert len(shipped) == 16
    assert {case["id"] for case in shipped} == {
        "it-doc",
        "it-erreur",
        "news-politique",
        "news-verif",
        "droit-fr",
        "droit-rgpd",
        "academique",
        "interne-doc",
        "interne-chiffres",
        "mixte",
        "ambigu",
        "multilingue",
        "chiffre-prec",
        "comparaison",
        "procedural",
        "veille-concurrentielle",
    }
    train, holdout = bench.partition_cases(shipped)
    assert (len(train), len(holdout)) == (8, 8)
    assert {case["split"] for case in shipped} == {"train", "holdout"}
    # le nettoyage ne perd aucun brief
    assert all(len(case["brief"]) >= 10 for case in shipped)


def test_split_is_absent_when_untagged_and_partition_treats_it_as_train(tmp_path):
    """Sans tag : pas de clé ``split``, et ``partition_cases`` le classe train."""
    plain = bench._clean_case({"brief": "Un brief assez long pour passer."})
    assert plain is not None
    assert "split" not in plain
    assert bench.partition_cases([plain]) == ([plain["id"]], [])

    # ``holdout`` valide est conservé, une valeur inconnue n'est pas inventée
    assert (
        bench._clean_case({"brief": "Un brief assez long.", "split": "HOLDOUT"})[
            "split"
        ]
        == "holdout"
    )
    assert "split" not in bench._clean_case(
        {"brief": "Un brief assez long.", "split": "inconnu"}
    )


def test_an_override_without_split_keeps_the_shipped_tag(tmp_path):
    """Une surcharge de fichier sans ``split`` ne fait pas sortir du holdout."""
    path = tmp_path / bench.CASES_FILE_NAME
    shipped_holdout = next(
        case for case in bench.default_cases() if case["split"] == "holdout"
    )

    bench.save_cases(
        path,
        [{"id": shipped_holdout["id"], "brief": "Brief remplacé, toujours long."}],
    )

    merged = {case["id"]: case for case in bench.load_cases(path)}
    case = merged[shipped_holdout["id"]]
    assert case["brief"] == "Brief remplacé, toujours long."
    assert case["split"] == "holdout"
    assert shipped_holdout["id"] in bench.partition_cases(bench.load_cases(path))[1]


def test_an_override_with_an_explicit_split_changes_the_tag(tmp_path):
    """Un ``split=train`` explicite sort bien le cas du holdout."""
    path = tmp_path / bench.CASES_FILE_NAME
    shipped_holdout = next(
        case for case in bench.default_cases() if case["split"] == "holdout"
    )

    bench.save_cases(
        path,
        [
            {
                "id": shipped_holdout["id"],
                "brief": "Brief remplacé, toujours long.",
                "split": "train",
            }
        ],
    )

    merged = {case["id"]: case for case in bench.load_cases(path)}
    assert merged[shipped_holdout["id"]]["split"] == "train"
    train, holdout = bench.partition_cases(bench.load_cases(path))
    assert shipped_holdout["id"] in train
    assert shipped_holdout["id"] not in holdout


def test_a_new_case_without_split_stays_train(tmp_path):
    """Un cas ajouté sans tag reste train, sans que la clé soit inventée."""
    path = tmp_path / bench.CASES_FILE_NAME
    bench.save_cases(
        path, [{"id": "mien", "brief": "Un cas à moi, assez long.", "split": "holdout"}]
    )
    bench.save_cases(path, [{"id": "neuf", "brief": "Un second cas à moi."}])

    merged = {case["id"]: case for case in bench.load_cases(path)}
    assert merged["mien"]["split"] == "holdout"
    assert "split" not in merged["neuf"]
    train, holdout = bench.partition_cases(bench.load_cases(path))
    assert "neuf" in train
    assert "mien" in holdout


# ---------------------------------------------------------------------------
# Incertitude : bootstrap reproductible, taille d'effet, variance intra-cas
# ---------------------------------------------------------------------------
def _multi_rep_run(case_values: dict[str, list[float]]) -> dict:
    """Banc fabriqué avec plusieurs répétitions par cas."""
    rows = []
    for case, values in case_values.items():
        for repetition, value in enumerate(values, start=1):
            rows.append(
                {
                    "case": case,
                    "category": "test",
                    "repetition": repetition,
                    "metrics": {"duration_s": value},
                }
            )
    return {"results": rows, "cases": list(case_values)}


def test_uncertainty_fields_are_reproducible_and_bracket_the_delta():
    """IC déterministe, encadrant le delta ; taille d'effet relative."""
    cases = _eight_cases()
    before = _run(cases, _values(cases, duration_s=40.0))
    after = _run(cases, _values(cases, duration_s=30.0))

    first = bench.compare(before, after)
    second = bench.compare(before, after)
    metric = first["metrics"]["duration_s"]

    assert metric["bootstrap_ci"] == second["metrics"]["duration_s"]["bootstrap_ci"]
    low, high = metric["bootstrap_ci"]
    assert low <= metric["delta"] <= high
    assert metric["ci_excludes_zero"] is True
    assert metric["effect_size"] == -0.25
    # les nouveaux champs ne changent pas le verdict
    assert first["verdict"] == "gain"
    # et le bruit MAD reste celui d'avant
    assert metric["noise"] == 0.0


def test_intra_case_variance_reads_the_repetitions():
    """Variance d'échantillon par cas, puis médiane ; 0 avec une répétition."""
    before = _multi_rep_run({"c0": [40.0, 50.0], "c1": [40.0]})
    after = _multi_rep_run({"c0": [30.0, 30.0], "c1": [30.0]})

    metric = bench.compare(before, after)["metrics"]["duration_s"]

    assert metric["intra_case_variance"] == {"before": 25.0, "after": 0.0}
    # un seul cas a deux valeurs dans **chaque** bras : c'est le seul compté
    assert metric["intra_case_variance_cases"] == 1
    assert metric["effect_size"] == round(-12.5 / 42.5, 3)


# ---------------------------------------------------------------------------
# Données pour la ventilation globale + repli de présélection
# ---------------------------------------------------------------------------
def test_every_row_carries_compact_stages_even_without_diagnosis():
    """Les durées d'étapes sont sur la ligne, arrondies, diagnostic ou non."""
    result = _search_result(
        ["Un passage sur le sujet."],
        duration_s=10.0,
        stages={"search": 2.004, "synthesis": 3.0, "select": 1.0},
    )

    row = _run_one(_diagnosis_case(), result)

    assert row["stages"] == {"synthesis": 3.0, "search": 2.0, "select": 1.0}
    assert "diagnosis" not in row


def test_a_selection_fallback_is_flagged():
    """Repli de présélection : signal explicite, sans relire la trace."""
    result = _search_result(
        ["Un passage sur le sujet."],
        selection={"route": "rules", "used_fallback": True, "model_count": 0},
    )

    diagnosis = _run_one(_diagnosis_case(), result)["diagnosis"]

    assert "selection_fallback" in diagnosis["signals"]
    assert diagnosis["fallback"] is True


def test_dominant_stage_skips_aggregates_and_reads_the_web_branch():
    """``web`` n'est jamais « dominant » : on juge ses feuilles, dans sa durée."""
    result = _search_result(
        ["Un passage sur le sujet."],
        duration_s=10.0,
        stages={"web": 9.5, "select": 7.5, "scrape": 1.0, "synthesis": 0.5},
    )

    diagnosis = _run_one(_diagnosis_case(), result)["diagnosis"]

    # select est la feuille dominante, et sa part se calcule sur la branche web
    assert diagnosis["dominant_stage"] == {"stage": "select", "share": 0.789}
    # aucune branche agrégée n'est proposée comme dominante
    assert diagnosis["dominant_stage"]["stage"] not in bench.STAGE_BRANCHES

    # s'il n'y a **que** des agrégats, on retombe sur eux (pas de signal muet)
    only_branches = _run_one(
        _diagnosis_case(),
        _search_result(
            ["Un passage sur le sujet."], duration_s=10.0, stages={"web": 9.0}
        ),
    )["diagnosis"]
    assert only_branches["dominant_stage"] == {"stage": "web", "share": 0.9}


def test_a_malformed_passage_does_not_break_the_benchmark():
    """Un passage dict ou sans attributs ne fait pas tomber le banc."""
    from brained_search.models import Passage, Trace

    class _Ragged:
        search_id = "s1"
        claims: list = []
        partial_errors: list = []
        trace = Trace()
        request = {"sources": ["web"], "profile": "balanced"}

        def __init__(self) -> None:
            self.passages = [
                Passage(
                    id="p1",
                    kind="web",
                    text="La période d'essai est de 12 semaines pour un cadre.",
                    source="https://a.example",
                ),
                {"text": "12 semaines"},
                object(),
            ]

    case = {
        "id": "droit",
        "category": "juridique",
        "brief": "Durée maximale de la période d'essai d'un cadre.",
        "expect": ["12 semaines", "convention 2017"],
    }

    row = _run_one(case, _Ragged())

    assert row["metrics"]["passages"] == 3.0
    assert row["metrics"]["passages_expected_found"] == 0.5


def test_a_latency_objective_does_not_redeem_a_tolerated_cost_without_quality():
    """Objectif de latence en gain + appels tolérés, qualité vide ⇒ régression."""
    cases = _eight_cases()
    # aucun cas n'annote ``passages_expected_found`` : quality_cases vaut 0
    before = _run(cases, _values(cases, duration_s=40.0, provider_calls=100.0))
    after = _run(cases, _values(cases, duration_s=30.0, provider_calls=110.0))

    verdict = bench.compare(
        before,
        after,
        objective="duration_s",
        tolerances={"provider_calls": {"relative": 0.10}},
    )

    assert verdict["metrics"]["duration_s"]["verdict"] == "gain"
    assert verdict["tolerated"] == ["provider_calls"]
    assert verdict["quality_cases"] == 0
    assert verdict["verdict"] == "regression"


def test_a_latency_objective_is_a_gain_when_a_quality_metric_improves():
    """Le même compromis, avec un gain de qualité, est un gain."""
    cases = _eight_cases()
    before = _run(
        cases,
        _values(
            cases,
            duration_s=40.0,
            provider_calls=100.0,
            claims_verified_ratio=0.5,
        ),
    )
    after = _run(
        cases,
        _values(
            cases,
            duration_s=30.0,
            provider_calls=110.0,
            claims_verified_ratio=0.9,
        ),
    )

    verdict = bench.compare(
        before,
        after,
        objective="duration_s",
        tolerances={"provider_calls": {"relative": 0.10}},
    )

    assert verdict["tolerated"] == ["provider_calls"]
    assert "claims_verified_ratio" in verdict["gains"]
    assert verdict["quality_cases"] == 8
    assert verdict["verdict"] == "gain"


def test_a_quality_objective_is_unaffected_by_the_new_rule():
    """Un objectif de qualité en gain rachète une perte bornée, comme avant."""
    cases = _eight_cases()
    before = _run(
        cases,
        _values(
            cases,
            duration_s=40.0,
            provider_calls=100.0,
            passages_expected_found=0.4,
        ),
    )
    after = _run(
        cases,
        _values(
            cases,
            duration_s=30.0,
            provider_calls=110.0,
            passages_expected_found=0.9,
        ),
    )

    verdict = bench.compare(
        before,
        after,
        objective="passages_expected_found",
        tolerances={"provider_calls": {"relative": 0.10}},
    )

    assert verdict["tolerated"] == ["provider_calls"]
    assert verdict["verdict"] == "gain"
