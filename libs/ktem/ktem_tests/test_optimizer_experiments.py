"""Tests du registre causal et du cycle composite ``experiment`` (Palier C).

Couvre : append-only + tolérance aux lignes corrompues du registre ; filtres /
agrégats / alertes de ``past_experiments`` ; refus C1 (même cible deux fois de
suite) ; lien backup→effet (``measured`` / ``effect_id``) ; refus empreinte
dérive (``compare_benchmarks`` sans ``change_id``) ; sections de
``effective_config(section)`` ; ``experiment`` (dry-run, gain mesuré conservé,
rollback sur régression, refus un-levier, partage des appels).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from brained_search import benchmark
from brained_search.config import PROFILES
from ktem import optimizer_kit as kit

_ORIGINAL_PROFILES = {
    name: copy.deepcopy(dict(entry)) for name, entry in PROFILES.items()
}


def _restore_profiles() -> None:
    PROFILES.clear()
    PROFILES.update(copy.deepcopy(_ORIGINAL_PROFILES))


@pytest.fixture(autouse=True)
def isolated_app(tmp_path, monkeypatch):
    """Données isolées, sans fuite entre tests, mêmes clés que les autres tests."""
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path / "app_data"))
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    for name in ("DECODO_API_KEY", "REEFAPI_API_KEY", "KEENABLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    _restore_profiles()
    yield tmp_path
    _restore_profiles()


# ── helpers ───────────────────────────────────────────────────────────────────

#: Cas suffisants pour le palier < 8 cas.
_MIN_CASES = [
    "it-doc",
    "it-erreur",
    "news-politique",
    "news-verif",
    "droit-fr",
    "droit-rgpd",
    "academique",
    "interne-doc",
]


def _write_effects(effects_path: Path, entries: list[dict[str, Any]]) -> None:
    """Écrit des effets dans le registre (pour test past_experiments)."""
    effects_path.parent.mkdir(parents=True, exist_ok=True)
    with open(effects_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def _make_benchmark_record(
    record_id: str,
    cases: list[str],
    profile: str = "balanced",
    *,
    delta_urls: float = 0.0,
    repetitions: int = 2,
    provider_calls: int = 4,
    settings_fingerprint: str = "abc",
    delta_by_case: dict[str, float] | None = None,
    duration_s: float = 3.0,
    claims: float | None = None,
) -> dict[str, Any]:
    """Construit un enregistrement de banc que ``benchmark.compare`` peut lire.

    Les résultats contiennent deux cas × 2 répétitions, avec une métrique
    ``urls_selected`` décalée de ``delta_urls`` (positive = higher), ou de
    ``delta_by_case`` quand un cas doit bouger seul (hold-out). ``duration_s``
    et ``claims`` (``claims_verified_ratio``) sont imposés pour les compromis.
    """
    results = []
    for case in cases:
        for rep in (1, 2):
            case_delta = (delta_by_case or {}).get(case, delta_urls)
            base = 8.0 + case_delta if rep == 1 else 8.0 + case_delta + 0.5
            results.append(
                {
                    "case": case,
                    "category": "test",
                    "repetition": rep,
                    "metrics": {
                        "duration_s": duration_s,
                        "pages_failed": 0.0,
                        "urls_selected": base,
                        "passages": 5.0,
                        "claims_verified_ratio": claims,
                        "llm1_input_tokens_est": 500.0,
                        "provider_calls": float(provider_calls),
                        "memory_recall_ms": 0.0,
                        "urls_from_memory": 0.0,
                    },
                }
            )
    return {
        "id": record_id,
        "at": "2026-01-01T00:00:00",
        "profile": profile,
        "repetitions": repetitions,
        "cases": cases,
        "settings_fingerprint": settings_fingerprint,
        "results": results,
        "completed": len(results),
        "total": len(results),
        "partial": False,
        "elapsed_s": 5.0,
        "provider_calls": provider_calls * len(results),
        "provider_calls_ceiling": 1000,
        "summary": benchmark.summarize(
            {
                "results": results,
                "cases": cases,
                "profile": profile,
                "repetitions": repetitions,
            }
        ),
    }


def _save_benchmark(benchmarks_dir: Path, record: dict[str, Any]) -> str:
    """Écrit un enregistrement de banc sur le disque et rend son id."""
    benchmarks_dir.mkdir(parents=True, exist_ok=True)
    path = benchmarks_dir / f"{record['id']}.json"
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return record["id"]


def _patch_arms(
    monkeypatch,
    arms: list[dict[str, Any]],
    *,
    partial_at: int | None = None,
) -> dict[str, int]:
    """``run_benchmark`` factice : un bras par appel, écrit sur le disque.

    ``arms[i]`` est passé à :func:`_make_benchmark_record` pour le i-ème appel
    (avant, pilote, reste) ; ``partial_at`` simule un appel coupé par un budget
    (aucun résultat enregistré), qui doit être refusé même si ses métriques
    semblaient favorables.
    """
    calls = {"i": 0}

    def _fake_run_benchmark(
        *,
        profile,
        label,
        cases,
        repetitions,
        max_seconds,
        max_provider_calls,
        reverse_order=False,
        change_id="",
        include_record=False,
    ):
        index = min(calls["i"], len(arms) - 1)
        current = calls["i"]
        calls["i"] += 1
        if partial_at is not None and current == partial_at:
            return {
                "benchmark": "",
                "completed": 0,
                "total": 0,
                "partial": True,
                "elapsed_s": 1.0,
                "stopped_reason": "duration",
                "change_id": "",
                "cost": {"provider_calls": 0, "credits": "inconnu"},
                "summary": {},
            }
        bd = kit.benchmarks_dir()
        rec = _make_benchmark_record(
            f"fake-{label}-{calls['i']}",
            cases,
            profile=profile,
            repetitions=repetitions,
            **arms[index],
        )
        _save_benchmark(bd, rec)
        return {
            "benchmark": rec["id"],
            "path": str(bd / f"{rec['id']}.json"),
            "profile": profile,
            "completed": rec["total"],
            "total": rec["total"],
            "partial": False,
            "elapsed_s": 5.0,
            "stopped_reason": None,
            "change_id": "",
            "cost": {"provider_calls": 4, "credits": "inconnu"},
            "summary": rec["summary"],
            **({"record": rec} if include_record else {}),
        }

    monkeypatch.setattr(kit, "run_benchmark", _fake_run_benchmark)
    return calls


def _hold_out_cases() -> tuple[list[str], list[str]]:
    """Partition du jeu livré : ``(ajustement, validation)``."""
    return benchmark.partition_cases(benchmark.load_cases(kit.benchmark_cases_path()))


# ── Registre (append-only, lignes corrompues) ────────────────────────────────


class TestEffectsRegistry:
    def test_append_only_preserves_prior_entries(self, isolated_app):
        """Deux enregistrements successifs : le premier existe encore."""
        kit.effects_path()
        e1 = kit._record_effect(
            {
                "at": kit._now(),
                "profile": "balanced",
                "change": {"max_urls": {"before": 8, "after": 10}},
                "verdict": "gain",
            }
        )
        e2 = kit._record_effect(
            {
                "at": kit._now(),
                "profile": "balanced",
                "change": {"max_urls": {"before": 10, "after": 8}},
                "verdict": "regression",
            }
        )
        loaded = kit._load_effects()
        ids = [item["effect_id"] for item in loaded]
        assert len(loaded) == 2
        assert e1["effect_id"] in ids
        assert e2["effect_id"] in ids

    def test_skips_corrupt_lines_and_reads_around_them(self, isolated_app):
        """Une ligne invalide au milieu ne casse pas la lecture."""
        path = kit.effects_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        valid = {
            "at": kit._now(),
            "change": {"a": {"before": 1, "after": 2}},
            "profile": "b",
        }
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(valid, ensure_ascii=False) + "\n")
            f.write("ceci n est pas du json\n")
            f.write(json.dumps(valid, ensure_ascii=False) + "\n")
        loaded = kit._load_effects()
        assert len(loaded) == 2


# ── past_experiments ─────────────────────────────────────────────────────────


class TestPastExperiments:
    def test_empty_when_no_effects(self, isolated_app):
        r = kit.past_experiments()
        assert r["count"] == 0
        assert r["aggregates"] == {}
        assert r["alerts"] == []

    def test_filters_and_aggregates(self, isolated_app):
        """Deux leviers, un seul filtré, avec agrégats corrects."""
        _write_effects(
            kit.effects_path(),
            [
                {
                    "profile": "balanced",
                    "change": {"max_urls": {"before": 8, "after": 10}},
                    "verdict": "gain",
                    "rolled_back": False,
                    "at": kit._now(),
                    "cases": _MIN_CASES,
                    "repetitions": 2,
                    "fingerprints": {"before": "a", "after": "b"},
                    "per_metric": {},
                    "per_category": {},
                    "cost": {"provider_calls": 4},
                },
                {
                    "profile": "balanced",
                    "change": {"max_urls": {"before": 10, "after": 12}},
                    "verdict": "non concluant",
                    "rolled_back": True,
                    "at": kit._now(),
                    "cases": _MIN_CASES,
                    "repetitions": 2,
                    "fingerprints": {"before": "b", "after": "c"},
                    "per_metric": {},
                    "per_category": {},
                    "cost": {"provider_calls": 4},
                },
                {
                    "profile": "extended",
                    "change": {"results_per_query": {"before": 5, "after": 10}},
                    "verdict": "gain",
                    "rolled_back": False,
                    "at": kit._now(),
                    "cases": _MIN_CASES,
                    "repetitions": 2,
                    "fingerprints": {"before": "a", "after": "z"},
                    "per_metric": {},
                    "per_category": {},
                    "cost": {"provider_calls": 6},
                },
            ],
        )
        r = kit.past_experiments(profile="balanced")
        assert r["count"] == 3  # total entries
        assert "max_urls" in r["aggregates"]
        assert "results_per_query" not in r["aggregates"]
        a = r["aggregates"]["max_urls"]
        assert a["count"] == 2
        assert a["gains"] == 1
        assert a["non_concluant"] == 1
        assert a["rolled_back"] == 1

    def test_counts_object_verdicts(self, isolated_app):
        """``experiment`` écrit ``verdict`` en objet : les compteurs doivent suivre."""
        _write_effects(
            kit.effects_path(),
            [
                {
                    "profile": "balanced",
                    "change": {"max_urls": {"before": 8, "after": 10}},
                    "verdict": {"global": "gain", "card": {}},
                    "rolled_back": False,
                    "at": kit._now(),
                },
                {
                    "profile": "balanced",
                    "change": {"max_urls": {"before": 10, "after": 12}},
                    "verdict": {"global": "regression", "card": {}},
                    "rolled_back": True,
                    "at": kit._now(),
                },
                {
                    "profile": "balanced",
                    "change": {"max_urls": {"before": 12, "after": 14}},
                    "verdict": {"global": "non concluant", "card": {}},
                    "rolled_back": True,
                    "at": kit._now(),
                },
            ],
        )
        a = kit.past_experiments(profile="balanced")["aggregates"]["max_urls"]
        assert a["count"] == 3
        assert a["gains"] == 1
        assert a["regressions"] == 1
        assert a["non_concluant"] == 1
        assert a["rolled_back"] == 2

    def test_alert_after_two_consecutive_non_concluant(self, isolated_app):
        """Deux « non concluant » consécutifs sur le même levier → alerte."""
        _write_effects(
            kit.effects_path(),
            [
                {
                    "profile": "balanced",
                    "change": {"max_urls": {"before": 8, "after": 10}},
                    "verdict": "non concluant",
                    "rolled_back": True,
                    "at": kit._now(),
                    "cases": _MIN_CASES,
                    "repetitions": 2,
                    "fingerprints": {"before": "a", "after": "b"},
                    "per_metric": {},
                    "per_category": {},
                    "cost": {"provider_calls": 4},
                },
                {
                    "profile": "balanced",
                    "change": {"max_urls": {"before": 10, "after": 12}},
                    "verdict": "non concluant",
                    "rolled_back": True,
                    "at": kit._now(),
                    "cases": _MIN_CASES,
                    "repetitions": 2,
                    "fingerprints": {"before": "b", "after": "c"},
                    "per_metric": {},
                    "per_category": {},
                    "cost": {"provider_calls": 4},
                },
                {
                    "profile": "extended",
                    "change": {"max_urls": {"before": 3, "after": 6}},
                    "verdict": "gain",
                    "rolled_back": False,
                    "at": kit._now(),
                    "cases": _MIN_CASES,
                    "repetitions": 2,
                    "fingerprints": {"before": "a", "after": "b"},
                    "per_metric": {},
                    "per_category": {},
                    "cost": {"provider_calls": 6},
                },
            ],
        )
        r = kit.past_experiments(profile="balanced", lever="max_urls")
        assert len(r["alerts"]) >= 1
        alert = r["alerts"][0]
        assert alert["lever"] == "max_urls"
        assert "non concluant" in alert["message"]
        # other lever (extended) doesn't show alerts on this filter
        r2 = kit.past_experiments(profile="extended", lever="max_urls")
        assert len(r2["alerts"]) == 0


# ── C1 (same-target refusal) ──────────────────────────────────────────


class TestC1Refusal:
    def test_same_target_refused(self, isolated_app):
        """La deuxième expérience sur le même (profile, lever, valeur) est refusée."""
        _write_effects(
            kit.effects_path(),
            [
                {
                    "profile": "balanced",
                    "change": {"max_urls": {"before": 8, "after": 10}},
                    "verdict": "gain",
                    "rolled_back": False,
                    "at": kit._now(),
                    "cases": _MIN_CASES,
                    "repetitions": 2,
                    "fingerprints": {"before": "a", "after": "b"},
                    "per_metric": {},
                    "per_category": {},
                    "cost": {"provider_calls": 4},
                    "effect_id": "e0001",
                },
            ],
        )
        # targeting 10 again should be refused
        r = kit.experiment("brained_search", {"max_urls": 10}, cases=_MIN_CASES)
        assert r["ok"] is False
        assert "target already tested" in " ".join(r.get("refused") or [])
        assert "C1" in " ".join(r.get("refused") or [])

    def test_same_lever_different_value_accepted(self, isolated_app):
        """Même levier, valeur différente → autorisé."""
        _write_effects(
            kit.effects_path(),
            [
                {
                    "profile": "balanced",
                    "change": {"max_urls": {"before": 8, "after": 10}},
                    "verdict": "gain",
                    "rolled_back": False,
                    "at": kit._now(),
                    "cases": _MIN_CASES,
                    "repetitions": 2,
                    "fingerprints": {"before": "a", "after": "b"},
                    "per_metric": {},
                    "per_category": {},
                    "cost": {"provider_calls": 4},
                    "effect_id": "e0001",
                },
            ],
        )
        r = kit.experiment("brained_search", {"max_urls": 12}, cases=_MIN_CASES)
        assert r["ok"] is True
        assert r["dry_run"] is True


# ── Backup linkage ────────────────────────────────────────────────────


class TestBackupLinkage:
    def test_backup_has_measured_false_without_effect(self, isolated_app):
        """Une application sans effet lié → measured: false, effect_id: null."""
        p = kit.propose_config_change("brained_search", {"max_urls": 10})
        a = kit.apply_config_change("brained_search", {"max_urls": 10}, p["change_id"])
        assert a["ok"]
        backups = kit.list_config_backups()
        last = backups["backups"][0]
        assert last["measured"] is False
        assert last["effect_id"] is None

    def test_backup_shows_measured_when_effect_references_it(self, isolated_app):
        """Un effet qui référence la version → measured: True."""
        p = kit.propose_config_change("brained_search", {"max_urls": 10})
        a = kit.apply_config_change("brained_search", {"max_urls": 10}, p["change_id"])
        version = a["backup"]
        # enregistre un effet qui référence cette version
        kit._record_effect(
            {
                "at": kit._now(),
                "profile": "balanced",
                "change": {"max_urls": {"before": 8, "after": 10}},
                "verdict": "gain",
                "backup_version": version,
                "change_id": p["change_id"],
            }
        )
        backups = kit.list_config_backups()
        last = backups["backups"][0]
        assert last["measured"] is True
        assert last["effect_id"] is not None


# ── compare_benchmarks fingerprint refusal ───────────────────────────


class TestCompareFingerprintRefusal:
    def test_fingerprint_mismatch_refused_without_change_id(self, isolated_app):
        """Deux bancs d'empreintes différentes, sans change_id → refusé."""
        bd = kit.benchmarks_dir()
        b1 = _save_benchmark(
            bd, _make_benchmark_record("rec-1", _MIN_CASES, settings_fingerprint="a")
        )
        b2 = _save_benchmark(
            bd, _make_benchmark_record("rec-2", _MIN_CASES, settings_fingerprint="b")
        )
        r = kit.compare_benchmarks(b1, b2)
        assert r["comparable"] is False
        assert "empreinte" in " ".join(r.get("refused") or [""]).lower()

    def test_fingerprint_mismatch_allowed_with_change_id(self, isolated_app):
        """Même cas, change_id sur le second → comparaison autorisée et effet fermé."""
        bd = kit.benchmarks_dir()
        b1 = _save_benchmark(
            bd,
            _make_benchmark_record(
                "rec-a", _MIN_CASES, settings_fingerprint="fp-before"
            ),
        )
        # créer un artifact historique sans passer par apply_config_change
        history_dir = kit.history_dir()
        history_dir.mkdir(parents=True, exist_ok=True)
        rec = {
            "version": "v0001",
            "at": kit._now(),
            "kind": "apply",
            "profile": "balanced",
            "tool": "balanced",
            "diff": {"max_urls": {"before": 8, "after": 10}},
            "change_id": "my-test-change",
            "reason": "artefact",
            "applied": True,
        }
        (history_dir / "v0001.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # créer un banc avec change_id
        base = _make_benchmark_record(
            "rec-d", _MIN_CASES, settings_fingerprint="fp-after", delta_urls=2.0
        )
        base["change_id"] = "my-test-change"
        _save_benchmark(bd, base)
        r = kit.compare_benchmarks(b1, "rec-d")
        assert r["comparable"] is True, r.get("refused")
        # l'effet devrait être fermé
        assert (
            r.get("effect_registered") is True
        ), "change_id linked in history → effect"


# ── effective_config sections ────────────────────────────────────────


class TestEffectiveConfigSections:
    def test_default_full_shape(self, isolated_app):
        full = kit.effective_config()
        for key in (
            "settings_fingerprint",
            "profiles",
            "runtime",
            "providers",
            "request_options",
            "deployment",
            "notes",
        ):
            assert key in full, key

    def test_known_sections(self, isolated_app):
        for section in (
            "profiles",
            "request",
            "providers",
            "runtime",
            "code_only",
            "deployment",
        ):
            r = kit.effective_config(section=section)
            assert r["section"] == section
            assert "value" in r
            assert "notes" in r

    def test_unknown_section(self, isolated_app):
        r = kit.effective_config(section="machin")
        assert "error" in r
        assert "sections" in r

    def test_no_secrets(self, isolated_app):
        """Aucune clé API (sk- pattern) ne sort ; les noms de clés sont OK."""
        raw = json.dumps(kit.effective_config(), ensure_ascii=False)
        assert "sk-" not in raw, "une vraie clé API (sk-...) s'est échappée"
        # token and secret should not be actual values
        for profile_val in (kit.effective_config().get("profiles") or {}).values():
            for name, row in (profile_val.get("values") or {}).items():
                if isinstance(row.get("value"), str):
                    assert "sk-" not in row["value"], f"secret value exposed: {name}"


# ── experiment ────────────────────────────────────────────────────────


class TestExperiment:
    def test_refuses_multiple_levers(self, isolated_app):
        r = kit.experiment(
            "brained_search",
            {"max_urls": 10, "results_per_query": 15},
            cases=_MIN_CASES,
        )
        assert r["ok"] is False
        assert "un seul" in " ".join(r.get("refused") or [""])

    def test_refuses_fewer_than_8_cases(self, isolated_app):
        r = kit.experiment(
            "brained_search", {"max_urls": 10}, cases=["it-doc", "it-erreur"]
        )
        assert r["ok"] is False
        assert "8 cas" in " ".join(r.get("refused") or [""])

    def test_dry_run_returns_plan_and_writes_nothing(self, isolated_app):
        r = kit.experiment("brained_search", {"max_urls": 10}, cases=_MIN_CASES)
        assert r["ok"] is True
        assert r["dry_run"] is True
        assert r["lever"] == "max_urls"
        assert r["before"] != r["after"]
        assert "change_id" in r
        assert "max_provider_calls" in r
        # aucune écriture sur disque
        assert not kit.effects_path().exists()
        assert (
            not list(kit.benchmarks_dir().iterdir())
            if kit.benchmarks_dir().exists()
            else True
        )
        # vérifie le partage ceil/floor du plafond
        calls = r["max_provider_calls"]
        assert calls["total"] == 200
        assert calls["avant"] >= calls["après"]  # ceil ≥ floor

    def test_keeps_gain_when_measurable(self, isolated_app, monkeypatch):
        """Gain mesuré (urls_selected +2 > min_delta 1, MAD = 0) → conservé."""
        # monkeypatch run_benchmark pour écrire de vrais fichiers de banc
        calls = {"i": 0}

        def _fake_run_benchmark(
            *,
            profile,
            label,
            cases,
            repetitions,
            max_seconds,
            max_provider_calls,
            reverse_order=False,
            change_id="",
            include_record=False,
        ):
            calls["i"] += 1
            bd = kit.benchmarks_dir()
            is_first = calls["i"] == 1
            rec = _make_benchmark_record(
                f"fake-{label}-{calls['i']}",
                cases,
                profile=profile,
                repetitions=repetitions,
                delta_urls=0.0 if is_first else 2.0,
                provider_calls=4,
            )
            _save_benchmark(bd, rec)
            return {
                "benchmark": rec["id"],
                "path": str(bd / f"{rec['id']}.json"),
                "profile": profile,
                "completed": rec["total"],
                "total": rec["total"],
                "partial": False,
                "elapsed_s": 5.0,
                "stopped_reason": None,
                "change_id": "",
                "cost": {"provider_calls": 8, "credits": "inconnu"},
                "summary": rec["summary"],
                **({"record": rec} if include_record else {}),
            }

        monkeypatch.setattr(kit, "run_benchmark", _fake_run_benchmark)
        # do the real experiment cycle
        r = kit.experiment(
            "brained_search",
            {"max_urls": 10},
            cases=_MIN_CASES,
            dry_run=False,
            max_provider_calls=20,
            reverse_order=False,
            accept_cost_increase=True,
        )
        assert r["ok"] is True, r.get("error") or r.get("refused")
        assert r["dry_run"] is False
        assert r["verdict"] == "gain"
        assert r["rolled_back"] is False
        assert r["kept"] is True
        assert r.get("effect_id")

    def test_rolls_back_on_regression(self, isolated_app, monkeypatch):
        """Régression → rollback automatique."""
        calls = {"i": 0}

        def _fake_run_benchmark(
            *,
            profile,
            label,
            cases,
            repetitions,
            max_seconds,
            max_provider_calls,
            reverse_order=False,
            change_id="",
            include_record=False,
        ):
            calls["i"] += 1
            bd = kit.benchmarks_dir()
            # after run with delta_urls=-2 => regression
            is_first = calls["i"] == 1
            rec = _make_benchmark_record(
                f"fake-reg-{label}-{calls['i']}",
                cases,
                profile=profile,
                repetitions=repetitions,
                delta_urls=0.0 if is_first else -2.0,
                provider_calls=4,
            )
            _save_benchmark(bd, rec)
            return {
                "benchmark": rec["id"],
                "path": str(bd / f"{rec['id']}.json"),
                "profile": profile,
                "completed": rec["total"],
                "total": rec["total"],
                "partial": False,
                "elapsed_s": 5.0,
                "stopped_reason": None,
                "change_id": "",
                "cost": {"provider_calls": 8, "credits": "inconnu"},
                "summary": rec["summary"],
                **({"record": rec} if include_record else {}),
            }

        monkeypatch.setattr(kit, "run_benchmark", _fake_run_benchmark)
        r = kit.experiment(
            "brained_search",
            {"max_urls": 12},
            cases=_MIN_CASES,
            dry_run=False,
            max_provider_calls=20,
            reverse_order=False,
            accept_cost_increase=True,
        )
        assert r["ok"] is False, "regression should not keep"
        assert r["rolled_back"] is True, "bad verdict should trigger rollback"
        assert r["dry_run"] is False
        # effect recorded with rolled_back
        effects = kit._load_effects()
        assert any(eff["rolled_back"] for eff in effects), "effect must note rollback"

    def test_after_benchmark_without_result_rolls_back_and_logs_error(
        self, isolated_app, monkeypatch
    ):
        """Banc « après » sans résultat : pas d'exception, rollback + effet erreur."""
        calls = {"i": 0}

        def _fake_run_benchmark(
            *,
            profile,
            label,
            cases,
            repetitions,
            max_seconds,
            max_provider_calls,
            reverse_order=False,
            change_id="",
            include_record=False,
        ):
            calls["i"] += 1
            if calls["i"] > 1:
                # banc « après » : exécution sans résultat (partielle, rien enregistré)
                return {
                    "benchmark": "",
                    "completed": 0,
                    "total": 0,
                    "partial": True,
                    "elapsed_s": 1.0,
                    "stopped_reason": "provider_calls",
                    "change_id": "",
                    "cost": {"provider_calls": 0, "credits": "inconnu"},
                    "summary": {},
                }
            bd = kit.benchmarks_dir()
            rec = _make_benchmark_record(
                f"fake-noafter-{label}", cases, profile=profile, repetitions=repetitions
            )
            _save_benchmark(bd, rec)
            return {
                "benchmark": rec["id"],
                "path": str(bd / f"{rec['id']}.json"),
                "profile": profile,
                "completed": rec["total"],
                "total": rec["total"],
                "partial": False,
                "elapsed_s": 5.0,
                "stopped_reason": None,
                "change_id": "",
                "cost": {"provider_calls": 4, "credits": "inconnu"},
                "summary": rec["summary"],
                **({"record": rec} if include_record else {}),
            }

        monkeypatch.setattr(kit, "run_benchmark", _fake_run_benchmark)
        r = kit.experiment(
            "brained_search",
            {"max_urls": 12},
            cases=_MIN_CASES,
            dry_run=False,
            max_provider_calls=20,
            reverse_order=False,
            accept_cost_increase=True,
        )
        assert r["ok"] is False, "pas de banc « after » → rien à garder"
        assert r["rolled_back"] is True, "échec de mesure → retour arrière"
        assert r["error"], r
        # exactement un effet enregistré, avec son erreur
        effects = kit._load_effects()
        assert len(effects) == 1, "un seul effet doit être consigné"
        assert effects[0]["rolled_back"] is True
        assert effects[0].get("error")


# ── plan par défaut, hold-out, compromis, complétude ─────────────────────────


class TestExperimentPlanAndHoldOut:
    def test_default_plan_takes_16_cases_and_a_hold_out(self, isolated_app):
        """Sans `cases` : 16 cas (8/8) quand le jeu les porte, plus de refus 5→8."""
        r = kit.experiment("brained_search", {"max_urls": 10})
        assert r["ok"] is True, r.get("refused")
        assert r["dry_run"] is True
        assert len(r["cases"]) == 16
        assert r["partition"]["split_source"] == "tags"
        assert (r["partition"]["train"], r["partition"]["holdout"]) == (8, 8)
        assert r["partition"]["hold_out"] is True
        assert r["tolerances"] == {}

    def test_default_plan_takes_8_cases_when_16_are_unavailable(
        self, isolated_app, monkeypatch
    ):
        """Moins de 16 cas disponibles : 8 au plus, jamais plus que disponible."""
        shipped = benchmark.load_cases(kit.benchmark_cases_path())[:10]
        monkeypatch.setattr(kit.benchmark, "load_cases", lambda path: list(shipped))
        r = kit.experiment("brained_search", {"max_urls": 10})
        assert r["ok"] is True, r.get("refused")
        assert len(r["cases"]) == 8
        # 8 cas planifiés → 4 de validation : pas de hold-out exploitable
        assert r["partition"]["hold_out"] is False

    def test_default_plan_refuses_with_the_real_available_count(
        self, isolated_app, monkeypatch
    ):
        """Moins de 8 cas disponibles : refus qui dit le vrai nombre."""
        shipped = benchmark.load_cases(kit.benchmark_cases_path())[:5]
        monkeypatch.setattr(kit.benchmark, "load_cases", lambda path: list(shipped))
        r = kit.experiment("brained_search", {"max_urls": 10})
        assert r["ok"] is False
        refused = " ".join(r.get("refused") or [""])
        assert "5 cas" in refused, refused
        assert len(r["available"]) == 5

    def test_repetitions_below_two_refused(self, isolated_app):
        """Un seul passage par cas ne mesure pas la dispersion."""
        r = kit.experiment("brained_search", {"max_urls": 10}, repetitions=1)
        assert r["ok"] is False
        assert "repetitions hors bornes (2 – 3)" in " ".join(r.get("refused") or [""])

    def test_invalid_tolerance_refused_before_any_run(self, isolated_app):
        """Une tolérance invalide coûte un refus, pas une exécution."""
        r = kit.experiment(
            "brained_search",
            {"max_urls": 10},
            dry_run=False,
            repetitions=2,
            tolerances={"claims_verified_ratio": 0.1},
        )
        assert r["ok"] is False
        assert "non tolérable" in " ".join(r.get("refused") or [""])
        benchmarks = kit.benchmarks_dir()
        assert not (benchmarks.iterdir() if benchmarks.is_dir() else [])

    def test_gain_on_tuning_only_is_not_kept(self, isolated_app, monkeypatch):
        """Gain limité à l'ajustement : la validation ne conclut pas → rollback.

        La médiane complète (8 cas à +3, 8 cas à 0) donne un « gain » : c'est
        exactement ce que la décision hors échantillon doit empêcher.
        """
        tuning, validation = _hold_out_cases()
        assert len(validation) >= 8
        _patch_arms(
            monkeypatch,
            [{}, {"delta_by_case": {case: 3.0 for case in tuning}}],
        )
        r = kit.experiment(
            "brained_search", {"max_urls": 10}, dry_run=False, max_provider_calls=40
        )
        assert r["validation"]["in_sample"] is False
        assert r["validation"]["decision_basis"] == "holdout"
        assert r["validation"]["holdout"]["verdict"] == "non concluant"
        assert r["verdict"] == "non concluant"
        assert r["kept"] is False
        assert r["rolled_back"] is True
        # la carte enregistrée reste la complète (son verdict, lui, dit « gain »)
        effect = kit._load_effects()[0]
        card = effect["verdict"]["card"]
        assert "per_category" in card
        # la carte enregistrée couvre **tous** les cas planifiés, pas le hold-out
        assert card["cases"] == 16
        assert len(effect["validation"]["holdout_cases"]) == 8

    def test_gain_on_both_sides_is_kept(self, isolated_app, monkeypatch):
        """Le même effet des deux côtés : validation et ajustement gagnent."""
        _patch_arms(monkeypatch, [{}, {"delta_urls": 3.0}])
        r = kit.experiment(
            "brained_search", {"max_urls": 10}, dry_run=False, max_provider_calls=40
        )
        assert r["validation"]["in_sample"] is False
        assert r["validation"]["decision_basis"] == "holdout"
        assert r["validation"]["holdout"]["verdict"] == "gain"
        assert r["validation"]["train"]["verdict"] == "gain"
        assert r["validation"]["verdicts"]["full"] == "gain"
        assert r["verdict"] == "gain"
        assert r["kept"] is True
        assert r["rolled_back"] is False

    def test_partial_after_arm_rolls_back_despite_favourable_metrics(
        self, isolated_app, monkeypatch
    ):
        """Bras coupé par un budget : jamais conservé, même si les métriques rient."""
        # appel 0 = avant, 1 = pilote (passe), 2 = reste du bras après (coupé)
        _patch_arms(monkeypatch, [{}, {}, {"delta_urls": 3.0}], partial_at=2)
        r = kit.experiment(
            "brained_search", {"max_urls": 10}, dry_run=False, max_provider_calls=40
        )
        assert r["kept"] is False
        assert r["rolled_back"] is True
        assert r["early_stopped"] is False
        assert r["verdict"] != "gain"
        assert "partiel" in str(r.get("error") or "")
        assert kit._load_effects()[0]["rolled_back"] is True


class TestExperimentTolerances:
    def test_tolerated_cost_with_quality_gain_is_kept(self, isolated_app, monkeypatch):
        """Latence +3 s bornée contre un gain de qualité mesuré : conservé."""
        _patch_arms(
            monkeypatch,
            [{"claims": 0.85}, {"claims": 0.95, "duration_s": 6.0}],
        )
        r = kit.experiment(
            "brained_search",
            {"max_urls": 10},
            dry_run=False,
            max_provider_calls=40,
            tolerances={"duration_s": 3.0},
        )
        assert r["ok"] is True, r.get("error") or r.get("refused")
        assert r["verdict"] == "gain"
        assert r["kept"] is True
        assert r["rolled_back"] is False
        assert r["tolerances"] == {"duration_s": 3.0}
        assert r["tolerated"] == ["duration_s"]
        effect = kit._load_effects()[0]
        assert effect["tolerated"] == ["duration_s"]
        assert effect["tolerances"] == {"duration_s": 3.0}
        assert effect["validation"]["in_sample"] in (True, False)

    def test_cost_beyond_the_tolerance_rolls_back(self, isolated_app, monkeypatch):
        """Latence +6 s pour une borne de 3 s : régression, rollback."""
        _patch_arms(
            monkeypatch,
            [{"claims": 0.85}, {"claims": 0.95, "duration_s": 9.0}],
        )
        r = kit.experiment(
            "brained_search",
            {"max_urls": 10},
            dry_run=False,
            max_provider_calls=40,
            tolerances={"duration_s": 3.0},
        )
        assert r["verdict"] == "regression"
        assert r["kept"] is False
        assert r["rolled_back"] is True
        assert r["tolerated"] == []

    def test_tolerated_cost_without_quality_gain_rolls_back(
        self, isolated_app, monkeypatch
    ):
        """Un volume en hausse ne rachète pas une latence tolérée."""
        _patch_arms(
            monkeypatch,
            [
                {"claims": 0.85, "delta_urls": 0.0},
                {"claims": 0.85, "delta_urls": 3.0, "duration_s": 6.0},
            ],
        )
        r = kit.experiment(
            "brained_search",
            {"max_urls": 10},
            dry_run=False,
            max_provider_calls=40,
            tolerances={"duration_s": 3.0},
        )
        assert r["verdict"] == "regression"
        assert r["kept"] is False
        assert r["rolled_back"] is True


class TestRunBenchmarkDiagnostics:
    def test_diagnostics_are_exposed_per_case(
        self, isolated_app, tmp_path, monkeypatch
    ):
        """``run_benchmark`` remonte les diagnostics des seules lignes qui en ont."""
        from brained_search.models import SearchResult, Trace

        monkeypatch.setattr(
            kit, "benchmark_cases_path", lambda: tmp_path / "benchmark_cases.json"
        )
        monkeypatch.setattr(kit, "benchmarks_dir", lambda: tmp_path / "benchmarks")
        benchmark.save_cases(
            kit.benchmark_cases_path(),
            [
                {
                    "id": "diag-case",
                    "category": "test",
                    "brief": "Une question assez longue pour passer le nettoyage.",
                    "expect": ["INSEE"],
                }
            ],
        )

        class _Fake:
            def research_sync(self, _request):
                return SearchResult(
                    search_id="s1",
                    passages=[],
                    trace=Trace(duration_s=1.0),
                    request={"sources": ["web"], "profile": "balanced"},
                )

        monkeypatch.setattr(kit, "_benchmark_orchestrator", lambda: _Fake())
        r = kit.run_benchmark(cases=["diag-case"], repetitions=1, max_seconds=60)
        assert r["completed"] == 1
        assert len(r["diagnostics"]) == 1
        diag = r["diagnostics"][0]
        assert diag["case"] == "diag-case"
        assert diag["repetition"] == 1
        assert "no_passages" in diag["diagnosis"]["signals"]
        assert "expected_missing" in diag["diagnosis"]["signals"]
        # C1 : le pipeline agrégé voyage avec la réponse
        assert r["pipeline"]["worst_cases"][0]["case"] == "diag-case"
        assert r["pipeline"]["worst_cases"][0]["cause"] == "aucun passage"
        assert isinstance(r["pipeline"]["stages"], dict)
        assert "pipeline" in r["summary"]


class TestPipelineFallback:
    def test_healthy_bank_falls_back_to_the_slowest_cases(self):
        """Sans diagnostic : les 3 cas les plus lents, cause « durée élevée »."""
        record = {
            "results": [
                {"case": "a", "repetition": 1, "duration_s": 2.0, "stages": {}},
                {"case": "b", "repetition": 1, "duration_s": 9.0, "stages": {}},
                {"case": "c", "repetition": 1, "duration_s": 5.0, "stages": {}},
                {"case": "d", "repetition": 1, "duration_s": 7.0, "stages": {}},
            ]
        }
        worst = kit._pipeline_report(record)["worst_cases"]
        assert [item["case"] for item in worst] == ["b", "d", "c"]
        assert {item["cause"] for item in worst} == {"durée la plus élevée"}
        assert {tuple(item["signals"]) for item in worst} == {("duration",)}


class TestManualCompareMinimum:
    """Un banc manuel ne décide pas sous 8 cas mesurés (garde-fou non exposé)."""

    def test_manual_compare_below_8_measured_cases_is_inconclusive(self, isolated_app):
        assert kit.DEFAULT_BENCH_CASES == benchmark.MIN_DECISION_CASES
        bd = kit.benchmarks_dir()
        small = _MIN_CASES[:4]
        b1 = _save_benchmark(bd, _make_benchmark_record("small-before", small))
        b2 = _save_benchmark(
            bd, _make_benchmark_record("small-after", small, delta_urls=3.0)
        )
        r = kit.compare_benchmarks(b1, b2)
        assert r["comparable"] is True
        assert r["verdict"] == "non concluant"
        assert r["measured_cases"] == 4
        assert r["min_cases"] == benchmark.MIN_DECISION_CASES
        # le refus de comparabilité reste un refus, pas un « non concluant »
        other = _save_benchmark(bd, _make_benchmark_record("other-cases", _MIN_CASES))
        assert kit.compare_benchmarks(b1, other)["comparable"] is False


class TestPipelineReport:
    """C1 : diagnostic agrégé (étapes, pires cas, cause) sans modèle."""

    def test_stage_medians_and_worst_cases(self):
        record = {
            "results": [
                {
                    "case": "a",
                    "repetition": 1,
                    "duration_s": 9.0,
                    "stages": {"web": 4.0, "synth": 5.0},
                    "metrics": {"duration_s": 9.0},
                    "diagnosis": {
                        "signals": ["no_passages", "errors"],
                        "errors": ["scrape 403"],
                    },
                },
                {
                    "case": "b",
                    "repetition": 1,
                    "duration_s": 3.0,
                    "stages": {"web": 2.0, "synth": 1.0},
                    "metrics": {"duration_s": 3.0},
                    "diagnosis": {"signals": ["expected_missing"]},
                },
                {
                    "case": "c",
                    "repetition": 1,
                    "duration_s": 2.0,
                    "stages": {"web": 2.0, "synth": 0.0},
                    "metrics": {"duration_s": 2.0},
                },
            ]
        }
        report = kit._pipeline_report(record)
        assert report["stages"] == {"synth": 1.0, "web": 2.0}
        causes = [(item["case"], item["cause"]) for item in report["worst_cases"]]
        # gravité d'abord : erreurs (scrape) > expected_missing ; pas de cas sain
        assert causes == [("a", "scraping"), ("b", "passages hors sujet")]

    def test_compare_benchmarks_exposes_pipeline_and_tolerances(self, isolated_app):
        """Le pipeline comparé et les bornes réelles de l'effet (E4)."""
        bd = kit.benchmarks_dir()
        before = _make_benchmark_record("pipe-before", _MIN_CASES)
        before["results"][0]["stages"] = {"web": 2.0}
        before["results"][0]["duration_s"] = 2.0
        after = _make_benchmark_record(
            "pipe-after", _MIN_CASES, duration_s=4.0, delta_urls=-2.0
        )
        after["results"][0]["stages"] = {"web": 5.0}
        after["results"][0]["duration_s"] = 5.0
        after["results"][0]["diagnosis"] = {
            "signals": ["expected_missing"],
            "errors": [],
        }
        after["change_id"] = "pipe-change"
        _save_benchmark(bd, before)
        _save_benchmark(bd, after)
        history_dir = kit.history_dir()
        history_dir.mkdir(parents=True, exist_ok=True)
        (history_dir / "v0001.json").write_text(
            json.dumps(
                {
                    "version": "v0001",
                    "at": kit._now(),
                    "kind": "apply",
                    "profile": "balanced",
                    "tool": "balanced",
                    "diff": {"max_urls": {"before": 8, "after": 10}},
                    "change_id": "pipe-change",
                    "reason": "artefact",
                    "applied": True,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        r = kit.compare_benchmarks(
            "pipe-before",
            "pipe-after",
            tolerances={"duration_s": 3.0},
            objective="claims_verified_ratio",
        )

        assert r["comparable"] is True, r.get("refused")
        assert set(r["pipeline"]["stages"]) == {"before", "after", "delta"}
        assert r["pipeline"]["worst_cases"], "une régression nette doit ressortir"
        worst = r["pipeline"]["worst_cases"][0]
        assert worst["case"] and "deltas" in worst
        # E4 : les bornes réellement appliquées sont enregistrées avec l'effet
        effect = kit._load_effects()[0]
        assert effect["tolerances"] == {"duration_s": 3.0}
        assert effect["tolerated"] == ["duration_s"] or effect["tolerated"] == []


class TestPilot:
    """C3 : le pilote arrête tôt, ne rejoue jamais un cas, ignore le hold-out."""

    def test_dry_run_shows_pilot_cases(self, isolated_app):
        r = kit.experiment("brained_search", {"max_urls": 10})
        assert r["pilot_cases"] == 4
        off = kit.experiment("brained_search", {"max_urls": 10}, pilot_cases=0)
        assert off["pilot_cases"] == 0

    def test_pilot_failure_stops_before_the_full_after_run(
        self, isolated_app, monkeypatch
    ):
        calls = _patch_arms(monkeypatch, [{}, {"delta_urls": -3.0}])
        r = kit.experiment(
            "brained_search", {"max_urls": 10}, dry_run=False, max_provider_calls=40
        )
        assert calls["i"] == 2, "le bras après complet ne doit pas être payé"
        assert r["early_stopped"] is True
        assert r["kept"] is False
        assert r["rolled_back"] is True
        assert r["verdict"] != "gain"
        assert r["pilot"]["severe"] == ["urls_selected"]
        assert r["validation"]["decision_basis"] == "pilot"
        assert r["validation"]["in_sample"] is True
        assert "aucune décision holdout" in r["validation"]["reason"]
        assert "pilot_card" in r["validation"]
        effect = kit._load_effects()[0]
        assert effect["early_stopped"] is True
        assert effect["pilot"]["reason"]

    def test_holdout_decision_exposes_its_evidence(self, isolated_app, monkeypatch):
        """C5 : la décision hold-out sort avec sa matière (IC, taille d'effet)."""
        _patch_arms(monkeypatch, [{}, {"delta_urls": 3.0}])
        r = kit.experiment(
            "brained_search", {"max_urls": 10}, dry_run=False, max_provider_calls=40
        )
        assert r["validation"]["decision_basis"] == "holdout"
        evidence = r["evidence"]
        assert evidence["basis"] == "holdout"
        row = evidence["metrics"]["urls_selected"]
        for key in ("bootstrap_ci", "effect_size", "intra_case_variance", "delta"):
            assert key in row, (key, sorted(row))
        effect = kit._load_effects()[0]
        assert effect["decision_basis"] == "holdout"
        assert effect["decision_metrics"]["urls_selected"] == row

    def test_pilot_never_includes_holdout_cases(self, isolated_app, monkeypatch):
        _, holdout = _hold_out_cases()
        _patch_arms(monkeypatch, [{}, {"delta_urls": -3.0}])
        r = kit.experiment(
            "brained_search", {"max_urls": 10}, dry_run=False, max_provider_calls=40
        )
        assert r["pilot"]["cases"]
        assert not (set(r["pilot"]["cases"]) & set(holdout))

    def test_pilot_time_budget_is_proportional(self, isolated_app, monkeypatch):
        """Le pilote ne peut pas consommer le temps du bras complet."""
        seen: list[dict[str, Any]] = []

        def _fake_run_benchmark(**kwargs: Any) -> dict[str, Any]:
            seen.append(dict(kwargs))
            bd = kit.benchmarks_dir()
            rec = _make_benchmark_record(
                f"budget-{kwargs['label']}-{len(seen)}",
                kwargs["cases"],
                profile=kwargs["profile"],
                repetitions=kwargs["repetitions"],
                **({"delta_urls": 3.0} if kwargs["label"] != "avant" else {}),
            )
            _save_benchmark(bd, rec)
            return {
                "benchmark": rec["id"],
                "path": "",
                "profile": kwargs["profile"],
                "completed": rec["total"],
                "total": rec["total"],
                "partial": False,
                "elapsed_s": 1.0,
                "stopped_reason": None,
                "change_id": "",
                "cost": {"provider_calls": 2, "credits": "inconnu"},
                "summary": rec["summary"],
                "record": rec,
            }

        monkeypatch.setattr(kit, "run_benchmark", _fake_run_benchmark)
        kit.experiment(
            "brained_search",
            {"max_urls": 10},
            dry_run=False,
            max_provider_calls=40,
            max_seconds=60,
        )
        by_label = {call["label"]: call for call in seen}
        assert by_label["avant"]["max_seconds"] == 60
        pilot, rest = by_label["pilote"], by_label["après"]
        # 4 cas pilotes sur 16 : le quart du budget, jamais tout
        assert pilot["max_seconds"] == 15.0
        assert pilot["max_seconds"] < 60
        assert rest["max_seconds"] == 60 - 1.0, "le reste garde le temps restant"
        assert pilot["max_provider_calls"] < by_label["avant"]["max_provider_calls"]

    def test_pilot_pass_merges_one_pass_per_case(self, isolated_app, monkeypatch):
        calls = _patch_arms(monkeypatch, [{}, {"delta_urls": 3.0}, {"delta_urls": 3.0}])
        r = kit.experiment(
            "brained_search", {"max_urls": 10}, dry_run=False, max_provider_calls=40
        )
        assert calls["i"] == 3, "avant, pilote, reste"
        assert r["early_stopped"] is False
        merged_id = r["pilot"]["merged_benchmark"]
        assert merged_id
        merged = kit._load_benchmark(merged_id)
        assert sorted(merged["cases"]) == sorted(r["cases"]), "tous les cas planifiés"
        counts: dict[str, int] = {}
        for row in merged["results"]:
            counts[row["case"]] = counts.get(row["case"], 0) + 1
        assert set(counts) == set(r["cases"])
        assert set(counts.values()) == {2}, "le pilote ne doit jamais être repayé"
        assert merged["summary"]["pipeline"]["stages"] is not None
        assert r["validation"]["decision_basis"] == "holdout"
