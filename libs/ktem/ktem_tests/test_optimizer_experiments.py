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
) -> dict[str, Any]:
    """Construit un enregistrement de banc que ``benchmark.compare`` peut lire.

    Les résultats contiennent deux cas × 2 répétitions, avec une métrique
    ``urls_selected`` décalée de ``delta_urls`` (positive = higher).
    """
    results = []
    for case in cases:
        for rep in (1, 2):
            base = 8.0 + delta_urls if rep == 1 else 8.0 + delta_urls + 0.5
            results.append(
                {
                    "case": case,
                    "category": "test",
                    "repetition": rep,
                    "metrics": {
                        "duration_s": 3.0,
                        "pages_failed": 0.0,
                        "urls_selected": base,
                        "passages": 5.0,
                        "claims_verified_ratio": None,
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
