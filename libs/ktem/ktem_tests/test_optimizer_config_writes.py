"""Tests du cycle d'écriture des réglages par l'agent d'optimisation.

L'écriture est **autonome mais bornée** : proposition chiffrée, ``change_id``
lié à la configuration courante, application par le chemin validé
(``save_profile_settings``), sauvegarde versionnée avant écriture, relecture
après, et retour arrière refusé si quelqu'un a modifié les réglages entre-temps.

Couvre : refus des clés verrouillées et des valeurs hors bornes, refus d'un
``change_id`` périmé, accord explicite exigé quand les appels fournisseurs
augmentent alors qu'un fournisseur facturé est configuré, application relue,
sauvegarde, retour arrière, et refus d'écraser une modification concurrente.
"""

from __future__ import annotations

import copy
import json

import pytest
from brained_search.config import PROFILES
from ktem import brained_search_bridge as bridge
from ktem import optimizer_kit as kit

#: Instantané pris à l'import : chaque test repart des valeurs du code.
_ORIGINAL_PROFILES = {
    name: copy.deepcopy(dict(entry)) for name, entry in PROFILES.items()
}


def _restore_profiles() -> None:
    PROFILES.clear()
    PROFILES.update(copy.deepcopy(_ORIGINAL_PROFILES))


@pytest.fixture(autouse=True)
def isolated_app(tmp_path, monkeypatch):
    """Données de l'app, sauvegardes et profils isolés, sans fuite entre tests."""
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path / "app_data"))
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    for name in ("DECODO_API_KEY", "REEFAPI_API_KEY", "KEENABLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    _restore_profiles()
    yield tmp_path
    _restore_profiles()


def test_a_proposal_shows_the_diff_and_writes_nothing(isolated_app):
    proposal = kit.propose_config_change(
        "brained_search", {"max_urls": 10}, objective="lire plus de pages"
    )

    assert proposal["ok"] is True
    assert proposal["profile"] == "balanced"
    assert proposal["diff"]["max_urls"] == {
        "before": 8,
        "after": 10,
        "bounds": "1 – 50",
    }
    assert proposal["change_id"]
    assert PROFILES["balanced"]["max_urls"] == 8, "une proposition n'écrit rien"
    assert not bridge.profile_settings_path().is_file()


def test_locked_keys_unknown_keys_and_out_of_bounds_values_are_refused(isolated_app):
    proposal = kit.propose_config_change(
        "balanced",
        {
            "stage_share": {"search": 0.5},
            "locks": {"second_pass": True},
            "max_urls": 500,
            "reglage_inexistant": 3,
            "deadline_s": "vingt",
        },
    )

    assert proposal["ok"] is False
    refused = " ".join(proposal["refused"])
    assert "stage_share" in refused and "not modifiable" in refused
    assert "locks" in refused
    assert "out of bounds" in refused
    assert "unknown" in refused
    assert "deadline_s" in refused


def test_a_bool_never_accepts_the_string_false(isolated_app):
    """``bool("false")`` vaut ``True`` en Python : le piège est fermé ici."""
    refusal = kit.propose_config_change("balanced", {"synthesize": "false"})
    assert refusal["ok"] is True
    assert refusal["diff"]["synthesize"]["after"] is False


def test_applying_writes_once_backs_up_and_reads_the_value_back(isolated_app):
    proposal = kit.propose_config_change("balanced", {"max_urls": 12})
    applied = kit.apply_config_change(
        "balanced",
        {"max_urls": 12},
        proposal["change_id"],
        reason="élargir la lecture",
    )

    assert applied["ok"] is True, applied
    assert applied["reread"]["max_urls"]["matched"] is True
    assert PROFILES["balanced"]["max_urls"] == 12
    payload = json.loads(bridge.profile_settings_path().read_text(encoding="utf-8"))
    assert payload["profiles"]["brained_search"] == {"max_urls": 12}

    # une version par changement appliqué : ouverte avant l'écriture, complétée
    # avec la valeur relue et l'empreinte du fichier après
    backups = kit.list_config_backups()
    assert backups["count"] == 1
    latest = backups["backups"][0]
    assert latest["applied"] is True
    assert latest["version"] == applied["backup"]
    assert latest["diff"]["max_urls"]["after"] == 12
    assert (kit.history_dir() / f"{applied['backup']}.json").is_file()

    # `effective_config` voit la surcharge et sa provenance
    effective = kit.effective_config()
    assert effective["profiles"]["balanced"]["values"]["max_urls"] == {
        "value": 12,
        "source": "surcharge",
        "editable": True,
        "bounds": "1 – 50",
    }


def test_a_stale_change_id_is_refused(isolated_app):
    proposal = kit.propose_config_change("balanced", {"max_urls": 9})
    bridge.save_profile_settings(None, {"brained_search": {"rag_top_k": 20}})

    applied = kit.apply_config_change(
        "balanced", {"max_urls": 9}, proposal["change_id"]
    )

    assert applied["ok"] is False
    assert "périmé" in " ".join(applied["refused"])
    assert PROFILES["balanced"]["max_urls"] == 8


def test_raising_provider_calls_needs_an_explicit_agreement(isolated_app, monkeypatch):
    monkeypatch.setenv("DECODO_API_KEY", "sk-decodo-secret")
    proposal = kit.propose_config_change("balanced", {"results_per_query": 40})
    assert proposal["cost_rise"] == ["results_per_query"]
    assert proposal["paid_configured"] == ["decodo"]
    assert any("unknown" in warning for warning in proposal["warnings"])

    refused = kit.apply_config_change(
        "balanced", {"results_per_query": 40}, proposal["change_id"]
    )
    assert refused["ok"] is False
    assert "accept_cost_increase" in " ".join(refused["refused"])
    assert PROFILES["balanced"]["results_per_query"] == 24

    accepted = kit.apply_config_change(
        "balanced",
        {"results_per_query": 40},
        proposal["change_id"],
        accept_cost_increase=True,
    )
    assert accepted["ok"] is True, accepted
    assert PROFILES["balanced"]["results_per_query"] == 40


def test_rollback_restores_the_previous_values(isolated_app):
    proposal = kit.propose_config_change("balanced", {"max_urls": 14, "rag_top_k": 5})
    applied = kit.apply_config_change(
        "balanced", {"max_urls": 14, "rag_top_k": 5}, proposal["change_id"]
    )
    assert applied["ok"] is True

    rolled = kit.rollback_config_change(applied["backup"])

    assert rolled["ok"] is True, rolled
    assert PROFILES["balanced"]["max_urls"] == 8
    assert PROFILES["balanced"]["rag_top_k"] == 15
    assert rolled["reread"]["max_urls"]["effective"] == 8


def test_rollback_refuses_to_overwrite_someone_elses_change(isolated_app):
    proposal = kit.propose_config_change("balanced", {"max_urls": 14})
    applied = kit.apply_config_change(
        "balanced", {"max_urls": 14}, proposal["change_id"]
    )

    # un humain change un réglage dans l'interface, après l'application
    bridge.save_profile_settings(None, {"brained_search": {"deadline_s": 120.0}})

    refused = kit.rollback_config_change(applied["backup"])
    assert refused["ok"] is False
    assert "changé depuis" in " ".join(refused["refused"])
    assert PROFILES["balanced"]["max_urls"] == 14, "rien n'a été écrasé"

    forced = kit.rollback_config_change(applied["backup"], force=True)
    assert forced["ok"] is True
    assert PROFILES["balanced"]["max_urls"] == 8


def test_an_unknown_profile_is_refused(isolated_app):
    proposal = kit.propose_config_change("turbo", {"max_urls": 9})
    assert proposal["ok"] is False
    assert "unknown profile" in " ".join(proposal["refused"])
