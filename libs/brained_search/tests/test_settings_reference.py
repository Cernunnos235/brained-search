"""La référence des réglages suit le code, et ne fuit aucun secret.

Deux dérives sont possibles et coûteuses : un document qui cite un réglage qui
n'existe plus, et une valeur secrète recopiée dans un tableau lisible par un
modèle. Ces tests échouent dans les deux cas.
"""

from __future__ import annotations

from pathlib import Path

from brained_search import settings_reference as ref
from brained_search.config import PROFILE_OVERRIDE_KEYS, PROFILES
from brained_search.models import SearchOptions

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs" / "reglages-reference.md"


def test_every_profile_key_is_described():
    """Une clé de profil sans effet documenté passerait inaperçue."""
    for profile in PROFILES:
        described = {item["name"] for item in ref.profile_settings_catalog(profile)}
        documented = set(ref.PROFILE_KEY_EFFECTS) | set(ref.CODE_ONLY_KEYS)
        assert described <= documented, profile


def test_every_editable_key_has_bounds_and_every_code_key_is_locked():
    for name, rule in PROFILE_OVERRIDE_KEYS.items():
        assert rule[1] <= rule[2], name
        row = next(
            item
            for item in ref.profile_settings_catalog("balanced")
            if item["name"] == name
        )
        assert row["editable"] is True
        assert row["bounds"] == f"{ref._number(rule[1])} – {ref._number(rule[2])}"

    for item in ref.code_only_settings("extended"):
        assert item["editable"] is False
        assert item["effect"], item["name"]


def test_a_secret_option_is_named_but_never_valued():
    catalog = {item["name"]: item for item in ref.request_settings_catalog()}
    assert "anysearch_api_key" in catalog
    assert catalog["anysearch_api_key"]["secret"] is True
    assert catalog["anysearch_api_key"]["default"] == "secret"
    assert "max_urls" in catalog and catalog["max_urls"]["secret"] is False
    # chaque champ de SearchOptions est décrit, sans exception
    assert set(catalog) == set(SearchOptions.model_fields)


def test_effective_profile_reports_provenance_and_rejects_unknown_keys():
    effective = ref.effective_profile(
        "brained_search", {"brained": {"max_urls": 3, "inconnu": 1}}
    )
    assert effective["profile"] == "balanced"
    assert effective["values"]["max_urls"]["value"] == 8
    # une valeur hors du fichier appliqué n'est pas présentée comme appliquée
    assert effective["rejected_overrides"] == []
    assert effective["code_only"]["stage_share"] == {
        "search": 0.16,
        "select": 0.12,
        "scrape": 0.30,
    }

    # une surcharge identique à la valeur appliquée : provenance « surcharge »
    same = ref.effective_profile(
        "balanced", {"balanced": {"max_urls": PROFILES["balanced"]["max_urls"]}}
    )
    assert same["values"]["max_urls"]["source"] == "surcharge"

    # un fichier écrit mais pas encore relu ne se présente pas comme appliqué
    pending = ref.effective_profile("balanced", {"balanced": {"max_urls": 12}})
    assert pending["values"]["max_urls"]["source"] == "surcharge non appliquée"
    assert pending["values"]["max_urls"]["pending"] == 12


def test_the_committed_reference_matches_the_code():
    """Le fichier commité est celui que rend le code (pas d'édition à la main)."""
    assert DOC.is_file(), "lancer `python scripts/generate_settings_reference.py`"
    committed = ref.normalize_markdown(DOC.read_text(encoding="utf-8"))
    assert committed == ref.normalize_markdown(ref.render_markdown())


def test_the_reference_names_every_provider_and_its_variable():
    markdown = ref.render_markdown()
    for item in ref.PROVIDERS:
        assert f"| {item['name']} |" in markdown
        assert f"`{item['env']}`" in markdown
    # les garde-fous sont rappelés : ils ne se règlent pas
    assert "robots.txt" in markdown


def test_the_fingerprint_changes_when_a_profile_changes(monkeypatch):
    before = ref.settings_fingerprint()
    monkeypatch.setitem(PROFILES["balanced"], "max_urls", 9)
    assert ref.settings_fingerprint() != before
