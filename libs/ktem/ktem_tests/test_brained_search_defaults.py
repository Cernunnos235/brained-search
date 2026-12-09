"""Tests de « Recharger les défauts » dans « Save & load the settings ».

Le bouton remet le formulaire dans son état de premier chargement : limites du
profil sélectionné (``config.PROFILES``, donc les délais de 29 / 87 / 159 s) et
valeurs de construction des autres champs. Ce qui doit rester vrai : les clés
d'API saisies sont conservées (un secret n'a pas de défaut) et le message dit
combien de réglages ont été restaurés.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

from brained_search.config import PROFILES
from ktem.pages.brained_search import (
    KEPT_FIELDS,
    PROFILE_LIMIT_FIELDS,
    SAVE_FIELD_COMPONENTS,
    SECRET_FIELDS,
    BrainedSearchPage,
)

#: Valeurs de construction : celles du code, pas celles de l'utilisateur.
_DEFAULTS = {name: f"défaut-{name}" for name in SAVE_FIELD_COMPONENTS}
_DEFAULTS.update(
    {
        "deadline": 29,
        "max_urls": 4,
        "max_passages": 26,
        "max_tokens": 42_000,
        "results_per_query": 24,
        "rag_top_k": 15,
        "max_passages_per_url": 4,
        "brief": "",
        "max_page_bytes": 2_000_000,
    }
)


def _page(profile: str = "deep_brained_search") -> SimpleNamespace:
    """Page minimale : le callback testé, lié à un objet nu."""
    page = SimpleNamespace(
        profile=SimpleNamespace(value=profile),
        _form_default_values=dict(_DEFAULTS),
        _plugin_default_values={},
    )
    for name in ("_reload_settings_defaults", "_plugin_setting_components"):
        setattr(page, name, types.MethodType(getattr(BrainedSearchPage, name), page))
    page._profile_limits = BrainedSearchPage._profile_limits
    return page


def test_profile_limit_fields_cover_the_whole_profile_form():
    """La constante suit ``_profile_limits`` : dix sorties, dans l'ordre."""
    assert len(PROFILE_LIMIT_FIELDS) == len(
        BrainedSearchPage._profile_limits("brained_search")
    )
    assert set(PROFILE_LIMIT_FIELDS) <= set(SAVE_FIELD_COMPONENTS)


def test_secret_fields_are_the_api_keys():
    assert "decodo_api_key" in SECRET_FIELDS
    assert "langsearch_api_key" in SECRET_FIELDS
    assert "deadline" not in SECRET_FIELDS


def test_the_form_returns_to_the_profile_limits_and_build_values():
    page = _page()
    message, *updates = page._reload_settings_defaults("deep_brained_search")
    by_name = dict(zip(SAVE_FIELD_COMPONENTS, updates))

    deep = PROFILES["extended"]
    assert by_name["deadline"]["value"] == deep["deadline_s"] == 159.0
    assert by_name["max_urls"]["value"] == deep["max_urls"]
    assert by_name["max_passages"]["value"] == deep["max_passages"]
    assert by_name["output"]["value"] == "synthesis"
    # hors limites : la valeur de construction, pas l'état courant
    assert by_name["max_page_bytes"]["value"] == _DEFAULTS["max_page_bytes"]
    assert by_name["brief"]["value"] == ""
    assert "défauts rechargés" in message.lower()
    assert "deep_brained_search" in message


def test_brained_search_gets_its_own_deadline():
    page = _page("brained_search")
    message, *updates = page._reload_settings_defaults("brained_search")
    by_name = dict(zip(SAVE_FIELD_COMPONENTS, updates))
    assert by_name["deadline"]["value"] == PROFILES["balanced"]["deadline_s"] == 87.0
    assert by_name["query_variants"]["interactive"] is False


def test_api_keys_and_the_selected_profile_are_left_alone():
    page = _page()
    message, *updates = page._reload_settings_defaults("brained_search")
    by_name = dict(zip(SAVE_FIELD_COMPONENTS, updates))
    for name in KEPT_FIELDS:
        assert "value" not in by_name[name], name
    # les limites rechargées sont celles du profil resté sélectionné
    assert by_name["deadline"]["value"] == PROFILES["balanced"]["deadline_s"]
    assert "clés d'api" in message.lower()


def test_every_field_is_updated_once_in_save_order():
    page = _page()
    _message, *updates = page._reload_settings_defaults("brained_search")
    assert len(updates) == len(SAVE_FIELD_COMPONENTS)
