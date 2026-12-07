"""Tests du profil de l'onglet Recherche unifiée.

L'onglet propose les trois outils de recherche sous leur nom
(``fast_search``, ``brained_search``, ``deep_brained_search``) et pré-remplit
les curseurs avec **leurs** valeurs. Ce que l'outil n'expose pas est verrouillé
par l'interface : ``Query variants`` hors ``deep_brained_search``,
``Targeted second web pass`` pour ``fast_search`` et ``deep_brained_search``, et
``Output format`` imposé aux extraits par ``fast_search`` (aucune synthèse
sum_LLM).
"""

import copy

import pytest
from brained_search.config import PROFILES
from ktem.pages import brained_search as page

#: Instantané pris à l'import (avant tout test) : chaque test repart des
#: valeurs du code, et les réglages appliqués par l'appli (``profiles.json``
#: réel, appliqué quand la construction de l'interface le lit) ne fuient pas
#: ici.
_ORIGINAL_PROFILES = {
    name: copy.deepcopy(dict(entry)) for name, entry in PROFILES.items()
}


@pytest.fixture(autouse=True)
def restore_profiles():
    yield
    PROFILES.clear()
    PROFILES.update(copy.deepcopy(_ORIGINAL_PROFILES))


# Ordre des sorties de ``_profile_limits`` (voir ``on_register_events``).
MAX_URLS, MAX_PASSAGES, MAX_TOKENS, DEADLINE, RESULTS, VARIANTS = range(6)
RAG_TOP_K, SECOND_PASS, PER_URL, OUTPUT = range(6, 10)


def _limits(profile: str) -> tuple[dict, ...]:
    return page.BrainedSearchPage._profile_limits(profile)


def test_the_radio_offers_the_three_tool_names():
    labels = [label for label, _value in page.PROFILE_CHOICES]
    values = [value for _label, value in page.PROFILE_CHOICES]
    assert labels == ["fast_search", "brained_search", "deep_brained_search"]
    assert values == labels


def test_fast_search_presets_match_the_tool():
    updates = _limits("fast_search")
    fast = PROFILES["fast"]
    assert updates[MAX_URLS]["value"] == fast["max_urls"] == 8
    assert updates[MAX_PASSAGES]["value"] == fast["max_passages"] == 26
    assert updates[MAX_TOKENS]["value"] == fast["max_tokens"] == 42_000
    assert updates[DEADLINE]["value"] == fast["deadline_s"] == 29.0
    assert updates[RESULTS]["value"] == fast["results_per_query"] == 24
    assert updates[RAG_TOP_K]["value"] == fast["rag_top_k"] == 15
    assert updates[PER_URL]["value"] == fast["max_passages_per_url"] == 4
    # ce que fast_search ne fait pas : variantes, second tour, synthèse
    assert updates[VARIANTS]["value"] == 0
    assert updates[VARIANTS]["interactive"] is False
    assert updates[SECOND_PASS]["value"] is False
    assert updates[SECOND_PASS]["interactive"] is False
    assert updates[OUTPUT]["value"] == "extracts"
    assert updates[OUTPUT]["interactive"] is False


def test_brained_search_presets_match_the_tool():
    updates = _limits("brained_search")
    balanced = PROFILES["balanced"]
    assert updates[MAX_URLS]["value"] == balanced["max_urls"] == 8
    assert updates[MAX_PASSAGES]["value"] == balanced["max_passages"] == 32
    assert updates[DEADLINE]["value"] == balanced["deadline_s"] == 75.0
    assert updates[VARIANTS]["value"] == 0
    assert updates[VARIANTS]["interactive"] is False
    # l'outil expose second_pass : la case reste modifiable
    assert updates[SECOND_PASS]["value"] is False
    assert updates[SECOND_PASS]["interactive"] is True
    assert updates[OUTPUT]["value"] == "synthesis"
    assert updates[OUTPUT]["interactive"] is True


def test_deep_brained_search_presets_match_the_tool():
    updates = _limits("deep_brained_search")
    deep = PROFILES["extended"]
    assert updates[MAX_URLS]["value"] == deep["max_urls"] == 10
    assert updates[MAX_PASSAGES]["value"] == deep["max_passages"] == 60
    assert updates[DEADLINE]["value"] == deep["deadline_s"] == 135.0
    assert updates[VARIANTS]["value"] == deep["query_variants"] == 3
    assert updates[VARIANTS]["interactive"] is True
    assert updates[SECOND_PASS]["value"] is True
    assert updates[SECOND_PASS]["interactive"] is False


def test_profile_short_keys_still_resolve():
    """Les clés internes (MCP, agents du chat) donnent les mêmes valeurs."""
    for short, tool in (
        ("fast", "fast_search"),
        ("balanced", "brained_search"),
        ("extended", "deep_brained_search"),
    ):
        assert _limits(short) == _limits(tool)


def test_keyword_sets_are_capped_like_the_tool():
    sets = [["un"], ["deux"], ["trois"], ["quatre"]]
    kept, warning = page.limit_profile_keyword_sets(sets, "fast_search")
    assert kept == [["un"], ["deux"], ["trois"]]
    assert warning and "fast_search" in warning

    kept, warning = page.limit_profile_keyword_sets(sets, "brained_search")
    assert kept == [["un"], ["deux"], ["trois"]]
    assert warning

    kept, warning = page.limit_profile_keyword_sets(sets, "deep_brained_search")
    assert kept == sets
    assert warning is None
