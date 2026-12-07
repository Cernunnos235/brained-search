"""Tests de l'enregistrement des catégories SearXNG (pont ktem).

Les réglages de catégories sont lus à la construction d'un orchestrateur : le
cache doit donc être vidé après écriture pour que la GUI comme le serveur MCP
reprennent les nouveaux moteurs.
"""

import json

import pytest
from brained_search.categories import SEARCH_CATEGORIES
from ktem import brained_search_bridge as bridge


def test_saving_category_settings_drops_cached_orchestrators(tmp_path, monkeypatch):
    path = tmp_path / "category_engines.json"
    monkeypatch.setattr(bridge, "_category_settings_path", lambda: path)
    monkeypatch.setattr(bridge, "_orchestrators", {"user-1": (float("inf"), object())})

    engines = {category: ["google", "brave"] for category in SEARCH_CATEGORIES}
    providers: dict = {category: [] for category in SEARCH_CATEGORIES}
    providers["news"] = ["langsearch"]

    bridge.save_category_settings(engines, providers)

    assert bridge._orchestrators == {}
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["engines"]["news"] == ["google", "brave"]
    assert written["providers"]["news"] == ["langsearch"]


def test_a_category_without_engine_is_rejected_without_touching_the_cache(
    tmp_path, monkeypatch
):
    path = tmp_path / "category_engines.json"
    monkeypatch.setattr(bridge, "_category_settings_path", lambda: path)
    monkeypatch.setattr(bridge, "_orchestrators", {"user-1": (float("inf"), object())})

    engines = {category: ["google"] for category in SEARCH_CATEGORIES}
    engines["news"] = []

    with pytest.raises(ValueError, match="at least one engine"):
        bridge.save_category_settings(engines, {})

    assert not path.exists()
    assert bridge._orchestrators
