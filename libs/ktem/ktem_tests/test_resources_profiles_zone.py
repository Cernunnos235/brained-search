"""Tests de l'onglet « MCP tools » : sélection, et exports par outil.

Les réglages des outils ne sont plus dans cet onglet (demande de la 22ᵉ
passe) : ils se règlent dans « Unified search » et deviennent effectifs pour
le MCP via ``profiles.json``. Il reste la sélection par cochage, l'export de
la sélection, et un fichier par outil — qui embarque les réglages en
vigueur des outils de recherche.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import pytest
from brained_search.config import PROFILES

from ktem.pages import resources


class FakeIndexManager:
    indices: list = []


def _build_tab(data_dir: Path) -> resources.ResourcesTab:
    from theflow.settings import settings as flowsettings

    flowsettings.KH_APP_DATA_DIR = str(data_dir)
    app = SimpleNamespace(f_user_management=False, index_manager=FakeIndexManager())
    with gr.Blocks():
        return resources.ResourcesTab(app)


@pytest.fixture
def tab(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    return _build_tab(tmp_path)


#: Instantané pris à l'import (avant tout test) : chaque test repart des
#: valeurs du code, et ses surcharges ne fuient pas dans les autres.
_ORIGINAL_PROFILES = {
    name: copy.deepcopy(dict(entry)) for name, entry in PROFILES.items()
}


@pytest.fixture(autouse=True)
def restore_profiles():
    yield
    PROFILES.clear()
    PROFILES.update(copy.deepcopy(_ORIGINAL_PROFILES))


def test_no_tool_settings_left_in_the_tab(tab):
    """Les réglages des outils ont quitté cet onglet (ni champs, ni bouton)."""
    assert not hasattr(tab, "profile_fields")
    assert not hasattr(tab, "btn_profiles_apply")
    assert not hasattr(tab, "profile_default_checks")
    # la sélection et les exports restent
    assert len(tab.mcp_tool_checkboxes) == len(resources.MCP_TOOL_LABELS)
    assert tab.btn_tool_files_save is not None


def test_save_tool_files_writes_one_file_per_tool_with_settings(tab, tmp_path):
    status = tab.save_tool_files()

    tools_dir = tmp_path / "saves" / "tools"
    written = sorted(path.name for path in tools_dir.glob("*.json"))
    assert written == sorted(f"{tool}.json" for tool in resources.MCP_TOOL_LABELS)
    payload = json.loads((tools_dir / "get_source.json").read_text(encoding="utf-8"))
    assert payload["data"]["tool"] == "get_source"
    assert "enabled" in payload["data"]
    assert "settings" not in payload["data"], "pas un outil de recherche"

    # les outils de recherche embarquent leurs réglages en vigueur
    search = json.loads(
        (tools_dir / "deep_brained_search.json").read_text(encoding="utf-8")
    )
    assert search["data"]["settings"]["max_urls"] == PROFILES["extended"]["max_urls"]
    assert search["data"]["settings"]["deadline_s"] == 135.0

    # et l'état global des réglages est exporté avec le défaut
    settings_dump = json.loads(
        (tmp_path / "saves" / "tool_settings.json").read_text(encoding="utf-8")
    )
    assert set(settings_dump["data"]["profiles"]) == set(resources.SEARCH_TOOLS)
    assert settings_dump["data"]["default"] in (None, "brained_search")
    assert "never read back" in status
