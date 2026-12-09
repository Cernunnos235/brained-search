"""``rag_search`` est décoché par défaut dans Resources → MCP tools.

Sans ``mcp_tools.json`` ni ``BRAINED_MCP_TOOLS``, l'endpoint hébergé (et la
boîte à outils des agents du Chat, qui partage ``build_mcp_server``) expose
tous les outils fixes **sauf** ``rag_search`` : la recherche documentaire sur
les index internes reste un geste explicite. Une sélection qui le contient
l'expose normalement, et les outils de plugins ne changent pas de défaut.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import gradio as gr
import pytest
from brained_search.mcp_server import ALL_TOOLS
from ktem.mcp import server as mcp_server
from ktem.pages import resources


@pytest.fixture(autouse=True)
def no_selection_file(tmp_path, monkeypatch):
    """Dossier de données isolé, sans ``mcp_tools.json`` ni variable d'env."""
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("BRAINED_MCP_TOOLS", raising=False)
    monkeypatch.delenv("BRAINDED_MCP_TOOLS", raising=False)
    return tmp_path


def test_default_selection_is_every_tool_but_rag_search():
    assert mcp_server.default_tools() == set(ALL_TOOLS) - {"rag_search"}
    assert "rag_search" in ALL_TOOLS, "l'outil reste exposable s'il est coché"


def test_tool_enabled_follows_the_default_then_the_selection():
    assert mcp_server.tool_enabled("rag_search", None) is False
    assert mcp_server.tool_enabled("brained_search", None) is True
    assert mcp_server.tool_enabled("rag_search", {"rag_search"}) is True
    assert mcp_server.tool_enabled("rag_search", {"brained_search"}) is False


def test_build_mcp_server_exposes_the_default_selection(monkeypatch):
    import brained_search.mcp_server as socle
    import ktem.brained_search_bridge as bridge

    captured = {}

    def fake_create_server(orchestrator, tools=None, plugin_tools=None, **kwargs):
        captured["tools"] = tools
        captured["plugin_tools"] = plugin_tools
        return "server"

    monkeypatch.setattr(bridge, "get_orchestrator", lambda app, user: "orchestrator")
    monkeypatch.setattr(socle, "create_server", fake_create_server)

    assert mcp_server.build_mcp_server(SimpleNamespace()) == "server"
    assert captured["tools"] == set(ALL_TOOLS) - {"rag_search"}
    # les outils de plugins gardent leur défaut : tous les plugins actifs
    assert captured["plugin_tools"] is None


def test_explicit_selection_keeps_rag_search(monkeypatch, no_selection_file):
    (no_selection_file / "mcp_tools.json").write_text(
        json.dumps({"tools": ["rag_search", "plugin_demo"]}), encoding="utf-8"
    )
    import brained_search.mcp_server as socle
    import ktem.brained_search_bridge as bridge

    captured = {}

    def fake_create_server(orchestrator, tools=None, plugin_tools=None, **kwargs):
        captured["tools"] = tools
        captured["plugin_tools"] = plugin_tools
        return "server"

    monkeypatch.setattr(bridge, "get_orchestrator", lambda app, user: "orchestrator")
    monkeypatch.setattr(socle, "create_server", fake_create_server)

    mcp_server.build_mcp_server(SimpleNamespace())
    assert captured["tools"] == {"rag_search"}
    assert captured["plugin_tools"] == {"plugin_demo"}


def _build_tab() -> resources.ResourcesTab:
    app = SimpleNamespace(f_user_management=False, index_manager=SimpleNamespace())
    with gr.Blocks():
        return resources.ResourcesTab(app)


def _checked(tab) -> dict:
    return {
        tool: checkbox.value
        for tool, checkbox in zip(resources.MCP_TOOL_LABELS, tab.mcp_tool_checkboxes)
    }


def test_the_tab_unticks_rag_search_by_default():
    checked = _checked(_build_tab())

    assert checked["rag_search"] is False
    assert [tool for tool, on in checked.items() if not on] == ["rag_search"]


def test_the_tab_shows_a_saved_selection(no_selection_file):
    (no_selection_file / "mcp_tools.json").write_text(
        json.dumps({"tools": ["rag_search", "get_source"]}), encoding="utf-8"
    )

    tab = _build_tab()
    checked = _checked(tab)
    assert checked["rag_search"] is True
    assert checked["get_source"] is True
    assert checked["brained_search"] is False
    # « Apply » puis réalignement : même état relu depuis le fichier
    assert [item["value"] for item in tab.show_tools_selection()] == list(
        checked.values()
    )


def test_saved_tool_files_follow_the_default(no_selection_file, monkeypatch):
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(
        flowsettings, "BRAINED_SAVES_DIR", str(no_selection_file / "saves")
    )
    tab = _build_tab()
    tab.save_tool_files()

    payload = json.loads(
        (no_selection_file / "saves" / "tools" / "rag_search.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["data"]["enabled"] is False
    other = json.loads(
        (no_selection_file / "saves" / "tools" / "get_source.json").read_text(
            encoding="utf-8"
        )
    )
    assert other["data"]["enabled"] is True
