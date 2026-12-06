"""Sélection des outils MCP dynamiques (``plugin_<name>``) côté ktem.

La sélection GUI (``mcp_tools.json``) doit s'appliquer **aussi** aux outils de
plugins : sélection « tous » (``None``) expose tous les plugins actifs, une
sélection explicite ne laisse passer que ses entrées ``plugin_…``.
"""

from __future__ import annotations

from ktem.mcp import server as mcp_server


def test_none_selection_means_all_plugin_tools(monkeypatch):
    monkeypatch.setattr(mcp_server, "selected_tools", lambda: None)

    assert mcp_server.selected_plugin_tools() is None


def test_explicit_selection_keeps_only_plugin_entries():
    assert mcp_server.selected_plugin_tools(
        {"brained_search", "plugin_demo", "settings"}
    ) == {"plugin_demo"}
    assert mcp_server.selected_plugin_tools(set()) == set()


def test_selection_is_read_only_once(monkeypatch):
    calls = []

    def fake_selected_tools():
        calls.append(True)
        return None

    monkeypatch.setattr(mcp_server, "selected_tools", fake_selected_tools)

    mcp_server.selected_plugin_tools()

    assert calls == [True]


def test_available_plugin_tools_delegates_to_the_socle(monkeypatch):
    import brained_search.mcp_server as socle

    monkeypatch.setattr(
        socle, "plugin_tool_names", lambda *args, **kwargs: ["plugin_demo"]
    )

    assert mcp_server.available_plugin_tools() == ["plugin_demo"]


def test_fixed_selection_drops_plugin_names():
    assert mcp_server.selected_fixed_tools(None) is None
    assert mcp_server.selected_fixed_tools(
        {"brained_search", "plugin_demo", "settings"}
    ) == {"brained_search", "settings"}
    assert mcp_server.selected_fixed_tools({"plugin_demo"}) == set()
