"""Tests du « Autoriser et tester » : un clic autorise et exécute un test.

L'accord humain reste strictement hors de la conversation : l'interface émet le
jeton puis le consomme immédiatement (aucun jeton réutilisable ne traîne), et le
test tourne toujours dans le bac à sable isolé (``services=None``). Ces tests
vérifient le flux de bout en bout, le réseau ponctuel, et que rien n'active le
plugin ni ne modifie l'allowlist.

Aucun réseau : le plugin de test est déterministe et n'utilise que son contexte.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import gradio as gr
import pytest
from ktem.pages import resources as resources_module
from ktem.utils import plugins as plugin_api

PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "both"

    async def search(self, ctx):
        return PluginOutput(data={{"brief": ctx.brief}})
"""


@pytest.fixture
def plugins_root(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    root = tmp_path / "brained_plugins"
    root.mkdir()
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS_DIR", str(root))
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS", "")
    monkeypatch.delenv("BRAINDED_PIPELINE_PLUGINS", raising=False)
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path / "app_data"))
    return root


def _create(root, name: str = "demo") -> None:
    plugin_api.create_plugin(root, name, "output", "both", template="data")
    plugin_api.write_plugin_file(root, name, "plugin.py", PLUGIN.format(name=name))


def _authorizations(root):
    path = root.parent / "saves" / plugin_api.AUTHORIZATION_FILE_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def test_one_click_runs_the_test_and_leaves_no_reusable_token(plugins_root):
    _create(plugins_root)
    assert _authorizations(plugins_root) == {}

    verdict = plugin_api.authorize_and_test_plugin(
        plugins_root, "demo", "un brief", [["python"]], ["fr"]
    )

    assert verdict["ok"] is True, verdict["error"]
    assert verdict["authorization_used"] is True
    assert verdict["plugin"] == "demo"
    assert verdict["test_state"] == "tested"
    assert verdict["error"] == ""
    result = verdict["result"]
    assert result["sandbox"]["isolated"] is True
    assert result["sandbox"]["network"] == "blocked"
    # le jeton est consommé immédiatement : aucun jeton *utilisable* ne reste
    # (les enregistrements consommés restent pour l'audit, marqués used_at)
    remaining = _authorizations(plugins_root)
    assert remaining, "l'émission a laissé une trace"
    assert all(
        record.get("used_at") for record in remaining.values()
    ), "tout jeton restant est consommé, donc inutilisable"
    # le plugin reste désactivé, l'allowlist vide
    state = plugin_api.safe_dashboard_state(plugins_root)
    entry = plugin_api.find_plugin(state, "demo")
    assert entry["enabled"] is False and entry["active"] is False


def test_one_click_with_network_opens_it_for_that_test_only(plugins_root):
    _create(plugins_root)
    assert plugin_api.describe_plugins(plugins_root)[0]["network"] is False

    verdict = plugin_api.authorize_and_test_plugin(
        plugins_root,
        "demo",
        "un brief",
        [["python"]],
        ["fr"],
        allow_network=True,
    )

    assert verdict["ok"] is True, verdict["error"]
    assert verdict["allow_network"] is True
    assert verdict["result"]["sandbox"]["network"] == "granted"
    # le manifeste n'est pas modifié
    assert plugin_api.describe_plugins(plugins_root)[0]["network"] is False


def test_a_failed_validation_consumes_nothing_and_never_activates(plugins_root):
    _create(plugins_root)
    # syntaxe valide, contrat incomplet : `search` manque
    plugin_api.write_plugin_file(
        plugins_root,
        "demo",
        "plugin.py",
        "class Plugin:\n    name = 'demo'\n",
    )

    verdict = plugin_api.authorize_and_test_plugin(
        plugins_root, "demo", "un brief", [["python"]], []
    )

    assert verdict["ok"] is False
    assert "validation statique" in verdict["error"]
    assert verdict["authorization_used"] is False
    # rien n'est activé, l'allowlist est vide
    state = plugin_api.safe_dashboard_state(plugins_root)
    entry = plugin_api.find_plugin(state, "demo")
    assert entry["enabled"] is False and entry["active"] is False


def test_the_ui_handler_renders_a_verdict_without_a_token(plugins_root, monkeypatch):
    """Le handler « Autoriser et tester » de l'onglet rend un verdict en français."""
    _create(plugins_root)
    seen: dict = {}

    def fake(root, name, brief, sets, langs, *, allow_network=False):
        seen.update(allow_network=allow_network)
        return {
            "ok": True,
            "plugin": name,
            "authorization_used": True,
            "allow_network": allow_network,
            "result": {
                "ok": True,
                "name": name,
                "duration_ms": 3.5,
                "output": {"hits": 2},
                "errors": [],
                "sandbox": {
                    "isolated": True,
                    "network": "granted" if allow_network else "blocked",
                    "environment": "epure",
                },
            },
            "test_state": "tested",
            "duration_ms": 4.0,
            "error": "",
        }

    monkeypatch.setattr(plugin_api, "authorize_and_test_plugin", fake)
    tab = object.__new__(resources_module.ResourcesTab)
    tab._plugin_root_value = lambda: str(plugins_root)

    message = tab.authorize_and_test_plugin(
        "demo", "un brief", "python, version\njournal", "fr, en", True
    )

    assert "testé" in message
    assert "autorisé ponctuellement" in message
    assert "tested" in message or "testé" in message
    assert "L'état d'activation est inchangé" in message
    assert "hits" in message
    assert seen["allow_network"] is True
    assert "```text" in message


def test_ui_wiring_exposes_the_new_controls(plugins_root):
    """L'onglet expose la case réseau et le bouton « Autoriser et tester »."""
    _create(plugins_root)

    class FakeIndexManager:
        indices: list = []

    app = SimpleNamespace(f_user_management=False, index_manager=FakeIndexManager())
    with gr.Blocks():
        tab = resources_module.ResourcesTab(app)
        tab.on_register_events()

    assert tab.btn_plugin_authorize_and_test is not None
    assert tab.plugin_test_allow_network is not None
    # la case réseau est décochée par défaut
    assert tab.plugin_test_allow_network.value is False
