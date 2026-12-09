"""Tests de la trace du dernier test (« ce code est-il celui qui a été testé ? »).

Un test réussi ne dit rien du code **actuel** : dès qu'un fichier change, la
trace doit devenir ``stale``. C'est ce qui distingue « testé » de « modifié
depuis le test », et ce qui empêche de présenter un code corrigé comme vérifié.

Aucun réseau : le plugin de test est déterministe et n'utilise que son contexte.
"""

from __future__ import annotations

import json

import pytest
from ktem.utils import plugins as plugin_api

PLUGIN_V1 = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "both"

    async def search(self, ctx):
        return PluginOutput(data={{"version": 1, "brief": ctx.brief}})
"""

PLUGIN_V2 = PLUGIN_V1.replace('"version": 1', '"version": 2')

PLUGIN_BROKEN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "both"

    async def search(self, ctx):
        raise RuntimeError("source indisponible")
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


def _create(root, name: str = "demo", source: str = PLUGIN_V1) -> None:
    """Plugin activé sur disque, prêt pour un test."""
    plugin_api.create_plugin(root, name, "output", "both", template="data")
    plugin_api.set_plugin_enabled(root, name, True)
    plugin_api.write_plugin_file(root, name, "plugin.py", source.format(name=name))


def test_a_plugin_without_test_is_never_tested(plugins_root):
    _create(plugins_root)

    assert plugin_api.plugin_test_state(plugins_root, "demo") == "never"
    assert plugin_api.plugin_test_record("demo") is None


def test_a_successful_test_is_recorded_with_its_fingerprint(plugins_root, tmp_path):
    _create(plugins_root)
    fingerprint = plugin_api.plugin_fingerprint(plugins_root, "demo")

    report = plugin_api.test_plugin(
        plugins_root, "demo", "un brief", [["python"]], ["fr"]
    )

    assert report["ok"], report["errors"]
    record = plugin_api.plugin_test_record("demo")
    assert record["ok"] is True
    assert record["fingerprint"] == fingerprint
    assert record["duration_ms"] is not None
    assert plugin_api.plugin_test_state(plugins_root, "demo") == "tested"
    assert (tmp_path / "saves" / "plugin_tests.json").is_file()


def test_two_roots_with_the_same_plugin_name_do_not_share_a_trace(
    plugins_root, tmp_path, monkeypatch
):
    """La trace d'une racine ne se présente pas comme celle d'une autre."""
    _create(plugins_root)
    other = tmp_path / "autre_racine"
    other.mkdir()
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS_DIR", str(other))
    plugin_api.create_plugin(other, "demo", "output", "both", template="data")
    plugin_api.write_plugin_file(
        other, "demo", "plugin.py", PLUGIN_V1.format(name="demo")
    )

    # test dans la première racine
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS_DIR", str(plugins_root))
    plugin_api.test_plugin(plugins_root, "demo", "un brief", [["python"]], ["fr"])
    assert plugin_api.plugin_test_state(plugins_root, "demo") == "tested"

    # l'autre racine, même nom, mêmes fichiers : jamais testée pour elle
    assert plugin_api.plugin_test_state(other, "demo") == "never"
    assert plugin_api.plugin_test_record("demo", other) is None
    # sans racine, la trace reste lisible (compatibilité avec l'existant)
    assert plugin_api.plugin_test_record("demo") is not None


def test_modifying_plugin_py_marks_the_test_as_stale(plugins_root):
    _create(plugins_root)
    plugin_api.test_plugin(plugins_root, "demo", "un brief", [["python"]], ["fr"])
    assert plugin_api.plugin_test_state(plugins_root, "demo") == "tested"

    plugin_api.write_plugin_file(
        plugins_root, "demo", "plugin.py", PLUGIN_V2.format(name="demo")
    )

    assert plugin_api.plugin_test_state(plugins_root, "demo") == "stale"


def test_modifying_config_toml_also_marks_the_test_as_stale(plugins_root):
    _create(plugins_root)
    plugin_api.test_plugin(plugins_root, "demo", "un brief", [["python"]], ["fr"])

    plugin_api.set_plugin_config(plugins_root, "demo", {"max_results": 3})

    assert plugin_api.plugin_test_state(plugins_root, "demo") == "stale"


def test_a_failed_test_is_recorded_as_failed(plugins_root):
    _create(plugins_root, source=PLUGIN_BROKEN)

    report = plugin_api.test_plugin(
        plugins_root, "demo", "un brief", [["python"]], ["fr"]
    )

    assert report["ok"] is False
    record = plugin_api.plugin_test_record("demo")
    assert record["ok"] is False
    assert record["errors"], "l'erreur lisible est conservée pour l'interface"
    assert plugin_api.plugin_test_state(plugins_root, "demo") == "failed"


def test_the_table_shows_the_test_state(plugins_root):
    _create(plugins_root)
    plugin_api.test_plugin(plugins_root, "demo", "un brief", [["python"]], ["fr"])

    state = plugin_api.safe_dashboard_state(plugins_root)
    entry = plugin_api.find_plugin(state, "demo")
    assert entry["test_state"] == "tested"
    assert entry["last_test"]["ok"] is True

    row = next(row for row in plugin_api.table_rows(state) if row[0] == "demo")
    assert plugin_api.TEST_STATE_LABELS["tested"] in row[-1]
    assert plugin_api.table_rows(state)[0][-1] != "", "colonne toujours renseignée"


def test_a_corrupted_trace_file_does_not_break_the_table(plugins_root, tmp_path):
    _create(plugins_root)
    (tmp_path / "saves").mkdir(exist_ok=True)
    (tmp_path / "saves" / "plugin_tests.json").write_text("{ pas du json", "utf-8")

    assert plugin_api.plugin_test_record("demo") is None
    state = plugin_api.safe_dashboard_state(plugins_root)
    assert plugin_api.find_plugin(state, "demo")["test_state"] == "never"


def test_the_dashboard_state_serialises_the_test_trace(plugins_root):
    """La trace accompagnée de son empreinte reste sérialisable en JSON."""
    _create(plugins_root)
    plugin_api.test_plugin(plugins_root, "demo", "un brief", [["python"]], ["fr"])

    payload = json.dumps(plugin_api.export_state(plugins_root), default=str)

    assert "fingerprint" in payload
