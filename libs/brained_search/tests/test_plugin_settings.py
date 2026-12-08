"""Tests de ``pipeline_plugins.json`` : une seule source de vérité.

Le fichier est écrit par l'application et lu par elle **et** par le serveur MCP
autonome. Ces tests couvrent donc trois choses distinctes :

- le **chemin** retenu (variable explicite, ``KH_APP_DATA_DIR``, défaut) ;
- la **précédence** fichier < environnement, y compris une variable présente
  mais vide (qui vaut « aucun plugin autorisé ») ;
- la **robustesse aux écritures concurrentes** : écriture atomique, fichier
  toujours analysable, dernier écrit gagnant, fichier illisible signalé et
  ignoré sans écraser l'environnement.

Aucun réseau, aucun plugin de l'environnement : tout se passe dans un
``tmp_path``.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search.search_plugins import settings as plugin_settings  # noqa: E402
from brained_search.search_plugins import storage as sp_storage  # noqa: E402

ALLOWLIST_ENV = "BRAINED_PIPELINE_PLUGINS"
ROOT_ENV = "BRAINED_PIPELINE_PLUGINS_DIR"


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch):
    """Environnement vierge : ni surcharge de déploiement, ni état du module."""
    # ``tests/conftest.py`` pose ces deux variables (vides) pour éviter les
    # fuites ; ici elles doivent être **absentes** pour que le fichier parle.
    for name in (ALLOWLIST_ENV, ROOT_ENV, "BRAINED_PIPELINE_PLUGINS_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    plugin_settings._APPLIED_ENV.clear()
    yield
    plugin_settings._APPLIED_ENV.clear()


def _app_data(tmp_path: Path) -> Path:
    """Dossier de données : les sauvegardes des plugins sont à côté, pas dedans."""
    return tmp_path / "ktem_app_data"


def _settings_file(tmp_path: Path) -> Path:
    """``pipeline_plugins.json`` tel qu'il est écrit : sous ``saves/``."""
    return tmp_path / "saves" / plugin_settings.SETTINGS_FILE_NAME


# ---------------------------------------------------------------------------
# Chemin du fichier
# ---------------------------------------------------------------------------
def test_the_explicit_config_variable_names_the_file(monkeypatch, tmp_path):
    target = tmp_path / "ailleurs" / "reglages.json"
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS_CONFIG", str(target))

    assert plugin_settings.settings_path() == target


def test_the_settings_file_lives_in_saves_next_to_app_data(monkeypatch, tmp_path):
    app_data = tmp_path / "installation" / "ktem_app_data"
    monkeypatch.setenv("KH_APP_DATA_DIR", str(app_data))
    assert plugin_settings.settings_path() == (
        tmp_path / "installation" / "saves" / plugin_settings.SETTINGS_FILE_NAME
    )

    # L'application passe son ``KH_APP_DATA_DIR`` résolu : la variable n'est
    # pas nécessaire pour qu'elle retrouve son fichier.
    monkeypatch.delenv("KH_APP_DATA_DIR", raising=False)
    explicit = tmp_path / "autre" / "ktem_app_data"
    assert (
        plugin_settings.settings_path(explicit)
        == tmp_path / "autre" / "saves" / plugin_settings.SETTINGS_FILE_NAME
    )


def test_the_default_path_is_saves_under_the_cwd(monkeypatch, tmp_path):
    monkeypatch.delenv("KH_APP_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    assert plugin_settings.settings_path() == (
        tmp_path / "saves" / plugin_settings.SETTINGS_FILE_NAME
    )


def test_the_saves_variable_moves_the_plugins_directory(monkeypatch, tmp_path):
    """``BRAINED_SAVES_DIR`` déplace les sauvegardes **et** les plugins."""
    monkeypatch.setenv("BRAINED_SAVES_DIR", str(tmp_path / "ailleurs"))
    monkeypatch.delenv("KH_APP_DATA_DIR", raising=False)

    assert plugin_settings.saves_dir() == tmp_path / "ailleurs"
    assert plugin_settings.settings_path() == (
        tmp_path / "ailleurs" / plugin_settings.SETTINGS_FILE_NAME
    )
    assert sp_storage.plugins_root() == tmp_path / "ailleurs" / "plugins"


# ---------------------------------------------------------------------------
# Fichier absent, fichier illisible
# ---------------------------------------------------------------------------
def test_a_missing_file_persists_nothing_and_is_not_an_error(tmp_path):
    loaded = plugin_settings.load_settings(_app_data(tmp_path))

    assert loaded["persisted"] is False
    assert loaded["plugins"] is None
    assert loaded["directory"] is None
    assert loaded["errors"] == []
    assert not _settings_file(tmp_path).exists(), "lire ne doit jamais créer le fichier"


def test_an_unreadable_file_is_reported_and_ignored(tmp_path, monkeypatch):
    _settings_file(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    _settings_file(tmp_path).write_text("{ pas du json", encoding="utf-8")

    applied = plugin_settings.apply_settings_to_environment(_app_data(tmp_path))

    assert applied["persisted"] is True
    assert applied["errors"], "le fichier illisible doit être signalé"
    assert "illisible" in applied["errors"][0]
    assert ALLOWLIST_ENV not in os.environ, "l'environnement n'est pas écrasé"


def test_a_non_object_file_is_reported(tmp_path):
    _settings_file(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    _settings_file(tmp_path).write_text("[]", encoding="utf-8")

    loaded = plugin_settings.load_settings(_app_data(tmp_path))

    assert loaded["plugins"] is None
    assert any("objet JSON" in error for error in loaded["errors"])


def test_invalid_entries_are_dropped_with_their_reason(tmp_path):
    plugin_settings.save_settings(
        ["demo", "Bad-Name", "searxng"], None, _app_data(tmp_path)
    )

    loaded = plugin_settings.load_settings(_app_data(tmp_path))

    assert loaded["plugins"] == ["demo"]
    assert len(loaded["errors"]) == 2


# ---------------------------------------------------------------------------
# Précédence fichier < environnement
# ---------------------------------------------------------------------------
def test_the_file_supplies_the_allowlist_and_the_root(tmp_path):
    plugin_settings.save_settings(
        ["demo"], str(tmp_path / "plugins"), _app_data(tmp_path)
    )

    applied = plugin_settings.apply_settings_to_environment(_app_data(tmp_path))

    assert os.environ[ALLOWLIST_ENV] == "demo"
    assert os.environ[ROOT_ENV] == str(tmp_path / "plugins")
    assert applied["applied"] == [ALLOWLIST_ENV, ROOT_ENV]
    assert applied["skipped"] == []
    assert plugin_settings.environment_source(ALLOWLIST_ENV) == "fichier"


def test_an_explicit_environment_value_wins(tmp_path, monkeypatch):
    plugin_settings.save_settings(["saved"], None, _app_data(tmp_path))
    monkeypatch.setenv(ALLOWLIST_ENV, "explicit")

    applied = plugin_settings.apply_settings_to_environment(_app_data(tmp_path))

    assert os.environ[ALLOWLIST_ENV] == "explicit"
    assert applied["skipped"] == [ALLOWLIST_ENV]
    assert plugin_settings.environment_source(ALLOWLIST_ENV) == "environnement"


def test_an_empty_environment_value_disables_every_plugin(tmp_path, monkeypatch):
    plugin_settings.save_settings(["saved"], None, _app_data(tmp_path))
    monkeypatch.setenv(ALLOWLIST_ENV, "")

    applied = plugin_settings.apply_settings_to_environment(_app_data(tmp_path))

    assert os.environ[ALLOWLIST_ENV] == "", "présente, même vide, elle l'emporte"
    assert applied["skipped"] == [ALLOWLIST_ENV]


def test_the_historical_spelling_is_still_a_deployment_override(tmp_path, monkeypatch):
    """``BRAINDED_PIPELINE_PLUGINS`` (faute de frappe historique) compte aussi."""
    plugin_settings.save_settings(["saved"], None, _app_data(tmp_path))
    monkeypatch.setenv("BRAINDED_PIPELINE_PLUGINS", "explicit")

    applied = plugin_settings.apply_settings_to_environment(_app_data(tmp_path))

    assert applied["skipped"] == [ALLOWLIST_ENV]
    assert ALLOWLIST_ENV not in os.environ


def test_an_empty_persisted_allowlist_is_applied_as_empty(tmp_path, monkeypatch):
    plugin_settings.save_settings([], None, _app_data(tmp_path))
    monkeypatch.setenv(ALLOWLIST_ENV, "stale")

    # La variable vient du fichier lui-même (application redémarrée) : la
    # valeur du fichier la met à jour au lieu d'être ignorée.
    plugin_settings._APPLIED_ENV[ALLOWLIST_ENV] = "stale"
    applied = plugin_settings.apply_settings_to_environment(_app_data(tmp_path))

    assert os.environ[ALLOWLIST_ENV] == ""
    assert applied["applied"] == [ALLOWLIST_ENV]


def test_an_explicit_administrative_value_replaces_the_environment(tmp_path):
    os.environ[ALLOWLIST_ENV] = "deploiement"
    plugin_settings.set_environment_value(ALLOWLIST_ENV, "demo")

    assert os.environ[ALLOWLIST_ENV] == "demo"
    assert plugin_settings.environment_source(ALLOWLIST_ENV) == "fichier"


# ---------------------------------------------------------------------------
# Écritures : atomicité et concurrence
# ---------------------------------------------------------------------------
def test_writing_replaces_the_whole_file_and_leaves_no_temporary(tmp_path):
    plugin_settings.save_settings(["alpha"], "/srv/plugins", _app_data(tmp_path))
    assert json.loads(_settings_file(tmp_path).read_text(encoding="utf-8")) == {
        "plugins": ["alpha"],
        "directory": "/srv/plugins",
    }

    # ``None`` = clé absente, pas « inchangé » : l'appelant relit l'état avant
    # d'écrire la seule allowlist (c'est ce que fait le pont de l'application).
    plugin_settings.save_settings(["alpha", "beta"], None, _app_data(tmp_path))

    payload = json.loads(_settings_file(tmp_path).read_text(encoding="utf-8"))
    assert payload == {"plugins": ["alpha", "beta"]}
    assert [path.name for path in _settings_file(tmp_path).parent.iterdir()] == [
        plugin_settings.SETTINGS_FILE_NAME
    ], "aucun fichier temporaire ne doit rester"


def test_a_concurrent_reader_never_sees_a_partial_file(tmp_path):
    """Deux écrivains, un lecteur : le JSON lu est toujours complet."""
    plugin_settings.save_settings(["initial"], None, _app_data(tmp_path))
    stop = threading.Event()
    failures: list[BaseException] = []

    def writer(names):
        try:
            while not stop.is_set():
                plugin_settings.save_settings(names, None, _app_data(tmp_path))
        except BaseException as exc:  # pragma: no cover - signalé dans le test
            failures.append(exc)
            stop.set()

    def reader():
        try:
            while not stop.is_set():
                payload = json.loads(
                    _settings_file(tmp_path).read_text(encoding="utf-8")
                )
                # l'écriture atomique remplace le fichier entier : jamais de
                # contenu tronqué, jamais de clé perdue
                assert payload["plugins"] in (["a"], ["b"], ["initial"])
        except BaseException as exc:  # pragma: no cover - signalé dans le test
            failures.append(exc)
            stop.set()

    threads = [
        threading.Thread(target=writer, args=(["a"],)),
        threading.Thread(target=writer, args=(["b"],)),
        threading.Thread(target=reader),
    ]
    for thread in threads:
        thread.start()
    try:
        stop.wait(1.0)
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=5)

    assert not failures, failures
    final = json.loads(_settings_file(tmp_path).read_text(encoding="utf-8"))
    assert final["plugins"] in (["a"], ["b"])


# ---------------------------------------------------------------------------
# Le serveur MCP autonome lit le même fichier
# ---------------------------------------------------------------------------
OUTPUT_PLUGIN = """
from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "demo"
    target = "output"
    uses = "brief"

    async def search(self, ctx):
        return PluginOutput(data={"ok": True})
"""


def _write_output_plugin(root: Path) -> None:
    base = root / "demo"
    base.mkdir(parents=True, exist_ok=True)
    (base / "plugin.py").write_text(OUTPUT_PLUGIN, encoding="utf-8")
    (base / "manifest.json").write_text(
        json.dumps(
            {
                "name": "demo",
                "entry_point": "plugin:Plugin",
                "target": "output",
                "uses": "brief",
                "active_version": None,
            }
        ),
        encoding="utf-8",
    )
    (base / "config.toml").write_text("enabled = true\n", encoding="utf-8")


class _FakeOrchestrator:
    """Orchestrateur minimal : ce que ``create_server`` utilise réellement."""

    def __init__(self):
        from brained_search.config import BrainedSearchConfig

        self.config = BrainedSearchConfig()
        self.last_passages: dict = {}


def test_the_standalone_server_reads_the_allowlist_from_the_file(tmp_path, monkeypatch):
    """Aucune variable posée : la liste d'outils vient du fichier."""
    pytest.importorskip("mcp")
    from brained_search.mcp_local import list_tools
    from brained_search.mcp_server import create_server

    plugins = tmp_path / "plugins"
    _write_output_plugin(plugins)
    app_data = tmp_path / "ktem_app_data"
    plugin_settings.save_settings(["demo"], str(plugins), app_data)
    # Déploiement : le serveur autonome trouve le fichier par le dossier de
    # données (ou par BRAINED_PIPELINE_PLUGINS_CONFIG pour un chemin explicite).
    monkeypatch.setenv("KH_APP_DATA_DIR", str(app_data))

    server = create_server(_FakeOrchestrator())
    names = [tool.name for tool in list_tools(server)]

    assert "plugin_demo" in names, names
    # le fichier a bien été appliqué à l'environnement du processus
    assert os.environ[ALLOWLIST_ENV] == "demo"
    assert os.environ[ROOT_ENV] == str(plugins)


def test_a_deployment_variable_still_overrides_the_file(tmp_path, monkeypatch):
    """Variable posée au lancement : le serveur autonome ne l'écrase pas."""
    pytest.importorskip("mcp")
    from brained_search.mcp_local import list_tools
    from brained_search.mcp_server import create_server

    plugins = tmp_path / "plugins"
    _write_output_plugin(plugins)
    app_data = tmp_path / "ktem_app_data"
    plugin_settings.save_settings(["demo"], str(plugins), app_data)
    monkeypatch.setenv("KH_APP_DATA_DIR", str(app_data))
    monkeypatch.setenv(ALLOWLIST_ENV, "")

    server = create_server(_FakeOrchestrator())
    names = [tool.name for tool in list_tools(server)]

    assert "plugin_demo" not in names
    assert os.environ[ALLOWLIST_ENV] == ""
