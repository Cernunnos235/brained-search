"""Tests du bac à sable des essais de plugin (sous-processus isolé).

Un essai importe et exécute du code fraîchement écrit : ces tests vérifient les
limites qui ne dépendent pas de la bonne volonté du plugin — processus séparé,
environnement vidé, réseau coupé sauf déclaration, processus réellement tué au
délai, sorties bornées — en exécutant de vrais plugins qui essaient de les
franchir.

Aucun test ne sort sur le réseau : le seul plugin « réseau » est justement
celui dont la connexion doit échouer.
"""

from __future__ import annotations

import json
import os
import time

import pytest
from brained_search import search_plugins as sp

PLUGIN_TEMPLATE = """
import os
import socket

from brained_search.search_plugins import PluginOutput


class Plugin:
    name = "{name}"
    target = "output"
    uses = "both"

    async def search(self, ctx):
        return PluginOutput(data={data})
"""


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "plugins"
    root.mkdir()
    return root


def _install(root, name: str, body: str, **manifest) -> None:
    """Plugin minimal : le corps de ``search`` est fourni par le test."""
    sp.create_plugin(root, name, "output", "both", template="data")
    code = PLUGIN_TEMPLATE.format(name=name, data=body)
    sp.write_plugin_file(root, name, "plugin.py", code)
    if manifest:
        current = json.loads(sp.read_plugin_file(root, name, "manifest.json"))
        sp.write_plugin_file(
            root,
            name,
            "manifest.json",
            json.dumps({**current, **manifest}),
        )


def _report(root, name: str, **kwargs) -> dict:
    report = sp.test_plugin(
        name, root=root, brief="un brief", keyword_sets=[["python"]], **kwargs
    )
    return report


def test_the_test_runs_in_a_child_process(root):
    _install(root, "pid", '{"pid": os.getpid()}')

    report = _report(root, "pid")

    assert report["ok"] is True, report["errors"]
    assert report["sandbox"]["isolated"] is True
    assert report["output"]["data"]["pid"] != os.getpid(), "processus séparé"
    assert report["sandbox"]["exit_code"] == 0


def test_the_environment_carries_no_secret(root, monkeypatch):
    monkeypatch.setenv("LANGSEARCH_API_KEY", "sk-langsearch-secret")
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS", "secret-plugin")
    _install(
        root, "env", '{"keys": sorted(os.environ), "home": os.environ.get("HOME", "")}'
    )

    report = _report(root, "env")

    assert report["ok"] is True, report["errors"]
    data = report["output"]["data"]
    names = {str(item) for item in data["keys"]}
    assert "LANGSEARCH_API_KEY" not in names, "aucune clé ne traverse la frontière"
    assert "BRAINED_PIPELINE_PLUGINS" not in names
    assert names <= {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "TMPDIR",
        "TEMP",
        "TMP",
        "SYSTEMROOT",
        "COMSPEC",
        "USERPROFILE",
        "HOME",
        "PYTHONIOENCODING",
        "PYTHONDONTWRITEBYTECODE",
    }
    assert "plugin-sandbox" in data["home"], "HOME pointe vers un dossier jetable"


def test_the_network_is_cut_unless_the_manifest_declares_it(root):
    body = """{
            "outcome": _try(),
        }"""
    code = (
        "import os\nimport socket\n\n"
        "from brained_search.search_plugins import PluginOutput\n\n\n"
        "def _try():\n"
        "    try:\n"
        '        socket.create_connection(("example.invalid", 80), timeout=1)\n'
        '        return "connecté"\n'
        "    except Exception as exc:\n"
        '        return f"{type(exc).__name__}: {exc}"\n\n\n'
        "class Plugin:\n"
        '    name = "net"\n'
        '    target = "output"\n'
        '    uses = "both"\n\n'
        "    async def search(self, ctx):\n"
        f"        return PluginOutput(data={body})\n"
    )
    sp.create_plugin(root, "net", "output", "both", template="data")
    sp.write_plugin_file(root, "net", "plugin.py", code)

    report = _report(root, "net")

    assert report["sandbox"]["network"] == "blocked"
    assert "network cut off" in report["output"]["data"]["outcome"]

    # le manifeste déclare le réseau : la connexion est tentée (et échoue sur
    # le nom, pas sur le bac à sable)
    current = json.loads(sp.read_plugin_file(root, "net", "manifest.json"))
    sp.write_plugin_file(
        root, "net", "manifest.json", json.dumps({**current, "network": True})
    )

    declared = _report(root, "net")

    assert declared["sandbox"]["network"] == "declared"
    assert "network cut off" not in declared["output"]["data"]["outcome"]


def test_a_plugin_that_blocks_is_stopped(root):
    """Un ``search`` qui bloque est abandonné **dans son propre processus**.

    Le fil d'exécution survit à l'abandon (Python ne tue pas un fil), mais le
    processus de l'enfant sort : le code du plugin ne continue pas dans
    l'application.
    """
    code = (
        "import time\n\n"
        "from brained_search.search_plugins import PluginOutput\n\n\n"
        "class Plugin:\n"
        '    name = "lent"\n'
        '    target = "output"\n'
        '    uses = "both"\n\n'
        "    async def search(self, ctx):\n"
        "        time.sleep(30)\n"
        '        return PluginOutput(data={"fini": True})\n'
    )
    sp.create_plugin(root, "lent", "output", "both", template="data")
    sp.write_plugin_file(root, "lent", "plugin.py", code)

    started = time.monotonic()
    report = _report(root, "lent", timeout_s=0.3)
    elapsed = time.monotonic() - started

    assert report["ok"] is False
    assert "timeout exceeded" in report["errors"][0]
    assert report["output"] is None, "le plugin n'a pas fini"
    assert elapsed < 15.0, "le test ne dure pas les 30 s du plugin"


def test_a_plugin_that_blocks_at_import_is_really_killed(root):
    """Un plugin bloqué **avant** le délai du chargeur est tué par le parent."""
    code = (
        "import time\n\n"
        "from brained_search.search_plugins import PluginOutput\n\n"
        "time.sleep(30)\n\n\n"
        "class Plugin:\n"
        '    name = "import_lent"\n'
        '    target = "output"\n'
        '    uses = "both"\n\n'
        "    async def search(self, ctx):\n"
        '        return PluginOutput(data={"fini": True})\n'
    )
    sp.create_plugin(root, "import_lent", "output", "both", template="data")
    sp.write_plugin_file(root, "import_lent", "plugin.py", code)

    started = time.monotonic()
    report = _report(root, "import_lent", timeout_s=0.3)
    elapsed = time.monotonic() - started

    assert report["ok"] is False
    assert report["sandbox"]["killed"] is True, "le processus est killed, pas abandonné"
    assert "killed" in report["errors"][0]
    assert elapsed < 15.0


def test_network_can_be_granted_for_one_test_without_editing_the_manifest(root):
    """``allow_network`` ouvre le réseau pour un test, sans toucher au manifeste.

    Un plugin **sans** ``network: true`` reste réseau coupé par défaut ; avec
    ``allow_network=True`` il obtient le réseau ponctuellement (``granted``),
    mais ne peut toujours pas créer de sous-processus, n'a toujours aucun secret
    dans l'environnement, et son ``manifest.json`` reste intact.
    """
    # plugin `net` qui essaie une connexion sortante (voir la définition plus
    # haut dans ce fichier)
    body = (
        "import os\nimport socket\n\n"
        "from brained_search.search_plugins import PluginOutput\n\n\n"
        "def _try():\n"
        "    try:\n"
        '        socket.create_connection(("example.invalid", 80), timeout=1)\n'
        '        return "connecté"\n'
        "    except Exception as exc:\n"
        '        return f"{type(exc).__name__}: {exc}"\n\n\n'
        "class Plugin:\n"
        '    name = "net"\n'
        '    target = "output"\n'
        '    uses = "both"\n\n'
        "    async def search(self, ctx):\n"
        '        return PluginOutput(data={"outcome": _try()})\n'
    )
    sp.create_plugin(root, "net", "output", "both", template="data")
    sp.write_plugin_file(root, "net", "plugin.py", body)
    manifest_before = json.loads(sp.read_plugin_file(root, "net", "manifest.json"))
    assert sp.describe_plugin(root, "net")["network"] is False

    # par défaut : réseau coupé
    blocked = _report(root, "net")
    assert blocked["sandbox"]["network"] == "blocked"
    assert "network cut off" in blocked["output"]["data"]["outcome"]

    # autorisation ponctuelle : réseau ouvert pour ce test seulement
    granted = _report(root, "net", allow_network=True)
    assert granted["sandbox"]["network"] == "granted"
    assert "network cut off" not in granted["output"]["data"]["outcome"]

    # le manifeste n'a pas été modifié
    manifest_after = json.loads(sp.read_plugin_file(root, "net", "manifest.json"))
    assert manifest_after == manifest_before
    assert sp.describe_plugin(root, "net")["network"] is False


def test_allow_network_keeps_subprocess_and_secrets_blocked(root, monkeypatch):
    """Même réseau ouvert, le sous-processus reste interdit et l'env est vide."""
    monkeypatch.setenv("LANGSEARCH_API_KEY", "sk-langsearch-secret")
    sp.create_plugin(root, "envproc", "output", "both", template="data")
    code = (
        "import os\nimport subprocess\n\n"
        "from brained_search.search_plugins import PluginOutput\n\n\n"
        "def _try_proc():\n"
        "    try:\n"
        '        subprocess.run(["echo", "bonjour"], check=False)\n'
        '        return "lancé"\n'
        "    except Exception as exc:\n"
        '        return f"{type(exc).__name__}"\n\n\n'
        "class Plugin:\n"
        '    name = "envproc"\n'
        '    target = "output"\n'
        '    uses = "both"\n\n'
        "    async def search(self, ctx):\n"
        "        # le sous-processus est tenté *dans* la recherche : il est bloqué,\n"
        "        # donc `_try_proc` renvoie l'exception, sans casser le rapport\n"
        "        return PluginOutput(\n"
        "            data={\n"
        "                'proc': _try_proc(),\n"
        "                'keys': sorted(os.environ),\n"
        "            }\n"
        "        )\n"
    )
    sp.write_plugin_file(root, "envproc", "plugin.py", code)

    report = _report(root, "envproc", allow_network=True)

    # le réseau est bien ouvert pour ce test…
    assert report["sandbox"]["network"] == "granted"
    assert report["ok"] is True, report["errors"]
    data = report["output"]["data"]
    # …mais le sous-processus reste interdit même réseau ouvert
    assert data["proc"].startswith("RuntimeError")
    # …et l'environnement reste vidé de tout secret
    names = {str(item) for item in data["keys"]}
    assert "LANGSEARCH_API_KEY" not in names
    assert "BRAINED_PIPELINE_PLUGINS" not in names


def test_a_plugin_cannot_spawn_a_process(root):
    code = (
        "import subprocess\n\n"
        "from brained_search.search_plugins import PluginOutput\n\n\n"
        "class Plugin:\n"
        '    name = "shell"\n'
        '    target = "output"\n'
        '    uses = "both"\n\n'
        "    async def search(self, ctx):\n"
        '        subprocess.run(["echo", "bonjour"], check=False)\n'
        '        return PluginOutput(data={"lancé": True})\n'
    )
    sp.create_plugin(root, "shell", "output", "both", template="data")
    sp.write_plugin_file(root, "shell", "plugin.py", code)

    report = _report(root, "shell")

    assert report["ok"] is False
    assert "process" in " ".join(report["errors"])


def test_the_report_stays_bounded(root):
    _install(root, "gros", '{"gros": "x" * 400_000}')

    report = _report(root, "gros")

    assert len(json.dumps(report, default=str)) < 200_000


def test_the_manifest_declaration_is_read_and_validated(root):
    sp.create_plugin(root, "demo", "output", "both", template="data")

    assert sp.describe_plugin(root, "demo")["network"] is False

    current = json.loads(sp.read_plugin_file(root, "demo", "manifest.json"))
    sp.write_plugin_file(
        root, "demo", "manifest.json", json.dumps({**current, "network": True})
    )
    assert sp.describe_plugin(root, "demo")["network"] is True

    with pytest.raises(ValueError, match="network"):
        sp.write_plugin_file(
            root,
            "demo",
            "manifest.json",
            json.dumps({**current, "network": "oui"}),
        )


def test_the_fetch_template_declares_network_and_echo_does_not(root):
    sp.create_plugin(root, "lit", "scraper", "both", template="fetch")
    sp.create_plugin(root, "muet", "output", "both", template="echo")

    assert sp.describe_plugin(root, "lit")["network"] is True
    assert sp.describe_plugin(root, "muet")["network"] is False


def test_a_url_plugin_declares_network(root):
    """Un plugin créé depuis une URL lit une page : il déclare le réseau."""
    sp.create_url_plugin(root, "veille", "https://example.org/page")

    assert sp.describe_plugin(root, "veille")["network"] is True


def test_the_in_process_path_says_so(root):
    """Un plugin passé en mémoire garde le chemin en processus, et le dit."""
    _install(root, "demo", '{"ok": True}')
    plugin, errors = sp.load_plugin("demo", root=root, include_disabled=True)
    assert plugin is not None, errors

    report = sp.test_plugin(plugin=plugin, brief="x")

    assert report["ok"] is True, report["errors"]
    assert report["sandbox"]["isolated"] is False
    assert "in memory" in report["sandbox"]["reason"]


def test_validation_warns_about_network_imports_without_declaration(root):
    """Un import réseau non déclaré est un avertissement, pas une erreur."""
    plant = (
        "import socket\n\n"
        "from brained_search.search_plugins import PluginOutput\n\n\n"
        "class Plugin:\n"
        '    name = "net"\n'
        '    target = "output"\n'
        '    uses = "both"\n\n'
        "    async def search(self, ctx):\n"
        '        return PluginOutput(data={"ok": True})\n'
    )
    sp.create_plugin(root, "net", "output", "both", template="data")
    sp.write_plugin_file(root, "net", "plugin.py", plant)

    report = sp.validate_plugin_folder(root, "net")

    assert report["ok"] is True, report["errors"]
    assert "network: true" in " ".join(report["warnings"])

    current = json.loads(sp.read_plugin_file(root, "net", "manifest.json"))
    sp.write_plugin_file(
        root, "net", "manifest.json", json.dumps({**current, "network": True})
    )

    declared = sp.validate_plugin_folder(root, "net")
    assert not [item for item in declared["warnings"] if "network: true" in item]
