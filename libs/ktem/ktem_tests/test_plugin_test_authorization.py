"""Tests de l'autorisation de test délivrée par l'interface.

Un test importe et exécute le code du plugin : l'accord ne peut pas être un
booléen que le modèle écrit lui-même. Ces tests vérifient le garde-fou de bout
en bout — jeton inconnu, paramètres différents, fichiers modifiés, usage unique,
expiration — et l'impossibilité de tester sans jeton.

Aucun réseau : le plugin de test est déterministe et n'utilise que son contexte.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from ktem.plugin_agent_kit import plugin_agent_tools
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
    """Contenu du fichier d'autorisations (ce que seul le socle écrit)."""
    path = root.parent / "saves" / plugin_api.AUTHORIZATION_FILE_NAME
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_token_is_tied_to_the_plugin_files_and_test_parameters(plugins_root):
    _create(plugins_root)
    granted = plugin_api.issue_test_authorization(
        plugins_root, "demo", "un brief", [["python"]], ["fr"]
    )

    assert len(granted["token"]) == 32
    record = _authorizations(plugins_root)[granted["token"]]
    assert record["name"] == "demo"
    assert record["fingerprint"] == plugin_api.plugin_fingerprint(plugins_root, "demo")
    assert record["used_at"] is None

    consumed = plugin_api.consume_test_authorization(
        plugins_root, "demo", granted["token"], "un brief", [["python"]], ["fr"]
    )
    assert consumed["used_at"] is not None


def test_a_token_cannot_be_reused(plugins_root):
    _create(plugins_root)
    granted = plugin_api.issue_test_authorization(
        plugins_root, "demo", "b", [["x"]], []
    )

    plugin_api.consume_test_authorization(
        plugins_root, "demo", granted["token"], "b", [["x"]], []
    )
    with pytest.raises(ValueError, match="déjà utilisé"):
        plugin_api.consume_test_authorization(
            plugins_root, "demo", granted["token"], "b", [["x"]], []
        )


def test_other_test_parameters_are_refused(plugins_root):
    _create(plugins_root)
    granted = plugin_api.issue_test_authorization(
        plugins_root, "demo", "b", [["x"]], []
    )

    with pytest.raises(ValueError, match="paramètres"):
        plugin_api.consume_test_authorization(
            plugins_root, "demo", granted["token"], "autre brief", [["x"]], []
        )


def test_modifying_the_plugin_revokes_the_authorization(plugins_root):
    _create(plugins_root)
    granted = plugin_api.issue_test_authorization(
        plugins_root, "demo", "b", [["x"]], []
    )

    plugin_api.write_plugin_file(
        plugins_root,
        "demo",
        "plugin.py",
        PLUGIN.format(name="demo").replace('"brief"', '"brief_modifié"'),
    )

    with pytest.raises(ValueError, match="changé"):
        plugin_api.consume_test_authorization(
            plugins_root, "demo", granted["token"], "b", [["x"]], []
        )
    # le jeton est retiré : il ne resservira pas après un retour en arrière
    assert granted["token"] not in _authorizations(plugins_root)


def test_an_expired_token_is_refused(plugins_root):
    _create(plugins_root)
    granted = plugin_api.issue_test_authorization(
        plugins_root, "demo", "b", [["x"]], []
    )
    data = _authorizations(plugins_root)
    data[granted["token"]]["expires_at"] = (
        datetime.now(timezone.utc) - timedelta(seconds=5)
    ).isoformat(timespec="seconds")
    (plugins_root.parent / "saves" / plugin_api.AUTHORIZATION_FILE_NAME).write_text(
        json.dumps(data), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="expiré"):
        plugin_api.consume_test_authorization(
            plugins_root, "demo", granted["token"], "b", [["x"]], []
        )


def test_the_token_carries_the_network_grant(plugins_root):
    """``allow_network`` est gravé dans le jeton : l'agent ne peut pas l'élargir."""
    _create(plugins_root)
    without = plugin_api.issue_test_authorization(
        plugins_root, "demo", "b", [["x"]], []
    )
    record = _authorizations(plugins_root)[without["token"]]
    assert record["allow_network"] is False

    with_net = plugin_api.issue_test_authorization(
        plugins_root, "demo", "b", [["x"]], [], allow_network=True
    )
    record = _authorizations(plugins_root)[with_net["token"]]
    assert record["allow_network"] is True

    # un jeton sans réseau ne peut jamais servir à un test avec réseau : la
    # signature publique ne prend pas de booléen pour l'élargir
    consumed = plugin_api.consume_test_authorization(
        plugins_root, "demo", without["token"], "b", [["x"]], []
    )
    assert consumed["allow_network"] is False

    # le jeton avec réseau, consommé avec les mêmes paramètres, le rend bien
    with pytest.raises(ValueError, match="déjà utilisé"):
        plugin_api.consume_test_authorization(
            plugins_root, "demo", without["token"], "b", [["x"]], []
        )
    granted_net = plugin_api.consume_test_authorization(
        plugins_root, "demo", with_net["token"], "b", [["x"]], []
    )
    assert granted_net["allow_network"] is True


def test_the_network_grant_is_part_of_the_scope(plugins_root):
    """L'empreinte du scope inclut le réseau : un jeton sans réseau refuse le réseau.

    ``consume_test_authorization`` n'accepte aucun booléen réseau de l'appelant :
    il relit ``allow_network`` depuis le jeton. Un jeton émis sans réseau ne peut
    donc jamais être consommé comme un jeton avec réseau — l'agent ne peut pas
    l'élargir.
    """
    _create(plugins_root)
    without = plugin_api.issue_test_authorization(
        plugins_root, "demo", "b", [["x"]], []
    )
    with_net = plugin_api.issue_test_authorization(
        plugins_root, "demo", "b", [["x"]], [], allow_network=True
    )

    # les deux jetons sont distingués par leur ``allow_network`` et leur scope
    assert _authorizations(plugins_root)[without["token"]]["allow_network"] is False
    assert _authorizations(plugins_root)[with_net["token"]]["allow_network"] is True
    assert (
        _authorizations(plugins_root)[with_net["token"]]["scope"]
        != _authorizations(plugins_root)[without["token"]]["scope"]
    )

    # le jeton avec réseau, consommé avec les mêmes paramètres, le rend bien
    granted = plugin_api.consume_test_authorization(
        plugins_root, "demo", with_net["token"], "b", [["x"]], []
    )
    assert granted["allow_network"] is True
    # le jeton sans réseau ne rend jamais de réseau
    consumed = plugin_api.consume_test_authorization(
        plugins_root, "demo", without["token"], "b", [["x"]], []
    )
    assert consumed["allow_network"] is False


def test_the_agent_kit_forward_the_network_grant(plugins_root, monkeypatch):
    """L'agent applique le réseau du jeton humain, jamais un booléen du modèle."""
    _create(plugins_root)
    tools = {tool.spec.name: tool for tool in plugin_agent_tools()}
    params = {
        "name": "demo",
        "brief": "un brief de test",
        "keyword_sets": [["python"]],
        "languages": ["fr"],
    }
    granted = plugin_api.issue_test_authorization(
        plugins_root,
        "demo",
        params["brief"],
        [["python"]],
        ["fr"],
        allow_network=True,
    )
    called: dict = {}

    def fake_test(*args, **kwargs):
        called.update(kwargs)
        return {"ok": True, "output": {"data": {}}, "errors": []}

    monkeypatch.setattr(plugin_api, "test_plugin", fake_test)

    tools["test_plugin"].handler({**params, "authorization": granted["token"]})

    assert called.get("allow_network") is True


def test_the_agent_kit_refuses_a_fabricated_token(plugins_root):
    """Le modèle ne peut pas inventer un jeton : seul le socle en écrit un."""
    _create(plugins_root)
    tools = {tool.spec.name: tool for tool in plugin_agent_tools()}

    with pytest.raises(ValueError, match="requis"):
        tools["test_plugin"].handler({"name": "demo", "brief": "b"})
    with pytest.raises(ValueError, match="inconnu"):
        tools["test_plugin"].handler(
            {"name": "demo", "brief": "b", "authorization": "f" * 32}
        )


def test_the_agent_kit_runs_the_test_with_a_real_token(plugins_root):
    _create(plugins_root)
    tools = {tool.spec.name: tool for tool in plugin_agent_tools()}
    params = {
        "name": "demo",
        "brief": "un brief de test",
        "keyword_sets": [["python"]],
        "languages": ["fr"],
    }
    granted = plugin_api.issue_test_authorization(
        plugins_root, "demo", params["brief"], [["python"]], ["fr"]
    )

    report = json.loads(
        tools["test_plugin"].handler({**params, "authorization": granted["token"]})
    )

    assert report["ok"] is True, report["errors"]
    assert report["test_state"] == "tested"


def test_the_prompt_documents_the_interface_token():
    from ktem.reasoning.brained_agents import plugin_agent_system_prompt

    prompt = plugin_agent_system_prompt()
    assert "authorization" in prompt
    assert "Autoriser un test par l'agent" in prompt
    assert "confirmed" not in prompt


# ---------------------------------------------------------------------------
# Économie de tours : le squelette utile, la validation implicite, les lectures
# groupées (aucun outil de plus, un tour de moins)
# ---------------------------------------------------------------------------
def test_create_plugin_returns_the_skeleton_and_its_validation(plugins_root):
    """Créer rend les quatre fichiers et la validation : pas de lecture en plus."""
    tools = {tool.spec.name: tool for tool in plugin_agent_tools()}

    created = json.loads(
        tools["create_plugin"].handler(
            {
                "name": "demo",
                "target": "output",
                "uses": "both",
                "template": "data",
            }
        )
    )

    assert created["created"]["enabled"] is False
    assert set(created["files"]) == set(plugin_api.PLUGIN_FILES)
    assert "class Plugin" in created["files"]["plugin.py"]
    assert json.loads(created["files"]["manifest.json"])["target"] == "output"
    assert created["validation"]["ok"] is True, created["validation"]["errors"]
    assert created["test_state"] == "never"

    # ce que la création a rendu est exactement ce que le disque contient
    read = json.loads(tools["read_plugin_file"].handler({"name": "demo"}))
    assert read["content"] == created["files"]["plugin.py"]


def test_read_plugin_file_returns_several_files_in_one_call(plugins_root):
    _create(plugins_root)
    tools = {tool.spec.name: tool for tool in plugin_agent_tools()}

    payload = json.loads(
        tools["read_plugin_file"].handler(
            {"name": "demo", "filenames": ["plugin.py", "manifest.json"]}
        )
    )

    assert set(payload["files"]) == {"plugin.py", "manifest.json"}
    assert "PluginOutput" in payload["files"]["plugin.py"]
    assert "filename" not in payload, "plusieurs fichiers : pas de champ unique"

    single = json.loads(
        tools["read_plugin_file"].handler({"name": "demo", "filename": "config.toml"})
    )
    assert single["filename"] == "config.toml"
    assert single["content"].startswith("enabled = false")


def test_a_test_is_refused_by_static_validation_without_burning_the_token(
    plugins_root,
):
    """Une validation en échec n'exécute rien et ne consomme pas le jeton."""
    _create(plugins_root)
    # syntaxe valide, contrat incomplet : `search` manque
    plugin_api.write_plugin_file(
        plugins_root,
        "demo",
        "plugin.py",
        "class Plugin:\n    name = 'demo'\n",
    )
    tools = {tool.spec.name: tool for tool in plugin_agent_tools()}
    params = {"name": "demo", "brief": "un brief", "keyword_sets": [["python"]]}
    granted = plugin_api.issue_test_authorization(
        plugins_root, "demo", params["brief"], [["python"]], []
    )

    report = json.loads(
        tools["test_plugin"].handler({**params, "authorization": granted["token"]})
    )

    assert report["ok"] is False
    assert "validation statique" in report["refused"]
    assert report["validation"]["errors"]
    assert "non consommée" in report["authorization"]
    # le jeton est toujours là : le prochain essai avec les mêmes fichiers et
    # paramètres le trouvera utilisable (une correction, elle, le révoquera)
    assert _authorizations(plugins_root)[granted["token"]]["used_at"] is None
