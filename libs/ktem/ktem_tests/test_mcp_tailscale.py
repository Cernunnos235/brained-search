from __future__ import annotations

import json
import os
import subprocess

import pytest
from ktem.mcp import tailscale

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_caches():
    """Chaque test repart d'un nom MagicDNS et d'une URL non résolus."""
    tailscale._hostname_cache.clear()
    tailscale._last_url = ""
    tailscale._last_message = ""
    yield
    tailscale._hostname_cache.clear()
    tailscale._last_url = ""
    tailscale._last_message = ""


def _settings(**env) -> tailscale.ServeSettings:
    environ = {"BRAINED_MCP_TAILSCALE_SERVE": "true", **env}
    settings = tailscale.serve_settings(port=8765, environ=environ)
    assert settings is not None
    return settings


def _completed(returncode: int, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def _status_json(hostname: str = "poste.tailnet-abc.ts.net.") -> str:
    return json.dumps({"Self": {"DNSName": hostname}})


def _serve_status_json(allow_funnel: bool, port: int = 443) -> str:
    """Sortie de `tailscale serve status --json` (AllowFunnel = port public)."""
    data: dict = {"TCP": {str(port): {"HTTPS": True}}, "Web": {}}
    if allow_funnel:
        data["AllowFunnel"] = {f"poste.tailnet-abc.ts.net:{port}": True}
    return json.dumps(data)


def _funnel_run(allow_funnel: bool):
    """`_run` factice : nom MagicDNS, `serve status` puis publication réussie."""

    def fake_run(settings, *args, **kwargs):
        if args[:2] == ("serve", "status"):
            return _completed(0, _serve_status_json(allow_funnel))
        if args[:1] == ("status",):
            return _completed(0, _status_json())
        return _completed(0, "Success.")

    return fake_run


# ---------------------------------------------------------------------------
# serve_settings
# ---------------------------------------------------------------------------


def test_serve_settings_disabled_by_default() -> None:
    """Sans BRAINED_MCP_TAILSCALE_SERVE, rien n'est exposé."""
    assert tailscale.serve_settings(port=8765, environ={}) is None


@pytest.mark.parametrize("value", ["0", "false", "no", "off", ""])
def test_serve_settings_explicitly_disabled(value: str) -> None:
    environ = {"BRAINED_MCP_TAILSCALE_SERVE": value}
    assert tailscale.serve_settings(port=8765, environ=environ) is None


def test_serve_settings_defaults() -> None:
    """Défauts : HTTPS 443 vers l'écoute locale du port MCP."""
    settings = _settings()
    assert settings.https_port == 443
    assert settings.target == "http://127.0.0.1:8765"
    assert settings.command == ("tailscale",)


def test_serve_settings_reads_env() -> None:
    settings = _settings(
        BRAINED_MCP_TAILSCALE_HTTPS_PORT="8443",
        BRAINED_MCP_TAILSCALE_BIN="sudo tailscale",
    )
    assert settings.https_port == 8443
    assert settings.command == ("sudo", "tailscale")


def test_serve_settings_port_from_env() -> None:
    """Sans port explicite, le port MCP vient de l'environnement."""
    environ = {"BRAINED_MCP_TAILSCALE_SERVE": "auto", "BRAINED_MCP_PORT": "9100"}
    settings = tailscale.serve_settings(environ=environ)
    assert settings is not None
    assert settings.target == "http://127.0.0.1:9100"


def test_serve_settings_funnel_off_by_default() -> None:
    settings = _settings()
    assert settings.funnel is False
    assert tailscale.mode(settings) == "serve"


@pytest.mark.parametrize("value", ["1", "true", "yes", "on"])
def test_serve_settings_funnel_enabled(value: str) -> None:
    """BRAINED_MCP_TAILSCALE_FUNNEL publie hors du tailnet (même URL)."""
    settings = _settings(BRAINED_MCP_TAILSCALE_FUNNEL=value)
    assert settings.funnel is True
    assert tailscale.mode(settings) == "funnel"


# ---------------------------------------------------------------------------
# URL publique
# ---------------------------------------------------------------------------


def test_public_url_uses_magicdns_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Le nom MagicDNS de `tailscale status` donne l'URL HTTPS (port 443 nu)."""
    monkeypatch.setattr(
        tailscale, "_run", lambda *args, **kwargs: _completed(0, _status_json())
    )
    assert tailscale.public_url(_settings()) == "https://poste.tailnet-abc.ts.net"


def test_public_url_keeps_custom_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        tailscale, "_run", lambda *args, **kwargs: _completed(0, _status_json())
    )
    settings = _settings(BRAINED_MCP_TAILSCALE_HTTPS_PORT="8443")
    assert tailscale.public_url(settings) == "https://poste.tailnet-abc.ts.net:8443"


def test_public_url_empty_when_tailscale_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        tailscale,
        "_run",
        lambda *args, **kwargs: _completed(1, "", "not logged in"),
    )
    assert tailscale.public_url(_settings()) == ""


def test_public_url_empty_without_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise FileNotFoundError("tailscale")

    monkeypatch.setattr(tailscale, "_run", boom)
    assert tailscale.public_url(_settings()) == ""


def test_tailnet_hostname_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(args)
        return _completed(0, _status_json())

    monkeypatch.setattr(tailscale, "_run", fake_run)
    settings = _settings()
    tailscale.tailnet_hostname(settings)
    tailscale.tailnet_hostname(settings)
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# enable
# ---------------------------------------------------------------------------


def test_enable_runs_serve_bg(monkeypatch: pytest.MonkeyPatch) -> None:
    """La commande lancée est `tailscale serve --bg --https=443 <cible>`."""
    commands = []

    def fake_run(settings, *args, **kwargs):
        commands.append([*settings.command, *args])
        if args[0] == "status":
            return _completed(0, _status_json())
        return _completed(0, "Success.")

    monkeypatch.setattr(tailscale, "_run", fake_run)
    message = tailscale.enable(_settings())

    served = [cmd for cmd in commands if "--bg" in cmd]
    assert served == [
        [
            "tailscale",
            "serve",
            "--bg",
            "--https=443",
            "http://127.0.0.1:8765",
        ]
    ]
    assert "https://poste.tailnet-abc.ts.net" in message
    assert tailscale.last_public_url() == "https://poste.tailnet-abc.ts.net"


def test_enable_runs_funnel_instead_of_serve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Funnel : même cible, sous-commande `funnel` et message « public »."""
    commands = []

    def fake_run(settings, *args, **kwargs):
        commands.append([*settings.command, *args])
        return _completed(0, _status_json()) if args[0] == "status" else _completed(0)

    monkeypatch.setattr(tailscale, "_run", fake_run)
    message = tailscale.enable(_settings(BRAINED_MCP_TAILSCALE_FUNNEL="true"))

    published = [cmd for cmd in commands if "--bg" in cmd]
    assert published == [
        [
            "tailscale",
            "funnel",
            "--bg",
            "--https=443",
            "http://127.0.0.1:8765",
        ]
    ]
    assert "Funnel" in message
    assert "outside the tailnet" in message
    assert tailscale.last_public_url() == "https://poste.tailnet-abc.ts.net"


def test_enable_funnel_failure_mentions_acl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Funnel refusé par les ACL : le message indique quoi autoriser."""
    monkeypatch.setattr(
        tailscale,
        "_run",
        lambda *args, **kwargs: _completed(1, "", "funnel not enabled for this node"),
    )
    message = tailscale.enable(_settings(BRAINED_MCP_TAILSCALE_FUNNEL="true"))
    assert "funnel not enabled" in message
    assert "nodeAttrs" in message
    assert "admin/acls" in message


def test_enable_reports_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un échec (HTTPS non activé) est rapporté, sans lever."""
    monkeypatch.setattr(
        tailscale,
        "_run",
        lambda *args, **kwargs: _completed(1, "", "HTTPS is not enabled"),
    )
    message = tailscale.enable(_settings())
    assert "HTTPS is not enabled" in message
    assert tailscale.last_public_url() == ""


def test_enable_reports_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise FileNotFoundError("tailscale")

    monkeypatch.setattr(tailscale, "_run", boom)
    message = tailscale.enable(_settings())
    assert "BRAINED_MCP_TAILSCALE_BIN" in message


def test_enable_with_sudo(monkeypatch: pytest.MonkeyPatch) -> None:
    commands = []

    def fake_run(settings, *args, **kwargs):
        commands.append([*settings.command, *args])
        return _completed(0, _status_json()) if args[0] == "status" else _completed(0)

    monkeypatch.setattr(tailscale, "_run", fake_run)
    tailscale.enable(_settings(BRAINED_MCP_TAILSCALE_BIN="sudo tailscale"))
    served = [cmd for cmd in commands if "--bg" in cmd]
    assert served[0][:3] == ["sudo", "tailscale", "serve"]


# ---------------------------------------------------------------------------
# Issuer OAuth
# ---------------------------------------------------------------------------


def test_environ_with_public_url_fills_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        tailscale, "_run", lambda *args, **kwargs: _completed(0, _status_json())
    )
    env = tailscale.environ_with_public_url(_settings(), environ={})
    assert env["BRAINED_MCP_PUBLIC_URL"] == "https://poste.tailnet-abc.ts.net"


def test_environ_with_public_url_keeps_explicit_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Une URL publique déjà configurée n'est pas écrasée."""
    monkeypatch.setattr(
        tailscale, "_run", lambda *args, **kwargs: _completed(0, _status_json())
    )
    environ = {"BRAINED_MCP_PUBLIC_URL": "https://mcp.example.com"}
    env = tailscale.environ_with_public_url(_settings(), environ=environ)
    assert env["BRAINED_MCP_PUBLIC_URL"] == "https://mcp.example.com"


def test_environ_with_public_url_does_not_mutate_os_environ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BRAINED_MCP_PUBLIC_URL", raising=False)
    monkeypatch.delenv("BRAINDED_MCP_PUBLIC_URL", raising=False)
    monkeypatch.setattr(
        tailscale, "_run", lambda *args, **kwargs: _completed(0, _status_json())
    )
    tailscale.environ_with_public_url(_settings(), environ={"BRAINED_MCP_TOKEN": "t"})
    assert "BRAINED_MCP_PUBLIC_URL" not in os.environ


# ---------------------------------------------------------------------------
# binary_missing
# ---------------------------------------------------------------------------


def test_binary_missing_checks_tailscale_after_sudo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`sudo tailscale` est testé sur `tailscale`, pas sur `sudo`."""
    probed = []

    def fake_which(name: str):
        probed.append(name)
        return "/usr/bin/tailscale"

    monkeypatch.setattr(tailscale.shutil, "which", fake_which)
    settings = _settings(BRAINED_MCP_TAILSCALE_BIN="sudo tailscale")
    assert tailscale.binary_missing(settings) is False
    assert probed == ["tailscale"]


def test_binary_missing_true_without_tailscale(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tailscale.shutil, "which", lambda name: None)
    assert tailscale.binary_missing(_settings()) is True


# ---------------------------------------------------------------------------
# Résumé affiché dans la GUI (ktem.mcp.server.endpoint_summary)
# ---------------------------------------------------------------------------


def _server_with_env(monkeypatch: pytest.MonkeyPatch, **env: str):
    from ktem.mcp import server

    for name in (
        "BRAINED_MCP_PORT",
        "BRAINED_MCP_HOST",
        "BRAINED_MCP_TAILSCALE_SERVE",
        "BRAINED_MCP_TAILSCALE_FUNNEL",
        "BRAINED_MCP_TAILSCALE_BIN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BRAINED_MCP_TOKEN", "jeton")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return server


def test_endpoint_summary_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    from ktem.mcp import server

    monkeypatch.delenv("BRAINED_MCP_TOKEN", raising=False)
    monkeypatch.delenv("BRAINDED_MCP_TOKEN", raising=False)
    assert "inactive" in server.endpoint_summary()


def test_endpoint_summary_tailnet_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sans BRAINED_MCP_TAILSCALE_SERVE, le résumé dit comment l'activer."""
    server = _server_with_env(monkeypatch)
    summary = server.endpoint_summary()
    assert "http://127.0.0.1:8765/mcp" in summary
    assert "BRAINED_MCP_TAILSCALE_SERVE=true" in summary


def test_endpoint_summary_reports_missing_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tailscale absent : le résumé nomme la commande introuvable."""
    server = _server_with_env(monkeypatch, BRAINED_MCP_TAILSCALE_SERVE="true")
    monkeypatch.setattr(tailscale.shutil, "which", lambda name: None)
    summary = server.endpoint_summary()
    assert "not found" in summary
    assert "tailscale" in summary


def test_endpoint_summary_shows_tailnet_url(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _server_with_env(monkeypatch, BRAINED_MCP_TAILSCALE_SERVE="true")
    monkeypatch.setattr(tailscale.shutil, "which", lambda name: "/usr/bin/tailscale")
    monkeypatch.setattr(
        tailscale, "_run", lambda *args, **kwargs: _completed(0, _status_json())
    )
    summary = server.endpoint_summary()
    assert "https://poste.tailnet-abc.ts.net/mcp" in summary


def test_endpoint_summary_reports_funnel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avec Funnel réellement appliqué, le résumé annonce une URL publique."""
    server = _server_with_env(
        monkeypatch,
        BRAINED_MCP_TAILSCALE_SERVE="true",
        BRAINED_MCP_TAILSCALE_FUNNEL="true",
    )
    monkeypatch.setattr(tailscale.shutil, "which", lambda name: "/usr/bin/tailscale")
    monkeypatch.setattr(
        tailscale,
        "_run",
        _funnel_run(allow_funnel=True),
    )
    summary = server.endpoint_summary()
    assert "public (Funnel)" in summary
    assert "https://poste.tailnet-abc.ts.net/mcp" in summary
    assert "OAuth" in summary


def test_endpoint_summary_warns_when_funnel_not_applied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Funnel demandé mais refusé : le résumé le dit au lieu de mentir."""
    server = _server_with_env(
        monkeypatch,
        BRAINED_MCP_TAILSCALE_SERVE="true",
        BRAINED_MCP_TAILSCALE_FUNNEL="true",
    )
    monkeypatch.setattr(tailscale.shutil, "which", lambda name: "/usr/bin/tailscale")
    monkeypatch.setattr(tailscale, "_run", _funnel_run(allow_funnel=False))
    summary = server.endpoint_summary()
    assert "not applied" in summary
    assert "tailnet only" in summary


def test_funnel_public_reads_allow_funnel(monkeypatch: pytest.MonkeyPatch) -> None:
    """`funnel_public` lit AllowFunnel, pas la simple demande d'exposition."""

    def fake_run(settings, *args, **kwargs):
        return _completed(0, _serve_status_json(allow_funnel=True))

    monkeypatch.setattr(tailscale, "_run", fake_run)
    assert tailscale.funnel_public(_settings(BRAINED_MCP_TAILSCALE_FUNNEL="true"))


def test_funnel_public_false_when_serve_only(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(settings, *args, **kwargs):
        return _completed(0, _serve_status_json(allow_funnel=False))

    monkeypatch.setattr(tailscale, "_run", fake_run)
    assert not tailscale.funnel_public(_settings(BRAINED_MCP_TAILSCALE_FUNNEL="true"))
    # sans Funnel demandé, aucun appel n'est nécessaire
    assert not tailscale.funnel_public(_settings())


def test_last_message_keeps_previous_serve_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Un échec de Funnel reste lisible : c'est ce que l'interface affiche."""
    monkeypatch.setattr(
        tailscale,
        "_run",
        lambda *args, **kwargs: _completed(
            1, "", "Funnel is not enabled for your tailnet"
        ),
    )
    tailscale.enable(_settings(BRAINED_MCP_TAILSCALE_FUNNEL="true"))
    assert "Funnel is not enabled" in tailscale.last_message()
