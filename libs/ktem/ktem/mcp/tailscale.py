"""Exposition de l'endpoint MCP sur le tailnet via ``tailscale serve``.

Le serveur MCP écoute sur 127.0.0.1 : rien n'est ouvert sur l'IP publique ni sur
une autre interface. ``tailscale serve`` publie ce port en HTTPS sur le nom
MagicDNS de la machine (``https://<machine>.<tailnet>.ts.net``) : le certificat
est géré par Tailscale, aucun port entrant n'est demandé, et seuls les nœuds du
tailnet joignent le service.

Activé par ``BRAINED_MCP_TAILSCALE_SERVE=true`` (ou ``auto``), l'app lance une
fois le port MCP en écoute :

    tailscale serve --bg --https=443 http://127.0.0.1:8765

``BRAINED_MCP_TAILSCALE_FUNNEL=true`` remplace ``serve`` par ``funnel`` : même
URL MagicDNS, mais joignable depuis Internet (les connecteurs hébergés, type
mammouth.ai, appellent l'endpoint depuis leurs propres serveurs). Le jeton
``BRAINED_MCP_TOKEN`` et l'authorization server OAuth restent obligatoires.

``--bg`` rend la configuration persistante : elle survit à l'arrêt de l'app.
Pour la retirer : ``tailscale serve --https=443 off`` (ce port seul) ou
``tailscale serve reset`` (toute la configuration serve de la machine).

L'URL tailnet sert aussi d'``issuer`` OAuth : ``environ_with_public_url`` la
propose comme ``BRAINED_MCP_PUBLIC_URL`` quand cette variable est vide, sinon
les métadonnées annonceraient ``http://127.0.0.1:8765`` et un client distant ne
pourrait pas s'authentifier.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from typing import Mapping, Optional

logger = logging.getLogger(__name__)

DEFAULT_HTTPS_PORT = 443

#: Hôtes d'écoute qui ne sortent pas de la machine.
LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")

#: Nom MagicDNS déjà résolu, par commande tailscale (évite un appel par affichage).
_hostname_cache: dict = {}

#: Dernière URL tailnet publiée par ``enable`` (affichage GUI, messages de statut).
_last_url = ""

#: Message du dernier ``enable`` : un échec de ``tailscale funnel`` doit rester
#: visible dans l'interface, pas seulement dans la console de lancement.
_last_message = ""


@dataclass(frozen=True)
class ServeSettings:
    """Paramètres de l'exposition ``tailscale serve`` / ``funnel``."""

    https_port: int
    target: str
    command: tuple
    funnel: bool = False


def _env(
    name: str, environ: Optional[Mapping[str, str]] = None, default: str = ""
) -> str:
    from brained_search.mcp_server import env_value

    return env_value(name, environ, default)


def _truthy(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on", "auto")


def serve_settings(
    port: Optional[int] = None, environ: Optional[Mapping[str, str]] = None
) -> Optional[ServeSettings]:
    """Configuration ``tailscale serve`` (ou ``funnel``), ou ``None`` si off.

    - ``BRAINED_MCP_TAILSCALE_SERVE`` : ``true``/``auto`` active l'exposition
      (vide ou ``false`` = inactif) ;
    - ``BRAINED_MCP_TAILSCALE_FUNNEL`` : ``true`` publie sur Internet au lieu du
      seul tailnet (même URL MagicDNS, mais joignable par n'importe qui) ;
    - ``BRAINED_MCP_TAILSCALE_HTTPS_PORT`` : port HTTPS du tailnet (443 par
      défaut, donc pas de port dans l'URL) ;
    - ``BRAINED_MCP_TAILSCALE_BIN`` : commande à lancer (``sudo tailscale`` si
      le démon n'est pas accessible à l'utilisateur de l'app).
    """
    if not _truthy(_env("MCP_TAILSCALE_SERVE", environ)):
        return None

    if port is None:
        port = int(_env("MCP_PORT", environ, "8765"))
    https_port = int(_env("MCP_TAILSCALE_HTTPS_PORT", environ, str(DEFAULT_HTTPS_PORT)))
    command = tuple(shlex.split(_env("MCP_TAILSCALE_BIN", environ, "tailscale")))
    if not command:
        command = ("tailscale",)
    return ServeSettings(
        https_port=https_port,
        target=f"http://127.0.0.1:{port}",
        command=command,
        funnel=_truthy(_env("MCP_TAILSCALE_FUNNEL", environ)),
    )


def mode(settings: ServeSettings) -> str:
    """Sous-commande à lancer : ``funnel`` (public) ou ``serve`` (tailnet)."""
    return "funnel" if settings.funnel else "serve"


def _run(settings: ServeSettings, *args: str, timeout: float = 30.0):
    """Exécute ``tailscale <args>`` (point d'injection unique pour les tests)."""
    return subprocess.run(
        [*settings.command, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def tailnet_hostname(
    settings: ServeSettings, environ: Optional[Mapping[str, str]] = None
) -> str:
    """Nom MagicDNS de la machine (``machine.tailnet.ts.net``), ou ``""``."""
    cached = _hostname_cache.get(settings.command)
    if cached is not None:
        return cached

    try:
        proc = _run(settings, "status", "--json")
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning(
            "Exposition tailnet : `tailscale status` injoignable (%s). "
            "Installez Tailscale sur l'hôte, ou renseignez "
            "BRAINED_MCP_TAILSCALE_BIN.",
            e,
        )
        return ""
    if proc.returncode != 0:
        logger.warning(
            "Exposition tailnet : `tailscale status` a échoué (%s) : %s",
            proc.returncode,
            (proc.stderr or "").strip(),
        )
        return ""
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError as e:
        logger.warning(
            "Exposition tailnet : réponse de `tailscale status` illisible (%s)", e
        )
        return ""

    host = str((data.get("Self") or {}).get("DNSName") or "").strip().rstrip(".")
    if host:
        _hostname_cache[settings.command] = host
    return host


def binary_missing(settings: ServeSettings) -> bool:
    """Vrai si la commande tailscale est introuvable sur la machine.

    Vérifie le dernier mot de la commande, pour que ``sudo tailscale`` soit
    testé sur ``tailscale`` et non sur ``sudo``.
    """
    return shutil.which(settings.command[-1]) is None


def public_url(
    settings: ServeSettings, environ: Optional[Mapping[str, str]] = None
) -> str:
    """URL HTTPS du tailnet pour cet endpoint, ou ``""`` si indéterminable."""
    host = tailnet_hostname(settings, environ)
    if not host:
        return ""
    if settings.https_port == DEFAULT_HTTPS_PORT:
        return f"https://{host}"
    return f"https://{host}:{settings.https_port}"


def environ_with_public_url(
    settings: ServeSettings, environ: Optional[Mapping[str, str]] = None
) -> dict:
    """Environnement où ``BRAINED_MCP_PUBLIC_URL`` vaut l'URL tailnet.

    Copie de l'environnement (aucune variable globale n'est modifiée) : l'URL
    explicite déjà renseignée est conservée, sinon l'URL tailnet sert d'issuer
    OAuth au mini serveur d'autorisation de l'endpoint.
    """
    env = dict(os.environ if environ is None else environ)
    if _env("MCP_PUBLIC_URL", env).strip():
        return env
    url = public_url(settings, env)
    if url:
        env["BRAINED_MCP_PUBLIC_URL"] = url
    return env


def funnel_public(
    settings: ServeSettings, environ: Optional[Mapping[str, str]] = None
) -> bool:
    """Le port est-il réellement publié par Funnel (et pas seulement demandé) ?

    ``tailscale funnel`` peut échouer (Funnel non autorisé pour le tailnet) en
    laissant la configuration ``serve`` précédente en place : l'environnement ne
    suffit donc pas, on relit ``AllowFunnel`` dans ``serve status --json``.
    """
    if not settings.funnel:
        return False
    try:
        proc = _run(settings, "serve", "status", "--json")
    except (OSError, subprocess.SubprocessError):
        return False
    if proc.returncode != 0:
        return False
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError:
        return False
    allowed = data.get("AllowFunnel") or {}
    suffix = f":{settings.https_port}"
    return any(bool(public) for key, public in allowed.items() if key.endswith(suffix))


def enable(settings: ServeSettings, environ: Optional[Mapping[str, str]] = None) -> str:
    """Publie le port MCP (tailnet ou Internet) et retourne un message de statut.

    Ne lève pas : l'échec (Tailscale absent, certificats HTTPS désactivés dans
    la console d'administration, droits sur le démon, Funnel non autorisé par
    les ACL du tailnet) est rapporté dans le message, pour être journalisé et
    affiché sans interrompre l'app.
    """
    global _last_message

    _last_message = _publish(settings, environ)
    return _last_message


def _publish(
    settings: ServeSettings, environ: Optional[Mapping[str, str]] = None
) -> str:
    global _last_url

    command = mode(settings)
    try:
        proc = _run(
            settings,
            command,
            "--bg",
            f"--https={settings.https_port}",
            settings.target,
        )
    except OSError as e:
        return (
            f"Tailnet exposure impossible ({e}): install Tailscale on the "
            "host, or point BRAINED_MCP_TAILSCALE_BIN to the binary."
        )
    except subprocess.SubprocessError as e:
        return (
            f"Tailnet exposure cancelled: `tailscale {command}` did not "
            f"complete ({e})."
        )

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        return (
            f"`tailscale {command}` failed ({proc.returncode}): "
            f"{detail or 'no message'} — check that MagicDNS HTTPS is enabled "
            "for the tailnet and that the user can drive tailscaled."
            + (
                " For Funnel, the tailnet must allow it (console → "
                "https://login.tailscale.com/admin/acls, rule "
                '`"nodeAttrs": [{"target": ["autogroup:member"], "attr": '
                '["funnel"]}]`) and MagicDNS HTTPS must stay enabled.'
                if settings.funnel
                else ""
            )
        )

    url = public_url(settings, environ)
    _last_url = url
    if settings.funnel:
        return (
            f"MCP endpoint publicly exposed (Tailscale Funnel): "
            f"{url or settings.target} (HTTPS proxy to {settings.target}) — "
            "reachable outside the tailnet; the token is still required."
        )
    return (
        f"MCP endpoint exposed on the tailnet: {url or settings.target} "
        f"(Tailscale HTTPS proxy to {settings.target})."
    )


def last_public_url() -> str:
    """URL publiée par le dernier ``enable`` réussi (``""`` sinon)."""
    return _last_url


def last_message() -> str:
    """Message du dernier ``enable`` (succès ou échec), pour l'affichage GUI."""
    return _last_message
