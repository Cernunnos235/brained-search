"""Serveur MCP `brained_search` hébergé par l'app ktem.

Le serveur standalone (``python -m brained_search.mcp_server``) ne voit pas les
index Kotaemon et se réduit au web (ou à un répertoire de documents). Ici, le
serveur MCP démarre dans le processus de l'app et réutilise l'orchestrateur du
GUI (``ktem.brained_search_bridge``) : index fichiers avec les droits
utilisateur appliqués dans le retriever, reranker ktem, sum_LLM/sel_LLM ktem,
vérificateur de citations, SearXNG + Jina.

Un endpoint = un utilisateur (``BRAINED_MCP_USER``, défaut ``default``) : les
outils appliquent les droits de lecture de cet utilisateur, il ne faut pas
partager un endpoint entre plusieurs personnes. Sans ``BRAINED_MCP_TOKEN``, le
serveur ne démarre pas (HTTP sans authentification = n'importe qui lit les
documents) ; ``BRAINED_MCP_ENABLED=false`` le désactive explicitement.

Outils exposés (ordre de priorité) :
  1. la sélection cochée dans la GUI (Resources → Outils MCP), persistée dans
     ``KH_APP_DATA_DIR/mcp_tools.json`` ;
  2. ``BRAINED_MCP_TOOLS`` (liste séparée par des virgules) ;
  3. tous les outils fixes sauf ceux de :data:`DEFAULT_DISABLED_TOOLS`
     (``rag_search``, ``effective_config``, ``list_repo_files`` et les trois
     outils de mémoire, décochés par défaut) et tous les outils de plugins
     actifs.
``restart_mcp_server`` relance l'endpoint à chaud après un changement.

Exposition sur le tailnet : avec ``BRAINED_MCP_TAILSCALE_SERVE=true``, l'app
lance ``tailscale serve`` vers l'écoute locale dès que le port répond (voir
``ktem.mcp.tailscale``) ; l'endpoint reste sur 127.0.0.1 et les clients du
tailnet passent par l'HTTPS de Tailscale.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_MCP_USER = "default"

# état du service : thread hôte + serveur uvicorn courant (pour l'arrêt à chaud)
_state: dict = {"thread": None, "uvicorn": None}


def mcp_user() -> str:
    """Utilisateur dont les droits s'appliquent aux appels MCP."""
    from brained_search.mcp_server import env_value

    return env_value("MCP_USER").strip() or DEFAULT_MCP_USER


# --------------------------------------------------------------- sélection
def _tools_config_path() -> Path:
    from theflow.settings import settings as flowsettings

    app_data = getattr(flowsettings, "KH_APP_DATA_DIR", ".")
    return Path(app_data) / "mcp_tools.json"


def read_tools_selection() -> Optional[set]:
    """Sélection d'outils persistée par la GUI, ou ``None`` si absente.

    ``{"tools": null}`` = tous les outils ; ``{"tools": []}`` = aucun.
    """
    path = _tools_config_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        tools = data.get("tools")
        if tools is None:
            return None
        return {str(tool) for tool in tools}
    except Exception as e:  # fichier corrompu : repli sur l'env / tous
        logger.warning("Lecture de %s impossible (%s) ; sélection ignorée", path, e)
        return None


def write_tools_selection(tools: Optional[set]) -> None:
    """Persiste la sélection cochée dans la GUI (écrase le fichier)."""
    path = _tools_config_path()
    payload = {"tools": sorted(tools) if tools is not None else None}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def selected_tools() -> Optional[set]:
    """Outils à exposer : sélection GUI > ``BRAINED_MCP_TOOLS`` > défaut.

    ``None`` signifie « aucune sélection enregistrée » : la sélection par
    défaut est alors :func:`default_tools`, plus tous les outils de plugins
    actifs (voir :func:`selected_plugin_tools`).
    """
    gui = read_tools_selection()
    if gui is not None:
        return gui

    from brained_search.mcp_server import env_value, parse_tools

    return parse_tools(env_value("MCP_TOOLS"))


#: Outils décochés dans Resources → MCP tools tant que personne ne les coche.
#: ``rag_search`` interroge les index documentaires internes : le laisser
#: exposé par défaut élargit la surface sans qu'on l'ait demandé.
#: ``effective_config`` et ``list_repo_files`` disent trop de l'installation et
#: du dépôt pour être exposés sans geste explicite, et les trois outils de
#: mémoire touchent des données personnelles : eux aussi décochés par défaut.
DEFAULT_DISABLED_TOOLS: tuple[str, ...] = (
    "rag_search",
    "effective_config",
    "list_repo_files",
    "memory_recall",
    "memory_save_fact",
    "memory_forget",
)


def default_tools() -> set:
    """Sélection par défaut : tous les outils fixes sauf les décochés.

    C'est ce qu'expose l'endpoint (et la boîte à outils des agents du Chat)
    sans ``mcp_tools.json`` ni ``BRAINED_MCP_TOOLS``. Une sélection explicite
    qui contient un outil décoché l'expose normalement.
    """
    from brained_search.mcp_server import ALL_TOOLS

    return set(ALL_TOOLS) - set(DEFAULT_DISABLED_TOOLS)


def tool_enabled(tool: str, selection: Optional[set]) -> bool:
    """L'outil est-il exposé pour cette sélection (``None`` = défaut) ?"""
    if selection is None:
        return tool not in DEFAULT_DISABLED_TOOLS
    return tool in selection


#: Préfixe des outils MCP dynamiques (un par plugin de pipeline ``output``).
PLUGIN_TOOL_PREFIX = "plugin_"

#: Sentinelle « sélection non fournie » (``None`` veut dire « tous les outils »).
_SELECTION_UNSET: object = object()


def selected_plugin_tools(selection=_SELECTION_UNSET) -> Optional[set]:
    """Sous-sélection d'outils ``plugin_<name>`` déduite de la sélection GUI.

    ``None`` (aucune sélection : tous les outils) reste ``None`` — les plugins
    actifs sont alors tous exposés. Une sélection explicite ne laisse passer que
    ses entrées ``plugin_…`` : un outil de plugin n'est donc **jamais** exposé
    en contournant ``mcp_tools.json``. L'interface doit lister les outils de
    plugins (:func:`available_plugin_tools`) pour qu'ils puissent y être cochés.

    ``selection`` vaut par défaut le résultat de :func:`selected_tools`.
    """
    if selection is _SELECTION_UNSET:
        selection = selected_tools()
    if selection is None:
        return None
    return {str(name) for name in selection if str(name).startswith(PLUGIN_TOOL_PREFIX)}


def selected_fixed_tools(selection) -> Optional[set]:
    """Part de la sélection qui désigne des outils **fixes**.

    Les noms ``plugin_…`` sont retirés : ils sont exposés par ``plugin_tools``
    et non par ``tools`` (sinon ``create_server`` les signalerait comme
    inconnus). ``None`` reste ``None`` (tous les outils fixes).
    """
    if selection is None:
        return None
    return {
        str(name) for name in selection if not str(name).startswith(PLUGIN_TOOL_PREFIX)
    }


def available_plugin_tools() -> list[str]:
    """Outils MCP dynamiques des plugins actifs (à intégrer à la sélection).

    Dérivé des manifestes (``enabled`` + allowlist ``BRAINED_PIPELINE_PLUGINS``,
    cible ``output``) : aucun ``plugin.py`` n'est importé. La liste ne change
    qu'après reconstruction du serveur MCP (restart de l'endpoint).
    """
    from brained_search.mcp_server import plugin_tool_names

    return plugin_tool_names()


def build_mcp_server(app, user_id: str = DEFAULT_MCP_USER):
    """Serveur MCP complet (index ktem + web) pour cet utilisateur.

    L'orchestrateur vient de ``ktem.brained_search_bridge.get_orchestrator`` :
    mêmes composants que l'onglet « Recherche unifiée », donc mêmes index,
    mêmes droits, mêmes modèles. ``create_server`` en déduit la branche RAG
    (``rag_search`` / ``list_collections``) via ``config.rag_backend``, et
    n'expose que les outils sélectionnés (GUI, sinon ``BRAINED_MCP_TOOLS``,
    sinon :func:`default_tools` — donc sans les outils décochés par défaut).

    Les outils de plugins (``plugin_<name>``) suivent la **même** sélection :
    ``plugin_tools=None`` (sélection « tous ») expose tous les plugins actifs,
    une sélection explicite n'expose que les entrées ``plugin_…`` qu'elle
    contient. Les outils fixes ne sont pas affectés.
    """
    from brained_search.mcp_server import create_server
    from ktem.brained_search_bridge import get_orchestrator

    selection = selected_tools()
    fixed = selected_fixed_tools(selection)
    return create_server(
        get_orchestrator(app, user_id),
        tools=default_tools() if fixed is None else fixed,
        plugin_tools=selected_plugin_tools(selection),
    )


def _serve(app, settings, user_id: str) -> None:
    """Construit puis sert l'endpoint MCP (thread dédié).

    La construction (orchestrateur du GUI : reranker, LLM, backend RAG) est
    faite ici et non au démarrage de l'app : un modèle à télécharger ne doit
    pas retarder l'affichage de la GUI. ``uvicorn.Server`` est piloté
    manuellement pour permettre l'arrêt à chaud (``restart_mcp_server``).
    """
    import uvicorn
    from brained_search.mcp_server import http_app, oauth_config_from_env

    from . import tailscale

    serve = tailscale.serve_settings(settings.port)
    if serve is not None and settings.host not in tailscale.LOOPBACK_HOSTS:
        logger.warning(
            "Endpoint MCP à l'écoute sur %s alors que tailscale serve le publie "
            "déjà sur le tailnet : laissez BRAINED_MCP_HOST=127.0.0.1 pour que "
            "rien ne réponde hors de la machine.",
            settings.host,
        )

    try:
        server = build_mcp_server(app, user_id)
    except Exception:
        logger.exception("Construction du serveur MCP impossible : endpoint désactivé")
        return

    # L'issuer OAuth doit être l'URL HTTPS du tailnet : sans elle, les
    # métadonnées annoncent l'écoute locale et un client distant ne peut pas
    # s'authentifier.
    oauth = None
    if serve is not None:
        oauth = oauth_config_from_env(tailscale.environ_with_public_url(serve))

    config = uvicorn.Config(
        http_app(server, settings.token, oauth=oauth),
        host=settings.host,
        port=settings.port,
        log_level="info",
    )
    uvi = uvicorn.Server(config)
    _state["uvicorn"] = uvi

    logger.info(
        "Serveur MCP brained_search sur http://%s:%s — index ktem + web pour "
        "l'utilisateur '%s' (bearer token requis)",
        settings.host,
        settings.port,
        user_id,
    )
    if serve is not None:
        threading.Thread(
            target=_expose_on_tailnet,
            args=(serve, settings),
            name="brained-mcp-tailscale",
            daemon=True,
        ).start()
    uvi.run()


def _wait_for_listen(host: str, port: int, timeout: float = 60.0) -> bool:
    """Attend que le port MCP accepte les connexions (uvicorn démarré)."""
    connect_host = {"0.0.0.0": "127.0.0.1", "": "127.0.0.1", "::": "::1"}.get(
        host, host
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((connect_host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def _expose_on_tailnet(serve, settings) -> None:
    """Publie l'endpoint via ``tailscale serve``, une fois le port en écoute.

    Attendre l'écoute évite de laisser une configuration serve pointant sur un
    port mort si uvicorn n'arrive pas à démarrer.
    """
    from . import tailscale

    if not _wait_for_listen(settings.host, settings.port):
        logger.warning(
            "Port MCP %s:%s toujours fermé : exposition tailnet annulée.",
            settings.host,
            settings.port,
        )
        return
    logger.info("%s", tailscale.enable(serve))


def _endpoint_enabled() -> bool:
    """L'endpoint MCP est-il configuré (jeton présent, pas désactivé) ?"""
    from brained_search.mcp_server import http_settings

    return http_settings() is not None


def start_mcp_server(app) -> Optional[threading.Thread]:
    """Démarre l'endpoint MCP dans un thread démon.

    Retourne le thread, ou ``None`` si l'endpoint est désactivé (pas de jeton
    ``BRAINED_MCP_TOKEN``) : dans ce cas l'app continue de servir la GUI
    normalement. Les erreurs de construction du serveur sont journalisées dans
    le thread, sans interrompre l'app.
    """
    from brained_search.mcp_server import http_settings

    settings = http_settings()
    if settings is None:
        logger.info(
            "Serveur MCP non démarré : BRAINED_MCP_TOKEN absent (ou "
            "BRAINED_MCP_ENABLED=false). La GUI reste disponible."
        )
        return None

    thread = threading.Thread(
        target=_serve,
        args=(app, settings, mcp_user()),
        name="brained-mcp",
        daemon=True,
    )
    _state["thread"] = thread
    thread.start()
    return thread


def endpoint_summary() -> str:
    """Résumé affichable de l'endpoint : écoute locale et URL tailnet."""
    from brained_search.mcp_server import http_settings

    from . import tailscale

    settings = http_settings()
    if settings is None:
        return "MCP endpoint inactive (no `BRAINED_MCP_TOKEN`)."

    text = f"MCP endpoint: `http://{settings.host}:{settings.port}/mcp`"
    serve = tailscale.serve_settings(settings.port)
    if serve is None:
        return text + (
            " — tailnet exposure disabled "
            "(`BRAINED_MCP_TAILSCALE_SERVE=true` to enable it)."
        )

    if tailscale.binary_missing(serve):
        command = " ".join(serve.command)
        return text + (
            f" — tailnet: command `{command}` not found (is Tailscale "
            "installed? `BRAINED_MCP_TAILSCALE_BIN`)."
        )

    url = tailscale.public_url(serve) or tailscale.last_public_url()
    if not url:
        return text + " — tailnet: URL unavailable (`tailscale status` fails)."
    if serve.funnel:
        if tailscale.funnel_public(serve):
            return text + (
                f" — public (Funnel): `{url}/mcp` — reachable from the "
                "Internet; the token and OAuth are still required."
            )
        detail = (
            f" Last message: {tailscale.last_message()}"
            if tailscale.last_message()
            else ""
        )
        return text + (
            " — Funnel requested but not applied (`tailscale funnel status` "
            "stays “tailnet only”): allow Funnel in the tailnet ACLs "
            "(https://login.tailscale.com/admin/acls, rule `nodeAttrs` → "
            f"`funnel`), then restart the endpoint.{detail}"
        )
    return text + f" — tailnet: `{url}/mcp` (HTTPS handled by Tailscale)."


def restart_mcp_server(app) -> str:
    """Arrête l'endpoint MCP courant et le relance avec la sélection actuelle.

    Retourne un message de statut affichable dans la GUI. Sans jeton
    ``BRAINED_MCP_TOKEN``, la sélection est seulement enregistrée : elle sera
    appliquée au prochain démarrage de l'app.
    """
    old_uvicorn = _state.get("uvicorn")
    if old_uvicorn is not None:
        old_uvicorn.should_exit = True

    old_thread = _state.get("thread")
    if old_thread is not None and old_thread.is_alive():
        old_thread.join(timeout=10)
    if old_thread is not None and old_thread.is_alive():
        logger.warning(
            "L'ancien endpoint MCP n'a pas arrêté à temps : le nouveau peut "
            "échouer à occuper le port (attendez quelques secondes et "
            "réappliquez)."
        )

    tools = selected_fixed_tools(selected_tools())
    exposed = ", ".join(sorted(default_tools() if tools is None else tools)) or "none"

    if not _endpoint_enabled():
        return (
            f"Selection saved (tools: {exposed}). MCP endpoint disabled: no "
            "BRAINED_MCP_TOKEN. It will be applied on the next start."
        )

    thread = start_mcp_server(app)
    if thread is None:
        return (
            f"Selection saved (tools: {exposed}), but the endpoint could not "
            "restart (see the logs)."
        )

    from . import tailscale

    message = f"MCP endpoint restarted — exposed tools: {exposed}."
    url = tailscale.last_public_url()
    if url:
        message += f" Tailnet: {url}/mcp."
    return message
