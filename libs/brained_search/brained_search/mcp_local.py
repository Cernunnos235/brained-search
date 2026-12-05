"""Client MCP « en processus » : la surface d'outils vue par un client.

Les agents du Chat doivent disposer des outils **exactement** comme un chatbot
externe branché sur l'endpoint MCP : mêmes noms, mêmes descriptions, mêmes
schémas d'arguments, même validation, mêmes erreurs. Pour que cette égalité soit
structurelle (et pas une copie qui dérive), ce module ne redéfinit rien : il
lit la surface de l'objet ``FastMCP`` construit par
:func:`brained_search.mcp_server.create_server` et appelle ses outils par le même
chemin que le transport HTTP.

- ``list_tools`` : ce que ``tools/list`` renvoie (``name``, ``description``,
  ``inputSchema``) ;
- ``call_tool`` : ce que ``tools/call`` produit, normalisé comme le fait
  ``mcp.server.lowlevel.server`` (contenu non structuré joint par des sauts de
  ligne, erreur d'outil rendue en contenu ``is_error`` au lieu d'une exception).

Le serveur n'est pas modifié : aucune signature, description ou option n'est
ajoutée, retirée ou reformulée ici.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSpec:
    """Un outil tel qu'un client MCP le découvre dans ``tools/list``."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def openai_schema(self) -> dict[str, Any]:
        """Forme « function calling » attendue par les modèles du pool ktem."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters or {"type": "object", "properties": {}},
            },
        }


@dataclass(frozen=True)
class ToolResult:
    """Résultat d'un appel d'outil, tel que le modèle doit le lire."""

    text: str
    is_error: bool = False


def _run(coroutine):
    """Exécute une coroutine depuis un contexte synchrone (Gradio, tests).

    Un générateur Gradio n'a pas de boucle d'événements ; un hôte asynchrone en
    a déjà une. Dans ce second cas la coroutine part dans son propre thread avec
    sa propre boucle.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coroutine)).result()


async def _tool_specs(server) -> list[ToolSpec]:
    tools = await server.list_tools()
    return [
        ToolSpec(
            name=tool.name,
            description=tool.description or "",
            parameters=dict(tool.inputSchema or {}),
        )
        for tool in tools
    ]


def list_tools(server) -> list[ToolSpec]:
    """Surface d'outils du serveur, dans l'ordre de ``tools/list``."""
    return _run(_tool_specs(server))


def _block_text(block: Any) -> str:
    text = getattr(block, "text", None)
    if text is not None:
        return str(text)
    mime = getattr(block, "mimeType", None)
    if mime:
        return f"[Binary data: {mime}]"
    return str(block)


def _content_text(content: Any) -> str:
    """Texte du contenu non structuré, comme le client MCP le reçoit."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        # contenu structuré seul : le serveur le sérialise en JSON indenté
        return json.dumps(content, ensure_ascii=False, indent=2)
    if isinstance(content, Sequence):
        return "\n".join(_block_text(block) for block in content)
    return str(content)


def _normalise_result(result: Any) -> str:
    """Applique la normalisation de sortie de ``mcp.server.lowlevel.server``.

    Un outil annoté retourne ``(contenu non structuré, contenu structuré)`` :
    c'est le premier que lisent les clients, le second n'étant qu'un doublon
    validé. On ne garde donc que ce que le modèle verrait par HTTP.
    """
    if isinstance(result, tuple) and len(result) == 2:
        return _content_text(result[0])
    return _content_text(result)


async def _call(server, name: str, arguments: Optional[Mapping]) -> ToolResult:
    try:
        result = await server.call_tool(name, dict(arguments or {}))
    except Exception as e:  # même contrat que le transport : erreur en contenu
        logger.info("outil MCP %s en échec : %s", name, e)
        return ToolResult(text=str(e) or e.__class__.__name__, is_error=True)
    return ToolResult(text=_normalise_result(result))


def call_tool(server, name: str, arguments: Optional[Mapping] = None) -> ToolResult:
    """Appelle un outil du serveur avec la validation du serveur.

    Une erreur d'outil (arguments invalides, identifiant inconnu, panne d'un
    fournisseur) revient dans ``ToolResult.text`` avec ``is_error=True`` : c'est
    ce que le modèle recevrait d'un client MCP, et il peut donc réagir dessus.
    """
    return _run(_call(server, name, arguments))
