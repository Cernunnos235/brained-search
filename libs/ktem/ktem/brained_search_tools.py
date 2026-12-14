"""Boîte à outils MCP des agents du Chat.

Un agent du Chat doit voir les outils comme un chatbot externe branché sur
l'endpoint MCP — mêmes noms, mêmes descriptions, mêmes schémas, mêmes erreurs —
et rien de plus. La surface n'est donc pas redéclarée ici : elle vient de
:mod:`brained_search.mcp_local`, appliqué au serveur construit par
:func:`ktem.mcp.server.build_mcp_server`, c'est-à-dire la fabrique de l'endpoint
hébergé. Un agent et un client MCP externe partagent ainsi :

- la même sélection d'outils (Resources → Outils MCP, sinon
  ``BRAINED_MCP_TOOLS``, sinon tous les outils sauf ``rag_search``) ;
- le même orchestrateur (index fichiers, droits, reranker, sum_LLM/sel_LLM,
  vérificateur de citations) ;
- la même validation d'arguments et les mêmes messages d'erreur.

Une seule différence, volontaire : l'utilisateur est celui de la conversation et
non ``BRAINED_MCP_USER``, pour que les outils appliquent les droits de la
personne qui pose la question.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from brained_search.mcp_local import ToolResult, ToolSpec, call_tool, list_tools

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LocalTool:
    """Outil propre à un agent du Chat, qui n'appelle pas l'endpoint MCP.

    Les sauvegardes nommées (runs d'optimisation, brouillons de plugin) sont
    des fichiers locaux : les exposer sur l'endpoint MCP les rendrait
    accessibles à tout client externe et changerait la surface publique. Elles
    restent donc des outils **locaux**, accordés à un seul agent, avec le même
    contrat de retour qu'un outil MCP (texte, ``is_error``).
    """

    spec: ToolSpec
    handler: Callable[[dict], str]


@dataclass(frozen=True)
class ChatToolbox:
    """Surface d'outils MCP d'une conversation du chat, plus ses outils locaux."""

    server: Any
    specs: tuple[ToolSpec, ...]
    local: tuple[LocalTool, ...] = field(default=())

    @property
    def all_specs(self) -> tuple[ToolSpec, ...]:
        """Schémas MCP puis schémas locaux, sans doublon de nom.

        Un outil local de même nom qu'un outil MCP **remplace** la spéc
        MCP : c'est aussi le local qui gagne à l'appel (:meth:`call`), donc
        le modèle ne voit jamais deux schémas pour une même décision. Sans
        outil local, la surface est exactement celle de l'endpoint.
        """
        local_names = {tool.spec.name for tool in self.local}
        return tuple(
            spec for spec in self.specs if spec.name not in local_names
        ) + tuple(tool.spec for tool in self.local)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.all_specs)

    def openai_tools(self) -> list[dict]:
        """Schémas « function calling » transmis au modèle."""
        return [spec.openai_schema() for spec in self.all_specs]

    def call(self, name: str, arguments: Optional[dict] = None) -> ToolResult:
        """Appelle un outil local, sinon un outil du serveur (validation incluse).

        Un outil local primé par :meth:`all_specs` est ici aussi primé : il ne
        peut pas y avoir deux comportements pour un même nom.
        """
        for tool in self.local:
            if tool.spec.name == name:
                return _local_call(tool, arguments)
        return call_tool(self.server, name, arguments)


def _local_call(tool: LocalTool, arguments: Optional[dict]) -> ToolResult:
    """Exécute un outil local en rendant l'erreur en contenu, comme le MCP."""
    try:
        return ToolResult(text=tool.handler(dict(arguments or {})))
    except Exception as e:  # noqa: BLE001
        logger.info("outil local %s en échec : %s", tool.spec.name, e)
        return ToolResult(text=str(e) or e.__class__.__name__, is_error=True)


def build_toolbox(app, user_id, local: tuple[LocalTool, ...] = ()) -> ChatToolbox:
    """Surface d'outils de cet utilisateur, construite à chaque message.

    Pas de cache : la sélection d'outils peut changer dans la GUI, et le serveur
    porte l'état de ``get_source`` pour la durée d'un message. L'orchestrateur,
    lui, reste mis en cache par ``ktem.brained_search_bridge``. ``local`` ajoute
    les outils propres à l'agent (voir :class:`LocalTool`).
    """
    from ktem.mcp.server import build_mcp_server

    server = build_mcp_server(app, user_id)
    return ChatToolbox(
        server=server, specs=tuple(list_tools(server)), local=tuple(local or ())
    )
