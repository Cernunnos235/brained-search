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
from dataclasses import dataclass
from typing import Any, Optional

from brained_search.mcp_local import ToolResult, ToolSpec, call_tool, list_tools

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatToolbox:
    """Surface d'outils MCP d'une conversation du chat."""

    server: Any
    specs: tuple[ToolSpec, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.specs)

    def openai_tools(self) -> list[dict]:
        """Schémas « function calling » transmis au modèle."""
        return [spec.openai_schema() for spec in self.specs]

    def call(self, name: str, arguments: Optional[dict] = None) -> ToolResult:
        """Appelle un outil par le chemin du serveur (validation incluse)."""
        return call_tool(self.server, name, arguments)


def build_toolbox(app, user_id) -> ChatToolbox:
    """Surface d'outils de cet utilisateur, construite à chaque message.

    Pas de cache : la sélection d'outils peut changer dans la GUI, et le serveur
    porte l'état de ``get_source`` pour la durée d'un message. L'orchestrateur,
    lui, reste mis en cache par ``ktem.brained_search_bridge``.
    """
    from ktem.mcp.server import build_mcp_server

    server = build_mcp_server(app, user_id)
    return ChatToolbox(server=server, specs=tuple(list_tools(server)))
