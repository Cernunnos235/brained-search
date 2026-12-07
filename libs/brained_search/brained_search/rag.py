"""Branche RAG : recherche hybride Kotaemon (plein texte + vectorielle) avec
reranking, exécutée une fois par ensemble de mots-clés, plus une requête
sémantique sur le brief. Les résultats sont fusionnés par RRF.

L'interface ``RAGBackend`` isole le paquet de ktem : l'app injecte une
implémentation s'appuyant sur les VectorStore des index autorisés (droits
utilisateur appliqués dans le retriever, pas dans la couche MCP).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Protocol

logger = logging.getLogger(__name__)


@dataclass
class RAGHit:
    """Un passage issu d'un document interne."""

    text: str
    doc_id: str = ""
    file_name: str = ""
    page_label: Optional[str] = None
    score: float = 0.0
    metadata: dict = field(default_factory=dict)


class RAGBackend(Protocol):
    """Backend de recherche documentaire (implémenté côté ktem)."""

    def search(
        self,
        query: str,
        *,
        collections: list[str] | None = None,
        top_k: int = 15,
        mode: str = "hybrid",  # vector | text | hybrid
    ) -> list[RAGHit]:
        """Recherche hybride (BM25 + vectoriel) sur les collections autorisées."""
        ...


class ListRAGBackend:
    """Backend de test : retourne des hits fournis, filtrés par collection."""

    def __init__(self, hits: list[RAGHit] | None = None):
        self._hits = hits or []

    def search(self, query, *, collections=None, top_k=15, mode="hybrid"):
        out = [
            RAGHit(**{**h.__dict__, "score": h.score})
            for h in self._hits
            if not collections
            or any(c in (h.metadata.get("collection", "") or "") for c in collections)
        ]
        # simule un classement dépendant de la requête
        q = query.lower()
        out.sort(
            key=lambda h: -(
                h.score + (1.0 if any(w in h.text.lower() for w in q.split()) else 0.0)
            )
        )
        return out[:top_k]


def build_rag_queries(request_brief: str, keyword_sets: list[list[str]]) -> list[str]:
    """Requêtes RAG : une par ensemble de mots-clés. Le brief sert à la
    recherche sémantique (requête vectorielle), jamais à SearXNG (anti-fuite)."""
    queries = [" ".join(terms) for terms in keyword_sets]
    queries.append(f"__brief__ {request_brief}")  # requête sémantique sur le brief
    return queries
