"""Backend RAG autonome pour le serveur MCP standalone.

Quand le serveur MCP tourne hors de l'app ktem (``python -m
brained_search.mcp_server``), il n'a pas accès aux index Kotaemon. Ce backend
fournit une branche RAG locale, configurée par l'environnement :

- ``BRAINED_RAG_DOCS_DIR`` : répertoire de documents (.txt/.md). Chaque
  sous-dossier est une **collection** (exposée par l'outil ``list_collections``),
  les fichiers à la racine forment la collection ``default`` ;
- ``BRAINED_EMBED_BASE_URL`` / ``BRAINED_EMBED_API_KEY`` /
  ``BRAINED_EMBED_MODEL`` : endpoint d'embeddings OpenAI-compatible (optionnel
  — sans lui, la recherche reste BM25 plein texte) ;
- ``BRAINED_EMBED_TIMEOUT_S`` : timeout des appels d'embeddings.

L'ancien préfixe ``BRAINDED_`` (faute de frappe historique) reste accepté.

Recherche hybride : BM25 (pur Python) + similarité cosinus des embeddings,
fusionnés par RRF. Sans endpoint d'embeddings, seul BM25 est utilisé.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Optional

import httpx

from .config import _env_float, _env_str
from .fusion import bm25_scores, rrf
from .rag import RAGHit

logger = logging.getLogger(__name__)

_TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".csv", ".json", ".html", ".xml"}
DEFAULT_COLLECTION = "default"


def _chunk_text(text: str, chunk_chars: int, overlap: int) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_chars)
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if not na or not nb:
        return 0.0
    return dot / (na * nb)


class LocalDirRAGBackend:
    """RAG local sur un répertoire de documents, avec collections = sous-dossiers."""

    def __init__(
        self,
        docs_dir: str,
        *,
        embed_base_url: str = "",
        embed_api_key: str = "",
        embed_model: str = "",
        embed_timeout_s: float = 30.0,
        chunk_chars: int = 1200,
        chunk_overlap: int = 200,
    ):
        self.docs_dir = Path(docs_dir)
        self.embed_base_url = embed_base_url.rstrip("/")
        self.embed_api_key = embed_api_key
        self.embed_model = embed_model
        self.embed_timeout_s = embed_timeout_s
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        # (collection, file_name, text, vector|None)
        self._chunks: list[tuple[str, str, str, Optional[list[float]]]] = []
        self._loaded = False

    # ------------------------------------------------------------- chargement
    def _load(self) -> None:
        if self._loaded:
            return
        if not self.docs_dir.is_dir():
            raise ValueError(f"BRAINED_RAG_DOCS_DIR invalide : {self.docs_dir}")
        for path in sorted(self.docs_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _TEXT_EXT:
                continue
            rel = path.relative_to(self.docs_dir)
            collection = rel.parts[0] if len(rel.parts) > 1 else DEFAULT_COLLECTION
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                logger.warning("lecture RAG ignorée %s: %s", path, e)
                continue
            for piece in _chunk_text(text, self.chunk_chars, self.chunk_overlap):
                self._chunks.append((collection, path.name, piece, None))
        self._loaded = True
        logger.info(
            "RAG local chargé : %d chunks depuis %s", len(self._chunks), self.docs_dir
        )
        if self.embed_base_url and self._chunks:
            self._embed_all()

    def _embed_all(self) -> None:
        """Embarque tous les chunks via l'endpoint OpenAI-compatible (par lots)."""
        texts = [c[2] for c in self._chunks]
        vectors: list[list[float]] = []
        batch = 64
        headers = (
            {"Authorization": f"Bearer {self.embed_api_key}"}
            if self.embed_api_key
            else {}
        )
        for i in range(0, len(texts), batch):
            payload = {"model": self.embed_model, "input": texts[i : i + batch]}
            resp = httpx.post(
                f"{self.embed_base_url}/embeddings",
                json=payload,
                headers=headers,
                timeout=self.embed_timeout_s,
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            vectors.extend(
                d["embedding"] for d in sorted(data, key=lambda d: d["index"])
            )
        for idx, vec in enumerate(vectors):
            c = self._chunks[idx]
            self._chunks[idx] = (c[0], c[1], c[2], vec)

    def _embed_query(self, query: str) -> Optional[list[float]]:
        if not (self.embed_base_url and self.embed_model):
            return None
        headers = (
            {"Authorization": f"Bearer {self.embed_api_key}"}
            if self.embed_api_key
            else {}
        )
        resp = httpx.post(
            f"{self.embed_base_url}/embeddings",
            json={"model": self.embed_model, "input": [query]},
            headers=headers,
            timeout=self.embed_timeout_s,
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])
        return data[0]["embedding"] if data else None

    # ------------------------------------------------------------- interface
    def list_collections(self) -> list[dict]:
        self._load()
        seen: dict[str, int] = {}
        for coll, fname, _text, _vec in self._chunks:
            seen.setdefault(coll, 0)
            seen[coll] += 1
        return [
            {"id": name, "name": name, "chunks": count}
            for name, count in sorted(seen.items())
        ]

    def search(
        self,
        query: str,
        *,
        collections: Optional[list[str]] = None,
        top_k: int = 15,
        mode: str = "hybrid",
    ) -> list[RAGHit]:
        self._load()
        wanted = {str(c) for c in collections} if collections else None
        pool = [c for c in self._chunks if wanted is None or c[0] in wanted]
        if not pool:
            return []
        texts = [c[2] for c in pool]
        # BM25 plein texte (toujours actif)
        bm25 = bm25_scores(query, texts)
        bm25_ranked = [
            pool[i]
            for i, _s in sorted(enumerate(bm25), key=lambda kv: kv[1], reverse=True)
            if bm25[i] > 0
        ]
        ranked_lists: list[list] = [bm25_ranked]
        # branche vectorielle si des embeddings sont disponibles
        qvec = None
        if mode in ("vector", "hybrid") and self.embed_base_url:
            try:
                qvec = self._embed_query(query)
            except Exception as e:
                logger.warning("embedding de requête en échec: %s", e)
        if qvec is not None:
            sims = [_cosine(qvec, c[3]) if c[3] else 0.0 for c in pool]
            vec_ranked = [
                pool[i]
                for i, _s in sorted(enumerate(sims), key=lambda kv: kv[1], reverse=True)
                if sims[i] > 0
            ]
            ranked_lists.append(vec_ranked)
        fused = rrf(ranked_lists, k=60, id_of=id)
        hits: list[RAGHit] = []
        for chunk, score in fused[: top_k * 2]:
            hits.append(
                RAGHit(
                    text=chunk[2],
                    doc_id=f"{chunk[0]}/{chunk[1]}",
                    file_name=chunk[1],
                    score=score,
                    metadata={"collection": chunk[0]},
                )
            )
        return hits[:top_k]


def build_local_rag_from_env() -> Optional[LocalDirRAGBackend]:
    """Construit le backend RAG local si ``BRAINED_RAG_DOCS_DIR`` est défini."""
    docs_dir = _env_str("RAG_DOCS_DIR")
    if not docs_dir:
        return None
    return LocalDirRAGBackend(
        docs_dir,
        embed_base_url=_env_str("EMBED_BASE_URL"),
        embed_api_key=_env_str("EMBED_API_KEY"),
        embed_model=_env_str("EMBED_MODEL"),
        embed_timeout_s=_env_float("EMBED_TIMEOUT_S", 30.0),
    )
