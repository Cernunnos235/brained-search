"""Socle SQLite de la mémoire : deux bases, un moteur (Mémoire/12.md, étape 2).

Deux magasins **séparés**, parce que leurs règles ne sont pas les mêmes :

- **mémoire de recherche** (``web_memory.db``) : ce que le pipeline a déjà
  payé — passages scrapés, synthèses sourcées, URL vues. Alimentée par le
  worker d'écriture (:mod:`.memory_writer`), lue par le pipeline
  (rappel avant la récupération, court-circuit de scraping, branche de
  fusion) ;
- **mémoire personnelle** (``personal_memory.db``) : des faits explicites
  (« retiens que… »), jamais ouverte si l'option est désactivée — on n'ouvre
  pas, et donc on ne crée pas, un fichier de données personnelles sans
  consentement.

Un seul moteur pour les deux : SQLite en mode WAL, un index lexical FTS5
(BM25) et des vecteurs **optionnels** en blob ``float32``. Sans embedder
configuré, hors-ligne ou sans ``numpy``, la recherche reste 100 % lexicale —
le précédent du RAG autonome (:mod:`.local_rag`), appliqué à la mémoire : elle
doit fonctionner à la première minute, pas à la première clé d'API.

L'embedder n'est jamais un second modèle : c'est celui de la configuration
(l'app injecte celui que l'utilisateur a choisi pour son RAG, un serveur
autonome lit ``BRAINED_EMBED_*``). Le modèle et sa dimension sont figés dans
``meta`` à la première écriture ; un embedder différent rend les vecteurs
existants incomparables — la jambe vectorielle est alors ignorée (pas de
scores mélangés), et les nouvelles écritures ne vectorisent pas.

Les vecteurs valides sont gardés en cache RAM (chargés une fois, mis à jour
à l'écriture, versionnés par un compteur en table ``meta``) : deux processus
peuvent partager le fichier (app + serveur MCP autonome), donc le cache
vérifie la version avant chaque rappel — une lecture de ``meta``, ~0,1 ms.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .fusion import time_range_start
from .memory_freshness import freshness_class, recency_weight
from .providers.base import normalize_url

logger = logging.getLogger(__name__)

try:  # numpy est une dépendance explicite du paquet (12.md, étape 1)
    import numpy as _np
except Exception:  # pragma: no cover - environments sans numpy
    _np = None

#: Version du schéma : toute évolution incompatroiblement lisible doit
#: l'incrémenter (une base d'une autre version est recréée à vide, jamais
#: lue de travers — c'est une mémoire, pas un trésor : perdre vaut mieux
#: qu'inventer).
SCHEMA_VERSION = 1

WEB_MEMORY_FILENAME = "web_memory.db"
PERSONAL_MEMORY_FILENAME = "personal_memory.db"

#: Plafond disque par défaut (Mémoire/12.md) : ~1 Go par magasin.
DEFAULT_MAX_DB_BYTES = 1_000_000_000

#: Taille maxi d'un texte stocké : la mémoire garde des extraits et des
#: synthèses, pas des pages entières — la vérification des citations relit
#: ce texte, et un passage du pipeline est déjà borné par ``passage_chars``.
MAX_TEXT_CHARS = 20_000

_K = 60  # constante RRF, la même que fusion.py


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def _from_iso(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _fresh_enough(
    published_at: Optional[str],
    fetched_at: Optional[str],
    freshness: Optional[str],
) -> bool:
    """Vrai si l'ancre (``published_at`` sinon ``fetched_at``) tient dans la
    période ; sans date exploitable ou sur erreur, garde (fail-open)."""
    try:
        start = time_range_start(
            freshness, today=datetime.now(timezone.utc).date()
        )
        if start is None:
            return True
        for value in (published_at, fetched_at):
            parsed = _from_iso(value)
            if parsed is not None:
                return parsed.date() >= start
        return True
    except Exception:  # noqa: BLE001 - une période illisible ne masque rien
        return True


def entry_id(kind: str, category: object, url: object, text: str) -> str:
    """Identifiant déterministe : réécrire le même contenu remplace l'entrée.

    ``sha256(catégorie \\x00 kind \\x00 url_canonique \\x00 texte_normalisé)``
    tronqué (Mémoire, Synthèse §5.1). Aucune sonde de dédup vectorielle : le
    même contenu écrit deux fois a le même id, donc la deuxième écriture
    **rafraîchit** la première (fenêtre, compteurs d'usage) au lieu de la
    doubler.
    """
    norm = re.sub(r"\s+", " ", (text or "").lower()).strip()
    payload = "\x00".join(
        (str(category or ""), kind, normalize_url(str(url or "")), norm)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


#: Mots vides ignorés par la jambe lexicale : articles, pronoms, prépositions,
#: conjonctions, auxiliaires et mots interrogatifs (français et anglais).
_STOPWORDS = frozenset(
    {
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "et", "ou",
        "mais", "donc", "que", "qui", "quoi", "quel", "quelle", "quels",
        "quelles", "ce", "cet", "cette", "ces", "se", "sa", "son", "ses",
        "mon", "ma", "mes", "ton", "ta", "tes", "notre", "nos", "votre",
        "vos", "leur", "leurs", "il", "elle", "ils", "elles", "on", "nous",
        "vous", "je", "tu", "j", "l", "s", "t", "est", "sont", "etre",
        "suis", "es", "sommes", "etes", "ai", "as", "a", "avons", "avez",
        "ont", "au", "aux", "en", "dans", "sur", "pour", "par", "avec",
        "sans", "sous", "chez", "vers", "entre", "ne", "pas", "plus",
        "moins", "tres", "bien", "comme", "tout", "tous", "toute", "toutes",
        "y", "dont", "lors", "lorsque", "quand", "comment", "pourquoi",
        "combien", "alors",
        "the", "a", "an", "of", "to", "in", "and", "or", "but", "for",
        "with", "on", "at", "by", "from", "is", "are", "was", "were", "be",
        "been", "being", "am", "do", "does", "did", "have", "has", "had",
        "this", "that", "these", "those", "it", "its", "he", "she", "they",
        "we", "you", "i", "his", "her", "their", "our", "your", "my", "me",
        "him", "them", "us", "as", "if", "not", "no", "so", "than", "then",
        "what", "which", "who", "whom", "whose", "how", "why", "when",
        "where", "about", "into", "over", "under",
    }
)


def _strip_accents(text: str) -> str:
    """Minuscule sans accents, comme le tokenizer FTS5 (unicode61) les ignore."""
    decomposed = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _significant_terms(text: str, max_terms: int = 24) -> list[str]:
    """Termes porteurs de sens : sans mot vide, ni moins de 3 caractères."""
    seen: list[str] = []
    for token in re.findall(r"\w+", _strip_accents(text)):
        if len(token) < 3 or token in _STOPWORDS or token in seen:
            continue
        seen.append(token)
        if len(seen) >= max_terms:
            break
    return seen


def _fts_query(text: str, max_terms: int = 24) -> str:
    """Requête FTS5 sûre : seuls les termes significatifs, joints par ``OR``.

    Le texte vient d'un brief utilisateur : les guillemets et opérateurs
    FTS y sont neutralisés (chaque terme est quoté), les mots vides et les
    termes de moins de 3 caractères sont écartés, dans la limite
    ``max_terms`` — un rappel ne doit pas coûter plus que son budget.
    """
    terms = _significant_terms(text, max_terms=max_terms)
    return " OR ".join('"' + term.replace('"', "") + '"' for term in terms)


@dataclass
class MemoryHit:
    """Un souvenir rendu par le rappel."""

    id: str
    kind: str
    category: str = ""
    text: str = ""
    quote: str = ""
    url: str = ""
    url_canon: str = ""
    title: str = ""
    published_at: str = ""
    fetched_at: str = ""
    valid_until: Optional[str] = None
    score: float = 0.0
    lexical_rank: int = 0
    vector_rank: int = 0

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "category": self.category,
            "url": self.url,
            "title": self.title,
            "published_at": self.published_at,
            "fetched_at": self.fetched_at,
            "valid_until": self.valid_until,
            "score": round(self.score, 5),
            "excerpt": (self.quote or self.text)[:200],
        }


@dataclass
class _WriteEntry:
    """Une entrée à écrire (construite par le worker, pas par l'appelant)."""

    kind: str
    category: str
    url: str
    text: str
    quote: str = ""
    title: str = ""
    published_at: Optional[datetime] = None
    fetched_at: Optional[datetime] = None
    valid_until: Optional[Optional[datetime]] = None
    extra: dict = field(default_factory=dict)

    def resolved_window(
        self, now: Optional[datetime] = None
    ) -> tuple[datetime, Optional[datetime]]:
        from .memory_freshness import validity_window

        if self.valid_until is not None:
            anchor = self.published_at or self.fetched_at or (now or _now())
            return anchor, self.valid_until
        return validity_window(
            kind=self.kind,
            category=self.category,
            published_at=self.published_at,
            fetched_at=self.fetched_at,
            now=now,
        )


def _row_to_hit(row: sqlite3.Row) -> MemoryHit:
    return MemoryHit(
        id=row["id"],
        kind=row["kind"],
        category=row["category"] or "",
        text=row["text"] or "",
        quote=row["quote"] or "",
        url=row["url"] or "",
        url_canon=row["url_canon"] or "",
        title=row["title"] or "",
        published_at=row["published_at"] or "",
        fetched_at=row["fetched_at"] or "",
        valid_until=row["valid_until"],
    )


class MemoryStore:
    """Un magasin SQLite (recherche ou personnel), thread-safe.

    Une connexion par thread (``threading.local``) : le worker d'écriture
    écrit depuis son thread, le pipeline lit depuis les siens — WAL accepte
    un écrivain et plusieurs lecteurs sans verrou applicatif.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        personal: bool = False,
        max_db_bytes: int = DEFAULT_MAX_DB_BYTES,
    ):
        self.path = Path(path)
        self.personal = bool(personal)
        self.max_db_bytes = int(max_db_bytes)
        self._local = threading.local()
        self._vec_lock = threading.Lock()
        self._vec_cache: dict[str, Any] = {"version": None, "model": "", "matrix": None, "ids": []}
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- connexions
    def _connect(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        conn = sqlite3.connect(str(self.path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000")
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            # le mode est déjà WAL (posé par la première connexion, ici ou
            # dans un autre processus) et une écriture est en cours : le
            # pragma n'a rien à changer, il ne doit pas bloquer la lecture
            pass
        conn.execute("PRAGMA synchronous=NORMAL")
        self._migrate(conn)
        self._local.conn = conn
        return conn

    def _migrate(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS meta ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        version = self._read_meta(conn, "schema_version")
        if version is not None:
            try:
                same = int(version) == SCHEMA_VERSION
            except (TypeError, ValueError):
                same = False
            if not same:
                # schéma d'une autre époque : on repart à vide, en le disant
                logger.warning(
                    "mémoire %s : schéma v%s ≠ v%s, base recréée à vide",
                    self.path.name,
                    version,
                    SCHEMA_VERSION,
                )
                with conn:
                    conn.executescript(
                        "DROP TABLE IF EXISTS passages;"
                        "DROP TABLE IF EXISTS passages_fts;"
                        "DROP TABLE IF EXISTS urls_seen;"
                        "DROP TABLE IF EXISTS facts;"
                        "DROP TABLE IF EXISTS facts_fts;"
                        "DROP TABLE IF EXISTS meta;"
                    )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS meta ("
                    "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                version = None
        with conn:
            if version is None:
                self._write_meta(conn, "schema_version", str(SCHEMA_VERSION))
                self._write_meta(conn, "vector_version", "0")
            if self.personal:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS facts ("
                    "id TEXT PRIMARY KEY, subject TEXT NOT NULL, "
                    "relation TEXT DEFAULT '', value TEXT NOT NULL, "
                    "provenance TEXT DEFAULT 'user', confidence REAL DEFAULT 1.0, "
                    "valid_from TEXT, valid_until TEXT, replaces TEXT DEFAULT '', "
                    "source TEXT DEFAULT '', created_at TEXT, updated_at TEXT)"
                )
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5("
                    "subject, relation, value, mem_id UNINDEXED)"
                )
            else:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS passages ("
                    "id TEXT PRIMARY KEY, kind TEXT NOT NULL, "
                    "category TEXT DEFAULT '', url TEXT DEFAULT '', "
                    "url_canon TEXT DEFAULT '', title TEXT DEFAULT '', "
                    "text TEXT NOT NULL, quote TEXT DEFAULT '', "
                    "published_at TEXT, fetched_at TEXT, "
                    "valid_from TEXT, valid_until TEXT, "
                    "hit_count INTEGER NOT NULL DEFAULT 0, "
                    "cited_count INTEGER NOT NULL DEFAULT 0, "
                    "embedding BLOB, created_at TEXT, updated_at TEXT)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_passages_url "
                    "ON passages(url_canon)"
                )
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5("
                    "text, title, url, mem_id UNINDEXED)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS urls_seen ("
                    "url_canon TEXT PRIMARY KEY, url TEXT DEFAULT '', "
                    "status TEXT DEFAULT 'ok', fail_count INTEGER NOT NULL DEFAULT 0, "
                    "last_seen_at TEXT, last_ok_at TEXT, note TEXT DEFAULT '')"
                )

    @staticmethod
    def _read_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else str(row["value"])

    @staticmethod
    def _write_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def _bump_vector_version(self, conn: sqlite3.Connection) -> None:
        try:
            version = int(self._read_meta(conn, "vector_version") or "0") + 1
            self._write_meta(conn, "vector_version", str(version))
        except Exception:  # pragma: no cover - le compteur n'est pas critique
            pass

    # ------------------------------------------------------------- écritures
    def write_entries(
        self,
        entries: Iterable[_WriteEntry],
        *,
        embedder: Optional[Callable[[list[str]], list[list[float]]]] = None,
        embed_model: str = "",
    ) -> int:
        """Écrit des entrées de recherche ; rend le nombre d'entrées écrites.

        Idempotent par construction : le même id remplace et rafraîchit
        l'entrée (fenêtre recalculée, compteurs conservés). L'embedder, quand
        il existe, vectorise les textes ; un modèle différent de celui figé
        dans ``meta`` laisse les vecteurs tranquilles (scores incomparables).
        """
        entries = [e for e in entries if (e.text or "").strip()]
        if not entries or self.personal:
            return 0
        conn = self._connect()
        now = _now()
        rows: list[tuple] = []
        for entry in entries:
            valid_from, valid_until = entry.resolved_window(now)
            eid = entry_id(entry.kind, entry.category, entry.url, entry.text)
            rows.append(
                (
                    eid,
                    entry.kind,
                    entry.category or "",
                    entry.url or "",
                    normalize_url(entry.url or ""),
                    (entry.title or "")[:500],
                    entry.text[:MAX_TEXT_CHARS],
                    (entry.quote or entry.text[:300])[:600],
                    _iso(entry.published_at),
                    _iso(entry.fetched_at or now),
                    _iso(valid_from),
                    _iso(valid_until),
                    _iso(now),
                    _iso(now),
                )
            )
        vectors = self._embed_rows(conn, rows, embedder, embed_model)
        with conn:
            for row in rows:
                conn.execute(
                    "INSERT INTO passages(id, kind, category, url, url_canon, "
                    "title, text, quote, published_at, fetched_at, valid_from, "
                    "valid_until, created_at, updated_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(id) DO UPDATE SET "
                    "kind=excluded.kind, category=excluded.category, "
                    "url=excluded.url, url_canon=excluded.url_canon, "
                    "title=excluded.title, text=excluded.text, "
                    "quote=excluded.quote, published_at=excluded.published_at, "
                    "fetched_at=excluded.fetched_at, valid_from=excluded.valid_from, "
                    "valid_until=excluded.valid_until, updated_at=excluded.updated_at, "
                    "embedding=COALESCE(excluded.embedding, passages.embedding)",
                    row,
                )
                conn.execute("DELETE FROM passages_fts WHERE mem_id = ?", (row[0],))
                conn.execute(
                    "INSERT INTO passages_fts(text, title, url, mem_id) "
                    "VALUES(?,?,?,?)",
                    (row[6], row[5], row[3], row[0]),
                )
            self._bump_vector_version(conn)
        if vectors:
            self._apply_vectors(conn, vectors)
        self._enforce_cap(conn)
        return len(rows)

    def _embed_rows(
        self,
        conn: sqlite3.Connection,
        rows: list[tuple],
        embedder: Optional[Callable],
        embed_model: str,
    ) -> dict[str, list[float]]:
        """Vectorise les textes d'une écriture ; ``{id: vecteur}``.

        Sans embedder, sans ``numpy``, ou avec un modèle différent de celui
        de la base : aucun vecteur — la recherche reste lexicale, et une
        vectorisation différée pourra rattraper les entrées plus tard.
        """
        if embedder is None or _np is None or not rows:
            return {}
        stored = self._read_meta(conn, "embed_model") or ""
        dim = self._read_meta(conn, "embed_dim")
        first = (rows[0][6] or "")[:4000]
        try:
            vectors = embedder([first] + [r[6][:4000] for r in rows[1:]])
        except Exception as exc:  # l'embedder ne doit jamais casser l'écriture
            logger.info("mémoire : vectorisation ignorée (%s)", exc)
            return {}
        if not vectors or len(vectors) != len(rows):
            return {}
        dim_int = len(vectors[0]) if vectors and vectors[0] else 0
        if not dim_int:
            return {}
        if stored and stored != (embed_model or "?"):
            return {}  # vecteurs existants incomparables : on ne mélange pas
        with conn:
            if not stored:
                self._write_meta(conn, "embed_model", embed_model or "unnamed")
                self._write_meta(conn, "embed_dim", str(dim_int))
        return {row[0]: list(v) for row, v in zip(rows, vectors)}

    def _apply_vectors(
        self, conn: sqlite3.Connection, vectors: dict[str, list[float]]
    ) -> None:
        def _norm(vec: list[float]) -> Optional[bytes]:
            if _np is None or not vec:
                return None
            arr = _np.asarray(vec, dtype=_np.float32)
            norm = float(_np.linalg.norm(arr))
            if not norm:
                return None
            return (arr / norm).tobytes()

        with conn:
            for eid, vec in vectors.items():
                blob = _norm(vec)
                if blob is not None:
                    conn.execute(
                        "UPDATE passages SET embedding = ? WHERE id = ?", (blob, eid)
                    )
            self._bump_vector_version(conn)

    # ---------------------------------------------------------- url vues
    def record_url_seen(self, url: str, *, status: str = "ok", note: str = "") -> None:
        """Registre léger des URL : « déjà lue » ou « impasse » (échec).

        Les impasses (404, paywall) ne doivent pas être re-payées à chaque
        recherche ; les succès servent au court-circuit de scraping via les
        passages, mais l'URL reste tracée même sans passage retenu.
        """
        canon = normalize_url(url or "")
        if not canon or self.personal:
            return
        conn = self._connect()
        now_iso = _iso(_now())
        with conn:
            if status == "ok":
                conn.execute(
                    "INSERT INTO urls_seen(url_canon, url, status, fail_count, "
                    "last_seen_at, last_ok_at, note) VALUES(?,?,'ok',0,?,?,?) "
                    "ON CONFLICT(url_canon) DO UPDATE SET url=excluded.url, "
                    "status='ok', fail_count=0, last_seen_at=excluded.last_seen_at, "
                    "last_ok_at=excluded.last_ok_at, note=excluded.note",
                    (canon, url or "", now_iso, now_iso, note[:200]),
                )
            else:
                conn.execute(
                    "INSERT INTO urls_seen(url_canon, url, status, fail_count, "
                    "last_seen_at, last_ok_at, note) VALUES(?,?,?,1,?,NULL,?) "
                    "ON CONFLICT(url_canon) DO UPDATE SET "
                    "status='failed', fail_count=urls_seen.fail_count+1, "
                    "last_seen_at=excluded.last_seen_at, note=excluded.note",
                    (canon, url or "", now_iso, now_iso, note[:200]),
                )

    def recent_url_failures(
        self, *, window_s: float = 7 * 86400, min_count: int = 2
    ) -> set[str]:
        """Canoniques des impasses récentes : échecs répétés dans la fenêtre.

        Une seule panne (délai réseau, coupure) ne masque jamais une URL :
        seuls les échecs répétés, proches, sont des impasses durables.
        """
        if self.personal:
            return set()
        conn = self._connect()
        since = _iso(_now() - timedelta(seconds=max(0.0, window_s)))
        rows = conn.execute(
            "SELECT url_canon FROM urls_seen "
            "WHERE status = 'failed' AND fail_count >= ? AND last_seen_at >= ?",
            (int(min_count), since),
        ).fetchall()
        return {row["url_canon"] for row in rows}

    # ------------------------------------------------------------- rappel
    def recall(
        self,
        query: str,
        *,
        k: int = 5,
        min_similarity: float = 0.30,
        embedder: Optional[Callable[[list[str]], list[list[float]]]] = None,
        embed_model: str = "",
        kinds: Optional[Iterable[str]] = None,
        freshness: Optional[str] = None,
    ) -> list[MemoryHit]:
        """Rappel hybride lexical + vectoriel, pré-filtré par la fenêtre.

        Le filtrage par fraîcheur est **global** (``valid_until > now`` ou
        archive), jamais par catégorie : une erreur de catégorisation d'une
        recherche ne doit pas masquer un souvenir (12.md, correction 3).
        """
        if self.personal:
            return []
        conn = self._connect()
        now_iso = _iso(_now())
        kinds = list(kinds or ("passage", "synthesis"))
        lexical = self._lexical_hits(conn, query, kinds, now_iso)
        lexical_ids = {hit.id for hit in lexical}
        vector = self._vector_hits(
            conn,
            query,
            kinds,
            now_iso,
            embedder,
            embed_model,
            lexical_ids=lexical_ids,
            min_similarity=min_similarity,
        )
        if freshness:
            lexical = [
                hit
                for hit in lexical
                if _fresh_enough(hit.published_at, hit.fetched_at, freshness)
            ]
            vector = [
                hit
                for hit in vector
                if _fresh_enough(hit.published_at, hit.fetched_at, freshness)
            ]
        merged = self._merge_hits(lexical, vector, k)
        if merged:
            with conn:
                conn.executemany(
                    "UPDATE passages SET hit_count = hit_count + 1 WHERE id = ?",
                    [(hit.id,) for hit in merged],
                )
        return merged

    def _lexical_hits(
        self, conn: sqlite3.Connection, query: str, kinds: list[str], now_iso: str
    ) -> list[MemoryHit]:
        terms = _significant_terms(query)
        fts = _fts_query(query)
        if not terms or not fts:
            return []
        needed = min(2, len(terms))
        placeholders = ",".join("?" for _ in kinds)
        try:
            rows = conn.execute(
                f"SELECT p.* FROM passages_fts f "
                f"JOIN passages p ON p.id = f.mem_id "
                f"WHERE passages_fts MATCH ? AND p.kind IN ({placeholders}) "
                f"AND (p.valid_until IS NULL OR p.valid_until > ?) "
                f"ORDER BY bm25(passages_fts) LIMIT 60",
                (fts, *kinds, now_iso),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            logger.info("mémoire : rappel lexical indisponible (%s)", exc)
            return []
        # Un hit FTS n'est admis que s'il partage au moins deux termes
        # significatifs (ou tous s'il y en a moins de deux) : un seul mot
        # comme « quel » ne suffit plus à contourner le seuil vectoriel.
        hits: list[MemoryHit] = []
        for row in rows:
            hit = _row_to_hit(row)
            tokens = set(re.findall(r"\w+", _strip_accents(hit.text)))
            matched = sum(1 for term in terms if term in tokens)
            if matched < needed:
                continue
            hit.lexical_rank = len(hits) + 1
            hits.append(hit)
        return hits

    def _vector_hits(
        self,
        conn: sqlite3.Connection,
        query: str,
        kinds: list[str],
        now_iso: str,
        embedder: Optional[Callable],
        embed_model: str,
        *,
        lexical_ids: Optional[set[str]] = None,
        min_similarity: float = 0.30,
    ) -> list[MemoryHit]:
        if embedder is None or _np is None:
            return []
        stored_model = self._read_meta(conn, "embed_model") or ""
        stored_dim = int(self._read_meta(conn, "embed_dim") or 0)
        if not stored_model or not stored_dim:
            return []  # rien n'a jamais été vectorisé dans cette base
        if embed_model and stored_model != embed_model:
            return []  # vecteurs existants incomparables : on ne mélange pas
        try:
            vectors = embedder([(query or "")[:4000]])
        except Exception as exc:
            logger.info("mémoire : embedding du rappel ignoré (%s)", exc)
            return []
        if not vectors or not vectors[0]:
            return []
        if len(vectors[0]) != stored_dim:
            return []
        matrix, ids = self._vector_matrix(conn, embed_model)
        if matrix is None or not ids:
            return []
        q = _np.asarray(vectors[0], dtype=_np.float32)
        norm = float(_np.linalg.norm(q))
        if not norm:
            return []
        scores = matrix @ (q / norm)
        order = _np.argsort(-scores)
        placeholders = ",".join("?" for _ in kinds)
        rows = {
            row["id"]: row
            for row in conn.execute(
                f"SELECT * FROM passages WHERE kind IN ({placeholders}) "
                f"AND (valid_until IS NULL OR valid_until > ?)",
                (*kinds, now_iso),
            )
        }
        lexical_ids = lexical_ids or set()
        hits: list[MemoryHit] = []
        for rank, idx in enumerate(order[:60], start=1):
            eid = ids[int(idx)]
            row = rows.get(eid)
            cosine = float(scores[int(idx)])
            if row is None or cosine <= 0:
                continue
            # Un souvenir sans correspondance lexicale n'est gardé que si sa
            # similarité vectorielle atteint le seuil (12.md, rappel).
            if eid not in lexical_ids and cosine < min_similarity:
                continue
            hit = _row_to_hit(row)
            hit.vector_rank = rank
            hits.append(hit)
        return hits

    def _vector_matrix(self, conn: sqlite3.Connection, embed_model: str):
        """Cache RAM des vecteurs, invalidé par le compteur de version.

        Deux processus peuvent partager la base (app + serveur autonome) :
        la version lue à chaque rappel (~0,1 ms) garantit qu'une écriture de
        l'autre processus est vue immédiatement.
        """
        version = int(self._read_meta(conn, "vector_version") or "0")
        with self._vec_lock:
            cache = self._vec_cache
            if cache["version"] == version and cache["matrix"] is not None:
                return cache["matrix"], cache["ids"]
        if _np is None:
            return None, []
        rows = conn.execute(
            "SELECT id, embedding FROM passages WHERE embedding IS NOT NULL"
        ).fetchall()
        ids: list[str] = []
        vectors: list = []
        for row in rows:
            try:
                arr = _np.frombuffer(row["embedding"], dtype=_np.float32)
            except Exception:
                continue
            norm = float(_np.linalg.norm(arr))
            if not norm or arr.size == 0:
                continue
            ids.append(row["id"])
            vectors.append(arr / norm)
        matrix = _np.vstack(vectors) if vectors else None
        with self._vec_lock:
            self._vec_cache = {
                "version": version,
                "model": embed_model,
                "matrix": matrix,
                "ids": ids,
            }
        return matrix, ids

    def _merge_hits(
        self, lexical: list[MemoryHit], vector: list[MemoryHit], k: int
    ) -> list[MemoryHit]:
        """RRF des deux jambes + départage de récence à faible poids.

        La récence (0,1–0,2 selon la classe) ne sert **que** à départager :
        la fraîcheur réelle vit dans la fenêtre ``valid_until`` (Synthèse
        §5.2 — jamais un poids de 0,8 qui ferait remonter le neuf sans
        rapport avec le brief).
        """
        scores: dict[str, float] = {}
        hits: dict[str, MemoryHit] = {}
        for hit in lexical:
            contribution = 1.0 / (_K + hit.lexical_rank)
            scores[hit.id] = scores.get(hit.id, 0.0) + contribution
            hits.setdefault(hit.id, hit)
        for hit in vector:
            contribution = 1.0 / (_K + hit.vector_rank)
            scores[hit.id] = scores.get(hit.id, 0.0) + contribution
            hits.setdefault(hit.id, hit)
        ranked: list[tuple[float, str]] = []
        for eid, base in scores.items():
            hit = hits[eid]
            age_days = 0.0
            fetched = _from_iso(hit.fetched_at)
            if fetched is not None:
                age_days = max(0.0, (_now() - fetched).total_seconds() / 86400)
            bonus = recency_weight(hit.category) * (1.0 / (1.0 + age_days / 30.0))
            ranked.append((base + bonus, eid))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        result: list[MemoryHit] = []
        for score, eid in ranked[: max(0, int(k))]:
            hit = hits[eid]
            hit.score = score
            result.append(hit)
        return result

    def passages_for_urls(
        self, urls: Iterable[str], freshness: Optional[str] = None
    ) -> dict[str, MemoryHit]:
        """Passages **valides** par URL canonique (court-circuit de scraping).

        Le critère physique de l'étape 4 : zéro requête réseau pour une URL
        connue et encore fraîche. La fenêtre se suffit à elle-même — la
        catégorie de la recherche en cours n'y entre pas.
        """
        if self.personal:
            return {}
        conn = self._connect()
        now_iso = _iso(_now())
        found: dict[str, MemoryHit] = {}
        for url in urls:
            canon = normalize_url(url or "")
            if not canon or canon in found:
                continue
            rows = conn.execute(
                "SELECT * FROM passages WHERE url_canon = ? "
                "AND kind = 'passage' "
                "AND (valid_until IS NULL OR valid_until > ?) "
                "ORDER BY fetched_at DESC",
                (canon, now_iso),
            ).fetchall()
            for row in rows:
                if not freshness or _fresh_enough(
                    row["published_at"] or "", row["fetched_at"] or "", freshness
                ):
                    found[canon] = _row_to_hit(row)
                    break
        return found

    def bump_cited(self, ids: Iterable[str]) -> None:
        """Compteur d'usage : une affirmation vérifiée cite ce passage."""
        ids = [i for i in ids if i]
        if not ids or self.personal:
            return
        conn = self._connect()
        with conn:
            conn.executemany(
                "UPDATE passages SET cited_count = cited_count + 1 WHERE id = ?",
                [(eid,) for eid in ids],
            )

    # -------------------------------------------------------- hygiène
    def purge_expired(self) -> int:
        """Supprime physiquement les fenêtres expirées ; rend le nombre.

        La fenêtre filtre déjà le rappel : la purge libère du disque, elle ne
        change pas la réponse. Appelée par le worker (au plus une fois par
        jour) et par le bouton « oublier » de l'interface.
        """
        if self.personal:
            return 0
        conn = self._connect()
        now_iso = _iso(_now())
        with conn:
            rows = conn.execute(
                "SELECT id FROM passages WHERE valid_until IS NOT NULL "
                "AND valid_until <= ?",
                (now_iso,),
            ).fetchall()
            ids = [row["id"] for row in rows]
            if ids:
                conn.executemany(
                    "DELETE FROM passages WHERE id = ?", [(eid,) for eid in ids]
                )
                conn.executemany(
                    "DELETE FROM passages_fts WHERE mem_id = ?", [(eid,) for eid in ids]
                )
                self._bump_vector_version(conn)
        return len(ids) if ids else 0

    def _enforce_cap(self, conn: sqlite3.Connection) -> None:
        """Plafond disque : d'abord les expirés, puis les moins utilisés."""
        try:
            size = self.path.stat().st_size
        except OSError:
            return
        if size <= self.max_db_bytes:
            return
        now_iso = _iso(_now())
        with conn:
            conn.execute(
                "DELETE FROM passages WHERE valid_until IS NOT NULL "
                "AND valid_until <= ?",
                (now_iso,),
            )
            if self.path.stat().st_size <= self.max_db_bytes:
                return
            rows = conn.execute(
                "SELECT id FROM passages "
                "ORDER BY (hit_count + cited_count) ASC, fetched_at ASC "
                "LIMIT 500"
            ).fetchall()
            ids = [row["id"] for row in rows]
            if ids:
                conn.executemany(
                    "DELETE FROM passages WHERE id = ?", [(eid,) for eid in ids]
                )
                conn.executemany(
                    "DELETE FROM passages_fts WHERE mem_id = ?",
                    [(eid,) for eid in ids],
                )
                self._bump_vector_version(conn)

    def delete_all(self) -> dict:
        """Oubli total (bouton de l'interface) : passages, FTS, URL vues."""
        conn = self._connect()
        with conn:
            if self.personal:
                facts = conn.execute("SELECT COUNT(*) c FROM facts").fetchone()
                conn.execute("DELETE FROM facts")
                conn.execute("DELETE FROM facts_fts")
                counts = {"facts": facts["c"] if facts else 0}
            else:
                passages = conn.execute("SELECT COUNT(*) c FROM passages").fetchone()
                urls = conn.execute("SELECT COUNT(*) c FROM urls_seen").fetchone()
                conn.execute("DELETE FROM passages")
                conn.execute("DELETE FROM passages_fts")
                conn.execute("DELETE FROM urls_seen")
                counts = {
                    "passages": passages["c"] if passages else 0,
                    "urls_seen": urls["c"] if urls else 0,
                }
                self._bump_vector_version(conn)
        with self._vec_lock:
            self._vec_cache = {"version": None, "model": "", "matrix": None, "ids": []}
        return counts

    def stats(self) -> dict:
        """Compteurs et état, pour l'interface et l'instrumentation."""
        conn = self._connect()
        try:
            size = self.path.stat().st_size
        except OSError:
            size = 0
        data = {"personal": self.personal, "size_bytes": size, "path": str(self.path)}
        if self.personal:
            facts = conn.execute("SELECT COUNT(*) c FROM facts").fetchone()
            data["facts"] = facts["c"] if facts else 0
        else:
            now_iso = _iso(_now())
            total = conn.execute("SELECT COUNT(*) c FROM passages").fetchone()
            valid = conn.execute(
                "SELECT COUNT(*) c FROM passages "
                "WHERE valid_until IS NULL OR valid_until > ?",
                (now_iso,),
            ).fetchone()
            urls = conn.execute("SELECT COUNT(*) c FROM urls_seen").fetchone()
            kinds = conn.execute(
                "SELECT kind, COUNT(*) c FROM passages GROUP BY kind"
            ).fetchall()
            data.update(
                {
                    "passages": total["c"] if total else 0,
                    "passages_valid": valid["c"] if valid else 0,
                    "urls_seen": urls["c"] if urls else 0,
                    "by_kind": {row["kind"]: row["c"] for row in kinds},
                    "embed_model": self._read_meta(conn, "embed_model") or "",
                    "embed_dim": self._read_meta(conn, "embed_dim") or "",
                    "schema_version": self._read_meta(conn, "schema_version") or "",
                }
            )
        return data

    # ------------------------------------------------- faits personnels
    def save_fact(
        self,
        *,
        subject: str,
        relation: str,
        value: str,
        provenance: str = "user",
        confidence: float = 1.0,
        source: str = "",
        replaces: str = "",
        valid_until: Optional[datetime] = None,
    ) -> dict:
        """Écrit un fait explicite ; un fait contredit **ferme** l'ancien.

        ``replaces`` ferme la fenêtre du fait remplacé (``valid_until=now``) :
        « vrai en mars » reste interrogeable, la correction n'écrase pas
        l'histoire. L'écriture est explicite (l'utilisateur ou l'agent à sa
        demande) : aucun fait personnel n'est extrait en silence d'une
        conversation — c'est le consent gate de V1 (12.md, correction 5).
        """
        if not self.personal:
            raise ValueError("save_fact exige un magasin personnel")
        if not str(value or "").strip() or not str(subject or "").strip():
            raise ValueError("subject et value sont obligatoires")
        conn = self._connect()
        now = _now()
        fid = hashlib.sha256(
            "\x00".join(
                (
                    str(subject or "").strip().lower(),
                    str(relation or "").strip().lower(),
                    re.sub(r"\s+", " ", str(value or "").lower()).strip(),
                )
            ).encode("utf-8")
        ).hexdigest()[:24]
        with conn:
            if replaces:
                conn.execute(
                    "UPDATE facts SET valid_until = ?, updated_at = ? WHERE id = ?",
                    (_iso(now), _iso(now), replaces),
                )
            conn.execute(
                "INSERT INTO facts(id, subject, relation, value, provenance, "
                "confidence, valid_from, valid_until, replaces, source, "
                "created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET "
                "value=excluded.value, provenance=excluded.provenance, "
                "confidence=excluded.confidence, valid_until=excluded.valid_until, "
                "replaces=excluded.replaces, source=excluded.source, "
                "updated_at=excluded.updated_at",
                (
                    fid,
                    str(subject).strip()[:500],
                    str(relation or "").strip()[:200],
                    str(value).strip()[:4000],
                    (provenance or "user")[:50],
                    float(confidence),
                    _iso(now),
                    _iso(valid_until),
                    (replaces or "")[:64],
                    (source or "")[:500],
                    _iso(now),
                    _iso(now),
                ),
            )
            conn.execute("DELETE FROM facts_fts WHERE mem_id = ?", (fid,))
            conn.execute(
                "INSERT INTO facts_fts(subject, relation, value, mem_id) "
                "VALUES(?,?,?,?)",
                (str(subject).strip(), str(relation or ""), str(value), fid),
            )
        return {"id": fid, "saved": True}

    def list_facts(self, *, include_closed: bool = False) -> list[dict]:
        """Faits personnels pour la surface de revue (lire, corriger, purger).

        Une mémoire personnelle non inspectable est un défaut (Synthèse
        §4.2) : tout ce qui est stocké doit pouvoir être relu ici.
        """
        if not self.personal:
            return []
        conn = self._connect()
        now_iso = _iso(_now())
        query = "SELECT * FROM facts"
        if not include_closed:
            rows = conn.execute(
                query + " WHERE valid_until IS NULL OR valid_until > ? "
                "ORDER BY updated_at DESC",
                (now_iso,),
            )
        else:
            rows = conn.execute(query + " ORDER BY updated_at DESC")
        return [
            {
                "id": row["id"],
                "subject": row["subject"],
                "relation": row["relation"],
                "value": row["value"],
                "provenance": row["provenance"],
                "confidence": row["confidence"],
                "valid_until": row["valid_until"],
                "replaces": row["replaces"],
                "source": row["source"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def recall_facts(self, query: str, *, k: int = 5) -> list[dict]:
        """Rappel des faits personnels : lexical d'abord (noms, identifiants).

        Les questions personnelles portent sur des noms et des identifiants,
        là où le vecteur seul est mauvais (Synthèse §4.2) ; le nombre de faits
        d'un particulier ne justifie aucun index vectoriel.
        """
        if not self.personal:
            return []
        conn = self._connect()
        now_iso = _iso(_now())
        fts = _fts_query(query, max_terms=12)
        rows: list[sqlite3.Row] = []
        if fts:
            try:
                rows = conn.execute(
                    "SELECT f.* FROM facts_fts t JOIN facts f ON f.id = t.mem_id "
                    "WHERE facts_fts MATCH ? "
                    "AND (f.valid_until IS NULL OR f.valid_until > ?) "
                    "ORDER BY bm25(facts_fts) LIMIT ?",
                    (fts, now_iso, int(k)),
                ).fetchall()
            except sqlite3.OperationalError as exc:
                logger.info("mémoire : rappel de faits indisponible (%s)", exc)
                rows = []
        if not rows:
            # repli exact : un identifiant n'est pas toujours un mot FTS
            tokens = [t for t in re.findall(r"[\wÀ-ÿ]+", (query or "").lower()) if len(t) >= 2][:3]
            if tokens:
                like = " AND ".join(
                    "(LOWER(subject) LIKE ? OR LOWER(relation) LIKE ? OR LOWER(value) LIKE ?)"
                    for _ in tokens
                )
                params: list[Any] = []
                for token in tokens:
                    params.extend([f"%{token}%"] * 3)
                rows = conn.execute(
                    f"SELECT * FROM facts WHERE {like} "
                    "AND (valid_until IS NULL OR valid_until > ?) LIMIT ?",
                    (*params, now_iso, int(k)),
                ).fetchall()
        return [
            {
                "id": row["id"],
                "subject": row["subject"],
                "relation": row["relation"],
                "value": row["value"],
                "provenance": row["provenance"],
                "confidence": row["confidence"],
                "valid_until": row["valid_until"],
                "source": row["source"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def forget_fact(self, fact_id: str) -> dict:
        """Supprime (ou ferme) un fait : la surface de revue reste honnête."""
        if not self.personal:
            return {"deleted": 0}
        conn = self._connect()
        with conn:
            conn.execute("DELETE FROM facts_fts WHERE mem_id = ?", (fact_id,))
            deleted = conn.execute(
                "DELETE FROM facts WHERE id = ?", (fact_id,)
            ).rowcount
        return {"deleted": int(deleted or 0)}


def store_path_for(base_dir: str | Path, user_id: str, *, personal: bool) -> Path:
    """Chemin du magasin d'un utilisateur : un dossier par utilisateur."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(user_id or "default").strip()) or "default"
    name = PERSONAL_MEMORY_FILENAME if personal else WEB_MEMORY_FILENAME
    return Path(base_dir) / safe / name
