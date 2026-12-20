"""Worker d'écriture de la mémoire de recherche (Mémoire/12.md, étape 3).

L'écriture est **asynchrone et jamais bloquante** : après la réponse, le
pipeline remet un travail dans une file bornée et n'attend rien. Le
consommateur est un thread démon dédié, pas une tâche asyncio : trois
chemins d'exécution ferment ou n'ont pas de boucle d'événements
(``mcp_local`` exécute ``asyncio.run`` dans un thread, Gradio passe par
``research_sync``, le serveur autonome a sa boucle à lui) — une
``asyncio.Queue`` perdrait ses écritures à la fermeture de chaque boucle.
``queue.Queue`` + thread traverse les trois.

File bornée (256) : pleine = le travail est jeté, jamais la recherche
retardée. Un échec d'écriture est journalisé et compté, pas relancé au-delà
d'une reprise : la mémoire est une optimisation, pas une contrainte.

Règles d'admission (12.md, correction 2) — seul ce qui a été **payé** entre :

- chemin avec synthèse (``brained_search``, ``deep_brained_search``) :
  passages **effectivement cités** + une entrée ``synthesis`` (réponse,
  affirmations vérifiées, URL) ;
- chemin brut (``fast_search`` / ``research_raw``) : le top-N **final**
  après déduplication et fusion, sans quoi un utilisateur qui n'utilise que
  ``fast_search`` ne remplit jamais sa mémoire ;
- toujours : le registre ``url_seen`` — URL lues et retenues (succès) et
  impasses (échecs de scraping), pour ne pas re-tenter les 404 et paywalls.

N'entre jamais : extraits de résultats de moteur (seuls les passages scrapés
comptent), pages en échec ou rejetées, les documents internes (le RAG les
garde déjà), et **ce que la mémoire elle-même a servi** — un rappel ne doit
pas se réécrire à chaque recherche (anti-boucle).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

from .config import BrainedSearchConfig, _env_float, _env_str
from .memory_freshness import parse_iso_date
from .memory_store import MemoryStore, _WriteEntry, store_path_for
from .models import Claim, Passage, SearchResult

logger = logging.getLogger(__name__)


@dataclass
class WriteJob:
    """Un travail d'écriture : entrées + registre d'URL, tout ou rien."""

    entries: list[_WriteEntry] = field(default_factory=list)
    urls_ok: list[str] = field(default_factory=list)
    urls_failed: list[str] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    origin: str = ""


class MemoryWriter:
    """Un worker par magasin : file bornée, drop plutôt que blocage."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        embedder: Optional[Callable[[list[str]], list[list[float]]]] = None,
        embed_model: str = "",
        queue_size: int = 256,
        retries: int = 1,
        write_timeout_s: float = 2.0,
        purge_interval_s: float = 86400.0,
    ):
        self.store = store
        self.embedder = embedder
        self.embed_model = embed_model
        self.retries = max(0, int(retries))
        self.write_timeout_s = float(write_timeout_s)
        self.purge_interval_s = float(purge_interval_s)
        self.queue: "queue.Queue[Optional[WriteJob]]" = queue.Queue(maxsize=max(1, int(queue_size)))
        self.stats: dict[str, int] = {
            "submitted": 0,
            "written": 0,
            "dropped_full": 0,
            "failed": 0,
            "urls_ok": 0,
            "urls_failed": 0,
            "purged": 0,
        }
        self._last_purge = 0.0
        self._thread = threading.Thread(
            target=self._run, name=f"brained-memory-{store.path.stem}", daemon=True
        )
        self._thread.start()

    # ------------------------------------------------------------- soumission
    def submit(self, job: WriteJob) -> bool:
        """Remet un travail ; ``False`` = file pleine (jeté, compté).

        Appelable depuis n'importe quel contexte (boucle asyncio, thread
        Gradio, thread du serveur autonome) : ``put_nowait`` ne bloque jamais.
        """
        if job is None or (not job.entries and not job.urls_ok and not job.urls_failed):
            return True
        self.stats["submitted"] += 1
        try:
            self.queue.put_nowait(job)
            return True
        except queue.Full:
            self.stats["dropped_full"] += 1
            logger.info(
                "mémoire : file d'écriture pleine (%d entrées), travail jeté",
                self.queue.maxsize,
            )
            return False

    def close(self) -> None:
        """Demande l'arrêt du worker (le daemon meurt avec le processus)."""
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass

    # ------------------------------------------------------------- worker
    def _run(self) -> None:
        while True:
            try:
                job = self.queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if job is None:
                return
            started = time.monotonic()
            try:
                self._process(job)
                if self.purge_interval_s > 0 and (
                    not self._last_purge
                    or (time.monotonic() - self._last_purge) >= self.purge_interval_s
                ):
                    self._last_purge = time.monotonic()
                    self.stats["purged"] += self.store.purge_expired()
            except Exception as exc:  # noqa: BLE001 - la mémoire ne casse rien
                self.stats["failed"] += 1
                logger.info("mémoire : écriture en échec (%s)", exc)
            finally:
                spent = time.monotonic() - started
                if spent > max(self.write_timeout_s, 1.0) * 3:
                    logger.info(
                        "mémoire : écriture lente (%.1f s, seuil %g s)",
                        spent,
                        self.write_timeout_s,
                    )

    def _process(self, job: WriteJob) -> None:
        for attempt in range(1 + self.retries):
            try:
                if job.entries:
                    self.store.write_entries(
                        job.entries, embedder=self.embedder, embed_model=self.embed_model
                    )
                    self.stats["written"] += len(job.entries)
                if job.cited_ids:
                    self.store.bump_cited(job.cited_ids)
                for url in job.urls_ok:
                    self.store.record_url_seen(url, status="ok")
                    self.stats["urls_ok"] += 1
                for url in job.urls_failed:
                    self.store.record_url_seen(url, status="failed")
                    self.stats["urls_failed"] += 1
                return
            except Exception as exc:  # noqa: BLE001 - une reprise, pas plus
                if attempt >= self.retries:
                    raise
                logger.info(
                    "mémoire : écriture réessayée après %s (%d/%d)",
                    exc,
                    attempt + 1,
                    self.retries,
                )
                time.sleep(0.1)


# Un worker par chemin de base : l'app cache les orchestrateurs par
# utilisateur (TTL 10 min) ; sans ce registre, chaque reconstruction
# laisserait un thread de plus. La clé est le chemin du magasin.
_WRITERS: dict[str, MemoryWriter] = {}
_WRITERS_LOCK = threading.Lock()


def get_writer(
    store: MemoryStore,
    *,
    embedder: Optional[Callable],
    embed_model: str,
    queue_size: int,
    retries: int,
    write_timeout_s: float,
    purge_interval_s: float,
) -> MemoryWriter:
    with _WRITERS_LOCK:
        writer = _WRITERS.get(str(store.path))
        if writer is None:
            writer = MemoryWriter(
                store,
                embedder=embedder,
                embed_model=embed_model,
                queue_size=queue_size,
                retries=retries,
                write_timeout_s=write_timeout_s,
                purge_interval_s=purge_interval_s,
            )
            _WRITERS[str(store.path)] = writer
        return writer


# ---------------------------------------------------------------------------
# Règles d'admission : construction du travail depuis une recherche finie
# ---------------------------------------------------------------------------


def _first_category(result: SearchResult) -> str:
    """Catégorie de la recherche : celle des groupes, sinon « general »."""
    request = result.request or {}
    for group in request.get("web_queries") or []:
        category = getattr(group, "category", None) or (
            group.get("category") if isinstance(group, dict) else None
        )
        if category:
            return str(category)
    return "general"


def _passage_entry(passage: Passage, category: str, fetched_at: datetime) -> _WriteEntry:
    return _WriteEntry(
        kind="passage",
        category=category,
        url=passage.url or passage.source or "",
        text=passage.text,
        quote=passage.quote or (passage.text or "")[:300],
        title=passage.title or "",
        published_at=parse_iso_date(passage.date),
        fetched_at=fetched_at,
    )


def _synthesis_entry(
    result: SearchResult, claims: list[Claim], category: str, fetched_at: datetime
) -> Optional[_WriteEntry]:
    """La synthèse : réponse + affirmations vérifiées + URL citées.

    Un nouveau brief ressemble rarement à une ancienne synthèse, mais quand
    il y ressemble, tout le travail est déjà fait — c'est l'entrée qui
    rapporte le plus, et la plus coûteuse à refaire.
    """
    answer = (result.answer or "").strip()
    if not answer and not claims:
        return None
    urls = sorted({p.url or p.source for p in result.passages if p.kind == "web" and (p.url or p.source)})
    verified = [c for c in claims if c.verification == "verified"]
    lines = [answer] if answer else []
    if verified:
        lines.append("")
        lines.append("Affirmations vérifiées :")
        lines.extend(f"- {c.text}" for c in verified[:20])
    if urls:
        lines.append("")
        lines.append("Sources : " + " ; ".join(urls[:15]))
    return _WriteEntry(
        kind="synthesis",
        category=category,
        url="",
        text="\n".join(lines),
        quote=(verified[0].text if verified else answer)[:400],
        title=(result.request or {}).get("brief", "")[:200] or "synthèse",
        fetched_at=fetched_at,
    )


def build_search_job(
    result: SearchResult, *, raw: bool, top_n: int, now: Optional[datetime] = None
) -> WriteJob:
    """Applique les règles d'admission à une recherche **terminée**.

    Vérifie l'anti-boucle : un passage servi par la mémoire
    (``metadata["memory"]``) n'est jamais réécrit — un rappel qui se
    réécrirait à chaque recherche doublerait la base sans rien apprendre.
    """
    fetched_at = now or datetime.now(timezone.utc)
    category = _first_category(result)
    claims = list(result.claims or [])
    # cités : identifiants des passages qu'une affirmation référence
    cited_ids = sorted({pid for claim in claims for pid in claim.evidence})
    by_id = {p.id: p for p in result.passages}
    cited_passages = [by_id[pid] for pid in cited_ids if pid in by_id]
    web_passages = [p for p in result.passages if p.kind == "web"]

    def _memorable(passage: Passage) -> bool:
        # anti-boucle : la mémoire ne se réécrit pas elle-même
        return not ((passage.metadata or {}).get("memory") if passage.metadata else None)

    entries: list[_WriteEntry] = []
    if raw:
        # chemin brut : le top-N final — pas de sum_LLM, donc pas de cités ;
        # ces passages sont éligibles au rappel et à l'incrément de hit_count
        for passage in [p for p in web_passages if _memorable(p)][: max(1, int(top_n))]:
            entries.append(_passage_entry(passage, category, fetched_at))
    else:
        # chemin avec synthèse : passages effectivement cités (par une
        # affirmation, vérifiée ou non — le modèle les a choisis) + synthèse
        for passage in [p for p in cited_passages if p.kind == "web" and _memorable(p)]:
            entries.append(_passage_entry(passage, category, fetched_at))
        synthesis = _synthesis_entry(result, claims, category, fetched_at)
        if synthesis is not None:
            entries.append(synthesis)
    # url_seen : tout ce qui a été scrapé et retenu, même non cité — le
    # court-circuit a besoin de l'URL, pas du texte seul
    urls_ok = sorted({p.url or p.source for p in web_passages if p.url or p.source})
    urls_failed = sorted(
        {
            item.get("url", "")
            for item in (result.trace.pages_failed if result.trace else [])
            if item.get("url")
        }
    )
    # cited_count : les passages qu'une affirmation **vérifiée** étaye
    verified_ids = sorted(
        {pid for claim in claims if claim.verification == "verified" for pid in claim.evidence}
    )
    return WriteJob(
        entries=entries,
        urls_ok=urls_ok,
        urls_failed=urls_failed,
        cited_ids=[pid for pid in verified_ids if pid in by_id],
        origin="raw" if raw else "research",
    )


# ---------------------------------------------------------------------------
# Embedder distant (serveur MCP autonome) — le même contrat que le RAG local
# ---------------------------------------------------------------------------


def env_embedder() -> tuple[Optional[Callable[[list[str]], list[list[float]]]], str]:
    """Embedder OpenAI-compatible depuis ``BRAINED_EMBED_*``, ou ``(None, "")``.

    Le serveur autonome n'a pas de pool ktem : sans endpoint configuré, la
    mémoire reste 100 % lexicale — c'est le précédent de ``local_rag``.
    """
    base = _env_str("EMBED_BASE_URL", "").rstrip("/")
    model = _env_str("EMBED_MODEL", "")
    if not base or not model:
        return None, ""
    api_key = _env_str("EMBED_API_KEY", "")
    timeout_s = _env_float("EMBED_TIMEOUT_S", 30.0)
    try:
        import httpx
    except ImportError:  # pragma: no cover - httpx est une dépendance du paquet
        return None, ""

    def _embed(texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 16):
            batch = texts[start : start + 16]
            response = httpx.post(
                f"{base}/embeddings",
                json={"model": model, "input": batch},
                headers=headers,
                timeout=timeout_s,
            )
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda d: int(d.get("index", 0)))
            vectors.extend([list(map(float, item["embedding"])) for item in data])
        return vectors

    return _embed, model


# ---------------------------------------------------------------------------
# Face de la mémoire pour l'orchestrateur
# ---------------------------------------------------------------------------


class SearchMemory:
    """La mémoire de recherche d'un orchestrateur : rappel + écriture.

    Construite seulement si un dossier de base existe (``memory_dir``) :
    sans dossier, aucune mémoire — aucun fichier n'est créé à l'aveugle.
    """

    def __init__(self, config: BrainedSearchConfig):
        self.config = config
        base = str(config.memory_dir or "").strip()
        self.enabled = bool(config.web_memory_enabled and base)
        self.store: Optional[MemoryStore] = None
        self.writer: Optional[MemoryWriter] = None
        if not self.enabled:
            return
        self.store = MemoryStore(
            store_path_for(base, config.memory_user_id, personal=False),
            personal=False,
            max_db_bytes=config.memory_max_db_bytes,
        )
        embedder, model = self._resolve_embedder(config)
        self.embedder = embedder
        self.embed_model = model or str(config.memory_embed_model or "")
        self.writer = get_writer(
            self.store,
            embedder=self.embedder,
            embed_model=self.embed_model,
            queue_size=config.memory_queue_size,
            retries=1,
            write_timeout_s=2.0,
            purge_interval_s=config.memory_purge_interval_s,
        )

    @staticmethod
    def _resolve_embedder(
        config: BrainedSearchConfig,
    ) -> tuple[Optional[Callable], str]:
        """L'embedder injecté s'il existe, sinon l'endpoint de l'environnement."""
        if config.memory_embedder is not None:
            return config.memory_embedder, str(config.memory_embed_model or "injected")
        return env_embedder()

    # ------------------------------------------------------------- lecture
    def recall(
        self,
        brief: str,
        *,
        k: Optional[int] = None,
        freshness: Optional[str] = None,
    ) -> list[Any]:
        """Rappel fail-open : tout échec vaut une mémoire vide, jamais une
        exception — et borné par ``k``."""
        if not self.enabled or self.store is None:
            return []
        try:
            return self.store.recall(
                (brief or "")[: max(1, int(self.config.memory_recall_brief_chars))],
                k=int(k or self.config.memory_recall_k),
                min_similarity=float(self.config.memory_min_similarity),
                embedder=self.embedder,
                embed_model=self.embed_model,
                freshness=freshness,
            )
        except Exception as exc:  # noqa: BLE001 - fail-open, par contrat
            logger.info("mémoire : rappel en échec (%s)", exc)
            return []

    def passages_for_urls(
        self, urls: Iterable[str], freshness: Optional[str] = None
    ) -> dict[str, Any]:
        """Passages frais par URL canonique (court-circuit de scraping)."""
        if not self.enabled or self.store is None:
            return {}
        try:
            return self.store.passages_for_urls(urls, freshness=freshness)
        except Exception as exc:  # noqa: BLE001 - fail-open
            logger.info("mémoire : court-circuit indisponible (%s)", exc)
            return {}

    def failed_urls(self) -> set[str]:
        """Impasses récentes à ne pas re-tenter."""
        if not self.enabled or self.store is None:
            return set()
        try:
            return self.store.recent_url_failures(
                window_s=self.config.memory_url_fail_window_s,
                min_count=self.config.memory_url_fail_skip_count,
            )
        except Exception:  # noqa: BLE001 - fail-open
            return set()

    # ------------------------------------------------------------- écriture
    def after_research(self, result: SearchResult, *, raw: bool) -> dict:
        """Enfile l'écriture d'une recherche terminée (jamais bloquant)."""
        if not self.enabled or self.writer is None:
            return {"enabled": False}
        try:
            job = build_search_job(
                result, raw=raw, top_n=int(self.config.memory_raw_top_n)
            )
        except Exception as exc:  # noqa: BLE001 - la mémoire ne casse pas la réponse
            logger.info("mémoire : construction du travail impossible (%s)", exc)
            return {"enabled": True, "error": str(exc)}
        submitted = self.writer.submit(job)
        return {
            "enabled": True,
            "submitted": submitted,
            "entries": len(job.entries),
            "urls_ok": len(job.urls_ok),
            "urls_failed": len(job.urls_failed),
            "origin": job.origin,
        }

    # ------------------------------------------------------------- état
    def stats(self) -> dict:
        if not self.enabled or self.store is None:
            return {"enabled": False}
        data = self.store.stats()
        if self.writer is not None:
            data["writer"] = dict(self.writer.stats)
        data["failed_url_count"] = len(self.failed_urls())
        return data

    def purge(self) -> dict:
        """Oubli de la mémoire de recherche (bouton de l'interface)."""
        if not self.enabled or self.store is None:
            return {"deleted": 0, "enabled": False}
        return self.store.delete_all()
