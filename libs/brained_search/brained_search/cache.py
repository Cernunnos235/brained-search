"""Cache TTL des résultats de recherche (SearXNG, robots.txt, pages scrapées).

Backend mémoire par défaut (aucune dépendance) ; si ``BRAINED_CACHE_URL``
(ancien nom : ``BRAINDED_CACHE_URL``) est défini (ex.
``redis://valkey:6379/1``), un backend Valkey/Redis est utilisé — le paquet
``redis`` est alors requis (extra ``brained-search[cache]``), sinon repli
silencieux en mémoire.

Les valeurs sont sérialisées en JSON : ne stocker que des structures simples
(list[dict], str, bool...). Le backend mémoire est protégé par un verrou : la
GUI Gradio exécute les handlers dans plusieurs threads.

Le backend mémoire est borné **en entrées et en octets** (``CACHE_MAX_BYTES``,
64 Mio par défaut) et évince en LRU : une page de 2 Mo ne peut plus remplir le
processus, et une entrée relue survit à l'éviction.

Si le backend partagé tombe en panne, ``get`` **et** ``set`` basculent ensemble
en mémoire (drapeau unique) : une écriture ne peut plus atterrir dans un
backend que la lecture n'interroge pas — sinon le cache se scinde et les hits
disparaissent sans raison visible.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Optional

from .config import _env_int, _env_str

logger = logging.getLogger(__name__)


class TTLCache:
    """Cache clé/valeur avec TTL, mémoire ou Valkey/Redis."""

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        ttl_s: int = 24 * 3600,
        max_size: int = 1024,
        max_bytes: Optional[int] = None,
        prefix: str = "brained",
    ):
        self._url = url if url is not None else _env_str("CACHE_URL")
        self._ttl = max(1, int(ttl_s))
        self._max_size = max(1, max_size)
        self._max_bytes = max(
            1,
            int(
                max_bytes
                if max_bytes is not None
                else _env_int("CACHE_MAX_BYTES", 64 * 1024 * 1024)
            ),
        )
        self._prefix = prefix
        # ordre d'insertion = ordre d'utilisation : la plus ancienne d'abord
        self._mem: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
        # taille sérialisée de chaque entrée, pour borner le cache en octets
        self._sizes: dict[str, int] = {}
        self._bytes = 0
        self._lock = threading.Lock()
        self._redis = None
        self._degraded = False
        if self._url:
            try:
                import redis  # noqa: PLC0415

                self._redis = redis.Redis.from_url(self._url, socket_timeout=2)
                self._redis.ping()
            except Exception as e:
                logger.warning(
                    "cache %s indisponible (%s), repli mémoire", self._url, e
                )
                self._redis = None
                self._degraded = True

    def _key(self, kind: str, obj: Any) -> str:
        material = {"ttl": self._ttl, "value": obj} if kind == "page" else obj
        payload = json.dumps(material, sort_keys=True, default=str)
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
        return f"{self._prefix}:{kind}:{digest}"

    def _degrade(self, error: Exception) -> None:
        """Abandonne le backend partagé : ``get`` et ``set`` passent en mémoire.

        Le drapeau est unique et définitif : après une panne, les deux
        opérations utilisent le même backend. Alterner (écrire en mémoire,
        relire dans Redis) rendait le cache dépendant de l'ordre des pannes.
        """
        if self._redis is None:
            return
        logger.warning(
            "cache %s en panne (%s), repli mémoire pour get et set", self._url, error
        )
        self._redis = None
        self._degraded = True

    @property
    def degraded(self) -> bool:
        """Vrai quand le backend partagé a été abandonné pour la mémoire."""
        return self._degraded

    @property
    def memory_bytes(self) -> int:
        """Octets actuellement occupés par le backend mémoire (observabilité)."""
        return self._bytes

    # ------------------------------------------------------------- mémoire
    def _forget(self, key: str) -> None:
        """Retire une entrée mémoire et sa taille (appelé sous verrou)."""
        if self._mem.pop(key, None) is not None:
            self._bytes -= self._sizes.pop(key, 0)

    def _purge_expired(self, now: float) -> None:
        """Retire les entrées expirées (appelé sous verrou)."""
        expired = [k for k, (expires_at, _) in self._mem.items() if expires_at < now]
        for k in expired:
            self._forget(k)

    def _remember(self, key: str, value: Any, ttl: int) -> None:
        """Écrit dans le backend mémoire sous les deux bornes (entrées, octets).

        L'éviction est LRU : l'ordre du dictionnaire est l'ordre d'utilisation,
        rafraîchi à chaque ``get``. Une entrée plus grosse que ``max_bytes``
        n'est jamais conservée — la borne est stricte.
        """
        try:
            size = len(json.dumps(value, default=str).encode("utf-8"))
        except (TypeError, ValueError):
            size = len(str(value).encode("utf-8"))
        now = time.monotonic()
        with self._lock:
            self._purge_expired(now)
            self._forget(key)
            self._mem[key] = (now + ttl, value)
            self._sizes[key] = size
            self._bytes += size
            while self._mem and (
                len(self._mem) > self._max_size or self._bytes > self._max_bytes
            ):
                self._forget(next(iter(self._mem)))

    def get(self, kind: str, obj: Any) -> Any | None:
        key = self._key(kind, obj)
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
            except Exception as e:
                self._degrade(e)
            else:
                if not raw:
                    return None
                try:
                    return json.loads(raw)
                except ValueError as e:
                    # entrée illisible : une valeur corrompue ne doit pas
                    # condamner le backend partagé
                    logger.debug("cache entry unreadable: %s", e)
                    return None
        now = time.monotonic()
        with self._lock:
            item = self._mem.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at < now:
                self._forget(key)
                return None
            # relue = utilisée : elle passe en fin d'ordre (LRU)
            self._mem.move_to_end(key)
            return value

    def set(self, kind: str, obj: Any, value: Any, ttl_s: Optional[int] = None) -> None:
        """Enregistre ``value``. ``ttl_s`` remplace le TTL par défaut de
        l'instance (une recherche « fraîcheur = jour » ne doit pas être
        resservie pendant 24 h)."""
        ttl = max(1, int(ttl_s)) if ttl_s else self._ttl
        key = self._key(kind, obj)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl, json.dumps(value, default=str))
                return
            except Exception as e:
                # même drapeau que ``get`` : l'écriture ne part pas seule en
                # mémoire pendant que les lectures continuent d'interroger Redis
                self._degrade(e)
        self._remember(key, value, ttl)
