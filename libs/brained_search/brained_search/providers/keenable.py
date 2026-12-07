"""API « search » de Keenable : un index Web sémantique, **gratuit sans clé**.

API : ``POST https://api.keenable.ai/v1/search`` avec ``X-API-Key: <clé>``, ou
``POST https://api.keenable.ai/v1/search/public`` avec
``X-Keenable-Title: <nom de l'application>``
(https://docs.keenable.ai/api-reference/search.md). Le corps est le même :
``{"query": …, "mode": "pro"|"realtime", "max_results": …, "published_after"…,
"exclude_domains": […]}``. La réponse est déjà classée : ``results[]`` porte
``title``, ``url``, ``snippet``, ``published_at`` (``description`` est déprécié
et toujours vide).

Trois points qui expliquent la forme du module :

- **sans clé, l'API est gratuite** et limitée par adresse IP (l'appel doit
  alors nommer l'application dans ``X-Keenable-Title``, sinon ``400``
  ``missing_app_title``) ; avec une clé, chaque appel réussi est facturé au
  crédit. C'est donc un fournisseur **à quota** : il occupe le créneau du
  premier ensemble (ou de tous, en usage ``light``), et le réglage
  ``light`` / ``frequent`` de §4.24 décide de sa fréquence — comme Decodo. Il
  est simplement le seul du créneau qui fonctionne **sans rien configurer**.
- **il n'a ni pays ni langue** : l'index est multilingue et la requête est
  envoyée telle quelle (``lang`` est accepté et ignoré, comme pour LangSearch).
  La fraîcheur passe par ``published_after`` (une date).
- **``site`` n'accepte qu'un site** : les domaines demandés passent donc par des
  opérateurs de requête (``site:`` / ``-site:``) et ``exclude_domains`` reste
  le champ d'exclusion de l'API.
"""

from __future__ import annotations

import asyncio
import logging
import random
import weakref
from typing import Optional

import httpx

from ..cache import TTLCache
from ..config import DEFAULT_KEENABLE_PUBLIC_URL, DEFAULT_KEENABLE_URL, _env_int
from .base import (
    SearchHit,
    SearchProvider,
    freshness_since,
    is_usable_url,
    normalize_url,
)

logger = logging.getLogger(__name__)

#: Extrait transmis à sel_LLM : le ``snippet`` de l'API suffit à présélectionner.
MAX_SNIPPET_CHARS = 1000

#: TTL du cache négatif (recherche sans résultat).
NEGATIVE_CACHE_TTL_S = 300

#: Plafond de l'API pour ``max_results``.
MAX_RESULTS_CAP = 50

#: Modes acceptés par l'API.
MODES = ("pro", "realtime")

_caches: dict[int, TTLCache] = {}


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_keenable")
        _caches[ttl] = cache
    return cache


def _clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class KeenableProvider(SearchProvider):
    """Interroge la recherche Web de Keenable et normalise ses résultats.

    - un client HTTP par boucle d'événements, réutilisé entre requêtes ;
    - cache TTL par corps de requête (clé et nom d'application exclus) ;
    - **sans clé**, l'appel passe par ``/public`` et nomme l'application ; avec
      une clé, par ``/v1/search`` et l'en-tête ``X-API-Key``.
    """

    name = "keenable"

    def __init__(
        self,
        api_key: str = "",
        base_url: str = DEFAULT_KEENABLE_URL,
        public_url: str = DEFAULT_KEENABLE_PUBLIC_URL,
        *,
        mode: str = "realtime",
        title: str = "Brained Search",
        timeout_s: float = 10.0,
        max_retries: int = 1,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_KEENABLE_URL).strip()
        self.public_url = (public_url or DEFAULT_KEENABLE_PUBLIC_URL).strip()
        self.mode = mode if mode in MODES else "realtime"
        self.title = (title or "Brained Search").strip()[:256]
        self.timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._cache = cache
        self._cache_ttl_s = cache_ttl_s
        self._clients: (
            "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]"
        ) = weakref.WeakKeyDictionary()

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=self.timeout_s)
            self._clients[loop] = client
        return client

    @property
    def endpoint(self) -> str:
        """URL de l'appel : le chemin **public** quand aucune clé n'est réglée."""
        return self.base_url if self.api_key else self.public_url

    # ---------------------------------------------------------------- requête
    def build_payload(
        self,
        query: str,
        *,
        max_results: int = 10,
        freshness: Optional[str] = None,
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
    ) -> dict:
        """Corps JSON de la recherche, sans la clé.

        ``include_domains`` devient des opérateurs ``site:`` (le champ ``site``
        de l'API n'accepte qu'un site) ; ``exclude_domains`` part dans son
        champ, qui écarte aussi les sous-domaines.
        """
        text = " ".join(str(query or "").split())
        for domain in include_domains or []:
            name = str(domain or "").strip()
            if name:
                text += f" site:{name}"
        payload: dict = {
            "query": text,
            "mode": self.mode,
            "max_results": max(1, min(MAX_RESULTS_CAP, int(max_results))),
        }
        excluded = [
            str(domain or "").strip()
            for domain in (exclude_domains or [])
            if str(domain or "").strip()
        ]
        if excluded:
            payload["exclude_domains"] = excluded
        since = freshness_since(freshness)
        if since:
            payload["published_after"] = since
        return payload

    def headers(self) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        else:
            headers["X-Keenable-Title"] = self.title
        return headers

    async def _fetch(self, payload: dict) -> dict:
        """Un appel HTTP, avec reprises bornées sur les erreurs transitoires."""
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client().post(
                    self.endpoint,
                    json=payload,
                    headers=self.headers(),
                    timeout=self.timeout_s,
                )
            except httpx.TransportError as e:
                last_exc = e
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.4 * (2**attempt) + random.uniform(0, 0.3))
                continue
            if resp.status_code == 429:
                # l'API donne le délai à respecter : le suivre, borné
                delay = _retry_after(resp)
                if attempt < self._max_retries and delay <= self.timeout_s:
                    await asyncio.sleep(delay)
                    continue
                raise RuntimeError(
                    "Keenable HTTP 429 : trop d'appels — "
                    f"{self._scrub(_body_excerpt(resp))}"
                )
            if resp.status_code >= 500:
                last_exc = RuntimeError(
                    f"Keenable HTTP {resp.status_code}: "
                    f"{self._scrub(_body_excerpt(resp))}"
                )
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.4 * (2**attempt) + random.uniform(0, 0.3))
                continue
            if resp.status_code >= 400:
                # 400/401/402/403 : rejouer ne changerait rien — 402 est un
                # compte sans crédit, la seule chose à faire est de le dire
                raise RuntimeError(
                    f"Keenable HTTP {resp.status_code}: "
                    f"{self._scrub(_body_excerpt(resp))}"
                )
            body = _json_or_empty(resp)
            if not body:
                raise RuntimeError(
                    f"Keenable : réponse illisible — {self._scrub(_body_excerpt(resp))}"
                )
            return body
        assert last_exc is not None
        raise RuntimeError(
            f"Keenable : pas de réponse en {self.timeout_s:g} s "
            f"({type(last_exc).__name__})"
        ) from last_exc

    def _scrub(self, text: str) -> str:
        """Retire la clé d'un message d'erreur avant de le faire remonter."""
        message = (text or "").strip()
        if self.api_key:
            message = message.replace(self.api_key, "<clé masquée>")
        return message

    # ------------------------------------------------------------------ parsing
    def parse_hits(self, payload: dict, query: str) -> tuple[list[SearchHit], int]:
        """Résultats normalisés, et nombre d'entrées écartées.

        ``snippet`` est le texte de la page ; ``description`` est déprécié et
        toujours vide, il n'est donc pas lu. L'ordre de l'API est conservé, le
        RRF de l'orchestrateur reclasse ensuite l'ensemble des fournisseurs.
        """
        if not isinstance(payload, dict):
            return [], 0
        items = payload.get("results")
        if not isinstance(items, list):
            return [], 0
        hits: list[SearchHit] = []
        seen: set[str] = set()
        dropped = 0
        for item in items:
            if not isinstance(item, dict):
                dropped += 1
                continue
            url = normalize_url(str(item.get("url") or ""))
            if not url or not is_usable_url(url) or url in seen:
                dropped += 1
                continue
            seen.add(url)
            title = (item.get("title") or "").strip() or url
            hits.append(
                SearchHit(
                    title=title,
                    url=url,
                    snippet=_clip(item.get("snippet") or item.get("description") or ""),
                    engine="keenable",
                    published=_date_of(item.get("published_at")),
                    query=query,
                )
            )
        return hits, dropped

    # ------------------------------------------------------------------ appel
    async def search(
        self,
        query: str,
        *,
        max_results: int = 10,
        lang: list[str] | None = None,
        freshness: str | None = None,
        engines: list[str] | None = None,
        categories: list[str] | None = None,
        safesearch: str | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        category: str | None = None,
        use_cache: bool = True,
        cache_ttl_s: int | None = None,
    ) -> list[SearchHit]:
        """Recherche ``query``. Aucun rationnement local.

        ``lang``, ``engines``, ``categories``, ``safesearch``, ``category`` et
        ``freshness`` sont acceptés pour tenir le contrat commun : l'index ne
        prend ni pays ni langue, et la fraîcheur passe par la date de
        publication (``published_after``).
        """
        payload = self.build_payload(
            query,
            max_results=max_results,
            freshness=freshness,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
        )
        cache = self._cache or _get_cache(self._cache_ttl_s)
        cache_key = {"payload": payload}
        if use_cache:
            cached = cache.get("search", cache_key)
            if cached is not None:
                return [SearchHit(**d) for d in cached]

        body = await self._fetch(payload)
        hits, dropped = self.parse_hits(body, query)
        if dropped:
            logger.info(
                "Keenable : %d résultat(s) écarté(s) (URL inutilisable) sur %s",
                dropped,
                query,
            )
        hits = hits[: max(1, int(max_results))]

        if use_cache:
            cache.set(
                "search",
                cache_key,
                [
                    {
                        "title": h.title,
                        "url": h.url,
                        "snippet": h.snippet,
                        "engine": h.engine,
                        "published": h.published,
                        "query": h.query,
                    }
                    for h in hits
                ],
                ttl_s=NEGATIVE_CACHE_TTL_S if not hits else cache_ttl_s,
            )
        return hits


def _date_of(value) -> Optional[str]:
    """``published_at`` (ISO 8601) → ``AAAA-MM-JJ``."""
    stamp = str(value or "").strip()
    if not stamp:
        return None
    return stamp[:10] or None


def _retry_after(resp: httpx.Response) -> float:
    """Délai ``Retry-After`` d'une réponse 429 (borné à 5 s, sinon 1 s)."""
    raw = (resp.headers.get("Retry-After") or "").strip()
    try:
        return max(0.0, min(5.0, float(raw)))
    except ValueError:
        return 1.0


def _json_or_empty(resp: httpx.Response) -> dict:
    try:
        body = resp.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _body_excerpt(resp: httpx.Response) -> str:
    try:
        return (resp.text or "").strip()[:200] or "no detail"
    except Exception:  # pragma: no cover - corps illisible
        return "no detail"
