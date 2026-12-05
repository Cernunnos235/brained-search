"""API de recherche ReefAPI : un SERP (Bing ou Brave) en complément de SearXNG.

API : ``POST https://api.reefapi.com/<moteur>/v1/search`` avec l'en-tête
``x-api-key`` et un corps JSON (https://reefapi.com/docs). Toutes les réponses
partagent la même enveloppe ``{ok, data, meta, error}`` : ``ok`` vaut ``false``
avec un ``error.code`` stable (``AUTH_FAILED``, ``QUOTA_EXCEEDED``,
``RATE_LIMITED``, ``NOT_FOUND``…) — la clé n'est jamais écrite dans les
journaux.

Trois points, les mêmes que pour Bright Data, qui expliquent la forme du
module :

- **la requête est un SERP daté et localisé** : la langue de l'ensemble part
  dans ``hl`` (Bing) et le pays dans ``gl`` (Bing) ou ``country`` (Brave),
  déduit de la région de la langue ou de ``BRAINED_REEFAPI_COUNTRY`` ;
  ``freshness`` reprend la fraîcheur de l'ensemble ;
- **elle consomme le quota du compte** (1 crédit par recherche Bing, 2 par
  Brave) : aucun compteur local ne la rationne, le fournisseur est sollicité
  dès qu'il est configuré.
"""

from __future__ import annotations

import asyncio
import logging
import random
import weakref
from typing import Optional

import httpx

from ..cache import TTLCache
from ..config import DEFAULT_REEFAPI_URL, _env_int
from .base import (
    SearchHit,
    SearchProvider,
    country_of,
    is_usable_url,
    normalize_url,
    primary_language,
)

logger = logging.getLogger(__name__)

#: Bornes de ``count`` de l'API Bing (``bing/v1/search``) : au-delà elle
#: répond 400. L'API Brave pagine (``page``, ~20 résultats) et n'a pas de
#: ``count`` : le nombre de résultats y est borné au parsing.
MIN_COUNT, MAX_COUNT = 1, 50

#: Fraîcheurs admises par les deux API (Bing s'arrête au mois).
FRESHNESS_VALUES = {"day", "week", "month"}
BRAVE_FRESHNESS_VALUES = FRESHNESS_VALUES | {"year"}

#: SafeSearch de l'application (codes SearXNG) → niveau ReefAPI.
SAFE_VALUES = {"0": "off", "1": "moderate", "2": "strict"}

#: ``error.code`` qui méritent une reprise (les autres ne changeront pas).
RETRYABLE_CODES = frozenset(
    {"RATE_LIMITED", "TARGET_BLOCKED", "UPSTREAM_TIMEOUT", "INTERNAL"}
)

#: Extrait transmis à sel_LLM : la description d'un SERP suffit pour présélectionner.
MAX_SNIPPET_CHARS = 1000

#: TTL du cache négatif (SERP sans résultat organique).
NEGATIVE_CACHE_TTL_S = 300

_caches: dict[int, TTLCache] = {}


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_reefapi")
        _caches[ttl] = cache
    return cache


def _clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class ReefApiProvider(SearchProvider):
    """Interroge une API de recherche ReefAPI et normalise ses résultats.

    - un client HTTP par boucle d'événements, réutilisé entre requêtes ;
    - cache TTL par corps de requête (moteur, langue, pays, fraîcheur, nombre).
    """

    name = "reefapi"

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_REEFAPI_URL,
        timeout_s: float = 8.0,
        max_retries: int = 1,
        engine: str = "bing",
        country: str = "",
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_REEFAPI_URL).strip().rstrip("/")
        self.timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self.engine = (engine or "bing").strip().lower()
        self.country = (country or "").strip()
        self._cache = cache
        self._cache_ttl_s = cache_ttl_s
        self._clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = (
            weakref.WeakKeyDictionary()
        )

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=self.timeout_s)
            self._clients[loop] = client
        return client

    # ---------------------------------------------------------------- requête
    @property
    def endpoint(self) -> str:
        """``https://api.reefapi.com/<moteur>/v1/search``."""
        return f"{self.base_url}/{self.engine}/v1/search"

    def build_payload(
        self,
        query: str,
        *,
        lang: Optional[str] = None,
        freshness: Optional[str] = None,
        safesearch: Optional[str] = None,
        max_results: int = 10,
    ) -> dict:
        """Corps JSON de la recherche, limité aux paramètres de ce moteur.

        L'API refuse un paramètre inconnu (``INVALID_PARAM``) : ``count`` n'est
        donc envoyé qu'à Bing, et ``country`` à Brave — les deux API ne
        partagent que ``q``, ``freshness`` et le filtre adulte.
        """
        language = primary_language(lang)
        country = country_of(lang, self.country)
        safe = SAFE_VALUES.get(str(safesearch or "").strip())
        window = str(freshness or "").strip().lower()
        payload: dict = {"q": query.strip()}

        if self.engine == "brave":
            if country:
                payload["country"] = country
            if window in BRAVE_FRESHNESS_VALUES:
                payload["freshness"] = window
            if safe:
                payload["safesearch"] = safe
            return payload

        # bing (défaut) et les moteurs au contrat Bing
        payload["count"] = max(MIN_COUNT, min(MAX_COUNT, int(max_results or 10)))
        if language:
            payload["hl"] = language
        if country:
            payload["gl"] = country
        if window in FRESHNESS_VALUES:
            payload["freshness"] = window
        if safe:
            payload["safe"] = safe
        return payload

    async def _fetch(self, payload: dict) -> dict:
        """Un appel HTTP, avec reprises bornées sur les erreurs transitoires.

        Rend l'enveloppe complète ; une réponse ``NOT_FOUND`` (aucune
        correspondance chez le moteur) rend ``{}`` : ce n'est pas une panne.
        """
        if not self.api_key:
            raise RuntimeError(
                "ReefAPI key missing (BRAINED_REEFAPI_API_KEY or the ReefAPI "
                "field of the unified search tab)"
            )
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client().post(
                    self.endpoint, json=payload, headers=headers, timeout=self.timeout_s
                )
            except httpx.TransportError as e:
                last_exc = e
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.4 * (2 ** attempt) + random.uniform(0, 0.3))
                continue

            body = _json_or_empty(resp)
            code = _error_code(body)
            if resp.status_code == 404 or code == "NOT_FOUND":
                return {}
            retryable = (
                resp.status_code == 429
                or resp.status_code >= 500
                or code in RETRYABLE_CODES
            )
            if retryable and attempt < self._max_retries:
                await asyncio.sleep(0.4 * (2 ** attempt) + random.uniform(0, 0.3))
                continue
            if retryable or resp.status_code >= 400 or body.get("ok") is False:
                raise RuntimeError(
                    f"ReefAPI {code or resp.status_code}: {_error_message(body, resp)}"
                )
            return body
        assert last_exc is not None
        raise last_exc

    # ------------------------------------------------------------------ appel
    @staticmethod
    def parse_hits(payload: dict, query: str) -> list[SearchHit]:
        """Résultats organiques de l'enveloppe, normalisés et dédupliqués.

        Bing les rend dans ``data.results``, Brave dans
        ``data.organic_results`` ; les deux portent ``title``, ``url``,
        ``snippet`` et ``date``. ``position`` est l'ordre rendu : il est
        conservé tel quel.
        """
        if not isinstance(payload, dict):
            return []
        data = payload.get("data")
        if not isinstance(data, dict):
            return []
        items = data.get("results") or data.get("organic_results") or []
        if not isinstance(items, list):
            return []
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            norm = normalize_url(str(item.get("url") or item.get("link") or ""))
            if not norm or norm in seen or not is_usable_url(norm):
                continue
            seen.add(norm)
            hits.append(
                SearchHit(
                    title=(item.get("title") or "").strip() or norm,
                    url=norm,
                    snippet=_clip(item.get("snippet") or item.get("description") or ""),
                    engine="reefapi",
                    published=item.get("date") or item.get("published") or None,
                    query=query,
                )
            )
        return hits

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
        """Recherche ``query``. Pas de rationnement local de l'appel.

        ``engines`` et ``categories`` (vocabulaire SearXNG) ne s'appliquent
        pas. Les filtres de domaine passent par des opérateurs de requête
        (``site:`` / ``-site:``), comme pour le SERP de Bright Data.
        """
        text = query.strip()
        for domain in include_domains or []:
            if str(domain).strip():
                text += f" site:{str(domain).strip()}"
        for domain in exclude_domains or []:
            if str(domain).strip():
                text += f" -site:{str(domain).strip()}"
        payload = self.build_payload(
            text,
            lang=(lang or [None])[0],
            freshness=freshness,
            safesearch=safesearch,
            max_results=max_results,
        )
        cache = self._cache or _get_cache(self._cache_ttl_s)
        cache_key = {"engine": self.engine, "payload": payload}
        if use_cache:
            cached = cache.get("search", cache_key)
            if cached is not None:
                return [SearchHit(**d) for d in cached]

        body = await self._fetch(payload)
        hits = self.parse_hits(body, query)[: max(1, int(max_results))]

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
                ttl_s=NEGATIVE_CACHE_TTL_S if not hits else None,
            )
        return hits


def _json_or_empty(resp: httpx.Response) -> dict:
    try:
        body = resp.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _error_code(body: dict) -> str:
    error = body.get("error")
    if isinstance(error, dict):
        return str(error.get("code") or "").upper()
    return ""


def _error_message(body: dict, resp: httpx.Response) -> str:
    """Message de l'API, sans la clé (``error.message``, sinon le corps brut)."""
    error = body.get("error")
    if isinstance(error, dict):
        message = str(error.get("message") or "").strip()
        if message:
            return message[:200]
        return str(error.get("code") or "no detail")
    if isinstance(error, str) and error.strip():
        return error.strip()[:200]
    return (resp.text or "").strip()[:200] or "no detail"
