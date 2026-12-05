"""LangSearch comme second fournisseur de recherche Web, en parallèle de SearXNG.

API : ``POST https://api.langsearch.com/v1/web-search`` avec
``Authorization: Bearer <clé>``. La clé se crée sur
https://langsearch.com/dashboard ; elle n'est jamais écrite dans les journaux.

Les résultats sont normalisés comme ceux de SearXNG (:class:`SearchHit`,
``engine="langsearch"``) : l'orchestrateur interroge les deux fournisseurs en
parallèle, ajoute les résultats de LangSearch à ceux de SearXNG, puis envoie
l'ensemble à sel_LLM en **un seul** appel de présélection.
"""

from __future__ import annotations

import asyncio
import logging
import random
import weakref
from typing import Optional

import httpx

from ..cache import TTLCache
from ..config import DEFAULT_LANGSEARCH_URL, _env_int
from .base import SearchHit, SearchProvider, is_usable_url, normalize_url

logger = logging.getLogger(__name__)


# Préréglages de fraîcheur acceptés par l'API.
FRESHNESS_PRESETS = ("noLimit", "oneDay", "oneWeek", "oneMonth", "oneYear")
# Traduction de la fraîcheur de la requête (SearXNG) vers les préréglages.
_FRESHNESS_MAP = {
    "day": "oneDay",
    "week": "oneWeek",
    "month": "oneMonth",
    "year": "oneYear",
}

DEFAULT_COUNT = 10
# L'API rejette (400) un ``count`` supérieur à 50 : la borne est appliquée ici.
MAX_COUNT = 50

# Extrait transmis à sel_LLM : le mode texte peut rendre des milliers de
# caractères par résultat, inutile dans un prompt de présélection (la page est
# scrapée de toute façon).
MAX_SNIPPET_CHARS = 1000

# TTL du cache négatif : une requête sans résultat est rejouée au bout de
# quelques minutes au lieu de repartir à chaque appel.
NEGATIVE_CACHE_TTL_S = 300

# TTL du cache borné par la fraîcheur demandée (mêmes fenêtres que SearXNG).
_FRESHNESS_TTL_S = {
    "oneDay": 900,
    "oneWeek": 3600,
    "oneMonth": 3 * 3600,
    "oneYear": 6 * 3600,
}

_caches: dict[int, TTLCache] = {}


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_langsearch")
        _caches[ttl] = cache
    return cache


def freshness_param(value: Optional[str]) -> Optional[str]:
    """Fraîcheur au format de l'API, depuis un préréglage ou la fraîcheur de la
    requête (``day``, ``week``, ``month``, ``year``). ``None`` = pas de filtre."""
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text in FRESHNESS_PRESETS:
        return None if text == "noLimit" else text
    return _FRESHNESS_MAP.get(text)


def _clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class LangSearchProvider(SearchProvider):
    """Interroge l'API LangSearch et renvoie des résultats normalisés.

    - ``max_retries`` tentatives supplémentaires sur les erreurs transitoires
      (délai réseau, 429, 5xx) avec backoff exponentiel + jitter ; une erreur
      de requête (400) ou d'authentification (401/403) n'est pas rejouée ;
    - un client HTTP par boucle d'événements, réutilisé entre requêtes ;
    - cache TTL par (requête, portée), comme SearXNG.
    """

    name = "langsearch"

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_LANGSEARCH_URL,
        timeout_s: float = 10.0,
        max_retries: int = 1,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
        text_max_chars: int = 0,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_LANGSEARCH_URL).strip()
        self.timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._cache = cache
        self._cache_ttl_s = cache_ttl_s
        # 0 = extraits (snippet) ; > 0 = texte des pages (contents.text)
        self._text_max_chars = max(0, int(text_max_chars))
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

    def _cache_ttl(self, freshness: Optional[str], override: Optional[int]) -> int:
        default = int(
            override if override else (self._cache_ttl_s or _env_int("SEARCH_CACHE_TTL_S", 86400))
        )
        window = _FRESHNESS_TTL_S.get(freshness or "")
        return min(default, window) if window else default

    def build_payload(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_COUNT,
        freshness: Optional[str] = None,
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
    ) -> dict:
        """Corps de la requête, conforme au contrat de l'API.

        ``count`` est ramené dans 1–50 (au-delà, l'API répond 400) ;
        ``includeDomains`` / ``excludeDomains`` ne sont envoyés que non vides.
        """
        count = int(max_results) if max_results else DEFAULT_COUNT
        count = min(MAX_COUNT, max(1, count))
        # Explicit snippet mode: the application-category tool contract fixes
        # contents.text to false, independently of environment defaults.
        payload: dict = {
            "query": query,
            "count": count,
            "contents": {"text": False},
        }
        preset = freshness_param(freshness)
        if preset:
            payload["freshness"] = preset
        included = [d.strip() for d in (include_domains or []) if d and d.strip()]
        if included:
            payload["includeDomains"] = included
        excluded = [d.strip() for d in (exclude_domains or []) if d and d.strip()]
        if excluded:
            payload["excludeDomains"] = excluded
        if self._text_max_chars:
            # Legacy GUI/advanced integrations may still opt into full text.
            # MCP web tools force text_max_chars=0 for every request.
            payload["contents"] = {"text": {"maxCharacters": self._text_max_chars}}
        return payload

    async def _fetch(self, payload: dict) -> dict:
        """Un appel HTTP, avec tentatives bornées sur les erreurs transitoires."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client().post(
                    self.base_url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout_s,
                )
                if resp.status_code in (429,) or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                if resp.status_code >= 400:
                    # 400/401/403 : rejouer la même requête ne changerait rien
                    detail = _error_detail(resp)
                    raise RuntimeError(
                        f"LangSearch HTTP {resp.status_code}: {detail}"
                    )
                return resp.json() if resp.content else {}
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                last_exc = e
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.4 * (2 ** attempt) + random.uniform(0, 0.3))
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def parse_hits(payload: dict, query: str) -> list[SearchHit]:
        """Résultats d'une réponse LangSearch, normalisés et dédupliqués.

        L'enveloppe porte ``code`` : tout code non nul est une erreur, même en
        HTTP 200. ``text`` (mode texte) sert d'extrait, sinon ``snippet``.
        """
        code = payload.get("code")
        if code not in (0, 200, None):
            message = payload.get("msg") or payload.get("message") or "erreur inconnue"
            log_id = payload.get("log_id")
            raise RuntimeError(
                f"LangSearch code {code}: {message}"
                + (f" (log_id {log_id})" if log_id else "")
            )
        pages = ((payload.get("data") or {}).get("webPages") or {}).get("value") or []
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for item in pages:
            if not isinstance(item, dict):
                continue
            norm = normalize_url(str(item.get("url") or ""))
            if not norm or norm in seen or not is_usable_url(norm):
                continue
            seen.add(norm)
            hits.append(
                SearchHit(
                    title=(item.get("name") or "").strip() or norm,
                    url=norm,
                    snippet=_clip(item.get("text") or item.get("snippet") or ""),
                    engine="langsearch",
                    published=item.get("datePublished") or None,
                    query=query,
                )
            )
        return hits

    async def search(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_COUNT,
        lang: list[str] | None = None,
        freshness: str | None = None,
        engines: list[str] | None = None,
        categories: list[str] | None = None,
        safesearch: str | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        use_cache: bool = True,
        cache_ttl_s: int | None = None,
    ) -> list[SearchHit]:
        """Recherche ``query``.

        ``lang``, ``engines``, ``categories`` et ``safesearch`` n'ont pas
        d'équivalent dans l'API LangSearch : ils sont ignorés (SearXNG reste
        seul à les piloter) et ne sont acceptés que pour respecter le contrat
        commun des fournisseurs.
        """
        if not self.api_key:
            raise RuntimeError(
                "LangSearch API key missing (LANGSEARCH_API_KEY or the "
                "'LangSearch API key' field of the unified search tab)"
            )
        payload = self.build_payload(
            query,
            max_results=max_results,
            freshness=freshness,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
        )
        cache = self._cache or _get_cache(self._cache_ttl_s)
        if use_cache:
            cached = cache.get("search", payload)
            if cached is not None:
                return [SearchHit(**d) for d in cached]
        data = await self._fetch(payload)
        hits = self.parse_hits(data, query)[: payload["count"]]
        usage = data.get("usage") if isinstance(data, dict) else None
        if usage:
            logger.debug(
                "LangSearch %r : %s résultats, tokens in/out %s/%s",
                query,
                len(hits),
                usage.get("input_tokens"),
                usage.get("output_tokens"),
            )
        if use_cache:
            # cache négatif court : une réponse vide ne doit pas repartir à
            # chaque appel, mais ne doit pas non plus bloquer une demi-journée
            ttl = self._cache_ttl(payload.get("freshness"), cache_ttl_s)
            cache.set(
                "search",
                payload,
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
                ttl_s=ttl if hits else min(ttl, NEGATIVE_CACHE_TTL_S),
            )
        return hits


def _error_detail(resp: httpx.Response) -> str:
    """Message d'erreur de l'API (``msg`` ou ``message``), sans la clé."""
    try:
        body = resp.json()
    except Exception:
        return (resp.text or "").strip()[:200] or "no detail"
    if isinstance(body, dict):
        return str(body.get("msg") or body.get("message") or body.get("code") or "no detail")
    return str(body)[:200]
