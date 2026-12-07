"""Socle commun des fournisseurs servis par une **API** bibliographique.

OpenAlex et Semantic Scholar portaient chacun sa copie de la mécanique d'appel :
client HTTP par boucle d'événements, cache TTL borné par la fraîcheur, reprises
bornées sur les erreurs transitoires, cache négatif. Les API ajoutées ensuite
(HAL, arXiv, Crossref, DBLP) n'ont rien de plus à dire que leur URL, leurs
paramètres et la normalisation de leur réponse : cette mécanique est donc
écrite **une fois** ici, et un fournisseur ne décrit plus que ce qui lui est
propre.

Ce que le socle garantit, et que chaque fournisseur hérite :

- un client HTTP par boucle d'événements, réutilisé entre les requêtes ;
- les erreurs **transitoires** (délai réseau, 429, 5xx) sont rejouées avec un
  backoff exponentiel et un jitter ; une erreur de **requête** (400, 404) ou
  d'**authentification** (401, 403) ne l'est pas — rejouer la même requête ne
  changerait rien et coûterait le budget de l'étape ;
- un cache TTL par (requête, portée), **borné par la fraîcheur demandée**, et un
  cache négatif court pour une requête sans résultat : une API bibliographique
  interrogée trois fois avec les mêmes mots ne part pas trois fois sur le
  réseau, une requête muette ne se rejoue pas à chaque appel ;
- ``keys`` commençant par ``_`` ne sont **pas** envoyées à l'API : elles portent
  la partie « chemin » de l'URL (le DOI d'Unpaywall), pas un paramètre.
"""

from __future__ import annotations

import asyncio
import html
import random
import re
import weakref
from typing import Optional

import httpx

from ..cache import TTLCache
from ..config import _env_int
from .base import SearchHit, SearchProvider, freshness_cache_ttl

#: TTL du cache négatif : une requête sans résultat est rejouée au bout de
#: quelques minutes au lieu de repartir à chaque appel.
NEGATIVE_CACHE_TTL_S = 300

#: Extrait transmis à sel_LLM. Un résumé scientifique complet fait 1 500-2 500
#: caractères, inutile dans un prompt de présélection (la page est scrapée de
#: toute façon).
MAX_SNIPPET_CHARS = 1000

_caches: dict[tuple[str, int], TTLCache] = {}


def _get_cache(prefix: str, ttl_s: Optional[int] = None) -> TTLCache:
    """Cache d'un fournisseur, un par (préfixe, TTL)."""
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    key = (prefix, ttl)
    cache = _caches.get(key)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix=prefix)
        _caches[key] = cache
    return cache


def clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    """Extrait sur une ligne, borné (les API rendent des résumés multi-lignes)."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


#: Balises qui séparent des blocs : elles deviennent une espace, sinon deux
#: paragraphes se collent (« …RRF.Then rerank… »).
_BLOCK_MARKUP = re.compile(
    r"</?(?:p|br|div|li|ul|ol|pre|blockquote|table|tr|td|h[1-6])\b[^>]*>",
    re.IGNORECASE,
)

#: Toute autre balise : elle disparaît sans laisser d'espace (« <code>RRF</code>
#: . » ne doit pas devenir « RRF . »).
_INLINE_MARKUP = re.compile(r"<[^>]+>")


def html_to_text(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    """Corps HTML d'une réponse (question, commentaire) → extrait d'une ligne.

    Les entités sont décodées **avant** le retrait des balises : sinon un
    ``&lt;b&gt;`` échappé deviendrait une balise après coup et resterait dans le
    texte envoyé à sel_LLM.
    """
    decoded = html.unescape(str(text or ""))
    spaced = _BLOCK_MARKUP.sub(" ", decoded)
    return clip(_INLINE_MARKUP.sub("", spaced), limit)


def error_detail(resp: httpx.Response) -> str:
    """Message d'erreur de l'API (``message`` puis ``error``), sans la clé."""
    try:
        body = resp.json()
    except Exception:
        return (resp.text or "").strip()[:200] or "no detail"
    if isinstance(body, dict):
        return str(body.get("message") or body.get("error") or "no detail")[:300]
    return str(body)[:200]


def hit_dicts(hits: list[SearchHit]) -> list[dict]:
    """Forme sérialisable d'un hit, pour le cache (mêmes clés que ``SearchHit``)."""
    return [
        {
            "title": h.title,
            "url": h.url,
            "snippet": h.snippet,
            "engine": h.engine,
            "published": h.published,
            "query": h.query,
        }
        for h in hits
    ]


class ApiProvider(SearchProvider):
    """Fournisseur servi par une API JSON (ou Atom), avec cache et reprises.

    Un sous-type décrit : son URL (``default_url``), ses paramètres
    (:meth:`build_params`) et la normalisation de sa réponse
    (:meth:`parse_hits`) — éventuellement son décodeur (:meth:`decode`) quand
    l'API ne rend pas du JSON. Tout le reste est ici.
    """

    name = "api"
    #: URL par défaut (remplacée par la configuration).
    default_url = ""
    #: Nombre de résultats demandés quand l'appelant n'en précise pas.
    default_results = 10
    #: Plafond de l'API (au-delà, elle répond 400 ou tronque).
    max_results_cap = 100
    #: Préfixe du cache (une entrée par fournisseur).
    cache_prefix = "brained_api"

    def __init__(
        self,
        base_url: str = "",
        timeout_s: float = 10.0,
        max_retries: int = 1,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
    ):
        self.base_url = (base_url or self.default_url).strip()
        self.timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._cache = cache
        self._cache_ttl_s = cache_ttl_s
        self._clients: (
            "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]"
        ) = weakref.WeakKeyDictionary()

    # --- ce qu'un fournisseur doit décrire ---------------------------------
    def build_params(
        self,
        query: str,
        *,
        max_results: int,
        freshness: Optional[str],
        language: Optional[str],
    ) -> dict:
        """Paramètres de la requête, conformes au contrat de l'API."""
        raise NotImplementedError

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        """Résultats d'une réponse, normalisés et dédupliqués."""
        raise NotImplementedError

    def endpoint(self, params: dict) -> str:
        """URL de l'appel : l'URL de base, sauf API à identifiant dans le chemin."""
        return self.base_url

    def headers(self) -> dict:
        return {"Accept": "application/json"}

    def decode(self, resp: httpx.Response):
        """Corps décodé (JSON par défaut ; Atom/XML pour arXiv)."""
        return resp.json() if resp.content else {}

    # --- mécanique commune --------------------------------------------------
    def results_count(self, max_results: Optional[int] = None) -> int:
        """Nombre de résultats demandés, ramené dans 1–``max_results_cap``."""
        count = int(max_results) if max_results else self.default_results
        return max(1, min(self.max_results_cap, count))

    def query_params(self, params: dict) -> dict:
        """Paramètres réellement envoyés (les clés ``_`` portent le chemin)."""
        return {k: v for k, v in params.items() if not str(k).startswith("_")}

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=self.timeout_s)
            self._clients[loop] = client
        return client

    def _cache_ttl(self, freshness: Optional[str], override: Optional[int]) -> int:
        default = int(
            override
            if override
            else (self._cache_ttl_s or _env_int("SEARCH_CACHE_TTL_S", 86400))
        )
        window = freshness_cache_ttl(freshness)
        return min(default, window) if window else default

    async def _fetch(self, params: dict):
        """Un appel HTTP, avec tentatives bornées sur les erreurs transitoires."""
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client().get(
                    self.endpoint(params),
                    params=self.query_params(params),
                    headers=self.headers(),
                    timeout=self.timeout_s,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                if resp.status_code >= 400:
                    # 400/401/403/404 : rejouer la même requête ne changerait rien
                    raise RuntimeError(
                        f"{self.name} HTTP {resp.status_code}: {error_detail(resp)}"
                    )
                return self.decode(resp)
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.5 * (2**attempt) + random.uniform(0, 0.3))
        assert last_exc is not None
        raise last_exc

    async def search(
        self,
        query: str,
        *,
        max_results: Optional[int] = None,
        lang: list[str] | None = None,
        freshness: str | None = None,
        engines: list[str] | None = None,
        categories: list[str] | None = None,
        safesearch: str | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        use_cache: bool = True,
        cache_ttl_s: int | None = None,
        strict_engines: bool = False,
    ) -> list[SearchHit]:
        """Recherche ``query``.

        ``engines``, ``categories``, ``safesearch`` et les domaines n'ont pas
        d'équivalent dans ces API : ils sont ignorés (SearXNG reste seul à les
        piloter) et ne sont acceptés que pour respecter le contrat commun.
        ``lang`` devient le filtre de langue de l'API quand elle en a un.
        """
        count = self.results_count(max_results)
        params = self.build_params(
            query,
            max_results=count,
            freshness=freshness,
            language=(lang[0] if lang else None),
        )
        cache = self._cache or _get_cache(self.cache_prefix, self._cache_ttl_s)
        if use_cache:
            cached = cache.get("search", params)
            if cached is not None:
                return [SearchHit(**d) for d in cached]
        payload = await self._fetch(params)
        hits = self.parse_hits(payload, query)[:count]
        if use_cache:
            ttl = self._cache_ttl(freshness, cache_ttl_s)
            cache.set(
                "search",
                params,
                hit_dicts(hits),
                ttl_s=ttl if hits else min(ttl, NEGATIVE_CACHE_TTL_S),
            )
        return hits
