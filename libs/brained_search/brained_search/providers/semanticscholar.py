"""Semantic Scholar (``api.semanticscholar.org``) : l'index scientifique, souvent 429.

L'API Graph publique rend les métadonnées d'un article (titre, résumé, DOI,
date de publication, lieu) à partir d'une requête plein texte. Elle est
**gratuite**, avec une clé **facultative** (https://www.semanticscholar.org/product/api)
qui relève la limite et l'isole des autres utilisateurs.

Ce que la mesure impose, et que le module prend en compte :

- **la file non authentifiée est saturée** : trois appels d'affilée depuis ce
  poste (2026-12-05) répondent tous `429 Too Many Requests`, avec un message qui
  renvoie vers le formulaire de clé. Un `429` n'est donc pas une panne rare mais
  l'état normal tant qu'aucune clé n'est réglée ;
- **une fois averti, on n'insiste pas** : le premier `429` met le fournisseur en
  **cooldown** (``SEMANTIC_SCHOLAR_COOLDOWN_S``, 15 min). Pendant ce temps, un
  appel ne part plus du tout — il lève ``SemanticScholarThrottled``
  immédiatement, et l'orchestrateur passe au relais SearXNG sans attendre un
  délai réseau. Sans ce garde-fou, chaque recherche scientifique paierait un
  aller-retour perdu, à chaque ensemble de mots-clés ;
- le plafond officiel est **1 requête par seconde** ; trois ensembles de
  mots-clés partent en parallèle, donc même avec une clé un `429` peut arriver.
  La reprise avec backoff le traite, la mise en cache l'évite.

Le nom ``semantic scholar`` est le même que celui du moteur SearXNG des listes
de sources : depuis 4.md §4.36, l'API **remplace** ce moteur (il n'est plus
demandé à l'instance) et le moteur la **relaie** quand elle échoue ou ne rend
rien — ce qui, sans clé, est le cas ordinaire.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
import weakref
from typing import Optional

import httpx

from ..cache import TTLCache
from ..config import DEFAULT_SEMANTIC_SCHOLAR_URL, _env_int
from .base import (
    SearchHit,
    SearchProvider,
    freshness_cache_ttl,
    freshness_since,
    is_usable_url,
    normalize_url,
)

logger = logging.getLogger(__name__)


#: Champs demandés à l'API (``fields``). Le résumé et les identifiants externes
#: sont ce qui distingue l'API du moteur : le résumé alimente la présélection,
#: l'identifiant externe donne une URL citable.
SELECT_FIELDS = (
    "title",
    "abstract",
    "url",
    "year",
    "publicationDate",
    "externalIds",
    "venue",
)

#: ``limit`` de l'API : 100 au maximum (défaut 10).
MAX_LIMIT = 100
DEFAULT_LIMIT = 10

#: Extrait transmis à sel_LLM, comme pour les autres fournisseurs.
MAX_SNIPPET_CHARS = 1000

#: TTL du cache négatif : une requête sans résultat est rejouée au bout de
#: quelques minutes au lieu de repartir à chaque appel.
NEGATIVE_CACHE_TTL_S = 300

#: Durée du cooldown après un ``429`` : la file non authentifiée ne se libère
#: pas en quelques secondes, et insister ne rend service à personne.
DEFAULT_COOLDOWN_S = 900

_caches: dict[int, TTLCache] = {}

#: Fin de cooldown par « profil de clé » (``""`` = sans clé). Au module, donc
#: partagé par tous les orchestrateurs : une clé saturée l'est pour l'instance.
_throttled_until: dict[str, float] = {}


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_semanticscholar")
        _caches[ttl] = cache
    return cache


class SemanticScholarThrottled(RuntimeError):
    """L'API a répondu 429 (file saturée ou quota de la clé atteint).

    Type propre pour que l'appelant distingue « pas de réponse » (relais
    légitime) de « pas la peine d'insister » (relais immédiat).
    """


def cooldown_active(api_key: str = "") -> bool:
    """Vrai quand le fournisseur est en cooldown après un ``429``."""
    return time.monotonic() < _throttled_until.get(api_key or "", 0.0)


def cooldown_remaining(api_key: str = "") -> float:
    """Secondes restantes de cooldown (0 si aucun)."""
    return max(0.0, _throttled_until.get(api_key or "", 0.0) - time.monotonic())


def start_cooldown(api_key: str = "", seconds: Optional[float] = None) -> None:
    """Met le fournisseur en cooldown (après un ``429``)."""
    span = float(seconds) if seconds is not None else float(DEFAULT_COOLDOWN_S)
    _throttled_until[api_key or ""] = time.monotonic() + span


def reset_cooldown(api_key: str = "") -> None:
    """Lève le cooldown (tests, changement de clé)."""
    _throttled_until.pop(api_key or "", None)


def _clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _paper_url(paper: dict) -> str:
    """URL citable d'un article : DOI, puis page Semantic Scholar.

    Le DOI est l'identifiant de l'éditeur et redirige vers la page officielle ;
    la page ``semanticscholar.org`` est le dernier recours — elle porte toujours
    le résumé et ne dépend pas d'un éditeur qui aurait retiré l'article.
    """
    doi = str((paper.get("externalIds") or {}).get("DOI") or "").strip()
    candidates = [f"https://doi.org/{doi}" if doi else "", paper.get("url")]
    for candidate in candidates:
        url = normalize_url(str(candidate or ""))
        if url and is_usable_url(url):
            return url
    return ""


def parse_hits(payload: dict, query: str) -> list[SearchHit]:
    """Résultats d'une réponse ``/paper/search``, normalisés et dédupliqués."""
    papers = payload.get("data") or []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        url = _paper_url(paper)
        if not url or url in seen:
            continue
        seen.add(url)
        title = str(paper.get("title") or "").strip()
        published = paper.get("publicationDate") or None
        if not published and paper.get("year"):
            published = str(paper.get("year"))
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=_clip(str(paper.get("abstract") or "")) or title,
                engine="semantic scholar",
                published=published,
                query=query,
            )
        )
    return hits


class SemanticScholarProvider(SearchProvider):
    """Interroge l'API Graph de Semantic Scholar.

    - clé **facultative** (``x-api-key``), jamais écrite dans les journaux ;
    - ``max_retries`` tentatives supplémentaires sur les erreurs transitoires
      (délai réseau, 429, 5xx) ; une erreur de requête (400) ou
      d'authentification (401/403) n'est pas rejouée ;
    - **cooldown partagé** après un ``429`` : plus aucun appel ne part, l'appel
      lève ``SemanticScholarThrottled`` sans réseau (voir le module) ;
    - un client HTTP par boucle d'événements, cache TTL par (requête, portée).
    """

    name = "semantic scholar"

    def __init__(
        self,
        api_key: str = "",
        base_url: str = DEFAULT_SEMANTIC_SCHOLAR_URL,
        timeout_s: float = 10.0,
        max_retries: int = 1,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
        cooldown_s: Optional[float] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_SEMANTIC_SCHOLAR_URL).strip()
        self.timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._cache = cache
        self._cache_ttl_s = cache_ttl_s
        self._cooldown_s = (
            float(cooldown_s) if cooldown_s is not None else float(DEFAULT_COOLDOWN_S)
        )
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

    def _cache_ttl(self, freshness: Optional[str], override: Optional[int]) -> int:
        default = int(
            override
            if override
            else (self._cache_ttl_s or _env_int("SEARCH_CACHE_TTL_S", 86400))
        )
        window = freshness_cache_ttl(freshness)
        return min(default, window) if window else default

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_LIMIT,
        freshness: Optional[str] = None,
    ) -> dict:
        """Paramètres de la requête, conformes au contrat de l'API.

        ``limit`` est ramené dans 1–100 ; ``publicationDateOrYear`` n'est envoyé
        que si une fraîcheur est demandée (``AAAA-MM-JJ:`` = intervalle ouvert
        jusqu'à aujourd'hui).
        """
        limit = int(max_results) if max_results else DEFAULT_LIMIT
        params: dict = {
            "query": query,
            "limit": min(MAX_LIMIT, max(1, limit)),
            "fields": ",".join(SELECT_FIELDS),
        }
        since = freshness_since(freshness)
        if since:
            params["publicationDateOrYear"] = f"{since}:"
        return params

    def _headers(self) -> dict:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    async def _fetch(self, params: dict) -> dict:
        """Un appel HTTP, avec tentatives bornées sur les erreurs transitoires."""
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client().get(
                    self.base_url,
                    params=params,
                    headers=self._headers(),
                    timeout=self.timeout_s,
                )
                if resp.status_code == 429:
                    # file saturée (ou quota de la clé) : rejouer tout de suite
                    # ne sert à rien, mais une reprise avec backoff peut passer
                    raise SemanticScholarThrottled(
                        "Semantic Scholar 429: "
                        + _error_detail(resp)
                        + " (clé facultative : SEMANTIC_SCHOLAR_API_KEY)"
                    )
                if resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                if resp.status_code >= 400:
                    # 400/401/403 : rejouer la même requête ne changerait rien
                    raise RuntimeError(
                        f"Semantic Scholar HTTP {resp.status_code}: "
                        f"{_error_detail(resp)}"
                    )
                return resp.json() if resp.content else {}
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                last_exc = e
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.6 * (2**attempt) + random.uniform(0, 0.3))
            except SemanticScholarThrottled as e:
                last_exc = e
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(1.0 * (2**attempt) + random.uniform(0, 0.5))
        assert last_exc is not None
        raise last_exc

    async def search(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_LIMIT,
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

        ``lang``, ``engines``, ``categories``, ``safesearch`` et les domaines
        n'ont pas d'équivalent dans l'API : ils sont ignorés (l'index est
        anglophone — c'est le routage de ``routing.py`` qui décide de
        l'interroger ou non) et ne sont acceptés que pour respecter le contrat
        commun.
        """
        params = self.build_params(query, max_results=max_results, freshness=freshness)
        cache = self._cache or _get_cache(self._cache_ttl_s)
        if use_cache:
            cached = cache.get("search", params)
            if cached is not None:
                return [SearchHit(**d) for d in cached]
        if cooldown_active(self.api_key):
            # inutile de payer un aller-retour : l'appelant passera au relais
            raise SemanticScholarThrottled(
                "Semantic Scholar 429 : cooldown encore actif "
                f"({cooldown_remaining(self.api_key):.0f} s)"
            )
        try:
            data = await self._fetch(params)
        except SemanticScholarThrottled:
            start_cooldown(self.api_key, self._cooldown_s)
            logger.warning(
                "Semantic Scholar limité (429) : cooldown de %.0f s, relais SearXNG",
                self._cooldown_s,
            )
            raise
        except RuntimeError as exc:
            # un filtre refusé par l'API (400) ne doit pas rendre l'index muet :
            # la même requête repart sans lui, une seule fois
            if "publicationDateOrYear" in params and "400" in str(exc):
                retry = dict(params)
                retry.pop("publicationDateOrYear", None)
                data = await self._fetch(retry)
            else:
                raise
        hits = parse_hits(data, query)
        if use_cache:
            ttl = self._cache_ttl(freshness, cache_ttl_s)
            cache.set(
                "search",
                params,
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
    """Message d'erreur de l'API (``message`` puis ``error``), sans la clé."""
    try:
        body = resp.json()
    except Exception:
        return (resp.text or "").strip()[:200] or "no detail"
    if isinstance(body, dict):
        return str(body.get("message") or body.get("error") or "no detail")[:300]
    return str(body)[:200]
