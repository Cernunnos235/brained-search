"""Parallel : troisième fournisseur Web, **sans inscription, sans clé et sans quota**.

Le serveur MCP public de Parallel (``https://mcp.parallel.ai/mcp``) expose un
outil ``web_search`` qui ne demande ni compte ni clé et ne facture rien. C'est
donc un **index de plus**, du même rang que SearXNG, LangSearch et AnySearch :
l'orchestrateur l'interroge en parallèle des autres fournisseurs, ses URL
entrent dans la fusion RRF puis dans la présélection de sel_LLM, et les pages
retenues sont scrapées comme toutes les autres. Rien n'est fusionné « à part »
et aucune synthèse n'est demandée à Parallel.

Le dialogue MCP lui-même n'est pas ici : :mod:`brained_search.parallel_service`
tient le seul chemin autorisé (endpoint figé, outil ``web_search`` seul, aucune
relance sur 429) et rend des extraits normalisés
``{"url", "title", "date", "text"}``. Ce module les ramène au contrat commun des
fournisseurs (:class:`~brained_search.providers.base.SearchHit`), donc les mêmes
règles de dédoublonnage, de cache et de trace que les autres.

Trois réserves, écrites ici parce qu'elles expliquent le code :

- **une session MCP par appel** : le service ouvre, interroge et referme ; le
  cache ci-dessous évite de la payer deux fois pour la même requête. Un
  ensemble de mots-clés coûte donc une poignée de main TLS + MCP, bornée par le
  délai du fournisseur et par le budget de l'étape de recherche ;
- **aucun filtre** : ni langue, ni fraîcheur, ni domaine, ni ``safesearch`` —
  l'outil ``web_search`` ne les prend pas. ``max_results`` est le seul réglage
  transmis, et il est plafonné côté service ;
- **l'extrait est un extrait** : ``text`` sert de ``snippet`` (borné à
  :data:`MAX_SNIPPET_CHARS`), pas de passage. Le texte de la page vient du
  scraping, comme pour les autres fournisseurs.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from ..cache import TTLCache
from ..config import _env_int
from ..parallel_service import (
    PARALLEL_DEFAULT_RESULTS,
    PARALLEL_MCP_URL,
    PARALLEL_OBJECTIVE_MAX_CHARS,
    ParallelSearchError,
    normalize_queries,
    parallel_web_search,
)
from .base import SearchHit, SearchProvider, is_usable_url, normalize_url

logger = logging.getLogger(__name__)

#: Résultats demandés par requête quand l'appelant n'en donne pas.
DEFAULT_RESULTS = PARALLEL_DEFAULT_RESULTS

#: Extrait transmis à sel_LLM : l'outil rend des extraits de plusieurs centaines
#: de caractères, inutiles en entier dans un prompt de présélection (la page est
#: scrapée de toute façon).
MAX_SNIPPET_CHARS = 1200

#: TTL du cache négatif : une requête sans résultat ne repart pas à chaque
#: appel, mais ne reste pas bloquée une demi-journée.
NEGATIVE_CACHE_TTL_S = 300

#: Une instance de cache par TTL, partagée entre fournisseurs comme celle de
#: LangSearch : deux recherches identiques ne paient pas deux sessions MCP.
_caches: dict[int, TTLCache] = {}


def _short(objective: Any) -> str:
    """Objectif borné comme le fait le service (500 caractères)."""
    return str(objective or "").strip()[:PARALLEL_OBJECTIVE_MAX_CHARS]


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    """Cache TTL partagé (mémoire ou Valkey) pour les réponses de Parallel."""
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_parallel")
        _caches[ttl] = cache
    return cache


class ParallelProvider(SearchProvider):
    """Interroge le MCP public de Parallel et renvoie des résultats normalisés.

    Deux formes, un seul chemin réseau :

    - :meth:`search_many` — **un** appel ``web_search`` pour toute la recherche
      (``objective`` = le brief, ``search_queries`` = les ensembles de
      mots-clés). C'est celle que l'orchestrateur utilise : une session MCP par
      recherche, pas une par ensemble (4.md §4.43) ;
    - :meth:`search` — le contrat commun des fournisseurs, une requête à la
      fois, au cas où une vague l'appellerait directement.

    Erreurs du service (429, délai, réponse illisible) propagées telles quelles :
    l'appelant les nomme dans ``partial_errors``, et **aucune relance** n'est
    tentée sur 429. Cache TTL par appel, comme LangSearch et AnySearch.
    """

    name = "parallel"

    def __init__(
        self,
        url: str = PARALLEL_MCP_URL,
        timeout_s: float = 12.0,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
        max_results: int = 0,
    ):
        self.url = (url or PARALLEL_MCP_URL).strip()
        self.timeout_s = float(timeout_s)
        self._cache = cache
        self._cache_ttl_s = cache_ttl_s
        #: Plafond propre au fournisseur ; 0 = celui de la requête.
        self.max_results = max(0, int(max_results))

    def cache_key(self, objective: str, queries: list[str], max_results: int) -> dict:
        """Clé de cache d'un appel (ce que l'outil reçoit réellement)."""
        return {
            "url": self.url,
            "objective": objective,
            "queries": list(queries),
            "max_results": int(max_results),
        }

    async def search_many(
        self,
        objective: str,
        keyword_sets: Any,
        *,
        max_results: int = DEFAULT_RESULTS,
        timeout_s: Optional[float] = None,
        use_cache: bool = True,
    ) -> list[SearchHit]:
        """Un appel ``web_search`` pour **tous** les ensembles d'une recherche.

        ``keyword_sets`` est la forme du pipeline (une liste de listes de
        termes) : le service en fait les ``search_queries`` (3 à 6 mots chacune,
        6 au plus). ``timeout_s`` remplace le délai du fournisseur quand
        l'appelant a un budget plus court (temps restant de la recherche).
        """
        queries = normalize_queries(keyword_sets)
        if not queries:
            return []
        limit = int(self.max_results or max_results or DEFAULT_RESULTS)
        key = self.cache_key(_short(objective), queries, limit)
        cache = self._cache or _get_cache(self._cache_ttl_s)
        if use_cache:
            cached = cache.get("parallel", key)
            if cached is not None:
                return [SearchHit(**entry) for entry in cached]
        items = await parallel_web_search(
            _short(objective),
            queries,
            timeout_s=timeout_s if timeout_s is not None else self.timeout_s,
            max_results=limit,
        )
        hits = self.parse_items(items, objective)
        if use_cache:
            self._remember(cache, key, hits)
        return hits

    def _remember(self, cache: TTLCache, key: dict, hits: list[SearchHit]) -> None:
        """Écrit la réponse en cache (négatif court quand rien n'a été trouvé)."""
        ttl = int(self._cache_ttl_s or _env_int("SEARCH_CACHE_TTL_S", 86400))
        cache.set(
            "parallel",
            key,
            [
                {
                    "title": hit.title,
                    "url": hit.url,
                    "snippet": hit.snippet,
                    "engine": hit.engine,
                    "published": hit.published,
                    "query": hit.query,
                }
                for hit in hits
            ],
            ttl_s=ttl if hits else min(ttl, NEGATIVE_CACHE_TTL_S),
        )

    async def search(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_RESULTS,
        lang: list[str] | None = None,
        freshness: str | None = None,
        engines: list[str] | None = None,
        categories: list[str] | None = None,
        safesearch: str | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        use_cache: bool = True,
        cache_ttl_s: int | None = None,
        **kwargs,
    ) -> list[SearchHit]:
        """Recherche ``query`` et renvoie des :class:`SearchHit` dédupliqués.

        ``lang``, ``freshness``, ``engines``, ``categories``, ``safesearch`` et
        les listes de domaines n'ont pas d'équivalent dans l'outil
        ``web_search`` : ils sont acceptés pour tenir le contrat commun des
        fournisseurs, et ignorés.
        """
        return await self.search_many(
            query,
            [query.split()],
            max_results=max_results,
            use_cache=use_cache,
        )

    def parse_items(self, items: list[dict], query: str = "") -> list[SearchHit]:
        """Extraits du service → hits, dédupliqués par URL normalisée.

        Une entrée sans URL http(s) est écartée : elle ne serait ni scrapable ni
        citable, et consommerait un emplacement d'URL. Deux extraits de la même
        page ne font qu'un hit (le premier gardé) : la page sera lue une fois.
        """
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for item in items or []:
            url = str(item.get("url") or "").strip()
            if not url or not is_usable_url(url):
                continue
            canonical = normalize_url(url)
            if canonical in seen:
                continue
            seen.add(canonical)
            hits.append(
                SearchHit(
                    title=str(item.get("title") or "")[:300],
                    url=url,
                    snippet=str(item.get("text") or "")[:MAX_SNIPPET_CHARS],
                    engine=self.name,
                    published=item.get("date") or None,
                    query=query,
                )
            )
        return hits


__all__ = [
    "DEFAULT_RESULTS",
    "MAX_SNIPPET_CHARS",
    "NEGATIVE_CACHE_TTL_S",
    "ParallelProvider",
    "ParallelSearchError",
]
