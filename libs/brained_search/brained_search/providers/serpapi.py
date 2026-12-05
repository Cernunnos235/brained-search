"""SerpApi (moteur ``baidu``) : le canal chinois de la recherche payante (§4.25).

API : ``GET https://serpapi.com/search?api_key=…&engine=baidu&q=…``
(https://serpapi.com/baidu-search-api). SerpApi n'est pas Bright Data : c'est un
**autre compte**, une autre clé (``SERPAPI_API_KEY``) et une autre enveloppe. Le
moteur ``baidu`` rend les résultats organiques de Baidu en JSON
(``organic_results[]`` : ``position``, ``title``, ``link``, ``snippet``).

Trois points qui expliquent la forme du module :

- **il ne sert qu'un ensemble de mots-clés : celui en chinois.** Baidu n'indexe
  quasiment pas le français ou l'anglais ; appeler le canal chinois sur un
  ensemble latin coûterait un crédit pour des résultats hors sujet. Le routage
  est donc décidé par l'orchestrateur (:meth:`SerpApiBaiduProvider.is_chinese_query`
  est la seule règle de langue qui compte), pas par le fournisseur ;
- **il occupe le créneau payant** comme Bright Data : un seul appel payant par
  ensemble, jamais deux facturations pour la même requête (voir
  ``orchestrator.paid_web_provider_for_group``) ;
- **la pollution est filtrée à deux endroits**, avec la même liste
  (:mod:`brained_search.providers.blocklist`) : les opérateurs ``-site:`` sont
  ajoutés à la requête, **et** les résultats sont rejetés après parsing — un
  moteur ne respecte pas toujours ses propres opérateurs, et 开发者搜索
  (``kaifa.baidu.com``) réapparaît sinon à chaque appel.

La clé circule en **paramètre de requête** (c'est le contrat de SerpApi) : elle
n'est donc jamais journalisée, et tout message d'erreur en est expurgé avant de
remonter dans ``partial_errors``.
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
from ..categories import has_cjk
from ..config import DEFAULT_SERPAPI_URL, _env_int
from .base import SearchHit, SearchProvider, is_usable_url, normalize_url
from .blocklist import DomainBlocklist, baidu_query

logger = logging.getLogger(__name__)

#: Moteur SerpApi interrogé (le canal chinois de §4.25).
DEFAULT_ENGINE = "baidu"

#: ``ct`` de SerpApi : restriction de langue des résultats.
#: ``1`` toutes, ``2`` chinois simplifié, ``3`` chinois traditionnel.
CHINESE_SIMPLIFIED = "2"
LANGUAGE_FILTERS = {"1": "all", "2": "simplified", "3": "traditional"}

#: ``rn`` (nombre de résultats) plafonné par l'API.
MIN_RESULTS, MAX_RESULTS = 1, 50

#: ``pn`` (décalage) de la première page : une seule page est demandée (chaque
#: page supplémentaire est une recherche facturée).
FIRST_PAGE_OFFSET = 0

#: Fraîcheur de la requête (vocabulaire SearXNG) → nombre de jours de ``gpc``.
FRESHNESS_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}

#: Extrait transmis à sel_LLM : la description de Baidu suffit pour présélectionner.
MAX_SNIPPET_CHARS = 1000

#: TTL du cache négatif (recherche sans résultat organique).
NEGATIVE_CACHE_TTL_S = 300

#: TTL du cache borné par la fraîcheur demandée (mêmes fenêtres que SearXNG).
_FRESHNESS_TTL_S = {"day": 900, "week": 3600, "month": 3 * 3600, "year": 6 * 3600}

_caches: dict[int, TTLCache] = {}


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_serpapi")
        _caches[ttl] = cache
    return cache


def _clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def is_chinese_query(query: str) -> bool:
    """Vrai quand la requête est écrite en chinois (idéogrammes présents)."""
    return has_cjk(query)


class SerpApiBaiduProvider(SearchProvider):
    """Interroge le moteur ``baidu`` de SerpApi et normalise ses résultats.

    - un client HTTP par boucle d'événements, réutilisé entre requêtes ;
    - cache TTL par paramètres de requête (la clé n'y figure jamais) ;
    - deux filtres de pollution avec la même liste noire : ``-site:`` dans la
      requête et rejet après parsing.
    """

    name = "serpapi"

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_SERPAPI_URL,
        *,
        engine: str = DEFAULT_ENGINE,
        ct: str = CHINESE_SIMPLIFIED,
        timeout_s: float = 10.0,
        max_retries: int = 1,
        blocklist: Optional[DomainBlocklist] = None,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_SERPAPI_URL).strip()
        self.engine = (engine or DEFAULT_ENGINE).strip().lower()
        self.ct = str(ct or "").strip()
        self.timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self.blocklist = blocklist if blocklist is not None else DomainBlocklist()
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
    def build_params(
        self,
        query: str,
        *,
        max_results: int = 10,
        freshness: Optional[str] = None,
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
    ) -> dict:
        """Paramètres GET de la recherche, sans la clé (voir :meth:`search`).

        Le corps de requête porte la requête de l'ensemble, les domaines
        demandés par l'appelant (``site:`` / ``-site:``) et les exclusions de
        la liste noire. ``rn`` est plafonné à 50 (au-delà, SerpApi répond une
        erreur). ``gpc`` traduit la fraîcheur en fenêtre de dates, seule forme
        que le moteur ``baidu`` comprend.
        """
        text = " ".join(str(query or "").split())
        for domain in include_domains or []:
            name = str(domain or "").strip()
            if name:
                text += f" site:{name}"
        for domain in exclude_domains or []:
            name = str(domain or "").strip()
            if name:
                text += f" -site:{name}"
        text = baidu_query(text, self.blocklist)

        params: dict = {
            "engine": self.engine,
            "q": text,
            "device": "desktop",
            "pn": str(FIRST_PAGE_OFFSET),
            "rn": str(max(MIN_RESULTS, min(MAX_RESULTS, int(max_results or 10)))),
            "output": "json",
        }
        if self.ct:
            params["ct"] = self.ct
        window = str(freshness or "").strip().lower()
        days = FRESHNESS_DAYS.get(window)
        if days:
            now = int(time.time())
            start = now - days * 86400
            params["gpc"] = f"stf={start},{now}|stftype=1"
        return params

    def cache_ttl(self, freshness: Optional[str]) -> Optional[int]:
        """TTL du cache imposé par la fraîcheur (``None`` = TTL par défaut)."""
        return _FRESHNESS_TTL_S.get(str(freshness or "").strip().lower())

    async def _fetch(self, params: dict) -> dict:
        """Un appel HTTP, avec reprises bornées sur les erreurs transitoires.

        La clé part en paramètre (contrat SerpApi) et n'apparaît **jamais** dans
        un message : l'URL est construite ici, les erreurs sont expurgées.
        """
        if not self.api_key:
            raise RuntimeError(
                "SerpApi key missing (SERPAPI_API_KEY or BRAINED_SERPAPI_API_KEY)"
            )
        query = dict(params)
        query["api_key"] = self.api_key
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client().get(
                    self.base_url, params=query, timeout=self.timeout_s
                )
            except httpx.TransportError as e:
                last_exc = e
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.4 * (2 ** attempt) + random.uniform(0, 0.3))
                continue
            body = _json_or_empty(resp)
            error = str(body.get("error") or "").strip()
            if error and not body.get("organic_results"):
                # SerpApi rend ses erreurs en JSON, souvent avec un code 4xx
                raise RuntimeError(
                    f"SerpApi {resp.status_code}: {self._scrub(error)[:200]}"
                )
            retryable = resp.status_code == 429 or resp.status_code >= 500
            if retryable and attempt < self._max_retries:
                await asyncio.sleep(0.4 * (2 ** attempt) + random.uniform(0, 0.3))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"SerpApi HTTP {resp.status_code}: "
                    f"{self._scrub(_body_excerpt(resp))}"
                )
            return body
        assert last_exc is not None
        # une panne réseau se nomme : ``httpx.ReadTimeout`` a un texte vide, et
        # « SerpApi : » dans ``partial_errors`` ne dirait pas pourquoi
        raise RuntimeError(
            f"SerpApi/Baidu : pas de réponse en {self.timeout_s:g} s "
            f"({type(last_exc).__name__})"
        ) from last_exc

    def _scrub(self, text: str) -> str:
        """Retire la clé d'un message d'erreur avant de le faire remonter."""
        message = str(text or "")
        if self.api_key:
            message = message.replace(self.api_key, "<clé masquée>")
        return message

    # ------------------------------------------------------------------ appel
    def parse_hits(
        self, payload: dict, query: str
    ) -> tuple[list[SearchHit], int]:
        """Résultats organiques normalisés, et nombre de résultats écartés.

        Sont écartés : les entrées sans URL utilisable, les hôtes de la liste
        noire (开发者搜索, CSDN, Zhihu, Juejin…, voir
        :class:`~brained_search.providers.blocklist.DomainBlocklist`), les
        redirections de Baidu (``www.baidu.com/link?url=…``) et les doublons.
        ``position`` n'est pas conservé : le RRF de l'orchestrateur reclasse de
        toute façon les hits de tous les fournisseurs.
        """
        if not isinstance(payload, dict):
            return [], 0
        items = payload.get("organic_results")
        if not isinstance(items, list):
            return [], 0
        hits: list[SearchHit] = []
        seen: set[str] = set()
        dropped = 0
        for item in items:
            if not isinstance(item, dict):
                dropped += 1
                continue
            url = normalize_url(str(item.get("link") or item.get("url") or ""))
            if not url or not is_usable_url(url) or url in seen:
                dropped += 1
                continue
            if self.blocklist.blocks(url) or self.blocklist.is_redirect(url):
                # pollution : 开发者搜索, fermes de contenu, rebonds Baidu
                dropped += 1
                continue
            seen.add(url)
            hits.append(
                SearchHit(
                    title=(item.get("title") or "").strip() or url,
                    url=url,
                    snippet=_clip(item.get("snippet") or item.get("description") or ""),
                    engine="baidu",
                    published=item.get("date") or None,
                    query=query,
                )
            )
        return hits, dropped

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
        """Recherche ``query`` sur Baidu. Aucun rationnement local de l'appel.

        ``lang``, ``engines``, ``categories`` et ``safesearch`` (vocabulaire
        SearXNG) ne s'appliquent pas : le canal chinois n'a qu'un moteur et une
        seule restriction de langue (``ct``). Les filtres de domaine passent par
        des opérateurs de requête (``site:`` / ``-site:``), comme pour les deux
        SERP de Bright Data et ReefAPI.
        """
        params = self.build_params(
            query,
            max_results=max_results,
            freshness=freshness,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
        )
        cache = self._cache or _get_cache(self._cache_ttl_s)
        cache_key = {"params": params}
        if use_cache:
            cached = cache.get("search", cache_key)
            if cached is not None:
                return [SearchHit(**d) for d in cached]

        body = await self._fetch(params)
        hits, dropped = self.parse_hits(body, query)
        if dropped:
            logger.info(
                "SerpApi/Baidu : %d résultat(s) écarté(s) (pollution ou URL "
                "inutilisable) sur %s — %s",
                dropped,
                query,
                self.blocklist.describe(),
            )
        hits = hits[: max(1, int(max_results))]

        if use_cache:
            ttl = (
                cache_ttl_s
                if cache_ttl_s is not None
                else self.cache_ttl(freshness)
            )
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
                ttl_s=(
                    NEGATIVE_CACHE_TTL_S
                    if not hits
                    else ttl
                ),
            )
        return hits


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
