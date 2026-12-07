"""OpenAlex (``api.openalex.org/works``) : l'index scientifique, sans clé.

OpenAlex est un index bibliographique en accès libre (titres, résumés, DOI,
dates de publication, langue). L'API est **gratuite et sans clé** ; un
``mailto`` place les appels dans la file « courtoise » du fournisseur et une clé
facultative (https://openalex.org/settings/api) donne un budget quotidien
propre au lieu du budget partagé de l'adresse IP.

Le nom ``openalex`` figurait déjà dans les listes de sources des catégories
scientifiques (:data:`brained_search.categories.DEFAULT_CATEGORY_SOURCES`) : il
y était envoyé à SearXNG comme **nom de moteur**, sans garantie que l'instance
le charge. Ces catégories interrogent désormais l'**API** elle-même, qui est la
source : recherche plein texte sur titre, résumé et texte intégral, filtre de
date, filtre de langue, 200 résultats par page. Le nom de moteur reste dans les
listes (l'utilisateur n'a rien à changer) et SearXNG continue de le recevoir :
les deux rendent des URL différentes du même travail, qui se dédupliquent à la
fusion.

Ce que le fournisseur envoie, et pourquoi :

- ``select`` : les six champs utiles seulement. Un objet ``work`` complet pèse
  plusieurs kilo-octets (institutions, concepts, financements) ; la page de
  résultats ne sert qu'à la présélection d'URL, qui lit titre, extrait et date.
- ``filter=from_publication_date:`` pour la fraîcheur demandée, et
  ``filter=language:`` pour la langue de l'ensemble — **avec un repli** : un
  filtre de langue qui vide la réponse est rejoué sans lui (une langue peu
  couverte rendait sinon un ensemble muet, ce que la présélection ne peut pas
  rattraper).
- l'extrait est le **résumé reconstruit** depuis ``abstract_inverted_index``
  (le format de l'API : mot → positions), borné à
  :data:`MAX_SNIPPET_CHARS`, comme les extraits de LangSearch.
"""

from __future__ import annotations

import asyncio
import logging
import random
import weakref
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import httpx

from ..cache import TTLCache
from ..config import DEFAULT_OPENALEX_URL, _env_int
from .base import SearchHit, SearchProvider, is_usable_url, normalize_url

logger = logging.getLogger(__name__)


#: Champs demandés à l'API (``select``). ``primary_location`` porte l'URL de la
#: page de l'éditeur et le nom de la revue ; ``abstract_inverted_index`` le
#: résumé.
SELECT_FIELDS = (
    "id",
    "doi",
    "title",
    "display_name",
    "publication_date",
    "language",
    "type",
    "primary_location",
    "abstract_inverted_index",
)

#: ``per-page`` de l'API : 200 au maximum.
MAX_PER_PAGE = 200
DEFAULT_PER_PAGE = 10

#: Extrait transmis à sel_LLM : un résumé complet fait 1 500-2 500 caractères,
#: inutile dans un prompt de présélection (la page est scrapée de toute façon).
MAX_SNIPPET_CHARS = 1000

#: TTL du cache négatif : une requête sans résultat est rejouée au bout de
#: quelques minutes au lieu de repartir à chaque appel.
NEGATIVE_CACHE_TTL_S = 300

#: Fenêtre de ``from_publication_date`` par fraîcheur de la requête.
_FRESHNESS_DAYS = {"day": 1, "week": 7, "month": 31, "year": 365}

#: TTL du cache borné par la fraîcheur demandée (mêmes fenêtres que SearXNG).
_FRESHNESS_TTL_S = {
    "day": 900,
    "week": 3600,
    "month": 3 * 3600,
    "year": 6 * 3600,
}

_caches: dict[int, TTLCache] = {}


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_openalex")
        _caches[ttl] = cache
    return cache


def since_date(freshness: Optional[str], today: Optional[date] = None) -> Optional[str]:
    """Date de début (``AAAA-MM-JJ``) d'une fraîcheur de requête, sinon ``None``.

    ``day`` / ``week`` / ``month`` / ``year`` sont les valeurs des profils et de
    la ``Recency`` de l'onglet ; ``any`` et une valeur inconnue ne filtrent rien
    — la recherche reste alors la plus large possible, jamais vide par erreur.
    """
    days = _FRESHNESS_DAYS.get(str(freshness or "").strip().lower())
    if not days:
        return None
    reference = today or datetime.now(timezone.utc).date()
    return (reference - timedelta(days=days)).isoformat()


def language_filter(language: Optional[str]) -> Optional[str]:
    """Code de langue pour ``filter=language:`` (``fr-CA`` → ``fr``).

    L'API n'accepte que des codes ISO 639-1 en deux lettres : une langue plus
    longue (``zh-Hans``, ``pt-BR``) est ramenée à sa langue de base, et un code
    hors format n'est pas envoyé du tout plutôt que de faire répondre 400.
    """
    code = str(language or "").strip().replace("_", "-").split("-")[0].lower()
    return code if len(code) == 2 and code.isalpha() else None


def abstract_of(work: dict) -> str:
    """Résumé d'un ``work`` reconstruit depuis ``abstract_inverted_index``.

    L'API ne rend pas le texte du résumé mais l'index inversé (mot → positions
    dans le résumé). La reconstruction est un placement de mots par position ;
    un index absent ou mal formé rend une chaîne vide (le titre sert alors
    d'extrait) au lieu de faire échouer la requête.
    """
    index = work.get("abstract_inverted_index")
    if not isinstance(index, dict) or not index:
        return ""
    placed: dict[int, str] = {}
    for word, positions in index.items():
        if not isinstance(positions, (list, tuple)):
            continue
        for position in positions:
            if isinstance(position, int) and 0 <= position < 100_000:
                placed.setdefault(position, str(word))
    if not placed:
        return ""
    return " ".join(placed[position] for position in sorted(placed))


def _clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _work_url(work: dict) -> str:
    """URL citable d'un travail : page d'accueil, DOI, puis notice OpenAlex.

    La page d'accueil de l'éditeur est préférée parce qu'elle est scrapable
    (titre, auteurs, résumé) ; le DOI est un identifiant stable qui redirige
    vers elle ; l'identifiant OpenAlex est le dernier recours, il porte toujours
    le résumé et les métadonnées.
    """
    location = work.get("primary_location") or {}
    candidates = [
        location.get("landing_page_url"),
        work.get("doi"),
        location.get("pdf_url"),
        work.get("id"),
    ]
    for candidate in candidates:
        url = normalize_url(str(candidate or ""))
        if url and is_usable_url(url):
            return url
    return ""


def parse_hits(payload: dict, query: str) -> list[SearchHit]:
    """Résultats d'une réponse ``/works``, normalisés et dédupliqués."""
    results = payload.get("results") or []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for work in results:
        if not isinstance(work, dict):
            continue
        url = _work_url(work)
        if not url or url in seen:
            continue
        seen.add(url)
        title = (work.get("title") or work.get("display_name") or "").strip()
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=_clip(abstract_of(work)) or title,
                engine="openalex",
                published=work.get("publication_date") or None,
                query=query,
            )
        )
    return hits


class OpenAlexProvider(SearchProvider):
    """Interroge l'API OpenAlex et renvoie des résultats normalisés.

    - **sans clé** : seule la file courtoise (``mailto``) est demandée ;
    - ``max_retries`` tentatives supplémentaires sur les erreurs transitoires
      (délai réseau, 429, 5xx) avec backoff exponentiel + jitter ; une erreur de
      requête (400) ou d'authentification (401/403) n'est pas rejouée ;
    - un client HTTP par boucle d'événements, réutilisé entre requêtes ;
    - cache TTL par (requête, portée), comme SearXNG et LangSearch.
    """

    name = "openalex"

    def __init__(
        self,
        mailto: str = "",
        api_key: str = "",
        base_url: str = DEFAULT_OPENALEX_URL,
        timeout_s: float = 10.0,
        max_retries: int = 1,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
    ):
        self.mailto = (mailto or "").strip()
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_OPENALEX_URL).strip()
        self.timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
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

    def _cache_ttl(self, freshness: Optional[str], override: Optional[int]) -> int:
        default = int(
            override
            if override
            else (self._cache_ttl_s or _env_int("SEARCH_CACHE_TTL_S", 86400))
        )
        window = _FRESHNESS_TTL_S.get(str(freshness or "").strip().lower())
        return min(default, window) if window else default

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_PER_PAGE,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres de la requête, conformes au contrat de l'API.

        ``per-page`` est ramené dans 1–200 ; ``filter`` n'est envoyé que renseigné
        (date de publication, puis langue). L'ordre de tri par défaut de l'API
        est la pertinence, ce que la présélection attend.
        """
        count = int(max_results) if max_results else DEFAULT_PER_PAGE
        params: dict = {
            "search": query,
            "per-page": min(MAX_PER_PAGE, max(1, count)),
            "select": ",".join(SELECT_FIELDS),
        }
        filters = []
        since = since_date(freshness)
        if since:
            filters.append(f"from_publication_date:{since}")
        code = language_filter(language)
        if code:
            filters.append(f"language:{code}")
        if filters:
            params["filter"] = ",".join(filters)
        if self.mailto:
            params["mailto"] = self.mailto
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    async def _fetch(self, params: dict) -> dict:
        """Un appel HTTP, avec tentatives bornées sur les erreurs transitoires."""
        headers = {"Accept": "application/json"}
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client().get(
                    self.base_url,
                    params=params,
                    headers=headers,
                    timeout=self.timeout_s,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                if resp.status_code >= 400:
                    # 400/401/403 : rejouer la même requête ne changerait rien
                    raise RuntimeError(
                        f"OpenAlex HTTP {resp.status_code}: {_error_detail(resp)}"
                    )
                return resp.json() if resp.content else {}
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                last_exc = e
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.4 * (2**attempt) + random.uniform(0, 0.3))
        assert last_exc is not None
        raise last_exc

    async def search(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_PER_PAGE,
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

        ``engines``, ``categories`` et ``safesearch`` n'ont pas d'équivalent dans
        l'API OpenAlex : ils sont ignorés (SearXNG reste seul à les piloter) et
        ne sont acceptés que pour respecter le contrat commun. ``lang`` sert au
        filtre de langue de l'API, ``include_domains`` / ``exclude_domains`` au
        filtrage commun appliqué plus loin dans la recherche.
        """
        language = (lang or [None])[0] if lang else None
        params = self.build_params(
            query,
            max_results=max_results,
            freshness=freshness,
            language=language,
        )
        cache = self._cache or _get_cache(self._cache_ttl_s)
        if use_cache:
            cached = cache.get("search", params)
            if cached is not None:
                return [SearchHit(**d) for d in cached]
        data = await self._fetch(params)
        hits = parse_hits(data, query)[: params["per-page"]]
        if not hits and "language:" in str(params.get("filter", "")):
            # Le filtre de langue a vidé la réponse : la langue d'un travail est
            # une donnée calculée, absente ou approximative sur une partie de
            # l'index. Une seconde requête sans lui rend l'ensemble non muet ;
            # l'appel est gratuit, donc ce repli ne coûte que du temps.
            retry = dict(params)
            retry.pop("filter", None)
            data = await self._fetch(retry)
            hits = parse_hits(data, query)[: retry["per-page"]]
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
