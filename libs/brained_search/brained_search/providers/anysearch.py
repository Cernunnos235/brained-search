"""AnySearch : fournisseur Web à **domaines**, sans quota à arbitrer.

API : ``POST https://api.anysearch.com/v1/search`` avec
``Authorization: Bearer <clé>``. La clé (gratuite, créée sur
https://www.anysearch.com/console/api-keys) donne 1 000 recherches par jour ;
sans clé, l'API n'accorde que quelques requêtes anonymes à l'adresse IP avant
de répondre ``402`` — l'orchestrateur n'appelle donc le fournisseur que s'il a
une clé. Une même requête peut viser l'index général ou un **index vertical**,
choisi par le champ ``tag``.

Deux endpoints, et un piège de vocabulaire :

- ``GET /v1/sub-domains?domain=…`` **découvre** les capacités : il prend un
  paramètre ``domain`` (17 valeurs,
  :data:`brained_search.categories.ANYSEARCH_DOMAINS`) ;
- ``POST /v1/search`` **recherche** : il ne prend pas ``domain`` mais un ``tag``
  de la forme ``{domain}.{sub_domain}`` (43 tags connus,
  :data:`brained_search.categories.ANYSEARCH_TAGS`). C'est la seule façon de
  demander un domaine.

C'est donc ``categories.ANYSEARCH_CATEGORY_TAGS`` qui traduit la **catégorie de
recherche de l'application** en domaine AnySearch — ``coding`` interroge l'index
du code, ``academic`` celui des articles, ``social_media`` celui des réseaux
sociaux. Une catégorie sans index vertical correspondant garde la recherche
générale (aucun ``tag``), qui est alors routée par l'intention.

Le quota gratuit (1 000 recherches par jour avec une clé) est traité comme
**illimité**, comme LangSearch : le fournisseur est interrogé pour **tous** les
ensembles de mots-clés, sans arbitrage de créneau ni compteur local. Il n'y a
donc rien à économiser, seulement un index de plus en parallèle.
Trois réserves, écrites ici parce qu'elles expliquent le code :

- l'API **n'a pas de filtre de fraîcheur** : ``time_range`` de la requête est
  ignoré (il reste appliqué par SearXNG et LangSearch) ;
- ``max_results`` est borné à **10** par l'API (au-delà : 400) ;
- un tag dont les paramètres obligatoires manquent répond ``code: -1`` avec
  ``MISSING_REQUIRED_PARAMS``/``Parameter error`` (``cybersecurity.threat_intel``
  exige ``target``, ``health.stats`` exige ``indicator``, ``code.doc`` exige
  ``library`` en pratique). Une table ne peut donc pas deviner ces paramètres :
  le fournisseur **rejoue une fois la requête sans tag** au lieu de rendre
  l'ensemble muet, et journalise le tag refusé. Un tag refusé coûte un appel,
  jamais une recherche vide.
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import weakref
from typing import Optional

import httpx

from ..cache import TTLCache
from ..config import DEFAULT_ANYSEARCH_URL, _env_int
from ..routing import base_code
from .base import SearchHit, SearchProvider, is_usable_url, normalize_url

logger = logging.getLogger(__name__)

#: Borne de l'API : ``max_results`` va de 1 à 10 (au-delà, réponse 400).
MAX_RESULTS = 10
DEFAULT_RESULTS = 10

#: Extrait transmis à sel_LLM : l'API rend aussi ``content`` (le texte nettoyé
#: de la page), inutile dans un prompt de présélection — la page est scrapée de
#: toute façon.
MAX_SNIPPET_CHARS = 1000

#: TTL du cache négatif : une requête sans résultat ne repart pas à chaque
#: appel, mais ne reste pas en cache une demi-journée.
NEGATIVE_CACHE_TTL_S = 300

#: Codes d'erreur qui signalent un ``tag`` mal utilisé plutôt qu'une panne :
#: la requête est rejouée sans tag (recherche générale).
_TAG_ERROR_CODES = frozenset({"MISSING_REQUIRED_PARAMS", "INVALID_REQUEST"})

_BASE_CODE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")

_caches: dict[int, TTLCache] = {}


class AnySearchTagRejected(RuntimeError):
    """Le ``tag`` (domaine) est refusé : paramètres obligatoires manquants.

    Distinct d'une panne : la même requête **sans** ``tag`` est une recherche
    générale valide, donc l'appelant la rejoue une fois. Une panne (``401``,
    ``402``, ``5xx``, réseau) n'est jamais rejouée ainsi.
    """


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_anysearch")
        _caches[ttl] = cache
    return cache


def _clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def wants_chinese_zone(lang, query: str = "") -> bool:
    """Vrai quand la requête vise l'index chinois (``zone: cn``).

    La langue de l'ensemble d'abord, puis les idéogrammes présents dans la
    requête : un ensemble chinois mal étiqueté part quand même chez AnySearch
    avec la bonne zone.
    """
    if any(base_code(code) == "zh" for code in (lang or [])):
        return True
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", str(query or "")))


class AnySearchProvider(SearchProvider):
    """Interroge l'API AnySearch et renvoie des résultats normalisés.

    - ``tag`` choisit l'index vertical (domaine) ; sans tag, recherche générale ;
    - un tag refusé (paramètres obligatoires manquants) est rejoué **une fois**
      sans tag, plutôt que de rendre l'ensemble muet ;
    - ``max_retries`` tentatives supplémentaires sur les erreurs transitoires
      (délai réseau, 429, 5xx) ; un 400/401/403/402 ne se rejoue pas ;
    - le corps d'une réponse **402** n'est jamais journalisé : l'API y glisse
      parfois des identifiants de compte ;
    - un client HTTP par boucle d'événements et un cache TTL par requête.
    """

    name = "anysearch"

    def __init__(
        self,
        api_key: str = "",
        base_url: str = DEFAULT_ANYSEARCH_URL,
        timeout_s: float = 10.0,
        max_retries: int = 1,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
        zone: str = "",
        max_results: int = 0,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_ANYSEARCH_URL).strip()
        self.timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._cache = cache
        self._cache_ttl_s = cache_ttl_s
        # "" = zone déduite de la requête (cn si chinois, intl sinon)
        self._zone = (zone or "").strip()
        # 0 = nombre de résultats de la requête (results_per_query)
        self._max_results = max(0, int(max_results))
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

    def build_payload(
        self,
        query: str,
        *,
        max_results: Optional[int] = None,
        tag: str = "",
        params: Optional[dict] = None,
        lang: Optional[list[str]] = None,
        zone: str = "",
    ) -> dict:
        """Corps de la requête, conforme au contrat de ``POST /v1/search``.

        ``max_results`` est borné à 1–10 (au-delà, l'API répond 400) ; ``tag``,
        ``params``, ``language`` et ``zone`` ne sont envoyés que renseignés.
        ``params`` porte les paramètres obligatoires d'une capacité verticale
        (``cybersecurity.threat_intel`` exige ``target``) : sans eux, l'API
        répond ``MISSING_REQUIRED_PARAMS``.
        """
        wanted = int(max_results or self._max_results or DEFAULT_RESULTS)
        payload: dict = {
            "query": query,
            "max_results": min(MAX_RESULTS, max(1, wanted)),
        }
        cleaned = str(tag or "").strip()
        if cleaned:
            payload["tag"] = cleaned
            given = {
                str(k): str(v)
                for k, v in (params or {}).items()
                if str(v or "").strip()
            }
            if given:
                payload["params"] = given
        code = next(
            (str(item).strip() for item in (lang or []) if str(item).strip()), ""
        )
        if code and _BASE_CODE.match(code):
            # ``zh-CN``, ``fr-CA``, ``en`` : l'API accepte un code BCP 47
            payload["language"] = code
        chosen_zone = (zone or self._zone or "").strip().lower()
        if not chosen_zone:
            chosen_zone = "cn" if wants_chinese_zone(lang, query) else "intl"
        if chosen_zone in ("cn", "intl"):
            payload["zone"] = chosen_zone
        return payload

    async def _post(self, payload: dict) -> dict:
        """Un appel HTTP, avec tentatives bornées sur les erreurs transitoires."""
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client().post(
                    self.base_url, json=payload, headers=headers, timeout=self.timeout_s
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                if resp.status_code >= 400:
                    raise RuntimeError(self._error_detail(resp))
                return resp.json() if resp.content else {}
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                last_exc = e
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.4 * (2**attempt) + random.uniform(0, 0.3))
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _error_detail(resp: httpx.Response) -> str:
        """Message d'erreur **sans le corps** quand il peut porter des secrets.

        Un ``402`` peut contenir un identifiant et une clé générés à la volée
        (« Responses may contain credentials ») : on n'en garde que le statut.
        """
        if resp.status_code == 402:
            return (
                "AnySearch HTTP 402 : quota gratuit épuisé (une clé API est "
                "requise au-delà de quelques requêtes anonymes par jour ; le "
                "corps de la réponse, qui peut contenir des identifiants, "
                "n'est pas journalisé)"
            )
        try:
            body = resp.json()
        except Exception:
            return (
                f"AnySearch HTTP {resp.status_code}: {(resp.text or '').strip()[:200]}"
            )
        if isinstance(body, dict):
            return (
                f"AnySearch HTTP {resp.status_code}: "
                f"{body.get('message') or body.get('error_code') or 'no detail'}"
            )
        return f"AnySearch HTTP {resp.status_code}: {str(body)[:200]}"

    @staticmethod
    def parse_hits(payload: dict, query: str) -> list[SearchHit]:
        """Résultats d'une réponse AnySearch, normalisés et dédupliqués.

        L'enveloppe porte ``code`` : tout code non nul est une erreur, même en
        HTTP 200. ``content`` (texte de la page) sert d'extrait seulement quand
        l'API n'a pas rendu de ``snippet``.
        """
        code = payload.get("code")
        if code not in (0, None):
            message = payload.get("message") or "erreur inconnue"
            error_code = payload.get("error_code")
            detail = f"AnySearch code {code}: {message}" + (
                f" ({error_code})" if error_code else ""
            )
            if (
                error_code in _TAG_ERROR_CODES
                or "parameter error" in str(message).lower()
            ):
                # le tag demande des paramètres qu'aucune catégorie ne peut
                # deviner : c'est un refus de capacité, pas une panne
                raise AnySearchTagRejected(detail)
            raise RuntimeError(detail)
        data = payload.get("data") or {}
        results = data.get("results") or []
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for item in results:
            if not isinstance(item, dict):
                continue
            norm = normalize_url(str(item.get("url") or ""))
            if not norm or norm in seen or not is_usable_url(norm):
                continue
            seen.add(norm)
            hits.append(
                SearchHit(
                    title=(item.get("title") or "").strip() or norm,
                    url=norm,
                    snippet=_clip(item.get("snippet") or item.get("content") or ""),
                    engine="anysearch",
                    query=query,
                )
            )
        return hits

    async def _fallback(
        self, payload: dict, general: dict, query: str, reason: Exception
    ) -> list[SearchHit]:
        """Rejoue la requête sur l'**index général** (sans ``tag`` ni ``params``).

        Une seule seconde chance, nommée dans le journal : un tag refusé ou muet
        ne doit pas appauvrir l'ensemble, mais il ne doit pas non plus passer
        inaperçu — c'est cette ligne qui dit qu'une table de catégories est à
        revoir.
        """
        logger.warning(
            "AnySearch : tag %r (%s) sans effet (%s) ; requête rejouée sur "
            "l'index général",
            payload.get("tag", ""),
            payload.get("params") or "aucun paramètre",
            reason,
        )
        data = await self._post(general)
        return self.parse_hits(data, query)[: general["max_results"]]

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
        tag: str = "",
        params: Optional[dict] = None,
    ) -> list[SearchHit]:
        """Recherche ``query`` sur l'index du ``tag`` (ou l'index général).

        ``params`` complète une capacité verticale dont un paramètre est
        obligatoire (``cybersecurity.threat_intel`` exige ``target``). Un index
        vertical **ne fait jamais perdre la requête** : s'il refuse le tag ou les
        paramètres, ou s'il ne rend **rien**, la requête est rejouée une fois sur
        l'index général — même mécanique que le relais SearXNG des API
        scientifiques (§4.35), et une panne (``401``, ``402``, réseau) n'est
        jamais rejouée ainsi.

        ``freshness``, ``engines``, ``categories``, ``safesearch`` et les filtres
        de domaine n'ont pas d'équivalent dans l'API : ils sont acceptés pour
        respecter le contrat commun des fournisseurs et ignorés — SearXNG et
        LangSearch restent seuls à les appliquer.
        """
        payload = self.build_payload(
            query, max_results=max_results, tag=tag, params=params, lang=lang
        )
        cache = self._cache or _get_cache(self._cache_ttl_s)
        if use_cache:
            cached = cache.get("search", payload)
            if cached is not None:
                return [SearchHit(**d) for d in cached]
        general = {k: v for k, v in payload.items() if k not in ("tag", "params")}
        try:
            data = await self._post(payload)
            hits = self.parse_hits(data, query)[: payload["max_results"]]
        except AnySearchTagRejected as exc:
            hits = await self._fallback(payload, general, query, exc)
        except RuntimeError as exc:
            # un ``400`` sur une capacité verticale est un refus de paramètre ou
            # de tag (l'index général, lui, n'a rien à refuser) : on rejoue ;
            # une panne de quota ou d'authentification remonte telle quelle
            if "tag" not in payload or "HTTP 400" not in str(exc):
                raise
            hits = await self._fallback(payload, general, query, exc)
        else:
            if "tag" in payload and not hits:
                # index vertical muet (valeur non reconnue, index plus étroit) :
                # l'index général vaut mieux qu'un ensemble appauvri
                hits = await self._fallback(
                    payload, general, query, RuntimeError("aucun résultat")
                )
        if use_cache:
            # sans TTL explicite, celui du cache s'applique (le défaut de
            # BRAINED_SEARCH_CACHE_TTL_S) ; une réponse vide ne reste que
            # quelques minutes
            ttl = int(cache_ttl_s or self._cache_ttl_s or 0) or None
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
                ttl_s=ttl if hits else NEGATIVE_CACHE_TTL_S,
            )
        return hits
