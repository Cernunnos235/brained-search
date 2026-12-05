"""API « search » de Decodo : un SERP Google, **US/anglais par défaut** (§4.26).

API : ``POST https://data.decodo.com/v1/search`` avec
``Authorization: Bearer <clé>`` et un corps
``{"query": …, "gl": "US", "locale": "en"}``
(https://help.decodo.com/docs/web-data-api-search-parameters). La réponse est
déjà parsée : ``organic[]`` (``rank``, ``title``, ``link``, ``original_link``,
``description``, ``extensions``), plus ``top_stories``, ``people_also_ask``,
``related_searches`` et ``answer_box`` — seul l'organique nous intéresse, le
reste est du panneau.

Trois points qui expliquent la forme du module :

- **le SERP suit la langue de l'ensemble de mots-clés** : ``gl=US`` /
  ``locale=en`` par défaut, mais l'appelant peut viser un autre couple
  pays/langue — c'est la langue du groupe (code BCP 47, région comprise :
  ``fr`` → Google France en français, ``fr-CA`` → Google Canada en français,
  ``en-GB`` → Google Royaume-Uni en anglais) qui décide, sans nouveau champ
  dans la requête ;
- **``link`` peut être une redirection Google** (``www.google.com/goto?url=…``) :
  l'URL réelle est alors dans ``original_link``, qui est préféré quand il est
  présent — sans quoi on enverrait le *scraper* sur une page de rebond ;
- **chaque appel est facturé** (« pay only for successful requests ») : aucun
  compteur local, un cache hit n'émet rien, et une réponse ``status: faulted``
  est une erreur nommée, pas un résultat vide.
"""

from __future__ import annotations

import asyncio
import logging
import random
import weakref
from typing import Optional
from urllib.parse import urlsplit

import httpx

from ..cache import TTLCache
from ..config import DEFAULT_DECODO_URL, _env_int
#: Pays par langue et langue de base : la table vit dans ``routing.py``, avec
#: le reste du routage par langue (un seul endroit à corriger).
from ..routing import LANGUAGE_COUNTRIES
from .base import SearchHit, SearchProvider, is_usable_url, normalize_url

logger = logging.getLogger(__name__)

#: Extrait transmis à sel_LLM : la description d'un SERP suffit pour présélectionner.
MAX_SNIPPET_CHARS = 1000

#: TTL du cache négatif (SERP sans résultat organique).
NEGATIVE_CACHE_TTL_S = 300

#: Hôtes de rebond de Google : sans ``original_link``, l'URL ne mène à rien de
#: scrapable (page de redirection pilotée par JavaScript).
REDIRECT_HOSTS = ("google.com", "googleusercontent.com")
REDIRECT_PATHS = ("/goto", "/url")

#: ``status`` de la réponse Decodo.
STATUS_DONE = "done"
STATUS_FAULTED = "faulted"

_caches: dict[int, TTLCache] = {}


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_decodo")
        _caches[ttl] = cache
    return cache


def _clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class DecodoProvider(SearchProvider):
    """Interroge le SERP Google de Decodo et normalise ses résultats.

    - un client HTTP par boucle d'événements, réutilisé entre requêtes ;
    - cache TTL par corps de requête (clé exclue) ;
    - ``gl`` / ``locale`` / ``uule`` par défaut à la construction (US/en), que
      la langue de l'ensemble peut remplacer à l'appel (:meth:`scope`).
    """

    name = "decodo"

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_DECODO_URL,
        *,
        gl: str = "US",
        locale: str = "en",
        uule: str = "",
        timeout_s: float = 10.0,
        max_retries: int = 1,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_DECODO_URL).strip()
        self.gl = (gl or "US").strip().upper()
        self.locale = (locale or "en").strip().lower()
        self.uule = (uule or "").strip()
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

    # ---------------------------------------------------------------- requête
    def scope(self, lang: Optional[list[str]]) -> tuple[str, str]:
        """``(gl, locale)`` effectifs pour la langue demandée par l'ensemble.

        La locale figée à la construction restait muette sur une recherche non
        anglophone : un ensemble français était servi par Google US. La règle :

        - pas de langue → les défauts réglés (US / en) ;
        - une région dans le code (``fr-CA``, ``en-GB``) → ``locale`` est la
          langue et ``gl`` la région ;
        - une langue seule (``fr``) → ``locale`` est la langue et ``gl`` le
          pays usuel de :data:`LANGUAGE_COUNTRIES`, ou le pays réglé si la
          langue n'y figure pas.
        """
        codes = [str(code).strip() for code in (lang or []) if str(code).strip()]
        if not codes:
            return self.gl, self.locale
        parts = codes[0].replace("_", "-").split("-")
        locale = parts[0].lower()
        region = next(
            (part.upper() for part in parts[1:] if len(part) == 2 and part.isalpha()),
            "",
        )
        gl = region or LANGUAGE_COUNTRIES.get(locale, self.gl)
        return gl, locale

    def build_payload(
        self,
        query: str,
        *,
        page: int = 1,
        gl: Optional[str] = None,
        locale: Optional[str] = None,
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
    ) -> dict:
        """Corps JSON de la recherche, sans la clé.

        ``gl`` / ``locale`` explicites — venant de la langue de l'ensemble —
        remplacent les défauts posés à la construction ; ``None`` les garde.
        ``geo`` n'est pas envoyé : quand ``gl`` et ``geo`` sont tous deux
        présents, Decodo applique ``geo``, et ``gl`` reste ici le seul réglage
        de pays. Les filtres de domaine passent par des opérateurs de requête
        (``site:`` / ``-site:``), comme pour les autres SERP.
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
        payload: dict = {
            "query": text,
            "gl": gl or self.gl,
            "locale": locale or self.locale,
            "page": max(1, int(page)),
        }
        if self.uule:
            payload["uule"] = self.uule
        return payload

    async def _fetch(self, payload: dict) -> dict:
        """Un appel HTTP, avec reprises bornées sur les erreurs transitoires."""
        if not self.api_key:
            raise RuntimeError(
                "Decodo key missing (DECODO_API_KEY or BRAINED_DECODO_API_KEY)"
            )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client().post(
                    self.base_url, json=payload, headers=headers, timeout=self.timeout_s
                )
            except httpx.TransportError as e:
                last_exc = e
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.4 * (2 ** attempt) + random.uniform(0, 0.3))
                continue

            retryable = resp.status_code == 429 or resp.status_code >= 500
            if retryable and attempt < self._max_retries:
                await asyncio.sleep(0.4 * (2 ** attempt) + random.uniform(0, 0.3))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Decodo HTTP {resp.status_code}: "
                    f"{self._scrub(_body_excerpt(resp))}"
                )
            return _json_or_empty(resp)
        assert last_exc is not None
        raise RuntimeError(
            f"Decodo : pas de réponse en {self.timeout_s:g} s "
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
        """Résultats organiques normalisés, et nombre d'entrées écartées.

        ``original_link`` est préféré à ``link`` (redirections ``google.com``),
        les URL inutilisables et les doublons sont écartés, et l'ordre rendu par
        Decodo (``rank``) est conservé — le RRF de l'orchestrateur reclasse
        ensuite l'ensemble des fournisseurs.
        """
        if not isinstance(payload, dict):
            return [], 0
        items = payload.get("organic")
        if not isinstance(items, list):
            return [], 0
        hits: list[SearchHit] = []
        seen: set[str] = set()
        dropped = 0
        for item in items:
            if not isinstance(item, dict):
                dropped += 1
                continue
            url = normalize_url(
                str(item.get("original_link") or item.get("link") or "")
            )
            if not url or not is_usable_url(url) or url in seen:
                dropped += 1
                continue
            if _is_google_redirect(url):
                dropped += 1
                continue
            seen.add(url)
            hits.append(
                SearchHit(
                    title=(item.get("title") or "").strip() or url,
                    url=url,
                    snippet=_clip(item.get("description") or ""),
                    engine="google",
                    published=item.get("date") or None,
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
        """Recherche ``query`` sur Google. Aucun rationnement local.

        La langue demandée (``lang``, code BCP 47 du groupe de mots-clés)
        choisit le couple pays/langue du SERP via :meth:`scope` : US/en par
        défaut, ``["fr"]`` → Google France en français, ``["fr-CA"]`` → Google
        Canada en français. ``engines``, ``categories``, ``safesearch``,
        ``category`` et ``freshness`` ne s'appliquent pas : ce canal n'a
        qu'une page. Les filtres de domaine passent par des opérateurs de
        requête.
        """
        gl, locale = self.scope(lang)
        payload = self.build_payload(
            query,
            gl=gl,
            locale=locale,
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
        status = str(body.get("status") or "").strip().lower()
        if status == STATUS_FAULTED:
            raise RuntimeError(
                "Decodo : recherche en échec (status faulted)"
                + (f" — {self._scrub(_error_text(body))}" if _error_text(body) else "")
            )
        hits, dropped = self.parse_hits(body, query)
        if dropped:
            logger.info(
                "Decodo : %d résultat(s) écarté(s) (redirection ou URL "
                "inutilisable) sur %s",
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


def _is_google_redirect(url: str) -> bool:
    """Vrai pour une page de rebond Google (``/goto``, ``/url``), inutilisable."""
    parts = urlsplit(url or "")
    host = (parts.hostname or "").lower()
    if not any(host == h or host.endswith("." + h) for h in REDIRECT_HOSTS):
        return False
    return any(parts.path.startswith(p) for p in REDIRECT_PATHS)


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


def _error_text(body: dict) -> str:
    """Message d'erreur d'une réponse ``faulted``, s'il y en a un."""
    for key in ("error", "message", "reason"):
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:200]
        if isinstance(value, dict):
            text = str(value.get("message") or value.get("code") or "").strip()
            if text:
                return text[:200]
    return ""
