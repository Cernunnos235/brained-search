"""API SERP de Bright Data, moteur **Baidu** : le canal chinois (§4.25).

API : ``POST https://api.brightdata.com/request`` avec
``Authorization: Bearer <clé>`` et un corps ``{"zone": …, "url": …,
"format": "raw"}`` (https://docs.brightdata.com/products/serp-api/introduction).
La clé et la zone ne sont jamais écrites dans les journaux.

**Ce que ce module n'est plus.** Jusqu'au §4.26, il construisait un SERP
Google/Bing/Yandex/DuckDuckGo (``hl``, ``gl``, ``uule``, ``tbs``, ``tbm``) et
le ``data_format: parsed_light`` était parsé tel quel. Ce rôle appartient
désormais à Decodo (:mod:`brained_search.providers.decodo`) ; Bright Data ne
sert plus que **Baidu**, sur l'ensemble de mots-clés en chinois des catégories
techniques et scientifiques. Les paramètres du SERP Google (pays, localisation,
fraîcheur par ``tbs``, vue verticale) ont donc disparu d'ici plutôt que de
rester en code mort.

**Pourquoi un parseur maison.** Sur Baidu, Bright Data rend du **HTML brut**
(c'est le format par défaut de la zone SERP) et ne propose pas de JSON parsé
pour ce moteur. Le contrat est stable et documenté par Bright Data
(https://brightdata.com/blog/web-data/how-to-scrape-baidu) :

- chaque résultat organique est un ``div.result`` / ``div.c-container`` ;
- le titre est dans son ``h3`` ;
- **l'URL réelle est dans l'attribut ``mu``** de ce bloc — le ``href`` du lien
  est une redirection ``www.baidu.com/link?url=…``, inutilisable telle quelle ;
- l'extrait est dans un descendant dont la classe contient ``abstract``
  (``c-abstract``, ``content-right``…) ; sinon on retombe sur le texte du bloc
  moins le titre.

Les résultats passent ensuite par la liste noire commune
(:mod:`brained_search.providers.blocklist`) : opérateurs ``-site:`` dans la
requête **et** rejet après parsing (开发者搜索, CSDN, Zhihu, Juejin, 百家号…).
"""

from __future__ import annotations

import asyncio
import logging
import random
import weakref
from typing import Optional
from urllib.parse import quote_plus

import httpx
import lxml.html

from ..cache import TTLCache
from ..config import DEFAULT_BRIGHTDATA_URL, _env_int
from .base import SearchHit, SearchProvider, is_usable_url, normalize_url
from .blocklist import DomainBlocklist, baidu_query

logger = logging.getLogger(__name__)

#: Page de résultats Baidu interrogée (``pn`` = décalage, par pas de 10) : une
#: seule page est demandée, chaque page étant une requête facturée.
BAIDU_SERP_URL = "https://www.baidu.com/s"
FIRST_PAGE_OFFSET = 0

#: Extrait transmis à sel_LLM : la description de Baidu suffit pour présélectionner.
MAX_SNIPPET_CHARS = 1000
#: Extrait reconstruit depuis le bloc quand Baidu n'en publie pas.
MAX_FALLBACK_SNIPPET_CHARS = 300

#: TTL du cache négatif (SERP sans résultat organique).
NEGATIVE_CACHE_TTL_S = 300

#: Classes qui portent l'extrait d'un résultat Baidu, du plus précis au plus
#: général (``c-abstract`` sur les résultats enrichis, ``content-right`` sur les
#: fiches, ``summary`` sur les panneaux).
_SNIPPET_CLASSES = ("abstract", "c-abstract", "content-right", "summary")

_caches: dict[int, TTLCache] = {}


def _get_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_brightdata")
        _caches[ttl] = cache
    return cache


def _clip(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def baidu_url(query: str, pn: int = FIRST_PAGE_OFFSET) -> str:
    """URL du SERP Baidu pour une requête (``wd``, encodage UTF-8, ``pn``)."""
    return f"{BAIDU_SERP_URL}?wd={quote_plus(query)}&ie=utf-8&pn={int(pn)}"


class BrightDataProvider(SearchProvider):
    """Interroge le SERP Baidu de Bright Data et parse le HTML rendu.

    - un client HTTP par boucle d'événements, réutilisé entre requêtes ;
    - cache TTL par corps de requête (zone comprise, clé exclue) ;
    - deux filtres de pollution avec la même liste noire que SerpApi.
    """

    name = "brightdata"

    def __init__(
        self,
        api_key: str,
        zone: str,
        base_url: str = DEFAULT_BRIGHTDATA_URL,
        *,
        timeout_s: float = 12.0,
        max_retries: int = 1,
        blocklist: Optional[DomainBlocklist] = None,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.zone = (zone or "").strip()
        self.base_url = (base_url or DEFAULT_BRIGHTDATA_URL).strip()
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
    def build_payload(
        self,
        query: str,
        *,
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
    ) -> dict:
        """Corps JSON de la requête Bright Data, pour un SERP Baidu.

        ``format: raw`` : la zone SERP rend le HTML par défaut, et Bright Data
        n'expose pas de JSON parsé pour Baidu. La requête porte les ``site:`` /
        ``-site:`` de l'appelant et les exclusions de la liste noire (Baidu
        comprend ``site:``), pour que le moteur écarte la pollution avant même
        le parsing.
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
        return {"zone": self.zone, "url": baidu_url(text), "format": "raw"}

    async def _fetch(self, payload: dict) -> str:
        """Un appel HTTP, avec reprises bornées sur les erreurs transitoires.

        Bright Data répond ``401 Customer not found`` quand la zone n'existe
        pas (ou ``Access denied: zone_not_found`` quand elle appartient à un
        autre compte) : le message doit dire *quelle* zone est en cause, sans
        jamais recopier la clé.
        """
        if not self.api_key:
            raise RuntimeError(
                "Bright Data key missing (BRAINED_BRIGHTDATA_API_KEY)"
            )
        if not self.zone:
            raise RuntimeError("Bright Data zone missing (BRAINED_BRIGHTDATA_ZONE)")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "*/*",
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
                    f"Bright Data HTTP {resp.status_code} (zone {self.zone}): "
                    f"{self._scrub(resp.text)[:200] or 'no detail'}"
                )
            return resp.text
        assert last_exc is not None
        raise RuntimeError(
            f"Bright Data : pas de réponse en {self.timeout_s:g} s "
            f"({type(last_exc).__name__})"
        ) from last_exc

    def _scrub(self, text: str) -> str:
        """Retire la clé d'un message d'erreur avant de le faire remonter."""
        message = (text or "").strip()
        if self.api_key:
            message = message.replace(self.api_key, "<clé masquée>")
        return message

    # ------------------------------------------------------------------ parsing
    def parse_hits(
        self, html: str, query: str
    ) -> tuple[list[SearchHit], int]:
        """Résultats organiques du HTML Baidu, et nombre de blocs écartés.

        Un bloc n'est un résultat que s'il porte l'attribut **``mu``** (l'URL
        réelle) : c'est ce qui distingue une entrée organique d'un panneau
        publicitaire ou d'une remontée « 相关搜索 ». Le titre vient du ``h3``,
        l'extrait d'un descendant de classe ``*abstract*`` (sinon du texte du
        bloc, titre retiré). Sont écartés : les hôtes de la liste noire, les
        redirections ``www.baidu.com/link``, les URL inutilisables et les
        doublons.
        """
        text = (html or "").strip()
        if not text:
            return [], 0
        try:
            doc = lxml.html.fromstring(text)
        except (lxml.etree.XMLSyntaxError, ValueError):  # HTML illisible
            logger.info("Bright Data/Baidu : HTML illisible (%d octets)", len(text))
            return [], 0

        hits: list[SearchHit] = []
        seen: set[str] = set()
        dropped = 0
        for block in doc.xpath("//*[@mu]"):
            raw_url = (block.get("mu") or "").strip()
            if not raw_url:
                continue
            url = normalize_url(raw_url)
            if not url or not is_usable_url(url) or url in seen:
                dropped += 1
                continue
            if self.blocklist.blocks(url) or self.blocklist.is_redirect(url):
                dropped += 1
                continue
            seen.add(url)
            hits.append(
                SearchHit(
                    title=_block_title(block) or url,
                    url=url,
                    snippet=_block_snippet(block),
                    engine="baidu",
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
        """Recherche ``query`` sur Baidu. Aucun rationnement local de l'appel.

        ``lang``, ``engines``, ``categories``, ``safesearch``, ``category`` et
        ``freshness`` (vocabulaire SearXNG) ne s'appliquent pas : Baidu n'a ni
        filtre de langue, ni vue verticale, ni fenêtre de dates exposée par ce
        canal. Les filtres de domaine passent par des opérateurs de requête
        (``site:`` / ``-site:``).
        """
        payload = self.build_payload(
            query,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
        )
        cache = self._cache or _get_cache(self._cache_ttl_s)
        cache_key = {"payload": payload}
        if use_cache:
            cached = cache.get("search", cache_key)
            if cached is not None:
                return [SearchHit(**d) for d in cached]

        html = await self._fetch(payload)
        hits, dropped = self.parse_hits(html, query)
        if dropped:
            logger.info(
                "Bright Data/Baidu : %d résultat(s) écarté(s) (pollution ou URL "
                "inutilisable) sur %s — %s",
                dropped,
                query,
                self.blocklist.describe(),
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


def _block_title(block) -> str:
    """Titre d'un bloc Baidu : le ``h3``, sinon le premier lien textuel."""
    headings = block.xpath(".//h3")
    if headings:
        title = " ".join(headings[0].text_content().split())
        if title:
            return title
    for anchor in block.xpath(".//a"):
        title = " ".join(anchor.text_content().split())
        if title:
            return title
    return ""


def _block_snippet(block) -> str:
    """Extrait d'un bloc Baidu, ou texte du bloc privé de son titre.

    Baidu ne publie pas d'extrait pour tous les résultats : sans ce repli, sel_LLM
    présélectionnerait à l'aveugle sur le seul titre.
    """
    for element in block.xpath(".//*[@class]"):
        classes = (element.get("class") or "").lower()
        if any(marker in classes for marker in _SNIPPET_CLASSES):
            snippet = " ".join(element.text_content().split())
            if snippet:
                return _clip(snippet)
    text = " ".join(block.text_content().split())
    title = _block_title(block)
    if title and text.startswith(title):
        text = text[len(title) :].strip()
    return _clip(text, MAX_FALLBACK_SNIPPET_CHARS)
