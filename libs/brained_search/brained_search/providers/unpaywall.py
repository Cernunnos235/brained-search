"""Unpaywall (``api.unpaywall.org/v2/{doi}``) : le lien **libre** d'un DOI.

Unpaywall n'est pas un moteur de recherche : c'est un **résolveur**. À partir
d'un DOI, il rend les dépôts légaux du même article (archive ouverte, page
d'éditeur en accès libre, PDF) et désigne le meilleur d'entre eux. Il est donc
branché ailleurs que les autres API : il ne reçoit pas de mots-clés, il
**remplace l'URL d'un DOI** par celle de l'article gratuit, avant le scraping.

Pourquoi c'est utile ici : les API bibliographiques rendent très souvent des
URL ``doi.org`` qui mènent à un **péage** — la page est scrapée, son contenu
utile (résumé mis à part) est absent, et le passage est perdu. Le lien libre du
même article est lisible, et c'est le même travail : le remplacer ne change pas
la source citée, seulement la page lue.

Ce que le module prend en compte :

- **l'API exige une adresse de contact** (``email``) : sans elle, elle répond
  une erreur. Le résolveur n'est donc construit que si une adresse est réglée
  (``BRAINED_UNPAYWALL_EMAIL``, à défaut ``BRAINED_OPENALEX_MAILTO``) — sans
  adresse, aucun appel ne part et la recherche n'en sait rien ;
- la page d'**atterrissage** est préférée au PDF : le scraper lit du HTML,
  un PDF est refusé (contenu binaire) et l'emplacement serait dépensé pour
  rien. Le PDF ne sert que s'il n'y a pas de page ;
- seuls les **DOI** de la forme ``10.xxxx/…`` sont résolus, et seuls les
  premiers hits y ont droit (``BRAINED_UNPAYWALL_MAX_DOIS``, 5) : un appel
  réseau par DOI, borné par le budget de l'étape ;
- une panne ou un DOI inconnu (``404``) n'est **jamais** une erreur de
  recherche : le résolveur rend ``None``, le hit garde son URL d'origine.
"""

from __future__ import annotations

import logging
import re
from typing import Optional
from urllib.parse import quote

from ..config import DEFAULT_UNPAYWALL_URL
from .api_base import NEGATIVE_CACHE_TTL_S, ApiProvider, _get_cache
from .base import SearchHit, is_usable_url, normalize_url

logger = logging.getLogger(__name__)

#: DOI dans une URL (``https://doi.org/10.1000/xyz``, ``dx.doi.org``) ou seul.
_DOI = re.compile(r"(?P<doi>10\.\d{4,9}/[^\s\"'<>]+)", re.IGNORECASE)

#: Nombre de DOI résolus par recherche (un appel réseau chacun).
DEFAULT_MAX_DOIS = 5


def doi_of(value: str) -> Optional[str]:
    """DOI porté par une URL ou un texte, sinon ``None``.

    Reconnaît ``https://doi.org/10.1000/xyz``, ``http://dx.doi.org/…`` et un DOI
    nu. Le suffixe de version d'un préprint arXiv n'en est pas un : seuls les
    DOI ``10.xxxx/…`` sont retenus, ce qui exclut les identifiants des autres
    API.
    """
    text = str(value or "").strip()
    if not text:
        return None
    found = _DOI.search(text)
    if not found:
        return None
    doi = found.group("doi").strip().rstrip(".,;)")
    return doi or None


def open_access_url(payload: dict) -> str:
    """Meilleur lien libre d'une réponse Unpaywall, sinon ``""``.

    ``best_oa_location`` d'abord (l'API le classe déjà) ; les autres
    emplacements libres suivent, au cas où le meilleur serait inutilisable.
    """
    locations = []
    best = payload.get("best_oa_location")
    if isinstance(best, dict):
        locations.append(best)
    for location in payload.get("oa_locations") or []:
        if isinstance(location, dict) and location not in locations:
            locations.append(location)
    for location in locations:
        for key in ("url_for_landing_page", "url", "url_for_pdf"):
            candidate = str(location.get(key) or "").strip()
            if candidate and is_usable_url(candidate):
                return normalize_url(candidate)
    return ""


def retarget(hit: SearchHit, url: str) -> SearchHit:
    """Copie d'un hit avec l'URL libre (domaine recalculé, marques conservées).

    Les marques posées par l'orchestrateur (``partial`` pour un hit sauvé d'une
    étape coupée) suivent la copie : remplacer une URL ne doit pas changer le
    statut du résultat.
    """
    moved = SearchHit(
        title=hit.title,
        url=url,
        snippet=hit.snippet,
        engine=hit.engine,
        published=hit.published,
        query=hit.query,
        time_range=hit.time_range,
    )
    if getattr(hit, "partial", False):
        setattr(moved, "partial", True)
    return moved


class UnpaywallResolver(ApiProvider):
    """Résout un DOI en lien libre ; sans adresse de contact, il ne part pas."""

    name = "unpaywall"
    default_url = DEFAULT_UNPAYWALL_URL
    cache_prefix = "brained_unpaywall"

    def __init__(self, base_url: str = "", email: str = "", **kwargs):
        super().__init__(base_url, **kwargs)
        self.email = (email or "").strip()

    def endpoint(self, params: dict) -> str:
        """``…/v2/{doi}`` : le DOI est dans le **chemin**, pas en paramètre.

        Le ``/`` du DOI n'est pas encodé (``/v2/10.1038/nature12373``, la forme
        que documente Unpaywall) : un proxy qui décode mal ``%2F`` casserait
        l'appel. Le reste de l'identifiant est encodé normalement.
        """
        doi = str(params.get("_doi") or "")
        return f"{self.base_url.rstrip('/')}/{quote(doi, safe='/')}"

    def build_params(
        self,
        query: str,
        *,
        max_results: int = 1,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Adresse de contact et DOI ; ``_doi`` n'est pas envoyé en paramètre."""
        return {"_doi": doi_of(query) or "", "email": self.email}

    def parse_hits(self, payload: dict, query: str) -> list[SearchHit]:
        """Un hit si l'article a un lien libre, aucun sinon."""
        url = open_access_url(payload or {})
        if not url:
            return []
        return [
            SearchHit(
                title=str(payload.get("title") or query),
                url=url,
                snippet="",
                engine=self.name,
                published=str(payload.get("year") or "") or None,
                query=query,
            )
        ]

    async def resolve(self, doi: str) -> Optional[str]:
        """Lien libre d'un DOI, sinon ``None`` (jamais d'exception remontée)."""
        value = doi_of(doi) or ""
        if not value or not self.email:
            return None
        key = {"_doi": value, "email": self.email}
        cache = self._cache or _get_cache(self.cache_prefix, self._cache_ttl_s)
        cached = cache.get("resolve", key)
        if cached is not None:
            return str(cached.get("url") or "") or None
        try:
            payload = await self._fetch(key)
        except Exception as exc:
            # un DOI inconnu (404), une panne, un quota : le hit garde son URL
            logger.info("Unpaywall : %s non résolu (%s)", value, exc)
            return None
        url = open_access_url(payload if isinstance(payload, dict) else {})
        cache.set(
            "resolve",
            key,
            {"url": url or ""},
            ttl_s=self._cache_ttl(None, None) if url else NEGATIVE_CACHE_TTL_S,
        )
        return url or None

    async def search(self, query: str, **kwargs) -> list[SearchHit]:
        """Un DOI en entrée, son lien libre en sortie (pas de recherche par mots)."""
        url = await self.resolve(query)
        if not url:
            return []
        return [
            SearchHit(
                title=str(query),
                url=url,
                snippet="",
                engine=self.name,
                query=str(query),
            )
        ]
