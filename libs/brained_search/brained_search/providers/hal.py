"""HAL (``api.archives-ouvertes.fr/search/``) : l'archive ouverte française.

HAL indexe les publications déposées par les laboratoires et les auteurs
français (articles, thèses, actes, rapports), avec le **texte intégral** quand
il est autorisé. L'API est un Solr public : **gratuit, sans clé**, et il n'y a
donc aucun quota à arbitrer — seulement un appel parallèle de plus.

Ce que le fournisseur envoie, et pourquoi :

- ``q`` : la requête telle quelle. HAL interroge tous les champs indexés
  (titre, résumé, texte intégral, auteurs) ; restreindre à ``title_t``
  rendrait l'ensemble muet sur une recherche par sujet.
- ``fl`` : les sept champs utiles seulement. Un document HAL complet porte les
  affiliations, les classifications, les financements ; la présélection d'URL
  ne lit que titre, extrait, date et lien.
- ``fq=language_s:`` pour la langue de l'ensemble, **sans repli** : HAL est
  multilingue et une langue peu déposée (``ja``) vide la réponse — c'est le
  routage (``routing.ENGINE_LANGUAGES``) qui décide de l'interroger, et une
  réponse vide laisse simplement les autres fournisseurs répondre.
- ``fq=producedDateY_i:[AAAA TO *]`` pour la fraîcheur, et ``sort`` par date
  décroissante quand elle est demandée : **une** requête, pas deux.

Le nom ``hal`` n'existe pas comme moteur SearXNG : il n'y a donc pas de
relais d'instance (``categories.API_ENGINE_RELAYS`` laisse la valeur vide), et
un échec de l'API est nommé tel quel dans la trace.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Optional

from ..config import DEFAULT_HAL_URL
from .api_base import ApiProvider, clip
from .base import FRESHNESS_DAYS, SearchHit, is_usable_url, normalize_url

#: Champs demandés à Solr (``fl``) : titre, page HAL, résumé, date, DOI, type.
SELECT_FIELDS = (
    "title_s",
    "uri_s",
    "abstract_s",
    "producedDateY_i",
    "publicationDate_s",
    "doiId_s",
    "docType_s",
    "language_s",
)

#: ``rows`` de l'API : 100 au maximum pour une requête publique.
MAX_ROWS = 100
DEFAULT_ROWS = 10


def language_filter(language: Optional[str]) -> Optional[str]:
    """Code de langue pour ``fq=language_s:`` (``fr-CA`` → ``fr``).

    HAL indexe la langue du dépôt en ISO 639-1 : une langue plus longue est
    ramenée à sa langue de base, et un code hors format n'est pas envoyé du
    tout plutôt que de vider la réponse.
    """
    code = str(language or "").strip().replace("_", "-").split("-")[0].lower()
    return code if len(code) == 2 and code.isalpha() else None


def since_year(freshness: Optional[str], today: Optional[date] = None) -> Optional[int]:
    """Année de début d'une fraîcheur de requête, sinon ``None``.

    ``producedDateY_i`` est un entier : le filtre de HAL se donne en années, pas
    en jours. ``any`` et une valeur inconnue ne filtrent rien.
    """
    days = FRESHNESS_DAYS.get(str(freshness or "").strip().lower())
    if not days:
        return None
    reference = today or datetime.now(timezone.utc).date()
    return (reference - timedelta(days=days)).year


def _first(value) -> str:
    """Première valeur d'un champ Solr multivalué (HAL rend des listes)."""
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else ""
    return str(value or "")


def _doc_url(doc: dict) -> str:
    """URL citable d'un dépôt : page HAL, puis DOI.

    La page ``hal.science`` est préférée : elle est scrapable (titre, auteurs,
    résumé, lien vers le texte intégral) et c'est la notice de référence. Le DOI
    est le dernier recours, il redirige vers l'éditeur.
    """
    doi = str(doc.get("doiId_s") or "").strip()
    candidates = [doc.get("uri_s"), f"https://doi.org/{doi}" if doi else ""]
    for candidate in candidates:
        url = normalize_url(str(candidate or ""))
        if url and is_usable_url(url):
            return url
    return ""


def parse_hits(payload: dict, query: str) -> list[SearchHit]:
    """Résultats d'une réponse Solr (``response.docs``), normalisés."""
    response = payload.get("response") or {}
    docs = response.get("docs") or []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        url = _doc_url(doc)
        if not url or url in seen:
            continue
        seen.add(url)
        title = _first(doc.get("title_s")).strip()
        published = str(doc.get("publicationDate_s") or "")[:10] or None
        if not published and doc.get("producedDateY_i"):
            published = str(doc.get("producedDateY_i"))
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=clip(_first(doc.get("abstract_s"))) or title,
                engine="hal",
                published=published,
                query=query,
            )
        )
    return hits


class HalProvider(ApiProvider):
    """Interroge l'API Solr de HAL et renvoie des résultats normalisés."""

    name = "hal"
    default_url = DEFAULT_HAL_URL
    default_results = DEFAULT_ROWS
    max_results_cap = MAX_ROWS
    cache_prefix = "brained_hal"

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        """Documents Solr de la réponse, normalisés (voir :func:`parse_hits`)."""
        return parse_hits(payload, query)

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_ROWS,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres Solr : ``q``, ``rows``, ``fl``, puis les filtres renseignés."""
        params: dict = {
            "q": query,
            "rows": self.results_count(max_results),
            "fl": ",".join(SELECT_FIELDS),
            "wt": "json",
        }
        filters = []
        year = since_year(freshness)
        if year:
            filters.append(f"producedDateY_i:[{year} TO *]")
        code = language_filter(language)
        if code:
            filters.append(f"language_s:{code}")
        if filters:
            # Solr accepte ``fq`` répété : httpx sérialise une liste ainsi
            params["fq"] = filters
        if year:
            # fraîcheur demandée : la date passe devant le score
            params["sort"] = "producedDateY_i desc"
        return params
