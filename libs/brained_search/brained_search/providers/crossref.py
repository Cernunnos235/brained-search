"""Crossref (``api.crossref.org/works``) : les DOI et leurs métadonnées.

Crossref est le registre des DOI : chaque article, acte, chapitre ou jeu de
données déposé par un éditeur y porte un enregistrement (titre, résumé, date,
revue, URL de la page éditeur). L'API est **gratuite, sans clé** ; un ``mailto``
place les appels dans la file « polie » du fournisseur, qui va plus vite et
bloque moins que la file anonyme.

Ce que le fournisseur envoie, et pourquoi :

- ``query`` : la recherche plein texte sur les métadonnées (titre, auteurs,
  revue, résumé). C'est le seul champ qui accepte des mots-clés.
- ``rows`` : le nombre de résultats, borné à 100.
- ``filter=from-pub-date:`` pour la fraîcheur demandée (Crossref ne connaît pas
  de préréglage « semaine » : c'est une date de début, comme pour OpenAlex).
- **pas de ``select``** : un champ non sélectionnable fait répondre ``400`` à
  l'API, et le nombre de lignes demandé reste petit — la requête complète est
  plus robuste que la requête amaigrie.
- le **résumé Crossref est du JATS** (``<jats:p>``, ``<jats:italic>``) : les
  balises sont retirées, sinon l'extrait envoyé à sel_LLM est du balisage.

Le nom ``crossref`` est aussi celui d'un moteur SearXNG, présent dans les
listes de sources des catégories scientifiques : l'API le **remplace**, et le
moteur la relaie quand elle échoue ou ne rend rien (``categories.API_ENGINE_RELAYS``).
Crossref indexe toutes les langues : le routage ne le restreint pas.
"""

from __future__ import annotations

import re
from typing import Optional

from ..config import DEFAULT_CROSSREF_URL
from .api_base import ApiProvider, clip
from .base import SearchHit, freshness_since, is_usable_url, normalize_url

#: ``rows`` de l'API : 1000 au maximum ; 100 suffit à la présélection.
MAX_ROWS = 100
DEFAULT_ROWS = 10

#: Balises JATS des résumés Crossref (``<jats:p>``, ``<jats:italic>``, liens).
_MARKUP = re.compile(r"<[^>]+>")


def strip_markup(text: str) -> str:
    """Résumé JATS → texte : les balises tombent, les mots restent."""
    return " ".join(_MARKUP.sub(" ", str(text or "")).split())


def _first(value) -> str:
    """Première valeur d'un champ Crossref (les titres sont des listes)."""
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else ""
    return str(value or "")


def _date_of(item: dict) -> Optional[str]:
    """Date de publication ``AAAA-MM-JJ`` d'un enregistrement.

    ``issued`` est la date de publication éditoriale ; ``published-print`` et
    ``published-online`` la précisent. ``date-parts`` peut ne donner que
    l'année, ce qui reste une date utilisable par la présélection.
    """
    for field in ("published-print", "published-online", "issued", "created"):
        block = item.get(field) or {}
        parts = (block.get("date-parts") or [[]])[0] if isinstance(block, dict) else []
        values = [str(part) for part in (parts or []) if str(part or "").strip()]
        if values:
            return "-".join(values)
    return None


def _item_url(item: dict) -> str:
    """URL citable : page de l'éditeur (``URL``), puis ``doi.org``.

    La page éditeur est scrapable (titre, auteurs, résumé) ; ``doi.org`` est
    l'identifiant stable qui y redirige et sert de dernier recours.
    """
    doi = str(item.get("DOI") or "").strip()
    candidates = [item.get("URL"), f"https://doi.org/{doi}" if doi else ""]
    for candidate in candidates:
        url = normalize_url(str(candidate or ""))
        if url and is_usable_url(url):
            return url
    return ""


def parse_hits(payload: dict, query: str) -> list[SearchHit]:
    """Résultats d'une réponse ``/works`` (``message.items``), normalisés."""
    message = payload.get("message") or {}
    items = message.get("items") or []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        url = _item_url(item)
        if not url or url in seen:
            continue
        seen.add(url)
        title = strip_markup(_first(item.get("title")))
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=clip(strip_markup(str(item.get("abstract") or ""))) or title,
                engine="crossref",
                published=_date_of(item),
                query=query,
            )
        )
    return hits


class CrossrefProvider(ApiProvider):
    """Interroge l'API Crossref et renvoie des résultats normalisés."""

    name = "crossref"
    default_url = DEFAULT_CROSSREF_URL
    default_results = DEFAULT_ROWS
    max_results_cap = MAX_ROWS
    cache_prefix = "brained_crossref"

    def __init__(self, base_url: str = "", mailto: str = "", **kwargs):
        super().__init__(base_url, **kwargs)
        self.mailto = (mailto or "").strip()

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        """Enregistrements de la réponse, normalisés (voir :func:`parse_hits`)."""
        return parse_hits(payload, query)

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_ROWS,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres de l'API : requête, nombre de lignes, filtres renseignés.

        ``language`` n'a pas d'équivalent côté Crossref (l'index est multilingue
        et n'expose pas de filtre de langue dans sa recherche) : il n'est pas
        envoyé.
        """
        params: dict = {
            "query": query,
            "rows": self.results_count(max_results),
        }
        since = freshness_since(freshness)
        if since:
            params["filter"] = f"from-pub-date:{since}"
        if self.mailto:
            params["mailto"] = self.mailto
        return params
