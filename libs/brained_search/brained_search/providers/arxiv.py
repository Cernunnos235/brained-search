"""arXiv (``export.arxiv.org/api/query``) : les préprints, sans clé.

arXiv est le dépôt de référence des préprints en physique, mathématiques et
informatique. Son API est **gratuite, sans clé**, et rend de l'**Atom/XML** —
d'où le seul fournisseur du paquet qui ne décode pas du JSON.

Ce que le module prend en compte, et qui n'est pas évident :

- **la syntaxe de requête n'est pas du texte libre** : ``search_query`` attend
  des expressions à champ (``all:``, ``ti:``, ``cat:``) reliées par les
  opérateurs booléens. Un mot-clé envoyé tel quel est interprété par le
  analyseur d'arXiv, qui peut répondre une erreur ou une recherche vide. Les
  mots sont donc **cités** et reliés par ``AND`` (``all:"retrieval" AND
  all:"hybride"``), et seuls les six premiers termes sont envoyés : au-delà,
  l'expression devient plus restrictive que la recherche demandée.
- **il n'y a pas de filtre de date** : la fraîcheur ne peut pas restreindre la
  requête. Quand elle est demandée, le tri passe à ``submittedDate``
  décroissant — les travaux récents arrivent en tête, ce qui est l'intention
  utile de « cette semaine », sans mentir sur ce qui a été filtré.
- **l'URL d'un préprint porte une version** (``/abs/2401.01234v2``) : la même
  publication change d'URL à chaque dépôt. La version est retirée pour que la
  déduplication (par URL) reconnaisse un préprint déjà reçu par un autre
  fournisseur.
- **politesse** : arXiv demande de ne pas dépasser une requête toutes les trois
  secondes. La recherche envoie une requête par ensemble de mots-clés, en
  parallèle ; le cache évite les répétitions et le plafond de l'étape coupe un
  appel trop lent. C'est un index **anglophone** : ``routing.py`` ne
  l'interroge que pour une langue qu'il sert (``ENGINE_LANGUAGES``), et le
  moteur SearXNG homonyme le relaie quand l'API échoue.
"""

from __future__ import annotations

import re
from typing import Optional
from xml.etree import ElementTree

from ..config import DEFAULT_ARXIV_URL
from .api_base import ApiProvider, clip
from .base import SearchHit, normalize_url

#: Espace de noms Atom des réponses d'arXiv.
_ATOM = "{http://www.w3.org/2005/Atom}"

#: ``max_results`` de l'API : 2000 au maximum, mais la politesse du service
#: (une requête toutes les trois secondes) et la présélection d'URL rendent
#: inutile d'aller au-delà d'une centaine.
MAX_RESULTS = 100
DEFAULT_RESULTS = 10

#: Nombre de termes envoyés dans l'expression : au-delà, la conjonction est
#: plus restrictive que la recherche demandée.
MAX_TERMS = 6

#: ``/abs/2401.01234v2`` → ``/abs/2401.01234`` (voir le module).
_VERSION = re.compile(r"^(?P<base>.+?)v\d+$")


def search_query(query: str) -> str:
    """Expression ``search_query`` d'un ensemble de mots-clés.

    Chaque terme est cité et relié par ``AND`` : c'est la syntaxe documentée par
    arXiv, et la citation empêche l'analyseur d'interpréter un mot comme un
    opérateur. Un texte sans terme exploitable (ponctuation seule) part tel quel
    dans ``all:``.
    """
    terms = [
        term for term in re.split(r"\s+", str(query or "").strip()) if len(term) > 1
    ][:MAX_TERMS]
    if not terms:
        return "all:" + str(query or "").strip()
    return " AND ".join(f'all:"{term}"' for term in terms)


def _text(entry: ElementTree.Element, tag: str) -> str:
    """Texte d'une balise Atom, sur une ligne (arXiv rend des retours chariot)."""
    value = entry.findtext(f"{_ATOM}{tag}") or ""
    return " ".join(value.split())


def _entry_url(entry: ElementTree.Element) -> str:
    """URL citable d'un préprint : lien ``alternate``, sinon identifiant.

    L'identifiant Atom (``http://arxiv.org/abs/…v2``) est toujours présent ; le
    lien ``alternate`` est la page publique. Les deux sont ramenés en ``https``
    et la version est retirée : c'est le même préprint, donc la même URL pour
    la déduplication.
    """
    candidates = []
    for link in entry.findall(f"{_ATOM}link"):
        if str(link.get("rel") or "") == "alternate":
            candidates.append(link.get("href") or "")
    candidates.append(entry.findtext(f"{_ATOM}id") or "")
    for candidate in candidates:
        url = str(candidate or "").strip()
        if not url:
            continue
        url = re.sub(r"^http://", "https://", url)
        found = _VERSION.match(url)
        if found:
            url = found.group("base")
        return normalize_url(url)
    return ""


def parse_hits(payload: str, query: str) -> list[SearchHit]:
    """Entrées d'une réponse Atom, normalisées et dédupliquées."""
    try:
        root = ElementTree.fromstring(payload)
    except ElementTree.ParseError:
        # une réponse illisible (page d'erreur XML) ne doit pas lever : l'appel
        # est traité comme muet, le relais SearXNG prend la suite
        return []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for entry in root.findall(f"{_ATOM}entry"):
        url = _entry_url(entry)
        if not url or url in seen:
            continue
        seen.add(url)
        title = _text(entry, "title")
        published = _text(entry, "published")[:10] or None
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=clip(_text(entry, "summary")) or title,
                engine="arxiv",
                published=published,
                query=query,
            )
        )
    return hits


class ArxivProvider(ApiProvider):
    """Interroge l'API Atom d'arXiv et renvoie des résultats normalisés."""

    name = "arxiv"
    default_url = DEFAULT_ARXIV_URL
    default_results = DEFAULT_RESULTS
    max_results_cap = MAX_RESULTS
    cache_prefix = "brained_arxiv"

    def headers(self) -> dict:
        return {"Accept": "application/atom+xml"}

    def decode(self, resp):
        """Corps Atom en texte (``parse_hits`` le découpe)."""
        return resp.text or ""

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        """Entrées Atom de la réponse, normalisées (voir :func:`parse_hits`)."""
        return parse_hits(payload, query)

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_RESULTS,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres de l'API : expression, fenêtre (0, N) et tri.

        ``language`` n'a pas d'équivalent (index anglophone) : il n'est envoyé
        nulle part, c'est ``routing.py`` qui décide d'interroger l'API ou non.
        """
        fresh = str(freshness or "").strip().lower() not in ("", "any")
        return {
            "search_query": search_query(query),
            "start": 0,
            "max_results": self.results_count(max_results),
            "sortBy": "submittedDate" if fresh else "relevance",
            "sortOrder": "descending",
        }
