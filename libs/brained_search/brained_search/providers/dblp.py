"""DBLP (``dblp.org/search/publ/api``) : la bibliographie de l'informatique.

DBLP recense les publications des grandes conférences et revues
d'informatique — l'index de référence pour savoir ce qui a été publié, où, et
par qui. L'API est **gratuite, sans clé** ; elle demande en revanche de la
**politesse** (de l'ordre d'une requête par seconde) et répond du JSON avec
``format=json``.

Ce que le module prend en compte :

- **la forme de la réponse varie avec le nombre de résultats** : ``hits.hit``
  est une liste dès qu'il y a plusieurs publications, un objet quand il n'y en
  a qu'une, et absent quand il n'y en a aucune. Les trois cas sont traités —
  sinon une recherche à un seul résultat lève une exception pour rien.
- **les titres portent un point final** (``"Hybrid retrieval."``), que DBLP
  ajoute lui-même : il est retiré, le titre sert aussi d'extrait de repli.
- **le résultat n'a pas toujours d'extrait** : il n'y a pas de résumé dans
  l'API. L'extrait envoyé à sel_LLM est donc composé des **auteurs, du lieu et
  de l'année**, ce qui est exactement ce qui distingue deux publications de
  même titre.
- **l'URL citable** est ``ee`` (lien vers l'édition électronique : éditeur,
  DOI, parfois le PDF), puis ``doi.org``, puis la notice DBLP elle-même. La
  notice est le dernier recours : elle est stable, mais ne porte pas le texte.
- l'index est **anglophone** (informatique internationale) : ``routing.py`` ne
  l'interroge que pour un ensemble en anglais. Aucun moteur SearXNG ne porte ce
  nom, donc pas de relais d'instance : un échec est nommé tel quel ;
- **mesuré ici (2026-12-05)** : DBLP est passé derrière un contrôle anti-robot
  (Anubis, réponse ``202`` et une page HTML « Making sure you're not a bot! »)
  au lieu de rendre son JSON. Ce n'est pas une panne de l'API mais un contrôle
  d'accès : le message le dit explicitement au lieu de laisser un
  ``JSONDecodeError`` nu, et l'appel n'est pas rejoué. L'API reste branchée et
  fonctionne depuis une adresse qui passe ce contrôle ; ``BRAINED_DBLP_ENABLED=false``
  la retire de la recherche.
"""

from __future__ import annotations

from typing import Optional

from ..config import DEFAULT_DBLP_URL
from .api_base import ApiProvider, clip
from .base import SearchHit, is_usable_url, normalize_url

#: ``h`` de l'API : 1000 au maximum ; 100 suffit à la présélection.
MAX_HITS = 100
DEFAULT_HITS = 10


def _as_list(value) -> list:
    """Valeur DBLP (liste, objet ou absence) → liste."""
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _authors(info: dict) -> str:
    """Auteurs d'une notice, sur une ligne (``author`` est une liste d'objets)."""
    names = []
    for author in _as_list((info.get("authors") or {}).get("author")):
        text = author.get("text") if isinstance(author, dict) else author
        name = " ".join(str(text or "").split())
        if name:
            names.append(name)
    return ", ".join(names)


def _info_url(info: dict) -> str:
    """URL citable : édition électronique, DOI, puis notice DBLP."""
    doi = str(info.get("doi") or "").strip()
    candidates = [
        info.get("ee"),
        f"https://doi.org/{doi}" if doi else "",
        info.get("url"),
    ]
    for candidate in candidates:
        url = normalize_url(str(candidate or ""))
        if url and is_usable_url(url):
            return url
    return ""


def parse_hits(payload: dict, query: str) -> list[SearchHit]:
    """Résultats d'une réponse ``/search/publ/api``, normalisés."""
    result = payload.get("result") or {}
    hits_block = result.get("hits") or {}
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for entry in _as_list(hits_block.get("hit")):
        info = (entry or {}).get("info") if isinstance(entry, dict) else None
        if not isinstance(info, dict):
            continue
        url = _info_url(info)
        if not url or url in seen:
            continue
        seen.add(url)
        title = " ".join(str(info.get("title") or "").split()).rstrip(".").strip()
        where = " ".join(
            str(part or "").strip()
            for part in (info.get("venue"), info.get("year"))
            if str(part or "").strip()
        )
        snippet = ", ".join(part for part in (_authors(info), where) if part)
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=clip(snippet) or title,
                engine="dblp",
                published=str(info.get("year") or "") or None,
                query=query,
            )
        )
    return hits


class DblpProvider(ApiProvider):
    """Interroge l'API de DBLP et renvoie des résultats normalisés."""

    name = "dblp"
    default_url = DEFAULT_DBLP_URL
    default_results = DEFAULT_HITS
    max_results_cap = MAX_HITS
    cache_prefix = "brained_dblp"

    def decode(self, resp):
        """Corps JSON de DBLP ; une page anti-robot est nommée comme telle.

        Une page HTML (contrôle Anubis, réponse ``202``) n'est pas une panne de
        l'API mais un refus d'accès : un message qui le dit vaut mieux qu'un
        ``JSONDecodeError`` nu dans la trace, et l'appel n'est pas rejoué.
        """
        try:
            return resp.json()
        except ValueError:
            content_type = str(resp.headers.get("content-type") or "")
            if resp.status_code == 202 or "text/html" in content_type:
                raise RuntimeError(
                    "dblp: page anti-robot (Anubis) au lieu du JSON — index "
                    "indisponible depuis cette adresse"
                ) from None
            raise RuntimeError(
                f"dblp: réponse illisible (HTTP {resp.status_code})"
            ) from None

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        """Notices de la réponse, normalisées (voir :func:`parse_hits`)."""
        return parse_hits(payload, query)

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_HITS,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres de l'API : mots-clés, format JSON, nombre de notices.

        L'API n'a **ni filtre de date ni filtre de langue** : la fraîcheur n'est
        pas transmise (les notices récentes sortent d'elles-mêmes en tête sur
        une recherche par sujet) et la langue est celle de l'index, décidée par
        ``routing.py``.
        """
        return {
            "q": query,
            "format": "json",
            "h": self.results_count(max_results),
        }
