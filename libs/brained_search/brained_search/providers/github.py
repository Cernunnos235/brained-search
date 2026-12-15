"""API GitHub (``api.github.com/search``) : les dépôts qui répondent à un sujet.

L'API de recherche de GitHub rend les dépôts publics qui correspondent à une
requête, avec leur description, leur langage, leurs étoiles et leur dernière
poussée : c'est la source primaire d'un sujet de code (le dépôt officiel, sa
documentation, son changelog), là où un moteur d'actualité rend des articles
qui le commentent.

Deux particularités, qui expliquent la forme du module :

- **GitHub exige un ``User-Agent``** et rend du JSON versionné
  (``X-GitHub-Api-Version``) ; sans en-tête, l'API répond ``403`` ;
- **le quota est par adresse IP** : 10 requêtes par minute sans jeton, 30 avec
  un jeton personnel (``BRAINED_GITHUB_TOKEN``). Un dépassement rend ``403``
  avec ``API rate limit exceeded`` — c'est une erreur nommée, pas un résultat
  vide, et le relais SearXNG la couvre (``categories.API_ENGINE_RELAYS``).

``freshness_since`` devient un qualificatif de requête (``pushed:>=AAAA-MM-JJ``)
plutôt qu'un tri : la recherche GitHub n'a pas de filtre de date, seulement des
qualificatifs, et un dépôt poussé récemment est le signal utile.

Le nom ``github`` est aussi celui du moteur SearXNG des catégories ``it``,
``cybersecurity`` et ``coding`` : l'API le **remplace**, et le moteur la relaie
quand elle échoue.

**Recherche de code** (``github_code``) : la seconde recherche de GitHub rend
les **fichiers** des dépôts (``name``, ``path``, ``html_url``, ``repository``),
là où celle des dépôts ne rend que le dépôt. Trois différences de contrat :

- elle **exige un jeton** (``401 Requires authentication`` sans lui), donc son
  fournisseur n'est construit que si ``GITHUB_TOKEN`` est configuré ;
- elle est limitée à **10 requêtes par minute** : le routage ne l'interroge que
  pour le **premier** ensemble de mots-clés (``categories.dispatch``) ;
- l'en-tête ``application/vnd.github.text-match+json`` ajoute ``text_matches``,
  dont le ``fragment`` devient l'extrait du résultat.

Aucun moteur SearXNG ne porte le nom ``github_code`` : le fournisseur est servi
seul, et un dépassement de quota (``403``) est une erreur **nommée**, rapportée
par le chemin d'erreur partielle de l'orchestrateur.
"""

from __future__ import annotations

from typing import Optional

from ..config import DEFAULT_GITHUB_URL
from .api_base import ApiProvider, clip
from .base import SearchHit, freshness_since, is_usable_url, normalize_url

#: ``per_page`` de la recherche : 100 au maximum, 10 par défaut.
MAX_PER_PAGE = 100
DEFAULT_PER_PAGE = 10

#: Version d'API demandée (GitHub refuse une version inconnue).
API_VERSION = "2022-11-28"

#: En-tête qui fait rendre ``text_matches`` (le fragment du passage trouvé).
TEXT_MATCH_ACCEPT = "application/vnd.github.text-match+json"


def code_url(base_url: str) -> str:
    """URL de la recherche de **code** : le même ``/search`` que les dépôts.

    ``GITHUB_URL`` désigne la recherche de dépôts
    (``https://api.github.com/search/repositories``) ; seul le dernier segment
    change, l'hôte et le jeton restent les mêmes.
    """
    base = str(base_url or DEFAULT_GITHUB_URL).rstrip("/")
    return base.rsplit("/", 1)[0] + "/code"


def parse_hits(payload: dict, query: str) -> list[SearchHit]:
    """Dépôts d'une réponse ``/search/repositories`` (``items``), normalisés."""
    items = (payload or {}).get("items") or []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        url = normalize_url(str(item.get("html_url") or ""))
        if not url or url in seen or not is_usable_url(url):
            continue
        seen.add(url)
        name = str(item.get("full_name") or item.get("name") or "").strip()
        facts = []
        description = str(item.get("description") or "").strip()
        if description:
            facts.append(description)
        language = str(item.get("language") or "").strip()
        if language:
            facts.append(f"({language})")
        stars = item.get("stargazers_count")
        if stars not in (None, ""):
            facts.append(f"{stars} ★")
        published = str(item.get("pushed_at") or item.get("updated_at") or "").strip()
        hits.append(
            SearchHit(
                title=name or url,
                url=url,
                snippet=clip(" — ".join(facts)) or name,
                engine="github",
                published=published[:10] or None,
                query=query,
            )
        )
    return hits


def parse_code_hits(payload: dict, query: str) -> list[SearchHit]:
    """Fichiers d'une réponse ``/search/code`` (``items``), normalisés.

    Le titre nomme ``<propriétaire>/<dépôt>: <chemin>`` et l'extrait le
    ``fragment`` du premier ``text_matches`` ; sans lui, le chemin et le dépôt
    suffisent à présélectionner le fichier. La date est absente : un résultat de
    code n'en porte pas.
    """
    items = (payload or {}).get("items") or []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        url = normalize_url(str(item.get("html_url") or ""))
        if not url or url in seen or not is_usable_url(url):
            continue
        seen.add(url)
        path = str(item.get("path") or "").strip()
        repository = item.get("repository") or {}
        repo = str(repository.get("full_name") or repository.get("name") or "").strip()
        fragment = ""
        for match in item.get("text_matches") or []:
            if isinstance(match, dict) and str(match.get("fragment") or "").strip():
                fragment = str(match["fragment"])
                break
        title = f"{repo}: {path}" if repo else path
        facts = f"{path} — {repo}" if path and repo else path
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=clip(fragment) or facts or title,
                engine="github_code",
                query=query,
            )
        )
    return hits


class GitHubProvider(ApiProvider):
    """Interroge la recherche de dépôts de GitHub."""

    name = "github"
    default_url = DEFAULT_GITHUB_URL
    default_results = DEFAULT_PER_PAGE
    max_results_cap = MAX_PER_PAGE
    cache_prefix = "brained_github"

    def __init__(self, base_url: str = "", token: str = "", **kwargs):
        super().__init__(base_url, **kwargs)
        self.token = (token or "").strip()

    def headers(self) -> dict:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "brained-search",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_PER_PAGE,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres de la recherche : requête, nombre de dépôts, fraîcheur.

        ``language`` n'est pas un filtre de l'API de recherche (elle accepte un
        qualificatif ``language:`` dans la requête, pas un paramètre) : il n'est
        pas envoyé.
        """
        text = " ".join(str(query or "").split())
        since = freshness_since(freshness)
        if since:
            text = f"{text} pushed:>={since}".strip()
        return {"q": text, "per_page": self.results_count(max_results)}

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        return parse_hits(payload, query)


class GitHubCodeProvider(GitHubProvider):
    """Interroge la recherche de **code** de GitHub (fichiers des dépôts).

    Même hôte, même jeton et mêmes en-têtes que :class:`GitHubProvider` ; seuls
    changent l'URL (``/search/code``), l'en-tête ``Accept`` (qui fait rendre
    ``text_matches``), les paramètres (pas de qualificatif de fraîcheur : la
    recherche de code n'a pas de date de publication) et la réponse.
    """

    name = "github_code"
    cache_prefix = "brained_github_code"

    def __init__(self, base_url: str = "", token: str = "", **kwargs):
        # ``base_url`` est celle des dépôts (``GITHUB_URL``) : le chemin de la
        # recherche de code s'en déduit, aucun réglage de plus.
        super().__init__(base_url=code_url(base_url), token=token, **kwargs)

    def headers(self) -> dict:
        headers = super().headers()
        headers["Accept"] = TEXT_MATCH_ACCEPT
        return headers

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_PER_PAGE,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres de la recherche : les mots de l'ensemble, les fichiers."""
        return {
            "q": " ".join(str(query or "").split()),
            "per_page": self.results_count(max_results),
        }

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        return parse_code_hits(payload, query)
