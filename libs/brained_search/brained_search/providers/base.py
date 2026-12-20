"""Interface commune des fournisseurs de recherche Web (SearchProvider).

Une implémentation renvoie toujours des métadonnées normalisées :
titre, URL, extrait, date éventuelle, moteur, requête d'origine.
Changer de fournisseur (SearXNG, Brave API, Tavily, DuckDuckGo...) ne doit
jamais se faire silencieusement : la GUI affiche le fournisseur actif.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

from .. import usage

_TRACKING_PARAMS = re.compile(
    r"^(utm_.+|fbclid|gclid|mc_cid|mc_eid|ref|ref_src|igshid|_hsenc|_hsmi|vero_id)$",
    re.IGNORECASE,
)


@dataclass
class EngineReport:
    """État des moteurs d'une instance de métarecherche, tel qu'elle le dit.

    Une instance SearXNG signale elle-même les moteurs qu'elle n'a pas pu
    interroger (``unresponsive_engines``) : HTTP 403 « suspended_time=180 »
    pour un moteur bloqué, délai dépassé, captcha… Quand **tous** les moteurs
    demandés sont dans cet état, la requête revient vide en quelques
    centièmes de seconde, et sans ce signal l'appelant ne peut pas distinguer
    « aucun résultat » de « moteur indisponible ». C'est ce qui se produisait
    sur la catégorie ``arxiv`` : HTTP 403 sur le moteur, réponse vide,
    ``partial_errors`` vide.

    ``failed`` porte les couples (moteur, raison) dans l'ordre rapporté par
    l'instance ; ``requested`` la sélection effectivement demandée.
    """

    requested: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)

    def add(self, engines: list[tuple[str, str]]) -> None:
        """Ajoute des échecs sans doublon (premier couple vu gagne)."""
        seen = {e for e, _ in self.failed}
        for engine, reason in engines:
            if engine not in seen:
                seen.add(engine)
                self.failed.append((engine, reason))

    @property
    def failed_names(self) -> list[str]:
        return [e for e, _ in self.failed]

    def as_dicts(self) -> list[dict]:
        return [{"engine": e, "reason": r} for e, r in self.failed]

    def describe(self) -> str:
        """Phrase courte pour l'appelant (« moteur arxiv en échec : HTTP 403 »)."""
        parts = [f"{e} ({r})" if r else e for e, r in self.failed]
        return "moteur(s) en échec : " + ", ".join(parts)

    @property
    def all_failed(self) -> bool:
        """Vrai quand tous les moteurs demandés ont échoué."""
        return bool(self.requested) and set(self.requested) <= set(self.failed_names)


@dataclass
class SearchHit:
    """Un résultat de recherche brut, normalisé."""

    title: str
    url: str
    snippet: str = ""
    engine: str = ""
    published: Optional[str] = None  # date de publication si connue
    query: str = ""
    time_range: str = "any"  # période du groupe qui a ramené ce hit
    domain: str = field(default="", init=False)

    def __post_init__(self):
        self.url = normalize_url(self.url)
        self.domain = urlsplit(self.url).netloc.lower()


def normalize_url(url: str) -> str:
    """Normalisation canonique pour la déduplication : minuscules sur le host,
    suppression du fragment, des paramètres de tracking, du slash final."""
    url = (url or "").strip()
    if not url:
        return url
    parts = urlsplit(url)
    scheme = parts.scheme.lower() or "https"
    netloc = parts.netloc.lower()
    # retire userinfo
    if "@" in netloc:
        netloc = netloc.split("@", 1)[1]
    path = parts.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    query = "&".join(
        p
        for p in parts.query.split("&")
        if p and not _TRACKING_PARAMS.match(p.split("=", 1)[0])
    )
    return urlunsplit((scheme, netloc, path, query, ""))


def is_usable_url(url: str) -> bool:
    """URL absolue http(s) portant un hôte.

    Certains moteurs (brave notamment) renvoient des URL de redirection
    publicitaire du type ``http:///go/v1/…`` : sans hôte, elles ne sont ni
    scrapables ni citables et ne doivent pas consommer un emplacement d'URL.
    """
    parts = urlsplit(url or "")
    return parts.scheme in ("http", "https") and bool(parts.netloc)


#: Région d'une langue BCP 47 → code pays (``fr-CA`` → ``ca``).
_REGION = re.compile(r"^[A-Za-z]{2,3}-([A-Za-z]{2})$")


def primary_language(language: Optional[str]) -> Optional[str]:
    """``fr-CA`` → ``fr`` : le code de langue principal d'un ensemble."""
    if not language:
        return None
    return str(language).split("-")[0].strip().lower() or None


def country_of(language: Optional[str], default: str = "") -> Optional[str]:
    """Code pays déduit de la région d'une langue, sinon ``default``.

    Partagé par les fournisseurs qui envoient un pays au moteur (ReefAPI).
    """
    if language:
        found = _REGION.match(str(language).strip())
        if found:
            return found.group(1).lower()
    return (default or "").strip().lower() or None


#: Fenêtre en jours d'une fraîcheur de requête (``day``, ``week``, ``month``,
#: ``year``), pour les API bibliographiques qui filtrent par date de
#: publication au lieu de rendre un préréglage (OpenAlex, Semantic Scholar).
FRESHNESS_DAYS: dict[str, int] = {"day": 1, "week": 7, "month": 31, "year": 365}

#: TTL de cache borné par la fraîcheur demandée : une réponse « du jour » ne se
#: garde pas une demi-journée.
_FRESHNESS_TTL_S: dict[str, int] = {
    "day": 900,
    "week": 3600,
    "month": 3 * 3600,
    "year": 6 * 3600,
}


def freshness_since(
    freshness: Optional[str], today: Optional[date] = None
) -> Optional[str]:
    """Date de début (``AAAA-MM-JJ``) d'une fraîcheur de requête, sinon ``None``.

    ``any`` et une valeur inconnue ne filtrent rien : la recherche reste la plus
    large possible, jamais vide par erreur.
    """
    days = FRESHNESS_DAYS.get(str(freshness or "").strip().lower())
    if not days:
        return None
    reference = today or datetime.now(timezone.utc).date()
    return (reference - timedelta(days=days)).isoformat()


def freshness_cache_ttl(freshness: Optional[str]) -> Optional[int]:
    """TTL de cache d'une fraîcheur (mêmes fenêtres que SearXNG), sinon ``None``."""
    return _FRESHNESS_TTL_S.get(str(freshness or "").strip().lower())


class SearchProvider(ABC):
    """Fournisseur de recherche Web.

    Chaque sous-classe qui définit ``search`` est **comptée** (appels, échecs,
    durée cumulée) par :mod:`brained_search.usage` : c'est le compteur local qui
    manquait aux fournisseurs facturés. Le comptage est posé ici, une fois, pour
    qu'aucun appel ne puisse passer entre deux mesures — y compris depuis un
    fournisseur de plugin.
    """

    name: str = "abstract"

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        method = cls.__dict__.get("search")
        if method is None or getattr(method, "__counted__", False):
            return
        counted = usage.counted(getattr(cls, "name", ""), method)
        cls.search = counted  # type: ignore[assignment]

    @abstractmethod
    async def search(
        self,
        query: str,
        *,
        max_results: int = 20,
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
        """Recherche ``query`` et renvoie des résultats normalisés (dédupliqués).

        ``engines`` / ``categories`` / ``safesearch`` surchargent la
        configuration du service quand le fournisseur les accepte ;
        ``include_domains`` / ``exclude_domains`` sont transmis aux API qui
        savent filtrer par domaine (LangSearch) et ignorés par les autres — le
        filtrage par domaine de la présélection d'URL reste appliqué dans tous
        les cas. ``use_cache=False`` court-circuite le cache de recherche.
        """
        ...
