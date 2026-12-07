"""API Stack Exchange (``api.stackexchange.com``) : les questions d'un site.

L'API officielle rend les questions d'un site du réseau Stack Exchange —
Stack Overflow pour l'informatique, mais aussi Server Fault, Super User,
Ask Ubuntu… — avec leur titre, leur lien, leur corps et leur date. Elle est
**gratuite et sans clé** ; une clé (``BRAINED_STACKEXCHANGE_API_KEY``)
n'ajoute qu'un quota propre, et l'API annonce elle-même son état :

- ``quota_remaining`` : le quota restant pour l'adresse IP (300 requêtes par
  jour sans clé, partagées par tous les utilisateurs de la machine) ;
- ``backoff`` : délai, en secondes, pendant lequel **aucun** appel ne doit
  partir. Insister ne rend pas la main plus vite et peut faire bannir
  l'adresse : le fournisseur se met donc en veille et le dit (même mécanique
  que le cooldown de Semantic Scholar, §4.36).

Le corps d'une question est du **Markdown rendu en HTML** : les balises sont
retirées avant l'extrait (``api_base.html_to_text``), sinon sel_LLM lit du
balisage.

``q`` exige **tous** les mots de la requête : un ensemble de cinq mots-clés
peut donc revenir vide alors que le sujet existe. C'est prévu — le moteur
SearXNG ``stackoverflow`` relaie une API qui ne rend rien
(:meth:`orchestrator._api_then_searxng`), sans requête en double quand elle
répond.

Le nom du fournisseur est ``stackoverflow`` — c'est **aussi** le nom du moteur
SearXNG des listes de sources des catégories ``it``, ``cybersecurity`` et
``coding``. L'API le remplace (aucun doublon), et le moteur la relaie quand
elle échoue ou se tait (``categories.API_ENGINE_RELAYS``).
"""

from __future__ import annotations

import html
import time
from datetime import datetime, timezone
from typing import Optional

from ..config import DEFAULT_STACKEXCHANGE_URL
from .api_base import ApiProvider, html_to_text
from .base import SearchHit, normalize_url

#: Site du réseau interrogé par défaut : Stack Overflow est le site de
#: l'informatique, les autres (Server Fault, Super User…) se règlent par
#: ``BRAINED_STACKEXCHANGE_SITE``.
DEFAULT_SITE = "stackoverflow"

#: Plafond de l'API pour ``pagesize`` : 100.
MAX_PAGESIZE = 100
DEFAULT_PAGESIZE = 10

#: Veille appliquée quand l'API signale ``quota_remaining: 0`` sans ``backoff``.
DEFAULT_COOLDOWN_S = 900.0

#: Veille par site : ``site`` → instant (``time.monotonic``) de reprise.
_cooldown_until: dict[str, float] = {}


def _published(item: dict) -> Optional[str]:
    """Date de création (``creation_date``, unix) → ``AAAA-MM-JJ``."""
    stamp = item.get("creation_date")
    try:
        return datetime.fromtimestamp(int(stamp), timezone.utc).date().isoformat()
    except (TypeError, ValueError, OSError):
        return None


def parse_hits(payload: dict, query: str) -> list[SearchHit]:
    """Questions d'une réponse ``/search/advanced`` (``items``), normalisées."""
    items = (payload or {}).get("items") or []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        url = normalize_url(str(item.get("link") or ""))
        if not url or url in seen:
            continue
        seen.add(url)
        title = html.unescape(str(item.get("title") or "")).strip()
        excerpt = html_to_text(str(item.get("body") or ""))
        score = item.get("score")
        if score not in (None, "") and not item.get("is_answered", True):
            excerpt = f"{excerpt} (score {score})".strip()
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=excerpt or title,
                engine="stackoverflow",
                published=_published(item),
                query=query,
            )
        )
    return hits


class StackExchangeProvider(ApiProvider):
    """Interroge l'API Stack Exchange pour un site du réseau."""

    name = "stackoverflow"
    default_url = DEFAULT_STACKEXCHANGE_URL
    default_results = DEFAULT_PAGESIZE
    max_results_cap = MAX_PAGESIZE
    cache_prefix = "brained_stackexchange"

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        site: str = DEFAULT_SITE,
        cooldown_s: float = DEFAULT_COOLDOWN_S,
        **kwargs,
    ):
        super().__init__(base_url, **kwargs)
        self.api_key = (api_key or "").strip()
        self.site = (site or DEFAULT_SITE).strip().lower() or DEFAULT_SITE
        self.cooldown_s = max(0.0, float(cooldown_s))

    def headers(self) -> dict:
        return {"Accept": "application/json", "Accept-Encoding": "gzip, deflate"}

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_PAGESIZE,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres de l'API : requête, site, nombre de résultats.

        ``language`` n'a pas d'équivalent (le site décide de la langue) et
        ``freshness`` non plus : ``/search/advanced`` n'a pas de filtre de date
        dans son tri par pertinence, et la date de la question est rendue de
        toute façon (la fraîcheur est bornée par le délai de cache).
        """
        params: dict = {
            "order": "desc",
            "sort": "relevance",
            "q": str(query or "").strip(),
            "site": self.site,
            "pagesize": self.results_count(max_results),
        }
        if self.api_key:
            params["key"] = self.api_key
        return params

    def decode(self, resp):
        """Corps décodé, en retenant la veille annoncée par l'API."""
        body = super().decode(resp)
        if isinstance(body, dict):
            _note_limits(self.site, body, self.cooldown_s)
        return body

    async def search(self, query: str, **kwargs) -> list[SearchHit]:
        """Recherche ``query``, ou une erreur nommée pendant une veille."""
        wait = _cooldown_remaining(self.site)
        if wait > 0:
            raise RuntimeError(
                f"Stack Exchange : quota épuisé ({self.site}), "
                f"nouvel essai dans {wait:.0f} s"
            )
        return await super().search(query, **kwargs)

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        return parse_hits(payload, query)


def _note_limits(site: str, payload: dict, cooldown_s: float) -> None:
    """Retient la veille d'un site (``backoff`` ou quota épuisé)."""
    try:
        backoff = float(payload.get("backoff") or 0)
    except (TypeError, ValueError):
        backoff = 0.0
    remaining = payload.get("quota_remaining")
    delay = 0.0
    if backoff > 0:
        delay = backoff
    elif remaining is not None:
        try:
            if int(remaining) <= 0:
                delay = cooldown_s
        except (TypeError, ValueError):
            delay = 0.0
    if delay > 0:
        _cooldown_until[site] = max(
            _cooldown_until.get(site, 0.0), time.monotonic() + delay
        )


def _cooldown_remaining(site: str) -> float:
    """Secondes restantes de veille pour un site (0 = aucun appel retenu)."""
    until = _cooldown_until.get(site, 0.0)
    return max(0.0, until - time.monotonic())


def reset_cooldown() -> None:
    """Efface les veilles (un test ne doit pas hériter du quota d'un autre)."""
    _cooldown_until.clear()
