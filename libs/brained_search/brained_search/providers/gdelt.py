"""GDELT DOC 2.0 (``api.gdeltproject.org/api/v2/doc/doc``) : la presse mondiale.

GDELT surveille la presse en ligne — des dizaines de milliers de sources, plus
de 65 langues — et son API « DOC 2.0 » rend les articles qui parlent d'un
sujet, avec leur URL, leur titre, leur domaine, leur langue et l'instant où
elle les a vus. C'est la source des catégories **news** et **geopolitics** :
un fait d'actualité y est daté et rattaché à un pays, ce qu'un moteur général
n'apporte qu'au travers de pages d'articles.

Trois points de contrat, tous dans ce module :

- ``mode=artlist`` et ``format=json`` : la liste d'articles, pas les graphes
  (``timelinevol``, ``geo``…) que l'API sait aussi rendre ;
- ``timespan`` porte la fraîcheur (``1d``, ``7d``, ``1m``, ``12m``), GDELT
  n'ayant pas de préréglage ;
- **GDELT demande un appel toutes les 5 secondes au plus** et répond ``200``
  avec un texte d'erreur quand une requête est refusée. Le fournisseur espace
  donc ses appels (:data:`DEFAULT_MIN_INTERVAL_S`, réservé sans verrou : un
  créneau par appel) et une réponse illisible est **nommée**, jamais rendue
  comme « aucun résultat ».

Le fournisseur s'appelle ``gdelt`` et n'a pas de moteur SearXNG homonyme : il
est servi seul, son échec est nommé dans la trace.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextvars import ContextVar
from datetime import datetime
from typing import Optional

import httpx

from ..config import DEFAULT_GDELT_URL
from .api_base import ApiProvider, clip, error_detail
from .base import SearchHit, is_usable_url, normalize_url

logger = logging.getLogger(__name__)

#: ``maxrecords`` de l'API : 250 au maximum, 10 par défaut.
MAX_RECORDS = 250
DEFAULT_RECORDS = 10

#: GDELT demande un appel toutes les 5 secondes au plus.
DEFAULT_MIN_INTERVAL_S = 5.0

#: Fraîcheur de la requête → ``timespan`` de l'API. GDELT compte en minutes
#: (``min``), heures (``h``), jours (``d``), semaines (``w``) et mois (``m``).
TIMESPANS: dict[str, str] = {
    "day": "1d",
    "week": "7d",
    "month": "1m",
    "year": "12m",
}

#: Créneau réservé du prochain appel (``time.monotonic``) : la réservation
#: remplace un verrou, l'événement loop étant seul à modifier la valeur.
_next_slot = 0.0

#: Délai HTTP et reprises effectifs de l'appel en cours (``None`` : réglage du
#: fournisseur). Contexte par tâche : deux recherches simultanées ne partagent
#: pas leur budget.
_limits: ContextVar[Optional[tuple[float, int]]] = ContextVar(
    "gdelt_search_limits", default=None
)


def parse_hits(payload: dict, query: str) -> list[SearchHit]:
    """Articles d'une réponse ``artlist`` (``articles``), normalisés."""
    items = (payload or {}).get("articles") or []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        url = normalize_url(str(item.get("url") or ""))
        if not url or url in seen or not is_usable_url(url):
            continue
        seen.add(url)
        title = " ".join(str(item.get("title") or "").split())
        domain = str(item.get("domain") or "").strip()
        language = str(item.get("language") or "").strip()
        facts = [part for part in (domain, language) if part]
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=clip(" — ".join(facts)) or title,
                engine="gdelt",
                published=_seen_date(item),
                query=query,
            )
        )
    return hits


def _seen_date(item: dict) -> Optional[str]:
    """``seendate`` (``20260131T120000Z``) → ``AAAA-MM-JJ``."""
    stamp = str(item.get("seendate") or "").strip()
    if not stamp:
        return None
    try:
        return datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").date().isoformat()
    except ValueError:
        return stamp[:8] if len(stamp) >= 8 else None


def reset_throttle() -> None:
    """Libère le créneau d'appel (un test ne doit pas attendre celui d'un autre)."""
    global _next_slot
    _next_slot = 0.0


class GdeltProvider(ApiProvider):
    """Interroge l'API DOC 2.0 de GDELT."""

    name = "gdelt"
    accepts_budget = True
    default_url = DEFAULT_GDELT_URL
    default_results = DEFAULT_RECORDS
    max_results_cap = MAX_RECORDS
    cache_prefix = "brained_gdelt"

    def __init__(
        self,
        base_url: str = "",
        min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
        **kwargs,
    ):
        super().__init__(base_url, **kwargs)
        self.min_interval_s = max(0.0, float(min_interval_s))

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_RECORDS,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres de l'API : requête, liste d'articles, fenêtre de temps.

        ``language`` n'est pas envoyé : GDELT traduit et indexe toutes les
        langues, et son filtre ``sourcelang:`` change la requête (opérateur),
        donc la couverture — la requête reste telle que l'appelant l'a écrite.
        """
        params: dict = {
            "query": str(query or "").strip(),
            "mode": "artlist",
            "format": "json",
            "maxrecords": self.results_count(max_results),
            "sort": "hybridrel",
        }
        timespan = TIMESPANS.get(str(freshness or "").strip().lower())
        if timespan:
            params["timespan"] = timespan
            # une fenêtre de temps explicite se trie par date : le classement
            # par pertinence n'a plus de sens sur « les 7 derniers jours »
            params["sort"] = "datedesc"
        return params

    def decode(self, resp):
        """Corps JSON, ou une erreur **nommée** quand GDELT rend du texte.

        GDELT répond ``200`` avec un message en clair quand la requête est
        refusée (rafale d'appels, syntaxe) : le rendre comme « aucun résultat »
        ferait croire à un silence du Web.
        """
        text = (resp.text or "").strip()
        if not text:
            return {}
        try:
            body = json.loads(text)
        except ValueError:
            raise RuntimeError(f"GDELT : réponse illisible — {text[:200]}") from None
        return body if isinstance(body, dict) else {}

    def _effective_limits(self, budget_s: Optional[float]) -> tuple[float, int]:
        """Délai HTTP et reprises d'un appel, bornés par le budget de l'étape.

        Le budget de recherche (8,5 s en ``fast``) est plus court que le délai
        configuré : garder 0,5 s pour rendre la main, et couper les reprises
        dès que le délai est rogné (sinon la première tentative mange
        l'enveloppe).
        """
        if budget_s is None:
            return self.timeout_s, self._max_retries
        timeout = min(self.timeout_s, max(0.1, float(budget_s) - 0.5))
        retries = self._max_retries if timeout >= self.timeout_s else 0
        return timeout, retries

    async def search(
        self, query: str, *, budget_s: Optional[float] = None, **kwargs
    ) -> list[SearchHit]:
        """Recherche GDELT, délai plafonné par le budget de l'étape si fourni."""
        token = _limits.set(self._effective_limits(budget_s))
        try:
            # méthode nue : le compteur d'appels est déjà posé sur celle-ci
            return await super().search.__wrapped__(self, query, **kwargs)
        finally:
            _limits.reset(token)

    async def _fetch(self, params: dict):
        """Un appel HTTP, dans le créneau qui lui revient.

        GDELT demande un appel toutes les 5 secondes : chaque appel **réserve**
        son créneau (le suivant part ``min_interval_s`` après lui) et attend son
        tour. Le créneau est réservé ici, et non dans :meth:`search`, pour qu'une
        réponse **servie par le cache** n'attende pas. Une attente plus longue
        que le délai du fournisseur est une erreur nommée : elle mangerait le
        budget de l'étape pour rien.
        """
        global _next_slot
        timeout, retries = _limits.get() or (self.timeout_s, self._max_retries)
        interval = self.min_interval_s
        now = time.monotonic()
        slot = max(now, _next_slot)
        _next_slot = slot + interval
        wait = slot - now
        if wait > timeout:
            raise RuntimeError(
                f"GDELT : un appel a déjà été émis il y a moins de {interval:g} s "
                f"(attente de {wait:.0f} s, limite de l'API)"
            )
        if wait > 0:
            logger.info(
                "GDELT : attente de %.1f s (une requête toutes les %g s)",
                wait,
                interval,
            )
            await asyncio.sleep(wait)
        if timeout >= self.timeout_s and retries == self._max_retries:
            return await super()._fetch(params)
        # délai rogné par le budget : une seule tentative, sans reprise
        resp = await self._client().get(
            self.endpoint(params),
            params=self.query_params(params),
            headers=self.headers(),
            timeout=timeout,
        )
        if resp.status_code == 429 or resp.status_code >= 500:
            raise httpx.HTTPStatusError(
                f"HTTP {resp.status_code}", request=resp.request, response=resp
            )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"{self.name} HTTP {resp.status_code}: {error_detail(resp)}"
            )
        return self.decode(resp)

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        return parse_hits(payload, query)
