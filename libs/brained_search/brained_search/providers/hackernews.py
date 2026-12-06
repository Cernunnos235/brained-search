"""HN Algolia (``hn.algolia.com/api``) : les discussions de Hacker News.

Hacker News est la place où les développeurs commentent une sortie, un
incident ou une rupture d'API : un fil « Show HN » ou « Ask HN » porte souvent
l'expérience que la documentation officielle ne dit pas. L'API Algolia indexe
les histoires **et** les commentaires, sans clé et sans quota annoncé, et rend
du JSON : ``hits[]`` (``title``, ``url``, ``story_text``, ``created_at``,
``objectID``, ``points``, ``num_comments``).

Deux détails de contrat :

- une histoire « Ask HN » ou « Show HN » n'a **pas d'``url``** : son adresse est
  la page de discussion ``news.ycombinator.com/item?id=<objectID>``, qui est
  scrapable et citable — sans ce repli, la moitié des histoires serait perdue ;
- la fraîcheur passe par ``numericFilters=created_at_i>…`` (un horodatage), pas
  par un préréglage.

Le fournisseur s'appelle ``hackernews`` et n'a **pas** de moteur SearXNG
homonyme : il est servi seul, et son échec est nommé dans la trace.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from ..config import DEFAULT_HACKERNEWS_URL
from .api_base import ApiProvider, clip, html_to_text
from .base import FRESHNESS_DAYS, SearchHit, normalize_url

#: ``hitsPerPage`` de l'API : 1000 au maximum, 10 par défaut.
MAX_HITS = 100
DEFAULT_HITS = 10

#: Page de discussion d'une histoire sans URL.
ITEM_URL = "https://news.ycombinator.com/item?id={}"


def _published(item: dict) -> Optional[str]:
    """``created_at`` (ISO 8601) → ``AAAA-MM-JJ``."""
    stamp = str(item.get("created_at") or "").strip()
    if not stamp:
        return None
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        return stamp[:10] or None


def parse_hits(payload: dict, query: str) -> list[SearchHit]:
    """Histoires d'une réponse ``/search`` (``hits``), normalisées."""
    items = (payload or {}).get("hits") or []
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        object_id = str(item.get("objectID") or "").strip()
        url = normalize_url(str(item.get("url") or ""))
        if not url and object_id:
            url = ITEM_URL.format(object_id)
        if not url or url in seen:
            continue
        seen.add(url)
        title = html_to_text(str(item.get("title") or ""))
        excerpt = html_to_text(str(item.get("story_text") or ""))
        if not excerpt:
            facts = []
            if item.get("points") not in (None, ""):
                facts.append(f"{item['points']} points")
            if item.get("num_comments") not in (None, ""):
                facts.append(f"{item['num_comments']} comments")
            excerpt = ", ".join(facts)
        hits.append(
            SearchHit(
                title=title or url,
                url=url,
                snippet=clip(excerpt) or title,
                engine="hackernews",
                published=_published(item),
                query=query,
            )
        )
    return hits


class HackerNewsProvider(ApiProvider):
    """Interroge l'index Algolia de Hacker News."""

    name = "hackernews"
    default_url = DEFAULT_HACKERNEWS_URL
    default_results = DEFAULT_HITS
    max_results_cap = MAX_HITS
    cache_prefix = "brained_hackernews"

    def build_params(
        self,
        query: str,
        *,
        max_results: int = DEFAULT_HITS,
        freshness: Optional[str] = None,
        language: Optional[str] = None,
    ) -> dict:
        """Paramètres de l'API : requête, histoires, fraîcheur en horodatage.

        ``tags=story`` écarte les commentaires : une discussion entière ne se
        cite pas, son histoire oui. ``language`` n'a pas d'équivalent (l'index
        est anglophone, ``routing.ENGINE_LANGUAGES`` ne l'interroge donc qu'en
        anglais).
        """
        params: dict = {
            "query": str(query or "").strip(),
            "tags": "story",
            "hitsPerPage": self.results_count(max_results),
        }
        days = FRESHNESS_DAYS.get(str(freshness or "").strip().lower())
        if days:
            since = int(datetime.now(timezone.utc).timestamp()) - days * 86400
            params["numericFilters"] = f"created_at_i>{since}"
        return params

    def parse_hits(self, payload, query: str) -> list[SearchHit]:
        return parse_hits(payload, query)
