"""Service ``fetch_url`` fourni aux plugins de pipeline (lecture gardée d'une page).

Un plugin ne doit jamais ouvrir sa propre connexion réseau : il reçoit ce
service, construit par le runtime **et** par l'essai d'un plugin
(``test_plugin``), qui lit une page avec le scraper du pipeline
(:func:`brained_search.scrape.extract_page_content`) : schémas http(s), hôtes
publics (anti-SSRF, DNS épinglé), ``robots.txt`` (cache partagé construit avec
le user-agent et le TTL de la configuration), plafond d'octets, délai, cache de
pages et repli Jina configuré. Aucune autre voie réseau n'est ouverte.

Ce module est volontairement autonome (``config`` + ``scrape`` + contrat) : il
est importable depuis :mod:`brained_search.search_plugins.loader` sans créer de
cycle avec :mod:`brained_search.plugin_runtime`, qui le réexporte.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any, Optional

from .config import BrainedSearchConfig
from .parallel_service import parallel_web_search
from .scrape import _get_robots_cache, extract_page_content, html_to_passages
from .search_plugins.contract import (
    MAX_PASSAGE_CHARS,
    MAX_TITLE_CHARS,
    MAX_URL_CHARS,
    PluginServices,
)

#: Nombre maximal de passages rendus par ``fetch_url`` (borne dure).
PLUGIN_FETCH_MAX_PASSAGES = 20
#: Budget par défaut d'un ``fetch_url`` quand le plugin n'en passe pas.
PLUGIN_FETCH_DEFAULT_TIMEOUT_S = 10.0
#: Plafond absolu d'un ``fetch_url`` (secondes), aligné sur celui d'un plugin.
PLUGIN_FETCH_MAX_TIMEOUT_S = 60.0
#: Taille maximale du texte rendu (caractères) : le même plafond qu'un passage.
PLUGIN_FETCH_MAX_TEXT_CHARS = MAX_PASSAGE_CHARS


def plugin_fetch_timeout(timeout_s: Any) -> float:
    """Délai d'un ``fetch_url`` : celui demandé, plafonné à 60 s.

    Le plugin passe en pratique ``ctx.timeout_s``, que le runtime a déjà calculé
    comme ``min(déclaré, temps restant de la recherche)`` : le budget de la page
    ne dépasse donc jamais celui du plugin ni celui de la recherche.
    """
    try:
        wanted = (
            float(timeout_s)
            if timeout_s is not None
            else PLUGIN_FETCH_DEFAULT_TIMEOUT_S
        )
    except (TypeError, ValueError):
        wanted = PLUGIN_FETCH_DEFAULT_TIMEOUT_S
    if not wanted > 0:
        wanted = PLUGIN_FETCH_DEFAULT_TIMEOUT_S
    return min(wanted, PLUGIN_FETCH_MAX_TIMEOUT_S)


def _config_of(source: Any = None) -> BrainedSearchConfig:
    """Configuration d'un orchestrateur (ou d'une config), sinon défaut."""
    if source is None:
        return BrainedSearchConfig()
    config = getattr(source, "config", None)
    if config is not None and hasattr(config, "user_agent"):
        return config
    if hasattr(source, "user_agent"):
        return source
    return BrainedSearchConfig()


def make_fetch_url(source: Any = None):
    """Fabrique le service ``fetch_url`` (config d'orchestrateur ou config).

    ``await fetch_url(url, timeout=None)`` lit **une** page via
    :func:`brained_search.scrape.extract_page_content` avec les garde-fous du
    pipeline, dont un :class:`~brained_search.scrape.RobotsCache` réel (user-agent
    et TTL de la configuration). Rend un dictionnaire **sérialisable et borné** :
    ``{"url", "title", "text", "date", "passages": [{text, url, title, date}]}``
    (texte ≤ 20 000 caractères, passages ≤ 20). Lève une erreur courte
    (``RefusedURLError``, ``HTTPStatusError``, ``TimeoutError``…) que l'appelant
    rapporte : un plugin ne reçoit jamais d'objet non sérialisable.

    Les robots sont lus via le cache partagé du scraper
    (:func:`brained_search.scrape._get_robots_cache`, une instance par
    ``(user-agent, TTL)``) : une page interdite par ``robots.txt`` est refusée
    comme dans la recherche, et le refus remonte sans repli Jina (envoyer la
    page à un tiers contournerait la décision).
    """
    config = _config_of(source)
    robots = _get_robots_cache(
        config.user_agent, getattr(config, "robots_cache_ttl_s", None)
    )

    async def fetch_url(url: Any, timeout: Any = None) -> dict:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("fetch_url : URL attendue")
        budget = plugin_fetch_timeout(timeout)
        try:
            title, text, date = await asyncio.wait_for(
                extract_page_content(
                    url.strip(),
                    timeout_s=budget,
                    max_bytes=config.max_page_bytes,
                    user_agent=config.user_agent,
                    respect_robots=True,
                    robots=robots,
                    jina_base=config.jina_reader_base,
                    jina_api_key=config.jina_api_key,
                    use_jina_fallback=bool(config.use_jina_fallback),
                ),
                timeout=budget + 1.0,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"fetch_url: timeout exceeded ({budget:g} s)") from exc
        bounded_text = str(text or "")[:PLUGIN_FETCH_MAX_TEXT_CHARS]
        passages = html_to_passages(
            bounded_text,
            url=url.strip(),
            title=str(title or ""),
            date=date,
            passage_chars=min(1200, getattr(config, "passage_chars", 1200) or 1200),
        )
        return {
            "url": url.strip(),
            "title": str(title or "")[:MAX_TITLE_CHARS],
            "text": bounded_text,
            "date": date,
            "passages": [
                {
                    "text": str(item.get("text") or "")[:MAX_PASSAGE_CHARS],
                    "url": str(item.get("url") or url.strip())[:MAX_URL_CHARS],
                    "title": str(item.get("title") or "")[:MAX_TITLE_CHARS],
                    "date": item.get("date"),
                }
                for item in passages[:PLUGIN_FETCH_MAX_PASSAGES]
            ],
        }

    return fetch_url


def default_plugin_services() -> PluginServices:
    """Services par défaut d'un plugin hors runtime (essai, appel direct).

    SearXNG absent (aucun client partagé hors orchestrateur) mais ``fetch_url``
    et ``parallel_search`` présents : un plugin de cible ``output`` (page /
    modèle d'URL, service Parallel) est donc **testable** depuis l'interface
    sans dépendre d'une recherche. La lecture passe par le scraper gardé,
    ``parallel_search`` par le service étroit (celui du fournisseur Web
    ``providers/parallel.py``, 4.md §4.43) ; chacun attend la fin et respecte le
    délai du plugin (bornés à 60 s et 30 s).
    """
    return PluginServices(
        fetch_url=make_fetch_url(),
        parallel_search=parallel_web_search,
    )


def build_plugin_services(
    orchestrator: Any = None, config: Optional[dict] = None
) -> PluginServices:
    """Services injectés dans les plugins : SearXNG partagé, config, ``fetch_url``.

    Utilisé par le runtime (chemin d'une recherche) **et** par les outils MCP
    dynamiques (``plugin_<name>``) : un plugin reçoit donc exactement les mêmes
    dépendances dans les deux cas. ``config`` reste vide ici : le chargeur y
    fusionne la configuration du plugin.
    """
    searxng = getattr(orchestrator, "shared_searxng", None) if orchestrator else None
    return PluginServices(
        searxng=searxng,
        config=dict(config or {}),
        fetch_url=make_fetch_url(orchestrator),
        parallel_search=parallel_web_search,
    )


def complete_plugin_services(services: Optional[PluginServices]) -> PluginServices:
    """Complète des services fournis par l'appelant (``fetch_url`` manquant).

    ``None`` donne :func:`default_plugin_services`. Un ``PluginServices`` sans
    ``fetch_url`` ni ``parallel_search`` (cas d'un appel direct ou d'un essai)
    est complété par le service par défaut, sans écraser ``searxng``/``config``
    fournis.
    """
    if services is None:
        return default_plugin_services()
    missing_fetch = getattr(services, "fetch_url", None) is None
    missing_parallel = getattr(services, "parallel_search", None) is None
    if not missing_fetch and not missing_parallel:
        return services
    return replace(
        services,
        fetch_url=make_fetch_url() if missing_fetch else services.fetch_url,
        parallel_search=(
            parallel_web_search if missing_parallel else services.parallel_search
        ),
    )
