"""Recherche Web du chat (``@WebSearch``), alignée sur `SearXNGProvider`.

Le retriever du chat utilisait un ``requests.get`` direct : aucune reprise sur
erreur transitoire, aucun cache (la même requête repartait à chaque message),
et les moteurs en échec n'étaient jamais suspendus. Il s'appuie désormais sur
le fournisseur de la recherche unifiée (``brained_search.providers.searxng``),
donc sur les mêmes retries, le même cache et le même suivi des moteurs.

Configuration : ``SEARXNG_URL``, ``WEB_SEARCH_MAX_RESULTS``,
``WEB_SEARCH_LANG`` et les réglages BRAINED_SEARXNG_* (délai, moteurs,
catégories, safesearch, concurrence, cache).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import threading

from decouple import config

from kotaemon.base import BaseComponent, RetrievedDocument

SEARXNG_URL = config("SEARXNG_URL", default="http://searxng:8080")
WEB_SEARCH_MAX_RESULTS = config("WEB_SEARCH_MAX_RESULTS", default=10, cast=int)

# Un fournisseur partagé par tous les messages : il porte le cache de
# recherche et l'état des moteurs suspendus, qui ne servent à rien s'ils sont
# recréés à chaque appel.
_provider = None
_provider_lock = threading.Lock()


def get_provider():
    """Fournisseur SearXNG partagé, construit au premier usage.

    L'import est différé pour que le paquet kotaemon reste importable sans
    ``brained-search`` ; l'appelant reçoit alors une erreur explicite.
    """
    global _provider
    if _provider is not None:
        return _provider
    with _provider_lock:
        if _provider is not None:
            return _provider
        try:
            from brained_search.config import BrainedSearchConfig
            from brained_search.providers.searxng import SearXNGProvider
        except ImportError as e:  # pragma: no cover - dépend de l'installation
            raise ImportError(
                "La recherche Web du chat utilise le fournisseur SearXNG de "
                "brained_search : installez le paquet 'brained-search'."
            ) from e
        config_values = BrainedSearchConfig()
        _provider = SearXNGProvider(
            config_values.searxng_url or SEARXNG_URL,
            config_values.searxng_timeout_s,
            cache_ttl_s=config_values.search_cache_ttl_s,
            max_retries=config_values.searxng_max_retries,
            engine_cooldown_s=config_values.searxng_engine_cooldown_s,
            max_concurrency=config_values.searxng_max_concurrency,
            engines=config_values.searxng_engines,
            categories=config_values.searxng_categories,
            safesearch=config_values.searxng_safesearch,
        )
        return _provider


def _run_async(coro):
    """Exécute une coroutine depuis du code synchrone (chat).

    Le pipeline de raisonnement est synchrone, mais peut être appelé depuis un
    thread qui a déjà une boucle : dans ce cas la coroutine part dans un thread
    dédié plutôt que de provoquer « asyncio.run() cannot be called from a
    running event loop ».
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _lang() -> list[str]:
    value = os.getenv("WEB_SEARCH_LANG", "en")
    langs = [item.strip() for item in value.split(",") if item.strip()]
    return langs or ["en"]


class WebSearch(BaseComponent):
    """Recherche Web du chat via SearXNG (même fournisseur que brained_search).

    Nécessite le format JSON activé côté SearXNG
    (``search.formats: [html, json]``).
    """

    def run(
        self,
        text: str,
        *args,
        **kwargs,
    ) -> list[RetrievedDocument]:
        provider = get_provider()
        if not (provider.base_url or "").strip():
            raise ValueError(
                "This feature requires SEARXNG_URL "
                "(instance SearXNG avec format JSON activé)"
            )

        hits = _run_async(
            provider.search(
                text,
                max_results=WEB_SEARCH_MAX_RESULTS,
                lang=_lang(),
            )
        )

        context = "\n\n".join(
            "###URL: [{url}]({url}){date}\n\n{content}".format(
                url=hit.url,
                date=f" — {hit.published}" if hit.published else "",
                content=hit.snippet or hit.title,
            )
            for hit in hits
        )

        return [
            RetrievedDocument(
                text=context,
                metadata={
                    "file_name": "Web search (SearXNG)",
                    "type": "table",
                    "llm_trulens_score": 1.0,
                },
            )
        ]

    def generate_relevant_scores(self, text, documents: list[RetrievedDocument]):
        return documents
