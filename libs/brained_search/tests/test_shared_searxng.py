"""Tests du fournisseur SearXNG partagé par un orchestrateur.

Le pont ktem injecte un ``SearXNGProvider`` unique (``config.search_provider``) ;
le serveur MCP autonome doit faire de même, et l'orchestrateur doit exposer
cette instance aux plugins (``shared_searxng``). Aucun réseau : le constructeur
du fournisseur est remplacé par un compteur, les tests ne font que construire.
"""

from __future__ import annotations

import os
import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import mcp_server  # noqa: E402
from brained_search import orchestrator as orchestrator_module  # noqa: E402
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.orchestrator import UnifiedSearchOrchestrator  # noqa: E402
from brained_search.providers.base import SearchHit, SearchProvider  # noqa: E402
from brained_search.providers.searxng import SearXNGProvider  # noqa: E402


def _clean_web_env() -> dict[str, str]:
    """Environnement sans réglage Web/LLM hérité du shell ou du .env."""
    prefixes = (
        "BRAINED_",
        "BRAINDED_",
        "SEARXNG_",
        "LANGSEARCH_",
        "ANYSEARCH_",
        "LLM1_",
        "LLM2_",
        "CACHE_URL",
        "RAG_DOCS_DIR",
    )
    return {
        key: value for key, value in os.environ.items() if not key.startswith(prefixes)
    }


class _CountingSearXNG(SearXNGProvider):
    """Vrai ``SearXNGProvider`` qui note chaque construction (aucun réseau)."""

    constructed: list["_CountingSearXNG"] = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _CountingSearXNG.constructed.append(self)


class _FakeProvider(SearchProvider):
    """Fournisseur injecté qui n'est pas SearXNG (plugin, test)."""

    name = "fake"

    async def search(self, query, **kwargs) -> list[SearchHit]:
        return []


class SharedSearXNGTests(unittest.TestCase):
    def setUp(self) -> None:
        _CountingSearXNG.constructed = []

    def test_build_orchestrator_from_env_injects_one_provider(self):
        with unittest.mock.patch.dict(os.environ, _clean_web_env(), clear=True):
            with unittest.mock.patch.object(
                mcp_server, "SearXNGProvider", _CountingSearXNG
            ):
                built = mcp_server.build_orchestrator_from_env()

        self.assertEqual(len(_CountingSearXNG.constructed), 1)
        provider = built.config.search_provider
        self.assertIsInstance(provider, _CountingSearXNG)
        self.assertIs(provider, _CountingSearXNG.constructed[0])
        # mêmes réglages que le pont ktem, pris dans la config
        self.assertEqual(provider.base_url, built.config.searxng_url)
        self.assertEqual(provider.timeout_s, built.config.searxng_timeout_s)
        # une seule instance pour tous les appels : même objet à chaque fois
        self.assertIs(built.base_web_provider(), provider)
        self.assertIs(built.base_web_provider(), provider)
        self.assertIs(built.shared_searxng, provider)

    def test_default_provider_is_built_once_and_memoized(self):
        config = BrainedSearchConfig(searxng_url="http://searxng.test:8080")
        with unittest.mock.patch.object(
            orchestrator_module, "SearXNGProvider", _CountingSearXNG
        ):
            search = UnifiedSearchOrchestrator(config)
            first = search.base_web_provider()
            second = search.base_web_provider()

        self.assertEqual(len(_CountingSearXNG.constructed), 1)
        self.assertIs(first, second)
        self.assertIs(search.shared_searxng, first)

    def test_injected_non_searxng_provider_is_kept(self):
        fake = _FakeProvider()
        search = UnifiedSearchOrchestrator(BrainedSearchConfig(search_provider=fake))

        self.assertIs(search.base_web_provider(), fake)
        # l'attribut est réservé à SearXNG : un plugin reste un plugin
        self.assertIsNone(search.shared_searxng)

    def test_shared_attribute_is_read_only(self):
        search = UnifiedSearchOrchestrator(BrainedSearchConfig())

        with self.assertRaises(AttributeError):
            search.shared_searxng = _FakeProvider()


if __name__ == "__main__":
    unittest.main()
