"""Optional web-search provider plugins (Python entry points).

A third-party package exposes a ``SearchProvider`` subclass or a factory in the
``brained_search.providers`` entry-point group::

    [project.entry-points."brained_search.providers"]
    my_api = "my_package.search:Provider"

A factory receives the current ``BrainedSearchConfig`` when it accepts one
argument, and returns a ``SearchProvider``. Providers declare ``categories`` to
indicate their defaults (usually ``("general",)``). An administrator can route
them to specific application categories in Resources > Categories.

A provider is **not** a pipeline plugin (``brained_search.search_plugins``): a
provider answers with Web results in place of SearXNG, while a pipeline plugin
is a versioned folder that runs one step of the pipeline. The two mechanisms
have different lifecycles (installed package vs. versioned directory) and are
deliberately kept apart.

Loading Python plugins executes third-party code: install only trusted packages.
No remote search result is treated as a provider registration or instruction.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from importlib import metadata
from typing import Any, Optional

from .categories import API_ENGINES
from .config import _env_str
from .providers.base import SearchProvider

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "brained_search.providers"
_RESERVED_NAMES = frozenset(
    {
        "searxng",
        "langsearch",
        "anysearch",
        "brightdata",
        "keenable",
        "abstract",
        # les sources servies par une API (4.md §4.35, §4.36, §4.38, §4.39) :
        # un plugin du même nom serait ignoré par le routage, donc
        # silencieusement mort
        *API_ENGINES,
    }
)


class SearchPluginRegistry:
    """Discover, validate and lazily construct external search providers."""

    def __init__(self, config=None):
        self.config = config
        self._factories: dict[str, Any] = {}
        self._instances: dict[str, SearchProvider] = {}
        self._loaded = False
        self._errors: dict[str, str] = {}

    def register(
        self, name: str, provider: SearchProvider | Callable[..., SearchProvider]
    ) -> None:
        """Register an in-process provider; useful for embedding and tests."""
        normalized = str(name).strip().lower()
        if not normalized or normalized in _RESERVED_NAMES:
            raise ValueError(f"Invalid or reserved search provider name: {name!r}")
        if not isinstance(provider, SearchProvider) and not callable(provider):
            raise TypeError("A search plugin must be a SearchProvider or a factory")
        self._factories[normalized] = provider
        self._instances.pop(normalized, None)

    def load(self) -> None:
        """Load entry points once, reporting broken plugins without stopping search."""
        if self._loaded:
            return
        self._loaded = True
        try:
            # ``select(group=…)`` : l'API d'``importlib.metadata`` depuis 3.10
            entries = metadata.entry_points()
            for entry in entries.select(group=ENTRY_POINT_GROUP):
                try:
                    self.register(entry.name, entry.load())
                except Exception as exc:
                    self._errors[entry.name] = str(exc)
                    logger.warning(
                        "Cannot load search provider plugin %r: %s", entry.name, exc
                    )
        except Exception as exc:  # importlib.metadata is platform-dependent
            logger.warning("Cannot enumerate search provider plugins: %s", exc)

        # Explicit paths are convenient for a local plugin under development.
        for spec in _env_str("SEARCH_PLUGINS").split(","):
            spec = spec.strip()
            if not spec:
                continue
            name, separator, path = spec.partition("=")
            if not separator or not name.strip() or ":" not in path:
                self._errors[spec] = "Expected name=package.module:factory"
                logger.warning("Invalid BRAINED_SEARCH_PLUGINS entry: %r", spec)
                continue
            try:
                module_name, attr = path.rsplit(":", 1)
                module = __import__(module_name, fromlist=[attr])
                self.register(name, getattr(module, attr))
            except Exception as exc:
                self._errors[name] = str(exc)
                logger.warning("Cannot load search provider plugin %r: %s", name, exc)

    def names(self) -> list[str]:
        self.load()
        return sorted(self._factories)

    def errors(self) -> dict[str, str]:
        self.load()
        return dict(self._errors)

    def get(self, name: str) -> Optional[SearchProvider]:
        name = name.strip().lower()
        if name in _RESERVED_NAMES:
            return None
        self.load()
        if name in self._instances:
            return self._instances[name]
        factory = self._factories.get(name)
        if factory is None:
            logger.warning("Unknown search provider plugin: %s", name)
            return None
        try:
            if isinstance(factory, SearchProvider):
                provider = factory
            elif inspect.isclass(factory) and issubclass(factory, SearchProvider):
                # l'ABC ne déclare pas ``__init__`` : un fournisseur installé
                # peut prendre la configuration courante
                provider = factory(self.config)  # type: ignore[call-arg]
            else:
                try:
                    signature = inspect.signature(factory)
                    positional = [
                        p
                        for p in signature.parameters.values()
                        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                        and p.default is p.empty
                    ]
                    provider = factory(self.config) if positional else factory()
                except (TypeError, ValueError):
                    provider = factory(self.config)
            if not isinstance(provider, SearchProvider):
                raise TypeError(
                    f"Plugin {name!r} did not return a SearchProvider instance"
                )
            self._instances[name] = provider
            return provider
        except Exception as exc:
            self._errors[name] = str(exc)
            logger.warning("Cannot initialize search provider plugin %r: %s", name, exc)
            return None

    def describe(self) -> list[dict]:
        self.load()
        return [
            {
                "name": name,
                "categories": list(
                    getattr(self._factories[name], "categories", ["general"])
                ),
                "loaded": name in self._instances,
            }
            for name in self.names()
        ]
