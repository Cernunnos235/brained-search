"""Contrats du runtime des plugins de pipeline (4.md §4.41).

Ces tests couvrent les corrections de l'extraction ``plugin_runtime`` :

- **P1** : le chargeur n'est appelé **qu'une fois** par recherche et les
  chemins Web ne chargent jamais les plugins eux-mêmes quand ``_retrieve``
  mène la recherche (une erreur de chargement n'apparaît donc qu'une fois) ;
- **P1b** : ``conftest`` vide ``BRAINED_PIPELINE_PLUGINS`` pour chaque test
  (vérifié ici : le chargeur par défaut ne voit rien de l'environnement) ;
- **P2** : les fournisseurs du premier tour — dont ``plugin:<nom>`` — survivent
  au second tour, qui réaffecte ``trace.providers`` ;
- **P3** : les ``data`` d'un plugin ``output`` sont stockées sous leur forme
  **sérialisable** (``model_dump(mode="json")`` ne lève pas) ;
- **P4** : un plugin reçoit l'union ordonnée des langues des options et des
  groupes ``WebQuery`` ;
- **P5** : le chargement ne prélève pas son délai sur le début de la recherche
  (le Web part avant la fin du chargement) ;
- **P6** : une URL de plugin présente dans la **réserve** n'est pas scrapée
  deux fois.
"""

from __future__ import annotations

import contextlib
import json
import time
import unittest
from unittest import mock

from brained_search import orchestrator as bs_orch
from brained_search.categories import WebQuery
from brained_search.config import BrainedSearchConfig, PROFILES
from brained_search.llm2 import URLSelection
from brained_search.models import SearchOptions, SearchRequest, Trace
from brained_search.providers.base import SearchHit
from brained_search.search_plugins import PluginHit, PluginOutput


class _Provider:
    """Fournisseur Web factice : un hit par requête, horodaté."""

    name = "fake"

    def __init__(self, hits=None):
        self.hits = list(hits or [])
        self.calls: list[str] = []
        self.first_call_at: float | None = None

    async def search(self, query, **_kwargs):
        if self.first_call_at is None:
            self.first_call_at = time.monotonic()
        self.calls.append(query)
        return list(self.hits)


class _Plugin:
    """Plugin pilotable : sortie fixe, délai, enregistrement du contexte."""

    def __init__(self, name, target, output=None, *, profiles=None):
        self.name = name
        self.target = target
        self.uses = "both"
        self.max_results = 10
        self.profiles = list(profiles or ["fast", "balanced", "extended"])
        self.weight = 0.8
        self.timeout_s = None
        self.blocking = False
        self._output = output if output is not None else PluginOutput()

    async def search(self, ctx):
        return self._output


class _RecordingPlugin(_Plugin):
    """Plugin qui retient le :class:`PluginContext` reçu."""

    def __init__(self, name, target, output=None, *, profiles=None):
        super().__init__(name, target, output, profiles=profiles)
        self.contexts: list = []

    async def search(self, ctx):
        self.contexts.append(ctx)
        return self._output


def _loader(*plugins, errors=(), calls=None, delay=0.0, timestamps=None):
    """Chargeur injectable : compte ses appels, sans toucher le disque."""

    def load(services=None):
        if calls is not None:
            calls.append(services)
        if timestamps is not None:
            timestamps["start"] = time.monotonic()
        if delay:
            time.sleep(delay)
        if timestamps is not None:
            timestamps["end"] = time.monotonic()
        return list(plugins), list(errors)

    return load


def _request(profile="balanced", *, options=None, web_queries=None):
    return SearchRequest(
        brief="Brief de test suffisamment long pour la validation.",
        keyword_sets=[["quantic"], ["decoherence"]],
        web_queries=list(web_queries or []),
        sources=["web"],
        profile=profile,
        options=options
        or SearchOptions(
            lang=["en"],
            use_llm2=False,
            use_cache=False,
            use_jina_fallback=False,
            deadline_s=20,
        ),
    )


class _Base(unittest.IsolatedAsyncioTestCase):
    def _orchestrator(self, provider=None, loader=None):
        config = BrainedSearchConfig(
            search_provider=provider or _Provider(),
            llm1=None,
            llm2=None,
            rag_backend=None,
            langsearch_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        if loader is not None:
            orchestrator.plugin_loader = loader
        return orchestrator

    def _settings(self, orchestrator, request):
        return bs_orch.effective_settings(
            request, PROFILES[request.profile], orchestrator.config
        )

    @contextlib.contextmanager
    def _offline(self, orchestrator):
        with mock.patch.object(
            orchestrator, "langsearch_provider", return_value=None
        ), mock.patch.object(
            orchestrator, "anysearch_provider", return_value=None
        ), mock.patch.object(
            orchestrator, "api_providers", return_value={}
        ), mock.patch.object(
            orchestrator, "paid_allowed", return_value=False
        ):
            yield


class LoaderOnceTests(_Base):
    """P1 : un seul chargement par recherche, jamais par le chemin Web."""

    async def _research_raw(self, orchestrator, request):
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ):
            return await orchestrator.research_raw(request)

    async def test_loader_runs_once_with_a_web_plugin(self):
        calls: list = []
        plugin = _Plugin(
            "demo_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
        )
        orchestrator = self._orchestrator(
            provider=_Provider(_hits("https://web.example/a")),
            loader=_loader(plugin, calls=calls),
        )
        # le chargement « direct » du chemin Web est interdit dans le pipeline
        with mock.patch.object(
            orchestrator.plugin_runtime,
            "runtime_batch",
            new=mock.AsyncMock(side_effect=AssertionError("chargement direct")),
        ):
            await self._research_raw(orchestrator, _request())
        self.assertEqual(len(calls), 1)

    async def test_loader_runs_once_without_any_web_plugin(self):
        """Aucun plugin ``llm2``/``scraper`` : le Web ne recharge pas non plus."""
        calls: list = []
        plugin = _Plugin(
            "demo_llm1", "llm1", PluginOutput(passages=[])
        )
        orchestrator = self._orchestrator(
            provider=_Provider(_hits("https://web.example/a")),
            loader=_loader(plugin, calls=calls),
        )
        with mock.patch.object(
            orchestrator.plugin_runtime,
            "runtime_batch",
            new=mock.AsyncMock(side_effect=AssertionError("chargement direct")),
        ):
            await self._research_raw(orchestrator, _request())
        self.assertEqual(len(calls), 1)

    async def test_a_loader_error_is_reported_once(self):
        orchestrator = self._orchestrator(
            provider=_Provider(_hits("https://web.example/a")),
            loader=_loader(errors=["dossier de plugins illisible"]),
        )
        result = await self._research_raw(orchestrator, _request())
        loader_errors = [
            error
            for error in result.partial_errors
            if error.stage == "plugin" and error.target == "loader"
        ]
        self.assertEqual(len(loader_errors), 1)
        self.assertIn("dossier de plugins illisible", loader_errors[0].error)

    async def test_direct_web_call_still_loads_plugins(self):
        """Hors ``_retrieve``, un appel direct explicite charge les plugins."""
        calls: list = []
        plugin = _Plugin(
            "demo_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
        )
        orchestrator = self._orchestrator(
            provider=_Provider(_hits("https://web.example/a")),
            loader=_loader(plugin, calls=calls),
        )
        request = _request()
        settings = self._settings(orchestrator, request)
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ):
            await orchestrator._run_web(request, settings, Trace(), lambda: 20.0)
        self.assertEqual(len(calls), 1)


class EnvironmentHermeticityTests(unittest.TestCase):
    """P1b : l'environnement ne peut pas injecter de plugins dans un test."""

    def test_no_pipeline_plugin_is_declared_from_the_environment(self):
        import os

        from brained_search.search_plugins import load_plugins

        # conftest a vidé les deux variables : le chargeur par défaut ne lit rien
        self.assertEqual(os.environ.get("BRAINED_PIPELINE_PLUGINS"), "")
        self.assertEqual(os.environ.get("BRAINED_PIPELINE_PLUGINS_DIR"), "")
        plugins, errors = load_plugins()
        self.assertEqual(plugins, [])
        self.assertEqual(errors, [])


class ProvidersAcrossSecondPassTests(_Base):
    """P2 : ``plugin:<nom>`` du premier tour survit au second."""

    async def test_plugin_provider_survives_the_second_pass(self):
        plugin = _Plugin(
            "demo_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
        )
        provider = _Provider(_hits("https://web.example/a"))
        answers = [
            {
                "answer": "première réponse",
                "sufficient": False,
                "next_sets": [{"keywords": ["coût"], "language": "fr"}],
            },
            {"answer": "réponse finale", "sufficient": True},
        ]

        def llm1(prompt: str) -> str:
            payload = answers.pop(0) if len(answers) > 1 else answers[0]
            return json.dumps(payload)

        config = BrainedSearchConfig(
            search_provider=provider,
            llm1=llm1,
            llm2=lambda prompt: json.dumps(
                {"selected": [], "rejected": [], "variants": [], "queries": []}
            ),
            rag_backend=None,
            langsearch_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.plugin_loader = _loader(plugin)
        request = SearchRequest(
            brief="coût réel et limites du RAG hybride en production interne",
            keyword_sets=[["RAG hybride"]],
            sources=["web"],
            profile="deep_brained_search",
            options=SearchOptions(use_llm2=True, use_cache=False),
        )
        pages = [
            {"text": f"passage de {url} sur le coût", "url": url, "title": "t"}
            for url in ("https://web.example/a", "https://plugin.example/hit")
        ]
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=(pages, []))
        ):
            result = await orchestrator.research(request)

        self.assertIn("second_pass", result.trace.tokens)
        self.assertIn("plugin:demo_llm2", result.trace.providers)
        self.assertEqual(
            len(result.trace.providers),
            len(set(result.trace.providers)),
            "aucun fournisseur dupliqué dans la trace",
        )


class SerializableDataTests(_Base):
    """P3 : les ``data`` stockées passent ``model_dump(mode="json")``."""

    async def test_non_serialisable_value_is_stored_as_text(self):
        plugin = _Plugin(
            "demo_output", "output", PluginOutput(data={"obj": object()})
        )
        orchestrator = self._orchestrator(loader=_loader(plugin))
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ):
            result = await orchestrator.research_raw(_request())

        stored = result.plugin_results["demo_output"]["obj"]
        self.assertIsInstance(stored, str)
        self.assertIn("object", stored)
        # la sortie complète reste sérialisable : c'est ce qu'envoie le MCP
        json.dumps(result.plugin_results)
        result.model_dump(mode="json")

    async def test_output_too_large_is_refused_with_one_error(self):
        plugin = _Plugin(
            "demo_output",
            "output",
            PluginOutput(data={"blob": "x" * (bs_orch.PLUGIN_MAX_DATA_CHARS + 10)}),
        )
        orchestrator = self._orchestrator(loader=_loader(plugin))
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ):
            result = await orchestrator.research_raw(_request())

        self.assertEqual(result.plugin_results, {})
        refused = [
            error for error in result.partial_errors if error.stage == "plugin:demo_output"
        ]
        self.assertEqual(len(refused), 1)
        self.assertIn("trop volumineuse", refused[0].error)


class PluginLanguagesTests(_Base):
    """P4 : le plugin reçoit l'union des langues des options et des groupes."""

    async def test_web_query_languages_are_added_to_the_context(self):
        plugin = _RecordingPlugin("demo_llm1", "llm1", PluginOutput())
        orchestrator = self._orchestrator(loader=_loader(plugin))
        request = _request(
            web_queries=[
                WebQuery(keywords=["quantic"], language="en"),
                WebQuery(keywords=["量子退相干"], language="zh-Hans"),
            ],
            options=SearchOptions(
                lang=["fr"],
                use_llm2=False,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
            ),
        )
        settings = self._settings(orchestrator, request)
        with self._offline(orchestrator):
            await orchestrator._run_plugins(
                [plugin], request, settings, lambda: 20.0
            )

        self.assertEqual(len(plugin.contexts), 1)
        self.assertEqual(
            plugin.contexts[0].languages, ["fr", "en", "zh-Hans"]
        )

    async def test_languages_are_deduplicated(self):
        plugin = _RecordingPlugin("demo_llm1", "llm1", PluginOutput())
        orchestrator = self._orchestrator(loader=_loader(plugin))
        request = _request(
            web_queries=[WebQuery(keywords=["quantic"], language="en")]
        )
        settings = self._settings(orchestrator, request)
        with self._offline(orchestrator):
            await orchestrator._run_plugins(
                [plugin], request, settings, lambda: 20.0
            )
        self.assertEqual(plugin.contexts[0].languages, ["en"])


class LoadingDoesNotDelayTheWebTests(_Base):
    """P5 : le chargement part avec le Web, pas avant lui."""

    async def test_web_search_starts_before_the_loader_finishes(self):
        timestamps: dict = {}
        provider = _Provider(_hits("https://web.example/a"))
        plugin = _Plugin(
            "demo_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
        )
        orchestrator = self._orchestrator(
            provider=provider,
            loader=_loader(plugin, delay=0.3, timestamps=timestamps),
        )
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ):
            await orchestrator.research_raw(_request())

        self.assertIsNotNone(provider.first_call_at)
        self.assertLess(
            provider.first_call_at - timestamps["start"],
            0.2,
            "la requête Web ne doit pas attendre la fin du chargement",
        )
        self.assertGreaterEqual(timestamps["end"] - timestamps["start"], 0.25)


def _hits(*urls):
    return [
        SearchHit(title=f"page {index}", url=url, snippet="extrait", engine="fake")
        for index, url in enumerate(urls, start=1)
    ]


def _page(url):
    return {"url": url, "text": f"texte {url}", "title": f"titre {url}", "date": None}


class ReserveIsExcludedFromPluginScrapesTests(_Base):
    """P6 : une URL de la réserve n'est pas scrapée deux fois."""

    async def test_a_reserve_url_used_by_a_plugin_is_read_once(self):
        provider = _Provider(_hits("https://web.example/1", "https://web.example/2"))
        plugin = _Plugin(
            "demo_scraper",
            "scraper",
            PluginOutput(
                hits=[
                    PluginHit(url="https://web.example/3"),
                    PluginHit(url="https://plugin.example/page-1"),
                ]
            ),
        )
        orchestrator = self._orchestrator(provider=provider, loader=_loader(plugin))
        request = _request(
            options=SearchOptions(
                lang=["en"],
                use_llm2=False,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
                max_urls=2,
            )
        )
        settings = self._settings(orchestrator, request)
        scrape_calls: list[list[str]] = []

        async def fake_scrape(urls, **_kwargs):
            scrape_calls.append(list(urls))
            if "https://web.example/3" in urls:
                # vague de réserve : la page de remplacement est lue ici
                return ([_page("https://web.example/3")], [])
            if urls == ["https://plugin.example/page-1"]:
                return ([_page("https://plugin.example/page-1")], [])
            # les pages de la sélection échouent : la réserve prend le relais
            return ([], [])

        async def fake_select(*_args, **_kwargs):
            return URLSelection(
                selected=[
                    {"url": "https://web.example/1", "score": 10, "reason": "r"},
                    {"url": "https://web.example/2", "score": 9, "reason": "r"},
                    # troisième URL = réserve (max_urls = 2)
                    {"url": "https://web.example/3", "score": 8, "reason": "r"},
                ],
                rejected=[],
                used_fallback=False,
            )

        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
        ), mock.patch.object(
            bs_orch, "select_urls", new=mock.AsyncMock(side_effect=fake_select)
        ):
            await orchestrator._run_web(request, settings, Trace(), lambda: 20.0)

        scraped = [url for call in scrape_calls for url in call]
        self.assertEqual(
            scraped.count("https://web.example/3"),
            1,
            "l'URL de réserve ne doit pas être lue par le plugin et par la "
            "réserve",
        )
        self.assertIn("https://plugin.example/page-1", scraped)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
