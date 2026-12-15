"""Tests de bout en bout des plugins de **pipeline** (aucun réseau).

Le chargeur réel (:func:`brained_search.search_plugins.load_plugins`) est
utilisé ; les plugins sont écrits dans un dossier temporaire et déclarés par
``BRAINED_PIPELINE_PLUGINS`` / ``BRAINED_PIPELINE_PLUGINS_DIR``. Les seules
frontières remplacées sont celles du réseau (fournisseur Web vide, scraping et
présélection simulés) : le chargement, la validation, le routage par cible et
par profil, la troncature et la remontée des erreurs sont ceux du code réel.

L'intégration orchestrateur (``SearchResult.plugin_results``) est requise :
ces tests échouent si elle disparaît, ils ne sont jamais ignorés en silence.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import orchestrator as bs_orch  # noqa: E402
from brained_search import search_plugins  # noqa: E402
from brained_search.config import BrainedSearchConfig  # noqa: E402
from brained_search.llm2 import URLSelection  # noqa: E402
from brained_search.models import SearchOptions, SearchRequest  # noqa: E402

_EXAMPLE_DIR = (
    Path(__file__).resolve().parents[3] / "examples" / "brained_plugins" / "demo_echo"
)

_PLUGIN_TEMPLATE = '''\
"""Plugin de test généré par test_pipeline_plugins_e2e (aucun réseau)."""

from brained_search.search_plugins import (
    PluginDocument,
    PluginHit,
    PluginOutput,
    PluginPassage,
)


class Plugin:
    name = __NAME__
    target = __TARGET__
    uses = "both"
    max_results = 5
    local = False

    def __init__(self, services=None):
        self.services = services

    async def search(self, ctx):
__BODY__
'''


def _body(source: str) -> str:
    """Indente un corps de ``search`` dans la classe générée."""
    return textwrap.indent(textwrap.dedent(source).strip("\n"), "        ")


_OUTPUT_BODY = _body(
    """
    config = getattr(self.services, "config", {}) or {}
    prefix = config.get("prefix", "")
    return PluginOutput(
        data={
            "title": f"{prefix} — résultat de test",
            "summary": f"Réponse de test pour : {ctx.brief}",
            "items": [
                {
                    "title": " ".join(terms),
                    "snippet": f"Extrait de test : {' '.join(terms)}",
                }
                for terms in ctx.keyword_sets
            ],
        }
    )
    """
)

_LLM2_BODY = _body(
    """
    return PluginOutput(
        hits=[
            PluginHit(
                url="https://plugin-llm2.example/hit-1",
                title="Hit du plugin llm2",
                snippet="candidat ajouté par le plugin",
            ),
            PluginHit(
                url="https://plugin-llm2.example/hit-2",
                title="Second hit du plugin llm2",
                snippet="autre candidat ajouté par le plugin",
            ),
        ]
    )
    """
)

_SCRAPER_BODY = _body(
    """
    return PluginOutput(
        hits=[
            PluginHit(
                url=f"https://plugin-scraper.example/page-{index}",
                title=f"Page {index}",
                snippet="page fournie par le plugin scraper",
            )
            for index in range(1, 7)  # 6 rendus, max_results = 5
        ]
    )
    """
)

_LLM1_BODY = _body(
    """
    document = "demo-llm1-document " + " ".join(
        f"Phrase {index} : le document du plugin reste distinct et complet."
        for index in range(1, 61)
    )
    return PluginOutput(
        passages=[
            PluginPassage(
                text="demo-llm1-passage : texte déjà extrait par le plugin.",
                source="plugin:demo_llm1/passage",
                title="Passage du plugin",
            )
        ],
        documents=[
            PluginDocument(
                text=document,
                source="plugin:demo_llm1/document",
                title="Document du plugin",
            )
        ],
    )
    """
)

_BROKEN_BODY = _body(
    """
    raise RuntimeError("panne simulée du plugin")
    """
)

_TIMEOUT_BODY = _body(
    """
    import asyncio

    await asyncio.sleep(30)
    return PluginOutput()
    """
)


class _EmptyProvider:
    """Fournisseur Web factice : aucune requête réseau, aucun résultat."""

    name = "empty"

    async def search(self, *_args, **_kwargs):
        return []


class _PluginFixture(unittest.TestCase):
    """Écrit une racine temporaire avec un plugin par cible."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self._write_plugin("demo_llm2", "llm2", _LLM2_BODY)
        self._write_plugin("demo_scraper", "scraper", _SCRAPER_BODY)
        self._write_plugin("demo_llm1", "llm1", _LLM1_BODY)
        self._write_plugin("demo_output", "output", _OUTPUT_BODY)
        self._write_plugin(
            "demo_profiles",
            "output",
            _OUTPUT_BODY,
            profiles=["extended"],
        )
        self._write_plugin("demo_broken", "output", _BROKEN_BODY)
        self._write_plugin("demo_timeout", "output", _TIMEOUT_BODY, timeout_s=0.2)

    def _write_plugin(self, name, target, body, *, profiles=None, timeout_s=None):
        directory = self.root / name
        directory.mkdir(parents=True)
        manifest = {
            "name": name,
            "version": 1,
            "active_version": None,
            "entry_point": "plugin:Plugin",
            "target": target,
            "uses": "both",
            "max_results": 5,
            "local": False,
        }
        if profiles is not None:
            manifest["profiles"] = profiles
        (directory / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        source = (
            _PLUGIN_TEMPLATE.replace("__NAME__", repr(name))
            .replace("__TARGET__", repr(target))
            .replace("__BODY__", body)
        )
        (directory / "plugin.py").write_text(source, encoding="utf-8")
        config = 'enabled = true\nmax_results = 5\nprefix = "test-output"\n'
        if timeout_s is not None:
            config += f"timeout_s = {timeout_s}\n"
        (directory / "config.toml").write_text(config, encoding="utf-8")

    def _plugins_env(self, *names):
        """Environnement isolé : les valeurs d'origine sont restaurées."""
        return mock.patch.dict(
            os.environ,
            {
                "BRAINED_PIPELINE_PLUGINS": ",".join(names),
                "BRAINED_PIPELINE_PLUGINS_DIR": str(self.root),
            },
            clear=False,
        )


class LoaderTests(_PluginFixture):
    """Le chargeur réel, sans orchestrateur."""

    def test_loads_one_plugin_per_target(self):
        with self._plugins_env(
            "demo_llm2",
            "demo_scraper",
            "demo_llm1",
            "demo_output",
            "demo_profiles",
            "demo_broken",
        ):
            plugins, errors = search_plugins.load_plugins()

        self.assertEqual(errors, [])
        by_name = {plugin.name: plugin for plugin in plugins}
        self.assertEqual(
            set(by_name),
            {
                "demo_llm2",
                "demo_scraper",
                "demo_llm1",
                "demo_output",
                "demo_profiles",
                "demo_broken",
            },
        )
        self.assertEqual(by_name["demo_llm2"].target, "llm2")
        self.assertEqual(by_name["demo_scraper"].target, "scraper")
        self.assertEqual(by_name["demo_llm1"].target, "llm1")
        self.assertEqual(by_name["demo_output"].target, "output")
        self.assertEqual(by_name["demo_output"].max_results, 5)
        # profiles ['extended'] : normalisé, sans fast ni balanced.
        self.assertEqual(by_name["demo_profiles"].profiles, ["extended"])
        self.assertFalse(by_name["demo_output"].local)

    def test_empty_allowlist_loads_nothing(self):
        with self._plugins_env():
            os.environ["BRAINED_PIPELINE_PLUGINS"] = ""
            plugins, errors = search_plugins.load_plugins()

        self.assertEqual(plugins, [])
        self.assertEqual(errors, [])

    def test_example_is_disabled_by_default(self):
        """L'exemple n'est pas la racine par défaut et reste inactif."""
        self.assertTrue((_EXAMPLE_DIR / "manifest.json").is_file())
        manifest = json.loads(
            (_EXAMPLE_DIR / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertIsNone(manifest["active_version"])
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(manifest["entry_point"], "plugin:Plugin")
        self.assertEqual(manifest["target"], "output")
        self.assertEqual(manifest["profiles"], ["balanced", "extended"])
        self.assertIs(manifest["local"], False)
        self.assertIn(
            "enabled = false",
            (_EXAMPLE_DIR / "config.toml").read_text(encoding="utf-8"),
        )

        with mock.patch.dict(
            os.environ,
            {
                "BRAINED_PIPELINE_PLUGINS": "demo_echo",
                "BRAINED_PIPELINE_PLUGINS_DIR": str(_EXAMPLE_DIR.parent),
            },
            clear=False,
        ):
            plugins, errors = search_plugins.load_plugins()

        self.assertEqual(plugins, [])
        self.assertEqual(errors, [])

    def test_example_returns_useful_content_when_enabled(self):
        """Une copie activée de demo_echo rend un contenu, pas des compteurs."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "demo_echo"
            shutil.copytree(_EXAMPLE_DIR, target)
            config = target / "config.toml"
            config.write_text(
                config.read_text(encoding="utf-8").replace(
                    "enabled = false", "enabled = true"
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {
                    "BRAINED_PIPELINE_PLUGINS": "demo_echo",
                    "BRAINED_PIPELINE_PLUGINS_DIR": tmp,
                },
                clear=False,
            ):
                plugins, errors = search_plugins.load_plugins()
            self.assertEqual(errors, [])
            self.assertEqual(len(plugins), 1)
            plugin = plugins[0]
            ctx = search_plugins.PluginContext(
                brief="État de l'art du RAG hybride.",
                keyword_sets=[["RAG hybride"], ["fusion RRF"]],
                languages=["fr"],
                user_id=None,
                timeout_s=5,
            )
            output = asyncio.run(plugin.search(ctx))

        data = output.data
        self.assertIsInstance(data, dict)
        self.assertEqual(len(data["items"]), 2)
        self.assertTrue(all(item["title"] for item in data["items"]))
        self.assertIn("RAG hybride", data["items"][0]["snippet"])
        # Un résultat de recherche, pas un rapport de fonctionnement.
        self.assertNotIn("keyword_sets", data)
        self.assertNotIn("languages", data)
        self.assertIn("RAG hybride", data["summary"])


class _IntegrationFixture(_PluginFixture, unittest.IsolatedAsyncioTestCase):
    """Orchestrateur réel + plugins réels, réseau simulé."""

    def _request(self, profile="fast"):
        return SearchRequest(
            brief="Brief de test pour les plugins de pipeline.",
            keyword_sets=[["plugin"], ["pipeline"]],
            web_queries=[],
            sources=["web"],
            profile=profile,
            options=SearchOptions(
                use_llm2=False,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
            ),
        )

    def _orchestrator(self):
        config = BrainedSearchConfig()
        config.search_provider = _EmptyProvider()
        config.llm2 = None
        config.llm1 = None
        return bs_orch.UnifiedSearchOrchestrator(config)

    @contextlib.contextmanager
    def _offline(self, orchestrator):
        """Aucun fournisseur autre que le factice ne peut partir sur le réseau."""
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

    async def test_output_plugin_returns_data_not_answer(self):
        request = self._request()
        with self._plugins_env("demo_output"):
            orchestrator = self._orchestrator()
            with self._offline(orchestrator):
                result = await orchestrator.research_raw(request)

        data = result.plugin_results["demo_output"]
        self.assertEqual(data["title"], "test-output — résultat de test")
        self.assertEqual(len(data["items"]), 2)
        self.assertEqual(data["items"][0]["title"], "plugin")
        self.assertNotIn("test-output", result.answer)
        self.assertNotIn(data["summary"], result.answer)
        dumped = result.model_dump()
        self.assertEqual(dumped["plugin_results"], result.plugin_results)
        self.assertEqual(dumped["answer"], result.answer)

    async def test_output_plugin_profiles_filter_and_deep_alias(self):
        balanced = self._request(profile="balanced")
        extended = self._request(profile="extended")
        deep = self._request(profile="deep")

        with self._plugins_env("demo_profiles"):
            orchestrator = self._orchestrator()
            with self._offline(orchestrator):
                without = await orchestrator.research_raw(balanced)
                with_plugin = await orchestrator.research_raw(extended)
                alias = await orchestrator.research_raw(deep)

        self.assertNotIn("demo_profiles", without.plugin_results)
        self.assertIn("demo_profiles", with_plugin.plugin_results)
        self.assertEqual(len(with_plugin.plugin_results["demo_profiles"]["items"]), 2)
        # « deep » est un alias de « extended ».
        self.assertIn("demo_profiles", alias.plugin_results)

    async def test_failing_plugin_is_reported_and_search_continues(self):
        with self._plugins_env("demo_broken"):
            orchestrator = self._orchestrator()
            with self._offline(orchestrator):
                result = await orchestrator.research_raw(self._request())

        stages = [error.stage for error in result.partial_errors]
        self.assertIn("plugin:demo_broken", stages)
        self.assertTrue(result.search_id)
        self.assertIsInstance(result.answer, str)

    async def test_plugin_timeout_is_reported_and_search_continues(self):
        with self._plugins_env("demo_timeout"):
            orchestrator = self._orchestrator()
            with self._offline(orchestrator):
                result = await orchestrator.research_raw(self._request())

        errors = [
            error
            for error in result.partial_errors
            if error.stage == "plugin:demo_timeout"
        ]
        self.assertTrue(errors)
        self.assertIn("timeout exceeded", errors[0].error)
        self.assertTrue(result.search_id)

    async def test_llm2_plugin_hits_reach_the_scraper(self):
        request = self._request()
        with self._plugins_env("demo_llm2"):
            orchestrator = self._orchestrator()
            captured: list = []

            async def capture(*args, **kwargs):
                all_hits = kwargs.get("all_hits")
                if all_hits is None and len(args) > 5:
                    all_hits = args[5]
                captured.extend(all_hits or [])
                return [], []

            with self._offline(orchestrator), mock.patch.object(
                orchestrator,
                "_scrape_web_hits",
                new=mock.AsyncMock(side_effect=capture),
            ):
                await orchestrator.research_raw(request)

        plugin_hits = [hit for hit in captured if hit.engine == "plugin:demo_llm2"]
        self.assertEqual(len(plugin_hits), 2)
        self.assertEqual(
            {hit.url for hit in plugin_hits},
            {
                "https://plugin-llm2.example/hit-1",
                "https://plugin-llm2.example/hit-2",
            },
        )

    async def test_scraper_plugin_urls_bypass_selection_and_respect_quota(self):
        request = self._request()
        with self._plugins_env("demo_scraper"):
            orchestrator = self._orchestrator()
            scrape_calls: list[list[str]] = []
            select_calls: list = []

            async def fake_scrape(urls, **_kwargs):
                scrape_calls.append(list(urls))
                return [], []

            async def fake_select(*args, **kwargs):
                select_calls.append(mock.call(*args, **kwargs))
                return URLSelection(selected=[], rejected=[], used_fallback=True)

            with self._offline(orchestrator), mock.patch.object(
                bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
            ), mock.patch.object(
                bs_orch, "select_urls", new=mock.AsyncMock(side_effect=fake_select)
            ):
                await orchestrator.research_raw(request)

        plugin_urls = {
            f"https://plugin-scraper.example/page-{index}" for index in range(1, 6)
        }
        scraped = [url for call in scrape_calls for url in call]
        self.assertTrue(
            plugin_urls.issubset(set(scraped)),
            f"URL du plugin non scrapées : {sorted(plugin_urls - set(scraped))}",
        )
        # max_results = 5 : la sixième URL rendue par le plugin est écartée.
        self.assertNotIn("https://plugin-scraper.example/page-6", scraped)
        for call in scrape_calls:
            self.assertLessEqual(len(plugin_urls & set(call)), 5)
        # La présélection ne voit jamais une URL du plugin.
        for selected in select_calls:
            hits = (
                selected.args[2]
                if len(selected.args) > 2
                else selected.kwargs.get("hits", [])
            )
            self.assertFalse(plugin_urls & {hit.url for hit in hits})

    async def test_llm1_plugin_passages_and_document_are_split(self):
        with self._plugins_env("demo_llm1"):
            orchestrator = self._orchestrator()
            with self._offline(orchestrator):
                result = await orchestrator.research_raw(self._request())

        plugin_passages = [
            passage for passage in result.passages if passage.kind == "plugin"
        ]
        self.assertTrue(plugin_passages)
        # Les identifiants des passages de plugin sont préfixés par « x » pour
        # ne pas collisionner avec « p » (RAG) et « w » (Web).
        self.assertTrue(all(passage.id.startswith("x") for passage in plugin_passages))

        texts = "\n".join(passage.text for passage in plugin_passages)
        self.assertIn("demo-llm1-passage", texts)
        document_parts = [
            passage
            for passage in plugin_passages
            if passage.source == "plugin:demo_llm1/document"
        ]
        self.assertGreaterEqual(len(document_parts), 2)
        self.assertIn(
            "demo-llm1-document",
            " ".join(passage.text for passage in document_parts),
        )
        # Aucune sortie `output` : le dictionnaire reste vide.
        self.assertEqual(result.plugin_results, {})


if __name__ == "__main__":
    unittest.main()
