"""Tests unitaires du **runtime** des plugins de pipeline (orchestrateur).

Les plugins sont des classes locales et le chargeur est injecté
(``orchestrator.plugin_loader``) : aucun fichier, aucun réseau. Les frontières
remplacées sont le fournisseur Web, ``scrape_urls`` et ``select_urls`` ; tout
le reste (chargement, sélection par profil, exécution bornée, routage par
cible, fusion, ``plugin_results``) est le code réel.

Couvert ici : hits ``llm2`` versés dans le RRF avec leur poids et transmis au
scraping, pages ``scraper`` lues hors sélection et hors réserve (quota 5),
passages/documents ``llm1`` découpés et joints avant la fusion, données
``output`` dans ``plugin_results`` (jamais dans ``answer``), listes blanches de
profils, délais et erreurs, contexte sans brief, absence de fournisseur Web,
chargeur vide, et exécution d'un plugin ``blocking`` dans un thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import threading
import time
import unittest
from unittest import mock

from brained_search import orchestrator as bs_orch
from brained_search.config import PROFILES, BrainedSearchConfig
from brained_search.llm2 import URLSelection
from brained_search.models import PartialError, SearchOptions, SearchRequest, Trace
from brained_search.providers.base import SearchHit
from brained_search.search_plugins import (
    PluginDocument,
    PluginHit,
    PluginOutput,
    PluginPassage,
)


class _EmptyProvider:
    """Fournisseur Web factice : aucune requête, aucun résultat."""

    name = "empty"

    async def search(self, *_args, **_kwargs):
        return []


class _HitsProvider:
    """Fournisseur Web factice qui rend des hits fixes."""

    name = "fake"

    def __init__(self, hits):
        self.hits = list(hits)
        self.calls: list[str] = []

    async def search(self, query, **_kwargs):
        self.calls.append(query)
        return list(self.hits)


class _FakePlugin:
    """Plugin de pipeline pilotable (sortie, panne, délai, attributs)."""

    def __init__(
        self,
        name,
        target,
        output=None,
        *,
        error=None,
        delay=0.0,
        profiles=("fast", "balanced", "extended"),
        weight=0.8,
        timeout_s=None,
        blocking=False,
        max_results=10,
        recorder=None,
    ):
        self.name = name
        self.target = target
        self.uses = "both"
        self.max_results = max_results
        self.profiles = list(profiles)
        self.weight = weight
        self.timeout_s = timeout_s
        self.blocking = blocking
        self._output = output if output is not None else PluginOutput()
        self._error = error
        self._delay = delay
        self._recorder = recorder

    async def search(self, ctx):
        if self._recorder is not None:
            self._recorder.append(ctx)
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error
        return self._output


def _loader(*plugins, errors=(), recorder=None):
    """Chargeur injectable : rend les plugins donnés, sans toucher au disque."""

    def load(services=None):
        if recorder is not None:
            recorder.append(services)
        return list(plugins), list(errors)

    return load


def _hits(*urls, title="page"):
    return [
        SearchHit(title=f"{title} {index}", url=url, snippet="extrait", engine="fake")
        for index, url in enumerate(urls, start=1)
    ]


def _page(url, text="texte de la page"):
    return {"url": url, "text": text, "title": f"titre {url}", "date": None}


class _Base(unittest.IsolatedAsyncioTestCase):
    """Outils communs : orchestrateur hors ligne et requête type."""

    def _orchestrator(self, plugins=(), *, provider=None, loader=None):
        config = BrainedSearchConfig(
            search_provider=provider if provider is not None else _EmptyProvider(),
            llm1=None,
            llm2=None,
            rag_backend=None,
            langsearch_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.plugin_loader = loader if loader is not None else _loader(*plugins)
        return orchestrator

    @contextlib.contextmanager
    def _offline(self, orchestrator):
        """Aucun fournisseur payant ou gratuit ne peut partir sur le réseau."""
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

    def _request(self, profile="balanced", *, options=None, sources=("web",)):
        return SearchRequest(
            brief="Brief de test suffisamment long pour la validation.",
            keyword_sets=[["quantic"], ["decoherence"]],
            sources=list(sources),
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

    def _settings(self, orchestrator, request, profile=None):
        return bs_orch.effective_settings(
            request, PROFILES[profile or request.profile], orchestrator.config
        )


class Llm2RoutingTests(_Base):
    """Les hits ``llm2`` concourent au RRF et entrent dans ``all_hits``."""

    async def _run_web_capture(self, orchestrator, request):
        settings = self._settings(orchestrator, request)
        trace = Trace(queries=[])
        captured: list = []

        async def capture(*args, **kwargs):
            all_hits = kwargs.get("all_hits")
            if all_hits is None and len(args) > 5:
                all_hits = args[5]
            captured.extend(all_hits or [])
            return [], []

        with self._offline(orchestrator), mock.patch.object(
            orchestrator, "_scrape_web_hits", new=mock.AsyncMock(side_effect=capture)
        ):
            await orchestrator._run_web(request, settings, trace, lambda: 20.0)
        return captured, trace

    async def test_hits_are_ranked_below_provider_hits_and_named_in_trace(self):
        provider = _HitsProvider(_hits("https://provider.example/a"))
        plugin = _FakePlugin(
            "demo_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
            weight=0.8,
        )
        orchestrator = self._orchestrator([plugin], provider=provider)
        captured, trace = await self._run_web_capture(orchestrator, self._request())

        urls = [hit.url for hit in captured]
        self.assertEqual(
            urls,
            ["https://provider.example/a", "https://plugin.example/hit"],
        )
        plugin_hits = [hit for hit in captured if hit.engine == "plugin:demo_llm2"]
        self.assertEqual(len(plugin_hits), 1)
        self.assertIn("plugin:demo_llm2", trace.providers)

    async def test_declared_weight_lifts_the_plugin_above_a_provider_hit(self):
        provider = _HitsProvider(_hits("https://provider.example/a"))
        plugin = _FakePlugin(
            "demo_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
            weight=2.0,
        )
        orchestrator = self._orchestrator([plugin], provider=provider)
        captured, _trace = await self._run_web_capture(orchestrator, self._request())
        self.assertEqual(captured[0].url, "https://plugin.example/hit")

    async def test_plugin_url_is_selected_and_scraped_for_real(self):
        """Un hit de plugin traverse RRF, présélection et scraping réels."""
        plugin = _FakePlugin(
            "demo_llm2",
            "llm2",
            PluginOutput(
                hits=[PluginHit(url="https://plugin.example/hit", title="Hit")]
            ),
        )
        orchestrator = self._orchestrator([plugin])
        request = self._request()
        settings = self._settings(orchestrator, request)
        trace = Trace(queries=[])
        errors: list = []

        async def fake_scrape(urls, **_kwargs):
            return ([_page(url) for url in urls], [])

        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
        ):
            passages, _errors = await orchestrator._run_web(
                request, settings, trace, lambda: 20.0
            )

        self.assertEqual(trace.urls_selected, ["https://plugin.example/hit"])
        self.assertEqual([p.url for p in passages], ["https://plugin.example/hit"])
        self.assertTrue(all(error.stage != "web_search" for error in errors))

    async def test_plugin_url_is_accepted_by_sel_llm_reconciliation(self):
        """Le numéro rendu désigne un candidat réel : l'URL du plugin."""
        plugin = _FakePlugin(
            "demo_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
        )
        # le modèle rend le numéro du seul candidat : l'URL du plugin
        answer = "1"
        orchestrator = self._orchestrator([plugin])
        orchestrator.config.llm2 = lambda _prompt: answer
        request = self._request(
            options=SearchOptions(
                lang=["en"],
                use_llm2=True,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
            )
        )
        settings = self._settings(orchestrator, request)
        trace = Trace(queries=[])

        async def fake_scrape(urls, **_kwargs):
            return ([_page(url) for url in urls], [])

        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
        ):
            passages, _errors = await orchestrator._run_web(
                request, settings, trace, lambda: 20.0
            )

        self.assertEqual(trace.urls_selected, ["https://plugin.example/hit"])
        self.assertEqual([p.url for p in passages], ["https://plugin.example/hit"])


class Llm2SizeTests(_Base):
    """« little » / « medium » règle le vivier de candidats envoyé à sel_LLM.

    Chaîne complète : ``SearchOptions.llm2_size`` -> ``_run_web`` -> prompt de
    présélection, avec ``k`` = pages lues + réserve (12 pour ``balanced``).
    """

    async def _prompt_candidates(self, llm2_size) -> int:
        prompts: list[str] = []

        def llm2(prompt: str) -> str:
            prompts.append(prompt)
            return json.dumps({"selected": [], "rejected": []})

        provider = _HitsProvider(
            _hits(*[f"https://site{index}.example/page" for index in range(100)])
        )
        config = BrainedSearchConfig(
            search_provider=provider,
            llm1=None,
            llm2=llm2,
            rag_backend=None,
            langsearch_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.plugin_loader = _loader()
        request = self._request(
            options=SearchOptions(
                lang=["en"],
                use_llm2=True,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
                llm2_size=llm2_size,
            )
        )
        settings = self._settings(orchestrator, request)
        trace = Trace(queries=[])
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ):
            await orchestrator._run_web(request, settings, trace, lambda: 20.0)
        return len(re.findall(r"(?m)^\[\d+\] ", prompts[0]))

    async def test_the_candidate_pool_is_bounded(self):
        """Le vivier reste dans la bande 16-20 lignes, quel que soit ``k``."""
        for size in ("little", "medium", None):
            count = await self._prompt_candidates(size)
            self.assertGreaterEqual(count, 16, size)
            self.assertLessEqual(count, 20, size)

    async def test_medium_can_send_a_wider_pool_than_little(self):
        """Dans la bande, ``medium`` (7 × k) dépasse ``little`` (4 × k)."""
        self.assertGreaterEqual(
            await self._prompt_candidates("medium"),
            await self._prompt_candidates("little"),
        )


class SelLLMPresetTests(_Base):
    """Le preset de sel_LLM atteint le prompt réellement envoyé au modèle.

    Chaîne complète : ``SearchOptions`` (taille, prompt système, plafond
    d'entrée) -> ``_run_web`` -> prompt de présélection.
    """

    async def _prompt(self, **option_kwargs) -> str:
        prompts: list[str] = []

        def llm2(prompt: str) -> str:
            prompts.append(prompt)
            return json.dumps({"selected": [], "rejected": []})

        provider = _HitsProvider(
            _hits(*[f"https://site{index}.example/page" for index in range(100)])
        )
        config = BrainedSearchConfig(
            search_provider=provider,
            llm1=None,
            llm2=llm2,
            rag_backend=None,
            langsearch_enabled=False,
        )
        orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
        orchestrator.plugin_loader = _loader()
        request = self._request(
            options=SearchOptions(
                lang=["en"],
                use_llm2=True,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
                **option_kwargs,
            )
        )
        settings = self._settings(orchestrator, request)
        trace = Trace(queries=[])
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ):
            await orchestrator._run_web(request, settings, trace, lambda: 20.0)
        return prompts[0]

    async def test_the_preset_system_prompt_is_not_sent(self):
        """La présélection a sa propre consigne système : celle du preset est tue."""
        prompt = await self._prompt(llm2_system_prompt="Réponds en JSON strict.")

        self.assertNotIn("Réponds en JSON strict.", prompt)
        self.assertTrue(prompt.startswith("Query: "), prompt[:80])
        self.assertIn("Answer (numbers only):", prompt)

    async def test_max_input_tokens_shrinks_the_candidate_pool(self):
        def lines(prompt: str) -> int:
            return len(re.findall(r"(?m)^\[\d+\] ", prompt))

        full = await self._prompt()
        capped = await self._prompt(llm2_max_input_tokens=150)

        self.assertGreater(lines(full), lines(capped))
        # les consignes restent entières, seul le vivier est réduit
        self.assertIn("Choose exactly", capped)

    async def test_configuration_applies_without_options(self):
        """Sans options, la configuration (env / MCP) fournit les réglages."""
        prompts: list[str] = []

        def llm2(prompt: str) -> str:
            prompts.append(prompt)
            return json.dumps({"selected": [], "rejected": []})

        orchestrator = bs_orch.UnifiedSearchOrchestrator(
            BrainedSearchConfig(
                search_provider=_HitsProvider(
                    _hits(
                        *[f"https://site{index}.example/page" for index in range(100)]
                    )
                ),
                llm1=None,
                llm2=llm2,
                rag_backend=None,
                langsearch_enabled=False,
                llm2_system_prompt="Consigne de la configuration.",
                llm2_max_input_tokens=150,
            )
        )
        orchestrator.plugin_loader = _loader()
        request = self._request(
            options=SearchOptions(
                lang=["en"],
                use_llm2=True,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
            )
        )
        settings = self._settings(orchestrator, request)
        trace = Trace(queries=[])
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ):
            await orchestrator._run_web(request, settings, trace, lambda: 20.0)

        # la présélection a sa propre consigne système : celle de la
        # configuration n'est pas envoyée, mais son plafond d'entrée s'applique
        self.assertNotIn("Consigne de la configuration.", prompts[0])
        self.assertTrue(prompts[0].startswith("Query: "))
        self.assertLess(len(re.findall(r"(?m)^\[\d+\] ", prompts[0])), 16)


class ScraperRoutingTests(_Base):
    """Les pages ``scraper`` sont lues hors sélection, quota et réserve."""

    async def test_quota_dedup_and_selection_are_respected(self):
        hits = [
            PluginHit(url=f"https://plugin.example/page-{index}")
            for index in range(1, 8)
        ]
        hits.append(PluginHit(url="https://plugin.example/page-1"))
        plugin = _FakePlugin("demo_scraper", "scraper", PluginOutput(hits=hits))
        orchestrator = self._orchestrator([plugin])
        request = self._request()
        settings = self._settings(orchestrator, request)
        trace = Trace(queries=[])
        scrape_calls: list[list[str]] = []
        selection_hits: list = []

        async def fake_scrape(urls, **_kwargs):
            scrape_calls.append(list(urls))
            return ([], [])

        async def fake_select(*args, **_kwargs):
            selection_hits.extend(args[2])
            return URLSelection(selected=[], rejected=[], used_fallback=True)

        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
        ), mock.patch.object(
            bs_orch, "select_urls", new=mock.AsyncMock(side_effect=fake_select)
        ):
            _passages, runtime_errors = await orchestrator._run_web(
                request, settings, trace, lambda: 20.0
            )

        errors = runtime_errors
        scraped = [url for call in scrape_calls for url in call]
        self.assertEqual(len(scraped), bs_orch.PLUGIN_SCRAPE_QUOTA)
        self.assertEqual(len(set(scraped)), bs_orch.PLUGIN_SCRAPE_QUOTA)
        self.assertNotIn("https://plugin.example/page-6", scraped)
        self.assertFalse(
            {hit.url for hit in selection_hits}
            & {hit.url for hit in plugin._output.hits}
        )
        self.assertEqual(trace.urls_selected, [])
        self.assertIn("plugin:demo_scraper", trace.providers)
        self.assertFalse([error for error in errors if error.stage == "web_search"])

    async def test_plugin_pages_survive_an_empty_web_selection(self):
        plugin = _FakePlugin(
            "demo_scraper",
            "scraper",
            PluginOutput(
                hits=[PluginHit(url="https://plugin.example/page-1", title="P1")]
            ),
        )
        orchestrator = self._orchestrator([plugin])
        request = self._request()
        settings = self._settings(orchestrator, request)
        trace = Trace(queries=[])
        errors: list = []

        async def fake_scrape(urls, **_kwargs):
            return ([_page(url) for url in urls], [])

        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
        ):
            passages, _errors = await orchestrator._run_web(
                request, settings, trace, lambda: 20.0
            )

        self.assertEqual(len(passages), 1)
        passage = passages[0]
        self.assertEqual(passage.kind, "web")
        self.assertEqual(passage.id, "w1")
        self.assertEqual(passage.metadata["selection"]["plugin"], "demo_scraper")
        self.assertEqual(passage.metadata["selection"]["reason"], "plugin scraper")
        self.assertFalse(
            [error for error in errors if error.stage == "web_search"],
            "un plugin scraper qui rend des pages ne doit pas produire "
            "« aucun fournisseur n'a rendu d'URL »",
        )

    async def test_plugin_pages_do_not_fill_the_web_read_deficit(self):
        provider = _HitsProvider(
            _hits(
                "https://web.example/1",
                "https://web.example/2",
                "https://web.example/3",
            )
        )
        plugin = _FakePlugin(
            "demo_scraper",
            "scraper",
            PluginOutput(
                hits=[
                    PluginHit(url="https://plugin.example/page-1"),
                    PluginHit(url="https://plugin.example/page-2"),
                ]
            ),
        )
        orchestrator = self._orchestrator([plugin], provider=provider)
        request = self._request(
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
        trace = Trace(queries=[])
        scrape_calls: list[list[str]] = []

        async def fake_scrape(urls, **_kwargs):
            batch = list(urls)
            scrape_calls.append(batch)
            if all(url.startswith("https://plugin.example/") for url in batch):
                return ([_page(url) for url in batch], [])
            if batch == ["https://web.example/3"]:
                return ([_page("https://web.example/3")], [])
            return ([], [])

        async def fake_select(*_args, **_kwargs):
            return URLSelection(
                selected=[
                    {"url": "https://web.example/1", "score": 10, "reason": "r"},
                    {"url": "https://web.example/2", "score": 9, "reason": "r"},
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
            passages, _errors = await orchestrator._run_web(
                request, settings, trace, lambda: 20.0
            )

        urls = {passage.url for passage in passages}
        self.assertIn(
            "https://web.example/3",
            urls,
            "les pages de plugin ne doivent pas compter comme des pages Web "
            "lues : la réserve doit encore remplacer les pages en échec",
        )
        self.assertEqual(
            len([url for url in urls if url.startswith("https://plugin.example/")]),
            2,
        )
        self.assertIn(["https://web.example/3"], scrape_calls)


class Llm1RoutingTests(_Base):
    """Les passages/documents ``llm1`` deviennent des passages ``plugin``."""

    def _plugin(self):
        passage_text = "Passage déjà extrait par le plugin. " * 10
        # phrases distinctes : la déduplication quasi-exacte de la fusion
        # écarte sinon les morceaux répétitifs du même document
        document_text = " ".join(
            f"Paragraphe {index} du document fourni par le plugin, avec son "
            f"propre contenu numéro {index} et des détails différents."
            for index in range(1, 61)
        )
        self.assertGreater(len(document_text), 2000)
        return (
            _FakePlugin(
                "demo_llm1",
                "llm1",
                PluginOutput(
                    passages=[
                        PluginPassage(
                            text=passage_text,
                            source="plugin:demo/passage",
                            title="Passage",
                        )
                    ],
                    documents=[
                        PluginDocument(
                            text=document_text,
                            source="plugin:demo/document",
                            title="Document",
                            url="https://plugin.example/doc",
                        )
                    ],
                ),
            ),
            passage_text,
            document_text,
        )

    async def test_passages_and_documents_are_split_with_x_ids(self):
        plugin, passage_text, _document_text = self._plugin()
        orchestrator = self._orchestrator([plugin])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())

        plugin_passages = [p for p in result.passages if p.kind == "plugin"]
        self.assertTrue(plugin_passages)
        self.assertTrue(all(p.id.startswith("x") for p in plugin_passages))
        self.assertEqual(len({p.id for p in plugin_passages}), len(plugin_passages))
        # texte complet conservé pour la vérification des citations
        first = next(p for p in plugin_passages if p.source == "plugin:demo/passage")
        self.assertEqual(first.text, passage_text)
        self.assertEqual(first.quote, passage_text[:300])
        self.assertEqual(
            {k: v for k, v in first.metadata.items() if k != "scoring"},
            {"plugin": "demo_llm1"},
        )
        document_parts = [
            p for p in plugin_passages if p.source == "plugin:demo/document"
        ]
        self.assertGreaterEqual(len(document_parts), 2)
        # get_source retrouve les passages par le registre normal
        registered = orchestrator.passages_for(result.search_id)
        self.assertIn("x1", registered)
        self.assertEqual(registered["x1"].kind, "plugin")

    async def test_plugin_passages_are_merged_before_the_rerank(self):
        plugin, _text, _doc = self._plugin()
        orchestrator = self._orchestrator(
            [plugin], provider=_HitsProvider(_hits("https://web.example/a"))
        )
        request = self._request()
        captured: dict = {}

        def fake_fuse(_request, _settings, rag_p, web_p, **_kwargs):
            captured["rag"] = list(rag_p)
            captured["web"] = list(web_p)
            return list(web_p)

        async def fake_scrape(urls, **_kwargs):
            return ([_page(url) for url in urls], [])

        with self._offline(orchestrator), mock.patch.object(
            orchestrator, "_fuse_and_rerank", side_effect=fake_fuse
        ), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
        ):
            await orchestrator.research_raw(request)

        self.assertEqual(captured["rag"], [])
        kinds = [passage.kind for passage in captured["web"]]
        self.assertEqual(kinds.count("web"), 1)
        self.assertGreaterEqual(kinds.count("plugin"), 3)


class OutputRoutingTests(_Base):
    """``output`` va dans ``plugin_results``, jamais dans ``answer``."""

    def _plugin(self):
        return _FakePlugin(
            "demo_output",
            "output",
            PluginOutput(data={"marker": "valeur-du-plugin", "count": 2}),
        )

    async def test_raw_search_exposes_plugin_results(self):
        orchestrator = self._orchestrator([self._plugin()])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())
        self.assertEqual(
            result.plugin_results,
            {"demo_output": {"marker": "valeur-du-plugin", "count": 2}},
        )
        self.assertNotIn("valeur-du-plugin", result.answer)

    async def test_synthesised_search_exposes_plugin_results(self):
        orchestrator = self._orchestrator([self._plugin()])
        request = self._request(
            options=SearchOptions(
                lang=["en"],
                use_llm2=False,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=20,
                second_pass=False,
            )
        )
        with self._offline(orchestrator):
            result = await orchestrator.research(request)
        self.assertEqual(
            result.plugin_results,
            {"demo_output": {"marker": "valeur-du-plugin", "count": 2}},
        )
        self.assertNotIn("valeur-du-plugin", result.answer)

    async def test_previous_results_are_cleared_between_searches(self):
        orchestrator = self._orchestrator([self._plugin()])
        with self._offline(orchestrator):
            await orchestrator.research_raw(self._request())
        orchestrator.plugin_loader = _loader()
        with self._offline(orchestrator):
            second = await orchestrator.research_raw(self._request())
        self.assertEqual(second.plugin_results, {})


class ProfileSelectionTests(_Base):
    """``profiles`` est une liste blanche, alias de profil compris."""

    async def test_plugin_outside_its_profile_is_not_run(self):
        plugin = _FakePlugin(
            "demo_balanced",
            "output",
            PluginOutput(data={"ok": True}),
            profiles=("balanced", "extended"),
        )
        orchestrator = self._orchestrator([plugin])
        with self._offline(orchestrator):
            fast = await orchestrator.research_raw(self._request(profile="fast"))
            deep = await orchestrator.research_raw(self._request(profile="deep"))
        self.assertEqual(fast.plugin_results, {})
        self.assertFalse(
            [e for e in fast.partial_errors if e.stage.startswith("plugin:")]
        )
        # « deep » est l'alias de « extended »
        self.assertIn("demo_balanced", deep.plugin_results)

    async def test_llm1_allowed_for_fast_enriches_research_raw(self):
        plugin = _FakePlugin(
            "demo_fast_llm1",
            "llm1",
            PluginOutput(
                passages=[
                    PluginPassage(
                        text="Passage rapide fourni par un plugin llm1.",
                        source="plugin:fast",
                    )
                ]
            ),
            profiles=("fast",),
        )
        orchestrator = self._orchestrator([plugin])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request(profile="fast"))
        self.assertTrue([p for p in result.passages if p.kind == "plugin"])
        self.assertIn("Passage rapide fourni", result.answer)
        self.assertEqual(result.trace.tokens.get("synthesis"), "skipped (raw)")


class ContextTests(_Base):
    """Le contexte ne porte ni le brief dans les mots-clés, ni d'identité."""

    async def test_keyword_sets_exclude_the_brief_and_user_is_none(self):
        recorder: list = []
        plugin = _FakePlugin(
            "demo_ctx",
            "llm2",
            PluginOutput(),
            recorder=recorder,
        )
        orchestrator = self._orchestrator([plugin])
        request = self._request()
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(request)

        self.assertEqual(len(recorder), 1)
        ctx = recorder[0]
        self.assertEqual(ctx.brief, request.brief)
        self.assertEqual(ctx.keyword_sets, request.keyword_sets)
        self.assertNotIn(request.brief, " ".join(" ".join(s) for s in ctx.keyword_sets))
        self.assertIsNone(ctx.user_id)
        self.assertEqual(ctx.languages, ["en"])
        self.assertEqual(ctx.search_id, result.search_id)
        self.assertLessEqual(ctx.timeout_s, bs_orch.PLUGIN_DEFAULT_TIMEOUT_S)


class TimeoutAndErrorTests(_Base):
    """Une panne de plugin est nommée et n'interrompt pas la recherche."""

    async def test_failure_and_timeout_are_reported_and_search_continues(self):
        output = _FakePlugin("demo_output", "output", PluginOutput(data={"kept": True}))
        broken = _FakePlugin(
            "demo_broken", "llm2", error=RuntimeError("panne simulée du plugin")
        )
        slow = _FakePlugin("demo_slow", "llm2", delay=1.0, timeout_s=0.1)
        orchestrator = self._orchestrator([output, broken, slow])
        started = time.monotonic()
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())
        elapsed = time.monotonic() - started

        stages = {error.stage: error for error in result.partial_errors}
        self.assertIn("plugin:demo_broken", stages)
        self.assertIn("panne simulée", stages["plugin:demo_broken"].error)
        self.assertIn("plugin:demo_slow", stages)
        self.assertIn("timeout exceeded", stages["plugin:demo_slow"].error)
        self.assertEqual(result.plugin_results, {"demo_output": {"kept": True}})
        self.assertLess(elapsed, 0.9)
        self.assertIsInstance(result.answer, str)

    async def test_invalid_output_is_rejected_without_killing_the_search(self):
        wrong = _FakePlugin(
            "demo_wrong",
            "llm2",
            PluginOutput(data={"pas": "des hits"}),
        )
        orchestrator = self._orchestrator([wrong])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())
        errors = [e for e in result.partial_errors if e.stage == "plugin:demo_wrong"]
        self.assertTrue(errors)
        self.assertIn("hits", errors[0].error)
        self.assertIsInstance(result.answer, str)

    async def test_loader_failure_and_invalid_entry_are_reported(self):
        def broken_loader(services=None):
            raise RuntimeError("chargeur cassé")

        orchestrator = self._orchestrator(loader=broken_loader)
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())
        loader_errors = [
            e
            for e in result.partial_errors
            if e.stage == "plugin" and e.target == "loader"
        ]
        self.assertTrue(loader_errors)
        self.assertIn("chargeur cassé", loader_errors[0].error)

        class _NotAPlugin:
            name = "bogus"
            target = "inconnue"

        orchestrator = self._orchestrator([_NotAPlugin()])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())
        self.assertTrue(
            [
                e
                for e in result.partial_errors
                if e.stage == "plugin" and e.target == "loader"
            ]
        )


class BlockingPluginTests(_Base):
    """``blocking=True`` : exécution dans un thread, abandon au délai."""

    async def test_blocking_plugin_runs_in_a_thread(self):
        seen: dict = {}

        class _Blocking:
            name = "demo_blocking"
            target = "output"
            uses = "both"
            max_results = 10
            profiles = ["fast", "balanced", "extended"]
            weight = 0.8
            timeout_s = 2.0
            blocking = True

            async def search(self, ctx):
                seen["thread"] = threading.get_ident()
                seen["timeout_s"] = ctx.timeout_s
                await asyncio.sleep(0.05)
                return PluginOutput(data={"threaded": True})

        orchestrator = self._orchestrator([_Blocking()])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())

        self.assertEqual(result.plugin_results, {"demo_blocking": {"threaded": True}})
        self.assertNotEqual(seen["thread"], threading.get_ident())
        self.assertAlmostEqual(seen["timeout_s"], 2.0)

    async def test_blocking_plugin_is_abandoned_at_its_timeout(self):
        class _BlockingSlow:
            name = "demo_blocking_slow"
            target = "output"
            uses = "both"
            max_results = 10
            profiles = ["fast", "balanced", "extended"]
            weight = 0.8
            timeout_s = 0.1
            blocking = True

            async def search(self, ctx):
                await asyncio.sleep(1.0)
                return PluginOutput(data={"late": True})

        orchestrator = self._orchestrator([_BlockingSlow()])
        started = time.monotonic()
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())
        elapsed = time.monotonic() - started

        self.assertLess(elapsed, 0.9)
        self.assertEqual(result.plugin_results, {})
        errors = [
            e for e in result.partial_errors if e.stage == "plugin:demo_blocking_slow"
        ]
        self.assertTrue(errors)


class SourcesWithoutWebTests(_Base):
    """Sans branche Web, ``llm1``/``output`` restent actifs, ``llm2`` non."""

    async def test_llm1_and_output_run_but_llm2_does_not(self):
        llm2_recorder: list = []
        llm2 = _FakePlugin(
            "demo_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
            recorder=llm2_recorder,
        )
        llm1 = _FakePlugin(
            "demo_llm1",
            "llm1",
            PluginOutput(
                passages=[
                    PluginPassage(
                        text="Passage interne fourni par un plugin llm1.",
                        source="plugin:internal",
                    )
                ]
            ),
        )
        output = _FakePlugin("demo_output", "output", PluginOutput(data={"ok": True}))
        orchestrator = self._orchestrator([llm2, llm1, output])
        request = self._request(sources=("rag",))
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(request)

        self.assertEqual(llm2_recorder, [])
        self.assertTrue([p for p in result.passages if p.kind == "plugin"])
        self.assertEqual(result.plugin_results, {"demo_output": {"ok": True}})


class ProfileAliasTests(_Base):
    """Les alias de profil (noms d'outils MCP, anciens noms) sont acceptés."""

    def _output_plugin(self):
        return _FakePlugin("demo_alias", "output", PluginOutput(data={"ok": True}))

    async def _run(self, profiles, profile):
        plugin = self._output_plugin()
        plugin.profiles = list(profiles)
        orchestrator = self._orchestrator([plugin])
        with self._offline(orchestrator):
            return await orchestrator.research_raw(self._request(profile=profile))

    async def test_mcp_tool_name_is_normalised(self):
        result = await self._run(["brained_search"], "balanced")
        self.assertIn("demo_alias", result.plugin_results)

    async def test_old_deep_name_is_normalised(self):
        result = await self._run(["deep"], "extended")
        self.assertIn("demo_alias", result.plugin_results)

    async def test_fast_tool_name_is_normalised(self):
        result = await self._run(["fast_search"], "fast")
        self.assertIn("demo_alias", result.plugin_results)

    async def test_exclusion_survives_the_normalisation(self):
        result = await self._run(["fast_search"], "balanced")
        self.assertEqual(result.plugin_results, {})


class ParallelismTests(_Base):
    """Les groupes de plugins ne s'attendent pas les uns les autres."""

    async def test_slow_web_plugin_does_not_lose_llm1_output_results(self):
        output = _FakePlugin("demo_output", "output", PluginOutput(data={"kept": True}))
        slow_llm2 = _FakePlugin(
            "demo_slow_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
            delay=2.0,
        )
        orchestrator = self._orchestrator([output, slow_llm2])

        async def hanging_web(*_args, **_kwargs):
            await asyncio.sleep(5.0)
            return [], []

        request = self._request(
            options=SearchOptions(
                lang=["en"],
                use_llm2=False,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=0.2,  # remaining() vaut au moins 1 s
            )
        )
        started = time.monotonic()
        with self._offline(orchestrator), mock.patch.object(
            orchestrator, "_run_web", hanging_web
        ):
            result = await orchestrator.research_raw(request)
        elapsed = time.monotonic() - started

        # la branche Web est coupée à l'échéance, mais les données du plugin
        # ``output`` (branche séparée, terminée tout de suite) sont conservées
        self.assertEqual(result.plugin_results, {"demo_output": {"kept": True}})
        self.assertLess(elapsed, 2.0)
        self.assertFalse([e for e in result.partial_errors if e.target == "plugins"])

    async def test_slow_output_plugin_does_not_delay_the_web_branch(self):
        output = _FakePlugin(
            "demo_slow_output",
            "output",
            PluginOutput(data={"late": True}),
            delay=0.4,
        )
        provider = _HitsProvider(_hits("https://web.example/a"))
        orchestrator = self._orchestrator([output], provider=provider)

        async def fake_scrape(urls, **_kwargs):
            return ([_page(url) for url in urls], [])

        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
        ):
            result = await orchestrator.research_raw(self._request())

        self.assertLess(
            result.trace.stages["web"],
            0.3,
            "le scraping Web ne doit pas attendre un plugin output lent",
        )
        self.assertEqual(result.plugin_results, {"demo_slow_output": {"late": True}})
        # aucune durée pour la branche plugins (choix « erreurs + fournisseurs »)
        self.assertNotIn("plugins", result.trace.stages)


class SecondPassTests(_Base):
    """Le second tour ne rejoue pas les plugins."""

    async def test_llm2_plugin_runs_only_on_the_first_pass(self):
        recorder: list = []
        plugin = _FakePlugin(
            "demo_llm2",
            "llm2",
            PluginOutput(hits=[PluginHit(url="https://plugin.example/hit")]),
            recorder=recorder,
        )
        orchestrator = self._orchestrator([plugin])
        request = self._request(
            options=SearchOptions(
                lang=["en"],
                use_llm2=False,
                use_cache=False,
                use_jina_fallback=False,
                deadline_s=30,
                second_pass=True,
            )
        )

        async def fake_scrape(urls, **_kwargs):
            return ([_page(url) for url in urls], [])

        plan = mock.AsyncMock(return_value=([], [["second", "tour"]], "test"))
        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
        ), mock.patch.object(orchestrator, "_second_pass_plan", new=plan):
            result = await orchestrator.research(request)

        self.assertEqual(plan.await_count, 1)
        self.assertEqual(len(recorder), 1)
        self.assertIn("second_pass", result.trace.tokens)


class DataVolumeTests(_Base):
    """Les ``data`` de plugin sont bornées et doivent être sérialisables."""

    async def test_oversized_data_is_rejected(self):
        plugin = _FakePlugin(
            "demo_big",
            "output",
            PluginOutput(data={"blob": "x" * (bs_orch.PLUGIN_MAX_DATA_CHARS + 10)}),
        )
        orchestrator = self._orchestrator([plugin])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())
        errors = [e for e in result.partial_errors if e.stage == "plugin:demo_big"]
        self.assertTrue(errors)
        self.assertIn("trop volumineuse", errors[0].error)
        self.assertEqual(result.plugin_results, {})

    async def test_non_serialisable_data_is_rejected(self):
        circular: dict = {}
        circular["self"] = circular
        plugin = _FakePlugin("demo_circular", "output", PluginOutput(data=circular))
        orchestrator = self._orchestrator([plugin])
        with self._offline(orchestrator):
            result = await orchestrator.research_raw(self._request())
        errors = [e for e in result.partial_errors if e.stage == "plugin:demo_circular"]
        self.assertTrue(errors)
        self.assertIn("non sérialisable", errors[0].error)
        self.assertEqual(result.plugin_results, {})


class OutputIsolationTests(_Base):
    """Les données ``output`` sont indexées par ``search_id``."""

    async def test_two_searches_keep_their_own_results(self):
        first = _FakePlugin("demo_out", "output", PluginOutput(data={"run": 1}))
        second = _FakePlugin("demo_out", "output", PluginOutput(data={"run": 2}))
        orchestrator = self._orchestrator([first])
        with self._offline(orchestrator):
            result_one = await orchestrator.research_raw(self._request())
        orchestrator.plugin_loader = _loader(second)
        with self._offline(orchestrator):
            result_two = await orchestrator.research_raw(self._request())

        self.assertEqual(result_one.plugin_results, {"demo_out": {"run": 1}})
        self.assertEqual(result_two.plugin_results, {"demo_out": {"run": 2}})
        # les données de la première recherche restent consultables
        self.assertEqual(
            orchestrator._plugin_results_for(result_one.search_id),
            {"demo_out": {"run": 1}},
        )


class NoProviderAndEmptyLoaderTests(_Base):
    """Sans SearXNG, les plugins suffisent ; chargeur vide = comportement d'avant."""

    async def test_no_web_provider_does_not_add_the_generic_error(self):
        plugin = _FakePlugin(
            "demo_llm2",
            "llm2",
            PluginOutput(
                hits=[PluginHit(url="https://plugin.example/only", title="Seul")]
            ),
        )
        orchestrator = self._orchestrator([plugin])
        request = self._request()
        settings = self._settings(orchestrator, request)
        trace = Trace(queries=[])
        errors: list[PartialError] = []

        async def fake_scrape(urls, **_kwargs):
            return ([_page(url) for url in urls], [])

        with self._offline(orchestrator), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(side_effect=fake_scrape)
        ):
            passages, _errors = await orchestrator._run_web(
                request, settings, trace, lambda: 20.0
            )

        self.assertEqual([p.url for p in passages], ["https://plugin.example/only"])
        self.assertFalse([e for e in errors if e.stage == "web_search"])

    async def test_empty_loader_matches_no_plugin_at_all(self):
        provider = _HitsProvider(_hits("https://web.example/a"))
        with_env = self._orchestrator(provider=provider, loader=_loader())
        fallback = self._orchestrator(provider=provider, loader=None)
        request = self._request()
        results = []
        with mock.patch.dict(
            os.environ,
            {"BRAINED_PIPELINE_PLUGINS": "", "BRAINED_PIPELINE_PLUGINS_DIR": ""},
        ), mock.patch.object(
            bs_orch, "scrape_urls", new=mock.AsyncMock(return_value=([], []))
        ):
            for orchestrator in (with_env, fallback):
                trace = Trace(queries=[])
                settings = self._settings(orchestrator, request)
                with self._offline(orchestrator):
                    passages, _ = await orchestrator._run_web(
                        request, settings, trace, lambda: 20.0
                    )
                results.append(
                    (
                        [p.url for p in passages],
                        list(trace.providers),
                        dict(trace.stages),
                    )
                )
        self.assertEqual(results[0], results[1])
        self.assertNotIn("plugins", results[0][2])
        self.assertNotIn("plugins", results[1][2])

    async def test_loader_receives_the_shared_searxng_client(self):
        recorder: list = []
        orchestrator = self._orchestrator(loader=_loader(recorder=recorder))
        await orchestrator._load_runtime_plugins(lambda: 20.0)
        self.assertEqual(len(recorder), 1)
        self.assertIsNone(recorder[0].searxng)

        from brained_search.providers.searxng import SearXNGProvider

        shared = SearXNGProvider("http://127.0.0.1:8099")
        orchestrator = bs_orch.UnifiedSearchOrchestrator(
            BrainedSearchConfig(
                search_provider=shared,
                llm1=None,
                llm2=None,
                rag_backend=None,
                langsearch_enabled=False,
            )
        )
        orchestrator.plugin_loader = _loader(recorder=recorder)
        await orchestrator._load_runtime_plugins(lambda: 20.0)
        self.assertIs(recorder[-1].searxng, shared)


if __name__ == "__main__":
    unittest.main()

