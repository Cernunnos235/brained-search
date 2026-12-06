"""Tests des exports et des erreurs de l'onglet « Unified search ».

Les exports Markdown/JSON sont écrits sous ``GRADIO_TEMP_DIR`` (seul chemin que
Gradio sert) et purgés au lancement suivant ; une exception de l'orchestrateur
est rendue dans l'onglet avec la trace partielle au lieu de laisser la zone de
statut muette.
"""

import asyncio
import inspect
import time
from pathlib import Path

import pytest

from brained_search.models import SearchRequest, SearchOptions, SearchResult, Trace
from ktem.pages import brained_search as page


def test_exports_are_written_under_gradio_temp_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    result = SearchResult(search_id="abc123", answer="ok")

    md_path, json_path = page.BrainedSearchPage._exports(result)

    expected = tmp_path / page.EXPORTS_DIRNAME
    assert Path(md_path).parent == expected
    assert Path(json_path).parent == expected
    assert Path(md_path).exists() and Path(json_path).exists()
    # un fichier par recherche : deux exports ne s'écrasent pas
    assert "abc123" in Path(md_path).name


def test_exports_fall_back_to_the_system_temp_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    monkeypatch.setattr(page.tempfile, "gettempdir", lambda: str(tmp_path))

    assert page.exports_directory() == str(tmp_path / page.EXPORTS_DIRNAME)


def test_previous_exports_are_purged_at_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    directory = Path(page.exports_directory())
    directory.mkdir(parents=True)
    (directory / "vieux.md").write_text("ancien", encoding="utf-8")

    page.BrainedSearchPage._on_app_created(object.__new__(page.BrainedSearchPage))

    assert not directory.exists()


def _request() -> SearchRequest:
    return SearchRequest(
        brief="délai par défaut de SearXNG",
        keyword_sets=[["searxng", "délai"]],
        sources=["web"],
        profile="brained_search",
        options=SearchOptions(deadline_s=75.0),
    )


def test_failure_markdown_reports_the_partial_trace():
    class _Orchestrator:
        last_trace = Trace(
            queries=["searxng délai", "web: rrf"],
            stages={"web": 1.25},
            pages_failed=[{"url": "https://example.org", "error": "timeout"}],
        )

    text = page.BrainedSearchPage._failure_markdown(
        _Orchestrator(), _request(), time.monotonic()
    )

    assert "profile `brained_search`" in text
    assert "deadline 75.0 s" in text
    assert "`web: rrf`" in text
    assert "web : 1.25s" in text
    assert "https://example.org — timeout" in text


def test_failure_markdown_survives_an_orchestrator_without_trace():
    class _Orchestrator:
        last_trace = None

    text = page.BrainedSearchPage._failure_markdown(
        _Orchestrator(), _request(), time.monotonic()
    )

    assert "Elapsed" in text


def _run_kwargs(**overrides) -> dict:
    """Tous les champs du formulaire, comme le câblage des événements les passe."""
    values = {
        name: "" for name in inspect.signature(page.BrainedSearchPage._run).parameters
    }
    values.update(
        {
            "brief": "délai par défaut de SearXNG",
            "keyword_raw": "searxng, délai",
            "auto_plan": False,
            "sources": ["web"],
            "profile": "brained_search",
            "collections": [],
            "lang": ["fr"],
            "categories": ["general"],
            "max_urls": "8",
            "max_passages": "40",
            "max_tokens": "45000",
            "deadline": "75",
            "output": "synthesis",
            "results_per_query": "25",
            "query_variants": "0",
            "rag_top_k": "15",
            "max_urls_per_domain": "3",
            "max_passages_per_url": "7",
            "page_timeout": "10",
            "max_page_bytes": "2000000",
            "langsearch_count": "10",
            "langsearch_text_chars": "0",
            "langsearch_timeout": "8",
            "anysearch_enabled": True,
            "anysearch_api_key": "",
            "llm1_timeout": "60",
            "llm2_timeout": "30",
            "user_id": 7,
            "progress": lambda *args, **kwargs: None,
        }
    )
    values.update(overrides)
    values.pop("self", None)
    return values


@pytest.fixture
def failing_orchestrator(monkeypatch):
    class _Orchestrator:
        config = type("_Config", (), {"langsearch_api_key": None, "anysearch_api_key": None})()
        last_trace = Trace(queries=["searxng délai"], stages={"web": 0.5})

        async def research(self, request):
            raise RuntimeError("boom")

    orchestrator = _Orchestrator()
    monkeypatch.setattr(
        "ktem.brained_search_bridge.get_orchestrator",
        lambda *_args, **_kwargs: orchestrator,
    )
    return orchestrator


def test_run_shows_the_error_and_the_partial_trace(failing_orchestrator):
    page_obj = object.__new__(page.BrainedSearchPage)
    page_obj._app = object()

    outputs = asyncio.run(page.BrainedSearchPage._run(page_obj, **_run_kwargs()))

    status = outputs[0]
    assert status.startswith("❌ Search failed")
    assert "RuntimeError: boom" in status
    assert "web : 0.5s" in status
