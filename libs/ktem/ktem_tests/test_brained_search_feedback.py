"""Le signal 👍/👎 vient de l'interface, jamais du modèle.

Deux invariants : l'avis est enregistré par le geste humain de l'onglet (avec le
``search_id`` de la dernière recherche), et **aucun outil de l'agent** ne permet
d'écrire un avis — un modèle qui s'attribuerait un 👍 reproduirait exactement le
défaut du `confirmed=True` corrigé pour les plugins.
"""

from __future__ import annotations

import json

import pytest
from ktem import optimizer_kit as kit
from ktem.pages.brained_search import BrainedSearchPage
from ktem.reasoning import brained_agents as ba


@pytest.fixture
def saves_dir(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path / "app_data"))
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    return tmp_path / "saves"


class _Page:
    """Page nue : ces handlers ne lisent rien de l'instance."""


@pytest.fixture
def page():
    return _Page()


def _feedback(page, verdict, search_id, comment=""):
    """Appelle le handler comme Gradio le ferait (self lié à la page)."""
    return BrainedSearchPage._record_feedback(page, verdict, search_id, comment)


def test_the_interface_records_a_verdict_for_the_last_search(page, saves_dir):
    message = _feedback(page, "good", "abc123", "réponse claire")

    assert "👍" in message and "abc123" in message
    lines = kit.feedback_path().read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry == {
        "ts": entry["ts"],
        "search_id": "abc123",
        "verdict": "good",
        "opened_sources": [],
        "comment": "réponse claire",
        "profile": "",
    }


def test_a_verdict_without_a_search_is_refused(page, saves_dir):
    message = _feedback(page, "bad", "")

    assert "Lancez d'abord une recherche" in message
    assert not kit.feedback_path().exists()


def test_the_verdict_joins_the_search_metrics(page, saves_dir):
    _feedback(page, "bad", "abc123", "hors sujet")

    metrics = kit.search_metrics()

    assert metrics["feedback"]["entries"] == 1
    assert metrics["feedback"]["bad"] == 1
    assert metrics["feedback"]["ratio"] == 0.0
    assert metrics["feedback"]["bad_search_ids"] == ["abc123"]


def test_the_agent_cannot_write_a_verdict(saves_dir):
    """Aucun outil de l'agent n'écrit un avis : le signal reste humain."""
    pipeline = ba.AgentOptimisationPipeline.get_pipeline({}, {})
    names = {tool.spec.name for tool in pipeline._local_tools()}

    assert "record_feedback" not in names
    assert not any("feedback" in name for name in names)
    prompt = ba.optimizer_system_prompt()
    assert "👍" in prompt, "le prompt explique d'où vient le signal"
