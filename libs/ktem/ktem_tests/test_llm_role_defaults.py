"""Tests des trois « Set as default » de Resources → LLMs → View.

Trois rôles d'agent ont leur propre modèle par défaut : l'agent de chat à
recherche rapide (qui sert aussi tout composant sans modèle propre), l'agent de
recherche profonde et l'agent d'optimisation. Un rôle sans modèle propre suit
celui du chat — c'est ce qui garantit que « Simple QA » et consorts continuent
de fonctionner comme avant.

Deux mécanismes sont couverts ici : le stockage (une colonne par rôle, avec la
migration des bases créées avant ces colonnes) et l'affichage.
"""

import gradio as gr
from ktem.llms import manager as llm_manager
from ktem.llms import ui as llm_ui
from ktem.llms.db import LLMTable
from ktem.utils.pool_columns import ensure_boolean_columns
from sqlalchemy import create_engine, text
from theflow.settings import settings as flowsettings

ROLE_COLUMNS = ("default_deep_research", "default_optimization")
LEGACY_SCHEMA = (
    "CREATE TABLE llm_table ("
    "name VARCHAR NOT NULL PRIMARY KEY, "
    "spec JSON, "
    '"default" BOOLEAN)'
)


def make_engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'pool.db'}")
    LLMTable.metadata.create_all(engine)
    return engine


def make_manager(monkeypatch, engine):
    """Gestionnaire branché sur une base temporaire (aucune graine d'env)."""
    monkeypatch.setattr(llm_manager, "engine", engine)
    monkeypatch.setattr(llm_manager, "deserialize", lambda spec, safe=False: spec)
    monkeypatch.setattr(flowsettings, "KH_LLMS", {}, raising=False)
    return llm_manager.LLMManager()


def test_each_role_keeps_its_own_default(tmp_path, monkeypatch):
    pool = make_manager(monkeypatch, make_engine(tmp_path))
    pool.add("petit-modele", spec={"model": "petit"}, defaults={"chat": True})
    pool.add(
        "gros-modele",
        spec={"model": "gros"},
        defaults={"deep_research": True, "optimization": True},
    )

    assert pool.get_default_name("chat") == "petit-modele"
    assert pool.get_default_name("deep_research") == "gros-modele"
    assert pool.get_default_name("optimization") == "gros-modele"
    # le tableau montre les rôles de chaque entrée, pas un simple booléen
    assert pool.default_roles("petit-modele") == ["chat"]
    assert pool.default_roles("gros-modele") == ["deep_research", "optimization"]


def test_a_role_without_default_follows_the_chat_default(tmp_path, monkeypatch):
    """« Simple QA » et consorts n'ont pas de réglage : ils suivent le chat."""
    pool = make_manager(monkeypatch, make_engine(tmp_path))
    pool.add("petit-modele", spec={"model": "petit"}, default=True)
    pool.add("gros-modele", spec={"model": "gros"})

    assert pool.default_names() == {
        "chat": "petit-modele",
        "deep_research": "petit-modele",
        "optimization": "petit-modele",
    }


def test_setting_a_role_default_clears_the_previous_one(tmp_path, monkeypatch):
    pool = make_manager(monkeypatch, make_engine(tmp_path))
    pool.add("a", spec={"model": "a"}, defaults={"deep_research": True})
    pool.add("b", spec={"model": "b"})

    pool.update(
        "b",
        spec={"model": "b"},
        defaults={"chat": False, "deep_research": True, "optimization": False},
    )

    assert pool.get_default_name("deep_research") == "b"
    assert pool.default_roles("a") == []


def test_saving_an_entry_leaves_roles_it_does_not_mention(tmp_path, monkeypatch):
    """Un appelant qui ne connaît que ``default`` ne doit rien casser."""
    pool = make_manager(monkeypatch, make_engine(tmp_path))
    pool.add(
        "modele", spec={"model": "m"}, defaults={"chat": True, "optimization": True}
    )

    pool.update("modele", spec={"model": "m2"}, default=True)

    assert pool.get_default_name("chat") == "modele"
    assert pool.get_default_name("optimization") == "modele"


def test_unknown_role_is_rejected(tmp_path, monkeypatch):
    pool = make_manager(monkeypatch, make_engine(tmp_path))

    try:
        pool.add("modele", spec={"model": "m"}, defaults={"recherche": True})
    except ValueError as error:
        assert "recherche" in str(error)
    else:  # pragma: no cover - le rôle inconnu doit lever
        raise AssertionError("un rôle inconnu doit être refusé")


def test_role_columns_are_added_to_an_existing_table(tmp_path):
    """Une base créée avant les rôles reçoit les colonnes, sans perdre le chat."""
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with engine.begin() as connection:
        connection.execute(text(LEGACY_SCHEMA))
        connection.execute(
            text(
                'INSERT INTO llm_table (name, spec, "default") '
                "VALUES ('ancien', '{}', 1)"
            )
        )

    added = ensure_boolean_columns(LLMTable, engine, ROLE_COLUMNS)

    assert added == list(ROLE_COLUMNS)
    # idempotent : au démarrage suivant il n'y a plus rien à ajouter
    assert ensure_boolean_columns(LLMTable, engine, ROLE_COLUMNS) == []
    with engine.begin() as connection:
        row = connection.execute(
            text(
                'SELECT "default", default_deep_research, default_optimization '
                "FROM llm_table WHERE name = 'ancien'"
            )
        ).one()
    assert bool(row[0]) is True  # le défaut du chat est conservé
    assert bool(row[1]) is False  # les nouveaux rôles suivent le chat
    assert bool(row[2]) is False


def test_the_three_openai_compatible_providers_are_offered(tmp_path, monkeypatch):
    pool = make_manager(monkeypatch, make_engine(tmp_path))
    labels = list(pool.vendors().keys())

    assert [
        "Provider 1 OpenAI compatible API 1",
        "Provider 2 OpenAI compatible API 2",
        "Provider 3 OpenAI compatible API 3",
    ] == [label for label in labels if label.startswith("Provider ")]
    # trois classes distinctes, donc trois entrées de menu distinctes
    classes = [
        pool.vendors()[label] for label in labels if label.startswith("Provider ")
    ]
    assert len({vendor.__qualname__ for vendor in classes}) == 3


def test_the_table_shows_the_roles_of_each_entry(monkeypatch):
    class FakeManager:
        def info(self):
            return {
                "petit-modele": {
                    "name": "petit-modele",
                    "spec": {"__type__": "kotaemon.llms.ChatOpenAI", "model": "petit"},
                    "default": True,
                    "defaults": {
                        "chat": True,
                        "deep_research": False,
                        "optimization": False,
                    },
                    "provider_settings": True,
                },
                "gros-modele": {
                    "name": "gros-modele",
                    "spec": {"__type__": "kotaemon.llms.ChatOpenAI", "model": "gros"},
                    "default": False,
                    "defaults": {
                        "chat": False,
                        "deep_research": True,
                        "optimization": True,
                    },
                    "provider_settings": True,
                },
            }

    monkeypatch.setattr(llm_ui, "llms", FakeManager())
    with gr.Blocks():
        page = llm_ui.LLMManagement(object())

    table = page.list_llms()

    assert dict(zip(table["name"], table["default"])) == {
        "petit-modele": "chat",
        "gros-modele": "deep research, optimization",
    }
