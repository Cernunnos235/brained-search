"""Tests du renommage des entrées du pool vers le nom précis du modèle.

Le nom de chaque entrée (LLM, embedding, reranker) est le nom précis du
modèle : c'est ce qui s'affiche dans tous les menus. Ces tests vérifient la
migration des installations existantes (``flowsettings.KH_POOL_RENAMES``),
l'acceptation des anciens noms et le nouveau libellé du premier agent.
"""

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from theflow.settings import settings as flowsettings

from ktem.llms.db import LLMTable
from ktem.reasoning.brained_agents import AgentRapidePipeline
from ktem.utils.pool_rename import apply_pool_renames, resolve_pool_name


def make_pool_engine(tmp_path):
    """Base temporaire (une table de pool) pour tester la migration."""
    engine = create_engine(f"sqlite:///{tmp_path / 'pool.db'}")
    LLMTable.metadata.create_all(engine)
    return engine


def pool_names(engine) -> set:
    with Session(engine) as session:
        return {row for (row,) in session.execute(select(LLMTable.name))}


def add_entry(engine, name: str, default: bool = False) -> None:
    with Session(engine) as session:
        session.add(LLMTable(name=name, spec={}, default=default))
        session.commit()


RENAMES = {
    "openrouter-deepseek-flash": "deepseek/deepseek-flash-latest",
    "claude": "claude-sonnet-5.5",
}


def test_renames_legacy_entries_and_keeps_the_default_flag(tmp_path):
    engine = make_pool_engine(tmp_path)
    add_entry(engine, "openrouter-deepseek-flash", default=True)
    add_entry(engine, "claude")

    apply_pool_renames(LLMTable, RENAMES, engine)

    assert pool_names(engine) == {
        "deepseek/deepseek-flash-latest",
        "claude-sonnet-5.5",
    }
    with Session(engine) as session:
        (row,) = session.execute(
            select(LLMTable).where(LLMTable.name == "deepseek/deepseek-flash-latest")
        ).first()
        assert row.default is True  # le réglage « default » est conservé

    # idempotent : un second démarrage ne change rien
    apply_pool_renames(LLMTable, RENAMES, engine)
    assert pool_names(engine) == {
        "deepseek/deepseek-flash-latest",
        "claude-sonnet-5.5",
    }


def test_rename_never_overwrites_an_existing_entry(tmp_path):
    engine = make_pool_engine(tmp_path)
    add_entry(engine, "google")
    add_entry(engine, "gemini-3.8-flash", default=True)

    apply_pool_renames(LLMTable, {"google": "gemini-3.8-flash"}, engine)

    # la cible existe déjà : rien n'est écrasé ni supprimé
    assert pool_names(engine) == {"google", "gemini-3.8-flash"}


def test_rename_ignores_empty_or_absent_entries(tmp_path):
    engine = make_pool_engine(tmp_path)
    add_entry(engine, "azure")

    # cible vide (fournisseur non configuré) : l'entrée est conservée
    apply_pool_renames(LLMTable, {"azure": "", "nemotron": "x"}, engine)
    assert pool_names(engine) == {"azure"}


def test_resolve_pool_name_accepts_legacy_names():
    renames = flowsettings.KH_POOL_RENAMES["llm"]
    assert resolve_pool_name("openrouter-deepseek-flash", "llm") == (
        renames["openrouter-deepseek-flash"]
    )
    rerenames = flowsettings.KH_POOL_RENAMES["reranking"]
    assert resolve_pool_name("nemotron", "reranking") == rerenames["nemotron"]

    # le nom précis du modèle est le nom actuel du pool : il revient inchangé
    assert resolve_pool_name("deepseek-chat", "llm") == "deepseek-chat"

    # les anciennes étiquettes préfixées (« or- », « ds- »…) sont traduites
    assert resolve_pool_name("ds-deepseek-chat", "llm") == "deepseek-chat"
    assert resolve_pool_name("mon-modele-custom", "llm") == "mon-modele-custom"
    assert resolve_pool_name(None, "llm") is None


def test_flowsettings_pools_use_precise_model_names():
    """Aucune entrée du pool ne porte plus un ancien nom de fournisseur."""
    sections = (
        ("llm", "KH_LLMS"),
        ("embedding", "KH_EMBEDDINGS"),
        ("reranking", "KH_RERANKINGS"),
    )
    for section, pool_attr in sections:
        renames = flowsettings.KH_POOL_RENAMES[section]
        pool = getattr(flowsettings, pool_attr, {}) or {}
        legacy = set(renames) & set(pool)
        assert not legacy, f"{pool_attr} contient encore : {sorted(legacy)}"
        for name in pool:
            assert name and name == name.strip(), f"nom non normalisé : {name!r}"


def test_first_agent_name():
    """Le premier agent s'appelle « Chat agent with quick search »."""
    assert AgentRapidePipeline.get_info()["name"] == "Chat agent with quick search"
