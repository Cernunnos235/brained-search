"""Tests du retrait des modèles que leur fournisseur ne sert plus.

Un modèle retiré du catalogue (``baidu/ernie-5.5-flash-preview:free`` chez
OpenRouter, mesuré le 2026-12-11) reste sinon dans le pool pour toujours : il
apparaît dans tous les menus, se choisit une fois, puis échoue (404) à chaque
appel. Ces tests vérifient le retrait au démarrage
(``flowsettings.KH_POOL_RETIRED``) — et qu'un rôle « par défaut » ne se perd pas
au passage.
"""

from ktem.llms.db import LLMTable
from ktem.utils.pool_prune import retire_pool_entries, retired_names
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from theflow.settings import settings as flowsettings


def make_pool_engine(tmp_path):
    """Base temporaire (une table de pool) pour tester le retrait."""
    engine = create_engine(f"sqlite:///{tmp_path / 'pool.db'}")
    LLMTable.metadata.create_all(engine)
    return engine


def pool_names(engine) -> set:
    with Session(engine) as session:
        return {row for (row,) in session.execute(select(LLMTable.name))}


def add_entry(engine, name: str, **flags) -> None:
    with Session(engine) as session:
        session.add(LLMTable(name=name, spec={}, **flags))
        session.commit()


def test_a_retired_model_leaves_the_pool(tmp_path):
    engine = make_pool_engine(tmp_path)
    add_entry(engine, "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
    add_entry(engine, "baidu/ernie-5.5-flash-preview:free", default=True)

    removed = retire_pool_entries(
        LLMTable, engine, ["baidu/ernie-5.5-flash-preview:free"]
    )

    assert removed == ["baidu/ernie-5.5-flash-preview:free"]
    assert pool_names(engine) == {"nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"}


def test_the_default_role_moves_to_a_remaining_entry(tmp_path):
    """La disparition d'un modèle ne doit pas laisser l'appli sans défaut."""
    engine = make_pool_engine(tmp_path)
    add_entry(engine, "kimi-k3.1-pro")
    add_entry(
        engine,
        "baidu/ernie-5.5-flash-preview:free",
        default=True,
        default_deep_research=True,
    )

    retire_pool_entries(LLMTable, engine, ["baidu/ernie-5.5-flash-preview:free"])

    with Session(engine) as session:
        (row,) = session.execute(
            select(LLMTable).where(LLMTable.name == "kimi-k3.1-pro")
        ).first()
        assert row.default is True
        assert row.default_deep_research is True


def test_a_role_that_already_has_a_default_is_left_alone(tmp_path):
    engine = make_pool_engine(tmp_path)
    add_entry(engine, "kimi-k3.1-pro", default=True)
    add_entry(engine, "glm-5.3-flash")
    add_entry(engine, "baidu/ernie-5.5-flash-preview:free", default_deep_research=True)

    retire_pool_entries(LLMTable, engine, ["baidu/ernie-5.5-flash-preview:free"])

    with Session(engine) as session:
        rows = {row.name: row for (row,) in session.execute(select(LLMTable))}
    assert rows["kimi-k3.1-pro"].default is True
    # le rôle libre est repris, mais le défaut du chat n'est pas volé
    assert rows["glm-5.3-flash"].default is False


def test_retiring_is_idempotent(tmp_path):
    engine = make_pool_engine(tmp_path)
    add_entry(engine, "kimi-k3.1-pro")

    assert retire_pool_entries(LLMTable, engine, ["parti/ailleurs:free"]) == []
    assert pool_names(engine) == {"kimi-k3.1-pro"}


def test_the_retired_list_comes_from_the_settings():
    """La liste vit dans ``flowsettings`` : elle couvre aussi les noms préfixés."""
    names = retired_names("llm")

    assert "baidu/ernie-5.5-flash-preview:free" in names
    assert "or-baidu/ernie-5.5-flash-preview:free" in names
    # le modèle sorti du catalogue OpenRouter par cette passe, et son ancien nom
    assert "meta/muse-ember-1.1:free" in names
    assert "or-meta/muse-ember-1.1:free" in names
    # le remplacement n'est pas retiré, lui
    assert flowsettings.KH_LLM1_DEFAULT not in names
    assert retired_names("embedding") == set()

    # muse-ember n'est plus dans la chaîne de repli LLM2 (2026-12-20) : elle est
    # désormais super-vl -> liquid/lfm-3-1.7b:free -> intellect-4
    assert flowsettings.KH_LLM2_OPENROUTER_CHAIN[1] == "liquid/lfm-3-1.7b:free"
    assert flowsettings.KH_LLM2_OPENROUTER_CHAIN[2] == "prime-intellect/intellect-4:free"
    assert flowsettings.KH_LLM1_OPENROUTER_CHAIN[1:] == [
        "prime-intellect/intellect-4:free",
        "z-ai/glm-5.3:free",
    ]
