"""Tests du pont « Settings → Provider settings » → pool ktem.

Le pont lit ``providers.json`` (chemin injecté), les clés dans l'environnement
(fourni ici, jamais le vrai), et écrit dans une base temporaire : ajout,
idempotence, non-duplication d'une entrée semée, retrait quand le modèle
disparaît (défaut de rôle compris), fichier invalide ignoré.
"""

from __future__ import annotations

import json
from pathlib import Path

from ktem.llms.db import LLMTable
from ktem.llms.provider_bridge import ORIGIN_COLUMN, sync_provider_models
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

BASE_URL = "https://openrouter.ai/api/v1"
KEY = "OPENROUTER_API_KEY"


def make_engine(tmp_path: Path):
    engine = create_engine(f"sqlite:///{tmp_path / 'pool.db'}")
    LLMTable.metadata.create_all(engine)
    return engine


def write_providers(path: Path, models: list[str]) -> Path:
    """``providers.json`` minimal : un fournisseur, une liste de modèles."""
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "openrouter": {
                        "base_url": BASE_URL,
                        "models": [{"id": model_id} for model_id in models],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def sync(engine, path: Path, *, with_key: bool = True) -> dict:
    environ = {KEY: "sk-test"} if with_key else {}
    return sync_provider_models(LLMTable, engine, path=path, environ=environ)


def pool(engine) -> dict:
    with Session(engine) as session:
        return {row.name: row for (row,) in session.execute(select(LLMTable))}


def test_a_saved_model_enters_the_pool(tmp_path: Path):
    engine = make_engine(tmp_path)
    path = write_providers(tmp_path / "providers.json", ["acme/one:free"])

    summary = sync(engine, path)

    assert "acme/one:free" in summary["added"]
    entries = pool(engine)
    entry = entries["acme/one:free"]
    assert getattr(entry, ORIGIN_COLUMN) is True
    assert entry.spec["model"] == "acme/one:free"
    assert entry.spec["base_url"] == BASE_URL
    assert entry.spec["api_key"] == "sk-test"
    # le catalogue du fournisseur est bridgé aussi (il est dans sa liste)
    assert "prime-intellect/intellect-4:free" in entries


def test_sync_is_idempotent(tmp_path: Path):
    engine = make_engine(tmp_path)
    path = write_providers(tmp_path / "providers.json", ["acme/one:free"])

    sync(engine, path)
    count = len(pool(engine))
    second = sync(engine, path)

    assert second["added"] == []
    assert second["removed"] == []
    assert second["kept"] > 0
    assert len(pool(engine)) == count


def test_a_seeded_entry_is_not_duplicated(tmp_path: Path):
    """Une entrée semée pour ce modèle garde son nom, sa spec et son origine."""
    engine = make_engine(tmp_path)
    path = write_providers(tmp_path / "providers.json", ["liquid/lfm-3-1.7b:free"])
    seeded_spec = {
        "__type__": "kotaemon.llms.ChatOpenAI",
        "base_url": BASE_URL,
        "model": "liquid/lfm-3-1.7b:free",
        "api_key": "sk-or-seeded",
    }
    with Session(engine) as session:
        session.add(LLMTable(name="liquid/lfm-3-1.7b:free", spec=seeded_spec))
        session.commit()

    summary = sync(engine, path)

    assert "liquid/lfm-3-1.7b:free" not in summary["added"]
    entries = pool(engine)
    same_model = [
        name for name, entry in entries.items() if entry.spec.get("model") == seeded_spec["model"]
    ]
    assert same_model == ["liquid/lfm-3-1.7b:free"]
    assert getattr(entries["liquid/lfm-3-1.7b:free"], ORIGIN_COLUMN) in (False, None)
    assert entries["liquid/lfm-3-1.7b:free"].spec["api_key"] == "sk-or-seeded"


def test_a_model_removed_from_the_file_leaves_the_pool(tmp_path: Path):
    engine = make_engine(tmp_path)
    path = write_providers(tmp_path / "providers.json", ["acme/one:free"])
    sync(engine, path)
    assert "acme/one:free" in pool(engine)

    # le modèle disparaît du catalogue : l'entrée pontée part au prochain sync
    write_providers(path, [])
    summary = sync(engine, path)

    assert "acme/one:free" in summary["removed"]
    assert "acme/one:free" not in pool(engine)
    # les entrées semées, elles, restent
    assert "liquid/lfm-3-1.7b:free" in pool(engine)


def test_removing_a_default_entry_moves_the_default(tmp_path: Path):
    """Le retrait ne doit pas laisser un rôle sans modèle par défaut."""
    engine = make_engine(tmp_path)
    path = write_providers(tmp_path / "providers.json", ["acme/one:free"])
    sync(engine, path)
    with Session(engine) as session:
        entry = session.execute(
            select(LLMTable).where(LLMTable.name == "acme/one:free")
        ).scalar_one()
        entry.default = True
        session.add(entry)
        session.commit()

    write_providers(path, [])
    sync(engine, path)

    entries = pool(engine)
    assert "acme/one:free" not in entries
    assert any(entry.default for entry in entries.values())


def test_a_malformed_file_changes_nothing(tmp_path: Path):
    engine = make_engine(tmp_path)
    path = tmp_path / "providers.json"
    path.write_text("{ pas du json", encoding="utf-8")

    summary = sync(engine, path)

    assert summary["added"] == []
    assert summary["removed"] == []
    assert pool(engine) == {}


def test_no_key_no_entry(tmp_path: Path):
    """Un fournisseur sans clé n'alimente pas le pool (même règle que le semis)."""
    engine = make_engine(tmp_path)
    path = write_providers(tmp_path / "providers.json", ["acme/one:free"])

    summary = sync(engine, path, with_key=False)

    assert summary["added"] == []
    assert pool(engine) == {}


def test_a_non_openai_provider_is_skipped(tmp_path: Path):
    engine = make_engine(tmp_path)
    providers = {
        "acme": {
            "label": "Acme",
            "api": "openai",
            "base_url": "https://acme.example/v1",
            "api_key_env": "ACME_API_KEY",
            "models": [{"id": "acme/one"}],
            "configured": True,
        },
        "anthropic": {
            "label": "Anthropic",
            "api": "anthropic",
            "base_url": "https://api.anthropic.com",
            "api_key_env": "ANTHROPIC_API_KEY",
            "models": [{"id": "claude-x"}],
            "configured": True,
        },
    }

    summary = sync_provider_models(
        LLMTable,
        engine,
        providers=providers,
        environ={"ACME_API_KEY": "sk-acme", "ANTHROPIC_API_KEY": "sk-ant"},
    )

    assert summary["added"] == ["acme/one"]
    assert summary["skipped"] == ["anthropic"]
    assert "claude-x" not in pool(engine)
