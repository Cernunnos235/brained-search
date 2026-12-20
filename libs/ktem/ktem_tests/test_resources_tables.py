"""Tests des tableaux de Resources : colonne ``provider``.

Couvre les LLM, les embeddings et les rerankings.
"""

import gradio as gr
from ktem.embeddings import ui as embedding_ui
from ktem.llms import ui as llm_ui
from ktem.rerankings import ui as reranking_ui


class FakeManager:
    def __init__(self, info):
        self._info = info

    def info(self):
        return self._info


def _entry(name, spec, default=False, added=True):
    """Entrée de pool factice ; ``added`` = origine « Provider settings »."""
    return {"name": name, "spec": spec, "default": default, "provider_settings": added}


def test_llm_table_shows_the_api_provider_of_each_entry(monkeypatch):
    monkeypatch.setattr(
        llm_ui,
        "llms",
        FakeManager(
            {
                "lgw-glm-5.3-flash": _entry(
                    "lgw-glm-5.3-flash",
                    {
                        "__type__": "kotaemon.llms.ChatOpenAI",
                        "base_url": "https://api.llmgateway.io/v1",
                        "model": "glm-5.3-flash",
                    },
                    default=True,
                ),
                "or-liquid/lfm-3-1.7b:free": _entry(
                    "or-liquid/lfm-3-1.7b:free",
                    {
                        "__type__": "kotaemon.llms.ChatOpenAI",
                        "base_url": "https://openrouter.ai/api/v1",
                        "model": "liquid/lfm-3-1.7b:free",
                    },
                ),
            }
        ),
    )

    table = llm_ui.LLMManagement.list_llms(object())

    assert dict(zip(table["name"], table["provider"])) == {
        "lgw-glm-5.3-flash": "llmgateway",
        "or-liquid/lfm-3-1.7b:free": "openrouter",
    }


def test_embedding_table_shows_the_model_maker(monkeypatch):
    monkeypatch.setattr(
        embedding_ui,
        "embedding_models_manager",
        FakeManager(
            {
                "nvidia/nemotron-3.5-embed-1b:free": _entry(
                    "nvidia/nemotron-3.5-embed-1b:free",
                    {
                        "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
                        "base_url": "https://openrouter.ai/api/v1",
                        "model": "nvidia/nemotron-3.5-embed-1b:free",
                    },
                ),
                "BAAI/bge-base-en-v1.5": _entry(
                    "BAAI/bge-base-en-v1.5",
                    {
                        "__type__": "kotaemon.embeddings.FastEmbedEmbeddings",
                        "model_name": "BAAI/bge-base-en-v1.5",
                    },
                ),
                "text-embedding-3-small": _entry(
                    "text-embedding-3-small",
                    {
                        "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
                        "base_url": "https://api.llmgateway.io/v1",
                        "model": "text-embedding-3-small",
                    },
                ),
            }
        ),
    )

    table = embedding_ui.EmbeddingManagement.list_embeddings(object())

    assert dict(zip(table["name"], table["provider"])) == {
        "nvidia/nemotron-3.5-embed-1b:free": "Nvidia",
        "BAAI/bge-base-en-v1.5": "BAAI",
        "text-embedding-3-small": "OpenAI",
    }


def test_reranking_table_shows_the_model_maker(monkeypatch):
    monkeypatch.setattr(
        reranking_ui,
        "reranking_models_manager",
        FakeManager(
            {
                "nvidia/nemotron-3.5-rerank-8b:free": _entry(
                    "nvidia/nemotron-3.5-rerank-8b:free",
                    {
                        "__type__": "kotaemon.rerankings.CohereReranking",
                        "model_name": "nvidia/nemotron-3.5-rerank-8b:free",
                        "base_url": "https://openrouter.ai/api",
                    },
                    default=True,
                )
            }
        ),
    )

    table = reranking_ui.RerankingManagement.list_rerankings(object())

    assert dict(zip(table["name"], table["provider"])) == {
        "nvidia/nemotron-3.5-rerank-8b:free": "Nvidia"
    }


def test_empty_pools_keep_the_placeholder_row(monkeypatch):
    monkeypatch.setattr(llm_ui, "llms", FakeManager({}))

    table = llm_ui.LLMManagement.list_llms(object())

    assert table.to_dict("records") == [
        {"name": "-", "provider": "-", "origin": "-", "default": "-"}
    ]


def test_resources_pages_build_together():
    """Les trois pages se construisent côte à côte (aucun composant partagé)."""
    with gr.Blocks():
        llm_page = llm_ui.LLMManagement(object())
        embedding_page = embedding_ui.EmbeddingManagement(object())
        reranking_page = reranking_ui.RerankingManagement(object())

    assert llm_page.llm_list.headers == ["name", "provider", "origin", "default for"]
    assert embedding_page.emb_list.headers == ["name", "provider", "default"]
    assert reranking_page.rerank_list.headers == ["name", "provider", "default"]
