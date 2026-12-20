"""Tests de la page Resources → LLMs : plus de panneau « Spec description ».

Le panneau de droite affichait la docstring de la classe d'implémentation
(« OpenAI chat model ») et le tableau de ses paramètres, identiques pour tous
les fournisseurs OpenAI-compatibles : il a été retiré.

L'onglet « Add » est retiré lui aussi (les modèles s'ajoutent par le catalogue
des fournisseurs, Settings → Provider settings) : la vue ne liste que les
entrées du pool ktem, jamais le catalogue.
"""

import gradio as gr
import yaml
from ktem.llms import ui as llm_ui
from ktem.utils.file import YAMLNoDateSafeLoader


class FakeManager:
    def __init__(self, info=None):
        self._info = info or {}

    def info(self):
        return self._info


def _build_page():
    with gr.Blocks():
        page = llm_ui.LLMManagement(object())
    return page


def test_llm_page_has_no_spec_description_panel():
    page = _build_page()

    assert not hasattr(page, "spec_desc")
    assert not hasattr(page, "edit_spec_desc")


def test_the_add_tab_and_its_handlers_are_gone():
    """L'ajout manuel n'existe plus : plus de composant, plus de handler."""
    page = _build_page()

    for attribute in ("name", "llm_choices", "spec", "default", "btn_new"):
        assert not hasattr(page, attribute), attribute
    for handler in ("create_llm", "on_llm_vendor_change"):
        assert not hasattr(page, handler), handler


def test_the_view_lists_only_the_pool_entries(monkeypatch):
    """La vue = le pool ktem, jamais le catalogue des fournisseurs."""
    pool = {
        "nvidia/nemotron-3.5-super-vl:free": {
            "name": "nvidia/nemotron-3.5-super-vl:free",
            "spec": {
                "__type__": "kotaemon.llms.ChatOpenAI",
                "base_url": "https://openrouter.ai/api/v1",
                "model": "nvidia/nemotron-3.5-super-vl:free",
            },
            "default": True,
            "defaults": {"chat": True},
            "provider_settings": True,
        }
    }
    monkeypatch.setattr(llm_ui, "llms", FakeManager(pool))
    page = _build_page()

    table = page.list_llms()

    # une ligne par entrée du pool, rien d'autre (aucune ligne de catalogue)
    assert list(table["name"]) == ["nvidia/nemotron-3.5-super-vl:free"]
    assert list(table["provider"]) == ["openrouter"]
    assert list(table["origin"]) == ["Added"]


def test_the_view_hides_seeded_models_until_asked(monkeypatch):
    """Par défaut : les modèles ajoutés ; la case révèle les entrées semées."""
    def entry(name, added):
        return {
            "name": name,
            "spec": {
                "__type__": "kotaemon.llms.ChatOpenAI",
                "base_url": "https://openrouter.ai/api/v1",
                "model": name,
            },
            "default": True,
            "defaults": {"chat": True},
            "provider_settings": added,
        }

    pool = {
        "prime-intellect/intellect-4:free": entry(
            "prime-intellect/intellect-4:free", True
        ),
        "gemini-3.5-flash-lite": entry("gemini-3.5-flash-lite", False),
    }
    monkeypatch.setattr(llm_ui, "llms", FakeManager(pool))
    page = _build_page()

    hidden = page.list_llms()
    shown = page.list_llms(show_seeded=True)

    assert list(hidden["name"]) == ["prime-intellect/intellect-4:free"]
    assert sorted(shown["name"]) == [
        "gemini-3.5-flash-lite",
        "prime-intellect/intellect-4:free",
    ]
    assert dict(zip(shown["name"], shown["origin"])) == {
        "prime-intellect/intellect-4:free": "Added",
        "gemini-3.5-flash-lite": "Seeded",
    }


def test_selecting_an_llm_fills_the_edit_panel(monkeypatch):
    monkeypatch.setattr(
        llm_ui,
        "llms",
        FakeManager(
            {
                "lgw-glm-5.3-flash": {
                    "name": "lgw-glm-5.3-flash",
                    "spec": {
                        "__type__": "kotaemon.llms.ChatOpenAI",
                        "base_url": "https://api.llmgateway.io/v1",
                        "model": "glm-5.3-flash",
                    },
                    "default": True,
                    "defaults": {
                        "chat": True,
                        "deep_research": False,
                        "optimization": False,
                    },
                }
            }
        ),
    )
    page = _build_page()

    updates = page.on_selected_llm_change("lgw-glm-5.3-flash")

    assert len(updates) == 11
    edit_name, edit_spec, edit_default, edit_deep, edit_optimization = updates[6:]
    assert edit_name == "lgw-glm-5.3-flash"
    # la spec éditée ne contient pas la classe : elle est réinjectée à la sauvegarde
    assert yaml.load(edit_spec, Loader=YAMLNoDateSafeLoader) == {
        "base_url": "https://api.llmgateway.io/v1",
        "model": "glm-5.3-flash",
    }
    assert edit_default is True
    assert edit_deep is False
    assert edit_optimization is False
