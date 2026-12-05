"""Tests de la page Resources → LLMs : plus de panneau « Spec description ».

Le panneau de droite affichait la docstring de la classe d'implémentation
(« OpenAI chat model ») et le tableau de ses paramètres, identiques pour tous
les fournisseurs OpenAI-compatibles : il a été retiré.
"""

import gradio as gr
import yaml
from ktem.llms import ui as llm_ui
from ktem.utils.file import YAMLNoDateSafeLoader


class FakeVendor:
    __doc__ = "OpenAI chat model"

    @classmethod
    def describe(cls):
        return {
            "params": {
                "api_key": {"required": True, "type": "str", "help": "clé"},
                "model": {"required": True, "type": "str", "help": "modèle"},
                "timeout": {"required": False, "type": "int", "help": "délai"},
            }
        }


class FakeManager:
    def __init__(self, info=None):
        self._info = info or {}

    def info(self):
        return self._info

    def vendors(self):
        return {"OpenAI (API compatible)": FakeVendor}


def _build_page():
    with gr.Blocks():
        page = llm_ui.LLMManagement(object())
    return page


def test_llm_page_has_no_spec_description_panel():
    page = _build_page()

    assert not hasattr(page, "spec_desc")
    assert not hasattr(page, "edit_spec_desc")


def test_vendor_selection_only_fills_the_spec_skeleton(monkeypatch):
    monkeypatch.setattr(llm_ui, "llms", FakeManager())
    page = _build_page()

    spec = page.on_llm_vendor_change("OpenAI (API compatible)")

    assert isinstance(spec, str)
    assert yaml.load(spec, Loader=YAMLNoDateSafeLoader) == {
        "api_key": None,
        "model": None,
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
