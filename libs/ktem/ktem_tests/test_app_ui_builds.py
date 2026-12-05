"""Test de construction de l'interface complète (le GUI se bâtit sans erreur).

Réplique ``BaseApp.make()`` sans ``on_app_created`` (pas de purge des exports)
et sans lancer de serveur : chaque onglet (Chat, Unified search, Files,
Resources, Settings) et leurs contrôles — zone des profils de recherche,
boutons de sauvegarde par partie — doivent se construire. Un argument de
composant non supporté par la version de Gradio installée (ex. ``container``
sur ``gr.Button``) ne se voit qu'ici : ce test l'attrape avant le lancement.
"""

import copy

import gradio as gr
import pytest
from brained_search.config import PROFILES

from ktem.main import App

#: Instantané pris à l'import (avant tout test) : la construction de
#: l'interface applique le ``profiles.json`` réel (s'il existe) par-dessus
#: les valeurs du code — le reste de la suite doit repartir des valeurs du
#: code, pas de celles de l'utilisateur.
_ORIGINAL_PROFILES = {
    name: copy.deepcopy(dict(entry)) for name, entry in PROFILES.items()
}


@pytest.fixture(autouse=True)
def restore_profiles():
    yield
    PROFILES.clear()
    PROFILES.update(copy.deepcopy(_ORIGINAL_PROFILES))


def test_the_full_ui_builds():
    app = App()
    with gr.Blocks(
        theme=app._theme,
        css=app._css,
        title=app.app_name,
        analytics_enabled=False,
    ) as demo:
        app.app = demo
        app.settings_state.render()
        app.user_id.render()
        app.ui()
        app.declare_public_events()
        app.subscribe_public_events()
        app.register_events()

    # les nouveaux contrôles existent et sont câblés dans leurs onglets
    assert app.chat_page.chat_control.btn_chat_save is not None
    # le fichier de réglages : enregistrer (pièce jointe cliquable),
    # charger (sélecteur de fichiers du système), appliquer à l'outil MCP
    page = app.brained_search_page
    assert page.settings_path is not None
    assert page.btn_settings_save is not None
    assert page.settings_file is not None
    assert page.btn_settings_load is not None
    assert page.btn_settings_apply_tool is not None
    assert page.chk_set_default_tool is not None
    # les réglages des outils ont quitté Resources → MCP tools
    assert not hasattr(app.resources_page, "profile_fields")
    assert not hasattr(app.resources_page, "btn_profiles_apply")
    assert app.resources_page.btn_tool_files_save is not None
    # le radio de l'onglet ne parle qu'en noms d'outils
    assert app.brained_search_page.profile.value in (
        "fast_search",
        "brained_search",
        "deep_brained_search",
    )
