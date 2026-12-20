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
from theflow.settings import settings as flowsettings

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
    # les résultats des plugins « output » ont leur propre zone, à part de la
    # réponse (un bloc replié par plugin)
    assert page.plugin_results is not None
    assert page.settings_path is not None
    assert page.btn_settings_save is not None
    # les boutons 👍/👎 sont câblés, et le bouton d'ajout au banc existe à côté
    assert page.btn_add_to_benchmark is not None
    # le preset de sel_LLM (taille, prompt, raisonnement, tokens : dans le
    # fichier ``saves/sel_LLM/presets.json``) remplace le choix little/medium
    assert page.llm2_preset is not None
    assert page.llm2_preset_summary is not None
    assert page.btn_preset_reload is not None
    assert page.settings_file is not None
    assert page.btn_settings_load is not None
    assert page.btn_settings_apply_tool is not None
    assert page.chk_set_default_tool is not None
    # « Recharger les défauts » : le formulaire repart des valeurs du code
    assert page.btn_settings_defaults is not None
    # « Engines » et « SearXNG categories » partent vides — le service et le
    # routage par langue décident — et « Reload defaults » les remet à vide
    assert page.engines.value == ""
    assert page.categories.value == []
    assert page._form_default_values["engines"] == ""
    assert page._form_default_values["categories"] == []
    # les plugins de pipeline ont leur accordéon : allowlist ordonnée, racine,
    # composants par plugin (aucun ici) et bouton Apply
    assert page.plugins_root is not None
    assert page.plugins_allowlist is not None
    assert page.plugins_page_url is not None
    assert page.btn_plugins_apply is not None
    assert page.plugins_status is not None
    # l'appel direct d'un plugin a ses contrôles et son bloc séparé
    assert page.direct_plugin is not None
    assert page.direct_plugin_query is not None
    assert page.btn_direct_plugin is not None
    assert page.direct_plugin_results is not None
    # les réglages des outils ont quitté Resources → MCP tools
    assert not hasattr(app.resources_page, "profile_fields")
    assert not hasattr(app.resources_page, "btn_profiles_apply")
    assert app.resources_page.btn_tool_files_save is not None
    # Resources → Plugins, entre Categories et MCP Servers
    order = app.resources_page.tab_order
    index = order.index("Plugins")
    assert order[index - 1] == "Categories"
    assert order[index + 1] == "MCP Servers"
    assert app.resources_page.plugin_select is not None
    assert app.resources_page.btn_plugin_enable is not None
    assert app.resources_page.btn_plugin_test is not None
    assert app.resources_page.btn_plugin_export is not None
    assert app.resources_page.plugin_import_archive is not None
    # activation simplifiée + création depuis une URL
    assert app.resources_page.btn_plugin_enable_disk is not None
    assert app.resources_page.btn_plugin_unlist is not None
    assert app.resources_page.url_plugin_name is not None
    assert app.resources_page.url_plugin_url is not None
    assert app.resources_page.url_plugin_title is not None
    assert app.resources_page.btn_url_plugin_create is not None
    assert app.resources_page.btn_url_plugin_test is not None
    assert app.resources_page.btn_url_plugin_activate is not None
    # le radio de l'onglet ne parle qu'en noms d'outils
    assert app.brained_search_page.profile.value in (
        "fast_search",
        "brained_search",
        "deep_brained_search",
    )
    # formule de recherche : seuls le champ de requête, les pastilles de
    # sources, le profil et le bouton d'action restent hors accordéon
    assert app.brained_search_page.run_btn.elem_id == "search-run-btn"
    settings_column = [
        block
        for block in demo.blocks.values()
        if getattr(block, "elem_id", None) == "search-settings-col"
    ][0]
    children = [type(child).__name__ for child in settings_column.children]
    # le bouton d'action vient avant tout accordéon (champ de requête,
    # pastilles de sources et profil forment le formulaire visible)
    assert "Button" in children
    assert children.index("Button") < children.index("Accordion")
    # les réglages avancés sont regroupés : sept blocs, plus une quinzaine
    assert children.count("Accordion") == 7
    # replis : le fournisseur vient du catalogue (plus de tuple figé), le
    # modèle est un menu éditable alimenté par ce fournisseur ; les champs de
    # domaines préférés/exclus ont disparu (l'outil MCP les garde)
    assert not hasattr(app.brained_search_page, "include_domains")
    assert not hasattr(app.brained_search_page, "exclude_domains")
    providers = [
        value for _, value in app.brained_search_page.llm1_fb1_provider.choices
    ]
    assert "openrouter" in providers
    assert "anthropic" not in providers
    fallback_model = app.brained_search_page.llm1_fb1_model
    assert fallback_model.allow_custom_value
    assert fallback_model.value == flowsettings.KH_LLM1_OPENROUTER_CHAIN[1]
    # chat : plus de case « Suggest chat », la langue vient de Settings et les
    # trois collections partagent un accordéon
    assert not hasattr(app.chat_page.chat_control, "cb_suggest_chat")
    assert not hasattr(app.chat_page, "language")
    assert app.chat_page.citation is not None
    assert app.chat_page.use_mindmap_check is not None
    accordion_ids = {getattr(block, "elem_id", None) for block in demo.blocks.values()}
    assert "collections-accordion" in accordion_ids
    assert "chat-save-button" in accordion_ids
    # 19 sorties de « Run search » : les 18 précédentes plus le `search_id` de
    # la recherche, qui rattache l'avis 👍/👎 à sa ligne de journal
    run_outputs = [
        len(block_function.outputs or [])
        for block_function in demo.fns.values()
        if getattr(block_function.fn, "__name__", "") == "_run"
    ]
    assert run_outputs == [19]
