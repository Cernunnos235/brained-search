import logging
import re
import time

import gradio as gr
from brained_search.categories import (
    CATEGORY_LABELS,
    CATEGORY_SOURCE_LABELS,
    DEFAULT_CATEGORY_SOURCES,
    SEARCH_CATEGORIES,
    parse_engine_list,
)
from brained_search.config import PROFILES, resolve_profile
from ktem.app import BasePage
from ktem.brained_search_bridge import (
    apply_saved_profiles,
    load_category_settings,
    load_profile_settings,
)
from ktem.db.models import User, engine
from ktem.embeddings.ui import EmbeddingManagement
from ktem.index.ui import IndexManagement
from ktem.llms.ui import LLMManagement
from ktem.mcp.server import (
    endpoint_summary,
    restart_mcp_server,
    selected_tools,
    tool_enabled,
    write_tools_selection,
)
from ktem.mcp.ui import MCPManagement
from ktem.rerankings.ui import RerankingManagement
from ktem.saves import add_export_control, save_part, saved_message_many
from ktem.utils import plugins as plugins_api
from sqlmodel import Session, select

from .user import UserManagement

logger = logging.getLogger(__name__)

# Libellés des outils du serveur MCP brained_search (onglet « Outils MCP »).
# Les noms doivent rester alignés sur brained_search.mcp_server.ALL_TOOLS.
MCP_TOOL_LABELS = {
    "brained_search": (
        "Balanced Web + optional RAG: one brief, 1-3 keyword groups, "
        "sourced synthesis"
    ),
    "deep_brained_search": (
        "Deep Web + optional RAG: one brief, 1-5 keyword groups, " "sourced synthesis"
    ),
    "fast_search": (
        "Fast Web + optional RAG: one brief, 1-3 keyword groups, "
        "no sum_LLM synthesis"
    ),
    "rag_search": "Document search only (internal indices, no web)",
    "list_collections": "Document collections available to the user",
    "settings": (
        "Search tools settings: advanced parameters, application categories "
        "and SearXNG categories/engines"
    ),
    "effective_config": (
        "Effective search configuration: profile values with provenance, "
        "request options, providers (configured only, never a key), runtime "
        "and deployment scope"
    ),
    "get_source": "Full passage of one source (id p12 / w3 / r2)",
    "scrape_urls": (
        "Read given URLs (1-10 pages): local scraper, Jina Reader fallback, "
        "no search and no synthesis"
    ),
    "list_repo_files": (
        "List the files of a GitHub repository (owner/repo or GitHub URL): "
        "paths and file URLs ready for scrape_urls"
    ),
}

# Outils de recherche auxquels un profil de réglages s'applique : leurs
# fichiers d'export embarquent les réglages en vigueur (code + overrides de
# ``profiles.json``). Les réglages se règlent dans l'onglet « Unified search ».
SEARCH_TOOLS = ("fast_search", "brained_search", "deep_brained_search")


class ResourcesTab(BasePage):
    def __init__(self, app):
        self._app = app
        self.on_building_ui()

    def on_building_ui(self):
        #: Ordre des sous-onglets de Resources, pour la documentation et les
        #: tests (« Plugins » doit rester entre Categories et MCP Servers).
        self.tab_order = []
        with gr.Tab("Index Collections") as self.index_management_tab:
            self.tab_order.append("Index Collections")
            self.index_management = IndexManagement(self._app)

        with gr.Tab("LLMs") as self.llm_management_tab:
            self.tab_order.append("LLMs")
            self.llm_management = LLMManagement(self._app)

        with gr.Tab("Embeddings") as self.emb_management_tab:
            self.tab_order.append("Embeddings")
            self.emb_management = EmbeddingManagement(self._app)

        with gr.Tab("Rerankings") as self.rerank_management_tab:
            self.tab_order.append("Rerankings")
            self.rerank_management = RerankingManagement(self._app)

        with gr.Tab("Categories") as self.category_management_tab:
            self.tab_order.append("Categories")
            self.category_ui()

        with gr.Tab("Plugins") as self.plugins_tab:
            self.tab_order.append("Plugins")
            self.plugins_ui()

        with gr.Tab("MCP Servers") as self.mcp_management_tab:
            self.tab_order.append("MCP Servers")
            self.mcp_management = MCPManagement(self._app)

        with gr.Tab("MCP tools") as self.mcp_tools_tab:
            self.tab_order.append("MCP tools")
            self.mcp_tools_ui()

        if self._app.f_user_management:
            with gr.Tab("Users", visible=False) as self.user_management_tab:
                self.tab_order.append("Users")
                self.user_management = UserManagement(self._app)

    def category_ui(self):
        """Ordered engine lists and optional search provider plugins."""
        gr.Markdown(
            "## Search categories\n"
            "Enter an ordered, comma-separated list for each application "
            "category. Keyword group 1 uses engine 1, group 2 uses engine 2, "
            "and so on; the list wraps when there are more groups than engines. "
            "These are application categories, **not** SearXNG `categories` "
            "parameters. The first keyword group also queries the Bright Data "
            "SERP API (rationed by the monthly counter), the second and later "
            "groups LangSearch (15 snippets) when their keys are configured. "
            "A topical list is a starting point: SearXNG has no history or "
            "mythology engine."
        )
        category_settings = load_category_settings()
        current = category_settings["engines"]
        self.category_engines = {}
        for category in SEARCH_CATEGORIES:
            labels = CATEGORY_SOURCE_LABELS[category]
            available = ", ".join(f"{label}: `{value}`" for label, value in labels)
            with gr.Row():
                self.category_engines[category] = gr.Textbox(
                    label=f"{CATEGORY_LABELS.get(category, category)} engines",
                    value=", ".join(current.get(category, [])),
                    info=f"Default sources — {available}",
                    lines=1,
                )
        gr.Markdown(
            "### Search providers (installed packages)\n"
            "Optional: install trusted Python packages that expose providers "
            "in the `brained_search.providers` entry-point group, then enter "
            "provider names per category below. A **provider** answers with "
            "Web results, like SearXNG or LangSearch, and runs in addition to "
            "them. Empty means no additional provider.\n\n"
            "**Not the same thing as a pipeline plugin** (tab *Plugins*): a "
            "provider is a package you `pip install` and route to a category; "
            "a pipeline plugin is a versioned folder (`plugin.py`, "
            "`manifest.json`, `config.toml`) that runs one step of the "
            "pipeline (`llm2`, `scraper`, `llm1`, `output`). Neither replaces "
            "the other."
        )
        self.category_plugins = {}
        for category in SEARCH_CATEGORIES:
            self.category_plugins[category] = gr.Textbox(
                label=f"{CATEGORY_LABELS.get(category, category)} search providers",
                value=", ".join(category_settings["providers"].get(category, [])),
                placeholder="my_api_provider",
            )
        with gr.Row():
            self.btn_categories_apply = gr.Button("Save categories", variant="primary")
            self.btn_categories_reset = gr.Button("Restore default engines")
        self.category_status = gr.Markdown()
        # Sauvegarde de la partie « Categories » (export, jamais relu) :
        # listes de moteurs et plugins de fournisseurs.
        add_export_control(
            "categories.json",
            "Categories",
            lambda: load_category_settings(),
        )

    def apply_categories(self, *values):
        """Validate and save both engine and provider-plugin category maps."""
        from ktem.brained_search_bridge import save_category_settings

        count = len(SEARCH_CATEGORIES)
        engines = {
            category: parse_engine_list(values[index])
            for index, category in enumerate(SEARCH_CATEGORIES)
        }
        empty = [name for name, items in engines.items() if not items]
        if empty:
            return "Each category needs at least one engine: " + ", ".join(empty)
        providers = {
            category: parse_engine_list(values[count + index])
            for index, category in enumerate(SEARCH_CATEGORIES)
        }
        save_category_settings(engines, providers)
        restart_mcp_server(self._app)
        return (
            "Category settings saved. New searches use them immediately; the "
            "MCP endpoint has been restarted when configured."
        )

    def reset_categories(self):
        updates = [
            gr.update(value=", ".join(DEFAULT_CATEGORY_SOURCES[category]))
            for category in SEARCH_CATEGORIES
        ]
        return updates + [gr.update(value="") for _category in SEARCH_CATEGORIES]

    def plugins_ui(self):
        """Gestion des plugins de pipeline : code tiers exécuté dans la recherche.

        L'onglet ne **charge aucun code** au rendu : la vue d'ensemble vient de
        ``describe_plugins`` (manifestes et snapshots). Activer, tester ou
        éditer un plugin est un geste explicite ; activer et tester exécutent du
        Python, d'où l'avertissement et la case de confiance.
        """
        gr.Markdown(
            "## Plugins de pipeline\n"
            "Un plugin est du code Python exécuté dans le pipeline de "
            "recherche (cible `llm2`, `scraper`, `llm1` ou `output`). Il "
            "**n'est pas isolé** : n'activez que du code de confiance. Cet "
            "onglet n'importe aucun code de plugin au chargement ; la vue "
            "d'ensemble ne lit que les manifestes.\n\n"
            "À ne pas confondre avec les **fournisseurs de recherche** "
            "(paquets installés, groupes d'entry points "
            "`brained_search.providers`), qui rendent des résultats web et se "
            "règlent dans l'onglet *Categories* : un plugin de pipeline est "
            "un dossier versionné (`plugin.py`, `manifest.json`, "
            "`config.toml`) qui exécute une étape de la recherche. Les deux "
            "mécanismes ont des cycles de vie différents et ne se remplacent "
            "pas."
        )
        state = plugins_api.safe_dashboard_state()
        first_plugin = state["plugins"][0] if state["plugins"] else {}
        first_versions = [str(item) for item in first_plugin.get("versions") or []]
        first_active = first_plugin.get("active_version")
        first_version = (
            first_active
            if first_active in first_versions
            else (first_versions[0] if first_versions else None)
        )
        empty = (
            ""
            if state["plugins"]
            else (
                f"Aucun plugin dans `{state['root']}`. Créez un squelette "
                "ci-dessous, importez une archive ou créez-en un depuis une URL."
            )
        )
        with gr.Row():
            self.plugin_root_display = gr.Textbox(
                label="Dossier des plugins (résolu)",
                value=state["root"],
                interactive=False,
                scale=3,
            )
            self.btn_plugins_refresh = gr.Button("Rafraîchir", size="sm", scale=0)
        self.plugin_allowlist_display = gr.Textbox(
            label="Liste d'autorisation effective (ordonnée)",
            value=", ".join(state["allowlist"]),
            interactive=False,
            info=(
                "Lue depuis `saves/pipeline_plugins.json` (racine de "
                "l'appli) ou, si elle est "
                "définie, de BRAINED_PIPELINE_PLUGINS. Ce même fichier est lu "
                "par le serveur MCP autonome. « Activer » ajoute le plugin à "
                "cette liste ; un plugin absent de la liste n'est pas exécuté."
            ),
        )
        self.plugins_empty_message = gr.Markdown(empty)
        self.plugin_table = gr.Dataframe(
            headers=plugins_api.TABLE_HEADERS,
            value=plugins_api.table_rows(state),
            label="Plugins",
            interactive=False,
            wrap=True,
        )
        if state["errors"]:
            gr.Markdown("⚠️ " + " | ".join(str(item) for item in state["errors"]))
        if state.get("mcp"):
            gr.Markdown(f"*{state['mcp']}*")
        self.plugins_status = gr.Markdown()

        self.plugin_select = gr.Dropdown(
            label="Plugin",
            choices=plugins_api.plugin_names(state),
            value=(plugins_api.plugin_names(state) or [None])[0],
            interactive=True,
        )
        with gr.Row():
            self.chk_plugin_trust = gr.Checkbox(
                label=(
                    "Je comprends qu'activer un plugin exécute son code Python "
                    "(code de confiance uniquement)"
                ),
                value=False,
                scale=2,
            )
            self.btn_plugin_enable = gr.Button(
                "Activer", size="sm", scale=0, variant="primary"
            )
            self.btn_plugin_disable = gr.Button("Désactiver", size="sm", scale=0)
        with gr.Row():
            self.btn_plugin_enable_disk = gr.Button(
                "Activer sur disque uniquement", size="sm", scale=0
            )
            self.btn_plugin_unlist = gr.Button(
                "Retirer de la liste", size="sm", scale=0
            )
        gr.Markdown(
            "*« Activer » fait les deux gestes nécessaires : `enabled = true` "
            "**et** ajout à la liste d'autorisation persistée. « Activer sur "
            "disque uniquement » ne modifie pas la liste : le plugin reste "
            "donc inactif pour la recherche.*"
        )

        with gr.Accordion("Créer un plugin depuis une URL", open=True):
            gr.Markdown(
                "Deux modes, selon l'adresse :\n"
                "- **page fixe** : l'URL ne contient pas `{query}` ; le plugin "
                "lit cette page et en extrait le contenu ;\n"
                "- **recherche** : l'URL contient `{query}` ; chaque requête "
                "remplace ce marqueur par les mots recherchés (encodés pour "
                "l'URL).\n\n"
                "Le plugin créé est **désactivé** : testez-le, puis activez-le "
                "explicitement (case de confiance obligatoire). Le résultat "
                "est la page consultée, pas une SERP analysée."
            )
            with gr.Row():
                self.url_plugin_name = gr.Textbox(
                    label="Nom du plugin (facultatif)",
                    placeholder="dérivé de l'URL si vide",
                    info=(
                        "Minuscules, chiffres et underscores uniquement. "
                        "Vide = nom dérivé du host/chemin, préfixé `page_` ou "
                        "`search_`, avec suffixe `_2`, `_3`… en cas de collision."
                    ),
                )
                self.url_plugin_url = gr.Textbox(
                    label="URL",
                    placeholder=(
                        "https://exemple.org/page ou " "https://exemple.org/?q={query}"
                    ),
                )
                self.url_plugin_title = gr.Textbox(
                    label="Titre (facultatif)",
                    placeholder="Ma source",
                )
            with gr.Row():
                self.btn_url_plugin_create = gr.Button(
                    "Créer", size="sm", variant="primary"
                )
                self.btn_url_plugin_test = gr.Button("Tester", size="sm")
                self.btn_url_plugin_activate = gr.Button("Activer", size="sm")
            self.url_plugin_status = gr.Markdown()

            gr.Markdown(
                "*Brouillons* : la définition courante (URL validée, nom dérivé, "
                "manifeste et configuration) s'enregistre sous "
                "`saves/plugin_drafts/` — **rien n'est installé**, aucun code "
                "n'est exécuté et l'allowlist n'est pas touchée. Relisez, "
                "comparez, puis « Installer ce brouillon » (désactivé) ou "
                "« Créer » quand la définition vous convient."
            )
            with gr.Row():
                self.btn_url_plugin_draft_save = gr.Button(
                    "Sauvegarder brouillon", size="sm"
                )
                self.chk_url_plugin_draft_overwrite = gr.Checkbox(
                    label="Écraser le brouillon du même nom",
                    value=False,
                    container=False,
                )
                self.url_plugin_draft_target = gr.Textbox(
                    label="Comparer avec (brouillon ou plugin installé)",
                    placeholder="nom du brouillon ou du plugin",
                    scale=2,
                )
                self.btn_url_plugin_draft_compare = gr.Button("Comparer", size="sm")
            with gr.Row():
                self.url_plugin_draft = gr.Dropdown(
                    label="Brouillons enregistrés",
                    choices=self._draft_choices(),
                    value=None,
                    interactive=True,
                    scale=2,
                )
                self.btn_url_plugin_draft_load = gr.Button(
                    "Charger dans le formulaire", size="sm"
                )
                self.btn_url_plugin_draft_install = gr.Button(
                    "Installer ce brouillon (désactivé)", size="sm"
                )
                self.btn_url_plugin_draft_refresh = gr.Button("Rafraîchir", size="sm")
            self.url_plugin_draft_status = gr.Markdown()

        with gr.Accordion("Configuration (config.toml)", open=False):
            gr.Markdown(
                "Un champ numérique vide conserve la valeur actuelle. "
                "`profiles` et `local` sont toujours écrits ; les clés libres "
                "sont transmises au plugin via `PluginServices.config`."
            )
            with gr.Row():
                self.plugin_max_results = gr.Number(
                    label="max_results",
                    value=first_plugin.get("max_results"),
                    precision=0,
                    minimum=1,
                    maximum=50,
                )
                self.plugin_timeout_s = gr.Number(
                    label="timeout_s (secondes, vide = aucune)",
                    value=first_plugin.get("timeout_s"),
                    minimum=0,
                )
                self.plugin_weight = gr.Number(
                    label="weight (0 à 10)",
                    value=first_plugin.get("weight"),
                    minimum=0,
                    maximum=10,
                )
            with gr.Row():
                self.plugin_profiles = gr.Textbox(
                    label=(
                        "profils (séparés par des virgules : fast, balanced, "
                        "extended)"
                    ),
                    value=", ".join(
                        first_plugin.get("profiles") or plugins_api.PIPELINE_PROFILES
                    ),
                )
                self.plugin_local = gr.Checkbox(
                    label="local", value=bool(first_plugin.get("local"))
                )
            self.plugin_free_keys = gr.Textbox(
                label="Clés libres (une `clé = valeur` par ligne)",
                lines=3,
                placeholder="api_url = https://exemple.org/search",
                info=(
                    "Vide = les clés libres existantes du plugin sont "
                    "conservées. Les valeurs secrètes ne sont jamais affichées "
                    "dans la vue d'ensemble."
                ),
            )
            with gr.Row():
                self.btn_plugin_config_save = gr.Button(
                    "Enregistrer la configuration", size="sm", variant="primary"
                )
            self.plugin_config_status = gr.Markdown()

        with gr.Accordion("Fichiers (copie de travail)", open=False):
            gr.Markdown(
                "Modifier `plugin.py` écrit du code exécutable. Lisez le "
                "fichier, puis cochez la confirmation avant d'enregistrer ; "
                "faites un instantané des fichiers de travail si vous devrez "
                "revenir en arrière."
            )
            with gr.Row():
                self.plugin_file_name = gr.Dropdown(
                    label="Fichier",
                    choices=list(plugins_api.PLUGIN_FILES),
                    value="plugin.py",
                    allow_custom_value=True,
                )
                self.btn_plugin_file_open = gr.Button("Ouvrir", size="sm", scale=0)
            self.plugin_file_content = gr.Code(
                label="Contenu", language="python", lines=18
            )
            with gr.Row():
                self.chk_plugin_confirm_write = gr.Checkbox(
                    label="J'ai lu ce fichier ; écraser la copie de travail",
                    value=False,
                )
                self.btn_plugin_file_save = gr.Button(
                    "Enregistrer le fichier", size="sm", variant="primary"
                )
            self.plugin_files_status = gr.Markdown()

        with gr.Accordion("Valider et tester (l'activation est inchangée)", open=False):
            gr.Markdown(
                "**Valider** lit le manifeste, `config.toml` et la syntaxe de "
                "`plugin.py` : aucun code n'est exécuté. **Tester** importe et "
                "exécute `plugin.py` une fois, **dans un sous-processus isolé** "
                "(environnement vidé, réseau coupé sauf déclaration, délai réel), "
                "avec un brief artificiel. Dans les deux cas, **l'état "
                "d'activation est inchangé** et la liste d'autorisation n'est pas "
                "modifiée."
            )
            self.plugin_test_brief = gr.Textbox(
                label="Brief",
                value=(
                    "Que disent les notes de version de Python 3.14 ? "
                    "Un brief assez long pour respecter le contrat de recherche."
                ),
                lines=2,
            )
            self.plugin_test_keywords = gr.Textbox(
                label=(
                    "Ensembles de mots-clés (un par ligne, termes séparés "
                    "par des virgules)"
                ),
                value=(
                    "notes de version python 3.14\n"
                    "journal des modifications python 3.14"
                ),
                lines=2,
            )
            self.plugin_test_languages = gr.Textbox(
                label="Langues (séparées par des virgules)", value="fr"
            )
            self.plugin_test_allow_network = gr.Checkbox(
                label=(
                    "Autoriser le réseau pour ce test uniquement "
                    "(sans modifier manifest.json)"
                ),
                value=False,
            )
            with gr.Row():
                self.btn_plugin_validate = gr.Button(
                    "Valider (sans exécuter)", size="sm"
                )
                self.btn_plugin_test = gr.Button("Tester le plugin", size="sm")
            self.plugin_validate_output = gr.Markdown()
            self.plugin_test_output = gr.Markdown()
            gr.Markdown(
                "**Autoriser un test par l'agent** : le chat ne peut pas "
                "exécuter le code d'un plugin sans votre accord. Ce bouton "
                "délivre un jeton à usage unique, lié à ce plugin, aux fichiers "
                "actuels et aux paramètres ci-dessus ; collez-le dans la "
                "conversation. Il expire au bout de "
                f"{plugins_api.AUTHORIZATION_TTL_S // 60} minutes et ne sert "
                "qu'une fois. **Autoriser et tester** fait la même chose en un "
                "clic : le jeton est émis puis consommé immédiatement (aucun "
                "jeton à copier), et le test tourne dans le bac à sable isolé."
            )
            with gr.Row():
                self.btn_plugin_authorize = gr.Button(
                    "Autoriser un test par l'agent", size="sm"
                )
                self.btn_plugin_authorize_and_test = gr.Button(
                    "Autoriser et tester", variant="primary", size="sm"
                )
            self.plugin_authorization_output = gr.Markdown()

        with gr.Accordion("Versions", open=False):
            gr.Markdown(
                "Un instantané fige les fichiers de travail sous "
                "`versions/vNNNN` et devient la version active. Activer une "
                "version (ou revenir aux fichiers de travail) remplace ce que "
                "le chargeur exécute."
            )
            self.plugin_versions = gr.Dropdown(
                label="Version", choices=first_versions, value=first_version
            )
            with gr.Row():
                self.btn_plugin_snapshot = gr.Button(
                    "Créer un instantané des fichiers de travail", size="sm"
                )
                self.btn_plugin_activate_version = gr.Button(
                    "Activer la version sélectionnée", size="sm"
                )
                self.btn_plugin_restore_working = gr.Button(
                    "Revenir aux fichiers de travail", size="sm"
                )
            self.chk_plugin_confirm_version = gr.Checkbox(
                label="Je comprends que cela remplace les fichiers exécutés",
                value=False,
            )
            self.plugin_versions_status = gr.Markdown()

        with gr.Accordion("Import / export", open=False):
            gr.Markdown(
                "L'export est une archive ZIP du dossier du plugin. L'import "
                "lit uniquement une archive ZIP locale ; l'application ne "
                "télécharge jamais une archive d'elle-même. Le plugin importé "
                "reste **désactivé**."
            )
            with gr.Row():
                self.btn_plugin_export = gr.Button(
                    "Exporter l'archive (ZIP)", size="sm"
                )
                self.plugin_export_file = gr.File(
                    label="Archive à télécharger", interactive=False
                )
            with gr.Row():
                self.plugin_import_archive = gr.UploadButton(
                    "Importer une archive de plugin (ZIP)",
                    file_types=[".zip"],
                    size="sm",
                )
                self.chk_plugin_import_overwrite = gr.Checkbox(
                    label="Remplacer un plugin du même nom",
                    value=False,
                )
            self.plugin_import_status = gr.Markdown()

        with gr.Accordion("Créer un squelette de plugin", open=False):
            gr.Markdown(
                "Crée `manifest.json`, `plugin.py`, `config.toml` et "
                "`README.md` avec des valeurs neutres ; modifiez-les ensuite. "
                "Pour une source Web simple, préférez « Créer un plugin depuis "
                "une URL »."
            )
            with gr.Row():
                self.new_plugin_name = gr.Textbox(label="Nom", placeholder="mon_plugin")
                self.new_plugin_target = gr.Dropdown(
                    label="Cible",
                    choices=list(plugins_api.TARGETS),
                    value="llm2",
                )
                self.new_plugin_uses = gr.Dropdown(
                    label="Usages",
                    choices=list(plugins_api.USES),
                    value="brief",
                )
                self.new_plugin_template = gr.Dropdown(
                    label="Gabarit",
                    choices=list(plugins_api.TEMPLATES),
                    value="echo",
                    info=(
                        "echo : aucun réseau, toutes cibles ; data : output ; "
                        "fetch : scraper ; hits : llm2/scraper ; passages : llm1"
                    ),
                )
            self.btn_plugin_create = gr.Button("Créer", size="sm", variant="primary")
            self.plugin_create_status = gr.Markdown()

        with gr.Accordion("Page de téléchargement des plugins", open=False):
            gr.Markdown(
                "Adresse facultative d'une page où les plugins sont publiés. "
                "L'application affiche seulement un lien cliquable : aucune "
                "page distante n'est intégrée ni récupérée, donc une page non "
                "fiable ne peut rien injecter ici. Vous pouvez saisir "
                "l'adresse maintenant ou plus tard."
            )
            self.plugins_download_url = gr.Textbox(
                label="URL de la page web",
                value=plugins_api.download_page_url(),
                placeholder="https://exemple.org/plugins",
            )
            with gr.Row():
                self.btn_plugins_save_url = gr.Button("Enregistrer l'URL", size="sm")
                self.btn_plugins_open_page = gr.Button("Ouvrir la page", size="sm")
            self.plugins_page_html = gr.HTML("")
            self.plugin_archive_url = gr.Textbox(
                label="URL d'archive (à télécharger dans le navigateur, puis importer)",
                placeholder="https://exemple.org/plugins/mon_plugin.zip",
                info=(
                    "Affichée seulement ; l'application ne la récupère pas. "
                    "Téléchargez le ZIP puis utilisez « Importer une archive "
                    "de plugin » ci-dessus."
                ),
            )
            self.plugins_download_status = gr.Markdown()

        # Export de la vue d'ensemble (jamais relu) : racine, allowlist et
        # métadonnées de chaque plugin.
        add_export_control(
            "plugins.json",
            "Plugins",
            lambda: plugins_api.export_state(),
            label="Enregistrer l'état des plugins dans un fichier",
        )

    # ------------------------------------------------------------------
    # Callbacks de l'onglet « Plugins »
    # ------------------------------------------------------------------
    def _plugin_root_value(self) -> str:
        """Racine effective, résolue **à l'appel** (jamais le champ figé).

        Le champ « Dossier des plugins » est un affichage : après un « Apply »
        dans Unified search, la racine persistée peut avoir changé. Les
        callbacks doivent écrire dans la racine courante, pas dans celle du
        rendu de la page.
        """
        state = plugins_api.safe_dashboard_state()
        return str(state.get("root") or plugins_api.plugins_root())

    def _plugin_services(self):
        """Services du pipeline (fetch_url) pour tester un plugin URL."""
        return plugins_api.plugin_services(self._app)

    def _plugin_state_line(self, name: str) -> str:
        """Décrit l'état réel : installé, dans la liste, activité sur disque."""
        state = plugins_api.safe_dashboard_state()
        plugin = plugins_api.find_plugin(state, name)
        if plugin is None:
            return "introuvable après l'action"
        installed = "installé"
        in_list = "dans la liste" if plugin.get("allowed") else "hors de la liste"
        enabled = "enabled=true" if plugin.get("enabled") else "enabled=false"
        tested = plugins_api.TEST_STATE_LABELS.get(
            str(plugin.get("test_state") or "never"), "jamais testé"
        )
        return f"{installed}, {in_list}, {enabled}, {tested}"

    def _restart_hosted_mcp(self) -> str:
        """Reconstruit l'endpoint MCP hébergé (statut en français)."""
        return plugins_api.restart_hosted_mcp(self._app)

    def refresh_plugins(self):
        """Relit les manifestes et réaligne tableau, sélection et versions."""
        state = plugins_api.safe_dashboard_state()
        names = plugins_api.plugin_names(state)
        empty = (
            ""
            if names
            else (
                f"Aucun plugin dans `{state['root']}`. Créez un squelette "
                "ci-dessous, importez une archive ou créez-en un depuis une URL."
            )
        )
        status = ""
        if state["errors"]:
            status = "⚠️ " + " | ".join(str(item) for item in state["errors"])
        selected = str(getattr(self.plugin_select, "value", "") or "")
        if selected not in names:
            selected = names[0] if names else ""
        versions: list[str] = []
        version_value = None
        plugin = plugins_api.find_plugin(state, selected) if selected else None
        if plugin:
            versions = [str(item) for item in plugin.get("versions") or []]
            active = plugin.get("active_version")
            version_value = (
                active if active in versions else (versions[0] if versions else None)
            )
        return (
            gr.update(value=state["root"]),
            gr.update(value=", ".join(state["allowlist"])),
            gr.update(value=plugins_api.table_rows(state)),
            gr.update(choices=names, value=(selected or None)),
            gr.update(choices=versions, value=version_value),
            empty,
            status,
        )

    def select_plugin(self, name):
        """Pré-remplit la configuration depuis les métadonnées du manifeste."""
        if not name:
            return (
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(value=""),
                gr.update(choices=[], value=None),
                "Sélectionnez d'abord un plugin.",
            )
        state = plugins_api.safe_dashboard_state()
        plugin = plugins_api.find_plugin(state, name)
        if plugin is None:
            return (
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(value=""),
                gr.update(choices=[], value=None),
                f"❌ `{name}` n'est pas dans `{state['root']}`.",
            )
        versions = [str(item) for item in plugin.get("versions") or []]
        active = plugin.get("active_version")
        value = active if active in versions else (versions[0] if versions else None)
        return (
            gr.update(value=plugin.get("max_results")),
            gr.update(value=plugin.get("timeout_s")),
            gr.update(value=plugin.get("weight")),
            gr.update(value=", ".join(plugin.get("profiles") or [])),
            gr.update(value=bool(plugin.get("local"))),
            gr.update(value=""),
            gr.update(choices=versions, value=value),
            (
                f"Métadonnées chargées pour `{name}`. Les clés libres ne sont "
                "pas affichées ; un champ vide conserve sa valeur actuelle."
            ),
        )

    def activate_plugin(self, name, confirmed):
        """Active réellement : ``enabled=true`` **et** ajout à l'allowlist."""
        if not name:
            return "Sélectionnez d'abord un plugin."
        if not confirmed:
            return (
                "⚠️ Cochez d'abord la case de confiance : activer un plugin "
                "exécute son code Python dans le processus de recherche."
            )
        root = self._plugin_root_value()
        state = plugins_api.safe_dashboard_state()
        allowlist = list(state["allowlist"])
        if name not in allowlist:
            allowlist.append(name)
        errors: list[str] = []
        try:
            result = plugins_api.apply_plugin_settings(
                {
                    "root": root,
                    "allowlist": allowlist,
                    "enabled": {name: True},
                }
            )
            if isinstance(result, dict):
                raw_errors = result.get("errors") or []
                if isinstance(raw_errors, (list, tuple)):
                    errors.extend(str(item) for item in raw_errors)
                elif raw_errors:
                    errors.append(str(raw_errors))
        except plugins_api.PluginApiUnavailable:
            try:
                plugins_api.set_pipeline_plugin_allowlist(allowlist)
                plugins_api.set_plugin_enabled(root, name, True)
            except Exception as exc:  # noqa: BLE001
                return (
                    f"❌ `{name}` n'a pas pu être activé : {exc}. La liste "
                    "d'autorisation et `enabled` n'ont pas été modifiés "
                    "ensemble ; corrigez puis réessayez."
                )
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{name}` n'a pas pu être activé : {exc}"
        message = (
            f"✅ `{name}` activé dans l'application : "
            f"{self._plugin_state_line(name)}. Il sera exécuté lors des "
            "recherches, même si le serveur MCP hébergé n'est pas encore "
            "redémarré."
        )
        if errors:
            message += "\n\n⚠️ " + "; ".join(errors)
        message += "\n\n**État MCP hébergé** : " + self._restart_hosted_mcp()
        message += (
            "\n\n*L'appel direct depuis « Recherche unifiée » est indépendant "
            "du redémarrage MCP : il utilise les mêmes services du pipeline.*"
        )
        return message

    def enable_plugin_on_disk(self, name):
        """Active ``enabled`` sans toucher à l'allowlist (action distincte)."""
        if not name:
            return "Sélectionnez d'abord un plugin."
        try:
            plugins_api.set_plugin_enabled(self._plugin_root_value(), name, True)
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{name}` n'a pas pu être activé sur disque : {exc}"
        return (
            f"✅ `{name}` activé sur disque : {self._plugin_state_line(name)}. "
            "Il n'est pas ajouté à la liste d'autorisation : il ne sera donc "
            "pas exécuté tant que vous n'utiliserez pas « Activer »."
        )

    def disable_plugin(self, name):
        if not name:
            return "Sélectionnez d'abord un plugin."
        try:
            plugins_api.set_plugin_enabled(self._plugin_root_value(), name, False)
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{name}` n'a pas pu être désactivé : {exc}"
        message = (
            f"✅ `{name}` désactivé dans l'application : "
            f"{self._plugin_state_line(name)}. Il reste dans la liste mais ne "
            "sera pas exécuté."
        )
        message += "\n\n**État MCP hébergé** : " + self._restart_hosted_mcp()
        return message

    def unlist_plugin(self, name):
        """Retire le plugin de l'allowlist persistée (sans changer enabled)."""
        if not name:
            return "Sélectionnez d'abord un plugin."
        root = self._plugin_root_value()
        state = plugins_api.safe_dashboard_state()
        allowlist = [item for item in state["allowlist"] if item != name]
        try:
            plugins_api.apply_plugin_settings({"root": root, "allowlist": allowlist})
        except plugins_api.PluginApiUnavailable:
            try:
                plugins_api.set_pipeline_plugin_allowlist(allowlist)
            except Exception as exc:  # noqa: BLE001
                return f"❌ `{name}` n'a pas pu être retiré de la liste : {exc}"
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{name}` n'a pas pu être retiré de la liste : {exc}"
        message = (
            f"✅ `{name}` retiré de la liste dans l'application : "
            f"{self._plugin_state_line(name)}. Il ne sera plus exécuté ; "
            "`enabled` n'a pas été modifié."
        )
        message += "\n\n**État MCP hébergé** : " + self._restart_hosted_mcp()
        return message

    def save_plugin_config(
        self,
        name,
        max_results,
        timeout_s,
        weight,
        profiles,
        local,
        free_keys,
    ):
        """Écrit les surcharges dans ``config.toml`` (valeurs vides ignorées)."""
        if not name:
            return "Sélectionnez d'abord un plugin."
        values: dict = {}
        try:
            if max_results not in (None, ""):
                values["max_results"] = int(max_results)
            if timeout_s not in (None, ""):
                values["timeout_s"] = float(timeout_s)
            if weight not in (None, ""):
                values["weight"] = float(weight)
        except (TypeError, ValueError) as exc:
            return f"❌ Valeur numérique invalide : {exc}"
        selected_profiles = plugins_api.parse_csv(profiles)
        if selected_profiles:
            values["profiles"] = selected_profiles
        values["local"] = bool(local)
        extra, errors = plugins_api.parse_key_values(free_keys)
        values.update(extra)
        if errors:
            return "❌ " + "; ".join(errors)
        try:
            plugins_api.set_plugin_config(self._plugin_root_value(), name, values)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Configuration de `{name}` non enregistrée : {exc}"
        return (
            f"✅ Configuration de `{name}` enregistrée dans `config.toml`. "
            "Les prochaines recherches (après « Apply ») l'utiliseront."
        )

    def open_plugin_file(self, name, filename):
        if not name or not filename:
            return "Sélectionnez d'abord un plugin et un fichier.", gr.update()
        try:
            content = plugins_api.read_plugin_file(
                self._plugin_root_value(), name, filename
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{filename}` non lu : {exc}", gr.update()
        return (
            f"`{filename}` chargé depuis `{name}` (copie de travail).",
            gr.update(value=content),
        )

    def save_plugin_file(self, name, filename, content, confirmed):
        if not name or not filename:
            return "Sélectionnez d'abord un plugin et un fichier."
        if not confirmed:
            return (
                "⚠️ Cochez d'abord « J'ai lu ce fichier » : écrire "
                "`plugin.py` modifie le code qui sera exécuté."
            )
        try:
            plugins_api.write_plugin_file(
                self._plugin_root_value(), name, filename, content or ""
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{filename}` non enregistré : {exc}"
        return (
            f"✅ `{filename}` enregistré pour `{name}`. Créez un instantané "
            "des fichiers de travail si vous devrez revenir à cet état."
        )

    def validate_plugin(self, name):
        """Valide la structure **sans exécuter** le code du plugin.

        C'est l'étape sûre : manifeste, ``config.toml``, syntaxe de
        ``plugin.py`` et forme de ``entry_point``. Le contrat d'exécution
        (familles de sortie, cibles) n'est vérifié qu'au test.
        """
        if not name:
            return "Sélectionnez d'abord un plugin."
        try:
            report = plugins_api.validate_plugin_folder(self._plugin_root_value(), name)
        except Exception as exc:  # noqa: BLE001 - l'onglet doit rester utilisable
            return f"❌ Validation de `{name}` impossible : {exc}"
        errors = [str(item) for item in report.get("errors") or []]
        warnings = [str(item) for item in report.get("warnings") or []]
        lines: list[str] = []
        if errors:
            lines.append(f"❌ `{name}` : {len(errors)} erreur(s), aucun code exécuté.")
            lines.extend(f"- {item}" for item in errors[:10])
        else:
            lines.append(f"✅ `{name}` : structure valide, aucun code exécuté.")
        if warnings:
            lines.append("")
            lines.append("*Avertissements*")
            lines.extend(f"- {item}" for item in warnings[:6])
        tested = plugins_api.TEST_STATE_LABELS.get(
            plugins_api.plugin_test_state(self._plugin_root_value(), name),
            "jamais testé",
        )
        lines.extend(["", f"État du test : **{tested}**."])
        return "\n".join(lines)

    def test_plugin(self, name, brief, keyword_sets, languages, allow_network=False):
        """Exécute le plugin une fois — sans modifier son activation.

        ``allow_network`` ouvre le réseau **pour ce test seulement** dans le bac
        à sable (accord ponctuel) ; le ``manifest.json`` n'est pas modifié.
        """
        if not name:
            return "Sélectionnez d'abord un plugin."
        sets = [
            [term.strip() for term in line.split(",") if term.strip()]
            for line in str(keyword_sets or "").splitlines()
            if line.strip()
        ]
        sets = [terms for terms in sets if terms]
        if not sets:
            return "❌ Au moins un ensemble de mots-clés est nécessaire au test."
        started = time.monotonic()
        services = self._plugin_services()
        kwargs: dict = {}
        if services is not None:
            kwargs["services"] = services
        if allow_network:
            # le réseau ponctuel n'est transmis que s'il est demandé : les
            # appelants existants (et leurs doublures) gardent leur signature.
            kwargs["allow_network"] = True
        try:
            result = plugins_api.test_plugin(
                self._plugin_root_value(),
                name,
                str(brief or ""),
                sets,
                plugins_api.parse_csv(languages),
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed = time.monotonic() - started
            return (
                f"❌ Test de `{name}` échoué après {elapsed:.2f} s : "
                f"{type(exc).__name__}: {exc}\n\n*L'état d'activation est "
                "inchangé.*"
            )
        elapsed = time.monotonic() - started
        output = plugins_api.bounded_text(result)
        tested = plugins_api.TEST_STATE_LABELS.get(
            plugins_api.plugin_test_state(self._plugin_root_value(), name),
            "testé",
        )
        sandbox = (result or {}).get("sandbox") if isinstance(result, dict) else None
        limits = ""
        if isinstance(sandbox, dict):
            if sandbox.get("isolated"):
                reason = sandbox.get("network")
                if reason == "declared":
                    network = "déclaré par le manifeste"
                elif reason == "granted":
                    network = "**autorisé ponctuellement pour ce test**"
                else:
                    network = "**coupé**"
                limits = (
                    f" Sous-processus isolé : environnement vidé, réseau "
                    f"{network}, processus tué à l'expiration du délai."
                )
            else:
                limits = " Exécuté **dans le processus de l'application**."
        return (
            f"**{name}** — testé en {elapsed:.2f} s (`plugin.py` a été importé "
            f"et exécuté).{limits} L'état d'activation est inchangé ; "
            f"état du test : **{tested}**.\n\n```text\n"
            f"{output}\n```"
        )

    def authorize_plugin_test(
        self, name, brief, keyword_sets, languages, allow_network=False
    ):
        """Délivre le jeton qui autorise l'agent à exécuter **ce** test.

        C'est le geste humain qui manquait : le chat ne peut pas exécuter le
        code d'un plugin sur un booléen qu'il écrit lui-même. Le jeton porte sur
        la racine, le plugin, l'empreinte des fichiers et ces paramètres exacts,
        réseau ponctuel compris (``allow_network``).
        """
        if not name:
            return "Sélectionnez d'abord un plugin."
        sets = [
            [term.strip() for term in line.split(",") if term.strip()]
            for line in str(keyword_sets or "").splitlines()
            if line.strip()
        ]
        sets = [terms for terms in sets if terms]
        if not sets:
            return "❌ Au moins un ensemble de mots-clés est nécessaire au test."
        try:
            granted = plugins_api.issue_test_authorization(
                self._plugin_root_value(),
                name,
                str(brief or ""),
                sets,
                plugins_api.parse_csv(languages),
                allow_network=bool(allow_network),
            )
        except Exception as exc:  # noqa: BLE001 - l'UI affiche, elle ne lève pas
            return f"❌ Autorisation refusée : {type(exc).__name__}: {exc}"
        state = plugins_api.TEST_STATE_LABELS.get(
            plugins_api.plugin_test_state(self._plugin_root_value(), name),
            "inconnu",
        )
        network = (
            " ; réseau **autorisé ponctuellement** pour ce test"
            if bool(allow_network)
            else ""
        )
        return (
            f"Jeton d'autorisation pour **{name}** (valable une fois, expire à "
            f"`{granted['expires_at']}`, état du test : *{state}*"
            f"{network}) :\n\n"
            f"```text\n{granted['token']}\n```\n\n"
            "Collez-le dans la conversation. Toute modification des fichiers "
            "du plugin annule l'autorisation."
        )

    def authorize_and_test_plugin(
        self, name, brief, keyword_sets, languages, allow_network=False
    ):
        """Autorise **et** exécute un test en un clic, dans le bac à sable.

        L'accord humain reste strictement hors de la conversation : un clic
        émet le jeton puis le consomme immédiatement (aucun jeton réutilisable
        ne traîne), et le test tourne dans le sous-processus isolé
        (``services=None``). ``allow_network`` ouvre le réseau pour ce test
        uniquement, sans toucher au ``manifest.json``. Le verdict est enregistré
        (``plugin_tests.json``) ; l'agent peut le relire via ``list_plugins`` /
        ``validate_plugin`` sans qu'aucun jeton ne circule.
        """
        if not name:
            return "Sélectionnez d'abord un plugin."
        sets = [
            [term.strip() for term in line.split(",") if term.strip()]
            for line in str(keyword_sets or "").splitlines()
            if line.strip()
        ]
        sets = [terms for terms in sets if terms]
        if not sets:
            return "❌ Au moins un ensemble de mots-clés est nécessaire au test."
        started = time.monotonic()
        try:
            verdict = plugins_api.authorize_and_test_plugin(
                self._plugin_root_value(),
                name,
                str(brief or ""),
                sets,
                plugins_api.parse_csv(languages),
                allow_network=bool(allow_network),
            )
        except Exception as exc:  # noqa: BLE001 - l'UI affiche, elle ne lève pas
            return f"❌ « Autoriser et tester » échoué : {type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - started
        state = plugins_api.TEST_STATE_LABELS.get(
            str(verdict.get("test_state") or "never"), "jamais testé"
        )
        if not verdict.get("ok"):
            error = str(verdict.get("error") or "test en échec")
            return (
                f"❌ **{name}** — « Autoriser et tester » : {error} "
                f"après {elapsed:.2f} s. État du test : **{state}**. "
                "*L'état d'activation est inchangé.*"
            )
        result = verdict.get("result") or {}
        sandbox = result.get("sandbox") if isinstance(result, dict) else None
        network = ""
        if isinstance(sandbox, dict) and sandbox.get("isolated"):
            reason = sandbox.get("network")
            if reason == "declared":
                network = "réseau **déclaré par le manifeste**"
            elif reason == "granted":
                network = "réseau **autorisé ponctuellement pour ce test**"
            else:
                network = "réseau **coupé**"
            environment = "environnement vidé" if sandbox.get("environment") else ""
            limits = " ; ".join(part for part in (network, environment) if part)
            limits = f" ({limits})"
        duration = result.get("duration_ms")
        duration_text = (
            f"{duration:g} ms"
            if isinstance(duration, (int, float))
            else f"{elapsed:.2f} s"
        )
        output = plugins_api.bounded_text(result)
        return (
            f"✅ **{name}** — testé en {duration_text}, dans le sous-processus "
            f"isolé{limits}. État du test : **{state}**. L'état d'activation "
            "est inchangé.\n\n"
            "Le verdict est enregistré (`plugin_tests.json`) : l'agent peut le "
            "relire via `list_plugins` / `validate_plugin`, sans copier de "
            "jeton.\n\n```text\n"
            f"{output}\n```"
        )

    def test_url_plugin(self, name):
        """Teste le plugin créé depuis une URL avec un brief neutre."""
        return self.test_plugin(
            name,
            "Test d'un plugin créé depuis une URL ; ce brief suffit au contrat.",
            "test plugin url",
            "fr",
        )

    def snapshot_plugin(self, name):
        if not name:
            return "Sélectionnez d'abord un plugin."
        try:
            path = plugins_api.create_snapshot(self._plugin_root_value(), name)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Instantané de `{name}` échoué : {exc}"
        return f"✅ Instantané créé et activé : `{path}`."

    def activate_plugin_version(self, name, version, confirmed):
        if not name:
            return "Sélectionnez d'abord un plugin."
        if not version:
            return (
                "Choisissez d'abord une version "
                "(ou « Revenir aux fichiers de travail »)."
            )
        if not confirmed:
            return (
                "⚠️ Cochez d'abord la confirmation : le chargeur exécutera la "
                "version sélectionnée."
            )
        try:
            plugins_api.activate_version(self._plugin_root_value(), name, version)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Version `{version}` non activée : {exc}"
        return f"✅ `{name}` exécute maintenant la version `{version}`."

    def restore_plugin_files(self, name, confirmed):
        if not name:
            return "Sélectionnez d'abord un plugin."
        if not confirmed:
            return (
                "⚠️ Cochez d'abord la confirmation : le chargeur exécutera les "
                "fichiers de travail au lieu de l'instantané actif."
            )
        try:
            plugins_api.activate_version(self._plugin_root_value(), name, None)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Fichiers de travail non restaurés : {exc}"
        return f"✅ `{name}` exécute maintenant ses fichiers de travail."

    def export_plugin(self, name):
        if not name:
            return "Sélectionnez d'abord un plugin.", gr.update()
        try:
            path = plugins_api.export_plugin_archive(self._plugin_root_value(), name)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Export de `{name}` échoué : {exc}", gr.update()
        return (
            f"✅ Archive écrite : `{path}` — cliquez le fichier pour la télécharger.",
            gr.update(value=str(path)),
        )

    def import_plugin_archive(self, name, archive, overwrite):
        """Importe une archive ZIP déjà présente sur le disque (upload)."""
        if not archive:
            return "Choisissez d'abord une archive ZIP."
        if isinstance(archive, (list, tuple)):
            archive = archive[0] if archive else ""
        if not archive:
            return "Choisissez d'abord une archive ZIP."
        try:
            result = plugins_api.import_plugin_archive(
                self._plugin_root_value(), archive, bool(overwrite)
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ Import échoué : {exc}"
        detail = ""
        if isinstance(result, dict):
            name_imported = result.get("name") or result.get("plugin")
            if name_imported:
                detail = f" (`{name_imported}`)"
        return (
            f"✅ Archive importée{detail}. Le plugin importé est **toujours "
            "désactivé** : relisez ses fichiers, testez-le, puis activez-le "
            "explicitement."
        )

    def create_plugin(self, name, target, uses, template="echo"):
        if not name:
            return "Saisissez d'abord un nom de plugin."
        try:
            plugins_api.create_plugin(
                self._plugin_root_value(), name, target, uses, template=template
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ Plugin `{name}` non créé : {exc}"
        return (
            f"✅ Plugin `{name}` créé (cible `{target}`, usages `{uses}`, "
            f"gabarit `{template}`), **désactivé**. Validez-le (aucun code "
            "exécuté), testez-le, puis activez-le si vous faites confiance au "
            "code."
        )

    def create_url_plugin(self, name, url, title):
        """Crée un plugin depuis une URL, avec nom facultatif dérivé.

        Retourne ``(message, mise_à_jour_du_champ_nom)`` : le nom réellement
        créé est réaffiché, ce qui permet d'enchaîner « Tester » et
        « Activer » sans le retaper.
        """
        name = str(name or "").strip()
        url = str(url or "").strip()
        if not url:
            return "Saisissez d'abord une URL.", gr.update()
        warning = plugins_api.url_security_warning(url)
        existing = [
            str(plugin.get("name"))
            for plugin in plugins_api.safe_dashboard_state().get("plugins") or []
            if plugin.get("name")
        ]
        reserved = plugins_api.reserved_plugin_names()
        if not name:
            name = plugins_api.derive_url_plugin_name(url, existing, reserved)
        elif not re.match(r"^[a-z0-9_]+$", name):
            message = (
                f"❌ Nom de plugin invalide : `{name}` "
                "(minuscules, chiffres et underscores uniquement)."
            )
            if warning:
                message = f"⚠️ {warning}\n\n{message}"
            return message, gr.update()
        elif name in reserved:
            message = f"❌ Nom de plugin réservé : `{name}`. Choisissez un autre nom."
            if warning:
                message = f"⚠️ {warning}\n\n{message}"
            return message, gr.update()
        try:
            plugins_api.create_url_plugin(
                self._plugin_root_value(), name, url, str(title or "")
            )
        except plugins_api.PluginApiUnavailable as exc:
            return f"❌ {exc}", gr.update()
        except Exception as exc:  # noqa: BLE001
            message = f"❌ Plugin `{name}` non créé depuis l'URL : {exc}"
            if warning:
                message = f"⚠️ {warning}\n\n{message}"
            return message, gr.update(value=name)
        message = (
            f"✅ Plugin `{name}` créé depuis l'URL et **désactivé**. "
            "Testez-le avec « Tester », puis activez-le avec « Activer » "
            "(case de confiance). Le résultat est la page consultée, pas une "
            "SERP analysée."
        )
        if warning:
            message = f"⚠️ {warning}\n\n{message}"
        return message, gr.update(value=name)

    def activate_url_plugin(self, name, confirmed):
        return self.activate_plugin(name, confirmed)

    def _draft_choices(self) -> list[str]:
        """Noms des brouillons lisibles, pour le menu déroulant."""
        try:
            return [
                str(row.get("name"))
                for row in plugins_api.list_plugin_drafts()
                if row.get("name") and not row.get("error")
            ]
        except Exception as exc:  # noqa: BLE001 - l'onglet doit rester utilisable
            logger.warning("brouillons de plugin illisibles : %s", exc)
            return []

    def refresh_plugin_drafts(self):
        return gr.update(choices=self._draft_choices())

    def save_url_plugin_draft(self, name, url, title, overwrite):
        """Enregistre la définition du formulaire comme brouillon, sans installer.

        La définition vient de :func:`plugins_api.plugin_draft_definition` :
        c'est exactement ce que « Créer » installerait (URL validée, mode,
        manifeste, configuration), mais seul un fichier de
        ``saves/plugin_drafts/`` est écrit. Un brouillon existant n'est
        remplacé que si la case « Écraser » est cochée.
        """
        if not str(url or "").strip():
            return "Saisissez d'abord une URL.", gr.update()
        try:
            definition = plugins_api.plugin_draft_definition(
                self._plugin_root_value(), name, url, title
            )
            path = plugins_api.save_plugin_draft(
                definition["name"], definition, overwrite=bool(overwrite)
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ Brouillon non enregistré : {exc}", gr.update()
        fields = sorted(definition.get("manifest") or {})
        return (
            f"✅ Brouillon `{path.stem}` enregistré dans `{path}` — **rien n'a "
            "été installé**. Cliquez « Installer ce brouillon » pour en faire "
            "un plugin désactivé, « Créer » pour réinstaller la définition du "
            f"formulaire, ou « Comparer » pour l'opposer à une autre version. "
            f"Manifeste : `{len(fields)}` champ(s).",
            gr.update(choices=self._draft_choices(), value=path.stem),
        )

    def load_url_plugin_draft(self, draft):
        """Remplit le formulaire depuis un brouillon (jamais depuis un plugin)."""
        name = str(draft or "").strip()
        if not name:
            return (
                "Choisissez d'abord un brouillon.",
                gr.update(),
                gr.update(),
                gr.update(),
            )
        try:
            payload = plugins_api.load_plugin_draft(name).get("payload") or {}
        except Exception as exc:  # noqa: BLE001
            return (
                f"❌ Brouillon `{name}` illisible : {exc}",
                gr.update(),
                gr.update(),
                gr.update(),
            )
        url = str(payload.get("url") or "")
        if not url:
            return (
                f"❌ Brouillon `{name}` sans URL : il a été écrit par autre chose "
                "que le formulaire.",
                gr.update(),
                gr.update(),
                gr.update(),
            )
        warning = str(payload.get("security_warning") or "").strip()
        mode = payload.get("mode") or "page"
        message = (
            f"✅ Formulaire rempli depuis le brouillon `{name}` (`{mode}`). "
            "**Rien n'est installé** : « Créer » reste le geste d'installation."
        )
        if warning:
            message = f"⚠️ {warning}\n\n{message}"
        return (
            message,
            gr.update(value=str(payload.get("name") or name)),
            gr.update(value=url),
            gr.update(value=str(payload.get("title") or "")),
        )

    def install_url_plugin_draft(self, draft):
        """Installe un brouillon comme plugin **désactivé**, puis le valide.

        C'est la suite qui manquait à un brouillon : il devient un vrai dossier
        de plugin (``enabled = false``), validé sans exécuter son code. Aucun
        dossier existant n'est écrasé : la suppression reste un geste manuel.
        """
        name = str(draft or "").strip()
        if not name:
            return "Choisissez d'abord un brouillon.", gr.update()
        try:
            result = plugins_api.install_plugin_draft(name, self._plugin_root_value())
        except Exception as exc:  # noqa: BLE001
            return f"❌ Brouillon non installé : {exc}", gr.update()
        errors = [
            str(item) for item in (result["validation"] or {}).get("errors") or []
        ]
        lines = [
            f"✅ Brouillon `{name}` installé comme plugin "
            f"`{result['installed']['name']}` **désactivé** "
            f"(cible `{result['installed']['target']}`)."
        ]
        if errors:
            lines.append(f"❌ Validation : {len(errors)} erreur(s), aucun code exécuté.")
            lines.extend(f"- {item}" for item in errors[:10])
        else:
            lines.append("✅ Validation statique réussie (aucun code exécuté).")
        lines.append(
            "Testez-le avec « Tester » (jeton d'autorisation), puis activez-le "
            "avec la case de confiance."
        )
        return "\n\n".join(lines), gr.update(value=result["installed"]["name"])

    def compare_url_plugin_draft(self, draft, other):
        """Diff lisible entre deux brouillons, ou entre un brouillon et un plugin.

        La comparaison avec un plugin installé reste en lecture seule et porte
        sur son manifeste : les valeurs de son `config.toml` ne sont pas
        exposées.
        """
        name_a = str(draft or "").strip()
        if not name_a:
            return "Choisissez d'abord un brouillon (menu « Brouillons enregistrés »)."
        target = str(other or "").strip() or name_a
        try:
            diff = plugins_api.compare_plugin_drafts(
                name_a, target, self._plugin_root_value()
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ Comparaison impossible : {exc}"
        source = (
            "un brouillon"
            if diff.get("source_b") == "draft"
            else "un plugin installé (manifeste seulement)"
        )
        return (
            f"**`{diff['a']}`** contre **`{diff['b']}`** ({source})\n\n"
            f"{diff['summary_md']}"
        )

    def save_download_url(self, url):
        try:
            path = plugins_api.save_download_page_url(url)
        except ValueError as exc:
            return f"❌ {exc}"
        if str(url or "").strip():
            return f"✅ Adresse de la page de téléchargement enregistrée dans `{path}`."
        return "✅ Adresse de la page de téléchargement effacée."

    def open_download_page(self, url):
        """Affiche un lien cliquable — jamais le contenu distant lui-même."""
        return plugins_api.page_link_html(url)

    def _plugin_mcp_tool_names(self) -> list[str]:
        """Outils MCP dynamiques ``plugin_<nom>``, sans charger de plugin."""
        try:
            from brained_search.mcp_server import plugin_tool_names

            return [str(name) for name in plugin_tool_names()]
        except Exception:
            return []

    def _plugin_mcp_warning(self, current) -> str:
        """Avertit si la sélection MCP exclut des outils de plugins.

        ``current`` est la sélection de ``mcp_tools.json`` (``None`` = tous
        les outils). Aucun contournement silencieux : les outils dynamiques
        sont nommés et, s'ils sont exclus, l'avertissement le dit.
        """
        names = self._plugin_mcp_tool_names()
        if not names:
            return ""
        listed = ", ".join(f"`{name}`" for name in names)
        if current is None:
            return (
                "**Outils MCP des plugins** : "
                + listed
                + " — la sélection vaut « tous les outils », ils sont donc "
                "exposés après reconstruction du serveur MCP hébergé."
            )
        excluded = [name for name in names if name not in set(current)]
        text = (
            "**Outils MCP des plugins** : "
            + listed
            + " (dérivés des plugins `output` actifs et autorisés)."
        )
        if excluded:
            text += (
                "\n\n⚠️ **Sélection MCP** : les outils de plugins suivants ne "
                "sont pas cochés et ne seront donc pas exposés par le serveur "
                "MCP hébergé : "
                + ", ".join(f"`{name}`" for name in excluded)
                + ". Modifiez la sélection (`mcp_tools.json`) puis « Apply »."
            )
        return text

    def mcp_tools_ui(self):
        """Sélection par cochage des outils exposés par le serveur MCP."""
        gr.Markdown(
            "Tools exposed by the `brained_search` MCP server (endpoint hosted "
            "by the app). Check a tool to enable it, then “Apply”: the "
            "endpoint is restarted in place."
        )

        self.mcp_tool_checkboxes = []
        current = selected_tools()  # None = sélection par défaut
        for tool, label in MCP_TOOL_LABELS.items():
            with gr.Row():
                gr.Markdown(f"**`{tool}`** — {label}")
                self.mcp_tool_checkboxes.append(
                    gr.Checkbox(
                        value=tool_enabled(tool, current),
                        label="enable",
                        scale=0,
                        elem_id=f"mcp-tool-{tool}",
                    )
                )

        plugin_warning = self._plugin_mcp_warning(current)
        if plugin_warning:
            gr.Markdown(plugin_warning)
        gr.Markdown(
            "*`rag_search` and `list_collections` are only exposed when a "
            "RAG backend is connected anyway. `rag_search` is unchecked by "
            "default: check it and “Apply” to expose document search.*"
        )
        gr.Markdown(endpoint_summary())
        with gr.Row():
            self.btn_mcp_tools_apply = gr.Button("Apply", variant="primary")
            self.btn_mcp_tools_all = gr.Button("Enable all")
        self.mcp_tools_status = gr.Markdown()

        # Sauvegardes de la partie « MCP tools » (exports, jamais relus) :
        # la sélection d'un côté, un fichier par outil — avec leurs
        # réglages pour les outils de recherche — de l'autre.
        add_export_control(
            "mcp_tools.json",
            "MCP tools",
            lambda: {
                "selection": (
                    None if selected_tools() is None else sorted(selected_tools())
                ),
                "selection_meaning": (
                    "null = default selection (all tools but rag_search)"
                ),
                "labels": dict(MCP_TOOL_LABELS),
            },
            download=False,  # écriture serveur simple (partie exclue)
        )
        with gr.Row():
            self.btn_tool_files_save = gr.Button(
                "Save each tool (with its settings) to its file", size="sm", scale=0
            )
        self.tool_files_status = gr.Markdown()

    def save_tool_files(self):
        """Un fichier par outil (exports) : coche, libellé, réglages en vigueur.

        Les réglages d'un outil de recherche sont ceux **appliqués** (valeurs
        du code + overrides de ``profiles.json``) : c'est l'état que le
        prochain appel MCP recevra. Ces fichiers ne sont jamais relus.
        """
        apply_saved_profiles()
        paths = []
        current = selected_tools()
        for tool, label in MCP_TOOL_LABELS.items():
            data = {
                "tool": tool,
                "label": label,
                "enabled": tool_enabled(tool, current),
                "server": "brained_search MCP endpoint hosted by the app",
            }
            if tool in SEARCH_TOOLS:
                data["settings"] = dict(PROFILES.get(resolve_profile(tool), {}))
            paths.append(save_part(f"tools/{tool}.json", f"MCP tool {tool}", data))
        settings = load_profile_settings()
        paths.append(
            save_part(
                "tool_settings.json",
                "Search tool settings",
                {
                    "default": settings["default"],
                    "meaning": "settings come from profiles.json; saved "
                    "files are never read back",
                    "profiles": {
                        tool: dict(PROFILES.get(resolve_profile(tool), {}))
                        for tool in SEARCH_TOOLS
                    },
                },
            )
        )
        return saved_message_many(paths)

    def on_register_events(self):
        # --------------------------------------------------------- plugins
        # Le rafraîchissement réaligne la vue d'ensemble, la sélection et les
        # versions à partir des seuls manifestes (aucun code de plugin chargé).
        refresh_outputs = [
            self.plugin_root_display,
            self.plugin_allowlist_display,
            self.plugin_table,
            self.plugin_select,
            self.plugin_versions,
            self.plugins_empty_message,
            self.plugins_status,
        ]
        self.btn_plugins_refresh.click(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.plugin_select.change(
            self.select_plugin,
            inputs=[self.plugin_select],
            outputs=[
                self.plugin_max_results,
                self.plugin_timeout_s,
                self.plugin_weight,
                self.plugin_profiles,
                self.plugin_local,
                self.plugin_free_keys,
                self.plugin_versions,
                self.plugin_config_status,
            ],
            show_progress="hidden",
        )
        self.btn_plugin_enable.click(
            self.activate_plugin,
            inputs=[self.plugin_select, self.chk_plugin_trust],
            outputs=[self.plugins_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_disable.click(
            self.disable_plugin,
            inputs=[self.plugin_select],
            outputs=[self.plugins_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_enable_disk.click(
            self.enable_plugin_on_disk,
            inputs=[self.plugin_select],
            outputs=[self.plugins_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_unlist.click(
            self.unlist_plugin,
            inputs=[self.plugin_select],
            outputs=[self.plugins_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_config_save.click(
            self.save_plugin_config,
            inputs=[
                self.plugin_select,
                self.plugin_max_results,
                self.plugin_timeout_s,
                self.plugin_weight,
                self.plugin_profiles,
                self.plugin_local,
                self.plugin_free_keys,
            ],
            outputs=[self.plugin_config_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_file_open.click(
            self.open_plugin_file,
            inputs=[self.plugin_select, self.plugin_file_name],
            outputs=[self.plugin_files_status, self.plugin_file_content],
            show_progress="hidden",
        )
        self.btn_plugin_file_save.click(
            self.save_plugin_file,
            inputs=[
                self.plugin_select,
                self.plugin_file_name,
                self.plugin_file_content,
                self.chk_plugin_confirm_write,
            ],
            outputs=[self.plugin_files_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_validate.click(
            self.validate_plugin,
            inputs=[self.plugin_select],
            outputs=[self.plugin_validate_output],
            show_progress="hidden",
        )
        self.btn_plugin_test.click(
            self.test_plugin,
            inputs=[
                self.plugin_select,
                self.plugin_test_brief,
                self.plugin_test_keywords,
                self.plugin_test_languages,
                self.plugin_test_allow_network,
            ],
            outputs=[self.plugin_test_output],
            show_progress="hidden",
        )
        self.btn_plugin_authorize.click(
            self.authorize_plugin_test,
            inputs=[
                self.plugin_select,
                self.plugin_test_brief,
                self.plugin_test_keywords,
                self.plugin_test_languages,
                self.plugin_test_allow_network,
            ],
            outputs=[self.plugin_authorization_output],
            show_progress="hidden",
        )
        self.btn_plugin_authorize_and_test.click(
            self.authorize_and_test_plugin,
            inputs=[
                self.plugin_select,
                self.plugin_test_brief,
                self.plugin_test_keywords,
                self.plugin_test_languages,
                self.plugin_test_allow_network,
            ],
            outputs=[self.plugin_authorization_output],
            show_progress="hidden",
        )
        self.btn_plugin_snapshot.click(
            self.snapshot_plugin,
            inputs=[self.plugin_select],
            outputs=[self.plugin_versions_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_activate_version.click(
            self.activate_plugin_version,
            inputs=[
                self.plugin_select,
                self.plugin_versions,
                self.chk_plugin_confirm_version,
            ],
            outputs=[self.plugin_versions_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_restore_working.click(
            self.restore_plugin_files,
            inputs=[self.plugin_select, self.chk_plugin_confirm_version],
            outputs=[self.plugin_versions_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_export.click(
            self.export_plugin,
            inputs=[self.plugin_select],
            outputs=[self.plugins_status, self.plugin_export_file],
            show_progress="hidden",
        )
        self.plugin_import_archive.upload(
            self.import_plugin_archive,
            inputs=[
                self.plugin_select,
                self.plugin_import_archive,
                self.chk_plugin_import_overwrite,
            ],
            outputs=[self.plugin_import_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_plugin_create.click(
            self.create_plugin,
            inputs=[
                self.new_plugin_name,
                self.new_plugin_target,
                self.new_plugin_uses,
                self.new_plugin_template,
            ],
            outputs=[self.plugin_create_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_url_plugin_create.click(
            self.create_url_plugin,
            inputs=[
                self.url_plugin_name,
                self.url_plugin_url,
                self.url_plugin_title,
            ],
            outputs=[self.url_plugin_status, self.url_plugin_name],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_url_plugin_test.click(
            self.test_url_plugin,
            inputs=[self.url_plugin_name],
            outputs=[self.url_plugin_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_url_plugin_activate.click(
            self.activate_url_plugin,
            inputs=[self.url_plugin_name, self.chk_plugin_trust],
            outputs=[self.url_plugin_status],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_url_plugin_draft_save.click(
            self.save_url_plugin_draft,
            inputs=[
                self.url_plugin_name,
                self.url_plugin_url,
                self.url_plugin_title,
                self.chk_url_plugin_draft_overwrite,
            ],
            outputs=[self.url_plugin_draft_status, self.url_plugin_draft],
            show_progress="hidden",
        )
        self.btn_url_plugin_draft_load.click(
            self.load_url_plugin_draft,
            inputs=[self.url_plugin_draft],
            outputs=[
                self.url_plugin_draft_status,
                self.url_plugin_name,
                self.url_plugin_url,
                self.url_plugin_title,
            ],
            show_progress="hidden",
        )
        self.btn_url_plugin_draft_compare.click(
            self.compare_url_plugin_draft,
            inputs=[self.url_plugin_draft, self.url_plugin_draft_target],
            outputs=[self.url_plugin_draft_status],
            show_progress="hidden",
        )
        self.btn_url_plugin_draft_install.click(
            self.install_url_plugin_draft,
            inputs=[self.url_plugin_draft],
            outputs=[self.url_plugin_draft_status, self.url_plugin_name],
            show_progress="hidden",
        ).then(
            self.refresh_plugins,
            inputs=[],
            outputs=refresh_outputs,
            show_progress="hidden",
        )
        self.btn_url_plugin_draft_refresh.click(
            self.refresh_plugin_drafts,
            inputs=[],
            outputs=[self.url_plugin_draft],
            show_progress="hidden",
        )
        self.btn_plugins_save_url.click(
            self.save_download_url,
            inputs=[self.plugins_download_url],
            outputs=[self.plugins_download_status],
            show_progress="hidden",
        )
        self.btn_plugins_open_page.click(
            self.open_download_page,
            inputs=[self.plugins_download_url],
            outputs=[self.plugins_page_html],
            show_progress="hidden",
        )

        # ------------------------------------------------------- categories
        self.btn_categories_apply.click(
            self.apply_categories,
            inputs=list(self.category_engines.values())
            + list(self.category_plugins.values()),
            outputs=[self.category_status],
        )
        self.btn_categories_reset.click(
            self.reset_categories,
            inputs=[],
            outputs=list(self.category_engines.values())
            + list(self.category_plugins.values()),
        )
        self.btn_mcp_tools_apply.click(
            self.apply_mcp_tools,
            inputs=self.mcp_tool_checkboxes,
            outputs=[self.mcp_tools_status],
        ).then(
            self.show_tools_selection,
            inputs=[],
            outputs=self.mcp_tool_checkboxes,
            show_progress="hidden",
        )
        self.btn_mcp_tools_all.click(
            lambda: [gr.update(value=True)] * len(self.mcp_tool_checkboxes),
            inputs=[],
            outputs=self.mcp_tool_checkboxes,
        )
        self.btn_tool_files_save.click(
            self.save_tool_files,
            inputs=[],
            outputs=[self.tool_files_status],
            show_progress="hidden",
        )

    def apply_mcp_tools(self, *checked):
        """Enregistre la sélection cochée puis relance l'endpoint MCP."""
        tools = {tool for tool, on in zip(MCP_TOOL_LABELS, checked) if on}
        write_tools_selection(tools)
        return restart_mcp_server(self._app)

    def show_tools_selection(self):
        """Réaligne les cases sur la sélection persistée (après application)."""
        current = selected_tools()
        return [
            gr.update(value=tool_enabled(tool, current)) for tool in MCP_TOOL_LABELS
        ]

    def on_subscribe_public_events(self):
        if self._app.f_user_management:
            self._app.subscribe_event(
                name="onSignIn",
                definition={
                    "fn": self.toggle_user_management,
                    "inputs": [self._app.user_id],
                    "outputs": [self.user_management_tab],
                    "show_progress": "hidden",
                },
            )

            self._app.subscribe_event(
                name="onSignOut",
                definition={
                    "fn": self.toggle_user_management,
                    "inputs": [self._app.user_id],
                    "outputs": [self.user_management_tab],
                    "show_progress": "hidden",
                },
            )

    def toggle_user_management(self, user_id):
        """Show/hide the user management, depending on the user's role"""
        with Session(engine) as session:
            user = session.exec(select(User).where(User.id == user_id)).first()
            if user and user.admin:
                return gr.update(visible=True)

            return gr.update(visible=False)
