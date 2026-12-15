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
    "list_collections": "RAG Document collections (local documents available)",
    "memory_recall": (
        "Research memories and personal facts of this instance "
        "(explicit lookup outside a search)"
    ),
    "memory_save_fact": "Save a personal fact (subject, relation, value)",
    "memory_forget": "Forget one memory entry by its id",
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
        ``describe_plugins`` (manifestes et snapshots). Enable, tester ou
        éditer un plugin est un geste explicite ; activer et tester exécutent du
        Python, d'où l'avertissement et la case de confiance.
        """
        gr.Markdown(
            "## Pipeline plugins\nA plugin is Python code executed in the search pipeline (target `llm2`, `scraper`, `llm1` or `output`). It is **not isolated**: only enable trusted code. This tab imports no plugin code on load; the overview only reads the manifests.\n\nNot to be confused with **search providers** (installed packages, `brained_search.providers` entry-point groups), which return web results and are configured in the *Categories* tab: a pipeline plugin is a versioned folder (`plugin.py`, `manifest.json`, `config.toml`) that runs one step of the search. The two mechanisms have different lifecycles and do not replace each other."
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
                f"No plugin in `{state['root']}`. Create a skeleton "
                "below, import an archive, or create one from a URL."
            )
        )
        with gr.Row():
            self.plugin_root_display = gr.Textbox(
                label="Plugin folder (resolved)",
                value=state["root"],
                interactive=False,
                scale=3,
            )
            self.btn_plugins_refresh = gr.Button("Refresh", size="sm", scale=0)
        self.plugin_allowlist_display = gr.Textbox(
            label="Effective allowlist (ordered)",
            value=", ".join(state["allowlist"]),
            interactive=False,
            info=(
                "Read from `saves/pipeline_plugins.json` (app root) or, if set, from BRAINED_PIPELINE_PLUGINS. The standalone MCP server reads the same file. “Enable” adds the plugin to this list; a plugin missing from the list is not run."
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
                    "I understand that enabling a plugin runs its Python code (trusted code only)"
                ),
                value=False,
                scale=2,
            )
            self.btn_plugin_enable = gr.Button(
                "Enable", size="sm", scale=0, variant="primary"
            )
            self.btn_plugin_disable = gr.Button("Disable", size="sm", scale=0)
        with gr.Row():
            self.btn_plugin_enable_disk = gr.Button(
                "Enable on disk only", size="sm", scale=0
            )
            self.btn_plugin_unlist = gr.Button(
                "Remove from list", size="sm", scale=0
            )
        gr.Markdown(
            "*“Enable” performs both required actions: `enabled = true` **and** addition to the persisted allowlist. “Enable on disk only” does not touch the list: the plugin therefore stays inactive for search.*"
        )

        with gr.Accordion("Create a plugin from a URL", open=True):
            gr.Markdown(
                "Two modes, depending on the address:\n- **fixed page**: the URL does not contain `{query}`; the plugin reads this page and extracts its content;\n- **search**: the URL contains `{query}`; each query replaces this marker with the searched keywords (URL-encoded).\n\nThe created plugin is **disabled**: test it, then enable it explicitly (trust checkbox required). The result is the fetched page, not a parsed SERP."
            )
            with gr.Row():
                self.url_plugin_name = gr.Textbox(
                    label="Plugin name (optional)",
                    placeholder="derived from the URL if empty",
                    info=(
                        "Lowercase letters, digits and underscores only. Empty = name derived from host/path, prefixed `page_` or `search_`, with a `_2`, `_3`… suffix on collision."
                    ),
                )
                self.url_plugin_url = gr.Textbox(
                    label="URL",
                    placeholder=(
                        "https://exemple.org/page or https://exemple.org/?q={query}"
                    ),
                )
                self.url_plugin_title = gr.Textbox(
                    label="Title (optional)",
                    placeholder="My source",
                )
            with gr.Row():
                self.btn_url_plugin_create = gr.Button(
                    "Create", size="sm", variant="primary"
                )
                self.btn_url_plugin_test = gr.Button("Tester", size="sm")
                self.btn_url_plugin_activate = gr.Button("Enable", size="sm")
            self.url_plugin_status = gr.Markdown()

            gr.Markdown(
                "*Drafts*: the current definition (validated URL, derived name, manifest and configuration) is saved under `saves/plugin_drafts/` — **nothing is installed**, no code runs and the allowlist is untouched. Review, compare, then “Install this draft” (disabled) or “Create” once the definition suits you."
            )
            with gr.Row():
                self.btn_url_plugin_draft_save = gr.Button(
                    "Save draft", size="sm"
                )
                self.chk_url_plugin_draft_overwrite = gr.Checkbox(
                    label="Overwrite draft with the same name",
                    value=False,
                    container=False,
                )
                self.url_plugin_draft_target = gr.Textbox(
                    label="Compare with (draft or installed plugin)",
                    placeholder="draft or plugin name",
                    scale=2,
                )
                self.btn_url_plugin_draft_compare = gr.Button("Compare", size="sm")
            with gr.Row():
                self.url_plugin_draft = gr.Dropdown(
                    label="Saved drafts",
                    choices=self._draft_choices(),
                    value=None,
                    interactive=True,
                    scale=2,
                )
                self.btn_url_plugin_draft_load = gr.Button(
                    "Load into form", size="sm"
                )
                self.btn_url_plugin_draft_install = gr.Button(
                    "Install this draft (disabled)", size="sm"
                )
                self.btn_url_plugin_draft_refresh = gr.Button("Refresh", size="sm")
            self.url_plugin_draft_status = gr.Markdown()

        with gr.Accordion("Configuration (config.toml)", open=False):
            gr.Markdown(
                "An empty numeric field keeps the current value. `profiles` and `local` are always written; free keys are passed to the plugin via `PluginServices.config`."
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
                    label="timeout_s (seconds, empty = none)",
                    value=first_plugin.get("timeout_s"),
                    minimum=0,
                )
                self.plugin_weight = gr.Number(
                    label="weight (0 to 10)",
                    value=first_plugin.get("weight"),
                    minimum=0,
                    maximum=10,
                )
            with gr.Row():
                self.plugin_profiles = gr.Textbox(
                    label=(
                        "profiles (comma-separated: fast, balanced, extended)"
                    ),
                    value=", ".join(
                        first_plugin.get("profiles") or plugins_api.PIPELINE_PROFILES
                    ),
                )
                self.plugin_local = gr.Checkbox(
                    label="local", value=bool(first_plugin.get("local"))
                )
            self.plugin_free_keys = gr.Textbox(
                label="Free keys (one `key = value` per line)",
                lines=3,
                placeholder="api_url = https://exemple.org/search",
                info=(
                    "Empty = the plugin's existing free keys are kept. Secret values are never shown in the overview."
                ),
            )
            with gr.Row():
                self.btn_plugin_config_save = gr.Button(
                    "Save configuration", size="sm", variant="primary"
                )
            self.plugin_config_status = gr.Markdown()

        with gr.Accordion("Files (working copy)", open=False):
            gr.Markdown(
                "Editing `plugin.py` writes executable code. Read the file, then tick the confirmation before saving; snapshot the working files if you may need to roll back."
            )
            with gr.Row():
                self.plugin_file_name = gr.Dropdown(
                    label="File",
                    choices=list(plugins_api.PLUGIN_FILES),
                    value="plugin.py",
                    allow_custom_value=True,
                )
                self.btn_plugin_file_open = gr.Button("Open", size="sm", scale=0)
            self.plugin_file_content = gr.Code(
                label="Content", language="python", lines=18
            )
            with gr.Row():
                self.chk_plugin_confirm_write = gr.Checkbox(
                    label="I have read this file; overwrite the working copy",
                    value=False,
                )
                self.btn_plugin_file_save = gr.Button(
                    "Save file", size="sm", variant="primary"
                )
            self.plugin_files_status = gr.Markdown()

        with gr.Accordion("Validate and test (activation unchanged)", open=False):
            gr.Markdown(
                "**Validate** reads the manifest, `config.toml` and the syntax of `plugin.py`: no code is executed. **Test** imports and runs `plugin.py` once, **in an isolated subprocess** (wiped environment, network cut unless declared, real timeout), with an artificial brief. In both cases, **the enabled state is unchanged** and the allowlist is not modified."
            )
            self.plugin_test_brief = gr.Textbox(
                label="Brief",
                value=(
                    "What do the Python 3.14 release notes say? A brief long enough to satisfy the search contract."
                ),
                lines=2,
            )
            self.plugin_test_keywords = gr.Textbox(
                label=(
                    "Keyword sets (one per line, terms separated by commas)"
                ),
                value=(
                    "python 3.14 release notes\npython 3.14 changelog"
                ),
                lines=2,
            )
            self.plugin_test_languages = gr.Textbox(
                label="Languages (comma-separated)", value="fr"
            )
            self.plugin_test_allow_network = gr.Checkbox(
                label=(
                    "Allow network for this test only (without editing manifest.json)"
                ),
                value=False,
            )
            with gr.Row():
                self.btn_plugin_validate = gr.Button(
                    "Validate (without executing)", size="sm"
                )
                self.btn_plugin_test = gr.Button("Test plugin", size="sm")
            self.plugin_validate_output = gr.Markdown()
            self.plugin_test_output = gr.Markdown()
            gr.Markdown(
                "**Grant a test by the agent**: the chat cannot "
                "run a plugin's code without your consent. This button "
                "issues a single-use token, tied to this plugin, the "
                "current files and the settings above ; paste it into the "
                "conversation. It expires after "
                f"{plugins_api.AUTHORIZATION_TTL_S // 60} minutes and is only "
                "good for one use. **Grant and test** does the same in one "
                "click: the token is issued then consumed immediately (no "
                "token to copy), and the test runs in the isolated sandbox."
            )
            with gr.Row():
                self.btn_plugin_authorize = gr.Button(
                    "Grant a test by the agent", size="sm"
                )
                self.btn_plugin_authorize_and_test = gr.Button(
                    "Grant and test", variant="primary", size="sm"
                )
            self.plugin_authorization_output = gr.Markdown()

        with gr.Accordion("Versions", open=False):
            gr.Markdown(
                "A snapshot freezes the working files under `versions/vNNNN` and becomes the active version. Activating a version (or returning to the working files) replaces what the loader runs."
            )
            self.plugin_versions = gr.Dropdown(
                label="Version", choices=first_versions, value=first_version
            )
            with gr.Row():
                self.btn_plugin_snapshot = gr.Button(
                    "Snapshot working files", size="sm"
                )
                self.btn_plugin_activate_version = gr.Button(
                    "Activate selected version", size="sm"
                )
                self.btn_plugin_restore_working = gr.Button(
                    "Return to working files", size="sm"
                )
            self.chk_plugin_confirm_version = gr.Checkbox(
                label="I understand that this replaces the executed files",
                value=False,
            )
            self.plugin_versions_status = gr.Markdown()

        with gr.Accordion("Import / export", open=False):
            gr.Markdown(
                "The export is a ZIP archive of the plugin folder. The import only reads a local ZIP archive; the app never downloads an archive by itself. The imported plugin stays **disabled**."
            )
            with gr.Row():
                self.btn_plugin_export = gr.Button(
                    "Exporter l'archive (ZIP)", size="sm"
                )
                self.plugin_export_file = gr.File(
                    label="Archive to download", interactive=False
                )
            with gr.Row():
                self.plugin_import_archive = gr.UploadButton(
                    "Import a plugin archive (ZIP)",
                    file_types=[".zip"],
                    size="sm",
                )
                self.chk_plugin_import_overwrite = gr.Checkbox(
                    label="Replace plugin with the same name",
                    value=False,
                )
            self.plugin_import_status = gr.Markdown()

        with gr.Accordion("Create a plugin skeleton", open=False):
            gr.Markdown(
                "Creates `manifest.json`, `plugin.py`, `config.toml` and `README.md` with neutral values; edit them afterwards. For a simple web source, prefer “Create a plugin from a URL”."
            )
            with gr.Row():
                self.new_plugin_name = gr.Textbox(label="Name", placeholder="mon_plugin")
                self.new_plugin_target = gr.Dropdown(
                    label="Target",
                    choices=list(plugins_api.TARGETS),
                    value="llm2",
                )
                self.new_plugin_uses = gr.Dropdown(
                    label="Usages",
                    choices=list(plugins_api.USES),
                    value="brief",
                )
                self.new_plugin_template = gr.Dropdown(
                    label="Template",
                    choices=list(plugins_api.TEMPLATES),
                    value="echo",
                    info=(
                        "echo: no network, all targets; data: output; fetch: scraper; hits: llm2/scraper; passages: llm1"
                    ),
                )
            self.btn_plugin_create = gr.Button("Create", size="sm", variant="primary")
            self.plugin_create_status = gr.Markdown()

        with gr.Accordion("Plugin download page", open=False):
            gr.Markdown(
                "Optional address of a page where plugins are published. The app only shows a clickable link: no remote page is embedded or fetched, so an untrusted page cannot inject anything here. You can enter the address now or later."
            )
            self.plugins_download_url = gr.Textbox(
                label="Web page URL",
                value=plugins_api.download_page_url(),
                placeholder="https://exemple.org/plugins",
            )
            with gr.Row():
                self.btn_plugins_save_url = gr.Button("Save URL", size="sm")
                self.btn_plugins_open_page = gr.Button("Open page", size="sm")
            self.plugins_page_html = gr.HTML("")
            self.plugin_archive_url = gr.Textbox(
                label="Archive URL (download in the browser, then import)",
                placeholder="https://exemple.org/plugins/mon_plugin.zip",
                info=(
                    "Shown only; the app does not fetch it. Download the ZIP, then use “Import a plugin archive” above."
                ),
            )
            self.plugins_download_status = gr.Markdown()

        # Export de la vue d'ensemble (jamais relu) : racine, allowlist et
        # métadonnées de chaque plugin.
        add_export_control(
            "plugins.json",
            "Plugins",
            lambda: plugins_api.export_state(),
            label="Save plugin state to a file",
        )

    # ------------------------------------------------------------------
    # Callbacks de l'onglet « Plugins »
    # ------------------------------------------------------------------
    def _plugin_root_value(self) -> str:
        """Racine effective, résolue **à l'appel** (jamais le champ figé).

        Le champ « Dossier des plugins » est un affichage : after un « Apply »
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
        """Décrit l'état réel : installed, in the list, activité sur disque."""
        state = plugins_api.safe_dashboard_state()
        plugin = plugins_api.find_plugin(state, name)
        if plugin is None:
            return "not found after the action"
        installed = "installed"
        in_list = "in the list" if plugin.get("allowed") else "not in the list"
        enabled = "enabled=true" if plugin.get("enabled") else "enabled=false"
        tested = plugins_api.TEST_STATE_LABELS.get(
            str(plugin.get("test_state") or "never"), "never tested"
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
                f"No plugin in `{state['root']}`. Create a skeleton "
                "below, import an archive, or create one from a URL."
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
                "Select a plugin first.",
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
                f"❌ `{name}` n` is not in `{state['root']}`.",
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
                f"Metadata loaded for `{name}`. Free keys are "
                "not displayed; an empty field keeps its current value."
            ),
        )

    def activate_plugin(self, name, confirmed):
        """Active réellement : ``enabled=true`` **et** ajout à l'allowlist."""
        if not name:
            return "Select a plugin first."
        if not confirmed:
            return (
                "⚠️ Tick the trust checkbox first: enabling a plugin runs its Python code in the search process."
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
                    f"❌ `{name}` could not be enabled: {exc}. The allowlist "
                    "and `enabled` were not modified together; fix and "
                    "retry."
                )
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{name}` could not be enabled: {exc}"
        message = (
            f"✅ `{name}` enabled in the app: "
            f"{self._plugin_state_line(name)}. It will run during "
            "searches, even if the hosted MCP server is not restarted yet."
        )
        if errors:
            message += "\n\n⚠️ " + "; ".join(errors)
        message += "\n\n**Hosted MCP status**: " + self._restart_hosted_mcp()
        message += (
            "\n\n*The direct call from “Unified search” is independent of the MCP restart: it uses the same pipeline services.*"
        )
        return message

    def enable_plugin_on_disk(self, name):
        """Active ``enabled`` sans toucher à l'allowlist (action distincte)."""
        if not name:
            return "Select a plugin first."
        try:
            plugins_api.set_plugin_enabled(self._plugin_root_value(), name, True)
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{name}` n` could not be enabled on disk: {exc}"
        return (
            f"✅ `{name}` enabled on disk: {self._plugin_state_line(name)}. "
            "It is not added to the allowlist: it will not run until you "
            "use “Enable”."
        )

    def disable_plugin(self, name):
        if not name:
            return "Select a plugin first."
        try:
            plugins_api.set_plugin_enabled(self._plugin_root_value(), name, False)
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{name}` could not be disabled: {exc}"
        message = (
            f"✅ `{name}` disabled in the app: "
            f"{self._plugin_state_line(name)}. It stays in the list but will "
            "not run."
        )
        message += "\n\n**Hosted MCP status**: " + self._restart_hosted_mcp()
        return message

    def unlist_plugin(self, name):
        """Retire le plugin de l'allowlist persistée (sans changer enabled)."""
        if not name:
            return "Select a plugin first."
        root = self._plugin_root_value()
        state = plugins_api.safe_dashboard_state()
        allowlist = [item for item in state["allowlist"] if item != name]
        try:
            plugins_api.apply_plugin_settings({"root": root, "allowlist": allowlist})
        except plugins_api.PluginApiUnavailable:
            try:
                plugins_api.set_pipeline_plugin_allowlist(allowlist)
            except Exception as exc:  # noqa: BLE001
                return f"❌ `{name}` could not be removed from the list: {exc}"
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{name}` n` could not be removed from the list: {exc}"
        message = (
            f"✅ `{name}` removed from the list in the app: "
            f"{self._plugin_state_line(name)}. It will no longer run; "
            "`enabled` was not changed."
        )
        message += "\n\n**Hosted MCP status**: " + self._restart_hosted_mcp()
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
            return "Select a plugin first."
        values: dict = {}
        try:
            if max_results not in (None, ""):
                values["max_results"] = int(max_results)
            if timeout_s not in (None, ""):
                values["timeout_s"] = float(timeout_s)
            if weight not in (None, ""):
                values["weight"] = float(weight)
        except (TypeError, ValueError) as exc:
            return f"❌ Invalid numeric value: {exc}"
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
            return f"❌ Configuration of `{name}` not saved: {exc}"
        return (
            f"✅ Configuration of `{name}` saved in `config.toml`. "
            "Upcoming searches (after “Apply”) will use it."
        )

    def open_plugin_file(self, name, filename):
        if not name or not filename:
            return "Select a plugin and a file first.", gr.update()
        try:
            content = plugins_api.read_plugin_file(
                self._plugin_root_value(), name, filename
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{filename}` not read: {exc}", gr.update()
        return (
            f"`{filename}` loaded from `{name}` (working copy).",
            gr.update(value=content),
        )

    def save_plugin_file(self, name, filename, content, confirmed):
        if not name or not filename:
            return "Select a plugin and a file first."
        if not confirmed:
            return (
                "⚠️ Tick “I have read this file” first: writing `plugin.py` changes the code that will run."
            )
        try:
            plugins_api.write_plugin_file(
                self._plugin_root_value(), name, filename, content or ""
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ `{filename}` not saved: {exc}"
        return (
            f"✅ `{filename}` saved for `{name}`. Create a snapshot "
            "of the working files if you will need to come back to this state."
        )

    def validate_plugin(self, name):
        """Valide la structure **sans exécuter** le code du plugin.

        C'est l'étape sûre : manifeste, ``config.toml``, syntaxe de
        ``plugin.py`` et forme de ``entry_point``. Le contrat d'exécution
        (familles de sortie, cibles) n'est vérifié qu'au test.
        """
        if not name:
            return "Select a plugin first."
        try:
            report = plugins_api.validate_plugin_folder(self._plugin_root_value(), name)
        except Exception as exc:  # noqa: BLE001 - l'onglet doit rester utilisable
            return f"❌ Validation of `{name}` impossible : {exc}"
        errors = [str(item) for item in report.get("errors") or []]
        warnings = [str(item) for item in report.get("warnings") or []]
        lines: list[str] = []
        if errors:
            lines.append(f"❌ `{name}` : {len(errors)} error(s), no code executed.")
            lines.extend(f"- {item}" for item in errors[:10])
        else:
            lines.append(f"✅ `{name}` : valid structure, no code executed.")
        if warnings:
            lines.append("")
            lines.append("*Warnings*")
            lines.extend(f"- {item}" for item in warnings[:6])
        tested = plugins_api.TEST_STATE_LABELS.get(
            plugins_api.plugin_test_state(self._plugin_root_value(), name),
            "never tested",
        )
        lines.extend(["", f"Test state: **{tested}**."])
        return "\n".join(lines)

    def test_plugin(self, name, brief, keyword_sets, languages, allow_network=False):
        """Exécute le plugin une fois — sans modifier son activation.

        ``allow_network`` ouvre le réseau **pour ce test seulement** dans le bac
        à sable (accord ponctuel) ; le ``manifest.json`` n'est pas modifié.
        """
        if not name:
            return "Select a plugin first."
        sets = [
            [term.strip() for term in line.split(",") if term.strip()]
            for line in str(keyword_sets or "").splitlines()
            if line.strip()
        ]
        sets = [terms for terms in sets if terms]
        if not sets:
            return "❌ At least one keyword set is required for the test."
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
                f"❌ Test of `{name}` failed after {elapsed:.2f} s : "
                f"{type(exc).__name__}: {exc}\n\n*The enabled state is unchanged.*"
            )
        elapsed = time.monotonic() - started
        output = plugins_api.bounded_text(result)
        tested = plugins_api.TEST_STATE_LABELS.get(
            plugins_api.plugin_test_state(self._plugin_root_value(), name),
            "tested",
        )
        sandbox = (result or {}).get("sandbox") if isinstance(result, dict) else None
        limits = ""
        if isinstance(sandbox, dict):
            if sandbox.get("isolated"):
                reason = sandbox.get("network")
                if reason == "declared":
                    network = "declared by the manifest"
                elif reason == "granted":
                    network = "**granted for this test only**"
                else:
                    network = "**cut off**"
                limits = (
                    f" Isolated subprocess: wiped environment, network "
                    f"{network}, process killed when the timeout expires."
                )
            else:
                limits = " Run **in the app process**."
        return (
            f"**{name}** — tested in {elapsed:.2f} s (`plugin.py` was imported "
            f"and run).{limits} The enabled state is unchanged; "
            f"test state: **{tested}**.\n\n```text\n"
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
            return "Select a plugin first."
        sets = [
            [term.strip() for term in line.split(",") if term.strip()]
            for line in str(keyword_sets or "").splitlines()
            if line.strip()
        ]
        sets = [terms for terms in sets if terms]
        if not sets:
            return "❌ At least one keyword set is required for the test."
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
            return f"❌ Authorization refused: {type(exc).__name__}: {exc}"
        state = plugins_api.TEST_STATE_LABELS.get(
            plugins_api.plugin_test_state(self._plugin_root_value(), name),
            "unknown",
        )
        network = (
            " ; network **granted for this test only**"
            if bool(allow_network)
            else ""
        )
        return (
            f"Authorization token for **{name}** (valid once, expires at "
            f"`{granted['expires_at']}`, test state: *{state}*"
            f"{network}) :\n```\n\nPaste it into the conversation. Any change to the plugin files revokes the authorization.\n"
            f"```text\n{granted['token']}\n```\n\n"
            "Paste it into the conversation. Any change to the plugin files "
            "revokes the authorization."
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
            return "Select a plugin first."
        sets = [
            [term.strip() for term in line.split(",") if term.strip()]
            for line in str(keyword_sets or "").splitlines()
            if line.strip()
        ]
        sets = [terms for terms in sets if terms]
        if not sets:
            return "❌ At least one keyword set is required for the test."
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
            return f"❌ “Grant and test” failed: {type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - started
        state = plugins_api.TEST_STATE_LABELS.get(
            str(verdict.get("test_state") or "never"), "never tested"
        )
        if not verdict.get("ok"):
            error = str(verdict.get("error") or "test failed")
            return (
                f"❌ **{name}** — “Grant and test”: {error} "
                f"after {elapsed:.2f} s. Test state: **{state}**. "
                "*The enabled state is unchanged.*"
            )
        result = verdict.get("result") or {}
        sandbox = result.get("sandbox") if isinstance(result, dict) else None
        network = ""
        if isinstance(sandbox, dict) and sandbox.get("isolated"):
            reason = sandbox.get("network")
            if reason == "declared":
                network = "network **declared by the manifest**"
            elif reason == "granted":
                network = "network **granted for this test only**"
            else:
                network = "network **cut off**"
            environment = "wiped environment" if sandbox.get("environment") else ""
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
            f"✅ **{name}** — tested in {duration_text}, in the isolated "
            f"subprocess{limits}. Test state: **{state}**. The enabled state "
            "is unchanged.\n\n"
            "The verdict is saved (`plugin_tests.json`): the agent can read it "
            "back via `list_plugins` / `validate_plugin`, without copying a "
            "token.\n\n```text\n"
            f"{output}\n```"
        )

    def test_url_plugin(self, name):
        """Teste le plugin créé depuis une URL avec un brief neutre."""
        return self.test_plugin(
            name,
            "Test of a plugin created from a URL; this brief is enough for the contract.",
            "test plugin url",
            "fr",
        )

    def snapshot_plugin(self, name):
        if not name:
            return "Select a plugin first."
        try:
            path = plugins_api.create_snapshot(self._plugin_root_value(), name)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Snapshot of `{name}` failed: {exc}"
        return f"✅ Snapshot created and activated: `{path}`."

    def activate_plugin_version(self, name, version, confirmed):
        if not name:
            return "Select a plugin first."
        if not version:
            return (
                "Choose a version first (or “Return to working files”)."
            )
        if not confirmed:
            return (
                "⚠️ Tick the confirmation first: the loader will run the selected version."
            )
        try:
            plugins_api.activate_version(self._plugin_root_value(), name, version)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Version `{version}` not activated: {exc}"
        return f"✅ `{name}` now runs version `{version}`."

    def restore_plugin_files(self, name, confirmed):
        if not name:
            return "Select a plugin first."
        if not confirmed:
            return (
                "⚠️ Tick the confirmation first: the loader will run the working files instead of the active snapshot."
            )
        try:
            plugins_api.activate_version(self._plugin_root_value(), name, None)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Working files not restored: {exc}"
        return f"✅ `{name}` now runs its working files."

    def export_plugin(self, name):
        if not name:
            return "Select a plugin first.", gr.update()
        try:
            path = plugins_api.export_plugin_archive(self._plugin_root_value(), name)
        except Exception as exc:  # noqa: BLE001
            return f"❌ Export of `{name}` failed: {exc}", gr.update()
        return (
            f"✅ Archive written: `{path}` — click the file to download it.",
            gr.update(value=str(path)),
        )

    def import_plugin_archive(self, name, archive, overwrite):
        """Importe une archive ZIP déjà présente sur le disque (upload)."""
        if not archive:
            return "Choose a ZIP archive first."
        if isinstance(archive, (list, tuple)):
            archive = archive[0] if archive else ""
        if not archive:
            return "Choose a ZIP archive first."
        try:
            result = plugins_api.import_plugin_archive(
                self._plugin_root_value(), archive, bool(overwrite)
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ Import failed: {exc}"
        detail = ""
        if isinstance(result, dict):
            name_imported = result.get("name") or result.get("plugin")
            if name_imported:
                detail = f" (`{name_imported}`)"
        return (
            f"✅ Archive imported{detail}. The imported plugin is **always "
            "disabled**: review its files, test it, then enable it "
            "explicitly."
        )

    def create_plugin(self, name, target, uses, template="echo"):
        if not name:
            return "Enter a plugin name first."
        try:
            plugins_api.create_plugin(
                self._plugin_root_value(), name, target, uses, template=template
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ Plugin `{name}` not created: {exc}"
        return (
            f"✅ Plugin `{name}` created (target `{target}`, usages `{uses}`, "
            f"template `{template}`), **disabled**. Validate it (no code "
            "runs), test it, then enable it if you trust the "
            "code."
        )

    def create_url_plugin(self, name, url, title):
        """Crée un plugin depuis une URL, avec nom facultatif dérivé.

        Retourne ``(message, mise_à_jour_du_champ_nom)`` : le nom réellement
        créé est réaffiché, ce qui permet d'enchaîner « Tester » et
        « Enable » sans le retaper.
        """
        name = str(name or "").strip()
        url = str(url or "").strip()
        if not url:
            return "Enter a URL first.", gr.update()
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
                f"❌ Invalid plugin name: `{name}` "
                "(lowercase letters, digits and underscores only)."
            )
            if warning:
                message = f"⚠️ {warning}\n\n{message}"
            return message, gr.update()
        elif name in reserved:
            message = f"❌ Reserved plugin name: `{name}`. Choose another name."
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
            message = f"❌ Plugin `{name}` not created from the URL: {exc}"
            if warning:
                message = f"⚠️ {warning}\n\n{message}"
            return message, gr.update(value=name)
        message = (
            f"✅ Plugin `{name}` created from the URL and **disabled**. "
            "Test it with “Test”, then enable it with “Enable” "
            "(trust checkbox). The result is the fetched page, not a "
            "parsed SERP."
        )
        if warning:
            message = f"⚠️ {warning}\n\n{message}"
        return message, gr.update(value=name)

    def activate_url_plugin(self, name, confirmed):
        return self.activate_plugin(name, confirmed)

    def _draft_choices(self) -> list[str]:
        """Names des brouillons lisibles, pour le menu déroulant."""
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
        c'est exactement ce que « Create » installerait (URL validée, mode,
        manifeste, configuration), mais seul un fichier de
        ``saves/plugin_drafts/`` est écrit. Un brouillon existant n'est
        remplacé que si la case « Écraser » est cochée.
        """
        if not str(url or "").strip():
            return "Enter a URL first.", gr.update()
        try:
            definition = plugins_api.plugin_draft_definition(
                self._plugin_root_value(), name, url, title
            )
            path = plugins_api.save_plugin_draft(
                definition["name"], definition, overwrite=bool(overwrite)
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ Draft not saved: {exc}", gr.update()
        fields = sorted(definition.get("manifest") or {})
        return (
            f"✅ Draft `{path.stem}` saved in `{path}` — **nothing was "
            "installed**. Click “Install this draft” to make it a disabled "
            "plugin, “Create” to reinstall the definition from "
            f"the form, or “Compare” to set it against another version. "
            f"Manifest: `{len(fields)}` field(s).",
            gr.update(choices=self._draft_choices(), value=path.stem),
        )

    def load_url_plugin_draft(self, draft):
        """Remplit le formulaire depuis a draft (jamais depuis un plugin)."""
        name = str(draft or "").strip()
        if not name:
            return (
                "Choose a draft first.",
                gr.update(),
                gr.update(),
                gr.update(),
            )
        try:
            payload = plugins_api.load_plugin_draft(name).get("payload") or {}
        except Exception as exc:  # noqa: BLE001
            return (
                f"❌ Draft `{name}` unreadable: {exc}",
                gr.update(),
                gr.update(),
                gr.update(),
            )
        url = str(payload.get("url") or "")
        if not url:
            return (
                f"❌ Draft `{name}` has no URL: it was written by something "
                "other than the form.",
                gr.update(),
                gr.update(),
                gr.update(),
            )
        warning = str(payload.get("security_warning") or "").strip()
        mode = payload.get("mode") or "page"
        message = (
            f"✅ Form filled from draft `{name}` (`{mode}`). "
            "**Nothing is installed**: “Create” remains the install action."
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
        """Installe a draft comme plugin **désactivé**, puis le valide.

        C'est la suite qui manquait à un brouillon : il devient un vrai dossier
        de plugin (``enabled = false``), validé sans exécuter son code. Aucun
        dossier existant n'est écrasé : la suppression reste un geste manuel.
        """
        name = str(draft or "").strip()
        if not name:
            return "Choose a draft first.", gr.update()
        try:
            result = plugins_api.install_plugin_draft(name, self._plugin_root_value())
        except Exception as exc:  # noqa: BLE001
            return f"❌ Draft not installed: {exc}", gr.update()
        errors = [
            str(item) for item in (result["validation"] or {}).get("errors") or []
        ]
        lines = [
            f"✅ Draft `{name}` installed as plugin "
            f"`{result['installed']['name']}` **disabled** "
            f"(target `{result['installed']['target']}`)."
        ]
        if errors:
            lines.append(f"❌ Validation : {len(errors)} error(s), no code executed.")
            lines.extend(f"- {item}" for item in errors[:10])
        else:
            lines.append("✅ Static validation passed (no code executed).")
        lines.append(
            "Test it with “Test” (authorization token), then enable it with the trust checkbox."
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
            return "Choose a draft first (“Saved drafts” menu)."
        target = str(other or "").strip() or name_a
        try:
            diff = plugins_api.compare_plugin_drafts(
                name_a, target, self._plugin_root_value()
            )
        except Exception as exc:  # noqa: BLE001
            return f"❌ Comparison impossible: {exc}"
        source = (
            "a draft"
            if diff.get("source_b") == "draft"
            else "an installed plugin (manifest only)"
        )
        return (
            f"**`{diff['a']}`** vs **`{diff['b']}`** ({source})\n\n"
            f"{diff['summary_md']}"
        )

    def save_download_url(self, url):
        try:
            path = plugins_api.save_download_page_url(url)
        except ValueError as exc:
            return f"❌ {exc}"
        if str(url or "").strip():
            return f"✅ Download page address saved in `{path}`."
        return "✅ Download page address cleared."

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
                "**Plugin MCP tools**: "
                + listed
                + " — the selection means “all tools”, so they are exposed once the hosted MCP server is rebuilt."
            )
        excluded = [name for name in names if name not in set(current)]
        text = (
            "**Plugin MCP tools**: "
            + listed
            + " (derived from active, allowed `output` plugins)."
        )
        if excluded:
            text += (
                "\n\n⚠️ **MCP selection**: the following plugin tools are unchecked and will therefore not be exposed by the hosted MCP server: "
                + ", ".join(f"`{name}`" for name in excluded)
                + ". Change the selection (`mcp_tools.json`) then “Apply”."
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
