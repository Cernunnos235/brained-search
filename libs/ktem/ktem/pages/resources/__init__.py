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
    write_tools_selection,
)
from ktem.mcp.ui import MCPManagement
from ktem.rerankings.ui import RerankingManagement
from ktem.saves import (
    add_export_control,
    save_part,
    saved_message_many,
)
from sqlmodel import Session, select

from .user import UserManagement

# Libellés des outils du serveur MCP brained_search (onglet « Outils MCP »).
# Les noms doivent rester alignés sur brained_search.mcp_server.ALL_TOOLS.
MCP_TOOL_LABELS = {
    "brained_search": "Balanced Web + optional RAG: one brief, 1-3 keyword groups, sourced synthesis",
    "deep_brained_search": "Deep Web + optional RAG: one brief, 1-5 keyword groups, sourced synthesis",
    "fast_search": "Fast Web + optional RAG: one brief, 1-3 keyword groups, no sum_LLM synthesis",
    "rag_search": "Document search only (internal indices, no web)",
    "list_collections": "Document collections available to the user",
    "settings": (
        "Search tools settings: advanced parameters, application categories "
        "and SearXNG categories/engines"
    ),
    "get_source": "Full passage of one source (id p12 / w3 / r2)",
    "scrape_urls": (
        "Read given URLs (1-10 pages): local scraper, Jina Reader fallback, "
        "no search and no synthesis"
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
        with gr.Tab("Index Collections") as self.index_management_tab:
            self.index_management = IndexManagement(self._app)

        with gr.Tab("LLMs") as self.llm_management_tab:
            self.llm_management = LLMManagement(self._app)

        with gr.Tab("Embeddings") as self.emb_management_tab:
            self.emb_management = EmbeddingManagement(self._app)

        with gr.Tab("Rerankings") as self.rerank_management_tab:
            self.rerank_management = RerankingManagement(self._app)

        with gr.Tab("Categories") as self.category_management_tab:
            self.category_ui()

        with gr.Tab("MCP Servers") as self.mcp_management_tab:
            self.mcp_management = MCPManagement(self._app)

        with gr.Tab("MCP tools") as self.mcp_tools_tab:
            self.mcp_tools_ui()

        if self._app.f_user_management:
            with gr.Tab("Users", visible=False) as self.user_management_tab:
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
            "### Additional search provider plugins\n"
            "Optional: install trusted Python packages exposing providers in "
            "the `brained_search.providers` entry-point group, then enter "
            "provider names per category below. These providers run in addition "
            "to SearXNG/LangSearch. Empty means no additional provider."
        )
        self.category_plugins = {}
        for category in SEARCH_CATEGORIES:
            self.category_plugins[category] = gr.Textbox(
                label=f"{CATEGORY_LABELS.get(category, category)} provider plugins",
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

    def mcp_tools_ui(self):
        """Sélection par cochage des outils exposés par le serveur MCP."""
        gr.Markdown(
            "Tools exposed by the `brained_search` MCP server (endpoint hosted "
            "by the app). Check a tool to enable it, then “Apply”: the "
            "endpoint is restarted in place."
        )

        self.mcp_tool_checkboxes = []
        current = selected_tools()  # None = tous les outils
        for tool, label in MCP_TOOL_LABELS.items():
            with gr.Row():
                gr.Markdown(f"**`{tool}`** — {label}")
                self.mcp_tool_checkboxes.append(
                    gr.Checkbox(
                        value=current is None or tool in current,
                        label="enable",
                        scale=0,
                        elem_id=f"mcp-tool-{tool}",
                    )
                )

        gr.Markdown(
            "*`rag_search` and `list_collections` are only exposed when a "
            "RAG backend is connected anyway.*"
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
                "selection": None if selected_tools() is None
                else sorted(selected_tools()),
                "selection_meaning": "null = all tools",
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
                "enabled": current is None or tool in current,
                "server": "brained_search MCP endpoint hosted by the app",
            }
            if tool in SEARCH_TOOLS:
                data["settings"] = dict(
                    PROFILES.get(resolve_profile(tool), {})
                )
            paths.append(
                save_part(f"tools/{tool}.json", f"MCP tool {tool}", data)
            )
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
        tools = {
            tool for tool, on in zip(MCP_TOOL_LABELS, checked) if on
        }
        write_tools_selection(tools)
        return restart_mcp_server(self._app)

    def show_tools_selection(self):
        """Réaligne les cases sur la sélection persistée (après application)."""
        current = selected_tools()
        return [
            gr.update(value=current is None or tool in current)
            for tool in MCP_TOOL_LABELS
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
