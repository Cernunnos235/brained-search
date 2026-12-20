"""Page Gradio « Recherche unifiée » (brained_search).

Permet de lancer une recherche croisant documents internes (RAG hybride
Kotaemon) et Web (SearXNG + présélection sel_LLM + scraping), suivie d'une
synthèse sourcée par sum_LLM. Affiche la réponse, les affirmations avec leurs
sources, les contradictions, les informations manquantes et la trace.

Organisation de la colonne de saisie :
- brief + mots-clés + sources + profil + collections (haut niveau) ;
- **plan de recherche** : à partir du seul brief, sel_LLM propose 2 à 4 requêtes,
  les langues, la fraîcheur et la catégorie SearXNG (``brained_search.planner``).
  La case « Plan the search from the brief (sel_LLM) » l'applique au lancement en
  ne remplissant que les champs laissés vides ; le bouton « Preview the plan »
  écrit le plan dans les champs pour le relire et le corriger. Les recherches
  venues du serveur MCP (port 8765) ne passent pas par ce plan ;
- choix de sum_LLM et de sel_LLM directement dans l'onglet ;
- **preset de sel_LLM** : le menu ne choisit qu'un nom ; la taille du modèle
  (``little``/``medium``), les instructions ajoutées devant le prompt de
  présélection, le niveau de raisonnement et les plafonds de tokens d'entrée et
  de sortie se règlent dans ``saves/sel_LLM/presets.json`` (voir
  ``ktem.sel_llm_presets``), pas dans l'interface ;
- replis des LLM (2 par rôle) : fournisseur (openrouter, llmgateway, ollama,
  openai) + nom précis du modèle, essayés dans l'ordre en cas d'échec ;
- options avancées : « Limites & budget », « Sources Web & scraping »,
  « Moteurs SearXNG », « LangSearch » (second fournisseur Web interrogé en
  parallèle de SearXNG, clé API requise), le réglage **usage des fournisseurs à
  quota** (« légère » / « fréquente », voir 4.md §4.24), « Qualité de la
  réponse », « Export » ;
- le profil ne fait que **pré-remplir** les curseurs : une valeur modifiée
  l'emporte (y compris au-delà de la valeur du profil).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from typing import Any, Mapping

import gradio as gr
from brained_search import SearchRequest
from brained_search.authority import normalize_authority_mode
from brained_search.config import (
    PROFILES,
    BrainedSearchConfig,
    normalize_quota_mode,
    profile_max_keyword_sets,
    resolve_profile,
)
from brained_search.models import (
    MAX_LANGUAGES,
    MAX_TERMS_PER_SET,
    LLMFallback,
    SearchOptions,
    limit_languages,
    rejection_reasons,
)
from brained_search.planner import ResearchPlan, plan_research
from brained_search.providers.searxng import STANDARD_CATEGORIES
from ktem import optimizer_kit
from ktem.app import BasePage
from ktem.brained_search_bridge import (
    apply_saved_profiles,
    default_profile_tool,
    save_profile_settings,
)
from ktem.llms.manager import llms
from ktem.pages.search_api_settings import SEARCH_API_KEY_NAMES
from ktem.saves import (
    MASK,
    SaveError,
    SaveExistsError,
    auto_download_js,
    list_items,
    load_item,
    mask_secrets,
    read_save,
    resolve_save_path,
    save_item,
    write_save,
)
from ktem.sel_llm_presets import (
    get_preset,
    load_presets,
    preset_choices,
    presets_path,
    settings_of,
)
from ktem.utils import plugins as plugins_api
from ktem.utils.plugin_results import external_results_html, plugin_results_html
from ktem.utils.provider_env import provider_catalog
from ktem.utils.status import StatusMarkdown
from theflow.settings import settings as flowsettings

logger = logging.getLogger(__name__)

# Sous-répertoire des exports, créé sous ``GRADIO_TEMP_DIR``.
EXPORTS_DIRNAME = "brained_search"


def exports_directory() -> str:
    """Répertoire des exports Markdown/JSON de l'onglet.

    Gradio ne sert que ``GRADIO_TEMP_DIR`` (et les assets) : un
    ``tempfile.mkdtemp()`` produisait un lien de téléchargement mort. Le
    répertoire temporaire du système ne sert de repli que si l'application n'a
    pas posé ``GRADIO_TEMP_DIR`` (page construite seule, tests).
    """
    root = os.environ.get("GRADIO_TEMP_DIR") or tempfile.gettempdir()
    return os.path.join(root, EXPORTS_DIRNAME)


def purge_exports() -> None:
    """Supprime les exports de l'exécution précédente (appelé au lancement)."""
    shutil.rmtree(exports_directory(), ignore_errors=True)


FRESHNESS_CHOICES = [
    ("Any date", ""),
    ("Last 24 hours", "day"),
    ("Last 7 days", "week"),
    ("Last 30 days", "month"),
    ("Last 12 months", "year"),
]

LANG_CHOICES = [
    ("French", "fr"),
    ("English", "en"),
    ("German", "de"),
    ("Spanish", "es"),
    ("Italian", "it"),
    ("Portuguese", "pt"),
    ("Dutch", "nl"),
    ("Arabic", "ar"),
    ("Chinese", "zh"),
    ("Japanese", "ja"),
    ("Russian", "ru"),
]

OUTPUT_CHOICES = [
    ("Synthesis citing sources (not for fast_search)", "synthesis"),
    ("Extracts copied verbatim", "extracts"),
]

# Les trois profils portent le nom et les valeurs des trois outils de recherche
# (voir ``brained_search.config.PROFILES`` / ``PROFILE_TOOLS``).
PROFILE_CHOICES = [
    ("fast_search", "fast_search"),
    ("brained_search", "brained_search"),
    ("deep_brained_search", "deep_brained_search"),
]

# Composants du formulaire couverts par le fichier de réglages (« Save to
# file » / « Load from file »), dans l'ordre des entrées du bouton « Run »
# (moins l'identifiant utilisateur) : le tuple sert à la fois d'étiquettes
# et de liste de composants.
SAVE_FIELD_COMPONENTS = (
    "brief",
    "keyword_sets",
    "auto_plan",
    "sources",
    "profile",
    "collections",
    "llm1",
    "llm2",
    "llm2_preset",
    "llm1_fb1_provider",
    "llm1_fb1_model",
    "llm1_fb2_provider",
    "llm1_fb2_model",
    "llm2_fb1_provider",
    "llm2_fb1_model",
    "llm2_fb2_provider",
    "llm2_fb2_model",
    "max_urls",
    "max_passages",
    "max_tokens",
    "freshness",
    "lang",
    "deadline",
    "output",
    "verify",
    "semantic",
    "strict",
    "robots",
    "use_llm2",
    "results_per_query",
    "query_variants",
    "rag_top_k",
    "second_pass",
    "max_urls_per_domain",
    "max_passages_per_url",
    "page_timeout",
    "max_page_bytes",
    "use_jina",
    "jina_api_key",
    "ignore_cache",
    "engines",
    "categories",
    "safesearch",
    "langsearch_enabled",
    "langsearch_api_key",
    "langsearch_count",
    "langsearch_freshness",
    "langsearch_text",
    "langsearch_text_chars",
    "langsearch_timeout",
    "anysearch_enabled",
    "anysearch_api_key",
    "parallel_enabled",
    "quota_mode",
    "authority_mode",
    "authority_country",
    "decodo_enabled",
    "decodo_api_key",
    "decodo_timeout",
    "keenable_enabled",
    "keenable_api_key",
    "keenable_timeout",
    "brightdata_enabled",
    "brightdata_api_key",
    "brightdata_zone",
    "brightdata_timeout",
    "reefapi_enabled",
    "reefapi_api_key",
    "reefapi_engine",
    "reefapi_timeout",
    "llm1_timeout",
    "llm2_timeout",
    "use_reranker",
    "reranker",
    # Réglages des plugins de pipeline : la racine et l'allowlist sont des
    # champs fixes ; les paramètres de chaque plugin sont lus à part
    # (``plugin_setting_fields``) car leur nombre dépend de la racine.
    "plugins_root",
    "plugins_allowlist",
    "plugins_page_url",
)

#: Sous-dossier de ``saves/`` qui porte les presets nommés de cet onglet.
PRESETS_KIND = "unified_search"

#: Champs pré-remplis par le profil sélectionné, dans l'ordre des sorties de
#: ``BrainedSearchPage._profile_limits`` (voir ``config.PROFILES``).
PROFILE_LIMIT_FIELDS = (
    "max_urls",
    "max_passages",
    "max_tokens",
    "deadline",
    "results_per_query",
    "query_variants",
    "rag_top_k",
    "second_pass",
    "max_passages_per_url",
    "output",
)

#: Champs de clé d'API : « Reload defaults » les laisse tels quels (un
#: secret n'a pas de défaut, et vider le champ retirerait une clé saisie).
SECRET_FIELDS = tuple(
    name for name in SAVE_FIELD_COMPONENTS if name.endswith("_api_key")
)

#: Champs que « Reload defaults » ne touche pas : les secrets ci-dessus et
#: le profil sélectionné, qui commande justement les limites rechargées.
KEPT_FIELDS = SECRET_FIELDS + ("profile",)


def _split_expressions(line: str) -> list[str]:
    """Découpe sur les virgules, en respectant les expressions entre guillemets.

    « RAG hybride, RRF » donne deux termes (« RAG hybride » reste une
    expression) ; ``"RAG hybride", RRF`` aussi.
    """
    terms: list[str] = []
    buf = ""
    quoted = False
    for char in line:
        if char == '"':
            quoted = not quoted
            continue
        if char == "," and not quoted:
            term = buf.strip()
            if term:
                terms.append(term)
            buf = ""
            continue
        buf += char
    term = buf.strip()
    if term:
        terms.append(term)
    return terms


def parse_keyword_sets(raw: str) -> tuple[list[list[str]], list[str]]:
    """Parse le champ mots-clés : un ensemble par ligne.

    Retourne (ensembles, avertissements). Une expression de plusieurs mots
    reste un seul terme (elle sera citée pour SearXNG) : « RAG hybride » ne
    devient plus deux mots séparés, et ne fait donc plus déborder la limite de
    termes par ensemble.
    """
    sets: list[list[str]] = []
    warnings: list[str] = []
    for index, line in enumerate((raw or "").splitlines(), start=1):
        if not line.strip():
            continue
        terms = _split_expressions(line)
        if len(terms) > MAX_TERMS_PER_SET:
            warnings.append(
                f"Line {index}: {len(terms)} terms, only the first "
                f"{MAX_TERMS_PER_SET} are kept."
            )
            terms = terms[:MAX_TERMS_PER_SET]
        if terms:
            sets.append(terms)
    return sets, warnings


def limit_profile_keyword_sets(
    keyword_sets: list[list[str]], profile: str
) -> tuple[list[list[str]], str | None]:
    """Ramène les ensembles de mots-clés au plafond du profil.

    Les trois outils acceptent 2 (``fast_search``), 3 (``brained_search``) ou 5
    (``deep_brained_search``) ensembles : les lignes en trop sont ignorées —
    pas la requête entière — et l'avertissement dit combien. Comme pour les
    langues, la sélection peut être remplie par le plan sel_LLM : le plafond
    s'applique donc aussi à ce qu'il écrit.
    """
    max_sets = profile_max_keyword_sets(profile)
    if len(keyword_sets) <= max_sets:
        return keyword_sets, None
    return keyword_sets[:max_sets], (
        f"{profile} accepts {max_sets} keyword sets at most: the "
        f"{len(keyword_sets) - max_sets} extra one(s) are ignored."
    )


def _llm1_choices() -> list[tuple[str, str]]:
    """Choix de sum_LLM : tout le pool ktem, sans pseudo-choix « défaut ».

    Chaque modèle du pool est proposé : ceux que ``flowsettings.KH_LLM1_CHOICES``
    (paires « (étiquette, nom) ») nomment gardent leur étiquette de fournisseur,
    les autres — dont ceux ajoutés dans les réglages des fournisseurs —
    s'affichent sous leur nom. Trié par nom.
    """
    curated = {
        name: label
        for label, name in getattr(flowsettings, "KH_LLM1_CHOICES", []) or []
    }
    try:
        names = sorted(llms.info().keys())
    except Exception as e:
        logger.warning("pool LLM indisponible pour le dropdown sum_LLM: %s", e)
        return []
    return [(curated.get(name, name), name) for name in names]


def _llm1_value(choices: list[tuple[str, str]]) -> str:
    """sum_LLM sélectionné au départ : son modèle par défaut, sous son nom."""
    names = [name for _label, name in choices]
    default_name = getattr(flowsettings, "KH_LLM1_DEFAULT", "")
    if default_name in names:
        return default_name
    try:
        pool_default = llms.get_default_name()
    except Exception:
        pool_default = ""
    return pool_default if pool_default in names else (names[0] if names else "")


def _llm2_choices() -> list[tuple[str, str]]:
    """Choix de sel_LLM : le pool ktem, sans pseudo-choix « défaut »."""
    try:
        names = sorted(llms.info().keys())
    except Exception as e:
        logger.warning("pool LLM indisponible pour le dropdown sel_LLM: %s", e)
        return []
    return [(name, name) for name in names]


def _llm2_value(choices: list[tuple[str, str]]) -> str:
    """sel_LLM sélectionné au départ : son modèle par défaut, sous son nom."""
    names = [name for _label, name in choices]
    default_name = getattr(flowsettings, "KH_LLM2_DEFAULT", "")
    if default_name in names:
        return default_name
    return names[0] if names else ""


def _fallback_provider_choices() -> list[tuple[str, str]]:
    """Fournisseurs de repli : tout le catalogue OpenAI-compatible (Ollama inclus).

    Même style défensif que ``_llm1_choices`` : un catalogue illisible rend une
    liste vide plutôt qu'une page qui ne se construit pas. Le libellé porte
    « — no key » quand la variable de clé n'est pas posée, pour qu'un repli
    choisi ne surprenne pas au premier appel. OpenRouter reste en tête (c'est le
    défaut de la chaîne).
    """
    try:
        entries = provider_catalog()
    except Exception as e:  # noqa: BLE001 - l'écran doit rester utilisable
        logger.warning("catalogue des fournisseurs indisponible : %s", e)
        return []
    choices: list[tuple[str, str]] = []
    for provider_id, entry in entries.items():
        if str(entry.get("api") or "") != "openai":
            continue
        label = str(entry.get("label") or provider_id)
        if not entry.get("configured"):
            label = f"{label} — no key"
        choices.append((label, provider_id))
    choices.sort(key=lambda item: (item[1] != "openrouter", item[0].lower()))
    return choices


def _provider_model_choices(provider_id: str) -> list[str]:
    """Modèles connus d'un fournisseur du catalogue (``[]`` si inconnu)."""
    try:
        entries = provider_catalog()
    except Exception as e:  # noqa: BLE001 - l'écran doit rester utilisable
        logger.warning("catalogue des fournisseurs indisponible : %s", e)
        return []
    entry = entries.get((provider_id or "").strip().lower()) or {}
    models = [
        str(model.get("id") or "").strip()
        for model in entry.get("models") or []
        if isinstance(model, Mapping)
    ]
    return [model for model in models if model]


def _provider_models_update(provider_id: str):
    """Mise à jour du menu des modèles quand le fournisseur de repli change."""
    return gr.update(choices=_provider_model_choices(provider_id))


def _fallback_defaults(chain) -> list[str]:
    """Modèles de repli 1 et 2 pré-remplis depuis la chaîne OpenRouter du rôle."""
    replis = list(chain or [])[1:3]
    return (replis + ["", ""])[:2]


def _fallback_specs(*pairs) -> list[LLMFallback]:
    """Couples (fournisseur, modèle) renseignés -> replis de la requête."""
    specs: list[LLMFallback] = []
    for provider, model in pairs:
        model = (model or "").strip()
        if model:
            specs.append(LLMFallback(provider=(provider or "").strip(), model=model))
    return specs


def _reranker_choices() -> list[tuple[str, str]]:
    """Choix du reranker ktem : « Par défaut » puis les rerankers disponibles."""
    choices = [("Default reranker", "")]
    try:
        from ktem.rerankings.manager import reranking_models_manager

        choices += [
            (name, name) for name in sorted(reranking_models_manager.info().keys())
        ]
    except Exception as e:
        logger.warning("rerankers indisponibles pour le dropdown: %s", e)
    return choices


def _anysearch_caption() -> str:
    """Texte de l'accordéon AnySearch : **quel domaine** sert quelle catégorie.

    La table est lue dans ``brained_search.categories`` et non recopiée : une
    catégorie dont le domaine change, ou un domaine renommé, se voit
    immédiatement dans l'interface.
    """
    from brained_search.categories import (
        ANYSEARCH_CATEGORY_PARAMS,
        ANYSEARCH_CATEGORY_TAGS,
        ANYSEARCH_DOMAINS,
    )

    rows = []
    for category, tag in ANYSEARCH_CATEGORY_TAGS.items():
        domain = tag.split(".")[0] if tag else "general"
        params = ANYSEARCH_CATEGORY_PARAMS.get(category, {})
        # une valeur vide = les mots-clés de l'ensemble, une valeur littérale
        # est envoyée telle quelle
        filled = "".join(
            f" + `{name}`={value or 'keywords'}" for name, value in params.items()
        )
        rows.append(
            f"`{category}` → {ANYSEARCH_DOMAINS.get(domain, domain)}"
            + (f" (`{tag}`)" if tag else " (no tag: general index)")
            + filled
        )
    return (
        "**AnySearch** (`https://api.anysearch.com/v1/search`) holds **17 "
        "vertical domains** (43 capabilities). The API has no `domain` field "
        "when searching: a domain is requested by a `tag` "
        "(`domain.sub_domain`), and the domain follows **the category of each "
        "keyword set**. The free quota — 1 000 searches a day — is treated as "
        "**unlimited**, as with LangSearch: every keyword set asks it, and it "
        "takes no rainy-day slot.\n\n"
        + " · ".join(rows)
        + "\n\n"
        + "A domain whose capabilities require an identifier is mapped only "
        "when its keywords (or a fixed value) can fill it: "
        "`cybersecurity.threat_intel` gets the group's keywords as `target`, "
        "`finance.news` a fixed `type=general`. A refused or silent tag is "
        "replayed once on the general index, so a category never loses "
        "results. Override one category with "
        "`BRAINED_ANYSEARCH_<CATEGORY>_TAG=domain.sub_domain`."
    )


def _rejected_rows(rejected) -> list[list[str]]:
    """Rejets **regroupés par raison** : une ligne par raison, pas par URL.

    Une recherche qui écartait dix-huit URL sur le même quota de domaine
    produisait dix-huit lignes identiques, illisibles ; le regroupement dit la
    même chose en une ligne, avec le compte et trois exemples. C'est aussi ce
    que lit le journal (``rejected_reasons``). Fonction de module, pour que les
    pages factices des tests n'aient pas à porter la méthode.
    """
    grouped: dict[str, list[str]] = {}
    for item in rejected or []:
        reason = " ".join(str(item.get("reason") or "").split()) or "no reason"
        grouped.setdefault(reason, []).append(str(item.get("url") or ""))
    rows: list[list[str]] = []
    for reason, urls in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        examples = ", ".join(urls[:3])
        if len(urls) > 3:
            examples += f" … (+{len(urls) - 3})"
        rows.append([reason, str(len(urls)), examples])
    return rows


class BrainedSearchPage(BasePage):
    """Onglet de recherche unifiée RAG + Web."""

    def __init__(self, app):
        super().__init__(app)
        self.on_building_ui()

    def _on_app_created(self):
        """Purge les exports de l'exécution précédente, une fois au lancement."""
        purge_exports()

    def on_building_ui(self):
        # Réglages de profils enregistrés dans la GUI (Resources → Outils
        # MCP) : appliqués avant la construction pour que les verrous et le
        # préremplissage du profil par défaut reflètent les valeurs sauvegardées.
        apply_saved_profiles()
        gr.Markdown(
            "# Web & RAG search\n" "Many search engines and your documents.",
            elem_id="search-hero",
        )
        # Une ligne : la description longue des fournisseurs est passée dans
        # les blocs repliés (« Engines, providers & quota »), pour que la
        # barre de recherche reste seule en vue (GUI.md §8).
        gr.Markdown(
            "Your documents **and** the web, with every claim tied to a source.",
            elem_id="search-hero-sub",
        )
        with gr.Row(elem_classes=["search-results-row"]):
            with gr.Column(scale=2, elem_id="search-settings-col"):
                self.brief = gr.Textbox(
                    label="Brief (required)",
                    placeholder=(
                        "What are you looking for, and to what end? Criteria: "
                        "recency, reliability, level of detail, preferred "
                        "sources, exclusions..."
                    ),
                    lines=3,
                    elem_id="search-brief",
                )
                self.sources = gr.CheckboxGroup(
                    label="Sources (Documents + Web)",
                    choices=[
                        ("Internal documents (RAG)", "rag"),
                        ("web (search engines)", "web"),
                    ],
                    value=["rag", "web"],
                    elem_id="search-sources",
                )
                self.profile = gr.Radio(
                    label="Search tool (pre-fills the settings below)",
                    choices=PROFILE_CHOICES,
                    value=default_profile_tool(),
                )
                # le seul bouton visible avec le champ de requête : pleine
                # largeur, sous les pastilles de sources et le profil
                self.run_btn = gr.Button(
                    "Run search", variant="primary", elem_id="search-run-btn"
                )
                self.status = StatusMarkdown("")
                with gr.Accordion("Search plan — queries and documents", open=False):
                    self.keyword_sets = gr.Textbox(
                        label="Keyword sets (one per line, comma-separated terms)",
                        placeholder=(
                            "kotaemon, hybrid RAG\nRRF, rank fusion\n"
                            '"hybrid search", BM25'
                        ),
                        lines=4,
                        info=(
                            "Commas separate the terms of one query; a multi-word "
                            "expression stays a single term (automatically quoted "
                            "for SearXNG). Leave empty to have sel_LLM write the "
                            "queries from the brief (auto plan below)."
                        ),
                    )
                    with gr.Row():
                        self.auto_plan = gr.Checkbox(
                            value=True,
                            label="Plan the search from the brief (sel_LLM)",
                            scale=3,
                            info=(
                                "sel_LLM derives 2 to 4 queries, the search languages, "
                                "the recency and the SearXNG category from the "
                                "brief. Only empty fields are filled: a value you "
                                "set always wins. One extra sel_LLM call, with its own "
                                "budget (BRAINED_PLAN_TIMEOUT_S, 45 s). Not used by "
                                "the MCP endpoint."
                            ),
                        )
                        self.plan_btn = gr.Button(
                            "Preview the plan",
                            size="sm",
                            scale=1,
                        )
                    with gr.Row():
                        self.collections = gr.CheckboxGroup(
                            label="Document collections (empty = all)",
                            choices=self._collection_choices(),
                            value=[],
                        )
                        self.refresh_collections = gr.Button(
                            "Refresh collections", size="sm", scale=0
                        )
                with gr.Accordion("Models (LLM)", open=False):
                    with gr.Row():
                        llm1_choices = _llm1_choices()
                        self.llm1 = gr.Dropdown(
                            label="sum_LLM (synthesis)",
                            choices=llm1_choices,
                            value=_llm1_value(llm1_choices),
                            info=(
                                "Model that writes the final answer: every model of "
                                "the pool, the default one preselected under its name."
                            ),
                        )
                        llm2_choices = _llm2_choices()
                        self.llm2 = gr.Dropdown(
                            label="sel_LLM (URL preselection)",
                            choices=llm2_choices,
                            value=_llm2_value(llm2_choices),
                            info=(
                                "Small, cheap model that picks the URLs to scrape; "
                                "automatic OpenRouter fallbacks."
                            ),
                        )
                    # Preset de sel_LLM : le menu ne choisit qu'un nom, tout le
                    # reste (taille, prompt, raisonnement, tokens) se règle dans
                    # le fichier — un preset décrit le modèle, pas la recherche.
                    presets, preset_default, preset_problems = load_presets()
                    self.sel_llm_presets = presets
                    self.sel_llm_preset_default = preset_default
                    self.llm2_preset = gr.Dropdown(
                        label="sel_LLM preset",
                        choices=preset_choices(
                            self.sel_llm_presets, self.sel_llm_preset_default
                        ),
                        value=self.sel_llm_preset_default,
                        info=(
                            "Size (little / medium: candidates it ranks and "
                            "general-plan caps), system prompt, reasoning level and "
                            f"max input/output tokens come from `{presets_path()}` "
                            "— edit that file, not this menu."
                        ),
                    )
                    self.llm2_preset_summary = gr.Markdown(
                        self._preset_summary(
                            self.sel_llm_preset_default, preset_problems
                        )
                    )
                    self.btn_preset_reload = gr.Button("Reload presets", size="sm")
                    with gr.Accordion(
                        "LLM fallbacks (used when the chosen model fails)",
                        open=False,
                    ):
                        gr.Markdown(
                            "Each fallback is a provider + exact model name pair, "
                            "tried in order after the chosen sum_LLM/sel_LLM. "
                            "Empty name = no fallback at that rank."
                        )
                        llm1_defaults = _fallback_defaults(
                            getattr(flowsettings, "KH_LLM1_OPENROUTER_CHAIN", [])
                        )
                        llm2_defaults = _fallback_defaults(
                            getattr(flowsettings, "KH_LLM2_OPENROUTER_CHAIN", [])
                        )
                        # Fournisseurs de repli : tout le catalogue
                        # OpenAI-compatible (voir ``_fallback_provider_choices``),
                        # et modèles proposés par le fournisseur choisi — le
                        # champ reste libre (``allow_custom_value``) pour un
                        # modèle absent du catalogue.
                        fallback_providers = _fallback_provider_choices()
                        fallback_models = _provider_model_choices("openrouter")
                        with gr.Row():
                            self.llm1_fb1_provider = gr.Dropdown(
                                label="sum_LLM — fallback 1: provider",
                                choices=fallback_providers,
                                value="openrouter",
                            )
                            self.llm1_fb1_model = gr.Dropdown(
                                label="sum_LLM — fallback 1: model",
                                choices=fallback_models,
                                value=llm1_defaults[0],
                                allow_custom_value=True,
                            )
                        with gr.Row():
                            self.llm1_fb2_provider = gr.Dropdown(
                                label="sum_LLM — fallback 2: provider",
                                choices=fallback_providers,
                                value="openrouter",
                            )
                            self.llm1_fb2_model = gr.Dropdown(
                                label="sum_LLM — fallback 2: model",
                                choices=fallback_models,
                                value=llm1_defaults[1],
                                allow_custom_value=True,
                            )
                        with gr.Row():
                            self.llm2_fb1_provider = gr.Dropdown(
                                label="sel_LLM — fallback 1: provider",
                                choices=fallback_providers,
                                value="openrouter",
                            )
                            self.llm2_fb1_model = gr.Dropdown(
                                label="sel_LLM — fallback 1: model",
                                choices=fallback_models,
                                value=llm2_defaults[0],
                                allow_custom_value=True,
                            )
                        with gr.Row():
                            self.llm2_fb2_provider = gr.Dropdown(
                                label="sel_LLM — fallback 2: provider",
                                choices=fallback_providers,
                                value="openrouter",
                            )
                            self.llm2_fb2_model = gr.Dropdown(
                                label="sel_LLM — fallback 2: model",
                                choices=fallback_models,
                                value=llm2_defaults[1],
                                allow_custom_value=True,
                            )
                with gr.Accordion("Limits, budget & web scraping", open=False):
                    gr.Markdown("### Limits & budget")
                    self.max_urls = gr.Slider(
                        1,
                        50,
                        value=8,
                        step=1,
                        label="Max scraped URLs (1 to 50)",
                    )
                    self.max_passages = gr.Slider(
                        5,
                        200,
                        value=40,
                        step=5,
                        label="Max passages sent to sum_LLM",
                    )
                    self.max_tokens = gr.Slider(
                        1000,
                        200000,
                        value=60000,
                        step=1000,
                        label="Approximate token budget for sum_LLM",
                    )
                    # pas de 1 s : les deadlines par défaut des profils (87 s
                    # pour ``brained_search``, 159 s pour
                    # ``deep_brained_search``) tombent sur la grille du
                    # curseur, qui les affiche telles quelles.
                    self.deadline = gr.Slider(
                        10, 300, value=87, step=1, label="Overall deadline (s)"
                    )
                    with gr.Row():
                        self.results_per_query = gr.Slider(
                            5,
                            100,
                            value=20,
                            step=5,
                            label="Results requested per query",
                        )
                        self.query_variants = gr.Slider(
                            0,
                            5,
                            value=0,
                            step=1,
                            interactive=False,
                            label="Query variants (sel_LLM)",
                            info=(
                                "Locked by the tool: only "
                                "deep_brained_search generates variants."
                            ),
                        )
                    with gr.Row():
                        self.rag_top_k = gr.Slider(
                            5,
                            100,
                            value=15,
                            step=5,
                            label="Passages retrieved per RAG query",
                        )
                        self.second_pass = gr.Checkbox(
                            value=False,
                            label=(
                                "Second web pass decided by sum_LLM "
                                "(deep_brained_search)"
                            ),
                            info=(
                                "sum_LLM judges whether the retained passages "
                                "cover the brief and, if not, writes the "
                                "follow-up keyword sets itself. Light use keeps "
                                "up to 4 sets and may call the quota APIs; "
                                "frequent use keeps 2 and searches without them."
                            ),
                        )
                    gr.Markdown("### Web sources & scraping")
                    self.freshness = gr.Dropdown(
                        label="Recency",
                        choices=FRESHNESS_CHOICES,
                        value="",
                        info="“Any date” lets the auto plan decide, if it "
                        "detects a recency requirement in the brief.",
                    )
                    self.lang = gr.CheckboxGroup(
                        label="Search languages",
                        choices=LANG_CHOICES,
                        value=[],
                        info=f"At most {MAX_LANGUAGES} languages: one SearXNG "
                        "request per language. Empty = the auto plan decides, "
                        "otherwise English (SearXNG default).",
                    )
                    with gr.Row():
                        self.max_urls_per_domain = gr.Slider(
                            1,
                            10,
                            value=2,
                            step=1,
                            label="Max URLs per domain",
                        )
                        self.max_passages_per_url = gr.Slider(
                            1,
                            20,
                            value=7,
                            step=1,
                            label="Max passages per URL",
                        )
                    with gr.Row():
                        self.authority_mode = gr.Radio(
                            label="Official sources (authority)",
                            choices=[
                                (
                                    "Registry — official sources recognised "
                                    "per country, lightly favoured (default)",
                                    "registry",
                                ),
                                (
                                    "Weighted — four ranking levers favour "
                                    "official sources",
                                    "weighted",
                                ),
                                ("Off — no authority weighting", "off"),
                            ],
                            value=normalize_authority_mode(
                                BrainedSearchConfig().authority_mode
                            ),
                            info="Registry: administration, health insurance, "
                            "consumer bodies and recognised reference sites "
                            "pass ahead of equally relevant pages. Weighted: "
                            "rerank, fusion weight and a reserved place make "
                            "them lead. The registry is a fixed, offline list: "
                            "an unknown domain is never called official.",
                        )
                        self.authority_country = gr.Dropdown(
                            label="Authority registry country",
                            choices=[
                                ("Auto (from the query language)", "auto"),
                                ("France", "fr"),
                                ("Belgium", "be"),
                                ("Switzerland", "ch"),
                                ("Canada", "ca"),
                                ("United Kingdom", "uk"),
                                ("United States", "us"),
                                ("Germany", "de"),
                                ("Spain", "es"),
                                ("Italy", "it"),
                                ("Portugal", "pt"),
                                ("Netherlands", "nl"),
                            ],
                            value="auto",
                            info="Auto follows the query language (fr-CA → "
                            "Canada), then each page's own domain. The "
                            "international entries (EU, UN, WHO, OECD, World "
                            "Bank) always apply.",
                        )
                    with gr.Row():
                        self.page_timeout = gr.Slider(
                            2,
                            60,
                            value=10,
                            step=1,
                            label="Timeout per page (s)",
                        )
                        self.max_page_bytes = gr.Slider(
                            10000,
                            5000000,
                            value=2000000,
                            step=100000,
                            label="Max bytes read per page",
                        )
                    with gr.Row():
                        self.robots = gr.Checkbox(
                            value=True, label="Respect robots.txt"
                        )
                        self.use_llm2 = gr.Checkbox(
                            value=True, label="sel_LLM preselection of URLs"
                        )
                        self.ignore_cache = gr.Checkbox(
                            value=False, label="Ignore caches (search + pages)"
                        )
                    with gr.Row():
                        self.use_jina = gr.Checkbox(
                            value=True,
                            label="Jina Reader fallback",
                            info="The URL is sent to a third party (Jina).",
                        )
                        gr.Markdown("Key: **Settings → Search API settings**.")
                with gr.Accordion("Engines, providers & quota", open=False):
                    gr.Markdown("### SearXNG engines")
                    self.engines = gr.Textbox(
                        label="Engines to query (comma-separated, empty = the "
                        "service's engines)",
                        value="",
                        placeholder="brave, duckduckgo, google, startpage",
                        info=(
                            "Empty, the engines configured for the service and "
                            "the per-language routing decide. Filled, any engine "
                            "loaded by the instance is accepted (arxiv, "
                            "wikipedia, stackoverflow…). Engines that do not "
                            "serve the language of a keyword set are skipped "
                            "(github and arxiv are English, gmx German, baidu "
                            "Chinese…): see routing.py."
                        ),
                    )
                    with gr.Row():
                        self.categories = gr.Dropdown(
                            label="SearXNG categories",
                            choices=list(STANDARD_CATEGORIES),
                            value=[],
                            multiselect=True,
                            allow_custom_value=True,
                            info=(
                                "Empty, the default categories of the service "
                                "decide. A category adds its engines to the "
                                "selection (SearXNG takes the union with the "
                                "engines above); “general” adds nothing. The "
                                "exact list comes from the instance. “science” "
                                "also queries the OpenAlex and Semantic Scholar "
                                "APIs (free, no quota): papers keyed on the "
                                "language and recency of each keyword set "
                                "(Semantic Scholar, English only, mostly answers "
                                "429 without a key — its SearXNG engine then "
                                "relays it)."
                            ),
                        )
                        self.safesearch = gr.Dropdown(
                            label="Adult filtering",
                            choices=[
                                ("Disabled", "0"),
                                ("Moderate", "1"),
                                ("Strict", "2"),
                            ],
                            value="0",
                        )
                    self.refresh_categories = gr.Button(
                        "Load the categories of the SearXNG instance",
                        size="sm",
                    )
                    with gr.Row():
                        self.llm1_timeout = gr.Slider(
                            10,
                            300,
                            value=60,
                            step=5,
                            label="sum_LLM timeout (s, capped by remaining time)",
                        )
                        self.llm2_timeout = gr.Slider(
                            5,
                            120,
                            value=15,
                            step=5,
                            label="sel_LLM timeout (s, capped by remaining time)",
                        )
                    gr.Markdown("### LangSearch (parallel web search)")
                    langsearch_defaults = BrainedSearchConfig()
                    gr.Markdown(
                        "**LangSearch** is a second Web search API "
                        "(`https://api.langsearch.com/v1/web-search`) queried "
                        "**in parallel with SearXNG**, not after it. Both "
                        "result sets are merged and deduplicated, then sent to "
                        "sel_LLM in a **single** URL preselection call: sel_LLM sees "
                        "the SearXNG hits and the LangSearch hits at once. "
                        "SearXNG keeps its engines, categories and languages; "
                        "LangSearch adds its own index, its own recency "
                        "filter and domain filters. A provider that fails "
                        "does not cancel the other.\n\n"
                        "**An API key is required.** Create one in the "
                        "dashboard (<https://langsearch.com/dashboard>) and "
                        "paste it below, or set `LANGSEARCH_API_KEY` in "
                        "`.env`. The key is used server-side only (never "
                        "logged). Without a key the LangSearch call is "
                        "skipped, SearXNG is queried alone and the search "
                        "still succeeds. The API has a daily token allowance "
                        "per account (reset at 00:00 UTC); a `429` is "
                        "reported as a partial error, without losing the "
                        "SearXNG results."
                    )
                    self.langsearch_enabled = gr.Checkbox(
                        value=bool(langsearch_defaults.langsearch_enabled),
                        label="Query LangSearch in parallel with SearXNG",
                        info="Uncheck to fall back to SearXNG alone.",
                    )
                    gr.Markdown("Key: **Settings → Search API settings**.")
                    with gr.Row():
                        self.langsearch_count = gr.Slider(
                            1,
                            50,
                            value=int(langsearch_defaults.langsearch_count or 10),
                            step=1,
                            label="Results requested per LangSearch query",
                            info="API `count`, 1–50 (above 50 the API answers "
                            "400). These results are added to those of SearXNG.",
                        )
                        self.langsearch_freshness = gr.Dropdown(
                            label="LangSearch recency",
                            choices=[
                                ("Follow recency above", ""),
                                ("No limit", "noLimit"),
                                ("Last 24 hours", "oneDay"),
                                ("Last 7 days", "oneWeek"),
                                ("Last 30 days", "oneMonth"),
                                ("Last 12 months", "oneYear"),
                            ],
                            value=langsearch_defaults.langsearch_freshness or "",
                            info="API `freshness`. “Follow recency above” "
                            "reuses the Recency filter of this tab.",
                        )
                    with gr.Row():
                        self.langsearch_text = gr.Checkbox(
                            value=bool(langsearch_defaults.langsearch_text_max_chars),
                            label="Full page text instead of snippets",
                            info="API `contents.text`: costs more tokens and "
                            "gets truncated before sel_LLM (the page is scraped "
                            "anyway).",
                        )
                        self.langsearch_text_chars = gr.Slider(
                            500,
                            20000,
                            value=int(
                                langsearch_defaults.langsearch_text_max_chars or 5000
                            ),
                            step=500,
                            label="Max characters of text per result",
                            info="API `contents.text.maxCharacters`.",
                        )
                        self.langsearch_timeout = gr.Slider(
                            2,
                            60,
                            value=int(langsearch_defaults.langsearch_timeout_s),
                            step=1,
                            label="LangSearch timeout (s)",
                            info="Runs in parallel: it does not extend the "
                            "search unless it is slower than SearXNG.",
                        )
                    gr.Markdown("### AnySearch (vertical domains)")
                    anysearch_defaults = BrainedSearchConfig()
                    gr.Markdown(_anysearch_caption())
                    self.anysearch_enabled = gr.Checkbox(
                        value=bool(anysearch_defaults.anysearch_enabled),
                        label="Query AnySearch for every keyword set",
                        info="Free quota (1 000 searches a day) treated as "
                        "unlimited, like LangSearch: no arbitrage, one more "
                        "index in parallel.",
                    )
                    gr.Markdown("Key: **Settings → Search API settings**.")
                    gr.Markdown("### Parallel (no key, no quota)")
                    parallel_defaults = BrainedSearchConfig()
                    gr.Markdown(
                        "**Parallel** (`https://mcp.parallel.ai/mcp`) is a "
                        "third Web index, like LangSearch and AnySearch: "
                        "**no sign-up, no key, no quota**, so nothing to "
                        "arbitrate and nothing to configure — only this "
                        "switch. One MCP `web_search` call per search (the "
                        "brief and every keyword set together, cached).\n\n"
                        "Its **extracts** go where they always went:\n"
                        "- with a synthesis (`balanced`, `extended`): straight "
                        "into sum_LLM's passages — **never** preselected by "
                        "sel_LLM, never scraped (the page is already read);\n"
                        "- without one (`fast`, extract output): into a "
                        "separate block below the answer, outside the passage "
                        "cap and out of `answer`.\n\n"
                        "No language, recency or domain filter: `web_search` "
                        "takes none — those stay with SearXNG and LangSearch. "
                        "A refused call (429), a timeout or a malformed "
                        "answer leaves a partial error in the trace: the "
                        "search continues with its other sources."
                    )
                    self.parallel_enabled = gr.Checkbox(
                        value=bool(parallel_defaults.parallel_enabled),
                        label="Query Parallel for this search",
                        info="No key, no quota: one MCP call per search. "
                        "Uncheck to leave Parallel out of the search.",
                    )
                    gr.Markdown("### How much do you search? (providers with a quota)")
                    self.quota_mode = gr.Radio(
                        label="How much do you search? (providers with a quota)",
                        choices=[
                            (
                                "Light use — a few searches a month: ask them every time",
                                "light",
                            ),
                            (
                                "Frequent use — many searches: only when they matter",
                                "frequent",
                            ),
                        ],
                        value=normalize_quota_mode(BrainedSearchConfig().quota_mode),
                        info="Light: every keyword set asks them. Frequent: only "
                        "vertical views, localised searches, and searches where "
                        "SearXNG returns fewer than 5 URLs — at most one call per "
                        "search.",
                    )
                    gr.Markdown("### Decodo search API (quota)")
                    decodo_defaults = BrainedSearchConfig()
                    gr.Markdown(
                        "**Decodo** returns the Google SERP for the "
                        "**first** keyword set — US results in English by "
                        "default (`gl=US`, `locale=en`), following the "
                        "keyword set's language otherwise (`fr` → Google "
                        "France in French, `fr-CA` → Google Canada) — where "
                        "SearXNG aggregates many engines. **ReefAPI** sits on "
                        "the **same slot** and relays a failed Decodo call. "
                        "LangSearch has no quota: it serves the second keyword "
                        "set and the following ones, so no two providers spend "
                        "their quota on the same query.\\n\\n"
                        "**Every successful call is billed** (no local "
                        "counter). The setting above decides how often: every "
                        "keyword set in light use, only the relevant searches "
                        "in frequent use."
                    )
                    self.decodo_enabled = gr.Checkbox(
                        value=bool(decodo_defaults.decodo_enabled),
                        label="Query Decodo for the first keyword set",
                        info="Uncheck to keep the first set on SearXNG (and "
                        "ReefAPI) only.",
                    )
                    with gr.Row():
                        gr.Markdown("Key: **Settings → Search API settings**.")
                        self.decodo_timeout = gr.Slider(
                            2,
                            60,
                            value=int(decodo_defaults.decodo_timeout_s),
                            step=1,
                            label="Decodo timeout (s)",
                            info="A standard SERP is served in seconds.",
                        )
                    gr.Markdown("### Keenable search API (quota, free without a key)")
                    keenable_defaults = BrainedSearchConfig()
                    gr.Markdown(
                        "**Keenable** is a semantic Web index on the **same "
                        "quota slot** as Decodo: it serves the first keyword "
                        "set (or every set, in light use) and relays a failed "
                        "Decodo or ReefAPI call. It is the only provider of "
                        "that slot that works **with nothing configured**: "
                        "without a key the call is free and limited per IP "
                        "address, with a key each successful call is billed in "
                        "credits.\\\\n\\\\n"
                        "The index has no country and no language: the query "
                        "goes as written, and freshness becomes a publication "
                        "date (`published_after`). `site:` / `-site:` carry the "
                        "domain filters."
                    )
                    self.keenable_enabled = gr.Checkbox(
                        value=bool(keenable_defaults.keenable_enabled),
                        label="Query Keenable on the quota slot",
                        info="Uncheck to leave the slot to Decodo and " "ReefAPI only.",
                    )
                    with gr.Row():
                        gr.Markdown("Key: **Settings → Search API settings**.")
                        self.keenable_timeout = gr.Slider(
                            2,
                            60,
                            value=int(keenable_defaults.keenable_timeout_s),
                            step=1,
                            label="Keenable timeout (s)",
                            info="Realtime mode answers in seconds.",
                        )
                    gr.Markdown("### Bright Data SERP API (quota) — Baidu")
                    serp_defaults = BrainedSearchConfig()
                    gr.Markdown(
                        "**Bright Data** serves the **Chinese** keyword set of "
                        "an IT, academic, AI, astronomy, chemistry, coding, "
                        "physics, mathematics or science search: it scrapes "
                        "**Baidu** (raw HTML, parsed locally), which is the "
                        "only way to reach Chinese-language documentation. "
                        "That set has its own slot — it never goes to Decodo, "
                        "ReefAPI or LangSearch.\\n\\n"
                        "Results are filtered hard: 开发者搜索 "
                        "(kaifa.baidu.com), CSDN, Zhihu, Juejin, 百家号, Baidu's "
                        "recommendation and trends panels, book118 and 51cto "
                        "are excluded in the query and again after parsing "
                        "(`BRAINED_BAIDU_BLOCK_DOMAINS`, uBlacklist files).\\n\\n"
                        "**Every call draws on the account's monthly quota** "
                        "(5 000 searches on the free plan). No counter is kept "
                        "here: the setting above is the whole policy."
                    )
                    self.brightdata_enabled = gr.Checkbox(
                        value=bool(serp_defaults.brightdata_enabled),
                        label="Query Baidu through Bright Data for the "
                        "Chinese keyword set",
                        info="Uncheck to spend nothing on the Chinese set.",
                    )
                    with gr.Row():
                        gr.Markdown("Key: **Settings → Search API settings**.")
                        self.brightdata_zone = gr.Textbox(
                            label="Bright Data SERP zone",
                            value="",
                            info="Zone opened in the Bright Data console "
                            "(empty = BRAINED_BRIGHTDATA_ZONE).",
                        )
                        self.brightdata_timeout = gr.Slider(
                            2,
                            60,
                            value=int(serp_defaults.brightdata_timeout_s),
                            step=1,
                            label="Baidu page timeout (s)",
                            info="A Baidu result page weighs ~850 KB: 4–5 s, "
                            "more when cold.",
                        )
                    gr.Markdown("### ReefAPI search API (quota)")
                    reef_defaults = BrainedSearchConfig()
                    gr.Markdown(
                        "**ReefAPI** returns the SERP of **one** engine — Bing "
                        "by default (1 credit per search), or Brave (2 credits) "
                        "— and sits on the **same slot** as Decodo: Decodo is "
                        "asked first when it has a key, ReefAPI relays it when "
                        "that call fails. No two providers spend their quota on "
                        "the same query.\\n\\n"
                        "**Every call draws on the account's quota** (no local "
                        "counter). The setting above decides how often: every "
                        "keyword set in light use, only the relevant searches "
                        "in frequent use."
                    )
                    self.reefapi_enabled = gr.Checkbox(
                        value=bool(reef_defaults.reefapi_enabled),
                        label="Relay a failed Decodo call with ReefAPI",
                        info="Uncheck to disable the ReefAPI call.",
                    )
                    with gr.Row():
                        gr.Markdown("Key: **Settings → Search API settings**.")
                        self.reefapi_engine = gr.Dropdown(
                            label="ReefAPI engine",
                            choices=["bing", "brave"],
                            value=(reef_defaults.reefapi_engine or "bing"),
                            info="bing = 1 credit per search, brave = 2.",
                        )
                        self.reefapi_timeout = gr.Slider(
                            2,
                            60,
                            value=int(reef_defaults.reefapi_timeout_s),
                            step=1,
                            label="ReefAPI timeout (s)",
                            info="A standard SERP is served in seconds.",
                        )
                with gr.Accordion("Plugins & direct query", open=False):
                    # Réglages des plugins de pipeline : allowlist, racine et
                    # surcharges par plugin. La section est construite à partir des
                    # manifestes (aucun code de plugin n'est importé pour
                    # l'afficher) ; un plugin créé ensuite apparaît après
                    # reconstruction de la page (ou se règle dans Resources).
                    gr.Markdown("### Pipeline plugins")
                    gr.Markdown(
                        "Pipeline plugins declared in the plugin folder. The allowlist is **ordered**: plugins run in this order, and only those listed (empty = the `BRAINED_PIPELINE_PLUGINS` environment variable). The per-plugin values below override its own settings; an empty value keeps the current one."
                    )
                    plugin_state = plugins_api.safe_dashboard_state()
                    self.plugins_root = gr.Textbox(
                        label="Plugin folder",
                        value=plugin_state["root"],
                        info=(
                            "Absolute path, or relative to the working directory (`BRAINED_PIPELINE_PLUGINS_DIR`)."
                        ),
                    )
                    self.plugins_allowlist = gr.Textbox(
                        label=("Plugin allowlist (ordered, comma-separated)"),
                        value=", ".join(plugin_state["allowlist"]),
                        placeholder="brave_news, my_plugin",
                        info=(
                            "Empty = no plugin selected. The “Enable” button in Resources → Plugins adds the plugin to this persisted list."
                        ),
                    )
                    self.plugins_page_url = gr.Textbox(
                        label=("Plugin download page URL (optional)"),
                        value=plugins_api.download_page_url(),
                        placeholder="https://exemple.org/plugins",
                        info=(
                            "Saved with these settings; “Apply” also persists it for Resources → Plugins. Only a clickable link is displayed, never the remote content."
                        ),
                    )
                    self.plugin_setting_fields: dict[str, dict] = {}
                    if not plugin_state["plugins"]:
                        gr.Markdown(
                            f"No plugin in `{plugin_state['root']}`. Create one "
                            "in Resources → Plugins; it will show up here "
                            "once the page is rebuilt."
                        )
                    for plugin in plugin_state["plugins"]:
                        plugin_name = str(plugin.get("name", ""))
                        with gr.Accordion(f"`{plugin_name}`", open=False):
                            fields: dict = {}
                            with gr.Row():
                                fields["max_results"] = gr.Number(
                                    label="max_results",
                                    value=plugin.get("max_results"),
                                    precision=0,
                                    minimum=1,
                                    maximum=50,
                                )
                                fields["timeout_s"] = gr.Number(
                                    label="timeout_s (empty = none)",
                                    value=plugin.get("timeout_s"),
                                    minimum=0,
                                )
                                fields["weight"] = gr.Number(
                                    label="weight (0 to 10)",
                                    value=plugin.get("weight"),
                                    minimum=0,
                                    maximum=10,
                                )
                            with gr.Row():
                                fields["profiles"] = gr.Textbox(
                                    label="profiles (comma-separated)",
                                    value=", ".join(
                                        plugin.get("profiles")
                                        or plugins_api.PIPELINE_PROFILES
                                    ),
                                )
                                fields["local"] = gr.Checkbox(
                                    label="local", value=bool(plugin.get("local"))
                                )
                            fields["free_keys"] = gr.Textbox(
                                label="Free keys (one `key = value` per line)",
                                lines=2,
                                info=(
                                    "Passed to the plugin via `PluginServices.config`; secrets are masked when the settings file is saved."
                                ),
                            )
                        self.plugin_setting_fields[plugin_name] = fields
                    self.btn_plugins_apply = gr.Button(
                        "Apply plugin settings",
                        variant="primary",
                        size="sm",
                    )
                    gr.Markdown(
                        "*The “Save & load the settings” section below also saves and restores this block (folder, ordered list, per-plugin overrides and page URL); the default path is `saves/unified_search.json`.*"
                    )
                    gr.Markdown(
                        "*“Apply” makes the allowlist and overrides effective for the pipeline, then rebuilds the hosted MCP server so `tools/list` reflects the plugin tools. The **standalone** MCP server (separate process) reads the same `pipeline_plugins.json` file, but only at startup: restart it. Plugin results stay in their own block, never mixed into the answer.*"
                    )
                    self.plugins_status = StatusMarkdown()
                    gr.Markdown("### Query a plugin directly")
                    gr.Markdown(
                        "Runs a plugin for a specific query, without launching a unified search. The result appears in its own block, next to the answer. This changes neither the enabled state nor the allowlist; an enabled, allowed plugin also keeps producing its block during a normal search. Only `output`-target plugins run directly; the others return an explicit error."
                    )
                    direct_names = plugins_api.plugin_names(plugin_state)
                    self.direct_plugin = gr.Dropdown(
                        label="Plugin direct",
                        choices=direct_names,
                        value=(direct_names or [None])[0],
                        interactive=True,
                    )
                    self.direct_plugin_query = gr.Textbox(
                        label="Query",
                        placeholder="keywords to search for, or a question",
                    )
                    with gr.Row():
                        self.btn_direct_plugin = gr.Button(
                            "Query plugin", size="sm", variant="primary"
                        )
                        self.btn_direct_plugins_refresh = gr.Button(
                            "Refresh list", size="sm"
                        )
                    self.direct_plugin_status = StatusMarkdown("")
                with gr.Accordion("Answer quality & export", open=False):
                    gr.Markdown("### Answer quality")
                    self.output = gr.Radio(
                        label="Output format",
                        choices=OUTPUT_CHOICES,
                        value="synthesis",
                        info=(
                            "fast_search always returns raw passages, without "
                            "synthesis: the synthesis option does not apply to it."
                        ),
                    )
                    self.use_reranker = gr.Checkbox(
                        value=False,
                        label="Enable reranking (cross-encoder)",
                        info=(
                            "Off by default: passages stay ordered by the RRF "
                            "fusion, then the BM25 score. When checked, the "
                            "reranker chosen below reorders the passages (one "
                            "extra call to the provider)."
                        ),
                    )
                    self.reranker = gr.Dropdown(
                        label="Reranker (used when reranking is enabled)",
                        choices=_reranker_choices(),
                        value="",
                    )
                    self.verify = gr.Checkbox(
                        value=True,
                        label="Verify citations against the sources (free, no LLM)",
                    )
                    self.semantic = gr.Checkbox(
                        value=False,
                        label="Semantic check by a judge LLM "
                        "(catches correct paraphrases)",
                    )
                    self.strict = gr.Checkbox(
                        value=False, label="Strict mode (drops unsupported claims)"
                    )
                    gr.Markdown("### Export")
                    self.export_md = gr.File(
                        label="Full result (Markdown)", interactive=False
                    )
                    self.export_json = gr.File(
                        label="Full result (JSON)", interactive=False
                    )
                with gr.Accordion("Save & load the settings", open=False):
                    # Réglages de l'onglet : fichier au chemin choisi (charger =
                    # remplir le formulaire), et application à l'outil MCP
                    # sélectionné — on teste ici, on rend effectif pour le MCP
                    # quand les réglages plaisent.
                    gr.Markdown(
                        "*Presets*: “Save” writes the current settings to `saves/unified_search/<name>.json` — server-side, where the app reads them back. **Previous / Next** walk the saved presets (newest first) and fill the form; they stop at the ends, no looping. “Export” downloads a file to the path below."
                    )
                    with gr.Row():
                        self.settings_name = gr.Textbox(
                            label="Preset name (empty = timestamp)",
                            placeholder="legal_search",
                            scale=2,
                        )
                        self.chk_settings_overwrite = gr.Checkbox(
                            label="Overwrite preset with the same name",
                            value=False,
                            container=False,
                        )
                        self.btn_settings_save = gr.Button(
                            "Save", size="sm", variant="primary"
                        )
                    with gr.Row():
                        self.btn_settings_prev = gr.Button(
                            "◀ Previous", size="sm", scale=0
                        )
                        self.settings_index = gr.Textbox(
                            label="Current preset",
                            value="",
                            interactive=False,
                            scale=2,
                        )
                        self.btn_settings_next = gr.Button("Next ▶", size="sm", scale=0)
                    with gr.Row():
                        self.settings_presets = gr.Dropdown(
                            label="Saved presets",
                            choices=self._preset_names(),
                            value=None,
                            interactive=True,
                            scale=2,
                        )
                        self.btn_settings_refresh = gr.Button(
                            "Refresh", size="sm", scale=0
                        )
                    with gr.Row():
                        self.btn_settings_defaults = gr.Button(
                            "Reload defaults", size="sm"
                        )
                    gr.Markdown(
                        "*“Reload defaults” resets the form to its first-load state: the limits take those of the selected profile (`config.PROFILES`, i.e. the 87 s / 159 s timeouts) and the other fields get their original values. The selected profile and entered API keys are kept — a secret has no default; the profile provides the limits.*"
                    )
                    self.preset_index = gr.State(value=-1)
                    self.settings_status = StatusMarkdown()
                    self.settings_path = gr.Textbox(
                        label="Settings file (server path)",
                        value=str(resolve_save_path("unified_search.json")),
                        info=(
                            "Absolute path, or relative to the saves folder "
                            "(`BRAINED_SAVES_DIR`, default `<repo>/saves`). "
                            "API keys are masked: “" + MASK + "” is left "
                            "as-is when loading."
                        ),
                    )
                    with gr.Row():
                        self.btn_settings_export_file = gr.Button(
                            "Export to this path", size="sm"
                        )
                        # clic = sélecteur de fichiers du système : le
                        # fichier choisi est chargé, n'importe où sur le
                        # disque (une copie temporaire est lue)
                        self.btn_settings_load = gr.UploadButton(
                            "Load from file", file_types=[".json"], size="sm"
                        )
                    with gr.Row():
                        self.btn_settings_apply_tool = gr.Button(
                            "Apply to the selected MCP tool",
                            variant="primary",
                            size="sm",
                        )
                        self.chk_set_default_tool = gr.Checkbox(
                            label="Also set as the default tool",
                            container=False,
                        )
                    gr.Markdown(
                        "*“Apply” renders the current limits (deadline, pages, "
                        "passages, variants, second pass, output format…) "
                        "effective for the selected tool — the MCP endpoint "
                        "and the chat agents use them from the next call. "
                        "Values are validated, never clipped: a refused value "
                        "keeps the previous one.*"
                    )
                    # le fichier écrit apparaît ici et le téléchargement
                    # démarre au clic sur « Export to this path » (le
                    # navigateur ouvre sa boîte « Enregistrer sous » s'il est
                    # réglé pour demander) ; le chemin serveur ci-dessus reste
                    # la destination, et le fichier reste cliquable pour un
                    # navigateur qui bloque le téléchargement automatique
                    self.settings_file = gr.File(
                        label="Saved file",
                        elem_id="settings-save-file",
                        interactive=False,
                    )

            with gr.Column(scale=3, elem_id="search-answer-col"):
                self.answer = gr.Markdown(label="Answer", elem_classes=["brained-card"])
                # Signal de l'utilisateur : le seul juge de la pertinence. Le
                # ``search_id`` de la dernière recherche est porté par un
                # ``State`` pour que l'avis soit rattachable sans le recopier.
                self.last_search_id = gr.State("")
                with gr.Row():
                    self.btn_feedback_good = gr.Button("👍 Useful", size="sm")
                    self.btn_feedback_bad = gr.Button("👎 Not useful", size="sm")
                    self.btn_add_to_benchmark = gr.Button(
                        "➕ Add to benchmark", variant="secondary", size="sm"
                    )
                    self.feedback_comment = gr.Textbox(
                        label="Comment (optional)",
                        placeholder="what was missing, what was off-topic…",
                        scale=3,
                        container=False,
                    )
                self.feedback_status = StatusMarkdown("")
                # résultats des plugins de cible « output » : à part de la
                # synthèse, un bloc replié par plugin
                self.plugin_results = gr.HTML("", elem_id="plugin-results")
                with gr.Accordion("Direct plugin result", open=True):
                    self.direct_plugin_results = gr.JSON(
                        label="Direct plugin result", value=None
                    )
            with gr.Column(elem_id="search-evidence-panel"):
                with gr.Accordion("Claims and sources", open=True):
                    self.claims = gr.Dataframe(
                        headers=[
                            "claim",
                            "type",
                            "confidence",
                            "evidence",
                            "verification",
                        ],
                        label="Claims",
                        interactive=False,
                    )
                with gr.Accordion("Sources consulted (links)", open=True):
                    self.sources_md = gr.Markdown("")
                with gr.Accordion("Source passages", open=False):
                    self.passages = gr.Dataframe(
                        headers=[
                            "id",
                            "origin",
                            "source",
                            "page",
                            "date",
                            "score",
                            "excerpt",
                        ],
                        label="Retained passages",
                        interactive=False,
                    )
                with gr.Accordion("Rejected URLs (grouped by reason)", open=False):
                    self.rejected = gr.Dataframe(
                        headers=["reason", "count", "examples"],
                        label="Rejected URLs, grouped by reason",
                        interactive=False,
                    )
                with gr.Accordion("Contradictions", open=False):
                    self.contradictions = gr.JSON(label="Detected contradictions")
                with gr.Accordion("Missing / uncertain information", open=False):
                    self.missing = gr.JSON(label="Missing")
                with gr.Accordion("Search details (trace, partial errors)", open=False):
                    self.details = gr.Markdown("")
                    self.errors = gr.JSON(label="Partial errors")
                    self.trace = gr.JSON(label="Trace")

        # Valeurs de construction du formulaire : « Recharger les défauts » les
        # restaure (``_reload_settings_defaults``). Relevées dans
        # ``on_register_events``, une fois tous les composants connus — les
        # clés d'API sont construites dans Settings → « Search API settings »,
        # donc après cette page (voir ``_attach_search_api_keys``).
        self._plugin_default_values = {
            component: component.value
            for component in self._plugin_setting_components()
        }

    def _collection_choices(self):
        try:
            return [
                (f"{idx.name} (id {idx.id})", str(idx.id))
                for idx in self._app.index_manager.indices
            ]
        except Exception:
            return []

    def _preset_summary(self, name, problems=None) -> str:
        """Résumé du preset sélectionné et état du fichier.

        Le menu ne montre qu'un nom : cette ligne dit ce que le preset change
        réellement (taille, prompt, raisonnement, plafonds) et signale un
        fichier incomplet, pour qu'une faute de frappe dans le JSON se voie.
        """
        preset = get_preset(self.sel_llm_presets, name)
        lines = [f"**{preset.title}** — {preset.summary()}"]
        if preset.system_prompt:
            lines.append(f"> {preset.system_prompt}")
        if problems:
            lines.append("⚠️ " + " · ".join(problems) + f" — check `{presets_path()}`.")
        return "\n\n".join(lines)

    def _preset_update(self, current):
        """Relit le fichier des presets : le menu et le résumé suivent le disque.

        Éditer le fichier ne suffit pas toujours (la page est construite une
        fois) : ce bouton évite de redémarrer l'application. Le preset courant
        est gardé s'il existe encore, sinon le défaut du fichier s'applique.
        """
        self.sel_llm_presets, default, problems = load_presets()
        names = [preset.name for preset in self.sel_llm_presets]
        chosen = current if current in names else default
        return (
            gr.update(
                choices=preset_choices(self.sel_llm_presets, chosen), value=chosen
            ),
            self._preset_summary(chosen, problems),
        )

    async def _load_categories(self):
        """Choix de catégories réellement proposés par l'instance SearXNG.

        Une instance peut définir ses propres catégories (settings.yml) : les
        proposer évite de saisir un nom qui n'existe pas et ne renverrait
        aucun résultat. Un fournisseur léger suffit ici (pas d'orchestrateur
        complet : ni LLM ni reranker à construire pour une seule requête).
        """
        try:
            from brained_search.config import BrainedSearchConfig
            from brained_search.providers.searxng import SearXNGProvider

            config = BrainedSearchConfig()
            provider = SearXNGProvider(
                config.searxng_url,
                config.searxng_timeout_s,
                max_retries=0,
            )
            categories = await provider.fetch_categories()
            if not categories:
                return gr.update(choices=list(STANDARD_CATEGORIES))
            return gr.update(choices=categories)
        except Exception as e:
            logger.warning("catégories SearXNG indisponibles : %s", e)
            gr.Warning("SearXNG unreachable: the standard category list is used.")
            return gr.update(choices=list(STANDARD_CATEGORIES))

    @staticmethod
    def _limit_languages(langs):
        """Ramène la sélection de langues à ``MAX_LANGUAGES`` dans l'interface.

        Chaque langue cochée coûte une requête SearXNG : au-delà de trois, le
        service tronquait la liste sans le dire. La case surnuméraire est
        décochée et l'utilisateur voit quelles langues sont écartées.
        """
        kept, warning = limit_languages(langs)
        if warning is None:
            return gr.update()
        gr.Warning(warning)
        return gr.update(value=kept)

    def _plugin_setting_components(self) -> list:
        """Composants des paramètres de plugin, dans un ordre stable.

        Leur nombre dépend de la racine (un bloc par plugin présent au
        moment où la page est construite) : ils sont ajoutés à la fin des
        entrées/sorties de « Save » et « Load », après ``SAVE_FIELD_COMPONENTS``.
        """
        return [
            component
            for fields in getattr(self, "plugin_setting_fields", {}).values()
            for component in fields.values()
        ]

    def _plugin_settings_payload(
        self,
        values=None,
        *,
        root=None,
        allowlist=None,
        page_url=None,
        dynamic_only=False,
    ) -> dict:
        """Section ``plugins`` du fichier de réglages (secrets masqués).

        ``values`` est la liste réellement soumise par Gradio. Deux appelants
        la fournissent dans deux ordres différents :

        - « Save » (:meth:`_settings_payload`) : ``SAVE_FIELD_COMPONENTS``
          d'abord — donc ``plugins_root``, ``plugins_allowlist`` et
          ``plugins_page_url`` — puis les composants dynamiques par plugin ;
        - « Apply » (:meth:`_apply_plugin_settings`) : les valeurs dynamiques
          seulement, avec ``root``/``allowlist``/``page_url`` passés
          explicitement (``dynamic_only=True``).

        Les valeurs soumises priment toujours sur ``widget.value`` : une
        modification de la racine ou de l'allowlist est donc bien appliquée,
        même si Gradio n'a pas encore relu le composant. Un champ vide n'est
        pas écrit : le plugin garde sa valeur courante.
        """
        if (
            not getattr(self, "plugin_setting_fields", None)
            and getattr(self, "plugins_root", None) is None
        ):
            return {}
        values = list(values) if values is not None else None
        base_values: dict = {}
        dynamic_values = None
        if values is not None:
            if dynamic_only:
                dynamic_values = values
            else:
                base_values = dict(zip(SAVE_FIELD_COMPONENTS, values))
                dynamic_values = values[len(SAVE_FIELD_COMPONENTS) :]
        provided = (
            dict(zip(self._plugin_setting_components(), dynamic_values))
            if dynamic_values is not None
            else {}
        )

        def submitted(name: str, explicit, widget_name: str):
            if explicit is not None:
                return explicit
            if name in base_values:
                return base_values[name]
            return getattr(getattr(self, widget_name, None), "value", "")

        root_value = str(submitted("plugins_root", root, "plugins_root") or "").strip()
        allowlist_value = submitted("plugins_allowlist", allowlist, "plugins_allowlist")
        page_url_value = str(
            submitted("plugins_page_url", page_url, "plugins_page_url") or ""
        ).strip()
        plugins: dict[str, dict] = {}
        for name, fields in getattr(self, "plugin_setting_fields", {}).items():
            entry: dict = {}
            for key, component in fields.items():
                value = provided.get(component, getattr(component, "value", None))
                if key == "free_keys":
                    extra, _errors = plugins_api.parse_key_values(value)
                    if extra:
                        entry["free_keys"] = extra
                    continue
                if key == "local":
                    entry["local"] = bool(value)
                    continue
                if key == "profiles":
                    profiles = plugins_api.parse_csv(value)
                    if profiles:
                        entry["profiles"] = profiles
                    continue
                if value in (None, ""):
                    continue
                try:
                    if key == "max_results":
                        entry[key] = int(value)
                    elif key in ("timeout_s", "weight"):
                        entry[key] = float(value)
                    else:
                        entry[key] = value
                except (TypeError, ValueError):
                    continue
            plugins[str(name)] = entry
        return mask_secrets(
            {
                "root": root_value,
                "allowlist": plugins_api.parse_csv(allowlist_value),
                "page_url": page_url_value,
                "plugins": plugins,
            }
        )

    def _plugin_settings_updates(self, settings) -> list:
        """Mises à jour Gradio des champs de plugin depuis la section sauvée."""
        plugin_settings = {}
        if isinstance(settings, dict) and isinstance(settings.get("plugins"), dict):
            plugin_settings = settings["plugins"]
        updates = []
        for name, fields in getattr(self, "plugin_setting_fields", {}).items():
            entry = plugin_settings.get(name)
            if not isinstance(entry, dict):
                entry = {}
            for key, _component in fields.items():
                value = entry.get(key)
                if key == "free_keys" and isinstance(value, dict):
                    visible = {
                        name: item for name, item in value.items() if item != MASK
                    }
                    updates.append(
                        gr.update(value=plugins_api.format_key_values(visible))
                        if visible
                        else gr.update()
                    )
                elif key == "profiles" and isinstance(value, list):
                    updates.append(gr.update(value=", ".join(value)))
                elif value is not None and key in entry:
                    updates.append(gr.update(value=value))
                else:
                    updates.append(gr.update())
        return updates

    # -- Presets nommés (``saves/unified_search/<nom>.json``) ----------------
    def _preset_names(self) -> list[str]:
        """Noms des presets lisibles, du plus récent au plus ancien."""
        try:
            rows = list_items(PRESETS_KIND)
        except SaveError as exc:  # dossier des sauvegardes indisponible
            logger.warning("presets illisibles : %s", exc)
            return []
        return [
            str(row.get("name"))
            for row in rows
            if row.get("name") and not row.get("error")
        ]

    def _preset_indicator(self, index, names) -> str:
        """Indicateur « 3/7 – nom » du preset courant, borné à la liste."""
        if not names:
            return "0/0 — no preset"
        position = index if isinstance(index, int) and 0 <= index < len(names) else 0
        return f"{position + 1}/{len(names)} – {names[position]}"

    def _preset_view(self, index, status: str = ""):
        """Charge un preset par sa position : statut, indicateur, index, champs.

        Un preset absent ou corrompu ne bloque pas la navigation : le message
        dit pourquoi et le formulaire reste tel quel.
        """
        names = self._preset_names()
        empty = [gr.update()] * self._form_update_count()
        if not names:
            return (
                "No preset saved yet: “Save” writes the first one.",
                self._preset_indicator(-1, names),
                -1,
                *empty,
            )
        position = index if isinstance(index, int) and 0 <= index < len(names) else 0
        name = names[position]
        try:
            data = load_item(PRESETS_KIND, name).get("payload") or {}
            loaded, updates = self._settings_updates(data)
        except SaveError as exc:
            gr.Warning(str(exc))
            return (
                f"❌ {status}{exc}",
                self._preset_indicator(position, names),
                position,
                *empty,
            )
        return (
            f"{status}Preset `{name}` loaded ({loaded} setting(s)).",
            self._preset_indicator(position, names),
            position,
            *updates,
        )

    def _save_settings_preset(self, user_id, name, overwrite, *values):
        """Écrit les réglages courants dans ``saves/unified_search/``.

        Action principale : le fichier est écrit **côté serveur**, là où
        l'application le relit. Un preset du même nom n'est remplacé que si la
        case « Écraser » est cochée.
        """
        try:
            path = save_item(
                PRESETS_KIND,
                name,
                self._settings_payload(user_id, values),
                overwrite=bool(overwrite),
            )
        except SaveExistsError:
            gr.Warning(f"Preset `{str(name or '').strip()}` already exists.")
            return (
                f"⚠️ Preset `{str(name or '').strip()}` already exists: tick "
                "“Overwrite preset with the same name” to replace it, or change "
                "the name.",
                gr.update(),
                gr.update(),
            )
        except SaveError as exc:
            gr.Warning(str(exc))
            return (f"❌ {exc}", gr.update(), gr.update())
        names = self._preset_names()
        position = names.index(path.stem) if path.stem in names else 0
        return (
            f"✅ Preset `{path.stem}` saved in `{path}` "
            "(read back with Previous / Next).",
            gr.update(choices=names, value=path.stem),
            self._preset_indicator(position, names),
        )

    def _step_preset(self, index, step: int):
        """Preset précédent ou suivant ; s'arrête aux bornes, sans bouclage."""
        names = self._preset_names()
        empty = [gr.update()] * self._form_update_count()
        if not names:
            return self._preset_view(-1)
        if not isinstance(index, int) or index < 0:
            # rien de sélectionné : la première pression charge le plus récent
            return self._preset_view(0, status="No preset selected: ")
        target = index + step
        if target < 0:
            return (
                "Start of the list: there is no previous preset.",
                self._preset_indicator(index, names),
                index,
                *empty,
            )
        if target >= len(names):
            return (
                "End of the list: there is no next preset.",
                self._preset_indicator(len(names) - 1, names),
                len(names) - 1,
                *empty,
            )
        return self._preset_view(target)

    def _previous_preset(self, index):
        return self._step_preset(index, -1)

    def _next_preset(self, index):
        return self._step_preset(index, +1)

    def _select_preset(self, name):
        """Charge le preset choisi dans le menu déroulant."""
        names = self._preset_names()
        if not name or name not in names:
            return self._preset_view(-1)
        return self._preset_view(names.index(name))

    def _refresh_presets(self, index):
        """Relit le dossier et garde le preset courant sélectionné."""
        names = self._preset_names()
        if not names:
            return (
                gr.update(choices=[], value=None),
                "0/0 — no preset",
                -1,
            )
        position = index if isinstance(index, int) and 0 <= index < len(names) else 0
        return (
            gr.update(choices=names, value=names[position]),
            self._preset_indicator(position, names),
            position,
        )

    def _settings_payload(self, user_id, values) -> dict:
        """Réglages courants (clés masquées) + passages de la dernière recherche."""
        from ktem.brained_search_bridge import get_orchestrator

        settings = mask_secrets(
            {name: value for name, value in zip(SAVE_FIELD_COMPONENTS, values)}
        )
        data: dict = {"settings": settings}
        plugin_payload = (
            self._plugin_settings_payload(values)
            if hasattr(self, "_plugin_settings_payload")
            else {}
        )
        if plugin_payload:
            data["plugins"] = plugin_payload
        passages: list = []
        try:
            orchestrator = get_orchestrator(self._app, user_id)
            registry = orchestrator.passages_for() or {}
            passages = [p.model_dump() for p in registry.values()]
        except Exception as e:  # l'export ne doit jamais échouer pour ça
            logger.warning("export des passages indisponible: %s", e)
            data["passages_error"] = str(e)
        data["last_search_passages"] = passages
        return data

    def _save_settings_file(self, user_id, path, *values):
        """Écrit les réglages de l'onglet dans le fichier demandé.

        Retourne ``(message, chemin)`` : le chemin alimente la pièce jointe
        « Saved file », cliquable pour enregistrer le fichier via le
        navigateur — une page web ne peut pas ouvrir elle-même de boîte
        « Enregistrer sous ».
        """
        data = self._settings_payload(user_id, values)
        target = write_save(path, "Unified search", data)
        return (
            f"Saved to `{target}` — click the file below to download it; "
            "“Load from file” opens the system file picker.",
            str(target),
        )

    def _settings_updates(self, data) -> tuple[int, list]:
        """Mises à jour du formulaire depuis un contenu relu (fichier ou preset).

        Retourne ``(nombre de réglages chargés, mises à jour)``. Une clé absente
        garde sa valeur, et une valeur masquée aussi : un secret ne quitte pas
        la machine. Lève :class:`SaveError` si le contenu n'a pas d'objet
        ``settings`` — l'appelant décide du message.
        """
        settings = data.get("settings")
        if not isinstance(settings, dict):
            raise SaveError("No “settings” object in the file.")
        updates = [
            (
                gr.update(value=settings[name])
                if name in settings
                and settings[name] is not None
                and settings[name] != MASK
                else gr.update()
            )
            for name in SAVE_FIELD_COMPONENTS
        ]
        plugin_updates = (
            self._plugin_settings_updates(data.get("plugins") or {})
            if hasattr(self, "_plugin_settings_updates")
            and getattr(self, "plugin_setting_fields", None)
            else []
        )
        loaded = sum(1 for update in updates + plugin_updates if "value" in update)
        return loaded, updates + plugin_updates

    def _form_update_count(self) -> int:
        """Nombre de composants que le chargement remplit (base + plugins)."""
        plugin_count = (
            len(self._plugin_setting_components())
            if hasattr(self, "_plugin_setting_components")
            else 0
        )
        return len(SAVE_FIELD_COMPONENTS) + plugin_count

    def _load_settings_file(self, path):
        """Remplit le formulaire depuis un fichier choisi dans le sélecteur.

        ``path`` est la copie uploadée du fichier choisi (le bouton ouvre
        le sélecteur de fichiers du système) ; un chemin serveur du dossier
        des sauvegardes fonctionne aussi. Les clés absentes du fichier
        gardent leur valeur ; une valeur masquée aussi — un secret ne
        quitte pas la machine. En cas de fichier introuvable ou illisible,
        le formulaire est laissé tel quel et le message dit pourquoi.
        """
        try:
            data = read_save(path)
            loaded, updates = self._settings_updates(data)
        except ValueError as e:
            gr.Warning(str(e))
            return (f"❌ {e}", *[gr.update()] * self._form_update_count())
        return (
            f"Loaded {loaded} setting(s) from `{resolve_save_path(path)}`.",
            *updates,
        )

    def _reload_settings_defaults(self, profile):
        """Remet le formulaire dans l'état de son premier chargement.

        Les curseurs de limites reprennent les valeurs du profil sélectionné
        (:data:`brained_search.config.PROFILES`) — c'est aussi ce que fait le
        chargement de la page — et les autres champs leur valeur de
        construction, relevée au moment où la page a été bâtie. Les clés
        d'API saisies sont conservées : un secret n'a pas de défaut, et vider
        le champ retirerait une clé que l'utilisateur vient de coller. Le
        profil sélectionné non plus n'est pas touché : c'est lui qui donne les
        limites rechargées.
        """
        defaults = getattr(self, "_form_default_values", None) or {}
        limits = dict(zip(PROFILE_LIMIT_FIELDS, self._profile_limits(profile)))
        updates = []
        for name in SAVE_FIELD_COMPONENTS:
            if name in KEPT_FIELDS:
                updates.append(gr.update())
            elif name in limits:
                updates.append(limits[name])
            else:
                updates.append(gr.update(value=defaults.get(name)))
        plugin_defaults = getattr(self, "_plugin_default_values", None) or {}
        plugin_updates = [
            gr.update(value=plugin_defaults.get(component))
            for component in self._plugin_setting_components()
        ]
        restored = sum(1 for update in updates + plugin_updates if "value" in update)
        return (
            f"Defaults reloaded ({restored} setting(s)): limits of profile "
            f"`{self.profile.value}` (timeouts 29 / 87 / 159 s) and original "
            "values of the other fields. Entered API keys are kept.",
            *updates,
            *plugin_updates,
        )

    def _apply_settings_to_tool(
        self,
        tool,
        set_default,
        deadline,
        results_per_query,
        max_urls,
        rag_top_k,
        max_passages,
        max_tokens,
        max_passages_per_url,
        query_variants,
        use_llm2,
        second_pass,
        output,
    ):
        """Rend les réglages courants effectifs pour l'outil MCP sélectionné.

        Les limites du formulaire deviennent les réglages **de l'outil** (le
        profil qu'il applique) : l'endpoint MCP et les agents du chat les
        utilisent dès l'appel suivant, et le radio de l'onglet les
        pré-remplira. Les réglages des autres outils enregistrés ne sont pas
        touchés ; une valeur refusée (hors bornes) garde la précédente et est
        nommée dans le message.
        """
        settings = {
            "deadline_s": deadline,
            "results_per_query": results_per_query,
            "max_urls": max_urls,
            "rag_top_k": rag_top_k,
            "max_passages": max_passages,
            "max_tokens": max_tokens,
            "max_passages_per_url": max_passages_per_url,
            "query_variants": query_variants,
            "use_llm2": use_llm2,
            "second_pass": second_pass,
            "synthesize": output == "synthesis",
        }
        if resolve_profile(tool) != "extended":
            # les variantes de requêtes n'existent que pour deep_brained_search :
            # écrire la valeur pour un autre outil retirerait son verrou
            # (``apply_profile_overrides``) et rendrait le curseur réglable
            # ailleurs — la valeur du code reste
            settings.pop("query_variants")
        path, rejected = save_profile_settings(
            tool if set_default else None, {tool: settings}
        )
        message = (
            f"Settings applied to `{tool}` — the MCP endpoint and the chat "
            f"agents use them from the next call. File: `{path}`."
        )
        if set_default:
            message += f" `{tool}` is now the default tool of this tab."
        if rejected:
            message += "\n\nRefused (previous values kept): " + ", ".join(
                f"`{item}`" for item in rejected
            )
        return message

    def _plugin_services(self):
        """Services du pipeline (dont ``fetch_url``) pour l'appel direct."""
        return plugins_api.plugin_services(self._app)

    def _restart_hosted_mcp(self) -> str:
        """Reconstruit l'endpoint MCP hébergé (statut en français)."""
        return plugins_api.restart_hosted_mcp(self._app)

    def _apply_plugin_settings(self, root, allowlist, page_url, *values):
        """Rend les réglages de plugins effectifs (pipeline + MCP hébergé).

        ``apply_plugin_settings`` (pont ktem) applique la racine, la liste
        d'autorisation ordonnée, les surcharges par plugin (dont ``free_keys``)
        et vide le cache d'orchestrateurs. L'endpoint MCP hébergé est ensuite
        reconstruit pour que ``tools/list`` reflète les outils des plugins ; le
        serveur MCP **autonome** tourne dans un autre processus et n'est jamais
        modifié à chaud.

        ``root``, ``allowlist`` et ``page_url`` sont les **valeurs soumises**
        par Gradio (entrées de l'événement), pas ``widget.value`` : une racine
        saisie puis appliquée dans le même clic doit gagner. ``values`` ne
        contient que les composants dynamiques des plugins.
        """
        payload = self._plugin_settings_payload(
            values,
            root=root,
            allowlist=allowlist,
            page_url=page_url,
            dynamic_only=True,
        )
        # Redondance volontaire : ces trois champs sont la clé du contrat
        # (racine et ordre de la liste), ils ne peuvent pas rester périmés.
        payload["root"] = str(root or "").strip()
        payload["allowlist"] = plugins_api.parse_csv(allowlist)
        if page_url is None:
            page_url = getattr(getattr(self, "plugins_page_url", None), "value", "")
        payload["page_url"] = str(page_url or "").strip()
        try:
            result = plugins_api.apply_plugin_settings(payload)
        except plugins_api.PluginApiUnavailable as exc:
            return f"❌ {exc}"
        except Exception as exc:  # noqa: BLE001 - message affiché dans l'UI
            return "❌ Plugin settings not applied: " f"{type(exc).__name__}: {exc}"

        message = "✅ Plugin settings applied: the ordered list and the plugin folder are used by searches."
        errors: list[str] = []
        if isinstance(result, dict):
            if result.get("message"):
                message = "✅ " + str(result["message"])
            raw_errors = result.get("errors") or []
            if isinstance(raw_errors, (list, tuple)):
                errors.extend(str(item) for item in raw_errors)
            elif raw_errors:
                errors.append(str(raw_errors))
        elif result not in (None, "", {}, []):
            message += "\n\n```text\n" + plugins_api.bounded_text(result) + "\n```"

        try:
            plugins_api.save_download_page_url(payload["page_url"])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Download page URL: {exc}")
        if errors:
            message += "\n\n⚠️ " + "; ".join(errors)
        restart = getattr(self, "_restart_hosted_mcp", None)
        if restart is not None:
            message += "\n\n" + restart()
        message += "\n\n*The standalone MCP server (separate process) reads the same `pipeline_plugins.json` file at startup: restart it to load these settings. Plugin results stay in their own block, never mixed into the answer.*"
        return message

    def _run_direct_plugin(self, name, query):
        """Exécute un plugin pour une requête directe, dans un bloc JSON sûr."""
        if not name:
            return {"ok": False, "error": "Select a plugin first."}
        query = str(query or "").strip()
        if not query:
            return {"ok": False, "error": "Enter a query."}
        state = plugins_api.safe_dashboard_state()
        root = str(state.get("root") or plugins_api.plugins_root())
        services = self._plugin_services()
        try:
            if services is None:
                result = plugins_api.run_direct_plugin(root, name, query)
            else:
                result = plugins_api.run_direct_plugin(
                    root, name, query, services=services
                )
        except plugins_api.PluginApiUnavailable as exc:
            return {"ok": False, "plugin": name, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "plugin": name,
                "error": f"{type(exc).__name__}: {exc}",
            }
        payload = {
            "ok": True,
            "plugin": name,
            "query": query,
            "result": result,
            "mcp": (
                "The direct call is independent of the hosted MCP server: it uses the pipeline services and requires no MCP restart."
            ),
        }
        try:
            return json.loads(json.dumps(payload, ensure_ascii=False, default=str))
        except Exception:
            return {"ok": False, "error": "Result is not serializable."}

    def _refresh_direct_plugins(self):
        """Réaligne la liste des plugins proposés à l'appel direct."""
        state = plugins_api.safe_dashboard_state()
        names = plugins_api.plugin_names(state)
        current: str | None = str(getattr(self.direct_plugin, "value", "") or "")
        if current not in names:
            current = names[0] if names else None
        return gr.update(choices=names, value=current)

    @staticmethod
    def _profile_limits(profile: str):
        """Valeurs de réglages pré-remplies pour un profil donné.

        ``profile`` est le nom d'un outil MCP (``fast_search``…), ramené à sa
        clé de ``PROFILES``. Le profil pré-remplit les curseurs, qui restent
        libres — sauf les options que ``PROFILES[...]["locks"]`` verrouille
        (aucune variante de requête hors ``deep_brained_search``, second
        passage toujours actif pour ce dernier). ``fast_search`` n'appelle pas
        sum_LLM : le format de sortie est donc imposé aux extraits.
        """
        p = PROFILES.get(resolve_profile(profile), PROFILES["balanced"])
        return (
            gr.update(value=int(p["max_urls"])),
            gr.update(value=int(p["max_passages"])),
            gr.update(value=int(p.get("max_tokens", 60_000))),
            gr.update(value=float(p["deadline_s"])),
            gr.update(value=int(p.get("results_per_query", 20))),
            gr.update(
                value=int(p.get("query_variants", 0)),
                interactive="query_variants" not in (p.get("locks") or {}),
            ),
            gr.update(value=int(p.get("rag_top_k", 15))),
            gr.update(
                value=bool(p.get("second_pass", False)),
                interactive="second_pass" not in (p.get("locks") or {}),
            ),
            gr.update(value=int(p.get("max_passages_per_url", 7))),
            gr.update(
                value="synthesis" if p.get("synthesize", True) else "extracts",
                interactive=bool(p.get("synthesize", True)),
            ),
        )

    def _attach_search_api_keys(self) -> None:
        """Rattache les champs de clé construits dans Settings à cette page.

        Les sept clés se saisissent dans Settings → « Search API settings » ; la
        page de recherche continue de les traiter comme ses propres attributs
        (``self.langsearch_api_key``, …), donc le lancement, l'enregistrement
        des réglages et « Recharger les défauts » n'ont pas changé.
        """
        settings_page = getattr(self, "_app", None)
        settings_page = getattr(settings_page, "settings_page", None)
        fields = getattr(settings_page, "search_api_keys", None) or {}
        missing = [name for name in SEARCH_API_KEY_NAMES if fields.get(name) is None]
        if missing:
            raise RuntimeError(
                "key fields missing from Settings → “Search API settings”: "
                + ", ".join(missing)
            )
        for name in SEARCH_API_KEY_NAMES:
            setattr(self, name, fields[name])

    def on_register_events(self):
        # Les clés des API de recherche vivent dans Settings → « Search API
        # settings » : rattachées ici, avant le moindre événement, pour que tout
        # le reste (lancement, réglages enregistrés, rechargement des défauts)
        # continue de lire self.<champ>.
        self._attach_search_api_keys()
        # Valeurs de construction du formulaire (« Recharger les défauts » les
        # restaure) : relevées maintenant, une fois les champs de clé rattachés
        # et tous les composants connus.
        self._form_default_values = {
            name: getattr(self, name).value for name in SAVE_FIELD_COMPONENTS
        }
        profile_limit_outputs = [getattr(self, name) for name in PROFILE_LIMIT_FIELDS]
        self.profile.change(
            self._profile_limits,
            inputs=[self.profile],
            outputs=profile_limit_outputs,
        )
        # Au chargement de la page : aligner les curseurs sur le profil par
        # défaut (celui de ``profiles.json``, sinon ``brained_search``) — le
        # profil peut avoir des réglages sauvegardés différents des valeurs
        # codées en dur des curseurs.
        self._app.app.load(
            self._profile_limits,
            inputs=[self.profile],
            outputs=profile_limit_outputs,
        )
        self.refresh_collections.click(
            lambda: gr.update(choices=self._collection_choices()),
            inputs=[],
            outputs=[self.collections],
        )
        self.refresh_categories.click(
            self._load_categories,
            inputs=[],
            outputs=[self.categories],
        )
        self.lang.change(
            self._limit_languages,
            inputs=[self.lang],
            outputs=[self.lang],
        )
        # replis : le menu des modèles suit le fournisseur choisi (le champ
        # reste libre : un modèle hors catalogue se tape quand même)
        for provider_field, model_field in (
            (self.llm1_fb1_provider, self.llm1_fb1_model),
            (self.llm1_fb2_provider, self.llm1_fb2_model),
            (self.llm2_fb1_provider, self.llm2_fb1_model),
            (self.llm2_fb2_provider, self.llm2_fb2_model),
        ):
            provider_field.change(
                _provider_models_update,
                inputs=[provider_field],
                outputs=[model_field],
                show_progress="hidden",
            )
        self.llm2_preset.change(
            self._preset_summary,
            inputs=[self.llm2_preset],
            outputs=[self.llm2_preset_summary],
        )
        self.btn_preset_reload.click(
            self._preset_update,
            inputs=[self.llm2_preset],
            outputs=[self.llm2_preset, self.llm2_preset_summary],
        )
        self.plan_btn.click(
            self._plan_preview,
            inputs=[
                self.brief,
                self.llm2,
                self.llm2_preset,
                self.llm2_fb1_provider,
                self.llm2_fb1_model,
                self.llm2_fb2_provider,
                self.llm2_fb2_model,
                self._app.user_id,
            ],
            outputs=[
                self.keyword_sets,
                self.lang,
                self.freshness,
                self.categories,
                self.status,
            ],
        )
        self.run_btn.click(
            self._run,
            inputs=[
                self.brief,
                self.keyword_sets,
                self.auto_plan,
                self.sources,
                self.profile,
                self.collections,
                self.llm1,
                self.llm2,
                self.llm2_preset,
                self.llm1_fb1_provider,
                self.llm1_fb1_model,
                self.llm1_fb2_provider,
                self.llm1_fb2_model,
                self.llm2_fb1_provider,
                self.llm2_fb1_model,
                self.llm2_fb2_provider,
                self.llm2_fb2_model,
                self.max_urls,
                self.max_passages,
                self.max_tokens,
                self.freshness,
                self.lang,
                self.deadline,
                self.output,
                self.verify,
                self.semantic,
                self.strict,
                self.robots,
                self.use_llm2,
                self.results_per_query,
                self.query_variants,
                self.rag_top_k,
                self.second_pass,
                self.max_urls_per_domain,
                self.max_passages_per_url,
                self.page_timeout,
                self.max_page_bytes,
                self.use_jina,
                self.jina_api_key,
                self.ignore_cache,
                self.engines,
                self.categories,
                self.safesearch,
                self.langsearch_enabled,
                self.langsearch_api_key,
                self.langsearch_count,
                self.langsearch_freshness,
                self.langsearch_text,
                self.langsearch_text_chars,
                self.langsearch_timeout,
                self.anysearch_enabled,
                self.anysearch_api_key,
                self.parallel_enabled,
                self.quota_mode,
                self.authority_mode,
                self.authority_country,
                self.decodo_enabled,
                self.decodo_api_key,
                self.decodo_timeout,
                self.keenable_enabled,
                self.keenable_api_key,
                self.keenable_timeout,
                self.brightdata_enabled,
                self.brightdata_api_key,
                self.brightdata_zone,
                self.brightdata_timeout,
                self.reefapi_enabled,
                self.reefapi_api_key,
                self.reefapi_engine,
                self.reefapi_timeout,
                self.llm1_timeout,
                self.llm2_timeout,
                self.use_reranker,
                self.reranker,
                self._app.user_id,
            ],
            outputs=[
                self.status,
                self.answer,
                self.claims,
                self.sources_md,
                self.passages,
                self.rejected,
                self.contradictions,
                self.missing,
                self.details,
                self.errors,
                self.trace,
                self.export_md,
                self.export_json,
                self.keyword_sets,
                self.lang,
                self.freshness,
                self.categories,
                self.plugin_results,
                self.last_search_id,
            ],
        )
        self.btn_feedback_good.click(
            self._feedback_good,
            inputs=[self.last_search_id, self.feedback_comment, self.profile],
            outputs=[self.feedback_status],
            show_progress="hidden",
        )
        self.btn_feedback_bad.click(
            self._feedback_bad,
            inputs=[self.last_search_id, self.feedback_comment, self.profile],
            outputs=[self.feedback_status],
            show_progress="hidden",
        )
        self.btn_add_to_benchmark.click(
            self._add_to_benchmark,
            inputs=[self.last_search_id, self.brief, self.profile, self.sources],
            outputs=[self.feedback_status],
            show_progress="hidden",
        )
        self.btn_settings_save.click(
            self._save_settings_preset,
            inputs=[
                self._app.user_id,
                self.settings_name,
                self.chk_settings_overwrite,
            ]
            + [getattr(self, name) for name in SAVE_FIELD_COMPONENTS]
            + self._plugin_setting_components(),
            outputs=[self.settings_status, self.settings_presets, self.settings_index],
            show_progress="hidden",
        )
        self.btn_settings_export_file.click(
            self._save_settings_file,
            inputs=[self._app.user_id, self.settings_path]
            + [getattr(self, name) for name in SAVE_FIELD_COMPONENTS]
            + self._plugin_setting_components(),
            outputs=[self.settings_status, self.settings_file],
            show_progress="hidden",
        ).then(None, js=auto_download_js("settings-save-file"))
        # navigation dans les presets : l'index courant est un état, la liste
        # est relue à chaque clic (un fichier ajouté à la main apparaît)
        preset_outputs = (
            [self.settings_status, self.settings_index, self.preset_index]
            + [getattr(self, name) for name in SAVE_FIELD_COMPONENTS]
            + self._plugin_setting_components()
        )
        self.btn_settings_prev.click(
            self._previous_preset,
            inputs=[self.preset_index],
            outputs=preset_outputs,
            show_progress="hidden",
        )
        self.btn_settings_next.click(
            self._next_preset,
            inputs=[self.preset_index],
            outputs=preset_outputs,
            show_progress="hidden",
        )
        self.settings_presets.change(
            self._select_preset,
            inputs=[self.settings_presets],
            outputs=preset_outputs,
            show_progress="hidden",
        )
        self.btn_settings_refresh.click(
            self._refresh_presets,
            inputs=[self.preset_index],
            outputs=[self.settings_presets, self.settings_index, self.preset_index],
            show_progress="hidden",
        )
        # « Recharger les défauts » : le formulaire repart de zéro (limites du
        # profil, valeurs de construction des autres champs), sans toucher aux
        # presets enregistrés ni aux clés d'API.
        self.btn_settings_defaults.click(
            self._reload_settings_defaults,
            inputs=[self.profile],
            outputs=[self.settings_status]
            + [getattr(self, name) for name in SAVE_FIELD_COMPONENTS]
            + self._plugin_setting_components(),
            show_progress="hidden",
        )
        # UploadButton : le clic ouvre le sélecteur de fichiers du système,
        # et le fichier choisi est chargé dès la sélection.
        self.btn_settings_load.upload(
            self._load_settings_file,
            inputs=[self.btn_settings_load],
            outputs=[self.settings_status]
            + [getattr(self, name) for name in SAVE_FIELD_COMPONENTS]
            + self._plugin_setting_components(),
            show_progress="hidden",
        )
        self.btn_settings_apply_tool.click(
            self._apply_settings_to_tool,
            inputs=[
                self.profile,
                self.chk_set_default_tool,
                self.deadline,
                self.results_per_query,
                self.max_urls,
                self.rag_top_k,
                self.max_passages,
                self.max_tokens,
                self.max_passages_per_url,
                self.query_variants,
                self.use_llm2,
                self.second_pass,
                self.output,
            ],
            outputs=[self.settings_status],
            show_progress="hidden",
        )
        self.btn_plugins_apply.click(
            self._apply_plugin_settings,
            inputs=[
                self.plugins_root,
                self.plugins_allowlist,
                self.plugins_page_url,
            ]
            + self._plugin_setting_components(),
            outputs=[self.plugins_status],
            show_progress="hidden",
        ).then(
            self._refresh_direct_plugins,
            inputs=[],
            outputs=[self.direct_plugin],
            show_progress="hidden",
        )
        self.btn_direct_plugin.click(
            self._run_direct_plugin,
            inputs=[self.direct_plugin, self.direct_plugin_query],
            outputs=[self.direct_plugin_results],
            show_progress="hidden",
        )
        self.btn_direct_plugins_refresh.click(
            self._refresh_direct_plugins,
            inputs=[],
            outputs=[self.direct_plugin],
            show_progress="hidden",
        )

    # ------------------------------------------------------------- rendu
    @staticmethod
    def _domain_of(url: str) -> str:
        try:
            from urllib.parse import urlsplit

            host = urlsplit(url).netloc
        except Exception:
            return ""
        return host

    @classmethod
    def _sources_markdown(cls, passages) -> str:
        """Une ligne par page consultée, avec un lien cliquable."""
        seen: dict[str, dict] = {}
        for p in passages:
            if p.kind != "web" or not p.url:
                continue
            entry = seen.setdefault(
                p.url, {"title": p.title or p.url, "date": p.date, "count": 0}
            )
            entry["count"] += 1
        if not seen:
            return "_No web source consulted._"
        lines = ["| source | domain | date | passages |", "|---|---|---|---|"]
        for url, info in seen.items():
            title = (info["title"] or url).replace("|", "\\|")
            lines.append(
                f"| [{title}]({url}) | {cls._domain_of(url)} | "
                f"{info['date'] or '—'} | {info['count']} |"
            )
        return "\n".join(lines)

    @staticmethod
    def _details_markdown(result) -> str:
        """Querys exécutées et étapes, en clair plutôt qu'en JSON brut."""
        lines = ["**Queries executed**", ""]
        lines += [f"- `{q}`" for q in result.trace.queries] or ["- _none_"]
        if result.trace.providers:
            lines += [
                "",
                "**Web providers** (queried in parallel): "
                + ", ".join(result.trace.providers),
            ]
        memory = getattr(result.trace, "memory", None) or {}
        if memory:
            lines += ["", "**Memory**", ""]
            lines.append(
                f"- recall: {memory.get('hits', 0)} hit(s) in "
                f"{memory.get('recall_ms', 0)} ms"
            )
            if memory.get("urls_from_memory"):
                lines.append(
                    "- pages served from memory (not re-fetched): "
                    + ", ".join(memory["urls_from_memory"])
                )
            if memory.get("impasses_skipped"):
                lines.append(
                    f"- {memory['impasses_skipped']} known-dead URL(s) skipped"
                )
            wrote = memory.get("wrote") or {}
            if wrote.get("entries"):
                lines.append(
                    f"- stored: {wrote['entries']} entries, "
                    f"{wrote.get('urls_ok', 0)} URL(s) read, "
                    f"{wrote.get('urls_failed', 0)} dead end(s)"
                )
        selection = getattr(result.trace, "selection", None) or {}
        if selection:
            # la route de la présélection : sans elle, une recherche qui a
            # rendu deux URL faute de modèle ressemble à une recherche qui a
            # jugé deux URL suffisantes
            route = str(selection.get("route") or "")
            detail = {
                "llm": "sel_LLM filled the quota",
                "llm+rules": "sel_LLM answered, completed by the rules",
                "rules": "rules only, sel_LLM not called",
            }.get(route, route or "unknown")
            budget = selection.get("timeout_s")
            lines += ["", f"**URL preselection**: {detail}"]
            if budget is not None:
                lines.append(f"- sel_LLM budget: {budget} s (effective)")
            reasons = rejection_reasons(result.trace.urls_rejected)
            if reasons:
                lines.append(
                    "- rejected: "
                    + ", ".join(
                        f"{count}×{reason}" for reason, count in reasons.items()
                    )
                )
        lines += ["", "**Stages**", ""]
        lines += [
            f"- {stage} : {duration}s"
            for stage, duration in sorted(result.trace.stages.items())
        ]
        if result.trace.pages_failed:
            lines += ["", "**Failed pages**", ""]
            lines += [
                f"- {e.get('url', '')} — {e.get('error', '')}"
                for e in result.trace.pages_failed
            ]
        if result.search_id:
            lines += ["", f"**Search ID**: `{result.search_id}`"]
        return "\n".join(lines)

    @staticmethod
    def _failure_markdown(orchestrator, request, started: float) -> str:
        """Trace partielle d'une recherche interrompue par une exception.

        L'orchestrateur publie sa trace au fil du pipeline
        (``last_trace``) : on affiche les étapes atteintes, les requêtes déjà
        lancées et les pages en échec, plutôt que de laisser l'onglet muet.
        """
        trace = getattr(orchestrator, "last_trace", None)
        lines = [
            f"**Request**: profile `{request.profile}`, sources "
            f"{', '.join(request.sources) or '—'}, deadline "
            f"{request.options.deadline_s} s",
            f"**Elapsed**: {round(time.monotonic() - started, 1)} s",
        ]
        if trace is not None:
            if trace.queries:
                lines += ["", "**Queries executed**", ""]
                lines += [f"- `{q}`" for q in trace.queries[:10]]
            if trace.stages:
                lines += ["", "**Stages reached**", ""]
                lines += [
                    f"- {stage} : {duration}s"
                    for stage, duration in sorted(trace.stages.items())
                ]
            if trace.pages_failed:
                lines += ["", "**Failed pages**", ""]
                lines += [
                    f"- {item.get('url', '')} — {item.get('error', '')}"
                    for item in trace.pages_failed[:10]
                ]
        return "\n".join(lines)

    @staticmethod
    def _exports(result) -> tuple[str, str]:
        """Écrit les exports Markdown et JSON, retourne leurs chemins."""
        directory = exports_directory()
        os.makedirs(directory, exist_ok=True)
        stem = result.search_id or "result"
        json_path = os.path.join(directory, f"{stem}.json")
        md_path = os.path.join(directory, f"{stem}.md")
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(
                result.model_dump(mode="json"), handle, ensure_ascii=False, indent=2
            )
        lines = [
            "# Unified search — result",
            "",
            f"Search ID: `{result.search_id}`",
            "",
            "## Answer",
            "",
            result.answer or "_(no answer)_",
            "",
            "## Claims",
            "",
        ]
        for claim in result.claims:
            lines.append(
                f"- [{claim.type}/{claim.confidence}] {claim.text} "
                f"({claim.verification}, evidence: "
                f"{', '.join(claim.evidence) or '—'})"
            )
        if not result.claims:
            lines.append("_none_")
        lines += ["", "## Sources", ""]
        for passage in result.passages:
            where = passage.url or passage.source
            lines.append(f"- `{passage.id}` ({passage.kind}) — {where}")
        if result.missing:
            lines += ["", "## Missing information", ""]
            lines += [f"- {item}" for item in result.missing]
        with open(md_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        return md_path, json_path

    # ------------------------------------------------- plan sel_LLM du brief
    @staticmethod
    def _plan_outputs(plan: ResearchPlan) -> tuple:
        """Écrit un plan dans les quatre champs qu'il alimente."""
        return (
            gr.update(value=plan.keyword_text()),
            gr.update(value=plan.lang),
            gr.update(value=plan.freshness or ""),
            gr.update(value=plan.categories),
        )

    @staticmethod
    def _apply_plan_to(
        plan: ResearchPlan,
        keyword_sets: list[list[str]],
        lang: list[str],
        freshness: str,
        categories: list[str],
    ) -> tuple[list[list[str]], list[str], str, list[str], tuple]:
        """Applique le plan aux seuls champs laissés vides.

        Le plan ne remplace rien d'explicite (même règle que les curseurs face
        au profil) : mot-clés tapés, langues cochées, fraîcheur choisie et
        catégorie autre que « general » gardent la main. La valeur par défaut
        « general » est traitée comme un champ vide, puisqu'elle n'ajoute aucun
        moteur à SearXNG.

        Retourne les valeurs retenues et les mises à jour d'interface (neutres
        pour un champ déjà renseigné) : l'utilisateur voit les requêtes
        réellement utilisées.
        """
        updates: list = [gr.update()] * 4
        if not keyword_sets:
            keyword_sets = plan.keyword_sets
            updates[0] = gr.update(value=plan.keyword_text())
        if not lang and plan.lang:
            lang = plan.lang
            updates[1] = gr.update(value=plan.lang)
        if not freshness and plan.freshness:
            freshness = plan.freshness
            updates[2] = gr.update(value=plan.freshness)
        if plan.categories and not [c for c in categories if c != "general"]:
            categories = plan.categories
            updates[3] = gr.update(value=plan.categories)
        return keyword_sets, lang, freshness, categories, tuple(updates)

    async def _plan_preview(
        self,
        brief,
        llm2_name,
        llm2_preset,
        llm2_fb1_provider,
        llm2_fb1_model,
        llm2_fb2_provider,
        llm2_fb2_model,
        user_id,
        progress=gr.Progress(),
    ):
        """sel_LLM planifie la recherche et écrit le plan dans les champs.

        Contrairement au lancement (qui ne remplit que les vides), les quatre
        champs sont **remplacés** : l'utilisateur relit le plan et le corrige
        avant de lancer.
        """
        brief = (brief or "").strip()
        if len(brief) < 10:
            gr.Warning("The brief is required (at least 10 characters).")
            return (gr.update(), gr.update(), gr.update(), gr.update(), "")
        try:
            from ktem.brained_search_bridge import get_orchestrator

            orchestrator = get_orchestrator(self._app, user_id)
        except Exception as e:
            gr.Warning("Orchestrator unavailable: " + str(e))
            return (gr.update(), gr.update(), gr.update(), gr.update(), "")
        progress(0.3, desc="sel_LLM is planning the search from the brief...")
        plan, plan_error = await plan_research(
            orchestrator.resolve_llm2(
                llm2_name or None,
                _fallback_specs(
                    (llm2_fb1_provider, llm2_fb1_model),
                    (llm2_fb2_provider, llm2_fb2_model),
                ),
                # preset choisi : même niveau de raisonnement et même plafond
                # de sortie que la présélection qui suivra
                settings_of(get_preset(self.sel_llm_presets, llm2_preset)),
            ),
            brief,
            timeout_s=float(orchestrator.config.plan_timeout_s),
        )
        if plan is None:
            gr.Warning(
                "sel_LLM could not plan the search (" + plan_error + "): type "
                "the keyword sets yourself."
            )
            return (gr.update(), gr.update(), gr.update(), gr.update(), "")
        return (*self._plan_outputs(plan), f"**Plan (sel_LLM)** — {plan.summary()}")

    def _record_feedback(self, verdict, search_id, comment="", profile="") -> str:
        """Enregistre l'avis 👍/👎 de l'utilisateur sur la dernière recherche.

        C'est un geste **humain** : l'agent d'optimisation lit ces avis mais ne
        peut pas les écrire (sinon il s'attribuerait un 👍). L'avis est rattaché
        au ``search_id``, donc à la ligne de journal correspondante. Le profil
        effectif de la recherche (``self.profile``) est transmis normalisé (un
        nom d'outil ``brained_search`` devient ``balanced``) : il permet de
        croiser la pertinence avec le réglage qui l'a servie.
        """
        target = str(search_id or "").strip()
        if not target:
            return "Run a search first: feedback attaches to its ID."
        try:
            entry = optimizer_kit.record_search_feedback(
                target,
                verdict,
                comment=comment,
                profile=resolve_profile(str(profile or "")),
            )
        except Exception as exc:  # noqa: BLE001 - l'interface affiche, elle ne lève pas
            return f"❌ Feedback not saved: {type(exc).__name__}: {exc}"
        label = "👍 useful" if entry.get("verdict") == "good" else "👎 not useful"
        return (
            f"Feedback saved for `{target}` : **{label}**. "
            "Il est lu par l'agent d**. It is read by the optimization agent, never written by it."
        )

    def _feedback_good(self, search_id, comment, profile="") -> str:
        return self._record_feedback("good", search_id, comment, profile)

    def _feedback_bad(self, search_id, comment, profile="") -> str:
        return self._record_feedback("bad", search_id, comment, profile)

    def _add_to_benchmark(self, search_id, brief, profile="", sources=None) -> str:
        """Ajoute la dernière recherche au banc d'essai (« ➕ Add to benchmark »).

        Le brief réellement posé rejoint les cas de référence : une question
        qui vaut la peine d'être notée vaut la peine d'être mesurée. Le profil
        et les sources sont normalisés comme ``benchmark._clean_case`` les
        attend ; un brief inutilisable rend un message, sans jamais casser
        l'interface.
        """
        target = str(search_id or "").strip()
        if not target:
            return "Run a search first: that is what gets benchmarked."
        text = " ".join(str(brief or "").split())
        if len(text) < 10:
            return "The brief is too short (at least 10 characters): it cannot be benchmarked as is."
        sources_raw = ",".join(str(item).strip() for item in (sources or [])).lower()
        sources_raw = ",".join(part for part in sources_raw.split(",") if part)
        case: dict[str, Any] = {
            "brief": text,
            "category": "utilisateur",
            "profile": resolve_profile(str(profile or "")),
        }
        if sources_raw in ("rag", "web", "rag,web"):
            case["sources"] = sources_raw
        try:
            outcome = optimizer_kit.add_benchmark_case(case)
        except Exception as exc:  # noqa: BLE001 - l'interface affiche, elle ne lève pas
            return f"❌ Failed to add to benchmark: {type(exc).__name__}: {exc}"
        case_id = (outcome.get("case") or {}).get("id") or "?"
        return (
            f"➖ **{case_id}** added to the benchmark. It will join the next "
            "run (`run_benchmark`)."
        )

    async def _run(
        self,
        brief,
        keyword_raw,
        auto_plan,
        sources,
        profile,
        collections,
        llm1_name,
        llm2_name,
        llm2_preset,
        llm1_fb1_provider,
        llm1_fb1_model,
        llm1_fb2_provider,
        llm1_fb2_model,
        llm2_fb1_provider,
        llm2_fb1_model,
        llm2_fb2_provider,
        llm2_fb2_model,
        max_urls,
        max_passages,
        max_tokens,
        freshness,
        lang,
        deadline,
        output,
        verify,
        semantic,
        strict,
        robots,
        use_llm2,
        results_per_query,
        query_variants,
        rag_top_k,
        second_pass,
        max_urls_per_domain,
        max_passages_per_url,
        page_timeout,
        max_page_bytes,
        use_jina,
        jina_api_key,
        ignore_cache,
        engines,
        categories,
        safesearch,
        langsearch_enabled,
        langsearch_api_key,
        langsearch_count,
        langsearch_freshness,
        langsearch_text,
        langsearch_text_chars,
        langsearch_timeout,
        anysearch_enabled,
        anysearch_api_key,
        parallel_enabled,
        quota_mode,
        authority_mode,
        authority_country,
        decodo_enabled,
        decodo_api_key,
        decodo_timeout,
        keenable_enabled,
        keenable_api_key,
        keenable_timeout,
        brightdata_enabled,
        brightdata_api_key,
        brightdata_zone,
        brightdata_timeout,
        reefapi_enabled,
        reefapi_api_key,
        reefapi_engine,
        reefapi_timeout,
        llm1_timeout,
        llm2_timeout,
        use_reranker,
        reranker_name,
        user_id,
        progress=gr.Progress(),
    ):
        empty: tuple = (
            # ``""`` et non ``[]`` pour l'answer (gr.Markdown) : Gradio appelle
            # ``expandtabs`` sur la valeur, donc une liste levait AttributeError
            # et la mise à jour d'erreur — y compris la purge du bloc plugin —
            # n'arrivait jamais jusqu'au composant.
            "",
            "",
            [],
            "",
            [],
            [],
            None,
            None,
            "",
            None,
            None,
            None,
            None,
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            "",
            "",
        )

        # validation précoce : remonte les problèmes avant l'appel au modèle
        brief = (brief or "").strip()
        if len(brief) < 10:
            gr.Warning("The brief is required (at least 10 characters).")
            return ("❌ Brief too short (10 characters minimum).",) + empty[1:]

        # replis configurés dans l'onglet (fournisseur + nom précis du modèle)
        llm1_fallbacks = _fallback_specs(
            (llm1_fb1_provider, llm1_fb1_model), (llm1_fb2_provider, llm1_fb2_model)
        )
        llm2_fallbacks = _fallback_specs(
            (llm2_fb1_provider, llm2_fb1_model), (llm2_fb2_provider, llm2_fb2_model)
        )
        # preset de sel_LLM : le menu ne porte qu'un nom, le fichier porte la
        # taille du modèle, les instructions ajoutées devant le prompt de
        # présélection, le niveau de raisonnement et les plafonds de tokens
        sel_preset = get_preset(self.sel_llm_presets, llm2_preset)
        sel_settings = settings_of(sel_preset)

        progress(0.05, desc="Preparing the orchestrator...")
        try:
            from ktem.brained_search_bridge import get_orchestrator

            orchestrator = get_orchestrator(self._app, user_id)
        except Exception as e:
            return ("❌ Orchestrator unavailable: " + str(e),) + empty[1:]

        # la recherche LangSearch est parallèle : sans clé elle est ignorée,
        # autant le dire plutôt que de laisser croire qu'elle a tourné
        if langsearch_enabled and not (
            (langsearch_api_key or "").strip() or orchestrator.config.langsearch_api_key
        ):
            gr.Warning(
                "LangSearch has no API key: the parallel search is skipped "
                "(paste the key in “LangSearch API key” or set "
                "LANGSEARCH_API_KEY). SearXNG alone is queried."
            )
        # AnySearch : sans clé il est ignoré (l'API ne rend que quelques
        # requêtes anonymes par jour), et le domaine vertical n'est pas
        # interrogé du tout
        if anysearch_enabled and not (
            (anysearch_api_key or "").strip() or orchestrator.config.anysearch_api_key
        ):
            gr.Warning(
                "AnySearch has no API key: the vertical index is skipped "
                "(paste the key in “AnySearch API key” or set "
                "BRAINED_ANYSEARCH_API_KEY)."
            )
        # créneau payant : sans clé Decodo il ne part pas, et le premier
        # ensemble de mots-clés reste sur SearXNG (ou passe à ReefAPI)
        if decodo_enabled and not (
            (decodo_api_key or "").strip() or orchestrator.config.decodo_api_key
        ):
            gr.Warning(
                "Decodo: API key missing, the first keyword set is served by "
                "ReefAPI (when configured) or SearXNG alone (fill in “Decodo "
                "API key” or set DECODO_API_KEY / DECODO)."
            )
        # canal chinois : sans clé ni zone il ne part pas, l'ensemble chinois
        # n'est alors pas payé du tout
        if brightdata_enabled and not (
            ((brightdata_api_key or "").strip() and (brightdata_zone or "").strip())
            or (
                orchestrator.config.brightdata_api_key
                and orchestrator.config.brightdata_zone
            )
        ):
            gr.Warning(
                "Bright Data / Baidu: API key or zone missing, the Chinese "
                "keyword set is not searched at all (fill in “Bright Data API "
                "key”/“zone” or set BRAINED_BRIGHTDATA_API_KEY / "
                "BRAINED_BRIGHTDATA_ZONE)."
            )

        # ReefAPI : sans clé il ne part pas, et un échec de Decodo n'a pas de
        # relais — le premier ensemble reste sur SearXNG (ou LangSearch)
        if reefapi_enabled and not (
            (reefapi_api_key or "").strip() or orchestrator.config.reefapi_api_key
        ):
            gr.Warning(
                "ReefAPI: API key missing, a failed Decodo call has no relay "
                "and the first keyword set falls back to SearXNG (or "
                "LangSearch) alone (fill in “ReefAPI key” or set "
                "BRAINED_REEFAPI_API_KEY)."
            )

        keyword_sets, keyword_warnings = parse_keyword_sets(keyword_raw)
        for warning in keyword_warnings:
            gr.Warning(warning)
        # une requête SearXNG par langue : la sélection est bornée ici aussi,
        # au cas où elle aurait été remplie sans passer par l'interface
        lang, lang_warning = limit_languages(lang)
        if lang_warning:
            gr.Warning(lang_warning)
        if not sources:
            gr.Warning("No source checked: 'rag' and 'web' will be used.")
            sources = ["rag", "web"]

        # plan déduit du brief par sel_LLM (onglet de l'interface seulement : le
        # serveur MCP reçoit toujours des mots-clés explicites). Il ne remplit
        # que les champs laissés vides, et la recherche part sans lui s'il
        # échoue.
        plan = None
        plan_updates: tuple = (gr.update(),) * 4
        if auto_plan:
            progress(0.1, desc="sel_LLM is planning the search from the brief...")
            plan, plan_error = await plan_research(
                orchestrator.resolve_llm2(
                    llm2_name or None, llm2_fallbacks, sel_settings
                ),
                brief,
                # budget propre au plan (BRAINED_PLAN_TIMEOUT_S, 45 s) : le
                # curseur « sel_LLM timeout » borne l'usage *pendant* la recherche
                timeout_s=float(orchestrator.config.plan_timeout_s),
            )
            if plan is None:
                gr.Warning(
                    "sel_LLM could not plan the search (" + plan_error + "): the "
                    "keyword sets must be typed in."
                )
            else:
                (
                    keyword_sets,
                    lang,
                    freshness,
                    categories,
                    plan_updates,
                ) = self._apply_plan_to(plan, keyword_sets, lang, freshness, categories)
        if not keyword_sets:
            gr.Warning(
                "Enter at least one keyword set (one per line), or let sel_LLM "
                "plan the search from the brief."
            )
            return ("❌ No keyword set entered.",) + empty[1:]
        # le profil borne les ensembles de mots-clés comme l'outil équivalent
        keyword_sets, sets_warning = limit_profile_keyword_sets(keyword_sets, profile)
        if sets_warning:
            gr.Warning(sets_warning)
        # les variantes de requêtes n'existent que pour deep_brained_search :
        # le curseur est verrouillé ailleurs, mais un réglage chargé depuis un
        # fichier pourrait quand même porter une valeur — elle n'est pas lue
        if resolve_profile(profile) != "extended":
            query_variants = 0

        def _csv(value: str) -> list[str]:
            return [
                item.strip().lstrip(".")
                for item in (value or "").split(",")
                if item.strip()
            ]

        try:
            options = SearchOptions(
                freshness=freshness or None,
                lang=list(lang or []),
                max_urls=int(max_urls),
                max_passages=int(max_passages),
                max_tokens=int(max_tokens),
                deadline_s=float(deadline),
                output=output,
                # domaines : plus de champs dans l'onglet (les outils MCP les
                # gardent) — la requête n'en impose aucun. Le modèle attend une
                # liste (``None`` est refusé par ``SearchOptions``) : liste vide.
                include_domains=[],
                exclude_domains=[],
                verify_citations=bool(verify),
                semantic_verify=bool(semantic),
                strict_citations=bool(strict),
                respect_robots=bool(robots),
                use_llm2=bool(use_llm2),
                # preset de sel_LLM (fichier saves/sel_LLM/presets.json) : la
                # taille du modèle et ses réglages d'appel voyagent avec la
                # requête, comme les autres curseurs de l'onglet
                llm2_size=sel_preset.size,
                llm2_system_prompt=sel_preset.system_prompt or None,
                llm2_reasoning=sel_preset.normalized_reasoning or None,
                llm2_max_input_tokens=sel_preset.max_input_tokens,
                llm2_max_output_tokens=sel_preset.max_output_tokens,
                llm2_temperature=sel_preset.temperature,
                results_per_query=int(results_per_query),
                query_variants=int(query_variants),
                rag_top_k=int(rag_top_k),
                second_pass=bool(second_pass),
                max_urls_per_domain=int(max_urls_per_domain),
                max_passages_per_url=int(max_passages_per_url),
                page_timeout_s=float(page_timeout),
                max_page_bytes=int(max_page_bytes),
                use_jina_fallback=bool(use_jina),
                jina_api_key=(jina_api_key or "").strip() or None,
                use_cache=not bool(ignore_cache),
                engines=_csv(engines) or None,
                # sélection multiple : la validation normalise (casse, espaces,
                # doublons) et accepte « cat1,cat2 » dans une seule valeur
                categories=list(categories or []),
                safesearch=safesearch or None,
                langsearch_enabled=bool(langsearch_enabled),
                langsearch_api_key=(langsearch_api_key or "").strip() or None,
                langsearch_count=(
                    int(langsearch_count) if langsearch_enabled else None
                ),
                langsearch_freshness=(langsearch_freshness or None),
                # 0 = extraits : le mode texte n'est envoyé que s'il est coché
                langsearch_text_max_chars=(
                    int(langsearch_text_chars) if langsearch_text else 0
                ),
                langsearch_timeout_s=(
                    float(langsearch_timeout) if langsearch_enabled else None
                ),
                anysearch_enabled=bool(anysearch_enabled),
                anysearch_api_key=(anysearch_api_key or "").strip() or None,
                parallel_enabled=bool(parallel_enabled),
                quota_mode=quota_mode,
                authority_mode=authority_mode,
                authority_country=authority_country,
                decodo_enabled=bool(decodo_enabled),
                decodo_api_key=(decodo_api_key or "").strip() or None,
                decodo_timeout_s=(float(decodo_timeout) if decodo_enabled else None),
                keenable_enabled=bool(keenable_enabled),
                keenable_api_key=(keenable_api_key or "").strip() or None,
                keenable_timeout_s=(
                    float(keenable_timeout) if keenable_enabled else None
                ),
                brightdata_enabled=bool(brightdata_enabled),
                brightdata_api_key=(brightdata_api_key or "").strip() or None,
                brightdata_zone=(brightdata_zone or "").strip() or None,
                brightdata_timeout_s=(
                    float(brightdata_timeout) if brightdata_enabled else None
                ),
                reefapi_enabled=bool(reefapi_enabled),
                reefapi_api_key=(reefapi_api_key or "").strip() or None,
                reefapi_engine=(reefapi_engine or "").strip() or None,
                reefapi_timeout_s=(float(reefapi_timeout) if reefapi_enabled else None),
                llm1_timeout_s=float(llm1_timeout),
                llm2_timeout_s=float(llm2_timeout),
                use_reranker=bool(use_reranker),
                reranker_name=reranker_name or None,
            )
            request = SearchRequest(
                brief=brief,
                keyword_sets=keyword_sets,
                collections=list(collections or []),
                sources=list(sources),
                profile=profile,
                llm1_name=llm1_name or None,
                llm2_name=llm2_name or None,
                llm1_fallbacks=llm1_fallbacks,
                llm2_fallbacks=llm2_fallbacks,
                options=options,
            )
        except Exception as e:
            gr.Warning(f"Invalid request: {e}")
            return ("❌ Invalid request: " + str(e),) + empty[1:]

        progress(0.3, desc="RAG + Web search, URL preselection, scraping...")
        started = time.monotonic()
        try:
            result = await orchestrator.research(request)
        except Exception as e:
            # sans ce garde-fou, l'exception remontait à Gradio : l'onglet
            # restait muet et la recherche perdue
            logger.exception("Recherche unifiée en échec (onglet)")
            gr.Warning(f"Search failed: {e}")
            return (
                "❌ Search failed: "
                + f"{type(e).__name__}: {e}\n\n"
                + self._failure_markdown(orchestrator, request, started),
            ) + empty[1:]
        progress(0.9, desc="Formatting the results...")

        claims_rows = [
            [
                c.text,
                c.type,
                c.confidence,
                ", ".join(c.evidence),
                c.verification,
            ]
            for c in result.claims
        ]
        passage_rows = [
            [
                p.id,
                (
                    "RAG"
                    if p.kind == "rag"
                    else ("Web (memory)" if (p.metadata or {}).get("memory") else "Web")
                ),
                p.source,
                p.page_label or "",
                p.date or "",
                round(p.rerank_score, 3),
                p.text[:200] + ("…" if len(p.text) > 200 else ""),
            ]
            for p in result.passages
        ]
        rejected_rows = _rejected_rows(result.trace.urls_rejected)
        stages = ", ".join(f"{k}={v}s" for k, v in sorted(result.trace.stages.items()))
        status = (
            f"✅ Finished in {result.trace.duration_s}s"
            + (f" ({stages})" if stages else "")
            + f" — {len(result.passages)} passages, "
            f"{len(result.claims)} claims, "
            f"{len(result.trace.urls_selected)} URLs selected"
            + (
                f" ({len(result.trace.urls_reserve)} reserve used)"
                if result.trace.urls_reserve
                else ""
            )
            + f", {len(result.partial_errors)} partial error(s)"
        )
        if plan is not None:
            status += f"\n\n**Plan (sel_LLM)** — {plan.summary()}"
        export_md: str | None
        export_json: str | None
        try:
            export_md, export_json = self._exports(result)
        except Exception as e:  # pragma: no cover - écriture disque
            logger.warning("export indisponible: %s", e)
            export_md = export_json = None
        # résultats des plugins de cible « output » : un bloc replié par plugin,
        # ajouté à part de la réponse et de la trace (métadonnées de
        # fonctionnement). Fonction de module, pour que les pages factices des
        # tests n'aient pas à porter la méthode.
        try:
            plugin_block = plugin_results_html(
                getattr(result, "plugin_results", {}) or {}
            )
        except Exception:
            # un bug de rendu ne doit jamais faire perdre la réponse
            logger.warning("plugin results could not be rendered", exc_info=True)
            plugin_block = ""
        # extraits du fournisseur Parallel (recherche sans synthèse) : même
        # bloc, à part de la réponse et des passages (4.md §4.43)
        try:
            plugin_block += external_results_html(
                "Parallel", getattr(result, "parallel_results", {}) or {}
            )
        except Exception:
            logger.warning("parallel results could not be rendered", exc_info=True)
        return (
            status,
            result.answer or "(no answer)",
            claims_rows,
            self._sources_markdown(result.passages),
            passage_rows,
            rejected_rows,
            [c.model_dump() for c in result.contradictions],
            result.missing,
            self._details_markdown(result),
            [e.model_dump() for e in result.partial_errors],
            result.trace.model_dump(mode="json"),
            export_md,
            export_json,
            *plan_updates,
            plugin_block,
            result.search_id,
        )
