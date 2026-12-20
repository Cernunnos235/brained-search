import os
from importlib.metadata import version
from inspect import currentframe, getframeinfo
from pathlib import Path

from brained_search.config import DEFAULT_LLM_ATTEMPT_TIMEOUT_S
from decouple import config
from ktem.utils.lang import SUPPORTED_LANGUAGE_MAP
from theflow.settings.default import *  # noqa

cur_frame = currentframe()
if cur_frame is None:
    raise ValueError("Cannot get the current frame.")
this_file = getframeinfo(cur_frame).filename
this_dir = Path(this_file).parent

# change this if your app use a different name
KH_PACKAGE_NAME = "kotaemon_app"

# Nom affiché dans l'interface (titre de l'onglet du navigateur, accueil de
# connexion, première configuration, libellé du chat).
KH_APP_NAME = config("KH_APP_NAME", default="Brained Search")

KH_APP_VERSION = config("KH_APP_VERSION", None)
if not KH_APP_VERSION:
    try:
        # Caution: This might produce the wrong version
        # https://stackoverflow.com/a/59533071
        KH_APP_VERSION = version(KH_PACKAGE_NAME)
    except Exception:
        KH_APP_VERSION = "local"

KH_GRADIO_SHARE = config("KH_GRADIO_SHARE", default=False, cast=bool)
KH_ENABLE_FIRST_SETUP = config("KH_ENABLE_FIRST_SETUP", default=True, cast=bool)
KH_DEMO_MODE = config("KH_DEMO_MODE", default=False, cast=bool)
KH_OLLAMA_URL = config("KH_OLLAMA_URL", default="http://localhost:11434/v1/")

# App can be ran from anywhere and it's not trivial to decide where to store app data.
# So let's use the same directory as the flowsetting.py file.
KH_APP_DATA_DIR = this_dir / "ktem_app_data"
KH_APP_DATA_EXISTS = KH_APP_DATA_DIR.exists()
KH_APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
# Le paquet brained_search ne lit pas ce fichier : le dossier de données est
# donc publié dans l'environnement pour qu'il calcule les mêmes chemins que
# l'application — racine par défaut des plugins, « saves/plugins » à côté.
# Une variable de déploiement déjà posée reste prioritaire.
os.environ.setdefault("KH_APP_DATA_DIR", str(KH_APP_DATA_DIR))

# Dossier des sauvegardes JSON par partie de l'appli (ktem.saves) : chaque
# bouton « Save to file » y écrit son fichier, et le champ de l'onglet
# « Unified search » accepte aussi des chemins absolus. Vide = dossier par
# défaut, « <racine du dépôt>/saves ».
BRAINED_SAVES_DIR = config("BRAINED_SAVES_DIR", default="")
if BRAINED_SAVES_DIR:
    # Les plugins de pipeline vivent eux aussi sous « saves/ » (racine des
    # plugins et ``pipeline_plugins.json``). Ceux-là sont résolus par le paquet
    # brained_search, qui ne lit pas ce fichier : la variable est donc posée
    # dans l'environnement pour qu'il trouve le même dossier.
    os.environ.setdefault("BRAINED_SAVES_DIR", str(BRAINED_SAVES_DIR))

# User data directory
KH_USER_DATA_DIR = KH_APP_DATA_DIR / "user_data"
KH_USER_DATA_DIR.mkdir(parents=True, exist_ok=True)

# markdown output directory
KH_MARKDOWN_OUTPUT_DIR = KH_APP_DATA_DIR / "markdown_cache_dir"
KH_MARKDOWN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# chunks output directory
KH_CHUNKS_OUTPUT_DIR = KH_APP_DATA_DIR / "chunks_cache_dir"
KH_CHUNKS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# File index pipeline (developer overrides; end users can also set these in
# the index UI: reader mode, splitter mode, business schema, relevance threshold)
# ---------------------------------------------------------------------------
# Splitter used for file indexing: "token" (fixed-size chunks, cheap) or
# "semantic" (structure- and page-aware chunks that keep related content
# such as symptom/cause/diagnostic/solution together, even across pages).
# FILE_INDEX_PIPELINE_SPLITTER_MODE = "semantic"
# FILE_INDEX_PIPELINE_SPLITTER_CHUNK_SIZE = 1024
# FILE_INDEX_PIPELINE_SPLITTER_CHUNK_OVERLAP = 256

# zip output directory
KH_ZIP_OUTPUT_DIR = KH_APP_DATA_DIR / "zip_cache_dir"
KH_ZIP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# zip input directory
KH_ZIP_INPUT_DIR = KH_APP_DATA_DIR / "zip_cache_dir_in"
KH_ZIP_INPUT_DIR.mkdir(parents=True, exist_ok=True)

# HF models can be big, let's store them in the app data directory so that it's easier
# for users to manage their storage.
# ref: https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache
os.environ["HF_HOME"] = str(KH_APP_DATA_DIR / "huggingface")
os.environ["HF_HUB_CACHE"] = str(KH_APP_DATA_DIR / "huggingface")

# doc directory
KH_DOC_DIR = this_dir / "docs"

KH_MODE = "dev"
KH_SSO_ENABLED = config("KH_SSO_ENABLED", default=False, cast=bool)

KH_FEATURE_CHAT_SUGGESTION = config(
    "KH_FEATURE_CHAT_SUGGESTION", default=False, cast=bool
)
KH_FEATURE_USER_MANAGEMENT = config(
    "KH_FEATURE_USER_MANAGEMENT", default=True, cast=bool
)
KH_USER_CAN_SEE_PUBLIC = None
KH_FEATURE_USER_MANAGEMENT_ADMIN = str(
    config("KH_FEATURE_USER_MANAGEMENT_ADMIN", default="admin")
)
KH_FEATURE_USER_MANAGEMENT_PASSWORD = str(
    config("KH_FEATURE_USER_MANAGEMENT_PASSWORD", default="admin")
)
KH_ENABLE_ALEMBIC = False
KH_DATABASE = f"sqlite:///{KH_USER_DATA_DIR / 'sql.db'}"
KH_FILESTORAGE_PATH = str(KH_USER_DATA_DIR / "files")
# Recherche Web unique (@WebSearch du chat) : SearXNG, le même fournisseur
# que la recherche unifiée brained_search.
KH_WEB_SEARCH_BACKEND = (
    "kotaemon.indices.retrievers.searxng_web_search.WebSearch"
    # "kotaemon.indices.retrievers.jina_web_search.WebSearch"
)

KH_DOCSTORE = {
    # "__type__": "kotaemon.storages.ElasticsearchDocumentStore",
    # "__type__": "kotaemon.storages.SimpleFileDocumentStore",
    "__type__": "kotaemon.storages.LanceDBDocumentStore",
    "path": str(KH_USER_DATA_DIR / "docstore"),
}
KH_VECTORSTORE = {
    # "__type__": "kotaemon.storages.LanceDBVectorStore",
    "__type__": "kotaemon.storages.ChromaVectorStore",
    # "__type__": "kotaemon.storages.MilvusVectorStore",
    # "__type__": "kotaemon.storages.QdrantVectorStore",
    "path": str(KH_USER_DATA_DIR / "vectorstore"),
}
KH_LLMS = {}
KH_EMBEDDINGS = {}
KH_RERANKINGS = {}

# Le nom de chaque entrée du pool est le **nom précis du modèle** (ex.
# « nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free », « kimi-k3.1-pro ») :
# c'est ce nom qui s'affiche dans tous les menus (agents du chat, recherche
# unifiée, Resources, réglages des collections) et qui sert d'identifiant dans
# les réglages et les variables BRAINED_LLM1_NAME / etc. Un même modèle servi
# par deux fournisseurs reçoit le libellé du fournisseur entre parenthèses pour
# le distinguer (voir ``_p``).
# Les installations existantes sont migrées au démarrage via KH_POOL_RENAMES
# (voir plus bas) : ancien nom du pool -> nom du modèle, sans suppression ni
# perte des réglages, et les anciens noms (fournisseur seul, puis étiquette
# préfixée « or- », « lgw- »…) restent acceptés lors des sélections.

# Noms précis des modèles, lus une seule fois (les entrées du pool et la carte
# de renommage KH_POOL_RENAMES utilisent les mêmes valeurs).
_AZURE_CHAT_DEPLOYMENT = config("AZURE_OPENAI_CHAT_DEPLOYMENT", default="")
_AZURE_EMBEDDINGS_DEPLOYMENT = config("AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT", default="")
_OPENAI_CHAT_MODEL = config("OPENAI_CHAT_MODEL", default="gpt-luna")
_OPENAI_EMBEDDINGS_MODEL = config(
    "OPENAI_EMBEDDINGS_MODEL", default="text-embedding-3-large"
)
_LOCAL_MODEL = config("LOCAL_MODEL", default="qwen4:8b")
_LOCAL_MODEL_EMBEDDINGS = config("LOCAL_MODEL_EMBEDDINGS", default="nomic-embed-text")
_LOCAL_EMBEDDINGS_MODEL = config(
    "LOCAL_EMBEDDINGS_MODEL",
    default="onnx-community/harrier-oss-v1-270m-ONNX",
)
_FAST_EMBED_MODEL = config("FAST_EMBED_MODEL", default="BAAI/bge-base-en-v1.5")
_ANTHROPIC_CHAT_MODEL = config("ANTHROPIC_CHAT_MODEL", default="claude-sonnet-5.5")
# Modèle Anthropic léger (Haiku), proposé comme LLM1 de la recherche unifiée.
_ANTHROPIC_HAIKU_MODEL = config("ANTHROPIC_HAIKU_MODEL", default="claude-haiku-4.5")
_GOOGLE_CHAT_MODEL = config("GOOGLE_CHAT_MODEL", default="gemini-3.8-flash")
# LLM2 (présélection d'URL) : un modèle Google distinct du LLM1 de synthèse.
_GOOGLE_LLM2_MODEL = config("GOOGLE_LLM2_MODEL", default="gemini-3.5-flash-lite")
_GOOGLE_EMBEDDINGS_MODEL = config(
    "GOOGLE_EMBEDDINGS_MODEL", default="gemini-embedding-001"
)
_MISTRAL_CHAT_MODEL = config("MISTRAL_CHAT_MODEL", default="mistral-small-latest")
_DEEPSEEK_CHAT_MODEL = config("DEEPSEEK_CHAT_MODEL", default="deepseek-chat")
_DEEPSEEK_REASONER_MODEL = config(
    "DEEPSEEK_REASONER_MODEL", default="deepseek-reasoner"
)
_ZAI_CHAT_MODEL = config("ZAI_CHAT_MODEL", default="glm-4.6")
_KIMI_CHAT_MODEL = config("KIMI_CHAT_MODEL", default="kimi-k2-0905-preview")
_OPENROUTER_FLASH_MODEL = config(
    "OPENROUTER_FLASH_MODEL",
    default="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
)
# LLM1 (synthèse de la recherche unifiée) : modèle OpenRouter par défaut, puis
# deux replis en cascade chez le même fournisseur. Le défaut doit être un slug
# **effectivement servi** : un modèle retiré (particle-ai/particle-1:free est
# passé payant, baidu/ernie-5.5-flash-preview:free a disparu du catalogue le
# 2026-12-11, mistralai/mistral-small-3.2-24b-instruct répond 404 « no provider
# serves this model ») laisse la cascade enchaîner des modèles muets et épuise
# la deadline de synthèse (mesuré : plus de réponse du tout).
#
# Mesuré le 2026-12-11 sur le prompt de synthèse du dépôt (5 passages,
# 3,1 k caractères, plafond de sortie à 900 jetons) :
#
# | modèle                                              | délai   | sortie         |
# | --------------------------------------------------- | ------- | -------------- |
# | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free   | 10,7 s  | JSON valide    |
# | nvidia/nemotron-3-ultra-550b-a55b:free               | 33,9 s  | JSON valide    |
# | nvidia/nemotron-3.5-super-vl:free                    | 9,4 s   | **vide** (900 jetons de raisonnement, `finish_reason: length`) |
# | recursive/flint-v1.1:free, nemotron-3.5-lightning    | 14-32 s | **vide** (idem) |
# | google/gemma-4-31b-it:free, meta/muse-ember-1.1:free | < 1 s   | 429 « rate-limited upstream » |
#
# Le petit modèle libre est donc le défaut : il rend un JSON complet en 10,7 s,
# dans les 33 s que `balanced` réserve à la synthèse (4.md §4.29). Les deux
# replis ont changé le 2026-12-20 (le gros nemotron et le modèle à très grand
# contexte ont quitté le catalogue utile) : `prime-intellect/intellect-4:free`
# puis `z-ai/glm-5.3:free`. Le tableau ci-dessus reste l'historique de la mesure
# du 2026-12-11.
_OPENROUTER_LLM1_MODEL = config(
    "OPENROUTER_LLM1_MODEL",
    default="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
)
_OPENROUTER_LLM1_FALLBACK1_MODEL = config(
    "OPENROUTER_LLM1_FALLBACK1_MODEL",
    default="prime-intellect/intellect-4:free",
)
_OPENROUTER_LLM1_FALLBACK2_MODEL = config(
    "OPENROUTER_LLM1_FALLBACK2_MODEL",
    default="z-ai/glm-5.3:free",
)
# LLM2 (présélection des URL de la recherche unifiée) : modèle OpenRouter
# dédié, puis deux replis en cascade chez le même fournisseur. Depuis
# 2026-12-20 : défaut `nvidia/nemotron-3.5-super-vl:free` (mesuré à ~0,9 s avec
# `reasoning: {"enabled": false}`, preset actif `lfm-3-1.7b` dont seul le
# raisonnement a changé), premier repli `liquid/lfm-3-1.7b:free` (11 à 26 s sur
# le prompt de présélection), second repli
# `prime-intellect/intellect-4:free`. `meta/muse-ember-1.1:free` n'est plus un
# repli : il a quitté le catalogue (`KH_POOL_RETIRED`).
#
# Historique utile — `muse-ember` a été le premier repli jusqu'au 2026-12-20.
# C'est un **raisonneur**, et c'est mesuré sur le prompt réel de présélection
# (24 candidats, 6 215 caractères) :
#
# | modèle | réglage | délai | sortie | réponse |
# |---|---|---|---|---|
# | muse-ember | `max_tokens` 900 | 3,3 s | 900 (898 de raisonnement) | **vide** |
# | muse-ember | `max_tokens` 2 500 | 6,9 s | 2 500 (2 498) | **vide** |
# | muse-ember | `max_tokens` 8 000 | 14,9 s | 5 162 (4 029) | valide, 8 URL |
# | muse-ember | `reasoning.effort=low`, 1 500 | 10,0 s | 1 500 (845) | tronqué |
# | nano-omni | `max_tokens` 3 000 | 29,4 s | 3 000 (3 000) | **vide** |
#
# Conséquence à connaître : le raisonnement était **obligatoire** chez
# muse-ember (un `reasoning.enabled=false` rendait `400 « Reasoning is mandatory
# for this endpoint »`) et il consommait tout le plafond de sortie avant la
# première ligne utile — d'où son retrait de la chaîne. La présélection ne tente
# **qu'un** modèle (`max_attempts=1`) : l'ordre de la chaîne est l'ordre
# d'essai réel.
_OPENROUTER_LLM2_MODEL = config(
    "OPENROUTER_LLM2_MODEL", default="nvidia/nemotron-3.5-super-vl:free"
)
_OPENROUTER_LLM2_FALLBACK1_MODEL = config(
    "OPENROUTER_LLM2_FALLBACK1_MODEL",
    default="liquid/lfm-3-1.7b:free",
)
_OPENROUTER_LLM2_FALLBACK2_MODEL = config(
    "OPENROUTER_LLM2_FALLBACK2_MODEL", default="prime-intellect/intellect-4:free"
)
_OPENROUTER_EMBEDDINGS_MODEL = config(
    "OPENROUTER_EMBEDDINGS_MODEL",
    default="nvidia/nemotron-3.5-embed-1b:free",
)
_OPENROUTER_RERANK_MODEL = config(
    "OPENROUTER_RERANK_MODEL",
    default="nvidia/nemotron-3.5-rerank-8b:free",
)
_LLMGATEWAY_CHAT_MODEL = config("LLMGATEWAY_CHAT_MODEL", default="deepseek-v4.1-flash")
# Second modèle exposé par LLM Gateway : Kimi K3.1 Pro (Moonshot AI) derrière
# la même clé et le même endpoint OpenAI-compatible.
_LLMGATEWAY_KIMI_MODEL = config("LLMGATEWAY_KIMI_MODEL", default="kimi-k3.1-pro")
# Troisième modèle exposé par LLM Gateway : GLM 5.3 Flash (Z.ai).
_LLMGATEWAY_GLM_MODEL = config("LLMGATEWAY_GLM_MODEL", default="glm-5.3-flash")
_LLMGATEWAY_EMBEDDINGS_MODEL = config(
    "LLMGATEWAY_EMBEDDINGS_MODEL", default="text-embedding-3-small"
)
_OLLAMA_CLOUD_CHAT_MODEL = config("OLLAMA_CHAT_MODEL", default="gpt-oss:20b")
# Second modèle exposé par Ollama Cloud : GLM 5.3 Flash.
_OLLAMA_CLOUD_GLM_MODEL = config("OLLAMA_GLM_MODEL", default="glm-5.3-flash")

_PROVIDER_LABELS = {
    "az": "Azure",
    "oai": "OpenAI",
    "ol": "Ollama",
    "ant": "Anthropic",
    "gem": "Google",
    "mst": "Mistral",
    "ds": "DeepSeek",
    "zai": "Z.ai",
    "kim": "Kimi",
    "lgw": "LLM Gateway",
    "oc": "Ollama Cloud",
    "or": "OpenRouter",
}

# Noms déjà attribués (identiques pour le pool et la carte de renommage) :
# le premier fournisseur d'un modèle garde le nom nu, un deuxième fournisseur
# du même modèle reçoit « modèle (Fournisseur) » pour rester distinguishable.
_p_names: dict[tuple[str, str], str] = {}


def _p(prefix: str, model: str) -> str:
    """Nom d'entrée du pool LLM : le nom précis du modèle, sans préfixe.

    Ex. _p("lgw", "kimi-k3.1-pro") -> « kimi-k3.1-pro ». Le préfixe
    fournisseur ne sert plus qu'un cas : si le même modèle est déjà attribué
    à un autre fournisseur, le libellé du fournisseur est ajouté entre
    parenthèses (« glm-5.3-flash (Ollama Cloud) »). La fonction est
    idempotent par (préfixe, modèle) : l'entrée du pool, les choix de LLM1 et
    la carte de renommage désignent toujours le même nom.
    """
    if not model:
        return model
    key = (prefix, model)
    if key not in _p_names:
        name = (
            model
            if model not in _p_names.values()
            else (f"{model} ({_PROVIDER_LABELS.get(prefix, prefix)})")
        )
        _p_names[key] = name
    return _p_names[key]


def _legacy_p(prefix: str, model: str) -> str:
    """Ancienne étiquette préfixée d'une entrée du pool (« or- », « lgw- »…)."""
    return f"{prefix}-{model}" if model else model


# populate options from config
if config("AZURE_OPENAI_API_KEY", default="") and config(
    "AZURE_OPENAI_ENDPOINT", default=""
):
    if _AZURE_CHAT_DEPLOYMENT:
        KH_LLMS[_p("az", _AZURE_CHAT_DEPLOYMENT)] = {
            "spec": {
                "__type__": "kotaemon.llms.AzureChatOpenAI",
                "temperature": 0,
                "azure_endpoint": config("AZURE_OPENAI_ENDPOINT", default=""),
                "api_key": config("AZURE_OPENAI_API_KEY", default=""),
                "api_version": config("OPENAI_API_VERSION", default="")
                or "2024-02-15-preview",
                "azure_deployment": _AZURE_CHAT_DEPLOYMENT,
                "timeout": 20,
            },
            "default": False,
        }
    if _AZURE_EMBEDDINGS_DEPLOYMENT:
        KH_EMBEDDINGS[_AZURE_EMBEDDINGS_DEPLOYMENT] = {
            "spec": {
                "__type__": "kotaemon.embeddings.AzureOpenAIEmbeddings",
                "azure_endpoint": config("AZURE_OPENAI_ENDPOINT", default=""),
                "api_key": config("AZURE_OPENAI_API_KEY", default=""),
                "api_version": config("OPENAI_API_VERSION", default="")
                or "2024-02-15-preview",
                "azure_deployment": _AZURE_EMBEDDINGS_DEPLOYMENT,
                "timeout": 10,
            },
            "default": False,
        }

# Valeurs d'exemple du .env.example : une clé non renseignée ne doit ni créer un
# fournisseur fantôme dans un pool ni devenir un défaut pointant une clé
# invalide (c'était le cas de « your-key » pour Google, retenu par défaut).
PLACEHOLDER_KEYS = {"your-key", "<YOUR_OPENAI_KEY>"}


def _api_key(name: str) -> str:
    """Clé d'API réellement fournie, ou "" pour un placeholder / une absence."""
    value = str(config(name, default="")).strip()
    return "" if value in PLACEHOLDER_KEYS else value


OPENAI_API_KEY = _api_key("OPENAI_API_KEY")
GOOGLE_API_KEY = _api_key("GOOGLE_API_KEY")
OPENROUTER_API_KEY = _api_key("OPENROUTER_API_KEY")
ANTHROPIC_API_KEY = _api_key("ANTHROPIC_API_KEY")
MISTRAL_API_KEY = _api_key("MISTRAL_API_KEY")
# OpenRouter est la seule source de modèles par défaut : DeepSeek Flash pour le
# LLM (donc pour « LLM for relevant scoring », qui reprend le LLM par défaut de
# ktem), Nemotron pour les embeddings et le reranker (voir plus bas). OpenAI et
# Google ne sont jamais retenus par défaut, même avec une clé valide.
IS_OPENROUTER_DEFAULT = len(OPENROUTER_API_KEY) > 0

if OPENAI_API_KEY:
    KH_LLMS[_p("oai", _OPENAI_CHAT_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "temperature": 0,
            "base_url": config("OPENAI_API_BASE", default="")
            or "https://api.openai.com/v1",
            "api_key": OPENAI_API_KEY,
            "model": _OPENAI_CHAT_MODEL,
            "timeout": 20,
        },
        "default": False,
    }
    KH_EMBEDDINGS[_OPENAI_EMBEDDINGS_MODEL] = {
        "spec": {
            "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
            "base_url": config("OPENAI_API_BASE", default="https://api.openai.com/v1"),
            "api_key": OPENAI_API_KEY,
            "model": _OPENAI_EMBEDDINGS_MODEL,
            "timeout": 10,
            "context_length": 8191,
        },
        "default": False,
    }

if config("LOCAL_MODEL", default=""):
    KH_LLMS[_p("ol", _LOCAL_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": KH_OLLAMA_URL,
            "model": _LOCAL_MODEL,
            "api_key": "ollama",
        },
        "default": False,
    }
    KH_LLMS[_p("ol", f"{_LOCAL_MODEL} (long context)")] = {
        "spec": {
            "__type__": "kotaemon.llms.LCOllamaChat",
            "base_url": KH_OLLAMA_URL.replace("v1/", ""),
            "model": _LOCAL_MODEL,
            "num_ctx": 8192,
        },
        "default": False,
    }

    KH_EMBEDDINGS[_LOCAL_MODEL_EMBEDDINGS] = {
        "spec": {
            "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
            "base_url": KH_OLLAMA_URL,
            "model": _LOCAL_MODEL_EMBEDDINGS,
            "api_key": "ollama",
        },
        "default": False,
    }

# Embeddings locaux sans torch ni GPU.
# Défaut local : Microsoft Harrier OSS v1 (270M, multilingue, dim 640) via
# son export ONNX — exécuté par onnxruntime, aucun service à lancer. Repli du
# pool quand aucune clé OpenRouter n'est fournie (Nemotron est le défaut sinon).
# Variante par défaut : int8 (`model_quantized`, ~345 Mo) — seule celle de
# `onnx_file` est téléchargée depuis un dépôt qui publie aussi fp32 (1,1 Go),
# fp16 (553 Mo), q4 (205 Mo) et q4f16 (172 Mo).
# Dans la GUI (Resources → Embeddings) on peut changer le modèle local
# (model_name / onnx_file), basculer local ↔ API (« Set default »), ou en
# ajouter de nouveaux (onglet « Add »).
KH_EMBEDDINGS[_LOCAL_EMBEDDINGS_MODEL] = {
    "spec": {
        "__type__": "kotaemon.embeddings.OnnxHFEmbeddings",
        "model_name": _LOCAL_EMBEDDINGS_MODEL,
        "onnx_file": config(
            "LOCAL_EMBEDDINGS_ONNX_FILE", default="onnx/model_quantized.onnx"
        ),
        "pooling": "lasttoken",
        "max_length": 2048,
        "batch_size": 16,
    },
    "default": not IS_OPENROUTER_DEFAULT,
}

# Option légère alternative : fastembed (ONNX, registre fixe : BAAI, e5…).
KH_EMBEDDINGS[_FAST_EMBED_MODEL] = {
    "spec": {
        "__type__": "kotaemon.embeddings.FastEmbedEmbeddings",
        "model_name": _FAST_EMBED_MODEL,
    },
    "default": False,
}

# additional LLM configurations
# Chaque fournisseur n'entre dans le pool que si sa clé est réellement fournie :
# un modèle annoncé sans clé valide n'aboutit qu'à des erreurs d'API au premier
# appel. Aucun d'eux n'est jamais le défaut (OpenRouter s'en charge).
if ANTHROPIC_API_KEY:
    KH_LLMS[_p("ant", _ANTHROPIC_CHAT_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.chats.LCAnthropicChat",
            "model_name": _ANTHROPIC_CHAT_MODEL,
            "api_key": ANTHROPIC_API_KEY,
        },
        "default": False,
    }
    KH_LLMS[_p("ant", _ANTHROPIC_HAIKU_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.chats.LCAnthropicChat",
            "model_name": _ANTHROPIC_HAIKU_MODEL,
            "api_key": ANTHROPIC_API_KEY,
        },
        "default": False,
    }


def _google_llm_spec(model: str) -> dict:
    """Spec d'un modèle Google via son endpoint **OpenAI-compatible**.

    ``LCGeminiChat`` est écarté pour les LLM de la recherche unifiée : dans
    langchain-google-genai 1.0.10 la reprise sur 5xx est un décorateur tenacity
    figé (2 tentatives, indifférent au ``max_retries`` du modèle) et, sans
    ``timeout``, aucune tentative n'est bornée. Sur un ``gemini-3.8-flash``
    saturé — le REST rend le 503 « high demand » en 2,5 s — l'appel ne rendait
    pas la main (deux essais interrompus à 120 s et 90 s, sans erreur).
    ``ChatOpenAI`` apporte un vrai délai client et ``max_retries: 0`` : le 503
    remonte aussitôt et la cascade passe au repli suivant.
    """
    return {
        "__type__": "kotaemon.llms.ChatOpenAI",
        "base_url": config(
            "GOOGLE_API_BASE",
            default="https://generativelanguage.googleapis.com/v1beta/openai",
        ),
        "model": model,
        "api_key": GOOGLE_API_KEY,
        "timeout": int(
            config("LLM_ATTEMPT_TIMEOUT_S", default=DEFAULT_LLM_ATTEMPT_TIMEOUT_S)
        ),
        "max_retries": 0,
    }


if GOOGLE_API_KEY:
    # Entrées disponibles dans les menus, pas défauts : quota gratuit d'AI
    # Studio à 20 requêtes par jour et par modèle (429 en usage réel).
    KH_LLMS[_p("gem", _GOOGLE_CHAT_MODEL)] = {
        "spec": _google_llm_spec(_GOOGLE_CHAT_MODEL),
        "default": False,
    }
    if _GOOGLE_LLM2_MODEL != _GOOGLE_CHAT_MODEL:
        KH_LLMS[_p("gem", _GOOGLE_LLM2_MODEL)] = {
            "spec": _google_llm_spec(_GOOGLE_LLM2_MODEL),
            "default": False,
        }
if MISTRAL_API_KEY:
    KH_LLMS[_p("mst", _MISTRAL_CHAT_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": "https://api.mistral.ai/v1",
            "model": _MISTRAL_CHAT_MODEL,
            "api_key": MISTRAL_API_KEY,
        },
        "default": False,
    }

# DeepSeek (endpoint OpenAI-compatible) : deepseek-chat (rapide/économique)
# ou deepseek-reasoner (raisonnement). ~10-30x moins cher que GPT-4o.
if config("DEEPSEEK_API_KEY", default=""):
    KH_LLMS[_p("ds", _DEEPSEEK_CHAT_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config(
                "DEEPSEEK_API_BASE", default="https://api.deepseek.com/v1"
            ),
            "model": _DEEPSEEK_CHAT_MODEL,
            "api_key": config("DEEPSEEK_API_KEY", default=""),
            "timeout": 30,
        },
        "default": False,
    }
    KH_LLMS[_p("ds", _DEEPSEEK_REASONER_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config(
                "DEEPSEEK_API_BASE", default="https://api.deepseek.com/v1"
            ),
            "model": _DEEPSEEK_REASONER_MODEL,
            "api_key": config("DEEPSEEK_API_KEY", default=""),
            "timeout": 120,
        },
        "default": False,
    }

# Z.ai (Zhipu AI, modèles GLM) : endpoint OpenAI-compatible.
if config("ZAI_API_KEY", default=""):
    KH_LLMS[_p("zai", _ZAI_CHAT_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config("ZAI_API_BASE", default="https://api.z.ai/api/paas/v4"),
            "model": _ZAI_CHAT_MODEL,
            "api_key": config("ZAI_API_KEY", default=""),
            "timeout": 60,
        },
        "default": False,
    }

# Kimi (Moonshot AI) : endpoint OpenAI-compatible.
if config("MOONSHOT_API_KEY", default=""):
    KH_LLMS[_p("kim", _KIMI_CHAT_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config(
                "MOONSHOT_API_BASE", default="https://api.moonshot.ai/v1"
            ),
            "model": _KIMI_CHAT_MODEL,
            "api_key": config("MOONSHOT_API_KEY", default=""),
            "timeout": 60,
        },
        "default": False,
    }

# LLM Gateway (https://llmgateway.io) : agrégateur OpenAI-compatible, 250+
# modèles de 40+ fournisseurs derrière une seule clé. Le même endpoint sert
# aussi les embeddings (text-embedding-3-small/large…).
if _api_key("LLMGATEWAY_API_KEY"):
    KH_LLMS[_p("lgw", _LLMGATEWAY_CHAT_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config(
                "LLMGATEWAY_API_BASE", default="https://api.llmgateway.io/v1"
            ),
            "model": _LLMGATEWAY_CHAT_MODEL,
            "api_key": _api_key("LLMGATEWAY_API_KEY"),
            "timeout": 30,
        },
        "default": False,
    }
    KH_LLMS[_p("lgw", _LLMGATEWAY_KIMI_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config(
                "LLMGATEWAY_API_BASE", default="https://api.llmgateway.io/v1"
            ),
            "model": _LLMGATEWAY_KIMI_MODEL,
            "api_key": _api_key("LLMGATEWAY_API_KEY"),
            "timeout": 60,
        },
        "default": False,
    }
    KH_LLMS[_p("lgw", _LLMGATEWAY_GLM_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config(
                "LLMGATEWAY_API_BASE", default="https://api.llmgateway.io/v1"
            ),
            "model": _LLMGATEWAY_GLM_MODEL,
            "api_key": _api_key("LLMGATEWAY_API_KEY"),
            "timeout": 30,
        },
        "default": False,
    }
    KH_EMBEDDINGS[_LLMGATEWAY_EMBEDDINGS_MODEL] = {
        "spec": {
            "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
            "base_url": config(
                "LLMGATEWAY_API_BASE", default="https://api.llmgateway.io/v1"
            ),
            "api_key": _api_key("LLMGATEWAY_API_KEY"),
            "model": _LLMGATEWAY_EMBEDDINGS_MODEL,
            "timeout": 30,
        },
        "default": False,
    }

# Ollama Cloud (https://ollama.com) : modèles hébergés d'Ollama, endpoint
# OpenAI-compatible, aucune installation locale. Distinct de l'Ollama local
# (KH_OLLAMA_URL + LOCAL_MODEL) ; les modèles du cloud sont listés par
# https://ollama.com/api/tags (gpt-oss:20b, deepseek-v4.1-flash, glm-5.3…).
if _api_key("OLLAMA_API_KEY"):
    KH_LLMS[_p("oc", _OLLAMA_CLOUD_CHAT_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config("OLLAMA_API_BASE", default="https://ollama.com/v1"),
            "model": _OLLAMA_CLOUD_CHAT_MODEL,
            "api_key": _api_key("OLLAMA_API_KEY"),
            "timeout": 60,
        },
        "default": False,
    }
    KH_LLMS[_p("oc", _OLLAMA_CLOUD_GLM_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config("OLLAMA_API_BASE", default="https://ollama.com/v1"),
            "model": _OLLAMA_CLOUD_GLM_MODEL,
            "api_key": _api_key("OLLAMA_API_KEY"),
            "timeout": 60,
        },
        "default": False,
    }

# OpenRouter : on n'y expose qu'un seul modèle, LLM par défaut de l'appli
# (les replis LLM1/LLM2 de ktem.brained_search_bridge passent aussi par là).
# Comme « LLM for relevant scoring » reprend le LLM par défaut du pool
# (ktem/index/file/pipelines.py), ce champ vaut le nom précis du modèle
# (ex. « nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free ») sans réglage
# supplémentaire.
if OPENROUTER_API_KEY:
    KH_LLMS[_p("or", _OPENROUTER_FLASH_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config(
                "OPENROUTER_API_BASE", default="https://openrouter.ai/api/v1"
            ),
            "model": _OPENROUTER_FLASH_MODEL,
            "api_key": OPENROUTER_API_KEY,
            "timeout": 30,
        },
        # LLM par défaut dès qu'une clé OpenRouter est fournie, que la clé
        # OpenAI soit définie ou non.
        "default": True,
    }
    # sel_LLM (LLM2) : le modèle de présélection et son premier repli sont des
    # entrées du pool comme les autres. Sans elles, le nom choisi dans l'onglet
    # ne se résout pas (le pont journalise « introuvable dans le pool », se
    # rabat sur le défaut — Gemini, 20 requêtes gratuites par jour — et le
    # modèle demandé n'est essayé qu'en **dernier** recours par la chaîne
    # OpenRouter). Le délai client est celui du rôle : 60 s, parce que ce modèle
    # sert aussi le plan de recherche.
    for _llm2_model in (
        _OPENROUTER_LLM2_MODEL,
        _OPENROUTER_LLM2_FALLBACK1_MODEL,
    ):
        _llm2_name = _p("or", _llm2_model)
        if _llm2_model and _llm2_name not in KH_LLMS:
            KH_LLMS[_llm2_name] = {
                "spec": {
                    "__type__": "kotaemon.llms.ChatOpenAI",
                    "base_url": config(
                        "OPENROUTER_API_BASE", default="https://openrouter.ai/api/v1"
                    ),
                    "model": _llm2_model,
                    "api_key": OPENROUTER_API_KEY,
                    "timeout": 60,
                },
                "default": False,
            }
    # LLM1 : modèle de synthèse de la recherche unifiée.
    KH_LLMS[_p("or", _OPENROUTER_LLM1_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config(
                "OPENROUTER_API_BASE", default="https://openrouter.ai/api/v1"
            ),
            "model": _OPENROUTER_LLM1_MODEL,
            "api_key": OPENROUTER_API_KEY,
            # Une tentative de la cascade est plafonnée par
            # BRAINED_LLM_ATTEMPT_TIMEOUT_S : ce délai client coupe au même
            # moment, sans thread abandonné derrière un repli. Le budget de la
            # synthèse (BRAINED_LLM1_TIMEOUT_S, 60 s) est réparti entre les
            # modèles de la chaîne, pas offert au premier.
            # Il suit le même réglage que la cascade : figé à 15 s, il coupait
            # le modèle de synthèse (mesuré à 30,6 s sur un gros prompt) avant
            # sa réponse, quelle que soit la valeur du plafond.
            "timeout": int(
                config("LLM_ATTEMPT_TIMEOUT_S", default=DEFAULT_LLM_ATTEMPT_TIMEOUT_S)
            ),
        },
        "default": False,
    }
    # LLM2 : petit modèle économique qui présélectionne les URL à scraper.
    KH_LLMS[_p("or", _OPENROUTER_LLM2_MODEL)] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": config(
                "OPENROUTER_API_BASE", default="https://openrouter.ai/api/v1"
            ),
            "model": _OPENROUTER_LLM2_MODEL,
            "api_key": OPENROUTER_API_KEY,
            # Le budget de chaque appel LLM2 est fixé par l'appelant
            # (``BRAINED_LLM2_TIMEOUT_S`` pour la présélection d'URL, les
            # variantes et le juge ; ``BRAINED_PLAN_TIMEOUT_S`` pour le plan de
            # recherche de l'interface). Ce délai client n'est qu'un garde-fou
            # anti-socket pendu : à 15 s il coupait le plan, qu'un petit modèle
            # met ~15 s à produire.
            "timeout": 60,
        },
        "default": False,
    }

# additional embeddings configurations
if GOOGLE_API_KEY:
    KH_EMBEDDINGS[_GOOGLE_EMBEDDINGS_MODEL] = {
        "spec": {
            "__type__": "kotaemon.embeddings.LCGoogleEmbeddings",
            "model": _GOOGLE_EMBEDDINGS_MODEL,
            "google_api_key": GOOGLE_API_KEY,
        },
        "default": False,
    }

# Embedding par défaut quand une clé OpenRouter est fournie : Nemotron via
# l'endpoint OpenAI-compatible d'OpenRouter.
if OPENROUTER_API_KEY:
    KH_EMBEDDINGS[_OPENROUTER_EMBEDDINGS_MODEL] = {
        "spec": {
            "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
            "base_url": config(
                "OPENROUTER_API_BASE", default="https://openrouter.ai/api/v1"
            ),
            "api_key": OPENROUTER_API_KEY,
            "model": _OPENROUTER_EMBEDDINGS_MODEL,
            "timeout": 30,
            # 32768 max côté modèle ; kotaemon découpe au-delà
            "context_length": 30000,
            # NVIDIA (« nvidia/nemotron-… ») n'accepte que du texte brut ou du
            # multimodal : les tableaux de tokens envoyés par défaut par
            # kotaemon sont rejetés en 400 par l'endpoint d'embeddings
            # d'OpenRouter, ce qui rendait le modèle inutilisable.
            "token_array_input": False,
        },
        "default": True,
    }
if MISTRAL_API_KEY:
    KH_EMBEDDINGS["mistral-embed"] = {
        "spec": {
            "__type__": "kotaemon.embeddings.LCMistralEmbeddings",
            "model": "mistral-embed",
            "api_key": MISTRAL_API_KEY,
        },
        "default": False,
    }
# KH_EMBEDDINGS["huggingface"] = {
#     "spec": {
#         "__type__": "kotaemon.embeddings.LCHuggingFaceEmbeddings",
#         "model_name": "sentence-transformers/all-mpnet-base-v2",
#     },
#     "default": False,
# }

# Reranker par défaut quand une clé OpenRouter est fournie : Nemotron via
# l'API rerank compatible Cohere d'OpenRouter (https://openrouter.ai/api/v1/rerank).
# | `nemotron` | Nemotron Rerank | `nvidia/nemotron-3.5-rerank-8b:free`
# | (gratuit OpenRouter)
if OPENROUTER_API_KEY:
    KH_RERANKINGS[_OPENROUTER_RERANK_MODEL] = {
        "spec": {
            "__type__": "kotaemon.rerankings.CohereReranking",
            "model_name": _OPENROUTER_RERANK_MODEL,
            "cohere_api_key": OPENROUTER_API_KEY,
            # le client Cohere ajoute "/v1/rerank" à cette base
            "base_url": "https://openrouter.ai/api",
        },
        "default": True,
    }

# Choix proposés pour LLM1 (synthèse de la recherche unifiée) : un modèle par
# fournisseur, libellé « modèle (fournisseur) ». Aucune entrée « défaut » : le
# modèle par défaut de LLM1 est présélectionné sous son propre nom. Les modèles
# dont le fournisseur n'a pas de clé API ne sont pas dans le pool et sont donc
# masqués (ktem.pages.brained_search._llm1_choices).
KH_LLM1_CHOICES = [
    (f"{_OPENROUTER_LLM1_MODEL} (OpenRouter)", _p("or", _OPENROUTER_LLM1_MODEL)),
    (f"{_OPENAI_CHAT_MODEL} (OpenAI)", _p("oai", _OPENAI_CHAT_MODEL)),
    (f"{_ANTHROPIC_HAIKU_MODEL} (Anthropic)", _p("ant", _ANTHROPIC_HAIKU_MODEL)),
    (f"{_LLMGATEWAY_GLM_MODEL} (LLM Gateway)", _p("lgw", _LLMGATEWAY_GLM_MODEL)),
    (f"{_OLLAMA_CLOUD_GLM_MODEL} (Ollama)", _p("oc", _OLLAMA_CLOUD_GLM_MODEL)),
]

# Gemini reste proposé pour LLM1 quand une clé Google est fournie, mais en fin
# de liste et **non présélectionné** : le quota gratuit d'AI Studio est de
# 20 requêtes par jour et par modèle (429 constaté après quelques recherches),
# insuffisant pour une synthèse par recherche — mesuré à 1,8-2,6 s quand le
# quota le permet.
_LLM1_GOOGLE = _p("gem", _GOOGLE_CHAT_MODEL) if GOOGLE_API_KEY else ""
if _LLM1_GOOGLE:
    KH_LLM1_CHOICES.append((f"{_GOOGLE_CHAT_MODEL} (Google)", _LLM1_GOOGLE))
# LLM1/LLM2 : modèle par défaut, affiché sous son nom dans l'onglet Recherche
# unifiée (aucune entrée « défaut »), et chaîne OpenRouter essayée dans l'ordre
# par le pont ktem (ktem.brained_search_bridge.FALLBACK_MODELS) : défaut, puis
# repli 1, puis repli 2.
KH_LLM1_DEFAULT = _p("or", _OPENROUTER_LLM1_MODEL)
KH_LLM1_OPENROUTER_CHAIN = [
    _OPENROUTER_LLM1_MODEL,
    _OPENROUTER_LLM1_FALLBACK1_MODEL,
    _OPENROUTER_LLM1_FALLBACK2_MODEL,
]
# LLM2 : `nvidia/nemotron-3.5-super-vl:free` présélectionne (~0,9 s sur le
# prompt « numéros », raisonnement désactivé par le preset), puis
# `liquid/lfm-3-1.7b:free` et `prime-intellect/intellect-4:free` ; Gemini n'est
# qu'une entrée du pool, à choisir dans l'onglet (même quota gratuit de 20
# requêtes par jour et par modèle).
KH_LLM2_DEFAULT = _p("or", _OPENROUTER_LLM2_MODEL)
KH_LLM2_OPENROUTER_CHAIN = [
    _OPENROUTER_LLM2_MODEL,
    _OPENROUTER_LLM2_FALLBACK1_MODEL,
    _OPENROUTER_LLM2_FALLBACK2_MODEL,
]

# Modèles **retirés du catalogue** par leur fournisseur : l'entrée du pool est
# supprimée au démarrage (ktem.utils.pool_prune.retire_pool_entries). Sans
# cette liste, une installation existante garde indéfiniment un modèle qui ne
# répond plus, l'affiche dans tous les menus et le rejoue à chaque recherche —
# mesuré : « baidu/ernie-5.5-flash-preview:free » n'existe plus chez OpenRouter
# (le catalogue ne sert que « baidu/ernie-5.5-flash-preview », payant), et
# « mistralai/mistral-small-3.2-24b-instruct » répond 404 « no provider serves
# this model ». « meta/muse-ember-1.1:free » est retiré du catalogue par le
# même geste (modèle remplacé). Les noms préfixés (« or-… ») sont retirés
# aussi : ils viennent de la convention d'avant le renommage.
KH_POOL_RETIRED = {
    "llm": (
        "baidu/ernie-5.5-flash-preview:free",
        "or-baidu/ernie-5.5-flash-preview:free",
        "mistralai/mistral-small-3.2-24b-instruct",
        "or-mistralai/mistral-small-3.2-24b-instruct",
        "meta/muse-ember-1.1:free",
        "or-meta/muse-ember-1.1:free",
    ),
}

# Migration des installations existantes : entrées du pool créées sous un
# ancien nom — fournisseur seul (« azure », « openai »…), nom du modèle, ou
# étiquette préfixée (« or-baidu/… », « lgw-kimi… »). Le renommage est
# automatique au démarrage (ktem.utils.pool_rename), idempotent, sans
# suppression ni perte des réglages (le drapeau « default » est conservé) ;
# les anciens noms restent acceptés lors des sélections déjà enregistrées et
# dans les variables d'environnement (BRAINED_LLM1_NAME, etc.).
KH_POOL_RENAMES = {
    "llm": {
        # noms d'origine (fournisseur seul) -> nom du modèle
        "azure": _p("az", _AZURE_CHAT_DEPLOYMENT),
        "openai": _p("oai", _OPENAI_CHAT_MODEL),
        "ollama": _p("ol", _LOCAL_MODEL),
        "ollama-long-context": _p("ol", f"{_LOCAL_MODEL} (long context)"),
        "claude": _p("ant", _ANTHROPIC_CHAT_MODEL),
        "google": _p("gem", _GOOGLE_CHAT_MODEL),
        "mistral": _p("mst", _MISTRAL_CHAT_MODEL),
        "deepseek": _p("ds", _DEEPSEEK_CHAT_MODEL),
        "zai": _p("zai", _ZAI_CHAT_MODEL),
        "kimi": _p("kim", _KIMI_CHAT_MODEL),
        "llmgateway": _p("lgw", _LLMGATEWAY_CHAT_MODEL),
        "ollama-cloud": _p("oc", _OLLAMA_CLOUD_CHAT_MODEL),
        "openrouter-deepseek-flash": _p("or", _OPENROUTER_FLASH_MODEL),
        # anciennes étiquettes préfixées (« or- », « lgw- »…) -> nom du modèle
        _legacy_p("az", _AZURE_CHAT_DEPLOYMENT): _p("az", _AZURE_CHAT_DEPLOYMENT),
        _legacy_p("oai", _OPENAI_CHAT_MODEL): _p("oai", _OPENAI_CHAT_MODEL),
        _legacy_p("ol", _LOCAL_MODEL): _p("ol", _LOCAL_MODEL),
        _legacy_p("ol", f"{_LOCAL_MODEL} (long context)"): _p(
            "ol", f"{_LOCAL_MODEL} (long context)"
        ),
        _legacy_p("ant", _ANTHROPIC_CHAT_MODEL): _p("ant", _ANTHROPIC_CHAT_MODEL),
        _legacy_p("ant", _ANTHROPIC_HAIKU_MODEL): _p("ant", _ANTHROPIC_HAIKU_MODEL),
        _legacy_p("gem", _GOOGLE_CHAT_MODEL): _p("gem", _GOOGLE_CHAT_MODEL),
        _legacy_p("gem", _GOOGLE_LLM2_MODEL): _p("gem", _GOOGLE_LLM2_MODEL),
        _legacy_p("mst", _MISTRAL_CHAT_MODEL): _p("mst", _MISTRAL_CHAT_MODEL),
        _legacy_p("ds", _DEEPSEEK_CHAT_MODEL): _p("ds", _DEEPSEEK_CHAT_MODEL),
        _legacy_p("ds", _DEEPSEEK_REASONER_MODEL): _p("ds", _DEEPSEEK_REASONER_MODEL),
        _legacy_p("zai", _ZAI_CHAT_MODEL): _p("zai", _ZAI_CHAT_MODEL),
        _legacy_p("kim", _KIMI_CHAT_MODEL): _p("kim", _KIMI_CHAT_MODEL),
        _legacy_p("lgw", _LLMGATEWAY_CHAT_MODEL): _p("lgw", _LLMGATEWAY_CHAT_MODEL),
        _legacy_p("lgw", _LLMGATEWAY_KIMI_MODEL): _p("lgw", _LLMGATEWAY_KIMI_MODEL),
        _legacy_p("lgw", _LLMGATEWAY_GLM_MODEL): _p("lgw", _LLMGATEWAY_GLM_MODEL),
        _legacy_p("oc", _OLLAMA_CLOUD_CHAT_MODEL): _p("oc", _OLLAMA_CLOUD_CHAT_MODEL),
        _legacy_p("oc", _OLLAMA_CLOUD_GLM_MODEL): _p("oc", _OLLAMA_CLOUD_GLM_MODEL),
        _legacy_p("or", _OPENROUTER_FLASH_MODEL): _p("or", _OPENROUTER_FLASH_MODEL),
        _legacy_p("or", _OPENROUTER_LLM1_MODEL): _p("or", _OPENROUTER_LLM1_MODEL),
        _legacy_p("or", _OPENROUTER_LLM2_MODEL): _p("or", _OPENROUTER_LLM2_MODEL),
    },
    "embedding": {
        "azure": _AZURE_EMBEDDINGS_DEPLOYMENT,
        "openai": _OPENAI_EMBEDDINGS_MODEL,
        "ollama": _LOCAL_MODEL_EMBEDDINGS,
        "harrier-local": _LOCAL_EMBEDDINGS_MODEL,
        "fast_embed": _FAST_EMBED_MODEL,
        "google": _GOOGLE_EMBEDDINGS_MODEL,
        "openrouter-nemotron": _OPENROUTER_EMBEDDINGS_MODEL,
        "mistral": "mistral-embed",
        "llmgateway": _LLMGATEWAY_EMBEDDINGS_MODEL,
    },
    "reranking": {
        "nemotron": _OPENROUTER_RERANK_MODEL,
    },
}

# Méthodes de raisonnement proposées dans l'onglet CHAT, dans l'ordre. Les
# trois agents Brained Search viennent en premier : le premier de la liste est
# la méthode par défaut d'une installation neuve. Les pipelines Kotaemon
# d'origine restent disponibles en dessous.
KH_REASONINGS = [
    "ktem.reasoning.brained_agents.AgentRapidePipeline",
    "ktem.reasoning.brained_agents.AgentRechercheProfondePipeline",
    "ktem.reasoning.brained_agents.AgentOptimisationPipeline",
    "ktem.reasoning.brained_agents.AgentPluginPipeline",
    "ktem.reasoning.simple.FullQAPipeline",
    "ktem.reasoning.simple.FullDecomposeQAPipeline",
    "ktem.reasoning.react.ReactAgentPipeline",
    "ktem.reasoning.rewoo.RewooAgentPipeline",
]
KH_REASONINGS_USE_MULTIMODAL = config("USE_MULTIMODAL", default=False, cast=bool)
KH_VLM_ENDPOINT = "{0}/openai/deployments/{1}/chat/completions?api-version={2}".format(
    config("AZURE_OPENAI_ENDPOINT", default=""),
    config("OPENAI_VISION_DEPLOYMENT_NAME", default="gpt-4o"),
    config("OPENAI_API_VERSION", default=""),
)


SETTINGS_APP: dict[str, dict] = {}


SETTINGS_REASONING = {
    "use": {
        "name": "Reasoning options",
        "value": None,
        "choices": [],
        "component": "radio",
    },
    "lang": {
        "name": "Language",
        "value": "en",
        "choices": [(lang, code) for code, lang in SUPPORTED_LANGUAGE_MAP.items()],
        "component": "dropdown",
    },
    "max_context_length": {
        "name": "Max context length (LLM)",
        "value": 32000,
        "component": "number",
    },
}

USE_GLOBAL_GRAPHRAG = config("USE_GLOBAL_GRAPHRAG", default=True, cast=bool)
USE_NANO_GRAPHRAG = config("USE_NANO_GRAPHRAG", default=False, cast=bool)
USE_LIGHTRAG = config("USE_LIGHTRAG", default=True, cast=bool)
USE_MS_GRAPHRAG = config("USE_MS_GRAPHRAG", default=True, cast=bool)

GRAPHRAG_INDEX_TYPES = []

if USE_MS_GRAPHRAG:
    GRAPHRAG_INDEX_TYPES.append("ktem.index.file.graph.GraphRAGIndex")
if USE_NANO_GRAPHRAG:
    GRAPHRAG_INDEX_TYPES.append("ktem.index.file.graph.NanoGraphRAGIndex")
if USE_LIGHTRAG:
    GRAPHRAG_INDEX_TYPES.append("ktem.index.file.graph.LightRAGIndex")

KH_INDEX_TYPES = [
    "ktem.index.file.FileIndex",
    *GRAPHRAG_INDEX_TYPES,
]

GRAPHRAG_INDICES = [
    {
        "name": graph_type.split(".")[-1].replace("Index", "")
        + " Collection",  # get last name
        "config": {
            "supported_file_types": (
                ".png, .jpeg, .jpg, .tiff, .tif, .pdf, .xls, .xlsx, .doc, .docx, "
                ".pptx, .csv, .html, .mhtml, .txt, .md, .zip"
            ),
            "private": True,
        },
        "index_type": graph_type,
    }
    for graph_type in GRAPHRAG_INDEX_TYPES
]

KH_INDICES = [
    {
        "name": "File Collection",
        "config": {
            "supported_file_types": (
                ".png, .jpeg, .jpg, .tiff, .tif, .pdf, .xls, .xlsx, .doc, .docx, "
                ".pptx, .csv, .html, .mhtml, .txt, .md, .zip"
            ),
            "private": True,
        },
        "index_type": "ktem.index.file.FileIndex",
    },
    *GRAPHRAG_INDICES,
]
