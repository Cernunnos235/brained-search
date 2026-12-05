"""Libellé « vendor » des tableaux de Resources (LLM, embeddings, rerankings).

La colonne ``vendor`` de Resources affichait la classe d'implémentation
(``ChatOpenAI``, ``OpenAIEmbeddings``…). Tous les LLM du pool apparaissaient
donc comme « ChatOpenAI », sans indiquer si l'appel part chez OpenRouter ou
chez LLM Gateway, et l'embedding Nemotron d'OpenRouter comme
« OpenAIEmbeddings ».

Le libellé est maintenant déduit de la spec de l'entrée :

- LLM : le fournisseur de l'API d'après ``base_url`` ;
- embeddings et rerankings : l'éditeur du modèle quand il est répertorié
  (« nvidia/… » -> ``Nvidia``), sinon la classe d'implémentation sans le
  suffixe du type de ressource (``OpenAIEmbeddings`` -> ``OpenAI``).

Seul l'affichage change : ni le nom de l'entrée du pool ni sa spec ne sont
touchés, donc aucune sélection enregistrée n'est affectée.
"""

from __future__ import annotations

# Fournisseurs d'API des LLM, reconnus dans ``base_url``. L'ordre compte :
# « api.openai.com » ne doit pas capter « …openai.azure.com ».
API_PROVIDERS = (
    ("llmgateway", "llmgateway"),
    ("openrouter", "openrouter"),
    ("ollama.com", "Ollama"),
    ("openai.azure.com", "Azure OpenAI"),
    ("api.openai.com", "OpenAI"),
    ("api.mistral.ai", "Mistral"),
)

# Éditeurs de modèles d'embedding et de reranking, reconnus dans
# l'identifiant « editeur/modele ».
MODEL_MAKERS = (
    ("nvidia", "Nvidia"),
    ("baai", "BAAI"),
)

# Suffixe de classe à retirer, par type de ressource.
TYPE_SUFFIXES = {
    "embedding": "Embeddings",
    "reranking": "Reranking",
}


def _spec_value(spec, field: str) -> str:
    return str((spec or {}).get(field) or "").strip()


def provider_label(spec) -> str:
    """Fournisseur d'API d'un LLM, d'après ``base_url`` (``""`` si inconnu)."""
    base_url = _spec_value(spec, "base_url").lower()
    for needle, label in API_PROVIDERS:
        if needle in base_url:
            return label
    return ""


def maker_label(spec) -> str:
    """Éditeur d'un modèle, d'après l'identifiant ``editeur/modele``."""
    for field in ("model_name", "model"):
        model_id = _spec_value(spec, field).lower()
        for prefix, label in MODEL_MAKERS:
            if model_id.startswith(f"{prefix}/"):
                return label
    return ""


def class_label(spec, kind: str) -> str:
    """Classe d'implémentation, suffixe du type de ressource retiré."""
    qualname = str((spec or {}).get("__type__") or "-").split(".")[-1]
    suffix = TYPE_SUFFIXES.get(kind, "")
    if suffix and qualname != suffix and qualname.endswith(suffix):
        return qualname[: -len(suffix)]
    return qualname


def llm_vendor(spec) -> str:
    """Vendor d'un LLM : fournisseur de l'API, sinon la classe."""
    return provider_label(spec) or class_label(spec, "llm")


def model_vendor(spec, kind: str) -> str:
    """Vendor d'un embedding ou d'un reranking : éditeur, sinon la classe."""
    return maker_label(spec) or class_label(spec, kind)
