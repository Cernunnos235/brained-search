"""Préfixes de fournisseur dans les noms de modèles : un héritage, jamais HTTP.

Le pool ktem nomme aujourd'hui chaque entrée par le **nom précis du modèle**
(``baidu/…``, ``kimi-k3.1-pro``). Les installations antérieures utilisaient une
étiquette de 2-3 lettres identifiant le fournisseur (``or-`` pour OpenRouter,
``lgw-`` pour LLM Gateway, ``oc-`` pour Ollama Cloud…) : ces noms préfixés
restent dans des bases, des variables d'environnement et des réglages
existants — le renommage automatique du pool les traduit, et les sélection
les acceptent.

Le nom du modèle, lui, est ce que le fournisseur reconnaît : ``baidu/…``, pas
``or-baidu/…``. Toute requête HTTP qui transporte un nom de modèle doit donc
traverser :func:`strip_provider_prefix` — sinon le fournisseur répond 404
« ce modèle n'existe pas » et l'outil paraît cassé alors que la configuration
est bonne. La fonction est idempotente : un nom déjà nu revient inchangé.

C'est un contrat du paquet ``brained_search`` (qui ne connaît pas ktem) : les
préfixes historiques y sont recopiés, donc un nouveau fournisseur du pool se
déclare aussi dans :data:`PROVIDER_PREFIXES`.
"""

from __future__ import annotations

from typing import Optional

#: Anciennes étiquettes du pool ktem -> nom du fournisseur tel qu'il est réglé
#: dans ``SearchRequest.llm1_fallbacks``.
PROVIDER_PREFIXES: dict[str, str] = {
    "or": "openrouter",
    "lgw": "llmgateway",
    "oc": "ollama",
    "oai": "openai",
    "az": "azure",
    "ol": "ollama",
    "ant": "anthropic",
    "gem": "google",
    "gemini": "google",
    "mst": "mistral",
    "ds": "deepseek",
    "zai": "zai",
    "kim": "kimi",
}


def split_provider_prefix(name: Optional[str]) -> tuple[Optional[str], str]:
    """Sépare un nom de pool en ``(fournisseur, modèle)``.

    ``"or-baidu/ernie-5.5-flash-preview:free"`` -> ``("openrouter", "baidu/…")``.
    Un nom déjà nu (``"baidu/…"``) revient inchangé avec ``None`` : la fonction
    est idempotente, ce qui autorise à l'appliquer sans savoir si l'appelant a
    déjà nettoyé le nom.

    Le découpage ne porte que sur le **premier** tiret, et uniquement si ce qui
    le précède est un préfixe connu : un modèle dont le nom commence vraiment
    par « or » n'est pas amputé.
    """
    if not name:
        return None, ""
    value = str(name).strip()
    head, sep, rest = value.partition("-")
    if sep:
        provider = PROVIDER_PREFIXES.get(head.strip().lower())
        if provider is not None:
            # « or- » seul n'est pas un modèle : le reste est vide
            return provider, rest.strip()
    return None, value


def strip_provider_prefix(name: Optional[str]) -> str:
    """Nom de modèle sans l'étiquette fournisseur (idempotent)."""
    return split_provider_prefix(name)[1]


def normalize_provider(name: Optional[str]) -> str:
    """Nom de fournisseur complet : accepte le raccourci du pool (``lgw``)."""
    value = (name or "").strip().lower()
    if not value:
        return ""
    return PROVIDER_PREFIXES.get(value, value)
