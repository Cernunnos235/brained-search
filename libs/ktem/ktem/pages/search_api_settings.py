"""Sous-onglet « Search API settings » (page Settings) : clés des API de recherche.

Sept clés se saisissaient au milieu des options de recherche, dans la colonne
de l'onglet « Unified search » : LangSearch, AnySearch, Jina Reader, Decodo,
Keenable, Bright Data et ReefAPI. Ce sont des réglages d'application, pas des
réglages de requête : elles vivent donc ici, à côté des fournisseurs
d'inférence.

Rien d'autre ne change. La page de recherche garde ses attributs
(``self.langsearch_api_key``, …) : :func:`build_search_api_settings_section`
rend le dictionnaire ``{attribut: composant}`` et
``BrainedSearchPage.on_register_events`` le rattache à ses propres attributs
avant d'enregistrer le moindre événement — le lancement, l'enregistrement des
réglages et « Recharger les défauts » continuent de lire les mêmes noms.

Un champ vide laisse la main à la variable d'environnement correspondante : la
valeur saisie l'emporte pour la session, elle n'est pas un réglage persistant.
"""

from __future__ import annotations

import gradio as gr

#: ``(attribut, libellé, aide)``. L'attribut est celui que la page de recherche
#: utilise déjà ; l'aide dit quelle variable sert de repli quand le champ est
#: vide, et où créer la clé quand elle est gratuite.
SEARCH_API_KEY_FIELDS: tuple[tuple[str, str, str], ...] = (
    (
        "langsearch_api_key",
        "LangSearch API key",
        "Empty = LANGSEARCH_API_KEY from the environment. Without a key the "
        "parallel search is skipped.",
    ),
    (
        "anysearch_api_key",
        "AnySearch API key",
        "Empty = BRAINED_ANYSEARCH_API_KEY from the environment. Free key: "
        "https://www.anysearch.com/console/api-keys. Without a key the call is "
        "skipped (the API only allows a few anonymous requests per day).",
    ),
    (
        "jina_api_key",
        "Jina Reader key (optional)",
        "Empty = JINA_API_KEY from the environment.",
    ),
    (
        "decodo_api_key",
        "Decodo API key",
        "Empty = DECODO_API_KEY (or DECODO) from the environment.",
    ),
    (
        "keenable_api_key",
        "Keenable API key (optional)",
        "Empty = KEENABLE_API_KEY from the environment, or the free keyless path.",
    ),
    (
        "brightdata_api_key",
        "Bright Data API key",
        "Empty = BRAINED_BRIGHTDATA_API_KEY from the environment.",
    ),
    (
        "reefapi_api_key",
        "ReefAPI key",
        "Empty = BRAINED_REEFAPI_API_KEY from the environment.",
    ),
)

#: Noms des attributs, dans l'ordre du formulaire.
SEARCH_API_KEY_NAMES: tuple[str, ...] = tuple(
    name for name, _label, _info in SEARCH_API_KEY_FIELDS
)


def build_search_api_settings_section() -> dict[str, gr.Textbox]:
    """Crée les champs de clé dans le contexte Gradio courant.

    Retourne ``{attribut: composant}`` : l'appelant s'en sert pour retrouver les
    champs sous les noms que le reste de l'application connaît déjà.
    """
    fields: dict[str, gr.Textbox] = {}
    with gr.Group():
        gr.Markdown(
            "Champ vide = la **variable d'environnement** correspondante "
            "(`.env`) ; une valeur saisie ici l'emporte pour la session. Un "
            "fichier de réglages enregistré **masque** les clés (`***`) : elles "
            "ne sont jamais relues depuis le disque, et aucun fichier de ce "
            "dossier ne contient de clé en clair."
        )
        for name, label, info in SEARCH_API_KEY_FIELDS:
            fields[name] = gr.Textbox(
                label=label,
                value="",
                type="password",
                info=info,
            )
    return fields
