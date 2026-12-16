"""Bandeaux de statut : pastille et libellé monospace au lieu d'emojis.

Les messages de l'application commencent par un emoji (``✅``, ``❌``, ``⚠️``,
``🔁``) : c'est lisible dans un journal, pas dans une console de recherche, où
le glyphe change de dessin d'un système à l'autre. ``StatusMarkdown`` remplace
ces préfixes, **au rendu seulement**, par le balisage d'un badge :

    <span class="brained-badge brained-badge--ok">READY</span> Saved in …

La pastille de 6 px est dessinée par le CSS (``main.css``, section 7) et prend
la couleur du modificateur (vert / rouge / ambre / cyan). Les chaînes rendues
par les callbacks gardent donc leurs emojis : les tests, les journaux, les
exports et les fichiers de sauvegarde ne changent pas.
"""

from __future__ import annotations

import gradio as gr

#: Emoji de tête → (modificateur CSS, libellé). ``⚠`` est listé à part : le
#: sélecteur de variante (U+FE0F) est optionnel selon la plateforme.
BADGES: dict[str, tuple[str, str]] = {
    "✅": ("ok", "READY"),
    "❌": ("error", "ERROR"),
    "⚠️": ("warn", "WARNING"),
    "⚠": ("warn", "WARNING"),
    "🔁": ("run", "RUNNING"),
}


def badge_html(text: str) -> str:
    """Remplace chaque emoji de statut par le badge correspondant."""
    for emoji, (kind, label) in BADGES.items():
        if emoji not in text:
            continue
        badge = f'<span class="brained-badge brained-badge--{kind}">{label}</span>'
        # un espace après l'emoji sépare le badge du texte : le badge porte déjà
        # sa marge à droite, on ne la double pas
        text = text.replace(emoji + " ", badge + " ").replace(emoji, badge)
    return text


class StatusMarkdown(gr.Markdown):
    """``gr.Markdown`` qui rend les statuts en badges.

    À utiliser pour les composants qui reçoivent les messages de statut
    (sauvegardes, tests de fournisseurs, résultat de recherche). Le reste du
    rendu Markdown est inchangé ; une valeur non textuelle (``None``) traverse.

    ``get_block_name`` / ``get_block_class`` sont **obligatoires** : Gradio les
    dérive du nom de la classe (``statusmarkdown``) et le front-end cherche
    alors un composant Svelte qui n'existe pas — la page reste bloquée sur
    « Chargement… ». Elles doivent rendre ``markdown``, le composant réellement
    rendu.
    """

    def get_block_name(self) -> str:
        return "markdown"

    def get_block_class(self) -> str:
        return "markdown"

    def postprocess(self, value):  # type: ignore[override]
        if isinstance(value, str):
            value = badge_html(value)
        return super().postprocess(value)
