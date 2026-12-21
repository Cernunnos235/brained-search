from typing import Iterable

from gradio.themes import Base
from gradio.themes.utils import colors, fonts, sizes

# Palette « console de recherche scientifique » (voir main.css pour les
# variables --brained-* équivalentes) :
#   fond #070B12 (niveau 0), panneaux #0C121D (niveau 1),
#   champs et éléments interactifs #111A29 (niveau 2),
#   bordures translucides (jetons --brained-border/--brained-border-hover),
#   texte #E6EDF5, texte secondaire #8FA3B8, accent cyan #49D6E8,
#   validation #35D399, erreur #F87171.
err_txt = "#f05656"

err_dark = "rgba(248, 113, 113, 1)"  # #F87171
err_dark_muted = "rgba(248, 113, 113, 0.75)"

err = "rgba(248, 113, 113, 1)"  # #F87171
err_muted = "rgba(239, 68, 68, 1)"

# Neutres bleu-gris bâtis sur la palette sombre : le mode sombre se distingue
# par la lumière (c950 = fond, c900 = panneau, c800 = bordure), pas par la
# teinte. Les tons hauts restent francs pour des filets lisibles en clair.
neutral = colors.Color(
    name="abyss",
    c50="#f6f8fb",
    c100="#e6edf5",
    c200="#c7d3e0",
    c300="#8fa3b8",
    c400="#64788c",
    c500="#4b5d70",
    c600="#3a4a5a",
    c700="#2c3a49",
    c800="#1d2a3b",
    c900="#0c121d",
    c950="#070b12",
)

# Accent unique cyan, centré sur #49D6E8 (c400) : un seul ton, pas de dégradé.
accent = "*primary_400"
accent_strong = "*primary_600"
accent_strong_hover = "*primary_700"
accent_soft = "*primary_100"

cyan = colors.Color(
    name="cyan",
    c50="#f0fbfe",
    c100="#d9f5fb",
    c200="#b5ecf6",
    c300="#84e0ef",
    c400="#49d6e8",
    c500="#2cc3d9",
    c600="#1ba6bd",
    c700="#1a849a",
    c800="#1b6b7d",
    c900="#1c5967",
    c950="#123a44",
)


common = dict(
    # element colours
    color_accent=accent,
    # shadows : nettes, courtes, jamais lumineuses
    shadow_drop="0 1px 2px rgb(7 11 18 / 0.35)",
    shadow_drop_lg="0 2px 6px rgb(7 11 18 / 0.45)",
    # layout atoms
    block_label_margin="*spacing_md",
    block_label_padding="*spacing_xl",
    block_label_shadow="none",
    layout_gap="*spacing_sm",
    section_header_text_size="*text_lg",
    # buttons
    button_shadow="none",
    button_shadow_active="none",
    button_shadow_hover="none",
    # -----
)
dark_mode = dict(
    # body attributes
    body_text_color_subdued_dark="*neutral_300",
    # element colours
    background_fill_secondary_dark="*neutral_900",
    border_color_accent_dark="rgba(255,255,255,0)",
    border_color_primary_dark="*neutral_800",
    color_accent_soft_dark="*primary_950",
    # text
    link_text_color_dark="*primary_300",
    link_text_color_active_dark="*primary_200",
    link_text_color_visited_dark="*primary_400",
    # layout atoms
    block_label_background_fill_dark="*neutral_900",
    block_label_border_width_dark="0px",
    block_label_text_color_dark="*neutral_200",
    block_shadow_dark="none",
    block_title_text_color_dark="*neutral_200",
    panel_border_width_dark="0px",
    # component atoms
    checkbox_background_color_selected_dark="*primary_400",
    checkbox_border_color_focus_dark="*primary_300",
    checkbox_border_color_selected_dark="*primary_400",
    checkbox_label_background_fill_selected_dark="*primary_200",
    checkbox_label_text_color_selected_dark="*neutral_950",
    error_border_color_dark=err_dark,
    error_text_color_dark="*neutral_100",
    error_icon_color_dark=err_dark,
    input_background_fill_dark="*neutral_900",
    input_border_color_dark="*neutral_700",
    input_border_color_focus_dark="*primary_400",
    input_placeholder_color_dark="*neutral_400",
    loader_color_dark="*primary_300",
    slider_color_dark="*primary_400",
    stat_background_fill_dark="*secondary_900",
    table_border_color_dark="*neutral_800",
    table_even_background_fill_dark="*neutral_900",
    table_odd_background_fill_dark="*neutral_800",
    table_row_focus_dark="*neutral_700",
    # buttons : action en clair sur fond sombre, le cyan reste aux états
    # actifs (focus, liens, citations)
    button_primary_background_fill_dark="*neutral_100",
    button_primary_background_fill_hover_dark="*neutral_200",
    button_primary_text_color_dark="*neutral_950",
    button_secondary_background_fill_hover_dark="*neutral_700",
    button_cancel_background_fill_dark=err_dark,
    button_cancel_background_fill_hover_dark=err_dark_muted,
)
light_mode = dict(
    background_fill_primary="*neutral_50",
    background_fill_secondary="*neutral_50",
    # body attributes
    body_background_fill="*background_fill_primary",
    body_text_color_subdued="*neutral_500",
    border_color_accent="rgba(255,255,255,0)",
    border_color_primary="*neutral_200",
    color_accent_soft=accent_soft,
    # text
    link_text_color="*primary_700",
    link_text_color_visited="*primary_600",
    # layout atoms
    block_label_border_width="0px",
    block_label_background_fill="white",
    block_label_text_color="*neutral_500",
    block_shadow="none",
    block_title_text_color="*neutral_600",
    panel_border_width="0px",
    # component atoms
    checkbox_background_color_selected="*primary_600",
    checkbox_border_color_focus="*primary_500",
    checkbox_border_color_selected="*primary_600",
    checkbox_label_border_color="*primary_200",
    error_background_fill="*background_fill_primary",
    error_border_color=err_muted,
    error_text_color="*neutral_800",
    input_background_fill="white",
    input_border_color="*neutral_300",
    input_border_color_focus="*primary_600",
    input_placeholder_color="*neutral_400",
    loader_color="*primary_500",
    slider_color="*primary_600",
    stat_background_fill="*secondary_100",
    table_border_color="*neutral_200",
    table_even_background_fill="white",
    table_odd_background_fill="*neutral_100",
    table_row_focus="*secondary_200",
    # buttons
    button_primary_background_fill=accent_strong,
    button_primary_background_fill_hover=accent_strong_hover,
    button_primary_text_color="*neutral_50",
    button_secondary_background_fill="*neutral_200",
    button_secondary_background_fill_hover="*neutral_300",
    button_cancel_background_fill=err_muted,
    button_cancel_background_fill_hover=err,
    button_cancel_text_color="*neutral_50",
)


class Kotaemon(Base):
    """
    Official theme of Kotaemon.
    Public version: https://huggingface.co/spaces/lone17/kotaemon

    Visual direction: dark "scientific research console" — Inter for the UI,
    Space Grotesk for the wordmark and large headings, IBM Plex Mono for
    metadata and technical states. Les trois familles sont **embarquées**
    (`.woff2` dans `assets/fonts`, déclarées en `@font-face` par
    `assets/css/main.css`) : plus aucun `@import` vers Google Fonts, donc plus
    de repli sur les polices système dans un déploiement isolé.

    Les clés de couleur ci-dessous restent les valeurs par défaut de Gradio
    (repli si la feuille ne charge pas) : les valeurs effectives sont dérivées
    des jetons `--brained-*` par `assets/css/main.css`.
    """

    def __init__(
        self,
        *,
        primary_hue: colors.Color | str = cyan,
        secondary_hue: colors.Color | str = neutral,
        neutral_hue: colors.Color | str = neutral,
        spacing_size: sizes.Size | str = sizes.spacing_sm,
        radius_size: sizes.Size | str = sizes.radius_sm,
        text_size: sizes.Size | str = sizes.text_md,
        font: fonts.Font | str | Iterable[fonts.Font | str] = (
            "Inter",
            "ui-sans-serif",
            "system-ui",
            "-apple-system",
            "Segoe UI",
            "sans-serif",
        ),
        font_mono: fonts.Font | str | Iterable[fonts.Font | str] = (
            "IBM Plex Mono",
            "ui-monospace",
            "SFMono-Regular",
            "Menlo",
            "Consolas",
            "monospace",
        ),
    ):
        # ``fonts.GoogleFont`` ne produit qu'un ``@import`` vers Google Fonts :
        # sur une installation isolée (Docker sans accès Internet) le
        # téléchargement échoue sans erreur et ce sont les familles système
        # listées ensuite qui s'appliquent. Les familles sont donc nommées ici
        # seulement, et servies par les ``@font-face`` de ``assets/css/main.css``
        # (fichiers de ``assets/fonts``, chemin autorisé par ``ALLOWED_PATHS``).
        super().__init__(
            primary_hue=primary_hue,
            secondary_hue=secondary_hue,
            neutral_hue=neutral_hue,
            spacing_size=spacing_size,
            radius_size=radius_size,
            text_size=text_size,
            font=font,
            font_mono=font_mono,
        )
        self.name = "kotaemon"
        super().set(
            **common,
            **dark_mode,
            **light_mode,
        )
