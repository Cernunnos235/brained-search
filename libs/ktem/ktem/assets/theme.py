from typing import Iterable

from gradio.themes import Soft
from gradio.themes.utils import colors, fonts, sizes

err_txt = "#f05656"

err_dark = "rgba(228, 98, 98, 1)"
err_dark_muted = "rgba(228, 98, 98, 0.75)"

err = "rgba(255, 93, 93, 1)"
err_muted = "rgba(237, 80, 80, 1)"

# Gris propres au thème : neutres, sans bleu, et relevés dans les tons sombres
# (c950 → c600) pour que les surfaces du mode sombre se distinguent par la
# lumière et non par la teinte. Les tons hauts restent francs : c'est ce qui
# rend les filets lisibles sans accent coloré.
graphite = colors.Color(
    name="graphite",
    c50="#f7f8f8",
    c100="#ebeced",
    c200="#dcdedf",
    c300="#c4c7c9",
    c400="#9aa0a4",
    c500="#767c81",
    c600="#575d62",
    c700="#3d4348",
    c800="#2c3135",
    c900="#22262a",
    c950="#1b1e21",
)

# Accent unique, acier/cyan : c'est lui qui remplace le dégradé émeraude → bleu
# de Soft, lequel donnait l'aspect « néon ». Un seul ton, donc pas de dégradé
# à maintenir et un contraste texte/fond calculable.
accent = "*primary_600"
accent_strong = "*primary_700"
accent_strong_hover = "*primary_800"
accent_soft = "*primary_100"


common = dict(
    # element colours
    color_accent=accent,
    # shadows : nettes, courtes, jamais lumineuses
    shadow_drop="0 1px 2px rgb(15 23 42 / 0.08)",
    shadow_drop_lg="0 2px 6px rgb(15 23 42 / 0.10)",
    # layout atoms
    block_label_margin="*spacing_xl",
    block_label_padding="*spacing_xl",
    block_label_shadow="none",
    layout_gap="*spacing_xxl",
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
    border_color_primary_dark="*neutral_600",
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
    checkbox_background_color_selected_dark="*primary_500",
    checkbox_border_color_focus_dark="*primary_400",
    checkbox_border_color_selected_dark="*primary_500",
    checkbox_label_background_fill_selected_dark="*primary_200",
    checkbox_label_text_color_selected_dark="*neutral_900",
    error_border_color_dark=err_dark,
    error_text_color_dark="*neutral_100",
    error_icon_color_dark=err_dark,
    input_background_fill_dark="*neutral_900",
    input_border_color_dark="*neutral_600",
    input_border_color_focus_dark="*primary_500",
    input_placeholder_color_dark="*neutral_400",
    loader_color_dark="*primary_300",
    slider_color_dark="*primary_400",
    stat_background_fill_dark="*secondary_900",
    table_border_color_dark="*neutral_600",
    table_even_background_fill_dark="*neutral_900",
    table_odd_background_fill_dark="*neutral_800",
    table_row_focus_dark="*neutral_600",
    # buttons
    button_primary_background_fill_dark="*primary_600",
    button_primary_background_fill_hover_dark="*primary_500",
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
    body_text_color_subdued="*neutral_600",
    border_color_accent="rgba(255,255,255,0)",
    border_color_primary="*neutral_300",
    color_accent_soft=accent_soft,
    # text
    link_text_color="*primary_700",
    link_text_color_visited="*primary_600",
    # layout atoms
    block_label_border_width="0px",
    block_label_background_fill="white",
    block_label_text_color="*neutral_600",
    block_shadow="none",
    block_title_text_color="*neutral_700",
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
    input_placeholder_color="*neutral_500",
    loader_color="*primary_500",
    slider_color="*primary_600",
    stat_background_fill="*secondary_100",
    table_border_color="*neutral_300",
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


class Kotaemon(Soft):
    """
    Official theme of Kotaemon.
    Public version: https://huggingface.co/spaces/lone17/kotaemon
    """

    def __init__(
        self,
        *,
        primary_hue: colors.Color | str = colors.sky,
        secondary_hue: colors.Color | str = graphite,
        neutral_hue: colors.Color | str = graphite,
        spacing_size: sizes.Size | str = sizes.spacing_md,
        radius_size: sizes.Size | str = sizes.radius_sm,
        text_size: sizes.Size | str = sizes.text_md,
        font: fonts.Font | str | Iterable[fonts.Font | str] = (
            fonts.GoogleFont("Space Grotesk", weights=(400, 500, 600, 700)),
            "ui-sans-serif",
            "system-ui",
            "-apple-system",
            "Segoe UI",
            "sans-serif",
        ),
        font_mono: fonts.Font | str | Iterable[fonts.Font | str] = (
            fonts.GoogleFont("JetBrains Mono", weights=(400, 500, 700)),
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
        # listées ensuite qui s'appliquent. Elles sont donc obligatoires, et
        # tout ajout de police locale doit passer par un ``@font-face`` dans
        # ``assets/css/main.css`` (chemin autorisé par ``ALLOWED_PATHS``).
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
