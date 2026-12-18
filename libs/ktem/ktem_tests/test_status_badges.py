"""Bandeaux de statut : les emojis deviennent des badges au rendu.

Les callbacks continuent de renvoyer ``✅``/``❌``/``⚠️``/``🔁`` (journaux,
exports et tests inchangés) ; ``StatusMarkdown`` ne les remplace qu'au moment
de l'affichage, par le balisage que ``assets/css/main.css`` met en forme.
"""

import gradio as gr
from ktem.utils.status import BADGES, StatusMarkdown, badge_html


def test_each_status_emoji_becomes_a_badge():
    for emoji, (kind, label) in BADGES.items():
        html = badge_html(f"{emoji} Saved in `saves/chat.json`")
        assert f'class="brained-badge brained-badge--{kind}"' in html
        assert f">{label}</span>" in html
        assert emoji not in html
        assert "Saved in `saves/chat.json`" in html


def test_badge_keeps_the_rest_of_the_message():
    html = badge_html("❌ Search failed: TimeoutError: boom")
    assert html.startswith('<span class="brained-badge brained-badge--error">')
    assert html.endswith("Search failed: TimeoutError: boom")


def test_plain_text_is_untouched():
    text = "Search details (trace, partial errors)"
    assert badge_html(text) == text


def test_warning_without_variation_selector():
    """``⚠`` seul (sans U+FE0F) doit aussi devenir un badge ambre."""
    assert "brained-badge--warn" in badge_html("⚠ a preset already exists")


def test_the_component_renders_the_badge_but_not_the_emoji():
    component = StatusMarkdown()
    rendered = component.postprocess("✅ Preset saved")
    assert "brained-badge--ok" in rendered
    assert "✅" not in rendered
    # une valeur vide traverse sans erreur
    assert component.postprocess("") == ""


def test_the_component_is_still_a_markdown_block():
    """Les événements Gradio vérifient le type de sortie : il reste un Markdown."""
    assert isinstance(StatusMarkdown(), gr.Markdown)


def test_the_frontend_receives_a_known_component_name():
    """Gradio dérive le composant Svelte du nom de classe.

    Sans ces deux surcharges, la configuration envoie ``statusmarkdown``, que
    le front-end ne connaît pas : la page reste sur « Chargement… ».
    """
    component = StatusMarkdown()
    assert component.get_block_name() == "markdown"
    assert component.get_block_class() == "markdown"
