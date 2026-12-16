import gradio as gr
from ktem.app import BasePage
from theflow.settings import settings as flowsettings

KH_DEMO_MODE = getattr(flowsettings, "KH_DEMO_MODE", False)

if not KH_DEMO_MODE:
    PLACEHOLDER_TEXT = (
        "This is the beginning of a new conversation.\n"
        "Start by uploading a file or a web URL. "
        "Visit Files tab for more options (e.g: GraphRAG)."
    )
else:
    PLACEHOLDER_TEXT = (
        "Welcome to Brained Search Demo. "
        "Start by browsing preloaded conversations to get onboard.\n"
        "Check out Hint section for more tips."
    )


class ChatPanel(BasePage):
    def __init__(self, app):
        self._app = app
        self.on_building_ui()

    def on_building_ui(self):
        self.chatbot = gr.Chatbot(
            label=self._app.app_name,
            placeholder=PLACEHOLDER_TEXT,
            show_label=False,
            elem_id="main-chat-bot",
            show_copy_button=True,
            likeable=True,
            bubble_full_width=False,
        )
        with gr.Row(elem_id="chat-input-row"):
            self.text_input = gr.MultimodalTextbox(
                interactive=True,
                scale=20,
                file_count="multiple",
                submit_btn=False,  # remplacé par le bouton ▶ carré (chat-start-btn)
                placeholder=(
                    "Type a message, use @WebSearch, or tag a file with @filename"
                ),
                container=False,
                show_label=False,
                elem_id="chat-input",
            )
            # Pictogrammes dessinés par le CSS (`main.css`, masques SVG) : le
            # libellé reste dans le bouton pour les lecteurs d'écran, il est
            # simplement masqué à l'affichage. Les glyphes Unicode ▶ / ⏹
            # n'ont pas le même dessin d'un système à l'autre.
            self.btn_start = gr.Button(
                value="Send",
                variant="primary",
                scale=0,
                min_width=48,
                elem_id="chat-start-btn",
            )
            self.btn_stop = gr.Button(
                value="Stop",
                variant="stop",
                scale=0,
                min_width=48,
                elem_id="chat-stop-btn",
            )

    def submit_msg(self, chat_input, chat_history):
        """Submit a message to the chatbot"""
        return "", chat_history + [(chat_input, None)]
