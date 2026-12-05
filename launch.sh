#!/bin/bash

if [ -z "$GRADIO_SERVER_NAME" ]; then
    export GRADIO_SERVER_NAME="0.0.0.0"
fi
if [ -z "$GRADIO_SERVER_PORT" ]; then
    # KOTAEMON_PORT permet de changer de port sans toucher au script ;
    # 7861 par défaut pour ne pas entrer en conflit avec l'image Kotaemon
    # d'origine, qui écoute sur 7860.
    export GRADIO_SERVER_PORT="${KOTAEMON_PORT:-7861}"
fi

# Un seul point d'entrée (app.py) pour tous les modes de service :
#   KH_DEMO_MODE=true   -> login Google de démonstration (authlib)
#   KH_SSO_ENABLED=true -> SSO Keycloak/Google (gradiologin)
#   sinon               -> GUI Gradio directe
# Ollama n'est lancé qu'en mode simple (les modes SSO/démo sont servis par
# uvicorn, comme auparavant).
if [ "$KH_DEMO_MODE" != "true" ] && [ "$KH_SSO_ENABLED" != "true" ]; then
    ollama serve &
fi

.venv/bin/python app.py
