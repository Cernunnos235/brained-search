"""Point d'entrée unique de brained_search.

Un seul logiciel, dont le mode de service est choisi par la configuration :

  - mode simple (défaut)  : la GUI Gradio écoute directement ;
  - KH_SSO_ENABLED=true   : la GUI est servie derrière une authentification
                            SSO (Keycloak ou Google, voir
                            AUTHENTICATION_METHOD) via FastAPI + gradiologin ;
  - KH_DEMO_MODE=true     : la GUI est servie derrière un login Google de
                            démonstration via FastAPI + authlib.

Dans tous les modes, le serveur MCP (RAG ktem + web) est démarré si
BRAINED_MCP_TOKEN est défini.
"""

import faulthandler
import os
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

# Trace de toutes les piles (SIGBUS, SIGSEGV…) sur stderr, avant les imports
# lourds qui peuvent eux-mêmes tomber.
faulthandler.enable(all_threads=True)

_ERROR_LOG = (
    Path(__file__).resolve().parent / "ktem_app_data" / "logs" / "app-errors.log"
)


def _log_exception(exc_type, exc_value, exc_tb):
    """Trace horodatée dans app-errors.log, sans changer stderr."""
    traceback.print_exception(exc_type, exc_value, exc_tb)
    try:
        _ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        with _ERROR_LOG.open("a", encoding="utf-8") as fichier:
            fichier.write(f"[{datetime.now().isoformat(timespec='seconds')}] ")
            traceback.print_exception(exc_type, exc_value, exc_tb, file=fichier)
    except OSError:
        pass


def _thread_excepthook(args):
    _log_exception(args.exc_type, args.exc_value, args.exc_traceback)


sys.excepthook = _log_exception
threading.excepthook = _thread_excepthook

from theflow.settings import settings as flowsettings  # noqa: E402

KH_APP_DATA_DIR = getattr(flowsettings, "KH_APP_DATA_DIR", ".")
KH_GRADIO_SHARE = getattr(flowsettings, "KH_GRADIO_SHARE", False)
KH_DEMO_MODE = getattr(flowsettings, "KH_DEMO_MODE", False)
KH_SSO_ENABLED = getattr(flowsettings, "KH_SSO_ENABLED", False)

# En mode démo, on applique les mêmes réglages que l'ancien point d'entrée
# dédié : racine des fichiers servis à /app, pas de gestion d'utilisateurs
# interne, pas de LightRAG. À poser AVANT l'import de ktem, qui les lit au
# moment de l'import.
if KH_DEMO_MODE:
    os.environ.setdefault("GR_FILE_ROOT_PATH", "/app")
    os.environ.setdefault("KH_FEATURE_USER_MANAGEMENT", "false")
    os.environ.setdefault("USE_LIGHTRAG", "false")

GRADIO_TEMP_DIR = os.getenv("GRADIO_TEMP_DIR", None)
# override GRADIO_TEMP_DIR if it's not set
if GRADIO_TEMP_DIR is None:
    GRADIO_TEMP_DIR = os.path.join(KH_APP_DATA_DIR, "gradio_tmp")
    os.environ["GRADIO_TEMP_DIR"] = GRADIO_TEMP_DIR

ALLOWED_PATHS = [
    "libs/ktem/ktem/assets",
    GRADIO_TEMP_DIR,
]

# None si non défini : Gradio applique alors son propre défaut (127.0.0.1),
# comme avant. launch.sh exporte 0.0.0.0 pour le conteneur.
GRADIO_SERVER_NAME = os.getenv("GRADIO_SERVER_NAME")
# Port d'écoute : GRADIO_SERVER_PORT (posé par launch.sh dans l'image), sinon
# KOTAEMON_PORT, sinon 7861 — le 7860 reste celui de l'image Kotaemon d'origine.
GRADIO_SERVER_PORT = int(
    os.getenv("GRADIO_SERVER_PORT") or os.getenv("KOTAEMON_PORT") or 7861
)

from ktem.main import App  # noqa: E402
from ktem.mcp.server import start_mcp_server  # noqa: E402


def create_gradio_demo():
    """Construit l'application Gradio et démarre le serveur MCP."""
    gradio_app = App()
    demo = gradio_app.make()
    # Endpoint MCP (RAG ktem + web) : démarre seulement si BRAINED_MCP_TOKEN
    # est défini ; l'app continue sans lui sinon.
    start_mcp_server(gradio_app)
    return gradio_app, demo


def serve_plain(gradio_app, demo):
    """Mode simple : la GUI Gradio écoute directement."""
    demo.queue().launch(
        favicon_path=gradio_app._favicon,
        inbrowser=True,
        server_name=GRADIO_SERVER_NAME,
        server_port=GRADIO_SERVER_PORT,
        allowed_paths=ALLOWED_PATHS,
        share=KH_GRADIO_SHARE,
    )


def build_sso_app(gradio_app, demo):
    """Mode SSO : FastAPI + gradiologin (Keycloak ou Google)."""
    import gradiologin as grlogin
    from decouple import config
    from fastapi import FastAPI
    from fastapi.responses import FileResponse

    authentication_method = config("AUTHENTICATION_METHOD", "GOOGLE")

    app = FastAPI()

    if authentication_method == "KEYCLOAK":
        # for authentication with Open ID by keycloak
        keycloak_server_url = config("KEYCLOAK_SERVER_URL", default="")
        keycloak_realm = config("KEYCLOAK_REALM", default="")
        grlogin.register(
            name="keycloak",
            server_metadata_url=(
                f"{keycloak_server_url}/realms/{keycloak_realm}/"
                ".well-known/openid-configuration"
            ),
            client_id=config("KEYCLOAK_CLIENT_ID", default=""),
            client_secret=config("KEYCLOAK_CLIENT_SECRET", default=""),
            client_kwargs={
                "scope": "openid email profile",
            },
        )
    else:
        # for authentication with Google
        grlogin.register(
            name="google",
            server_metadata_url=(
                "https://accounts.google.com/.well-known/openid-configuration"
            ),
            client_id=config("GOOGLE_CLIENT_ID", default=""),
            client_secret=config("GOOGLE_CLIENT_SECRET", default=""),
            client_kwargs={
                "scope": "openid email profile",
            },
        )

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        return FileResponse(gradio_app._favicon)

    grlogin.mount_gradio_app(app, demo, "/app", allowed_paths=ALLOWED_PATHS)
    return app


def build_demo_app(gradio_app, demo):
    """Mode démo : FastAPI + login Google (authlib), montage à /app."""
    import gradio as gr
    from authlib.integrations.starlette_client import OAuth, OAuthError
    from decouple import config
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse
    from starlette.config import Config
    from starlette.middleware.sessions import SessionMiddleware
    from starlette.responses import RedirectResponse

    google_client_id = config("GOOGLE_CLIENT_ID", default="")
    google_client_secret = config("GOOGLE_CLIENT_SECRET", default="")
    secret_key = config("SECRET_KEY", default="default-secret-key")

    app = FastAPI()
    starlette_config = Config(
        environ={
            "GOOGLE_CLIENT_ID": google_client_id,
            "GOOGLE_CLIENT_SECRET": google_client_secret,
        }
    )
    oauth = OAuth(starlette_config)
    oauth.register(
        name="google",
        server_metadata_url=(
            "https://accounts.google.com/.well-known/openid-configuration"
        ),
        client_kwargs={"scope": "openid email profile"},
    )
    app.add_middleware(SessionMiddleware, secret_key=secret_key)

    @app.get("/")
    def public(request: Request):
        root_url = gr.route_utils.get_root_url(request, "/", None)
        return RedirectResponse(url=f"{root_url}/app/")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        return FileResponse(gradio_app._favicon)

    @app.route("/logout")
    async def logout(request: Request):
        request.session.pop("user", None)
        return RedirectResponse(url="/")

    @app.route("/login")
    async def login(request: Request):
        root_url = gr.route_utils.get_root_url(request, "/login", None)
        redirect_uri = f"{root_url}/auth"
        return await oauth.google.authorize_redirect(request, redirect_uri)

    @app.route("/auth")
    async def auth(request: Request):
        try:
            access_token = await oauth.google.authorize_access_token(request)
        except OAuthError:
            return RedirectResponse(url="/")
        request.session["user"] = dict(access_token)["userinfo"]
        return RedirectResponse(url="/")

    return gr.mount_gradio_app(
        app,
        demo,
        path="/app",
        allowed_paths=ALLOWED_PATHS,
    )


def main():
    gradio_app, demo = create_gradio_demo()

    if KH_DEMO_MODE:
        import uvicorn

        print("KH_DEMO_MODE is true. Launching in demo mode...")
        uvicorn.run(
            build_demo_app(gradio_app, demo),
            host=GRADIO_SERVER_NAME or "0.0.0.0",
            port=GRADIO_SERVER_PORT,
        )
    elif KH_SSO_ENABLED:
        import uvicorn

        print("KH_SSO_ENABLED is true. Launching in SSO mode...")
        uvicorn.run(
            build_sso_app(gradio_app, demo),
            host=GRADIO_SERVER_NAME or "0.0.0.0",
            port=GRADIO_SERVER_PORT,
        )
    else:
        serve_plain(gradio_app, demo)


if __name__ == "__main__":
    main()
