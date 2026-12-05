"""Sauvegardes JSON par partie de l'appli (dossier ``saves/`` à la racine).

Chaque partie de l'application — onglets principaux, sous-onglets de
Resources, chaque outil du serveur MCP — peut écrire l'état actuel de ses
**réglages** et de ses **données** dans un fichier JSON. Le dossier par
défaut est ``<racine du dépôt>/saves`` ; il se choisit par la variable
d'environnement ``BRAINED_SAVES_DIR`` (chemin absolu), et le fichier de
réglages de l'onglet « Unified search » accepte n'importe quel chemin (absolu,
ou relatif au dossier des sauvegardes).

Les **réglages** se relisent : « Load » dans l'onglet « Unified search »
remplit le formulaire depuis le fichier, et « Apply » rend les réglages
effectifs pour l'outil MCP sélectionné (``profiles.json``). Les exports de
**données** (conversations, documents, pools) ne sont pas relus : ce sont des
sauvegardes à consulter ou copier.

Les secrets (clés d'API, jetons) sont **masqués** (``"***"``) : un fichier de
sauvegarde doit pouvoir être déplacé sans faire fuiter une clé. Au
chargement, une valeur ``"***"`` est ignorée : le champ garde sa valeur
courante. Seuls ``profiles.json``, ``category_engines.json`` et
``mcp_tools.json`` pilotent l'application ; tout ce qui est écrit sous
``saves/`` ne pilote rien.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# Clés dont la valeur est un secret, quelle que soit la partie exportée.
_SECRET_SUFFIXES = ("_key", "_token")
_SECRET_NAMES = {
    "key",
    "token",
    "secret",
    "password",
    "api_key",
    "authorization",
    "credentials",
    "bearer",
}

#: Valeur écrite à la place d'un secret.
MASK = "***"


def repo_root() -> Path:
    """Racine du dépôt (le parent des données de l'app, toujours absolu)."""
    from theflow.settings import settings as flowsettings

    app_data = Path(str(getattr(flowsettings, "KH_APP_DATA_DIR", "ktem_app_data")))
    return app_data.resolve().parent


def saves_dir() -> Path:
    """Dossier des sauvegardes : ``BRAINED_SAVES_DIR``, sinon ``<racine>/saves``."""
    from theflow.settings import settings as flowsettings

    configured = str(getattr(flowsettings, "BRAINED_SAVES_DIR", "") or "").strip()
    if configured:
        directory = Path(configured)
    else:
        directory = repo_root() / "saves"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def resolve_save_path(raw) -> Path:
    """Chemin d'un fichier de sauvegarde : absolu tel quel, sinon dans ``saves/``.

    Un chemin vide reçoit le nom par défaut ``unified_search.json`` (le
    fichier de réglages de l'onglet « Unified search »).
    """
    value = str(raw or "").strip() or "unified_search.json"
    path = Path(value)
    if not path.is_absolute():
        path = saves_dir() / path
    return path


def _write_payload(path: Path, part: str, data) -> Path:
    payload = {
        "part": part,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": data,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)
    logger.info("sauvegarde « %s » écrite dans %s", part, path)
    return path


def save_part(filename: str, part: str, data) -> Path:
    """Écrit l'état d'une partie, retourne le chemin du fichier écrit.

    ``filename`` est relatif à :func:`saves_dir` (les outils écrivent sous
    ``tools/``) ; ``part`` est le libellé de la partie, répété dans le JSON
    pour qu'un fichier ouvert hors de l'appli se reconnaisse seul.
    """
    return _write_payload(saves_dir() / filename, part, data)


def write_save(path, part: str, data) -> Path:
    """Écrit une sauvegarde à un chemin choisi (voir :func:`resolve_save_path`)."""
    return _write_payload(resolve_save_path(path), part, data)


def read_save(path) -> dict:
    """Relit le contenu (``data``) d'un fichier écrit par :func:`write_save`.

    Un fichier absent, vide ou mal formé lève une :class:`ValueError` avec un
    message affichable — le formulaire n'est pas touché.
    """
    target = resolve_save_path(path)
    if not target.is_file():
        raise ValueError(f"File not found: `{target}`")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            raise ValueError("no “data” object in the file")
        return payload["data"]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Cannot read `{target}`: {exc}") from exc


def is_secret_key(name: str) -> bool:
    """Une clé de réglage dont la valeur ne doit pas quitter la machine."""
    value = str(name).strip().strip('"').strip("'").lower()
    return value in _SECRET_NAMES or value.endswith(_SECRET_SUFFIXES)


def mask_secrets(value):
    """Remplace récursivement les valeurs secrètes par :data:`MASK`."""
    if isinstance(value, dict):
        return {
            key: MASK if is_secret_key(key) else mask_secrets(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [mask_secrets(item) for item in value]
    return value


def dump_llms() -> list:
    """Entrées du pool LLM : nom, réglage (secrets masqués), défauts par rôle."""
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from ktem.llms.db import LLMTable, engine

    rows = []
    with Session(engine) as session:
        for (item,) in session.execute(select(LLMTable)):
            rows.append(
                {
                    "name": item.name,
                    "spec": mask_secrets(item.spec),
                    "default_chat": bool(item.default),
                    "default_deep_research": bool(item.default_deep_research),
                    "default_optimization": bool(item.default_optimization),
                }
            )
    return rows


def dump_embeddings() -> list:
    """Entrées du pool des embeddings : nom, réglage, défaut."""
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from ktem.embeddings.db import EmbeddingTable, engine

    rows = []
    with Session(engine) as session:
        for (item,) in session.execute(select(EmbeddingTable)):
            rows.append(
                {
                    "name": item.name,
                    "spec": mask_secrets(item.spec),
                    "default": bool(item.default),
                }
            )
    return rows


def dump_rerankings() -> list:
    """Entrées du pool des rerankers : nom, réglage, défaut."""
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from ktem.rerankings.db import RerankingTable, engine

    rows = []
    with Session(engine) as session:
        for (item,) in session.execute(select(RerankingTable)):
            rows.append(
                {
                    "name": item.name,
                    "spec": mask_secrets(item.spec),
                    "default": bool(item.default),
                }
            )
    return rows


def dump_indices() -> list:
    """Collections d'index : nom, type, réglages administrateur."""
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from ktem.index.models import Index, engine

    rows = []
    with Session(engine) as session:
        for (item,) in session.execute(select(Index)):
            rows.append(
                {
                    "id": item.id,
                    "name": item.name,
                    "index_type": item.index_type,
                    "config": mask_secrets(item.config),
                }
            )
    return rows


def dump_index_sources(app) -> list:
    """Documents indexés, index par index (données de l'onglet Files)."""
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from ktem.db.engine import engine as db_engine

    indices = []
    for index in getattr(app.index_manager, "indices", []) or []:
        entry = {
            "id": getattr(index, "id", None),
            "name": getattr(index, "name", ""),
            "documents": [],
        }
        table = getattr(index, "_resources", {}).get("Source")
        if table is not None:
            with Session(db_engine) as session:
                for (item,) in session.execute(select(table)):
                    entry["documents"].append(
                        {
                            "id": getattr(item, "id", None),
                            "name": getattr(item, "name", None),
                            "user": getattr(item, "user", None),
                            "size": getattr(item, "size", None),
                            "note": getattr(item, "note", None) or {},
                            "date_created": str(getattr(item, "date_created", "")),
                        }
                    )
        indices.append(entry)
    return indices


def dump_mcp_servers() -> list:
    """Serveurs MCP enregistrés : nom et configuration (secrets masqués)."""
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from ktem.mcp.db import MCPTable, engine

    rows = []
    with Session(engine) as session:
        for (item,) in session.execute(select(MCPTable)):
            rows.append({"name": item.name, "config": mask_secrets(item.config)})
    return rows


def dump_conversations(user_id) -> list:
    """Conversations d'un utilisateur : messages, réglages, dates.

    Le ``data_source`` de chaque conversation est exporté en entier (messages,
    réglages du chat, fichiers courants, suggestions) : c'est la donnée de
    l'onglet Chat, et elle ne contient pas de secret d'API.
    """
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from ktem.db.models import Conversation, engine

    rows = []
    with Session(engine) as session:
        statement = (
            select(Conversation)
            .where(Conversation.user == user_id)
            .order_by(Conversation.date_created.desc())  # type: ignore
        )
        for (item,) in session.execute(statement):
            rows.append(
                {
                    "id": item.id,
                    "name": item.name,
                    "is_public": bool(item.is_public),
                    "date_created": str(item.date_created),
                    "date_updated": str(item.date_updated),
                    "data_source": item.data_source or {},
                }
            )
    return rows


def saved_message(path: Path) -> str:
    """Message de statut affiché après une sauvegarde."""
    return f"Saved to `{path}` — an export, never read back by the app."


def saved_message_many(paths) -> str:
    lines = "\n".join(f"- `{path}`" for path in paths)
    return f"Saved (export files, never read back by the app):\n{lines}"


def auto_download_js(elem_id: str) -> str:
    """JS qui déclenche le téléchargement d'un fichier rendu par ``gr.File``.

    Cliquer le lien du fichier, c'est le geste qui ouvre la boîte
    « Enregistrer sous » du navigateur quand il est réglé pour demander
    (« Toujours demander où enregistrer ») ; sinon le fichier va au dossier
    de téléchargement. L'attribut ``download`` est posé s'il manque : sans
    lui, un navigateur afficherait le JSON au lieu de le télécharger. Un
    petit délai laisse le DOM recevoir le fichier.
    """
    return (
        "() => { setTimeout(() => {"
        f" const links = document.querySelectorAll('#{elem_id} a');"
        " if (!links.length) { return; }"
        " const link = links[links.length - 1];"
        " if (!link.hasAttribute('download')) {"
        " link.setAttribute('download', '');"
        " }"
        " link.click();"
        " }, 300); }"
    )


def _element_id(filename: str) -> str:
    """Identifiant DOM stable du fichier rendu pour une partie."""
    slug = "".join(ch if ch.isalnum() else "-" for ch in filename.lower())
    return "saves-" + "-".join(part for part in slug.split("-") if part)


def add_export_control(
    filename: str,
    part: str,
    dump,
    label: str = "Save to file",
    download: bool = True,
):
    """Bouton de sauvegarde + statut, créés et câblés à l'endroit de l'appel.

    À appeler dans le ``on_building_ui`` d'une page : le bouton apparaît à
    l'endroit de l'appel et le clic écrit ``saves/<filename>`` avec la valeur
    retournée par ``dump()`` à ce moment-là.

    Avec ``download`` (par défaut), le clic **lance aussi le téléchargement**
    du fichier écrit : une page web ne peut pas ouvrir elle-même de boîte
    « Enregistrer sous », c'est le navigateur qui décide (réglage « Toujours
    demander où enregistrer »). Le fichier reste affiché, cliquable, pour un
    navigateur qui bloque le téléchargement automatique. ``download=False`` :
    écriture serveur simple, sans téléchargement (MCP Servers, MCP tools).
    """
    import gradio as gr

    with gr.Row():
        button = gr.Button(label, size="sm", scale=0)
        status = gr.Markdown()

    def _save():
        path = save_part(filename, part, dump())
        return saved_message(path), str(path)

    def _save_only():
        path = save_part(filename, part, dump())
        return saved_message(path)

    if not download:
        button.click(_save_only, inputs=[], outputs=[status], show_progress="hidden")
        return button, status

    element_id = _element_id(filename)
    rendered = gr.File(
        label="Saved file", elem_id=element_id, interactive=False
    )
    button.click(
        _save,
        inputs=[],
        outputs=[status, rendered],
        show_progress="hidden",
    ).then(None, js=auto_download_js(element_id))
    return button, status
