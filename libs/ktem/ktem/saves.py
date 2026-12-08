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

À côté de ces exports, `saves/<kind>/<nom>.json` porte des **sauvegardes
nommées** relues par l'application : presets de l'onglet « Unified search »
(``kind="unified_search"``), runs de l'agent d'optimisation
(``kind="optimization"``) et brouillons de plugin (``kind="plugins"``). Elles
partagent une enveloppe commune (:data:`SCHEMA_VERSION`), s'écrivent de façon
atomique, refusent d'écraser sans ``overwrite=True`` et se comparent avec
:func:`diff_payloads`. Les exports déjà présents à la racine de ``saves/``
restent lisibles : :func:`list_items` et :func:`load_item` les acceptent.

Les **plugins de pipeline** vivent ici aussi, et eux pilotent l'application :
``saves/plugins/<nom>/`` est la racine par défaut du chargeur (``manifest.json``,
``plugin.py``, ``config.toml``, ``versions/``) et ``saves/pipeline_plugins.json``
porte l'allowlist et cette racine (voir
:mod:`brained_search.search_plugins.settings`). Déplacer le dossier des
sauvegardes (``BRAINED_SAVES_DIR``) déplace donc aussi les plugins.

Les **brouillons de plugin** sont des données, pas des plugins : ils
s'enregistrent sous ``saves/plugin_drafts/<nom>.json`` et ne partagent donc
plus le dossier des dossiers de plugins. Un brouillon écrit par une version
précédente sous ``saves/plugins/<nom>.json`` reste lisible
(:func:`ktem.utils.plugins.list_plugin_drafts` le liste), mais toute écriture
va dans le nouveau dossier.

Les secrets (clés d'API, jetons) sont **masqués** (``"***"``) : un fichier de
sauvegarde doit pouvoir être déplacé sans faire fuiter une clé. Au
chargement, une valeur ``"***"`` est ignorée : le champ garde sa valeur
courante. Seuls ``profiles.json``, ``category_engines.json``,
``mcp_tools.json``, ``pipeline_plugins.json`` et le dossier ``plugins/``
pilotent l'application ; tout le reste de ce qui est écrit sous ``saves/`` ne
pilote rien.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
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


def _atomic_write_json(path: Path, payload: dict) -> Path:
    """Écrit un JSON à ``path`` sans jamais laisser de fichier à moitié écrit.

    Le contenu part dans un fichier temporaire du **même répertoire** (même
    système de fichiers, donc ``os.replace`` est atomique : un lecteur voit
    l'ancien fichier ou le nouveau, jamais un mélange), synchronisé sur disque
    avant le remplacement.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    logger.info("sauvegarde écrite dans %s", path)
    return path


def _write_payload(path: Path, part: str, data) -> Path:
    payload = {
        "part": part,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": data,
    }
    return _atomic_write_json(path, payload)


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


# ---------------------------------------------------------------------------
# Sauvegardes nommées : ``saves/<kind>/<nom>.json``
# ---------------------------------------------------------------------------

#: Version de l'enveloppe écrite par :func:`save_item`.
SCHEMA_VERSION = 1

#: Sous-dossiers de ``saves/`` qui portent des sauvegardes nommées.
#:
#: ``plugins`` est **aussi** la racine par défaut des plugins de pipeline
#: (``saves/plugins/<nom>/``). Les brouillons de plugin ont donc leur propre
#: dossier, ``plugin_drafts`` : un fichier de brouillon ne cohabite plus avec
#: les dossiers de plugins, qui sont les seuls à piloter l'application.
KINDS = ("unified_search", "optimization", "plugins", "plugin_drafts")

#: Longueur maximale d'un nom (les systèmes de fichiers en acceptent 255).
MAX_NAME_CHARS = 120

#: Nom d'une sauvegarde : lettres/chiffres au départ, puis ``.``, ``-``, ``_``.
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class SaveError(ValueError):
    """Sauvegarde nommée refusée ou illisible (message affichable tel quel).

    Hérite de :class:`ValueError` : les appelants qui attrapent déjà l'erreur
    des exports (formulaires de l'onglet « Unified search ») n'ont rien à
    changer.
    """


class SaveExistsError(SaveError):
    """Le nom existe déjà et ``overwrite=True`` n'a pas été accordé."""


def _now() -> str:
    """Horodatage ISO-8601 UTC, microseconde près (format des enveloppes).

    La précision sert au tri : deux sauvegardes faites dans la même seconde
    doivent garder leur ordre réel, « la plus récente d'abord ».
    """
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def default_item_name() -> str:
    """Nom par défaut d'une sauvegarde sans nom : l'horodatage courant."""
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def clean_name(raw) -> str:
    """Nom de fichier sûr, ou :class:`SaveError` si le nom est refusé.

    Un nom ne peut pas sortir du dossier des sauvegardes : ni ``..``, ni
    séparateur de chemin, ni caractère hors ``[A-Za-z0-9._-]`` (un espace ou
    un accent dans un nom de fichier se paie en surprises selon le système).
    """
    value = str(raw or "").strip()
    if not value:
        raise SaveError("Nom de sauvegarde vide : indiquez un nom.")
    if len(value) > MAX_NAME_CHARS:
        raise SaveError(
            f"Nom trop long ({len(value)} caractères, maximum {MAX_NAME_CHARS}) : "
            f"`{value[:40]}…`."
        )
    if ".." in value or "/" in value or "\\" in value:
        raise SaveError(
            f"Nom de sauvegarde refusé : `{value}` (ni « .. » ni séparateur de "
            "chemin)."
        )
    if not _NAME_PATTERN.match(value):
        raise SaveError(
            f"Nom de sauvegarde refusé : `{value}` (lettres, chiffres, « . », "
            "« - » et « _ » uniquement, en commençant par une lettre ou un "
            "chiffre)."
        )
    return value


def kind_dir(kind: str) -> Path:
    """Dossier d'un type de sauvegarde (``saves/<kind>/``), créé au besoin."""
    if kind not in KINDS:
        raise SaveError(
            f"Type de sauvegarde inconnu : `{kind}` (attendu : "
            f"{', '.join(f'`{item}`' for item in KINDS)})."
        )
    directory = saves_dir() / kind
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _confined(path: Path) -> Path:
    """Chemin résolu, refusé s'il sort du dossier des sauvegardes."""
    root = saves_dir().resolve()
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise SaveError(f"Chemin de sauvegarde invalide `{path}` : {exc}") from exc
    if resolved != root and not resolved.is_relative_to(root):
        raise SaveError(f"Chemin hors du dossier des sauvegardes : `{path}`")
    return resolved


def item_path(kind: str, name) -> Path:
    """Chemin du fichier d'une sauvegarde nommée, confiné à ``saves/``."""
    label = clean_name(name)
    return _confined(kind_dir(kind) / f"{label}.json")


def _read_json(path: Path) -> dict:
    """Lit un fichier JSON objet, ou :class:`SaveError` avec le détail."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SaveError(f"Sauvegarde illisible `{path}` : {exc}") from exc
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise SaveError(f"Fichier JSON invalide `{path}` : {exc}") from exc
    if not isinstance(payload, dict):
        raise SaveError(f"Fichier JSON invalide `{path}` : un objet est attendu.")
    return payload


def _legacy_kind(part) -> str:
    """Type déduit du libellé d'un export à l'ancien format.

    ``"Unified search"`` → ``unified_search`` : c'est la règle qui rattache un
    fichier écrit avant les sous-dossiers au bon ``kind``.
    """
    return str(part or "").strip().lower().replace(" ", "_")


def _envelope_from(raw: dict, *, kind: str, name: str, legacy_part=None) -> dict:
    """Enveloppe commune depuis un fichier, quel que soit son format.

    Les champs inconnus sont ignorés et les champs manquants prennent leur
    valeur par défaut : un fichier ancien (``part``/``saved_at``/``data``)
    reste lisible, et un ``kind`` incohérent est refusé plutôt que deviné.
    """
    declared = str(raw.get("kind") or "").strip()
    if declared and declared != kind:
        raise SaveError(
            f"`{name}` est une sauvegarde de type `{declared}`, pas `{kind}`."
        )
    if legacy_part is not None:
        declared_part = _legacy_kind(raw.get("part"))
        if declared_part and declared_part != kind:
            raise SaveError(
                f"`{name}` est un export « {raw.get('part')} », pas `{kind}`."
            )
        saved_at = str(raw.get("saved_at") or "")
        data = raw.get("data")
        return {
            "schema_version": 0,
            "kind": kind,
            "name": name,
            "created_at": saved_at,
            "updated_at": saved_at,
            "metadata": {"legacy": True},
            "payload": data if isinstance(data, dict) else {},
        }
    metadata = raw.get("metadata")
    payload = raw.get("payload")
    created_at = str(raw.get("created_at") or "")
    return {
        "schema_version": int(raw.get("schema_version") or 0) or SCHEMA_VERSION,
        "kind": kind,
        "name": str(raw.get("name") or name),
        "created_at": created_at,
        "updated_at": str(raw.get("updated_at") or created_at),
        "metadata": metadata if isinstance(metadata, dict) else {},
        "payload": payload if isinstance(payload, dict) else {},
    }


def _one_line(value: str, limit: int = 80) -> str:
    """Première ligne d'un texte, bornée : un résumé tient sur une ligne."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _summary_of(envelope: dict) -> str:
    """Résumé court d'une sauvegarde, pour une liste ou un menu déroulant."""
    metadata = envelope.get("metadata") or {}
    payload = envelope.get("payload") or {}
    for source in (metadata, payload):
        for key in ("summary", "title", "objective", "query", "brief", "url"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return _one_line(value)
    keys = list(payload)
    if not keys:
        return ""
    shown = ", ".join(keys[:5])
    more = "" if len(keys) <= 5 else f" (+{len(keys) - 5})"
    return _one_line(f"{len(keys)} clé(s) : {shown}{more}", 120)


def save_item(
    kind: str,
    name,
    payload: dict,
    *,
    metadata: dict | None = None,
    overwrite: bool = False,
) -> Path:
    """Écrit une sauvegarde nommée dans ``saves/<kind>/<nom>.json``.

    ``name`` vide reçoit l'horodatage courant. Un nom déjà pris lève
    :class:`SaveExistsError` tant que ``overwrite`` n'est pas accordé : la
    règle « ne pas écraser sans confirmation » tient donc par le code, pas
    seulement par la consigne donnée à un agent. Les secrets du ``payload``
    et des ``metadata`` sont masqués avant écriture.
    """
    if kind not in KINDS:
        raise SaveError(
            f"Type de sauvegarde inconnu : `{kind}` (attendu : "
            f"{', '.join(f'`{item}`' for item in KINDS)})."
        )
    if not isinstance(payload, dict):
        raise SaveError("Le contenu d'une sauvegarde doit être un objet JSON.")
    if metadata is not None and not isinstance(metadata, dict):
        raise SaveError("Les métadonnées d'une sauvegarde doivent être un objet JSON.")

    raw_name = str(name or "").strip()
    label = clean_name(raw_name) if raw_name else default_item_name()
    path = item_path(kind, label)

    created_at = _now()
    if path.is_file():
        if not overwrite:
            raise SaveExistsError(
                f"« {label} » existe déjà dans `{kind}/` : utilisez "
                "`overwrite=True` pour l'écraser, ou choisissez un autre nom."
            )
        try:
            created_at = load_item(kind, label).get("created_at") or created_at
        except SaveError:  # illisible : on le remplace, rien à préserver
            logger.info("sauvegarde illisible remplacée : %s", path)

    envelope = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "name": label,
        "created_at": created_at,
        "updated_at": _now(),
        "metadata": mask_secrets(dict(metadata or {})),
        "payload": mask_secrets(payload),
    }
    return _atomic_write_json(path, envelope)


def _item_row(kind: str, path: Path, *, legacy_part=None) -> dict:
    """Ligne de liste d'un fichier : nom, dates, résumé, erreur éventuelle."""
    row: dict = {
        "name": path.stem,
        "kind": kind,
        "path": str(path),
        "created_at": "",
        "updated_at": "",
        "summary": "",
        "error": "",
        "legacy": legacy_part is not None,
    }
    try:
        raw = _read_json(path)
        envelope = _envelope_from(
            raw, kind=kind, name=path.stem, legacy_part=legacy_part
        )
    except SaveError as exc:
        row["error"] = str(exc)
        return row
    row["name"] = envelope["name"]
    row["created_at"] = envelope["created_at"]
    row["updated_at"] = envelope["updated_at"]
    row["summary"] = _summary_of(envelope)
    return row


def list_items(kind: str) -> list[dict]:
    """Sauvegardes d'un type, les plus récentes d'abord.

    Chaque ligne porte ``name``, ``created_at``, ``updated_at``, ``summary``
    et ``error`` (rempli pour un fichier corrompu, qui reste listé pour que
    l'interface puisse le signaler au lieu de le faire disparaître). Les
    exports à l'ancien format encore à la racine de ``saves/`` sont inclus
    quand leur libellé désigne ce type.
    """
    directory = kind_dir(kind)
    rows = [_item_row(kind, path) for path in sorted(directory.glob("*.json"))]
    for path in sorted(saves_dir().glob("*.json")):
        if not path.is_file():
            continue
        try:
            raw = _read_json(path)
        except SaveError:
            continue
        part = raw.get("part")
        if "payload" in raw or not part or _legacy_kind(part) != kind:
            continue
        rows.append(_item_row(kind, path, legacy_part=part))
    rows.sort(key=lambda row: row["name"])
    rows.sort(key=lambda row: row.get("updated_at") or "", reverse=True)
    return rows


def load_item(kind: str, name) -> dict:
    """Enveloppe complète d'une sauvegarde nommée.

    Retourne ``schema_version``, ``kind``, ``name``, ``created_at``,
    ``updated_at``, ``metadata`` et ``payload``. Un nom absent du sous-dossier
    est cherché à la racine de ``saves/`` (ancien format des exports) ; un
    fichier absent, illisible ou d'un autre type lève :class:`SaveError`.
    """
    label = clean_name(name)
    path = item_path(kind, label)
    if path.is_file():
        return _envelope_from(_read_json(path), kind=kind, name=label)
    legacy = _confined(saves_dir() / f"{label}.json")
    if legacy.is_file():
        raw = _read_json(legacy)
        return _envelope_from(
            raw, kind=kind, name=label, legacy_part=str(raw.get("part") or "")
        )
    raise SaveError(f"Sauvegarde `{label}` introuvable dans `{kind}/`.")


def delete_item(kind: str, name) -> Path:
    """Supprime une sauvegarde nommée et retourne le chemin effacé."""
    path = item_path(kind, name)
    if not path.is_file():
        raise SaveError(f"Sauvegarde `{clean_name(name)}` introuvable dans `{kind}/`.")
    path.unlink()
    logger.info("sauvegarde supprimée : %s", path)
    return path


#: Nombre d'écarts détaillés dans le résumé Markdown d'un diff.
_DIFF_DETAIL_LIMIT = 8


def diff_payloads(payload_a, payload_b) -> dict:
    """Écarts entre deux contenus de sauvegarde, prêts pour l'UI ou un LLM.

    Les clés sont des chemins pointés (``settings.max_urls``). Une valeur qui
    n'est pas un objet des deux côtés est comparée en bloc : une liste
    modifiée apparaît entière plutôt que ligne à ligne, ce qui garde le
    résultat compact. Le retour porte ``added``, ``removed``, ``changed``,
    ``unchanged_count`` et ``summary_md``.
    """
    added: dict = {}
    removed: dict = {}
    changed: dict = {}
    unchanged = 0

    def walk(node_a, node_b, prefix: str) -> None:
        nonlocal unchanged
        if isinstance(node_a, dict) and isinstance(node_b, dict):
            for key, value in node_a.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                if key in node_b:
                    walk(value, node_b[key], path)
                else:
                    removed[path] = value
            for key, value in node_b.items():
                if key not in node_a:
                    path = f"{prefix}.{key}" if prefix else str(key)
                    added[path] = value
            return
        if node_a == node_b:
            unchanged += 1
        else:
            changed[prefix or "(contenu)"] = {"a": node_a, "b": node_b}

    walk(payload_a, payload_b, "")
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "unchanged_count": unchanged,
        "summary_md": _diff_summary_md(added, removed, changed, unchanged),
    }


def _diff_summary_md(added: dict, removed: dict, changed: dict, unchanged: int) -> str:
    """Résumé Markdown borné d'un diff : les compteurs, puis quelques écarts."""
    lines = [
        f"**{len(added)}** ajouté(s) · **{len(removed)}** retiré(s) · "
        f"**{len(changed)}** modifié(s) · {unchanged} identique(s)"
    ]
    sections = (
        ("Ajouté", added, lambda value: f"`{value}`"),
        ("Retiré", removed, lambda value: f"`{value}`"),
        (
            "Modifié",
            changed,
            lambda value: (
                f"`{_one_line(str(value.get('a')))}` → "
                f"`{_one_line(str(value.get('b')))}`"
            ),
        ),
    )
    for title, values, render in sections:
        if not values:
            continue
        shown = list(values.items())[:_DIFF_DETAIL_LIMIT]
        lines.append(f"\n**{title}**")
        lines.extend(f"- `{path}` : {render(value)}" for path, value in shown)
        if len(values) > len(shown):
            lines.append(f"- … et {len(values) - len(shown)} autre(s)")
    return "\n".join(lines)


def dump_llms() -> list:
    """Entrées du pool LLM : nom, réglage (secrets masqués), défauts par rôle."""
    from ktem.llms.db import LLMTable, engine
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    rows = []
    with Session(engine) as session:
        items: list[LLMTable] = list(session.scalars(select(LLMTable)))
        for item in items:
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
    from ktem.embeddings.db import EmbeddingTable, engine
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    rows = []
    with Session(engine) as session:
        items: list[EmbeddingTable] = list(session.scalars(select(EmbeddingTable)))
        for item in items:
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
    from ktem.rerankings.db import RerankingTable, engine
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    rows = []
    with Session(engine) as session:
        items: list[RerankingTable] = list(session.scalars(select(RerankingTable)))
        for item in items:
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
    from ktem.index.models import Index, engine
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    rows = []
    with Session(engine) as session:
        items: list[Index] = list(session.scalars(select(Index)))
        for item in items:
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
    from ktem.db.engine import engine as db_engine
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    indices = []
    for index in getattr(app.index_manager, "indices", []) or []:
        entry: dict = {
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
    from ktem.mcp.db import MCPTable, engine
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    rows = []
    with Session(engine) as session:
        items: list[MCPTable] = list(session.scalars(select(MCPTable)))
        for item in items:
            rows.append({"name": item.name, "config": mask_secrets(item.config)})
    return rows


def dump_conversations(user_id) -> list:
    """Conversations d'un utilisateur : messages, réglages, dates.

    Le ``data_source`` de chaque conversation est exporté en entier (messages,
    réglages du chat, fichiers courants, suggestions) : c'est la donnée de
    l'onglet Chat, et elle ne contient pas de secret d'API.
    """
    from ktem.db.models import Conversation, engine
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    rows = []
    with Session(engine) as session:
        statement = (
            select(Conversation)
            .where(Conversation.user == user_id)
            .order_by(Conversation.date_created.desc())  # type: ignore
        )
        items: list[Conversation] = list(session.scalars(statement))
        for item in items:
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
    rendered = gr.File(label="Saved file", elem_id=element_id, interactive=False)
    button.click(
        _save,
        inputs=[],
        outputs=[status, rendered],
        show_progress="hidden",
    ).then(None, js=auto_download_js(element_id))
    return button, status
