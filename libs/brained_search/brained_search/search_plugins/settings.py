"""Réglages persistés des plugins de pipeline : une seule source de vérité.

L'allowlist (``BRAINED_PIPELINE_PLUGINS``) et la racine
(``BRAINED_PIPELINE_PLUGINS_DIR``) ne sont pas une seconde configuration :
elles sont écrites par l'application dans ``pipeline_plugins.json``. Ce module
est le **seul** endroit qui sait où vit ce fichier, comment le lire et comment
l'écrire. L'application (``ktem.brained_search_bridge``) et le serveur MCP
autonome (:mod:`brained_search.mcp_server`) l'appellent tous les deux : les
deux processus lisent donc la même allowlist, et il n'y a pas de liste à tenir
à jour en double.

Chemin du fichier — le premier trouvé gagne
-------------------------------------------
1. ``BRAINED_PIPELINE_PLUGINS_CONFIG`` : chemin **du fichier** (pas du
   dossier). Surcharge de déploiement, utile quand le serveur autonome ne
   partage pas le dossier de données de l'application ;
2. ``<dossier des sauvegardes>/pipeline_plugins.json`` : ``BRAINED_SAVES_DIR``
   s'il est posé, sinon ``saves/`` sous la **racine de l'application**, donc à
   côté des autres sauvegardes et non plus dans ``ktem_app_data``.

La racine de l'application est le parent de ``KH_APP_DATA_DIR``
(``ktem_app_data`` par défaut, à côté de ``flowsettings.py``) : l'image Docker
écrit donc dans ``/app/saves``. L'application, elle, passe son
``KH_APP_DATA_DIR`` **résolu** (argument ``app_data_dir``) : elle n'a besoin
d'aucune variable pour se trouver, et ``BRAINED_SAVES_DIR`` — exporté par
``flowsettings.py`` — reste prioritaire pour retrouver le même dossier que
``ktem.saves``.

Précédence des valeurs : fichier puis environnement
---------------------------------------------------
Le fichier est la **base**, une variable d'environnement est une **surcharge
de déploiement**. Une variable *présente* dans l'environnement — même vide —
l'emporte : c'est le moyen de retirer tous les plugins sur un déploiement sans
toucher au fichier. :func:`apply_settings_to_environment` ne pose donc une
valeur que si la variable est absente, ou si c'est ce module qui l'a posée
(voir ``_APPLIED_ENV``).

Fichier absent
--------------
Aucun réglage persisté (``persisted = False``) : le chargeur retombe sur
l'environnement et sur ``<racine de l'appli>/saves/plugins``. Rien n'est créé,
aucune erreur n'est signalée — un déploiement peut très bien n'avoir aucun
plugin.

Écritures concurrentes
----------------------
Le fichier est écrit de façon **atomique** (fichier temporaire dans le même
dossier, puis ``os.replace``) : un lecteur ne voit jamais un JSON partiel, et
deux écrivains ne s'entrelacent pas — le dernier écrit gagne, sans fusion de
champs. Le serveur MCP autonome ne fait que **lire** ; changer l'allowlist se
fait dans l'application, et un serveur autonome déjà lancé relit le fichier à
son démarrage (la liste de ses outils est figée à la construction). Un fichier
illisible (JSON invalide, mauvaise forme) est signalé dans ``errors`` et
ignoré : l'environnement n'est pas écrasé.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from ..config import _env_str
from .loader import parse_plugin_specs, validate_plugin_specs
from .storage import DEFAULT_APP_DATA_DIR  # noqa: F401  (réexport documenté)
from .storage import app_data_dir as _app_data_dir
from .storage import saves_dir as _storage_saves_dir

logger = logging.getLogger(__name__)

#: Nom du fichier de persistance, sous le dossier des sauvegardes.
SETTINGS_FILE_NAME = "pipeline_plugins.json"
#: Chemin explicite du fichier (surcharge de déploiement, serveur autonome).
CONFIG_ENV = "BRAINED_PIPELINE_PLUGINS_CONFIG"
#: Allowlist effective (surcharge de déploiement du fichier).
ALLOWLIST_ENV = "BRAINED_PIPELINE_PLUGINS"
#: Racine effective des plugins (surcharge de déploiement du fichier).
ROOT_ENV = "BRAINED_PIPELINE_PLUGINS_DIR"

#: Valeurs d'environnement posées par ce module (clé -> valeur appliquée).
#: Une variable dont la valeur courante diffère de celle retenue ici a été
#: posée par quelqu'un d'autre : elle est prioritaire et n'est jamais écrasée.
_APPLIED_ENV: dict[str, str] = {}


def _legacy_name(name: str) -> str:
    """Nom historique ``BRAINDED_*`` (faute de frappe) d'une variable."""
    return name.replace("BRAINED_", "BRAINDED_", 1)


def _env_present(name: str) -> bool:
    """Vrai si la variable (ou son nom historique) est **présente**.

    La présence compte, pas la valeur : ``BRAINED_PIPELINE_PLUGINS=""`` est un
    choix explicite de n'autoriser aucun plugin, pas une absence de réglage.
    """
    return (
        os.environ.get(name) is not None
        or os.environ.get(_legacy_name(name)) is not None
    )


def default_app_data_dir() -> Path:
    """Dossier de données par défaut : ``KH_APP_DATA_DIR``, sinon
    ``<répertoire courant>/ktem_app_data`` (le défaut de ``flowsettings``)."""
    return _app_data_dir()


def saves_dir(app_data_dir: str | Path | None = None) -> Path:
    """Dossier des sauvegardes : ``BRAINED_SAVES_DIR``, sinon ``<racine>/saves``.

    ``app_data_dir`` remplace le dossier de données de l'application ; les
    sauvegardes restent à côté de lui, sous ``saves/``.
    """
    return _storage_saves_dir(app_data_dir)


def settings_path(app_data_dir: str | Path | None = None) -> Path:
    """Chemin du fichier de réglages (voir la règle de précédence du module)."""
    override = _env_str("PIPELINE_PLUGINS_CONFIG")
    if override:
        return Path(override).expanduser()
    return saves_dir(app_data_dir) / SETTINGS_FILE_NAME


def load_settings(app_data_dir: str | Path | None = None) -> dict[str, Any]:
    """Lit le fichier de réglages ; ne lève jamais.

    Retourne ``{"plugins", "directory", "errors", "persisted", "path"}``.
    ``plugins = None`` (fichier absent, ou clé absente) signifie « rien de
    persisté » — à distinguer d'une liste **vide**, qui veut dire « aucune
    autorisation » et s'applique comme telle. Les entrées sont validées par le
    chargeur : une entrée invalide est écartée et sa raison conservée dans
    ``errors``.
    """
    path = settings_path(app_data_dir)
    settings: dict[str, Any] = {
        "plugins": None,
        "directory": None,
        "errors": [],
        "persisted": False,
        "path": str(path),
    }
    if not path.is_file():
        return settings
    settings["persisted"] = True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        settings["errors"].append(
            f"{SETTINGS_FILE_NAME} illisible ({type(exc).__name__})"
        )
        return settings
    if not isinstance(data, dict):
        settings["errors"].append(f"{SETTINGS_FILE_NAME} : objet JSON attendu")
        return settings
    if "plugins" in data:
        raw = data.get("plugins")
        if isinstance(raw, str):
            candidates = parse_plugin_specs(raw)
        elif isinstance(raw, (list, tuple)):
            candidates = parse_plugin_specs([str(item) for item in raw])
        else:
            settings["errors"].append(
                f"{SETTINGS_FILE_NAME} : « plugins » doit être une liste"
            )
            candidates = []
        valid, errors = validate_plugin_specs(candidates)
        settings["plugins"] = valid
        settings["errors"].extend(errors)
    directory = data.get("directory")
    if directory not in (None, ""):
        text = str(directory).strip()
        if "\x00" in text:
            settings["errors"].append(f"{SETTINGS_FILE_NAME} : « directory » invalide")
        else:
            settings["directory"] = text
    return settings


def save_settings(
    plugins: Optional[list[str]],
    directory: Optional[str],
    app_data_dir: str | Path | None = None,
) -> Path:
    """Écrit le fichier de façon atomique ; retourne son chemin.

    Le fichier est remplacé **entier** : ``None`` ne veut pas dire « inchangé »
    mais « clé absente ». Les appelants relisent donc l'état courant avant
    d'écrire — c'est ce que fait l'application pour enregistrer la seule
    allowlist sans perdre la racine. L'écriture passe par un fichier temporaire
    **unique**, puis ``os.replace`` : un lecteur voit toujours un JSON complet,
    et deux écrivains (deux threads ou deux processus) ne se volent pas leur
    fichier temporaire. Le dernier écrit gagne, sans fusion de champs.
    """
    path = settings_path(app_data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    if plugins is not None:
        payload["plugins"] = list(plugins)
    if directory:
        payload["directory"] = directory
    handle, temporary = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def _has_priority(name: str) -> bool:
    """Vrai si ``name`` a été posée hors de ce module (donc prioritaire).

    La présence compte : une variable historique ``BRAINDED_*`` (faute de
    frappe) posée au lancement reste une surcharge de déploiement, même si le
    nom correct est absent.
    """
    if not _env_present(name):
        return False
    current = os.environ.get(name)
    if current is None:
        return True
    return _APPLIED_ENV.get(name) != current


def set_environment_value(name: str, value: str) -> None:
    """Pose une variable et retient que c'est ce module qui l'a posée.

    Réservé aux **gestes administratifs explicites** (l'interface enregistre
    l'allowlist ou la racine) : la décision doit prendre effet immédiatement,
    même si une variable de déploiement était présente — elle est alors
    remplacée, et :func:`environment_source` déclarera la valeur « fichier »
    puisque le fichier et l'environnement disent la même chose.
    """
    os.environ[name] = str(value)
    _APPLIED_ENV[name] = str(value)


def environment_source(name: str) -> str:
    """Source de la valeur effective : ``fichier``, ``environnement``, ``absent``."""
    if not _env_present(name):
        return "absent"
    if name not in os.environ and _legacy_name(name) in os.environ:
        return "environnement"
    if _APPLIED_ENV.get(name) == os.environ.get(name):
        return "fichier"
    return "environnement"


def apply_settings_to_environment(
    app_data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Applique le fichier à l'environnement du processus (idempotent).

    Appelée par l'application au démarrage du pont et par le serveur MCP
    autonome à la construction du serveur. Un fichier absent ne pose rien ; une
    variable **déjà définie** par le lanceur, un test ou un opérateur n'est
    jamais écrasée et apparaît dans ``skipped``. Retourne ``{"applied",
    "skipped", "errors", "persisted", "path"}``.
    """
    settings = load_settings(app_data_dir)
    applied: list[str] = []
    skipped: list[str] = []
    if settings["plugins"] is not None:
        if _has_priority(ALLOWLIST_ENV):
            skipped.append(ALLOWLIST_ENV)
        else:
            value = ",".join(settings["plugins"])
            os.environ[ALLOWLIST_ENV] = value
            _APPLIED_ENV[ALLOWLIST_ENV] = value
            applied.append(ALLOWLIST_ENV)
    if settings["directory"]:
        if _has_priority(ROOT_ENV):
            skipped.append(ROOT_ENV)
        else:
            os.environ[ROOT_ENV] = settings["directory"]
            _APPLIED_ENV[ROOT_ENV] = settings["directory"]
            applied.append(ROOT_ENV)
    return {
        "applied": applied,
        "skipped": skipped,
        "errors": list(settings["errors"]),
        "persisted": settings["persisted"],
        "path": settings["path"],
    }


__all__ = [
    "ALLOWLIST_ENV",
    "CONFIG_ENV",
    "DEFAULT_APP_DATA_DIR",
    "ROOT_ENV",
    "SETTINGS_FILE_NAME",
    "apply_settings_to_environment",
    "default_app_data_dir",
    "environment_source",
    "load_settings",
    "saves_dir",
    "save_settings",
    "set_environment_value",
    "settings_path",
]
