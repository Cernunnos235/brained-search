"""Découverte sûre sur disque : manifestes, configuration TOML, snapshots.

Ce module ne charge **aucun** code de plugin : il lit et écrit les métadonnées
(``manifest.json``, ``config.toml``), confronte les chemins à la racine des
plugins et gère les snapshots de version. Le chargement lui-même est dans
:mod:`loader` ; ``storage`` ne l'importe jamais, afin d'éviter tout cycle.
"""

from __future__ import annotations

import ast
import io
import json
import math
import os
import re
import shutil
import stat
import uuid
import zipfile
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from ..config import _env_str
from .contract import (
    _NAME_RE,
    API_VERSION,
    DEFAULT_PLUGIN_LOCAL,
    DEFAULT_PLUGIN_NETWORK,
    DEFAULT_PLUGIN_RESULTS,
    MAX_DESCRIPTION_CHARS,
    MAX_PLUGIN_RESULTS,
    MAX_TITLE_CHARS,
    MAX_URL_CHARS,
    PIPELINE_PROFILES,
    PROFILE_ALIASES,
    RESERVED_NAMES,
    TARGETS,
    USES,
    _exc_text,
)

#: Variable d'environnement de la racine (défaut ``<racine>/saves/plugins``).
PLUGINS_DIR_ENV = "BRAINED_PIPELINE_PLUGINS_DIR"
#: Sous-dossier des sauvegardes qui porte les plugins de l'utilisateur.
DEFAULT_PLUGINS_DIR = "plugins"
#: Dossier des sauvegardes, sous la racine de l'application.
DEFAULT_SAVES_DIR = "saves"
#: Dossier de données par défaut, quand ``KH_APP_DATA_DIR`` est absent.
DEFAULT_APP_DATA_DIR = "ktem_app_data"
# ``config._env_str`` ajoute lui-même le préfixe ``BRAINED_`` : on lui passe
# donc le nom sans préfixe (et ``BRAINDED_`` reste accepté pour compatibilité).
_ENV_PLUGINS_DIR = "PIPELINE_PLUGINS_DIR"
_ENV_SAVES_DIR = "SAVES_DIR"

#: Racine des plugins **intégrés au paquet** (livrés avec l'application,
#: en lecture seule). La racine de l'utilisateur reste prioritaire : un dossier
#: de même nom sous sa racine **éclipse** la version intégrée.
BUILTIN_PLUGINS_ROOT = Path(__file__).resolve().parents[1] / "builtin_plugins"
#: Plugins intégrés actifs par défaut : **aucun**. Parallel, qui occupait les
#: deux places (``parallel_search``, ``parallel_fast``), est devenu un
#: fournisseur Web comme LangSearch et AnySearch (4.md §4.43). L'allowlist
#: effective est donc vide quand ni la variable d'environnement ni le fichier de
#: réglages n'en définissent une : une instance neuve n'exécute aucun plugin de
#: pipeline, seuls ceux de la racine de l'utilisateur (``saves/plugins``) en
#: fournissent.
BUILTIN_PLUGIN_SPECS: tuple[str, ...] = ()

_VERSION_RE = re.compile(r"^v(\d+)$")

#: Fichiers qu'une interface a le droit de lire et d'écrire dans un plugin.
#: Liste blanche stricte : rien d'autre n'est exposé (ni ``versions/``, ni un
#: fichier ajouté par un plugin).
PLUGIN_FILES: tuple[str, ...] = (
    "plugin.py",
    "config.toml",
    "manifest.json",
    "README.md",
)
#: Taille maximale d'un fichier de plugin lu ou écrit (octets).
MAX_PLUGIN_FILE_BYTES = 200_000
#: Gabarits de ``plugin.py`` proposés à la création. ``echo`` (défaut) accepte
#: les quatre cibles et ne lit rien hors du contexte ; les autres montrent la
#: forme attendue par une cible, sans réseau tant que ``config.toml`` ne
#: déclare pas d'URL ou de texte (un gabarit créé reste donc inerte).
TEMPLATES: tuple[str, ...] = ("echo", "data", "fetch", "hits", "passages")
#: Cibles acceptées par chaque gabarit.
TEMPLATE_TARGETS: dict[str, tuple[str, ...]] = {
    "echo": TARGETS,
    "data": ("output",),
    "fetch": ("scraper",),
    "hits": ("llm2", "scraper"),
    "passages": ("llm1",),
}
#: Taille maximale d'une archive zip importée (octets, compressée).
MAX_ARCHIVE_BYTES = 2_000_000
#: Taille maximale du contenu décompressé d'une archive importée (octets).
MAX_ARCHIVE_UNCOMPRESSED = 2_000_000
#: Nombre maximal de fichiers dans une archive importée.
MAX_ARCHIVE_ENTRIES = 20
#: Clés de ``config.toml`` : caractères sûrs, pas de point (donc pas de
#: section) ni de séparateur de chemin.
_CONFIG_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
#: Longueur maximale d'une valeur texte de ``config.toml`` saisie par l'UI.
MAX_CONFIG_STRING_CHARS = 2_000
#: Nombre maximal d'éléments d'une liste de ``config.toml``.
MAX_CONFIG_LIST_ITEMS = 100
#: Taille maximale du ``config.toml`` réécrit (octets).
MAX_CONFIG_BYTES = 20_000
#: Sous-chaînes qui marquent une clé de configuration comme sensible : elle
#: n'est jamais exportée dans une archive de téléchargement.
_SECRET_CONFIG_MARKERS = (
    "key",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "auth",
    "cookie",
)
#: Clés connues de ``config.toml`` : écrites en tête, dans cet ordre.
_CONFIG_KNOWN_ORDER = (
    "enabled",
    "max_results",
    "timeout_s",
    "weight",
    "profiles",
    "local",
)

# ``tomllib`` est dans la bibliothèque standard depuis Python 3.11 ; ``tomli``
# est son prédécesseur à l'API identique. Les deux donnent des types TOML
# natifs ; le repli minimal (3.10 sans tomli) ne lit que des paires
# ``clé = valeur`` plates/sectionnées, ce qui suffit aux surcharges documentées.
try:  # pragma: no cover - dépend de la version de Python
    import tomllib as _toml_module
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    try:
        import tomli as _toml_module  # type: ignore[no-redef]
    except ModuleNotFoundError:
        _toml_module = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Configuration TOML et manifestes
# ---------------------------------------------------------------------------


def _toml_loads(text: str) -> dict[str, Any]:
    """Charge un TOML avec ``tomllib``/``tomli`` ou le repli minimal.

    Lève ``ValueError`` sur une syntaxe non reconnue. Le message **ne recopie
    pas** le contenu du fichier (il peut contenir une clé d'API).
    """
    if _toml_module is not None:
        try:
            return _toml_module.loads(text)
        except Exception as exc:  # tomllib.TOMLDecodeError, UnicodeDecodeError…
            raise ValueError(
                "config.toml illisible : syntaxe TOML non reconnue"
            ) from exc
    return _fallback_toml(text)


def _fallback_toml(text: str) -> dict[str, Any]:
    """Analyseur minimal ``clé = valeur`` (Python 3.10 sans ``tomli``).

    Gère les sections ``[a.b]`` (transformées en dictionnaires imbriqués), les
    chaînes entre guillemets, les booléens, entiers et flottants. Les valeurs
    plus riches (tableaux, dates) sont conservées comme chaînes brutes : elles
    ne sont d'aucun usage pour les surcharges connues.
    """
    data: dict[str, Any] = {}
    section: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = _strip_toml_comment(raw).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            parts = [part.strip() for part in line[1:-1].split(".")]
            if not all(parts):
                raise ValueError(f"config.toml : section invalide (ligne {lineno})")
            section = parts
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key:
            raise ValueError(f"config.toml : « clé = valeur » attendu (ligne {lineno})")
        node = data
        for part in section:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[key] = _fallback_scalar(value.strip())
    return data


def _strip_toml_comment(line: str) -> str:
    """Retire un commentaire ``#`` hors guillemets."""
    quote: str | None = None
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote == '"':
            escaped = True
            continue
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in ('"', "'"):
            quote = char
        elif char == "#":
            return line[:index]
    return line


def _fallback_scalar(value: str) -> Any:
    """Convertit une valeur TOML simple (chaîne, booléen, nombre)."""
    if value.startswith('"') and value.endswith('"') and len(value) >= 2:
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("config.toml : chaîne mal échappée") from exc
    if value.startswith("'") and value.endswith("'") and len(value) >= 2:
        return value[1:-1]
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value.replace("_", ""))
    except ValueError:
        pass
    try:
        return float(value.replace("_", ""))
    except ValueError:
        pass
    return value


def _normalize_profiles(value: Any) -> tuple[Optional[list[str]], Optional[str]]:
    """Normalise une liste de profils (alias compris).

    Retourne ``(profils, erreur)``. Les anciens noms de profil (``deep``,
    ``long``) et les noms d'outils MCP (``fast_search``, ``brained_search``,
    ``deep_brained_search``) sont ramenés aux trois profils canoniques. Un nom
    inconnu, une valeur non textuelle ou une liste vide produisent une erreur
    lisible, jamais une exception : l'appelant décide de la suite.
    """
    if isinstance(value, str):
        items: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return None, (
            "profils invalides : liste de noms de profils attendue "
            "(fast, balanced, extended)"
        )
    profiles: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            return None, "profils invalides : nom de profil vide ou non textuel"
        name = PROFILE_ALIASES.get(item.strip().lower())
        if name is None:
            return None, (
                "profil inconnu ; profils admis : fast, balanced, extended "
                "(alias : deep/long, fast_search/brained_search/"
                "deep_brained_search)"
            )
        if name not in profiles:
            profiles.append(name)
    if not profiles:
        return None, "profils invalides : liste vide"
    return profiles, None


def _number_in_range(
    value: Any, minimum: float, maximum: Optional[float]
) -> Optional[float]:
    """Convertit un nombre dans un intervalle ; ``None`` si invalide.

    Les booléens, NaN et l'infini sont refusés : une métadonnée numérique doit
    rester exploitable par la fusion et par l'affichage.
    """
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    if number < minimum:
        return None
    if maximum is not None and number > maximum:
        return None
    return number


def _normalize_config(raw: Any) -> tuple[dict[str, Any], list[str], bool]:
    """Normalise la configuration d'un plugin.

    Retourne ``(config, erreurs, enabled)``. Seules ``timeout_s``,
    ``max_results``, ``weight``, ``profiles``, ``local`` et ``enabled`` sont
    interprétées ; les autres clés sont conservées telles quelles pour
    ``PluginServices.config``. Une valeur invalide est signalée puis ignorée
    (le plugin reste chargeable). Les messages ne contiennent ni clé sensible
    ni valeur.
    """
    errors: list[str] = []
    if raw is None:
        return {}, errors, True
    if not isinstance(raw, dict):
        return {}, ["config.toml doit contenir une table TOML"], True
    config = dict(raw)
    enabled = True

    if "enabled" in config:
        value = config["enabled"]
        if isinstance(value, bool):
            enabled = value
        else:
            errors.append("config.toml : « enabled » doit être un booléen (ignoré)")
            config.pop("enabled", None)

    if "timeout_s" in config:
        value = config["timeout_s"]
        try:
            number = float(value)
            if not number > 0:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(
                "config.toml : « timeout_s » doit être un nombre positif (ignoré)"
            )
            config.pop("timeout_s", None)
        else:
            config["timeout_s"] = number

    if "max_results" in config:
        value = config["max_results"]
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append("config.toml : « max_results » doit être un entier (ignoré)")
            config.pop("max_results", None)
        elif value > MAX_PLUGIN_RESULTS:
            config["max_results"] = MAX_PLUGIN_RESULTS
        elif value < 1:
            errors.append(
                "config.toml : « max_results » doit valoir au moins 1 (ignoré)"
            )
            config.pop("max_results", None)
        else:
            config["max_results"] = value

    if "weight" in config:
        value = config["weight"]
        try:
            number = float(value)
            if not 0 <= number <= 10:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(
                "config.toml : « weight » doit être un nombre entre 0 et 10 " "(ignoré)"
            )
            config.pop("weight", None)
        else:
            config["weight"] = number

    if "profiles" in config:
        profiles, profile_error = _normalize_profiles(config["profiles"])
        if profile_error:
            errors.append(f"config.toml : {profile_error} (ignoré)")
            config.pop("profiles", None)
        else:
            config["profiles"] = profiles

    if "local" in config:
        if isinstance(config["local"], bool):
            config["local"] = bool(config["local"])
        else:
            errors.append("config.toml : « local » doit être un booléen (ignoré)")
            config.pop("local", None)

    return config, errors, enabled


def _toml_scalar(value: Any, key: str) -> str:
    """Sérialise une valeur TOML plate (booléen, nombre, chaîne).

    Lève ``ValueError`` pour tout type non documenté : une écriture ne doit
    jamais produire un fichier que ``tomllib`` relirait autrement.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"config.toml : « {key} » doit être un nombre fini")
        return repr(value)
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError(f"config.toml : « {key} » contient un octet nul")
        if len(value) > MAX_CONFIG_STRING_CHARS:
            raise ValueError(
                f"config.toml : « {key} » dépasse {MAX_CONFIG_STRING_CHARS} caractères"
            )
        return json.dumps(value, ensure_ascii=False)
    raise ValueError(
        f"config.toml : « {key} » a un type non pris en charge "
        "(str, int, float, bool ou liste de ces valeurs attendu)"
    )


def _toml_dumps(data: dict[str, Any]) -> str:
    """Écrit un ``config.toml`` plat (clés scalaires et listes de scalaires).

    ``tomllib`` est en **lecture seule** : cet écrivain minimal couvre
    exactement ce que l'interface peut modifier. Toute table imbriquée (donc
    toute section ``[section]``) est refusée : la réécrire demanderait un
    écrivain complet et risquerait de perdre les réglages du plugin. Les
    commentaires du fichier d'origine ne sont pas conservés (réécriture
    conservatrice des **valeurs**, documentée).
    """

    def render(key: str, value: Any) -> str:
        if not isinstance(value, list):
            return f"{key} = {_toml_scalar(value, key)}"
        if len(value) > MAX_CONFIG_LIST_ITEMS:
            raise ValueError(
                f"config.toml : « {key} » dépasse {MAX_CONFIG_LIST_ITEMS} éléments"
            )
        rendered = ", ".join(_toml_scalar(item, key) for item in value)
        return f"{key} = [{rendered}]"

    lines: list[str] = []
    for key in _CONFIG_KNOWN_ORDER:
        if key in data:
            lines.append(render(key, data[key]))
    for key in sorted(data):
        if key in _CONFIG_KNOWN_ORDER:
            continue
        if not _CONFIG_KEY_RE.match(str(key)):
            raise ValueError(
                f"config.toml : clé « {key} » invalide "
                "(lettres, chiffres, « _ » et « - », sans point)"
            )
        lines.append(render(key, data[key]))
    text = "\n".join(lines)
    return text + "\n" if text else ""


def _validate_config_key(key: Any) -> str:
    """Valide le nom d'une clé de ``config.toml`` saisie par l'interface."""
    if not isinstance(key, str) or not _CONFIG_KEY_RE.match(key):
        raise ValueError(
            f"config.toml : clé {key!r} invalide (lettres, chiffres, « _ » et "
            "« - » ; ni point, ni séparateur de chemin)"
        )
    return key


def _validate_config_value(key: str, value: Any) -> Any:
    """Valide et normalise une valeur libre de ``config.toml``.

    Accepte les scalaires documentés (chaîne, entier, flottant fini, booléen)
    et les listes de ces scalaires. Refuse tout le reste (dictionnaire, ``None``,
    date, objet, liste imbriquée), les chaînes trop longues et un octet nul :
    un ``config.toml`` réécrit doit rester relisible et borné.
    """
    if isinstance(value, list):
        if len(value) > MAX_CONFIG_LIST_ITEMS:
            raise ValueError(
                f"config.toml : « {key} » dépasse {MAX_CONFIG_LIST_ITEMS} éléments"
            )
        return [_validate_config_value(key, item) for item in value]
    if isinstance(value, dict):
        raise ValueError(
            f"config.toml : « {key} » ne peut pas être une table "
            "(valeur scalaire ou liste attendue)"
        )
    if value is None:
        raise ValueError(f"config.toml : « {key} » ne peut pas être vide (null)")
    _toml_scalar(value, key)  # lève sur les types non pris en charge
    return value


def _validate_known_config_value(key: str, value: Any) -> Any:
    """Valide une clé **connue** de ``config.toml`` (mêmes règles que le chargement)."""
    if key == "enabled":
        if not isinstance(value, bool):
            raise ValueError("config.toml : « enabled » doit être un booléen")
        return value
    if key == "max_results":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("config.toml : « max_results » doit être un entier")
        if not 1 <= value <= MAX_PLUGIN_RESULTS:
            raise ValueError(
                f"config.toml : « max_results » doit être entre 1 et "
                f"{MAX_PLUGIN_RESULTS}"
            )
        return value
    if key == "timeout_s":
        number = _number_in_range(value, 0, None)
        if number is None or number <= 0:
            raise ValueError("config.toml : « timeout_s » doit être un nombre positif")
        return min(number, 60.0)
    if key == "weight":
        number = _number_in_range(value, 0, 10)
        if number is None:
            raise ValueError(
                "config.toml : « weight » doit être un nombre entre 0 et 10"
            )
        return number
    if key == "profiles":
        if isinstance(value, (list, tuple)) and not list(value):
            return []  # liste vide = tous les profils (clé retirée)
        profiles, error = _normalize_profiles(value)
        if error:
            raise ValueError(f"config.toml : {error}")
        return list(profiles or [])
    if key == "local":
        if not isinstance(value, bool):
            raise ValueError("config.toml : « local » doit être un booléen")
        return value
    raise ValueError(f"config.toml : clé connue inattendue {key!r}")


def _read_manifest(path: Path) -> dict[str, Any]:
    """Lit un manifeste JSON ; lève ``ValueError`` si le contenu est invalide."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise ValueError(f"manifest.json illisible ({type(exc).__name__})") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"manifest.json invalide (ligne {exc.lineno}, colonne {exc.colno})"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError("manifest.json doit contenir un objet JSON")
    return data


def _manifest_metadata(
    manifest: dict[str, Any], name: str
) -> tuple[dict[str, Any], list[str]]:
    """Valide les champs connus d'un manifeste et retourne les métadonnées.

    Seuls les champs documentés sont retenus : un manifeste ne sert jamais de
    passe-plat vers la configuration d'un plugin. ``profiles`` (liste blanche,
    alias normalisés) et ``local`` (booléen déclaratif) ont toujours une valeur
    dans le résultat, même lorsque le manifeste les omet.
    """
    errors: list[str] = []
    meta: dict[str, Any] = {"name": name}
    declared = manifest.get("name")
    if declared != name:
        errors.append(
            f"manifest.json : name {declared!r} différent du dossier {name!r}"
        )

    # ``api_version`` est absent des manifestes antérieurs : il vaut alors la
    # version courante. Une version supérieure à celle du socle est refusée ici,
    # donc au chargement (:func:`loader.load_plugin` s'arrête sur une erreur de
    # manifeste), avec un message lisible plutôt qu'un échec à l'exécution.
    api_version = manifest.get("api_version", API_VERSION)
    if isinstance(api_version, bool) or not isinstance(api_version, int):
        errors.append("manifest.json : api_version doit être un entier")
    elif not 1 <= api_version <= API_VERSION:
        errors.append(
            f"manifest.json : api_version {api_version} non prise en charge "
            f"(contrat {API_VERSION} attendu)"
        )
    else:
        meta["api_version"] = api_version

    active = manifest.get("active_version")
    if active in (None, ""):
        meta["active_version"] = None
    elif isinstance(active, str) and _VERSION_RE.match(active):
        meta["active_version"] = active
    else:
        errors.append(
            "manifest.json : active_version doit être null ou un nom du type v0001"
        )
        meta["active_version"] = None

    entry_point = manifest.get("entry_point", "plugin:Plugin")
    if isinstance(entry_point, str) and ":" in entry_point:
        meta["entry_point"] = entry_point.strip()
    else:
        errors.append("manifest.json : entry_point doit ressembler à plugin:Plugin")

    target = manifest.get("target")
    if target is not None:
        if target in TARGETS:
            meta["target"] = target
        else:
            errors.append(
                "manifest.json : target doit être llm2, scraper, llm1 ou output"
            )

    uses = manifest.get("uses")
    if uses is not None:
        if uses in USES:
            meta["uses"] = uses
        else:
            errors.append("manifest.json : uses doit être brief, keywords ou both")

    max_results = manifest.get("max_results")
    if max_results is not None:
        if isinstance(max_results, bool) or not isinstance(max_results, int):
            errors.append("manifest.json : max_results doit être un entier")
        elif not 1 <= max_results <= MAX_PLUGIN_RESULTS:
            errors.append(
                f"manifest.json : max_results doit être entre 1 et "
                f"{MAX_PLUGIN_RESULTS}"
            )
        else:
            meta["max_results"] = max_results

    # Description lisible du plugin : elle sert de description à l'outil MCP
    # dynamique ``plugin_<nom>`` (cible ``output``) et à l'interface. Les deux
    # noms sont acceptés, ``mcp_description`` prioritaire ; le texte est borné
    # et ne doit pas contenir de saut de ligne (une description d'outil est une
    # phrase).
    for key in ("mcp_description", "description"):
        raw_description = manifest.get(key)
        if raw_description is None:
            continue
        if not isinstance(raw_description, str) or not raw_description.strip():
            errors.append(f"manifest.json : {key} doit être un texte non vide")
            continue
        text = " ".join(raw_description.split())
        meta["description"] = text[:MAX_DESCRIPTION_CHARS]
        break

    version = manifest.get("version")
    if version is not None:
        if isinstance(version, int) and not isinstance(version, bool) and version >= 0:
            meta["version"] = version
        else:
            errors.append("manifest.json : version doit être un entier positif")

    # ``profiles`` et ``local`` sont des métadonnées déclaratives : elles
    # pilotent le routage côté orchestrateur, jamais un contournement des
    # garde-fous de ``scrape.py`` (voir ``is_private_or_local_url``).
    profiles = manifest.get("profiles")
    if profiles is None:
        meta["profiles"] = list(PIPELINE_PROFILES)
    else:
        normalized, profile_error = _normalize_profiles(profiles)
        if profile_error:
            errors.append(f"manifest.json : {profile_error}")
        else:
            meta["profiles"] = normalized

    local = manifest.get("local")
    if local is None:
        meta["local"] = DEFAULT_PLUGIN_LOCAL
    elif isinstance(local, bool):
        meta["local"] = local
    else:
        errors.append("manifest.json : local doit être un booléen")

    weight = manifest.get("weight")
    if weight is not None:
        number = _number_in_range(weight, 0, 10)
        if number is None:
            errors.append("manifest.json : weight doit être un nombre entre 0 et 10")
        else:
            meta["weight"] = number

    timeout_s = manifest.get("timeout_s")
    if timeout_s is not None:
        number = _number_in_range(timeout_s, 0, None)
        if number is None or number <= 0:
            errors.append("manifest.json : timeout_s doit être un nombre positif")
        else:
            meta["timeout_s"] = number

    # ``network`` est une **déclaration de besoin**, pas un droit : un test de
    # plugin s'exécute dans un sous-processus au réseau coupé, sauf si le
    # manifeste dit que le plugin lit des pages (gabarit ``fetch``, plugin créé
    # depuis une URL). C'est la seule clé qui change l'environnement d'un test.
    network = manifest.get("network")
    if network is None:
        meta["network"] = DEFAULT_PLUGIN_NETWORK
    elif isinstance(network, bool):
        meta["network"] = network
    else:
        errors.append("manifest.json : network doit être un booléen")

    return meta, errors


# ---------------------------------------------------------------------------
# Chemins et confinement
# ---------------------------------------------------------------------------


def app_data_dir() -> Path:
    """Dossier de données de l'application : ``KH_APP_DATA_DIR``, sinon
    ``<répertoire courant>/ktem_app_data`` (le défaut de ``flowsettings``)."""
    raw = str(os.environ.get("KH_APP_DATA_DIR") or DEFAULT_APP_DATA_DIR).strip()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def app_root() -> Path:
    """Racine de l'application : le parent de :func:`app_data_dir`.

    C'est la racine du dépôt quand l'application tourne depuis celui-ci, et le
    répertoire courant quand ``KH_APP_DATA_DIR`` n'est pas posée.
    """
    return app_data_dir().parent


def saves_dir(app_data: str | Path | None = None) -> Path:
    """Dossier des sauvegardes : ``BRAINED_SAVES_DIR``, sinon ``<racine>/saves``.

    C'est le même dossier que ``ktem.saves`` : quand ``BRAINED_SAVES_DIR`` est
    configuré, ``flowsettings.py`` le publie dans l'environnement, ce paquet n'a
    donc pas besoin de ktem pour le retrouver. ``app_data`` remplace
    :func:`app_data_dir` — le pont de l'application passe son dossier de données
    résolu.
    """
    configured = _env_str(_ENV_SAVES_DIR, "")
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else Path.cwd() / path
    if not app_data:
        return app_root() / DEFAULT_SAVES_DIR
    base = Path(str(app_data)).expanduser()
    if not base.is_absolute():
        base = Path.cwd() / base
    return base.parent / DEFAULT_SAVES_DIR


def plugins_root(root: str | Path | None = None) -> Path:
    """Racine des plugins : argument, sinon ``BRAINED_PIPELINE_PLUGINS_DIR``,
    sinon ``<racine de l'appli>/saves/plugins``.

    Un chemin relatif explicite est résolu depuis le répertoire courant. La
    racine n'est ni créée ni lue ici : chaque appelant vérifie son existence.
    """
    raw = "" if root is None else str(root).strip()
    if not raw:
        raw = _env_str(_ENV_PLUGINS_DIR, "")
    if not raw:
        return saves_dir() / DEFAULT_PLUGINS_DIR
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _within(root: Path, path: Path) -> bool:
    """Vrai si ``path`` (liens résolus) reste sous ``root``."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _confined(root: Path, path: Path, label: str) -> None:
    """Lève ``ValueError`` si ``path`` sort de ``root`` (traversée de chemin)."""
    if not _within(root, path):
        raise ValueError(f"{label} hors de la racine des plugins")


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------


def _read_working_manifest(root: Path, name: str) -> tuple[Path, dict[str, Any]]:
    """Lit le manifeste de travail d'un plugin, en vérifiant le confinement."""
    if not _NAME_RE.match(name):
        raise ValueError(f"nom de plugin invalide : {name!r}")
    base = root / name
    if not base.is_dir():
        raise FileNotFoundError(f"plugin « {name} » : dossier introuvable")
    if not _within(root, base):
        raise ValueError(f"plugin « {name} » : chemin hors de la racine")
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"plugin « {name} » : manifest.json absent")
    if not _within(root, manifest_path):
        raise ValueError(f"plugin « {name} » : manifest.json hors de la racine")
    manifest = _read_manifest(manifest_path)
    if manifest.get("name") != name:
        raise ValueError(
            f"plugin « {name} » : manifest.json déclare " f"{manifest.get('name')!r}"
        )
    return base, manifest


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Écrit un JSON de façon atomique (fichier temporaire puis ``os.replace``)."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def create_snapshot(root: str | Path, name: str) -> Path:
    """Fige les fichiers de travail dans ``versions/vNNNN`` et l'active.

    Copie ``plugin.py``, ``manifest.json`` et, s'il existe, ``config.toml``.
    Le numéro suivant est toujours ``max(existants) + 1`` : **rien n'est
    supprimé, rien n'est écrasé**. Le manifeste du snapshot reçoit ``version``
    (entier) et ``active_version`` ; le manifeste de travail voit son
    ``active_version`` pointé sur le snapshot. Retourne le dossier créé.
    """
    root_path = plugins_root(root)
    base, manifest = _read_working_manifest(root_path, name)

    versions_dir = base / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    existing = [
        int(match.group(1))
        for child in versions_dir.iterdir()
        if child.is_dir() and (match := _VERSION_RE.match(child.name))
    ]
    number = max(existing, default=0) + 1
    snapshot = versions_dir / f"v{number:04d}"
    while snapshot.exists():  # pragma: no cover - collision improbable
        number += 1
        snapshot = versions_dir / f"v{number:04d}"

    plugin_source = base / "plugin.py"
    if not plugin_source.is_file():
        raise FileNotFoundError(f"plugin « {name} » : plugin.py absent")
    if not _within(root_path, plugin_source):
        raise ValueError(f"plugin « {name} » : plugin.py hors de la racine")

    snapshot.mkdir(parents=False)
    shutil.copy2(plugin_source, snapshot / "plugin.py")
    config_source = base / "config.toml"
    if config_source.is_file():
        if not _within(root_path, config_source):
            raise ValueError(f"plugin « {name} » : config.toml hors de la racine")
        shutil.copy2(config_source, snapshot / "config.toml")

    snapshot_manifest = dict(manifest)
    snapshot_manifest["version"] = number
    snapshot_manifest["active_version"] = snapshot.name
    _write_json(snapshot / "manifest.json", snapshot_manifest)

    working_manifest = dict(manifest)
    working_manifest["version"] = number
    working_manifest["active_version"] = snapshot.name
    _write_json(base / "manifest.json", working_manifest)
    return snapshot


# ---------------------------------------------------------------------------
# Description sûre pour un agent / une interface
# ---------------------------------------------------------------------------


def _read_config_for_state(
    root: Path, base: Path, effective: Path, errors: list[str]
) -> tuple[dict[str, Any], bool]:
    """Lit les ``config.toml`` effectifs, sans exposer leurs valeurs.

    La règle est celle du chargeur : la configuration de **travail**
    (``base/config.toml``) est prioritaire clé par clé sur celle du snapshot
    actif, qui ne sert que de valeur par défaut. C'est ce qui rend
    ``set_plugin_enabled(False)`` (ou une surcharge écrite dans le dossier de
    travail) effective même quand une version est active.

    Retourne ``(config_normalisée, enabled)``. Une erreur de lecture ou une
    valeur invalide est ajoutée à ``errors`` (message **sans valeur**) et le
    plugin reste réputé activé : une faute de frappe dans un réglage ne doit
    pas désactiver silencieusement un plugin.
    """
    paths: list[Path] = []
    if effective != base:
        paths.append(effective / "config.toml")
    paths.append(base / "config.toml")
    raw: dict[str, Any] = {}
    for path in paths:
        if not path.is_file() or path.is_symlink():
            continue
        try:
            _confined(root, path, "config.toml")
            data = _toml_loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"config.toml : {_exc_text(exc)}")
            continue
        if not isinstance(data, dict):
            errors.append("config.toml : table TOML attendue")
            continue
        raw.update(data)
    config, config_errors, enabled = _normalize_config(raw)
    errors.extend(config_errors)
    return config, bool(enabled)


def _describe_dir(root: Path, child: Path) -> dict[str, Any]:
    """Décrit **un** dossier de plugin ; ne lève pas, ne charge aucun code."""
    entry: dict[str, Any] = {
        "name": child.name,
        "path": str(child),
        "api_version": None,
        "entry_point": None,
        "target": None,
        "uses": None,
        "max_results": None,
        "version": None,
        "active_version": None,
        "versions": [],
        "versions_detail": [],
        "has_config": (child / "config.toml").is_file(),
        "has_plugin_py": (child / "plugin.py").is_file(),
        "has_working_plugin_py": (child / "plugin.py").is_file(),
        "description": None,
        "enabled": True,
        "source": "working",
        "effective_path": str(child),
        "profiles": list(PIPELINE_PROFILES),
        "local": DEFAULT_PLUGIN_LOCAL,
        "weight": None,
        "timeout_s": None,
        "network": DEFAULT_PLUGIN_NETWORK,
        "errors": [],
    }
    versions_dir = child / "versions"
    if versions_dir.is_dir():
        try:
            entry["versions"] = sorted(
                item.name for item in versions_dir.iterdir() if item.is_dir()
            )
        except OSError:  # pragma: no cover - dossier illisible
            entry["errors"].append("versions illisible")
    manifest_path = child / "manifest.json"
    if not manifest_path.is_file():
        entry["errors"].append("manifest.json absent")
        return entry
    if not _within(root, manifest_path):
        entry["errors"].append("manifest.json hors de la racine")
        return entry
    try:
        manifest = _read_manifest(manifest_path)
    except ValueError as exc:
        entry["errors"].append(_exc_text(exc))
        return entry
    meta, manifest_errors = _manifest_metadata(manifest, child.name)
    entry["errors"].extend(manifest_errors)
    for key in (
        "api_version",
        "entry_point",
        "target",
        "uses",
        "max_results",
        "version",
        "weight",
        "timeout_s",
        "description",
    ):
        if key in meta:
            entry[key] = meta[key]
    entry["network"] = bool(meta.get("network", DEFAULT_PLUGIN_NETWORK))
    active = meta["active_version"]
    entry["active_version"] = active
    entry["profiles"] = list(meta.get("profiles", PIPELINE_PROFILES))
    entry["local"] = bool(meta.get("local", DEFAULT_PLUGIN_LOCAL))

    effective = child
    if active is not None:
        snapshot = child / "versions" / active
        if snapshot.is_dir() and _within(root, snapshot):
            effective = snapshot
            entry["source"] = "version"
        else:
            entry["errors"].append(f"snapshot {active} introuvable")
    entry["effective_path"] = str(effective)
    entry["has_plugin_py"] = (effective / "plugin.py").is_file()
    entry["versions_detail"] = [
        {
            "name": version,
            "active": version == active,
            "path": str(child / "versions" / version),
            "has_plugin_py": (child / "versions" / version / "plugin.py").is_file(),
        }
        for version in entry["versions"]
    ]
    _, entry["enabled"] = _read_config_for_state(
        root, child, effective, entry["errors"]
    )
    return entry


def describe_plugin(root: str | Path | None, name: str) -> Optional[dict[str, Any]]:
    """Décrit **un** plugin d'une racine, sans charger de code.

    Même forme que :func:`describe_plugins` ; ``None`` si le nom est invalide,
    si le dossier n'existe pas ou s'il sort de la racine. C'est l'état retourné
    par les fonctions de gestion (``set_plugin_config``, ``activate_version``…).
    """
    root_path = plugins_root(root)
    name = str(name)
    if not _NAME_RE.match(name):
        return None
    child = root_path / name
    if not child.is_dir() or not _within(root_path, child):
        return None
    if child.is_symlink():
        return None
    return _describe_dir(root_path, child)


def describe_plugins(root: str | Path | None = None) -> list[dict[str, Any]]:
    """Décrit les plugins d'une racine, sans charger de code.

    Retourne une liste de dictionnaires (``name``, ``path``, ``entry_point``,
    ``target``, ``uses``, ``max_results``, ``version``, ``active_version``,
    ``versions``, ``versions_detail``, ``has_config``, ``has_plugin_py``,
    ``enabled``, ``source``, ``effective_path``, ``profiles``, ``local``,
    ``builtin``, ``errors``). Aucun contenu de code ni **aucune valeur de
    ``config.toml``** n'est renvoyé : seules les métadonnées du manifeste, le
    booléen ``enabled`` et les états de version. ``source`` vaut ``working``
    (fichiers de travail) ou ``version`` (snapshot actif, ``active_version``) ;
    ``effective_path`` est le dossier réellement chargé ; ``versions_detail``
    liste les snapshots avec leur état actif. ``profiles`` et ``local`` ont
    toujours une valeur (défauts ``fast/balanced/extended`` et ``False``).
    ``builtin`` distingue les plugins intégrés au paquet (``True``) des
    plugins de la racine demandée.

    Les plugins **intégrés** (:data:`BUILTIN_PLUGINS_ROOT`) sont décrits en
    plus de ceux de la racine : l'interface voit donc une instance neuve
    fonctionner sans rien installer. La racine demandée reste prioritaire —
    un dossier de même nom **éclipse** la version intégrée (surcharge locale).
    Une racine absente retourne les seuls intégrés ; un plugin illisible est
    décrit avec son erreur, sans interrompre les suivants.
    """
    result = _describe_root(plugins_root(root), builtin=False)
    seen = {entry.get("name") for entry in result}
    for entry in _describe_root(BUILTIN_PLUGINS_ROOT, builtin=True):
        if entry.get("name") in seen:
            continue
        result.append(entry)
    return result


def _describe_root(root_path: Path, *, builtin: bool) -> list[dict[str, Any]]:
    """Décrit les dossiers de plugins d'une racine unique (sans fusion)."""
    if not root_path.is_dir():
        return []
    result: list[dict[str, Any]] = []
    try:
        children = sorted(root_path.iterdir(), key=lambda item: item.name)
    except OSError:  # pragma: no cover - racine illisible
        return []
    for child in children:
        if not child.is_dir() or child.is_symlink():
            continue
        entry = _describe_dir(root_path, child)
        entry["builtin"] = builtin
        result.append(entry)
    return result


# ---------------------------------------------------------------------------
# Gestion depuis une interface : état, fichiers, configuration, versions
# ---------------------------------------------------------------------------
#
# Toutes les fonctions de cette section sont **confinées** à la racine des
# plugins (``_confined``/``_within``), refusent les liens symboliques, écrivent
# de façon atomique et ne renvoient que l'état décrit par ``describe_plugin`` :
# jamais une valeur de ``config.toml`` dans un message d'erreur.


def _plugin_base(root: Path, name: str) -> Path:
    """Dossier d'un plugin existant, nom validé et chemin confiné."""
    name = str(name)
    if not _NAME_RE.match(name):
        raise ValueError(f"nom de plugin invalide : {name!r} (^[a-z0-9_]+$ attendu)")
    if name in RESERVED_NAMES:
        raise ValueError(f"nom de plugin réservé : « {name} »")
    base = root / name
    if base.is_symlink():
        raise ValueError(f"plugin « {name} » : dossier symbolique refusé")
    if not base.is_dir():
        raise FileNotFoundError(f"plugin « {name} » : dossier introuvable")
    if not _within(root, base):
        raise ValueError(f"plugin « {name} » : chemin hors de la racine")
    return base


def _write_text_atomic(path: Path, text: str) -> None:
    """Écrit un fichier texte de façon atomique (temporaire puis ``os.replace``)."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if temporary.exists():  # pragma: no cover - échec d'écriture
            temporary.unlink(missing_ok=True)


def _state_after(root: Path, name: str) -> dict[str, Any]:
    """État décrit d'un plugin (``{}`` s'il n'est plus décrivible)."""
    return describe_plugin(root, name) or {}


#: Appels qu'un plugin de pipeline n'a aucune raison de faire : ils sortent du
#: contrat (lecture de pages via ``services.fetch_url``) et donnent un accès
#: direct au processus ou au réseau.
_FORBIDDEN_CALLS: tuple[str, ...] = (
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "os.system",
    "os.popen",
    "os.execv",
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_output",
)


def _call_names(tree: "ast.Module") -> list[tuple[str, int]]:
    """Appels d'un module, sous forme ``(nom qualifié, ligne)``."""
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = node.func
        parts: list[str] = []
        while isinstance(target, ast.Attribute):
            parts.append(target.attr)
            target = target.value
        if isinstance(target, ast.Name):
            parts.append(target.id)
        if parts:
            found.append((".".join(reversed(parts)), getattr(node, "lineno", 0)))
    return found


def _contract_checks(
    tree: "ast.Module", attribute: str, target_value: str
) -> tuple[list[str], list[str]]:
    """Contrat **structurel** vérifiable sans exécuter : erreurs et doutes.

    Trois contrôles seulement, ceux qui attrapent une vraie faute sans jamais
    prétendre prouver le comportement :

    - la classe (ou la fabrique) définit bien ``search`` et elle est ``async`` ;
    - aucun appel interdit (``eval``, ``exec``, ``subprocess``, ``open``…) ;
    - une sortie ``PluginOutput`` est construite quelque part — un **doute**
      signalé en avertissement, car le contrat de sortie ne se vérifie qu'à
      l'exécution.

    La disponibilité d'un import, elle, ne se vérifie pas ici : c'est justement
    la limite d'une validation qui n'importe pas (elle se voit au test).
    """
    errors: list[str] = []
    warnings: list[str] = []
    calls = _call_names(tree)
    for name, line in calls:
        if name in _FORBIDDEN_CALLS:
            errors.append(
                f"plugin.py ligne {line} : appel interdit `{name}` — un plugin "
                "lit les pages avec `services.fetch_url`, il n'ouvre ni le "
                "processus ni le disque"
            )
    klass = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == attribute
        ),
        None,
    )
    if klass is not None:
        methods = {
            item.name: item
            for item in klass.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        search = methods.get("search")
        if search is None:
            errors.append(
                f"classe {attribute} : méthode `search` absente (le contrat en "
                "exige une)"
            )
        elif not isinstance(search, ast.AsyncFunctionDef):
            errors.append(
                f"classe {attribute} : `search` doit être `async def` (le "
                "chargeur l'attend)"
            )
    if not any("PluginOutput" in name for name, _line in calls):
        warnings.append(
            "aucune construction de `PluginOutput` détectée : la sortie du "
            "plugin ne se vérifie qu'au test"
        )
    return errors, warnings


#: Modules dont l'import trahit un accès réseau direct (interdit par le
#: contrat, et coupé pendant un test isolé).
_NETWORK_MODULES: tuple[str, ...] = (
    "socket",
    "ssl",
    "http",
    "urllib",
    "urllib3",
    "requests",
    "httpx",
    "aiohttp",
    "ftplib",
    "smtplib",
    "telnetlib",
    "xmlrpc",
    "websocket",
    "websockets",
)


def _imported_roots(tree: "ast.Module") -> set[str]:
    """Modules importés par un AST, à leur racine (``http.client`` → ``http``)."""
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _module_names(tree: "ast.Module") -> set[str]:
    """Noms définis au niveau du module (classes, fonctions, affectations)."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return names


def _manifest_keys(effective: Path) -> set[str]:
    """Clés présentes dans le manifeste d'un dossier (vide s'il est illisible)."""
    path = effective / "manifest.json"
    try:
        manifest = _read_manifest(path)
    except (OSError, ValueError):
        return set()
    return set(manifest) if isinstance(manifest, dict) else set()


def validate_plugin_folder(
    root: str | Path | None,
    name: str,
) -> dict[str, Any]:
    """Valide un plugin sur disque **sans importer ni exécuter son code**.

    Trois contrôles, dans l'ordre du chargeur : manifeste et ``config.toml``
    (mêmes règles de normalisation), syntaxe du ``plugin.py`` effectif
    (``compile()``, qui ne l'exécute pas), puis forme de ``entry_point`` —
    ``plugin:<attribut>``, l'attribut devant être défini au niveau du module,
    ou une fabrique ``create_plugin`` (prioritaire, comme dans
    :func:`loader.load_plugin`).

    C'est la différence avec :func:`brained_search.search_plugins.test_plugin` :
    la validation ne charge aucun code, donc elle ne peut rien déclencher. Le
    contrat **structurel** d'une instance (cibles, familles de sortie) n'est
    vérifié qu'à l'exécution : un plugin validé peut encore échouer au test.

    Ne lève pas pour un dossier absent : l'erreur est dans ``errors``, pour que
    l'appelant (interface ou assistant) l'affiche telle quelle.
    """
    root_path = plugins_root(root)
    entry = describe_plugin(root_path, name)
    result: dict[str, Any] = {
        "ok": False,
        "name": str(name),
        "target": None,
        "uses": None,
        "entry_point": None,
        "api_version": None,
        "effective_path": None,
        "errors": [],
        "warnings": [],
    }
    if entry is None:
        result["errors"].append(f"plugin « {name} » : dossier introuvable")
        return result
    errors: list[str] = list(result["errors"])
    for key in ("target", "uses", "entry_point", "api_version"):
        result[key] = entry.get(key)
    errors.extend(str(item) for item in entry.get("errors") or [])
    effective = Path(str(entry.get("effective_path") or entry.get("path")))
    result["effective_path"] = str(effective)
    if entry.get("source") == "version":
        result["warnings"].append(
            f"les fichiers de travail diffèrent peut-être : la version active "
            f"{entry.get('active_version')} est celle qui sera chargée"
        )
    if not entry.get("description"):
        result["warnings"].append(
            "manifest.json : pas de `description` (description vide dans "
            "l'interface et dans l'outil MCP)"
        )
    if not entry.get("has_config"):
        result["warnings"].append("config.toml absent : `enabled` vaut true par défaut")
    if "network" not in _manifest_keys(effective):
        result["warnings"].append(
            "manifest.json ne déclare pas `network` : le test s'exécute réseau "
            'coupé. Ajoutez `"network": true` si le plugin lit des pages '
            "(gabarits `fetch` et plugins créés depuis une URL)"
        )

    plugin_path = effective / "plugin.py"
    source = ""
    if not plugin_path.is_file():
        errors.append("plugin.py absent")
    else:
        try:
            source = _read_text_limited(plugin_path, "plugin.py")
        except (ValueError, FileNotFoundError) as exc:
            errors.append(_exc_text(exc))
    tree: Optional[ast.Module] = None
    if source:
        try:
            tree = ast.parse(source, filename="plugin.py")
        except SyntaxError as exc:
            errors.append(
                f"plugin.py : syntaxe invalide (ligne {exc.lineno}) — la "
                "validation ne peut pas aller plus loin"
            )
    if tree is not None:
        names = _module_names(tree)
        declared = str(entry.get("entry_point") or "plugin:Plugin")
        module_part, _, attribute = declared.partition(":")
        if module_part.strip() not in ("plugin", "plugin.py"):
            errors.append("entry_point doit référencer plugin:<attribut>")
        elif "create_plugin" in names:
            result["warnings"].append(
                "plugin.py définit `create_plugin` : la fabrique est utilisée à "
                "la place de l'`entry_point`"
            )
        elif not attribute.strip().isidentifier():
            errors.append("entry_point invalide : attribut Python attendu")
        elif attribute.strip() not in names:
            errors.append(f"attribut « {attribute.strip()} » absent de plugin.py")
        else:
            contract_errors, contract_warnings = _contract_checks(
                tree, attribute.strip(), str(entry.get("target") or "")
            )
            errors.extend(contract_errors)
            result["warnings"].extend(contract_warnings)
        network_imports = sorted(_imported_roots(tree) & set(_NETWORK_MODULES))
        if network_imports and not entry.get("network"):
            result["warnings"].append(
                "plugin.py importe "
                + ", ".join(f"`{name}`" for name in network_imports)
                + " sans que le manifeste déclare `network: true` : le test "
                "s'exécute réseau coupé, et un accès direct sort du contrat "
                "(la lecture d'une page passe par `services.fetch_url`)"
            )

    result["errors"] = errors
    result["ok"] = not errors
    return result


def _validate_config_updates(values: Any) -> dict[str, Any]:
    """Valide les valeurs d'une écriture de ``config.toml``."""
    if not isinstance(values, dict):
        raise ValueError("config.toml : dictionnaire de valeurs attendu")
    updates: dict[str, Any] = {}
    for key, value in values.items():
        key = _validate_config_key(key)
        if key in _CONFIG_KNOWN_ORDER:
            updates[key] = _validate_known_config_value(key, value)
        else:
            updates[key] = _validate_config_value(key, value)
    return updates


def _write_config_updates(root: Path, name: str, updates: dict[str, Any]) -> dict:
    """Écrit des valeurs dans ``config.toml`` en préservant les autres clés.

    Le fichier existant est relu (``tomllib``/``tomli``/analyseur minimal),
    seules les clés fournies changent ; les autres sont réécrites telles
    quelles. Les **sections** TOML ne sont pas prises en charge (l'écrivain est
    volontairement minimal) : leur présence fait refuser l'écriture au lieu de
    les perdre. Retourne l'état décrit du plugin.
    """
    base = _plugin_base(root, name)
    path = base / "config.toml"
    if path.is_symlink():
        raise ValueError("config.toml : lien symbolique refusé")
    existing: dict[str, Any] = {}
    if path.is_file():
        _confined(root, path, "config.toml")
        try:
            raw = _toml_loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(
                "config.toml illisible : écriture refusée (corrigez le fichier)"
            ) from exc
        if not isinstance(raw, dict):
            raise ValueError("config.toml : table TOML attendue")
        sections = sorted(key for key, value in raw.items() if isinstance(value, dict))
        if sections:
            raise ValueError(
                "config.toml contient des sections TOML "
                f"({', '.join(sections)}) : édition depuis l'interface refusée"
            )
        existing = dict(raw)
    merged = dict(existing)
    merged.update(updates)
    if updates.get("profiles") == []:
        # Liste vide = tous les profils : la clé disparaît du fichier.
        merged.pop("profiles", None)
    text = _toml_dumps(merged)
    if len(text.encode("utf-8")) > MAX_CONFIG_BYTES:
        raise ValueError(
            f"config.toml : contenu trop volumineux (max {MAX_CONFIG_BYTES} octets)"
        )
    _write_text_atomic(path, text)
    return _state_after(root, name)


def set_plugin_enabled(
    root: str | Path | None, name: str, enabled: bool
) -> dict[str, Any]:
    """Active ou désactive un plugin (``enabled`` dans ``config.toml``).

    Seule la clé ``enabled`` change ; les autres clés, connues ou libres, sont
    préservées. Retourne l'état décrit du plugin (``describe_plugin``).
    """
    if not isinstance(enabled, bool):
        raise ValueError("« enabled » doit être un booléen")
    return _write_config_updates(plugins_root(root), name, {"enabled": enabled})


def set_plugin_config(
    root: str | Path | None, name: str, values: dict[str, Any]
) -> dict[str, Any]:
    """Met à jour ``config.toml`` depuis une interface, sans rien perdre.

    Clés connues (validées comme au chargement) : ``enabled``, ``max_results``
    (1–50), ``timeout_s`` (> 0, plafonné à 60 s), ``weight`` (0–10),
    ``profiles`` (alias normalisés ; liste vide = tous les profils, clé
    retirée) et ``local``. Les autres clés sont des **paramètres libres** :
    scalaires (str, int, float fini, bool) ou listes de scalaires, nom sans
    point ni séparateur de chemin, texte ≤ 2 000 caractères, liste ≤ 100
    éléments, fichier ≤ 20 000 octets. Un type exotique (table, ``None``,
    date, objet) est refusé par ``ValueError``. Retourne l'état décrit.
    """
    return _write_config_updates(
        plugins_root(root), name, _validate_config_updates(values)
    )


def activate_version(
    root: str | Path | None, name: str, version: str | None = None
) -> dict[str, Any]:
    """Active un snapshot existant, ou revient aux fichiers de travail.

    ``version=None`` (ou vide) remet ``active_version`` à ``null`` : le
    chargeur lit alors ``plugin.py``/``config.toml`` de travail. Sinon, le
    snapshot ``versions/vNNNN`` doit exister, contenir ``plugin.py`` et rester
    sous la racine. Le manifeste de travail est réécrit **atomiquement**, sans
    toucher aux autres champs. Retourne l'état décrit du plugin.
    """
    root_path = plugins_root(root)
    base, manifest = _read_working_manifest(root_path, name)
    updated = dict(manifest)
    if version in (None, ""):
        updated["active_version"] = None
    else:
        version = str(version)
        if not _VERSION_RE.match(version):
            raise ValueError(
                "version invalide : nom du type v0001 attendu (ou None pour "
                "les fichiers de travail)"
            )
        snapshot = base / "versions" / version
        if not snapshot.is_dir():
            raise FileNotFoundError(
                f"plugin « {name} » : snapshot {version} introuvable"
            )
        if not _within(root_path, snapshot):
            raise ValueError(
                f"plugin « {name} » : snapshot {version} hors de la racine"
            )
        plugin_path = snapshot / "plugin.py"
        if not plugin_path.is_file():
            raise FileNotFoundError(
                f"plugin « {name} » : plugin.py absent du snapshot {version}"
            )
        if not _within(root_path, plugin_path):
            raise ValueError(
                f"plugin « {name} » : plugin.py du snapshot {version} hors de "
                "la racine"
            )
        snapshot_manifest = snapshot / "manifest.json"
        if snapshot_manifest.is_file():
            try:
                declared = _read_manifest(snapshot_manifest)
            except ValueError as exc:
                raise ValueError(
                    f"plugin « {name} » : snapshot {version} illisible "
                    f"({_exc_text(exc)})"
                ) from exc
            if declared.get("name") not in (None, name):
                raise ValueError(
                    f"plugin « {name} » : le snapshot {version} déclare "
                    f"{declared.get('name')!r}"
                )
        match = _VERSION_RE.fullmatch(version)
        if match is None:  # pragma: no cover - version validée ci-dessus
            raise ValueError(f"version invalide : {version!r}")
        updated["active_version"] = version
        updated["version"] = int(match.group(1))
    _write_json(base / "manifest.json", updated)
    return _state_after(root_path, name)


def _validate_new_plugin_name(name: Any) -> str:
    """Valide le nom d'un plugin à créer (format et noms réservés)."""
    name = str(name)
    if not _NAME_RE.match(name):
        raise ValueError(f"nom de plugin invalide : {name!r} (^[a-z0-9_]+$ attendu)")
    if name in RESERVED_NAMES:
        raise ValueError(f"nom de plugin réservé : « {name} »")
    return name


def _new_plugin_dir(root: Path, name: str) -> Path:
    """Crée le dossier d'un nouveau plugin (racine créée si besoin)."""
    root_path = plugins_root(root)
    root_path.mkdir(parents=True, exist_ok=True)
    base = root_path / name
    if base.exists() or base.is_symlink():
        raise ValueError(f"plugin « {name} » : un dossier de ce nom existe déjà")
    base.mkdir(parents=False)
    return base


def _template_body(template: str, target: str) -> str:
    """Corps de ``search()`` pour un gabarit donné (aucun réseau implicite)."""
    if template == "data":
        return (
            "        # Gabarit « data » : une sortie structurée, sans réseau.\n"
            "        # Les clés libres de config.toml arrivent dans services.config.\n"
            '        config = getattr(self.services, "config", None) or {}\n'
            "        first_terms = [terms[0] for terms in ctx.keyword_sets if terms]\n"
            "        return PluginOutput(\n"
            "            data={\n"
            '                "brief": (ctx.brief or "")[:200],\n'
            '                "keywords": first_terms[:5],\n'
            '                "source": str(config.get("source") or "gabarit data"),\n'
            "            }\n"
            "        )\n"
        )
    if template == "fetch":
        return (
            "        # Gabarit « fetch » : lit la page déclarée dans config.toml\n"
            '        # (`url = "https://…"`), par le service gardé du pipeline\n'
            "        # (schémas http(s), robots.txt, anti-SSRF, plafond d'octets).\n"
            '        config = getattr(self.services, "config", None) or {}\n'
            '        url = str(config.get("url") or "").strip()\n'
            "        if not url:\n"
            "            return PluginOutput()\n"
            "        page = await self.services.fetch_url(\n"
            "            url, timeout=ctx.timeout_s\n"
            "        )\n"
            "        return PluginOutput(\n"
            "            hits=[\n"
            "                PluginHit(\n"
            '                    url=page["url"],\n'
            '                    title=page.get("title") or url,\n'
            '                    snippet=(page.get("text") or "")[:400],\n'
            "                )\n"
            "            ]\n"
            "        )\n"
        )
    if template == "hits":
        return (
            "        # Gabarit « hits » : rend les URL déclarées dans config.toml\n"
            '        # (`urls = ["https://…"]`), sans réseau. Remplacez cette liste\n'
            "        # par votre propre source de résultats.\n"
            '        config = getattr(self.services, "config", None) or {}\n'
            '        urls = [str(url) for url in config.get("urls") or []]\n'
            "        hits = [PluginHit(url=url) for url in urls][:10]\n"
            "        return PluginOutput(hits=hits)\n"
        )
    if template == "passages":
        return (
            "        # Gabarit « passages » : rend le texte déclaré dans config.toml\n"
            '        # (`text = "…"`, `source = "…"`). Le découpage en passages\n'
            "        # reste fait par l'orchestrateur.\n"
            '        config = getattr(self.services, "config", None) or {}\n'
            '        text = str(config.get("text") or "").strip()\n'
            "        if not text:\n"
            "            return PluginOutput()\n"
            "        return PluginOutput(\n"
            "            passages=[\n"
            "                PluginPassage(\n"
            "                    text=text,\n"
            '                    source=str(config.get("source") or "config.toml"),\n'
            "                )\n"
            "            ]\n"
            "        )\n"
        )
    if target == "output":
        return (
            "        # Gabarit « echo » : renvoie le brief reçu, sans réseau.\n"
            '        return PluginOutput(data={"echo": (ctx.brief or "")[:200]})\n'
        )
    return (
        "        # À compléter : le gabarit ne fait aucun appel réseau.\n"
        "        return PluginOutput()\n"
    )


def _template_imports(template: str) -> str:
    """Noms du contrat importés par un gabarit (aucun import inutile)."""
    names = ["PluginOutput"]
    if template in ("fetch", "hits"):
        names.insert(0, "PluginHit")
    if template == "passages":
        names.insert(0, "PluginPassage")
    return ", ".join(names)


def _plugin_skeleton(name: str, target: str, uses: str, template: str = "echo") -> str:
    """Code de ``plugin.py`` d'un plugin créé depuis l'interface (sans réseau)."""
    needs_config = template in ("data", "fetch", "hits", "passages")
    constructor = (
        "\n    def __init__(self, services=None):\n"
        "        # Les clés libres de config.toml arrivent dans services.config.\n"
        "        self.services = services\n"
        if needs_config
        else ""
    )
    return (
        f'"""Plugin de pipeline « {name} » (cible {target}, gabarit {template}).\n'
        "\n"
        "Créé depuis Brained Search : c'est du code de confiance, exécuté sans\n"
        "bac à sable. Complétez le corps de search() puis activez le plugin.\n"
        '"""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        f"from brained_search.search_plugins import {_template_imports(template)}\n"
        "\n"
        "\n"
        "class Plugin:\n"
        "    # Le manifeste et config.toml font foi ; ces attributs ne sont que des\n"
        "    # valeurs de repli quand un champ y est absent.\n"
        f'    name = "{name}"\n'
        f'    target = "{target}"\n'
        f'    uses = "{uses}"\n'
        f"{constructor}"
        "\n"
        "    async def search(self, ctx):\n"
        f"{_template_body(template, target)}"
    )


def render_plugin_template(
    target: str,
    uses: str = "both",
    template: str = "echo",
    name: str = "mon_plugin",
) -> dict[str, Any]:
    """Code et manifeste d'un gabarit, **sans rien écrire sur le disque**.

    Sert à montrer exactement ce que ``create_plugin`` créerait : un assistant
    ou une interface peut ainsi présenter le squelette avant de le créer.
    """
    template, target, uses, name = _check_template(name, target, uses, template)
    return {
        "name": name,
        "target": target,
        "uses": uses,
        "template": template,
        "plugin_py": _plugin_skeleton(name, target, uses, template),
        "manifest": _manifest_for(name, target, uses),
    }


def _check_template(
    name: str, target: str, uses: str, template: str
) -> tuple[str, str, str, str]:
    """Valide nom, cible, usages et gabarit ; retourne les valeurs normalisées."""
    name = _validate_new_plugin_name(name)
    if target not in TARGETS:
        raise ValueError("cible invalide : llm2, scraper, llm1 ou output attendu")
    if uses not in USES:
        raise ValueError("usage invalide : brief, keywords ou both attendu")
    template = str(template or "echo").strip().lower()
    if template not in TEMPLATES:
        raise ValueError(
            f"gabarit inconnu : {template!r} ({', '.join(TEMPLATES)} attendu)"
        )
    allowed = TEMPLATE_TARGETS[template]
    if target not in allowed:
        raise ValueError(
            f"gabarit {template!r} pour la cible {' ou '.join(allowed)} "
            f"uniquement (cible {target!r} reçue) ; « echo » accepte les quatre"
        )
    return template, target, uses, name


def _manifest_for(
    name: str, target: str, uses: str, network: bool = DEFAULT_PLUGIN_NETWORK
) -> dict[str, Any]:
    """Manifeste par défaut d'un plugin créé depuis l'interface.

    ``network`` suit le gabarit : seul ``fetch`` lit des pages, donc seul lui
    déclare un besoin de réseau (sans quoi son test s'exécuterait réseau coupé).
    """
    return {
        "name": name,
        "api_version": API_VERSION,
        "entry_point": "plugin:Plugin",
        "target": target,
        "uses": uses,
        "max_results": DEFAULT_PLUGIN_RESULTS,
        "profiles": list(PIPELINE_PROFILES),
        "local": DEFAULT_PLUGIN_LOCAL,
        "network": bool(network),
        "active_version": None,
        "version": 0,
    }


def _plugin_readme(name: str, target: str, uses: str, template: str) -> str:
    """``README.md`` d'un plugin créé : ce qu'il fait et comment le tester."""
    return (
        f"# {name}\n"
        "\n"
        f"Plugin de pipeline, cible `{target}`, usages `{uses}`, "
        f"gabarit `{template}`.\n"
        "\n"
        "## Ce qu'il fait\n"
        "\n"
        "Le gabarit ne fait aucun appel réseau tant que `config.toml` ne déclare\n"
        "rien. Complétez `search()` dans `plugin.py`, puis :\n"
        "\n"
        "1. **Valider** : structure et manifeste, sans exécuter le code ;\n"
        "2. **Tester** : exécute le plugin une fois (le code est importé) ;\n"
        "3. **Activer** : `enabled = true` et ajout à la liste d'autorisation.\n"
        "\n"
        "## Limites\n"
        "\n"
        "- Une sortie ne mélange pas les familles : `hits` pour `llm2`/`scraper`,\n"
        "  `passages`/`documents` pour `llm1`, `data` pour `output`.\n"
        "- Pas d'accès réseau direct : la lecture d'une page passe par\n"
        "  `services.fetch_url` (scraper gardé).\n"
        "- Aucun secret dans les fichiers du plugin : les clés se déclarent dans\n"
        "  les réglages de l'application, jamais dans `config.toml`.\n"
    )


def create_plugin(
    root: str | Path | None,
    name: str,
    target: str,
    uses: str = "both",
    template: str = "echo",
) -> dict[str, Any]:
    """Crée l'arborescence d'un plugin **désactivé**, sans réseau.

    Écrit ``manifest.json`` (cible, ``uses``, ``api_version``, profils,
    ``entry_point``), ``plugin.py`` (gabarit, voir :func:`render_plugin_template`),
    ``config.toml`` avec ``enabled = false`` et un ``README.md`` décrivant le
    cycle valider/tester/activer : un plugin créé ne se charge donc jamais tant
    qu'il n'est pas explicitement activé. La racine est créée si elle manque
    (action explicite d'administration). Refuse un nom invalide ou réservé, un
    dossier déjà existant, une cible/``uses`` inconnus, et un gabarit inconnu ou
    incompatible avec la cible. Retourne l'état décrit du plugin.
    """
    template, target, uses, name = _check_template(name, target, uses, template)
    root_path = plugins_root(root)
    root_path.mkdir(parents=True, exist_ok=True)
    base = root_path / name
    if base.exists() or base.is_symlink():
        raise ValueError(f"plugin « {name} » : un dossier de ce nom existe déjà")
    base.mkdir(parents=False)
    try:
        _write_text_atomic(
            base / "plugin.py", _plugin_skeleton(name, target, uses, template)
        )
        _write_json(
            base / "manifest.json",
            _manifest_for(name, target, uses, network=template == "fetch"),
        )
        _write_text_atomic(base / "config.toml", _toml_dumps({"enabled": False}))
        _write_text_atomic(
            base / "README.md", _plugin_readme(name, target, uses, template)
        )
    except BaseException:
        shutil.rmtree(base, ignore_errors=True)
        raise
    return _state_after(root_path, name)


def _plugin_file_path(root: Path, name: str, filename: str) -> Path:
    """Chemin d'un fichier autorisé d'un plugin (liste blanche + confinement)."""
    filename = str(filename)
    if filename not in PLUGIN_FILES:
        raise ValueError(
            f"fichier non autorisé : {filename!r} "
            "(plugin.py, config.toml, manifest.json ou README.md attendu)"
        )
    base = _plugin_base(root, name)
    path = base / filename
    if not _within(root, path):
        raise ValueError(f"{filename} hors de la racine des plugins")
    if path.is_symlink():
        raise ValueError(f"{filename} : lien symbolique refusé")
    return path


def _read_text_limited(path: Path, label: str) -> str:
    """Lit un fichier UTF-8 borné ; erreurs lisibles, sans contenu recopié."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ValueError(
            f"{label} : lecture impossible ({type(exc).__name__})"
        ) from exc
    if size > MAX_PLUGIN_FILE_BYTES:
        raise ValueError(
            f"{label} : fichier trop volumineux (max {MAX_PLUGIN_FILE_BYTES} octets)"
        )
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} : contenu non UTF-8") from exc
    except OSError as exc:
        raise ValueError(
            f"{label} : lecture impossible ({type(exc).__name__})"
        ) from exc


def read_plugin_file(root: str | Path | None, name: str, filename: str) -> str:
    """Lit un fichier d'un plugin, confiné et borné.

    Liste blanche : ``plugin.py``, ``config.toml``, ``manifest.json``,
    ``README.md``. Un lien symbolique, un chemin hors de la racine, un fichier
    absent, non UTF-8 ou plus gros que 200 000 octets lèvent ``ValueError`` /
    ``FileNotFoundError``. ``config.toml`` est lisible (l'interface l'édite) :
    c'est à l'appelant de ne pas afficher ses valeurs sensibles.
    """
    root_path = plugins_root(root)
    path = _plugin_file_path(root_path, name, filename)
    if not path.is_file():
        raise FileNotFoundError(f"plugin « {name} » : {filename} absent")
    return _read_text_limited(path, str(filename))


def write_plugin_file(
    root: str | Path | None, name: str, filename: str, content: str
) -> dict[str, Any]:
    """Écrit un fichier d'un plugin, confiné, borné et validé avant écriture.

    - ``plugin.py`` : la syntaxe est compilée (une erreur de syntaxe est
      refusée, sans recopier le code) ; **le fichier n'est pas activé** — un
      snapshot actif reste actif, il faut ``activate_version(..., None)`` pour
      revenir aux fichiers de travail ;
    - ``manifest.json`` : doit être un objet JSON dont ``name`` égale le dossier
      et dont les champs connus sont valides ;
    - ``config.toml`` : doit être un TOML relisible ;
    - ``README.md`` : texte libre.
    """
    root_path = plugins_root(root)
    path = _plugin_file_path(root_path, name, filename)
    if not isinstance(content, str):
        raise ValueError("contenu texte attendu")
    try:
        payload = content.encode("utf-8")
    except UnicodeEncodeError as exc:  # pragma: no cover - chaîne Python valide
        raise ValueError("contenu non encodable en UTF-8") from exc
    if len(payload) > MAX_PLUGIN_FILE_BYTES:
        raise ValueError(
            f"{filename} : contenu trop volumineux "
            f"(max {MAX_PLUGIN_FILE_BYTES} octets)"
        )
    if filename == "plugin.py":
        try:
            compile(content, filename, "exec")
        except SyntaxError as exc:
            raise ValueError(
                f"plugin.py : erreur de syntaxe (ligne {exc.lineno or '?'})"
            ) from exc
    elif filename == "manifest.json":
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"manifest.json : JSON invalide (ligne {exc.lineno}, "
                f"colonne {exc.colno})"
            ) from exc
        if not isinstance(data, dict):
            raise ValueError("manifest.json doit contenir un objet JSON")
        if data.get("name") != name:
            raise ValueError(
                f"manifest.json : name doit valoir « {name} » (dossier du plugin)"
            )
        _, manifest_errors = _manifest_metadata(data, name)
        if manifest_errors:
            raise ValueError("; ".join(manifest_errors))
    elif filename == "config.toml":
        _toml_loads(content)
    existed = path.is_file()
    _write_text_atomic(path, content)
    return {
        "name": name,
        "filename": filename,
        "path": str(path),
        "size": len(payload),
        "created": not existed,
    }


def _archive_read(data: Any) -> tuple[str, dict[str, bytes]]:
    """Valide une archive zip de plugin et retourne ``(nom, fichiers)``.

    Refuse, avant toute écriture : une archive trop grosse ou trop longue, un
    chemin absolu ou contenant ``..`` (zip-slip), un lien symbolique, plusieurs
    dossiers racine, un fichier hors liste blanche, un fichier en double, un
    ``manifest.json`` invalide ou qui déclare une version active (les snapshots
    ne sont pas exportés) et un ``plugin.py`` qui ne compile pas.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("archive : contenu binaire attendu")
    payload = bytes(data)
    if not payload:
        raise ValueError("archive vide")
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError(f"archive trop volumineuse (max {MAX_ARCHIVE_BYTES} octets)")
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("archive zip illisible") from exc
    files: dict[str, bytes] = {}
    roots: set[str] = set()
    total = 0
    with archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        if not infos:
            raise ValueError("archive vide")
        if len(infos) > MAX_ARCHIVE_ENTRIES:
            raise ValueError(
                f"archive : {MAX_ARCHIVE_ENTRIES} fichiers au plus attendus"
            )
        for info in infos:
            entry = info.filename.replace("\\", "/")
            parts = entry.split("/")
            if (
                entry.startswith("/")
                or len(parts) != 2
                or any(part in ("", ".", "..") for part in parts)
            ):
                raise ValueError(
                    f"archive : chemin invalide {entry!r} "
                    "(un dossier racine et un fichier attendus)"
                )
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise ValueError(f"archive : lien symbolique refusé ({entry!r})")
            if info.file_size > MAX_PLUGIN_FILE_BYTES:
                raise ValueError(
                    f"archive : {entry!r} dépasse {MAX_PLUGIN_FILE_BYTES} octets"
                )
            total += info.file_size
            if total > MAX_ARCHIVE_UNCOMPRESSED:
                raise ValueError(
                    "archive : contenu décompressé trop volumineux "
                    f"(max {MAX_ARCHIVE_UNCOMPRESSED} octets)"
                )
            if parts[1] not in PLUGIN_FILES:
                raise ValueError(
                    f"archive : fichier non autorisé {parts[1]!r} "
                    "(plugin.py, config.toml, manifest.json ou README.md)"
                )
            if parts[1] in files:
                raise ValueError(f"archive : fichier en double ({parts[1]!r})")
            roots.add(parts[0])
            files[parts[1]] = archive.read(info)
    if len(roots) != 1:
        raise ValueError("archive : un seul dossier racine attendu")
    name = roots.pop()
    if not _NAME_RE.match(name):
        raise ValueError(
            f"archive : nom de plugin invalide {name!r} (^[a-z0-9_]+$ attendu)"
        )
    if name in RESERVED_NAMES:
        raise ValueError(f"archive : nom de plugin réservé « {name} »")
    if "manifest.json" not in files:
        raise ValueError("archive : manifest.json absent")
    if "plugin.py" not in files:
        raise ValueError("archive : plugin.py absent")
    try:
        manifest = json.loads(files["manifest.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("archive : manifest.json illisible") from exc
    if not isinstance(manifest, dict):
        raise ValueError("archive : manifest.json doit contenir un objet JSON")
    if manifest.get("name") != name:
        raise ValueError(
            f"archive : manifest.json déclare {manifest.get('name')!r}, "
            f"dossier {name!r}"
        )
    if manifest.get("active_version") not in (None, ""):
        raise ValueError(
            "archive : active_version doit être null "
            "(les snapshots ne sont pas exportés)"
        )
    _, manifest_errors = _manifest_metadata(manifest, name)
    if manifest_errors:
        raise ValueError("archive : " + "; ".join(manifest_errors))
    # Sécurité : un plugin importé n'est **jamais** actif. ``enabled`` est
    # forcé à ``false`` dans la configuration décompressée, en préservant les
    # autres clés (les clés libres du plugin). Un ``config.toml`` absent est
    # créé avec ce seul réglage : sans lui, un plugin sans configuration
    # serait actif par défaut.
    if "config.toml" in files:
        try:
            imported = _toml_loads(files["config.toml"].decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("archive : config.toml illisible") from exc
        if not isinstance(imported, dict):
            raise ValueError("archive : config.toml doit être une table TOML")
        sections = sorted(
            key for key, value in imported.items() if isinstance(value, dict)
        )
        if sections:
            # L'écrivain est volontairement minimal : réécrire des sections
            # risquerait de les perdre. Refuser est sûr et explicite.
            raise ValueError(
                "archive : config.toml contient des sections TOML "
                f"({', '.join(sections)}), import refusé"
            )
    else:
        imported = {}
    imported["enabled"] = False
    files["config.toml"] = _toml_dumps(imported).encode("utf-8")
    try:
        source = files["plugin.py"].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("archive : plugin.py non UTF-8") from exc
    try:
        compile(source, "plugin.py", "exec")
    except SyntaxError as exc:
        raise ValueError(
            f"archive : plugin.py erreur de syntaxe (ligne {exc.lineno or '?'})"
        ) from exc
    return name, files


def import_plugin_archive(
    root: str | Path | None, data: bytes, replace: bool = False
) -> dict[str, Any]:
    """Installe un plugin depuis une archive zip (voir :func:`_archive_read`).

    Tout est validé **avant** l'écriture finale : l'archive est décompressée
    dans un dossier temporaire sous la racine, puis renommée en
    ``<root>/<name>``. ``replace=False`` refuse un plugin déjà installé ;
    ``replace=True`` remplace son dossier de travail (l'ancien est restauré si
    la bascule échoue).

    Sécurité : le plugin importé est **toujours désactivé** — ``enabled`` est
    forcé à ``false`` dans le ``config.toml`` décompressé (créé avec ce seul
    réglage s'il manquait), les autres clés étant préservées. Un import
    n'exécute donc jamais du code de plugin, et l'importer ne le met pas non
    plus dans l'allowlist. Retourne l'état décrit du plugin installé.
    """
    name, files = _archive_read(data)
    root_path = plugins_root(root)
    root_path.mkdir(parents=True, exist_ok=True)
    target = root_path / name
    if target.is_symlink():
        raise ValueError(f"plugin « {name} » : dossier symbolique refusé")
    if target.exists() and not replace:
        raise ValueError(f"plugin « {name} » : déjà installé (remplacement refusé)")
    temporary = root_path / f".import-{uuid.uuid4().hex[:8]}"
    previous: Path | None = None
    temporary.mkdir(parents=False)
    try:
        for filename, content in files.items():
            (temporary / filename).write_bytes(content)
        if target.exists():
            previous = root_path / f".replace-{uuid.uuid4().hex[:8]}"
            target.rename(previous)
        temporary.rename(target)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        if previous is not None and previous.exists() and not target.exists():
            previous.rename(target)
        raise
    if previous is not None:
        shutil.rmtree(previous, ignore_errors=True)
    return _state_after(root_path, name)


def _is_secret_config_key(key: str) -> bool:
    """Vrai si le nom d'une clé de ``config.toml`` évoque un secret."""
    lowered = str(key).lower()
    return any(marker in lowered for marker in _SECRET_CONFIG_MARKERS)


def _filter_config_for_export(text: str) -> str:
    """``config.toml`` expurgé pour un téléchargement.

    Choix de sécurité : l'export d'une archive **ne contient jamais une clé
    sensible** (nom contenant ``key``, ``token``, ``secret``, ``password``,
    ``credential``, ``auth`` ou ``cookie``). Les clés plates restantes sont
    conservées ; les sections TOML et les valeurs non prises en charge sont
    écartées (elles ne peuvent pas être réécrites sans risque). Une
    configuration illisible n'est pas exportée du tout (chaîne vide).
    """
    try:
        raw = _toml_loads(text)
    except ValueError:
        return ""
    if not isinstance(raw, dict):
        return ""
    clean: dict[str, Any] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or _is_secret_config_key(key):
            continue
        if isinstance(value, dict):
            continue
        try:
            if isinstance(value, list):
                clean[key] = [_validate_config_value(key, item) for item in value]
            else:
                clean[key] = _validate_config_value(key, value)
        except ValueError:
            continue
    try:
        return _toml_dumps(clean)
    except ValueError:  # pragma: no cover - valeurs déjà validées
        return ""


def export_plugin_archive(root: str | Path | None, name: str) -> bytes:
    """Archive zip des **fichiers de travail** d'un plugin, pour téléchargement.

    Contenu : ``manifest.json`` (``active_version`` remis à ``null`` : les
    snapshots ne sont pas exportés, donc l'archive se recharge telle quelle),
    ``plugin.py``, ``README.md`` s'il existe et ``config.toml`` **expurgé**
    (:func:`_filter_config_for_export` : aucune clé sensible). Le nom des
    entrées est ``<name>/<fichier>``, ce qu'accepte
    :func:`import_plugin_archive`.
    """
    root_path = plugins_root(root)
    base = _plugin_base(root_path, name)
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise FileNotFoundError(f"plugin « {name} » : manifest.json absent")
    try:
        manifest = _read_manifest(manifest_path)
    except ValueError as exc:
        raise ValueError(
            f"plugin « {name} » : manifest.json illisible ({_exc_text(exc)})"
        ) from exc
    exported = dict(manifest)
    exported["active_version"] = None
    files: dict[str, Any] = {
        "manifest.json": json.dumps(exported, ensure_ascii=False, indent=2) + "\n"
    }
    plugin_path = base / "plugin.py"
    if not plugin_path.is_file():
        raise FileNotFoundError(f"plugin « {name} » : plugin.py absent")
    if plugin_path.is_symlink():
        raise ValueError("plugin.py : lien symbolique refusé")
    files["plugin.py"] = _read_text_limited(plugin_path, "plugin.py")
    readme_path = base / "README.md"
    if readme_path.is_file() and not readme_path.is_symlink():
        files["README.md"] = _read_text_limited(readme_path, "README.md")
    config_path = base / "config.toml"
    if config_path.is_file() and not config_path.is_symlink():
        filtered = _filter_config_for_export(
            _read_text_limited(config_path, "config.toml")
        )
        if filtered:
            files["config.toml"] = filtered
    total = sum(len(str(content).encode("utf-8")) for content in files.values())
    if total > MAX_ARCHIVE_UNCOMPRESSED:
        raise ValueError(
            f"archive : contenu trop volumineux (max {MAX_ARCHIVE_UNCOMPRESSED} "
            "octets)"
        )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for filename in ("manifest.json", "plugin.py", "README.md", "config.toml"):
            if filename not in files:
                continue
            info = zipfile.ZipInfo(f"{base.name}/{filename}", (1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, files[filename])
    payload = buffer.getvalue()
    if len(payload) > MAX_ARCHIVE_BYTES:  # pragma: no cover - contenu déjà borné
        raise ValueError(f"archive trop volumineuse (max {MAX_ARCHIVE_BYTES} octets)")
    return payload


def delete_snapshot(root: str | Path | None, name: str, version: str) -> dict:
    """Supprime un snapshot **inactif** ; l'actif est refusé.

    Pour supprimer la version active, revenir d'abord aux fichiers de travail
    (``activate_version(root, name, None)``) : un plugin ne se retrouve jamais
    dans un état où son manifeste pointe une version absente.
    """
    root_path = plugins_root(root)
    base, manifest = _read_working_manifest(root_path, name)
    version = str(version or "")
    if not _VERSION_RE.match(version):
        raise ValueError("version invalide : nom du type v0001 attendu")
    if manifest.get("active_version") == version:
        raise ValueError(
            f"snapshot {version} actif : revenez aux fichiers de travail avant "
            "de le supprimer"
        )
    snapshot = base / "versions" / version
    if snapshot.is_symlink():
        raise ValueError(f"snapshot {version} : lien symbolique refusé")
    if not snapshot.is_dir():
        raise FileNotFoundError(f"plugin « {name} » : snapshot {version} introuvable")
    if not _within(root_path, snapshot):
        raise ValueError(f"snapshot {version} : chemin hors de la racine")
    shutil.rmtree(snapshot)
    return _state_after(root_path, name)


def remove_plugin(
    root: str | Path | None, name: str, confirm: bool = False
) -> dict[str, str]:
    """Supprime un plugin entier, uniquement sur confirmation explicite.

    Sans ``confirm=True`` l'appel lève ``ValueError`` : la suppression
    (irréversible) est une action d'administration que l'interface doit faire
    confirmer. Le dossier supprimé est confiné à la racine.
    """
    root_path = plugins_root(root)
    base = _plugin_base(root_path, name)
    if confirm is not True:
        raise ValueError("suppression refusée : confirmation explicite requise")
    path = str(base)
    shutil.rmtree(base)
    return {"removed": str(name), "path": path}


# ---------------------------------------------------------------------------
# Plugin « page / modèle d'URL » (création par URL, sans réseau à la création)
# ---------------------------------------------------------------------------

#: Marqueur remplacé à l'exécution par la requête encodée (mode
#: ``search_template``) ; son absence donne le mode ``page``.
URL_TEMPLATE_MARKER = "{query}"

#: Code du plugin généré : petit, sans réseau direct (tout passe par
#: ``services.fetch_url``, le scraper gardé du pipeline). ``__NAME__`` est
#: remplacé à la création ; aucun autre formatage n'est appliqué.
URL_PLUGIN_TEMPLATE = (
    '"""Plugin « __NAME__ » (cible output) : page lue via '
    "services.fetch_url.\n"
    '''
Généré par l'interface : aucun réseau direct, aucun import externe. La page
est lue par le scraper du pipeline (anti-SSRF, robots.txt, plafond d'octets,
délai, repli Jina) ; le résultat est **la page consultée**, pas une SERP
analysée. Les passages sont classés par recouvrement lexical avec la requête.
"""

from urllib.parse import quote

from brained_search.citations import normalize_for_match
from brained_search.search_plugins import PluginOutput


def _terms(text):
    """Termes comparables d'un texte (normalisés, sans mots très courts)."""
    return {word for word in normalize_for_match(text).split() if len(word) > 2}


class Plugin:
    name = "__NAME__"
    target = "output"
    uses = "both"

    def __init__(self, services=None):
        self.services = services

    async def search(self, ctx):
        config = dict(getattr(self, "plugin_config", None) or {})
        url = str(config.get("url") or "").strip()
        mode = str(config.get("mode") or "page").strip()
        title = str(config.get("title") or "").strip()
        try:
            wanted = int(config.get("max_passages") or 5)
        except (TypeError, ValueError):
            wanted = 5
        try:
            limit = int(getattr(self, "max_results", 10) or 10)
        except (TypeError, ValueError):
            limit = 10
        wanted = max(1, min(wanted, limit, 10))
        query = str(getattr(ctx, "brief", "") or "").strip()
        keyword_sets = getattr(ctx, "keyword_sets", None) or []
        if not query and keyword_sets:
            query = " ".join(keyword_sets[0]).strip()
        terms = set()
        for text in [str(getattr(ctx, "brief", "") or "")] + [
            " ".join(words) for words in keyword_sets
        ]:
            terms |= _terms(text)
        if mode == "search_template":
            url = url.replace("{query}", quote(query, safe=""))
        if not url:
            raise RuntimeError("plugin « __NAME__ » : url absente de config.toml")
        fetch = getattr(self.services, "fetch_url", None) if self.services else None
        if fetch is None:
            raise RuntimeError(
                "plugin « __NAME__ » : service fetch_url indisponible"
            )
        timeout = max(1.0, min(float(getattr(ctx, "timeout_s", 10.0) or 10.0), 30.0))
        page = await fetch(url, timeout=timeout)
        if not isinstance(page, dict):
            raise RuntimeError("plugin « __NAME__ » : réponse fetch_url invalide")
        page_title = str(page.get("title") or title or url)[:300]
        text = str(page.get("text") or "")
        scored = []
        for index, passage in enumerate(page.get("passages") or []):
            snippet = str((passage or {}).get("text") or "").strip()
            if not snippet:
                continue
            # Recouvrement **par mots** (pas par sous-chaîne : « rag » ne doit
            # pas compter dans « paragraphe »).
            words = set(normalize_for_match(snippet).split())
            score = sum(1 for term in terms if term in words)
            scored.append(
                (
                    score,
                    index,
                    {
                        "title": str(passage.get("title") or page_title)[:300],
                        "url": str(passage.get("url") or url)[:2048],
                        "score": score,
                        "snippet": snippet[:400],
                        "text": snippet[:2000],
                    },
                )
            )
        total = len(scored)
        matched = sum(1 for score, _index, _item in scored if score > 0)
        if terms and matched:
            # Tri stable : à score égal, l'ordre de la page est conservé.
            scored.sort(key=lambda entry: (-entry[0], entry[1]))
            note = ""
        elif terms:
            note = (
                "aucun passage ne correspond à la requête ; "
                "les premiers passages de la page sont renvoyés"
            )
        else:
            note = ""
        items = [item for _score, _index, item in scored[:wanted]]
        if not items and text:
            items = [
                {
                    "title": page_title,
                    "url": url[:2048],
                    "score": 0,
                    "snippet": text[:400],
                    "text": text[:2000],
                }
            ]
            total = 1
            if terms and not note:
                note = "aucun passage ne correspond à la requête"
        return PluginOutput(
            data={
                "title": page_title,
                "url": url[:2048],
                "mode": mode,
                "query": query[:200] if mode == "search_template" else "",
                "items": items,
                "score": max((item["score"] for item in items), default=0),
                "matched": sum(1 for item in items if item["score"] > 0),
                "total": total,
                "note": note,
            }
        )
'''
)


def validate_page_url(url: Any) -> tuple[str, str]:
    """Valide l'URL d'un plugin « page / modèle » ; retourne ``(url, mode)``.

    Refuse (``ValueError``) : non-chaîne, vide, > 2 048 caractères, espace ou
    caractère de contrôle, schéma autre que ``http``/``https`` (donc
    ``javascript:``, ``data:``, ``file:``…), URL sans hôte, **identifiants
    dans l'URL** (``user:pass@``) et ``{query}`` dans l'hôte (le modèle ne
    peut pas changer de destination). Le mode est ``search_template`` si
    l'URL contient ``{query}``, sinon ``page``. Aucun appel réseau n'est fait.
    """
    if not isinstance(url, str):
        raise ValueError("URL attendue (chaîne http(s))")
    text = url.strip()
    if not text:
        raise ValueError("URL vide")
    if len(text) > MAX_URL_CHARS:
        raise ValueError(f"URL trop longue (max {MAX_URL_CHARS} caractères)")
    if any(char.isspace() or ord(char) < 32 for char in text):
        raise ValueError("URL invalide (espace ou caractère de contrôle)")
    try:
        parts = urlsplit(text)
    except ValueError as exc:  # pragma: no cover - urlsplit est tolérant
        raise ValueError("URL illisible") from exc
    if parts.scheme.lower() not in ("http", "https"):
        raise ValueError(
            "URL http(s) attendue (javascript:, data: et file: sont refusés)"
        )
    if not parts.hostname:
        raise ValueError("URL sans hôte")
    if parts.username or parts.password:
        raise ValueError("URL avec identifiants (user:pass@) refusée")
    if URL_TEMPLATE_MARKER in parts.netloc:
        raise ValueError("le modèle {query} ne peut pas viser l'hôte de l'URL")
    mode = "search_template" if URL_TEMPLATE_MARKER in text else "page"
    return text, mode


#: Fragments de nom de paramètre qui évoquent un secret : l'URL n'est alors pas
#: recopiée dans la description de l'outil MCP (l'utilisateur la retrouve dans
#: ``config.toml``).
_SECRET_PARAM_HINTS = (
    "token",
    "secret",
    "password",
    "passwd",
    "apikey",
    "api_key",
    "key",
    "signature",
    "sig",
    "auth",
    "credential",
    "session",
    "cookie",
)


def url_query_parameters(url: str) -> list[str]:
    """Noms des paramètres de requête de l'URL (ordre d'apparition, sans doublon)."""
    try:
        query = urlsplit(url).query
    except ValueError:  # pragma: no cover - URL déjà validée
        return []
    names: list[str] = []
    for name, _value in parse_qsl(query, keep_blank_values=True):
        text = str(name or "").strip()
        if text and text not in names:
            names.append(text)
    return names


def url_sensitive_parameters(url: str) -> list[str]:
    """Paramètres dont le nom évoque un secret (jeton, clé, signature…)."""
    sensitive = []
    for name in url_query_parameters(url):
        lowered = name.lower()
        if any(hint in lowered for hint in _SECRET_PARAM_HINTS):
            sensitive.append(name)
    return sensitive


def url_warning(url: str) -> str:
    """Avertissement (français) sur les paramètres de l'URL, ``""`` si aucun.

    Une URL de modèle de recherche porte souvent ``?q=`` (normal) : ce n'est
    pas un blocage, seulement un rappel. Un nom de paramètre qui évoque un
    secret est signalé plus explicitement (l'URL n'est pas recopiée dans la
    description de l'outil MCP).
    """
    names = url_query_parameters(url)
    if not names:
        return ""
    sensitive = url_sensitive_parameters(url)
    if sensitive:
        return (
            "URL avec paramètres de requête dont le nom évoque un secret "
            f"({', '.join(sensitive)}) : elle n'est pas recopiée dans la "
            "description de l'outil MCP ; vérifiez sa configuration avant de "
            "partager le plugin."
        )
    return (
        "URL avec paramètres de requête "
        f"({', '.join(names)}) : vérifiez qu'ils ne contiennent pas de valeur "
        "sensible avant de partager le plugin."
    )


def _url_plugin_description(url: str, mode: str) -> str:
    """Description du plugin et de son outil MCP (une phrase, bornée à 300).

    Elle dit explicitement que le résultat est **la page consultée** : un
    modèle de recherche ne donne pas une SERP structurée, seulement le contenu
    de la page atteinte. Une URL avec paramètres est signalée (et **masquée**
    quand un nom de paramètre évoque un secret).
    """
    params = url_query_parameters(url)
    sensitive = bool(url_sensitive_parameters(url))
    display = url
    if sensitive:
        parts = urlsplit(url)
        display = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    if mode == "search_template":
        text = (
            f"Direct output plugin: URL search template {display}; {{query}} "
            "becomes the URL-encoded query, then that page is read (not a "
            "parsed SERP) and returned as bounded extracts."
        )
    else:
        text = (
            f"Direct output plugin: reads {display} through the pipeline "
            "scraper (SSRF/robots/limits) and returns bounded extracts of that "
            "page (not a parsed SERP)."
        )
    if params:
        if sensitive:
            text += " Query string omitted (sensitive parameter names)."
        else:
            text += " Warning: URL query parameters present; review before sharing."
    return " ".join(text.split())[:MAX_DESCRIPTION_CHARS]


def url_plugin_definition(name: str, url: str, title: str = "") -> dict[str, Any]:
    """Définition d'un plugin « page / modèle », **sans rien écrire**.

    Même validation et même contenu que :func:`create_url_plugin` (URL
    validée, ``mode``, ``title``, ``manifest`` et ``config`` normalisés), mais
    aucun dossier n'est créé : c'est ce que sauvegarde un brouillon, pour
    pouvoir relire, comparer et corriger une définition avant de l'installer.
    """
    page_url, mode = validate_page_url(url)
    clean_title = " ".join(str(title or "").split())[:MAX_TITLE_CHARS]
    configured, config_errors, _enabled = _normalize_config(
        {
            "enabled": False,
            "url": page_url,
            "mode": mode,
            "title": clean_title,
            "max_passages": 5,
        }
    )
    if config_errors:  # pragma: no cover - valeurs construites ici
        raise ValueError("; ".join(config_errors))
    description = _url_plugin_description(page_url, mode)
    manifest = {
        "name": name,
        "entry_point": "plugin:Plugin",
        "target": "output",
        "uses": "both",
        "max_results": DEFAULT_PLUGIN_RESULTS,
        "profiles": list(PIPELINE_PROFILES),
        "local": False,
        "network": True,
        "active_version": None,
        "version": 0,
        "description": description,
        "mcp_description": description,
    }
    return {
        "name": name,
        "url": page_url,
        "mode": mode,
        "title": clean_title,
        "manifest": manifest,
        "config": configured,
        "warning": url_warning(page_url),
    }


def create_url_plugin(
    root: str | Path | None, name: str, url: str, title: str = ""
) -> dict[str, Any]:
    """Crée un plugin ``output`` qui lit une page, **sans aucun appel réseau**.

    Deux modes, décidés par l'URL :

    - ``search_template`` si elle contient ``{query}`` : à l'exécution,
      ``{query}`` est remplacé par la requête encodée (brief, sinon premier
      ensemble de mots-clés) ;
    - ``page`` sinon : la même page est consultée à chaque appel.

    L'URL est validée (:func:`validate_page_url` : http(s), ≤ 2 048
    caractères, sans identifiants, sans ``{query}`` dans l'hôte) et un
    avertissement est rendu quand elle porte des paramètres
    (:func:`url_warning`). Le code généré est petit et **sans réseau direct** :
    il appelle ``services.fetch_url`` (scraper gardé du pipeline), classe les
    passages par recouvrement lexical avec la requête (brief + mots-clés) et
    rend ``PluginOutput(data={"title", "url", "mode", "query", "items":
    [{title, url, score, snippet, text}], "score", "matched", "total",
    "note"})`` — extraits bornés, ``items`` ≤ ``max_passages`` et
    ``max_results``. Sans passage pertinent, les premiers passages sont
    renvoyés avec la note « aucun passage ne correspond ». ``manifest.json`` porte
    ``target='output'``, ``uses='both'`` et une description qui rappelle que
    le résultat est la page, pas une SERP analysée ; ``config.toml`` porte
    ``enabled = false``, ``url``, ``mode``, ``title`` et ``max_passages`` (5).
    Un plugin créé n'est donc jamais actif : l'activer est un acte explicite,
    et l'ajouter à l'allowlist en est un autre.

    Le contenu écrit vient de :func:`url_plugin_definition` : un brouillon
    sauvegardé puis installé produit exactement ces fichiers.
    """
    name = _validate_new_plugin_name(name)
    definition = url_plugin_definition(name, url, title)
    root_path = plugins_root(root)
    base = _new_plugin_dir(root_path, name)
    try:
        _write_text_atomic(
            base / "plugin.py", URL_PLUGIN_TEMPLATE.replace("__NAME__", name)
        )
        _write_json(base / "manifest.json", definition["manifest"])
        _write_text_atomic(base / "config.toml", _toml_dumps(definition["config"]))
    except BaseException:
        shutil.rmtree(base, ignore_errors=True)
        raise
    state = _state_after(root_path, name)
    warning = definition["warning"]
    if warning:
        state["warning"] = warning
    return state
