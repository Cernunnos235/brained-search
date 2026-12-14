"""Chargement explicite des plugins de pipeline, et application du manifeste.

Ce module exécute le code des plugins, mais seulement ceux **déclarés**
(``BRAINED_PIPELINE_PLUGINS``, noms de dossiers sous la
racine). Aucun dossier n'est parcouru à l'aveugle. Il s'appuie sur
:mod:`storage` pour lire manifestes et configuration, et sur :mod:`contract`
pour le contrat et ses bornes.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from ..config import _env_str
from .contract import (
    _NAME_RE,
    DEFAULT_PLUGIN_LOCAL,
    DEFAULT_PLUGIN_RESULTS,
    DEFAULT_PLUGIN_WEIGHT,
    PIPELINE_PROFILES,
    RESERVED_NAMES,
    PluginContext,
    PluginOutput,
    PluginServices,
    SearchPlugin,
    _exc_text,
    truncate_output,
    validate_output_for_target,
    validate_plugin,
)
from .plugin_policy import (
    DEFAULT_PLUGIN_TIMEOUT_S,
    MAX_PLUGIN_TIMEOUT_S,
    MAX_TEST_DATA_CHARS,
    PLUGIN_CALL_GATE,
    clamp_timeout,
)
from .storage import (
    BUILTIN_PLUGIN_SPECS,
    BUILTIN_PLUGINS_ROOT,
    _confined,
    _manifest_metadata,
    _normalize_config,
    _normalize_profiles,
    _number_in_range,
    _read_manifest,
    _toml_loads,
    _within,
    plugins_root,
)

logger = logging.getLogger(__name__)

#: Variable d'environnement de l'allowlist.
PLUGINS_ENV = "BRAINED_PIPELINE_PLUGINS"
# ``config._env_str`` ajoute lui-même le préfixe ``BRAINED_`` : on lui passe
# donc le nom sans préfixe (et ``BRAINDED_`` reste accepté pour compatibilité).
_ENV_PLUGINS = "PIPELINE_PLUGINS"
#: Nom historique (faute de frappe) de l'allowlist, accepté pour compatibilité.
_LEGACY_PLUGINS_ENV = "BRAINDED_PIPELINE_PLUGINS"


def _allowlist_configured() -> bool:
    """Vrai si l'allowlist est un **choix explicite** : variable présente.

    La présence compte, pas la valeur : ``BRAINED_PIPELINE_PLUGINS=""`` (ou son
    nom historique ``BRAINDED_…``) est le choix explicite de n'autoriser
    **aucun** plugin — c'est le moyen documenté de retirer jusqu'aux plugins
    intégrés. Une variable absente laisse au contraire jouer les défauts
    (:data:`~brained_search.search_plugins.storage.BUILTIN_PLUGIN_SPECS`).
    """
    return (
        os.environ.get(PLUGINS_ENV) is not None
        or os.environ.get(_LEGACY_PLUGINS_ENV) is not None
    )


def default_plugin_specs() -> list[str]:
    """Allowlist effective quand aucun argument n'est donné au chargeur.

    - variable **présente** (même vide) : sa valeur, découpée comme d'habitude
      — vide veut dire « aucun plugin », déploiement compris ;
    - variable absente : les plugins **intégrés** actifs par défaut, donc une
      instance neuve fonctionne sans racine à créer ni allowlist à écrire.
    """
    if _allowlist_configured():
        raw = _env_str(_ENV_PLUGINS)
    else:
        raw = ",".join(BUILTIN_PLUGIN_SPECS)
    return [item.strip() for item in raw.split(",") if item.strip()]


# ---------------------------------------------------------------------------
# Chargement des modules
# ---------------------------------------------------------------------------


def _module_name_for(name: str, version: str | None) -> str:
    """Nom de module unique et stable pour un plugin chargé depuis un fichier.

    Le préfixe ``_brained_pipeline_plugin_`` évite toute collision avec un
    module installé ; le suffixe nom/version distingue les fichiers de travail
    et chaque snapshot, sans accumuler de modules à chaque rechargement.
    """
    suffix = re.sub(r"\W", "_", version or "work")
    return f"_brained_pipeline_plugin_{name}_{suffix}"


def _load_module_file(path: Path, name: str, version: str | None) -> Any:
    """Importe ``plugin.py`` via ``spec_from_file_location``.

    Aucun ``exec`` de dossier : seul le fichier est chargé.
    """
    module_name = _module_name_for(name, version)
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("plugin.py non importable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _accepts_services(target: Any) -> bool:
    """Vrai si le constructeur/fabrique accepte ``services`` en argument.

    Sont considérés comme acceptant : un paramètre nommé ``services``, un
    ``*args``, ou au moins un paramètre positionnel obligatoire (cas usuel
    ``def __init__(self, services):``).
    """
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    parameters = list(signature.parameters.values())
    for parameter in parameters:
        if parameter.kind is parameter.VAR_POSITIONAL:
            return True
        if parameter.name == "services" and parameter.kind in (
            parameter.POSITIONAL_ONLY,
            parameter.POSITIONAL_OR_KEYWORD,
            parameter.KEYWORD_ONLY,
        ):
            return True
    positional = [
        parameter
        for parameter in parameters
        if parameter.kind
        in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    return any(parameter.default is parameter.empty for parameter in positional)


def _instantiate(target: Any, services: PluginServices) -> Any:
    """Instancie une classe ou appelle une fabrique avec ou sans ``services``."""
    return target(services) if _accepts_services(target) else target()


def _config_file(
    root: Path, path: Path, name: str, errors: list[str]
) -> dict[str, Any]:
    """Lit un ``config.toml`` confiné ; ``{}`` + erreur lisible s'il est illisible."""
    try:
        _confined(root, path, "config.toml")
        raw = _toml_loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"plugin « {name} » : {_exc_text(exc)}")
        return {}
    if not isinstance(raw, dict):
        errors.append(f"plugin « {name} » : config.toml doit être une table TOML")
        return {}
    return raw


def _sources_config(
    root: Path,
    name: str,
    plugin_dir: Path,
    errors: list[str],
) -> tuple[dict[str, Any], bool]:
    """Fusionne les ``config.toml`` **de travail** et **du snapshot** actif.

    Règle de sécurité : la configuration de **travail** (``<root>/<name>/config.toml``)
    est toujours prioritaire sur celle du snapshot, clé par clé ; le snapshot ne
    fournit que les clés que le travail ne définit pas. Sans cela, activer un
    snapshot rendait ``enabled = false`` (ou toute surcharge) écrit dans le
    dossier de travail sans effet : le plugin restait chargé.

    Retourne ``(config, enabled)``. Une erreur de lecture ou de syntaxe d'un des
    deux fichiers est ajoutée à ``errors`` (fichier ignoré, message sans
    valeur) : le plugin reste chargeable, conformément au contrat « erreurs non
    bloquantes ».
    """
    base = root / name
    paths: list[Path] = []
    if plugin_dir != base:
        paths.append(plugin_dir / "config.toml")
    paths.append(base / "config.toml")
    raw: dict[str, Any] = {}
    for path in paths:
        if path.is_file():
            # Le second fichier (travail) écrase le premier (snapshot).
            raw.update(_config_file(root, path, name, errors))
    config, config_errors, enabled = _normalize_config(raw)
    errors.extend(f"plugin « {name} » : {message}" for message in config_errors)
    return config, enabled


# ---------------------------------------------------------------------------
# Chargement d'une entrée
# ---------------------------------------------------------------------------


def _load_directory_entry(
    root: Path,
    name: str,
    services: PluginServices,
    errors: list[str],
    include_disabled: bool = False,
    explain_disabled: bool = False,
) -> Any:
    """Charge ``<root>/<name>`` (fichiers de travail ou snapshot actif).

    Un plugin désactivé par ``config.toml`` (``enabled = false``) est ignoré
    silencieusement (comportement de ``load_plugins``), sauf si
    ``explain_disabled`` : la raison est alors ajoutée à ``errors``. Avec
    ``include_disabled`` il est chargé malgré sa configuration (essai d'un
    plugin avant activation).
    """
    if not _NAME_RE.match(name):
        errors.append(f"plugin « {name} » : nom invalide (^[a-z0-9_]+$ attendu)")
        return None
    if name in RESERVED_NAMES:
        errors.append(f"plugin « {name} » : nom réservé")
        return None

    base = root / name
    if not base.is_dir():
        errors.append(f"plugin « {name} » : dossier introuvable sous la racine")
        return None
    if not _within(root, base):
        errors.append(f"plugin « {name} » : chemin hors de la racine des plugins")
        return None

    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        errors.append(f"plugin « {name} » : manifest.json absent")
        return None
    try:
        _confined(root, manifest_path, "manifest.json")
        working_manifest = _read_manifest(manifest_path)
    except ValueError as exc:
        errors.append(f"plugin « {name} » : {_exc_text(exc)}")
        return None

    meta, manifest_errors = _manifest_metadata(working_manifest, name)
    errors.extend(f"plugin « {name} » : {message}" for message in manifest_errors)
    if manifest_errors:
        return None

    active = meta["active_version"]
    plugin_dir = base
    effective_manifest = working_manifest
    snapshot_manifest: dict[str, Any] | None = None
    if active is not None:
        snapshot_dir = base / "versions" / active
        if not snapshot_dir.is_dir():
            errors.append(f"plugin « {name} » : snapshot {active} introuvable")
            return None
        if not _within(root, snapshot_dir):
            errors.append(
                f"plugin « {name} » : snapshot {active} hors de la racine des plugins"
            )
            return None
        plugin_dir = snapshot_dir
        snapshot_manifest_path = snapshot_dir / "manifest.json"
        if snapshot_manifest_path.is_file():
            try:
                _confined(root, snapshot_manifest_path, "manifest.json")
                snapshot_manifest = _read_manifest(snapshot_manifest_path)
            except ValueError as exc:
                errors.append(f"plugin « {name} » : {_exc_text(exc)}")
                return None
            snapshot_meta, snapshot_errors = _manifest_metadata(snapshot_manifest, name)
            errors.extend(
                f"plugin « {name} » ({active}) : {message}"
                for message in snapshot_errors
            )
            if snapshot_errors:
                return None
            # Le manifeste effectif = travail + snapshot (le snapshot l'emporte
            # pour les champs qu'il définit). On le revalide pour que les
            # valeurs par défaut (profiles, local) suivent réellement le
            # snapshot et non un mélange des deux.
            effective_manifest = {**working_manifest, **snapshot_manifest}
            meta, effective_errors = _manifest_metadata(effective_manifest, name)
            errors.extend(
                f"plugin « {name} » ({active}) : {message}"
                for message in effective_errors
            )
            if effective_errors:
                return None
            meta["active_version"] = active

    plugin_path = plugin_dir / "plugin.py"
    if not plugin_path.is_file():
        errors.append(f"plugin « {name} » : plugin.py absent")
        return None
    try:
        _confined(root, plugin_path, "plugin.py")
    except ValueError as exc:
        errors.append(f"plugin « {name} » : {_exc_text(exc)}")
        return None

    config, enabled = _sources_config(root, name, plugin_dir, errors)
    if not enabled:
        logger.info("Plugin de pipeline « %s » désactivé par sa configuration", name)
        if not include_disabled:
            if explain_disabled:
                errors.append(
                    f"plugin « {name} » : désactivé (config.toml : enabled = false)"
                )
            return None

    # ``replace`` conserve **tous** les services (SearXNG partagé, ``fetch_url``
    # et tout champ ajouté plus tard) : seul ``config`` est complété avec la
    # configuration du plugin.
    plugin_services = replace(
        services, config={**dict(services.config or {}), **config}
    )
    try:
        module = _load_module_file(plugin_path, name, active)
    except Exception as exc:
        errors.append(
            f"plugin « {name} » : chargement du module impossible ({_exc_text(exc)})"
        )
        return None

    try:
        factory = getattr(module, "create_plugin", None)
        if callable(factory):
            # Fabrique module-level prioritaire sur l'entry_point (elle peut
            # construire un objet différent selon la configuration).
            plugin = _instantiate(factory, plugin_services)
        else:
            entry_point = meta.get("entry_point", "plugin:Plugin")
            module_part, _, attribute = entry_point.partition(":")
            if module_part.strip() not in ("plugin", "plugin.py"):
                raise ValueError("entry_point doit référencer plugin:<attribut>")
            attribute = attribute.strip()
            if not attribute.isidentifier():
                raise ValueError("entry_point invalide : attribut Python attendu")
            target = getattr(module, attribute, None)
            if target is None:
                raise ValueError(f"attribut « {attribute} » absent de plugin.py")
            plugin = _instantiate(target, plugin_services)
    except Exception as exc:
        errors.append(
            f"plugin « {name} » : instanciation impossible ({_exc_text(exc)})"
        )
        return None

    # Le manifeste et la configuration font foi pour les valeurs qui pilotent
    # le pipeline : on les applique à l'instance avant validation. Un attribut
    # non modifiable est une erreur, jamais un silence.
    assignment_errors: list[str] = []
    if "target" in meta and not _assign(plugin, "target", meta["target"]):
        assignment_errors.append("attribut « target » non modifiable")
    if "uses" in meta and not _assign(plugin, "uses", meta["uses"]):
        assignment_errors.append("attribut « uses » non modifiable")
    if "max_results" in meta and not _assign(
        plugin, "max_results", meta["max_results"]
    ):
        assignment_errors.append("attribut « max_results » non modifiable")
    if "max_results" in config and not _assign(
        plugin, "max_results", config["max_results"]
    ):
        assignment_errors.append("attribut « max_results » non modifiable")
    _ensure_defaults(plugin)
    assignment_errors.extend(
        _apply_public_attributes(plugin, effective_manifest, meta, config)
    )

    plugin_errors = validate_plugin(plugin) + assignment_errors
    if getattr(plugin, "name", None) != name:
        plugin_errors.append(
            f"nom du plugin {getattr(plugin, 'name', None)!r} différent du "
            f"dossier {name!r}"
        )
    if plugin_errors:
        errors.append(f"plugin « {name} » : " + "; ".join(plugin_errors))
        return None
    return plugin


def _ensure_defaults(plugin: Any) -> None:
    """Applique les valeurs par défaut du protocole (``max_results = 10``)."""
    if getattr(plugin, "max_results", None) is None:
        _assign(plugin, "max_results", DEFAULT_PLUGIN_RESULTS)


def _apply_public_attributes(
    plugin: Any,
    manifest: dict[str, Any],
    meta: dict[str, Any],
    config: dict[str, Any],
) -> list[str]:
    """Expose les attributs publics attendus par l'orchestrateur.

    ``profiles``, ``local``, ``weight`` et ``timeout_s`` suivent la précédence
    **config.toml > manifeste > attribut de classe > défaut**. Un attribut de
    classe explicitement défini n'est donc pas écrasé quand ni la configuration
    ni le manifeste ne le mentionnent ; la configuration locale du dossier,
    comme pour ``max_results``, reste la surcharge la plus proche.
    ``plugin_config`` reçoit la
    configuration normalisée (elle peut contenir des valeurs sensibles : ne pas
    la journaliser) et ``manifest`` les métadonnées sûres du manifeste.
    Retourne les erreurs lisibles, sans lever.
    """
    errors: list[str] = []

    def resolve(attribute: str, default: Any) -> Any:
        if attribute in config:
            return config[attribute]
        if attribute in manifest and attribute in meta:
            return meta[attribute]
        value = getattr(plugin, attribute, None)
        return default if value is None else value

    profiles_value = resolve("profiles", list(PIPELINE_PROFILES))
    profiles, profile_error = _normalize_profiles(profiles_value)
    if profile_error:
        errors.append(profile_error)
    elif not _assign(plugin, "profiles", profiles):
        errors.append("attribut « profiles » non modifiable")

    local = resolve("local", DEFAULT_PLUGIN_LOCAL)
    if not isinstance(local, bool):
        errors.append("local doit être un booléen")
    elif not _assign(plugin, "local", local):
        errors.append("attribut « local » non modifiable")

    weight = _number_in_range(resolve("weight", DEFAULT_PLUGIN_WEIGHT), 0, 10)
    if weight is None:
        errors.append("weight doit être un nombre entre 0 et 10")
    elif not _assign(plugin, "weight", weight):
        errors.append("attribut « weight » non modifiable")

    timeout_s = resolve("timeout_s", None)
    if timeout_s is not None:
        number = _number_in_range(timeout_s, 0, None)
        if number is None:
            errors.append("timeout_s doit être un nombre positif")
            timeout_s = None
        else:
            timeout_s = number
        if timeout_s is not None and not _assign(plugin, "timeout_s", timeout_s):
            errors.append("attribut « timeout_s » non modifiable")
    elif not _assign(plugin, "timeout_s", None):
        errors.append("attribut « timeout_s » non modifiable")

    if not _assign(plugin, "plugin_config", dict(config)):
        errors.append("attribut « plugin_config » non modifiable")
    if not _assign(plugin, "manifest", _safe_manifest(manifest, meta)):
        errors.append("attribut « manifest » non modifiable")
    return errors


def _safe_manifest(manifest: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """Sous-ensemble sûr du manifeste, sans valeur par défaut inventée.

    Seuls les champs réellement présents dans le manifeste sont repris (plus
    ``name``) : l'attribut ``manifest`` d'un plugin ne prétend pas qu'un champ
    omis valait le défaut. Aucune valeur de ``config.toml`` n'y figure.
    """
    safe: dict[str, Any] = {}
    if "name" in meta:
        safe["name"] = meta["name"]
    for key in (
        "entry_point",
        "target",
        "uses",
        "max_results",
        "version",
        "active_version",
        "profiles",
        "local",
        "weight",
        "timeout_s",
        "description",
    ):
        if key in manifest and key in meta:
            safe[key] = meta[key]
    return safe


def _assign(plugin: Any, attribute: str, value: Any) -> bool:
    """Affecte un attribut de plugin ; ``False`` si l'instance le refuse."""
    try:
        setattr(plugin, attribute, value)
    except Exception:  # pragma: no cover - instance figée par le plugin
        logger.debug("Plugin de pipeline : attribut %s non modifiable", attribute)
        return False
    return True


# ---------------------------------------------------------------------------
# API publique de chargement
# ---------------------------------------------------------------------------


def _parse_specs(specs: Iterable[str] | str | None) -> list[str]:
    """Liste des entrées à charger (argument ou allowlist effective).

    ``None`` suit :func:`default_plugin_specs` : variable **présente** (même
    vide) = choix explicite ; variable absente = plugins intégrés par défaut.
    """
    if specs is None:
        return default_plugin_specs()
    raw = specs if isinstance(specs, str) else ",".join(str(item) for item in specs)
    return [item.strip() for item in raw.split(",") if item.strip()]


def load_plugins(
    specs: Iterable[str] | str | None = None,
    services: PluginServices | None = None,
    root: str | Path | None = None,
    include_disabled: bool = False,
) -> tuple[list[SearchPlugin], list[str]]:
    """Charge les plugins déclarés explicitement.

    ``specs`` est une liste d'entrées ``nom`` (dossier sous la racine) ou
    ``None`` suit l'allowlist effective (:func:`default_plugin_specs`) :
    variable **présente** (même vide) = choix explicite — vide ne charge
    rien ; variable absente = plugins **intégrés** actifs par défaut. ``root``
    remplace ``BRAINED_PIPELINE_PLUGINS_DIR`` (défaut
    ``<racine de l'appli>/saves/plugins``) ;
    un dossier de même nom sous la racine demandée **éclipse** la version
    intégrée, qui sert de repli sinon ; ``include_disabled`` ajoute la raison
    « désactivé » aux erreurs au lieu d'ignorer silencieusement le plugin.

    Retourne ``(plugins, erreurs)``. **Ne lève jamais** pour un plugin
    défectueux : l'erreur est ajoutée à la liste et les autres plugins sont
    chargés. Les plugins en double (même ``name``) ne sont chargés qu'une fois.

    L'instanciation reçoit un :class:`PluginServices` si le constructeur (ou la
    fabrique ``create_plugin``) accepte un argument, sinon aucun argument.
    """
    entries = _parse_specs(specs)
    if not entries:
        return [], []

    base_services = services if services is not None else PluginServices()
    root_path = plugins_root(root)
    plugins: list[SearchPlugin] = []
    errors: list[str] = []
    seen: set[str] = set()

    for entry in entries:
        try:
            if ":" in entry:
                errors.append(f"{entry} : entrée invalide (nom de dossier attendu)")
                continue
            # la racine demandée prime ; le plugin intégré sert de repli quand
            # le dossier n'y existe pas (surcharge locale par copie éclipsante)
            target_root = (
                root_path
                if (root_path / entry).is_dir()
                or not (BUILTIN_PLUGINS_ROOT / entry).is_dir()
                else BUILTIN_PLUGINS_ROOT
            )
            plugin = _load_directory_entry(
                target_root, entry, base_services, errors, include_disabled
            )
        except Exception as exc:  # dernier filet : aucun plugin ne casse l'appel
            errors.append(f"{entry} : chargement impossible ({_exc_text(exc)})")
            continue
        if plugin is None:
            continue
        name = getattr(plugin, "name", "")
        if name in seen:
            errors.append(f"{entry} : plugin « {name} » déjà chargé")
            continue
        seen.add(name)
        plugins.append(plugin)

    return plugins, errors


def parse_plugin_specs(specs: Iterable[str] | str | None) -> list[str]:
    """Liste normalisée des entrées (alias public de ``_parse_specs``).

    Accepte une chaîne séparée par des virgules, un itérable, ou ``None``
    (lecture de ``BRAINED_PIPELINE_PLUGINS``). Les entrées vides sont écartées,
    l'ordre est conservé. C'est le même découpage que le chargeur : une
    interface qui enregistre une allowlist ne peut pas en inventer un autre.
    """
    return _parse_specs(specs)


def validate_plugin_specs(
    specs: Iterable[str] | str | None,
) -> tuple[list[str], list[str]]:
    """Valide une allowlist ; retourne ``(entrées_valides, erreurs)``.

    Une entrée est valide si c'est un nom de dossier (``^[a-z0-9_]+$``, non
    réservé). Les doublons sont
    écartés en conservant l'ordre. Les erreurs ne contiennent que l'entrée
    fautive, jamais un contenu de fichier.
    """
    valid: list[str] = []
    errors: list[str] = []
    for entry in parse_plugin_specs(specs):
        if not _NAME_RE.match(entry):
            errors.append(f"{entry} : nom invalide (^[a-z0-9_]+$ attendu)")
            continue
        if entry in RESERVED_NAMES:
            errors.append(f"{entry} : nom réservé par le pipeline")
            continue
        valid.append(entry)
    deduplicated: list[str] = []
    for entry in valid:
        if entry not in deduplicated:
            deduplicated.append(entry)
    return deduplicated, errors


def load_plugin(
    name: str,
    root: str | Path | None = None,
    services: PluginServices | None = None,
    include_disabled: bool = False,
) -> tuple[Any, list[str]]:
    """Charge **un** plugin nommé, avec une raison explicite en cas d'échec.

    Retourne ``(plugin, erreurs)`` et ne lève jamais : un plugin absent donne
    ``"non trouvé"``, un plugin déclaré mais désactivé par ``config.toml``
    donne ``"désactivé"`` (et un plugin chargé si ``include_disabled``), un
    contrat invalide donne ses erreurs. ``root`` évite de dépendre de
    ``BRAINED_PIPELINE_PLUGINS_DIR`` ; ``name`` accepte aussi une entrée
    nom de dossier sous la racine. Un dossier de même nom sous la racine
    demandée **éclipse** la version intégrée, qui sert de repli sinon.
    """
    errors: list[str] = []
    entry = str(name or "").strip()
    if not entry:
        return None, ["plugin : nom de dossier vide"]
    if not _NAME_RE.match(entry):
        return None, [f"plugin « {entry} » : nom invalide (^[a-z0-9_]+$ attendu)"]
    base_services = services if services is not None else PluginServices()
    root_path = plugins_root(root)
    try:
        if not (root_path / entry).is_dir():
            if (BUILTIN_PLUGINS_ROOT / entry).is_dir():
                root_path = BUILTIN_PLUGINS_ROOT
            else:
                errors.append(
                    f"plugin « {entry} » : non trouvé sous la racine des plugins"
                )
                return None, errors
        plugin = _load_directory_entry(
            root_path,
            entry,
            base_services,
            errors,
            include_disabled,
            explain_disabled=True,
        )
    except Exception as exc:  # dernier filet : la fonction ne lève jamais
        errors.append(f"{entry} : chargement impossible ({_exc_text(exc)})")
        return None, errors
    if plugin is None and not errors:
        errors.append(f"plugin « {entry} » : non chargé (raison inconnue)")
    return plugin, errors


#: ``MAX_TEST_DATA_CHARS`` reste réexporté depuis ce module pour compatibilité.
#: Plafond du délai d'un essai de plugin (secondes).
MAX_TEST_TIMEOUT_S = 60.0


def _normalize_keyword_sets(value: Any) -> list[list[str]]:
    """Ensembles de mots-clés d'un essai : ``[["a"], "b"]`` accepté, borné."""
    if not value:
        return []
    if isinstance(value, str):
        value = [value]
    sets: list[list[str]] = []
    for item in value:
        if isinstance(item, str):
            sets.append([item])
        else:
            sets.append([str(word) for word in item])
    return sets


def _execute_plugin_once(
    plugin: Any, ctx: PluginContext, timeout_s: float
) -> tuple[Any, str]:
    """Exécute ``plugin.search(ctx)`` hors de la boucle, borné, sans lever.

    Le plugin tourne dans un fil dédié (avec sa propre boucle asyncio). Le
    timeout abandonne l'attente, mais ne termine pas le thread Python sous-jacent;
    le thread est daemonisé et conserve son créneau de concurrence jusqu'à sa fin.
    """
    outcome: dict[str, Any] = {}

    async def _run() -> Any:
        raw = plugin.search(ctx)
        if bool(getattr(plugin, "blocking", False)):
            if inspect.isawaitable(raw):
                return await asyncio.wait_for(raw, timeout=timeout_s)
            return raw
        return await asyncio.wait_for(raw, timeout=timeout_s)

    def _target() -> None:
        try:
            outcome["result"] = asyncio.run(_run())
        except Exception as exc:  # les erreurs du plugin sont rapportées
            outcome["error"] = exc

    # A process-wide semaphore, not a loop-local asyncio semaphore, bounds
    # plugin threads across MCP, direct UI calls and test UI calls.
    if not PLUGIN_CALL_GATE.acquire(timeout=timeout_s):
        return None, "concurrence maximale de plugins atteinte"

    def _guarded_target() -> None:
        try:
            _target()
        finally:
            PLUGIN_CALL_GATE.release()

    worker = threading.Thread(
        target=_guarded_target, name="brained-plugin-run", daemon=True
    )
    try:
        worker.start()
    except Exception:
        PLUGIN_CALL_GATE.release()
        raise
    # Timeout abandons waiting; Python cannot terminate the underlying thread.
    worker.join(timeout_s + 0.5)
    if worker.is_alive():
        return None, f"délai dépassé ({timeout_s:g} s)"
    error = outcome.get("error")
    if error is not None:
        if isinstance(error, asyncio.TimeoutError):
            return None, f"délai dépassé ({timeout_s:g} s)"
        return None, _exc_text(error)
    return outcome.get("result"), ""


def run_plugin_once(
    name: str | None = None,
    root: str | Path | None = None,
    plugin: Any = None,
    brief: str = "",
    keyword_sets: Any = None,
    languages: Any = None,
    services: PluginServices | None = None,
    timeout_s: float | None = 5.0,
    include_disabled: bool = False,
) -> dict[str, Any]:
    """Exécute un plugin actif une fois; refuse les plugins désactivés.

    Le délai abandonne l'attente mais ne termine pas le thread Python sous-jacent.

    ``plugin`` peut être fourni directement (objet chargé) ; sinon ``name`` est
    chargé par :func:`load_plugin` (``include_disabled`` est honoré). Le
    plugin reçoit un :class:`PluginContext` construit avec ``brief``,
    ``keyword_sets`` (liste de listes ; une chaîne seule devient un ensemble)
    et ``languages`` — ``user_id=None``, aucun identifiant d'utilisateur.
    ``services`` : ``fetch_url`` (lecture de page **gardée** par le scraper du
    pipeline, avec ``robots.txt``) est fourni par défaut et
    :func:`brained_search.fetch_service.complete_plugin_services` complète des
    services partiels sans écraser ``searxng``/``config``. Le plugin attend la
    fin de la lecture, dans son délai (``ctx.timeout_s`` ≤ 60 s) ; aucun client
    SearXNG n'est créé pour un essai.

    Retourne ``{"ok", "name", "target", "uses", "duration_ms", "output",
    "errors", "counts"}`` :

    - ``output`` est la sortie **après** :func:`truncate_output` (listes à
      ``max_results``, textes bornés, ``data`` plafonné à 100 000 caractères de
      JSON) ; ``None`` si le plugin n'a rien rendu ;
    - ``errors`` est vide quand tout est conforme (:func:`validate_plugin`,
      :func:`validate_output_for_target`) ; ``ok`` vaut ``errors == []`` ;
    - ``duration_ms`` est la durée mesurée de l'exécution ;
    - aucune exception n'est levée, jamais : chargement, contrat, délai,
      exception du plugin et sortie illisible deviennent des erreurs nommées.
    """
    started = time.monotonic()
    errors: list[str] = []
    warnings: list[str] = []
    result: dict[str, Any] = {
        "ok": False,
        "name": str(name or ""),
        "target": None,
        "uses": None,
        "duration_ms": 0.0,
        "output": None,
        "errors": errors,
        "warnings": warnings,
        "counts": {"hits": 0, "passages": 0, "documents": 0, "data": False},
        "truncated": False,
    }
    try:
        limit = clamp_timeout(timeout_s, DEFAULT_PLUGIN_TIMEOUT_S, MAX_PLUGIN_TIMEOUT_S)

        if plugin is None:
            # L'essai fournit le service ``fetch_url`` même hors orchestrateur :
            # un plugin « page / modèle d'URL » est donc testable depuis
            # l'interface. Les services fournis sont complétés, pas remplacés
            # (``searxng``/``config`` de l'appelant sont conservés).
            from ..fetch_service import complete_plugin_services

            plugin, load_errors = load_plugin(
                name or "",
                root=root,
                services=complete_plugin_services(services),
                include_disabled=include_disabled,
            )
            if plugin is None:
                # Échec de chargement : les raisons ("non trouvé", "désactivé")
                # sont les erreurs de l'essai.
                errors.extend(load_errors)
                if not load_errors:
                    errors.append(f"plugin « {name or ''} » : non chargé")
                return result
            # Avertissements de configuration : le plugin tourne quand même, ils
            # ne font donc pas échouer l'essai.
            warnings.extend(load_errors)

        result["name"] = str(getattr(plugin, "name", "") or name or "")
        result["target"] = getattr(plugin, "target", None)
        result["uses"] = getattr(plugin, "uses", None)
        contract_errors = validate_plugin(plugin)
        if contract_errors:
            errors.extend(contract_errors)
            return result

        ctx = PluginContext(
            brief=str(brief or ""),
            keyword_sets=_normalize_keyword_sets(keyword_sets),
            languages=[str(code) for code in (languages or [])],
            user_id=None,
            timeout_s=limit,
            search_id="test_plugin",
        )
        raw, run_error = _execute_plugin_once(plugin, ctx, limit)
        if run_error:
            errors.append(f"exécution : {run_error}")
            return result

        if isinstance(raw, PluginOutput):
            output = raw
        elif isinstance(raw, dict):
            try:
                output = PluginOutput.model_validate(raw)
            except Exception as exc:
                errors.append(f"sortie invalide : {_exc_text(exc)}")
                return result
        else:
            errors.append(
                "sortie invalide : PluginOutput attendu " f"({type(raw).__name__} reçu)"
            )
            return result

        raw_counts = {
            "hits": len(output.hits),
            "passages": len(output.passages),
            "documents": len(output.documents),
            "data": output.data is not None,
        }
        max_results = getattr(plugin, "max_results", DEFAULT_PLUGIN_RESULTS)
        if isinstance(max_results, bool) or not isinstance(max_results, int):
            max_results = DEFAULT_PLUGIN_RESULTS
        bounded = truncate_output(output, max_results)
        target_errors = validate_output_for_target(bounded, str(result["target"]))
        errors.extend(target_errors)
        data = bounded.data
        if data is not None:
            try:
                serialized = json.dumps(data, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                errors.append("sortie output : data non sérialisable en JSON")
                data = None
            else:
                if len(serialized) > MAX_TEST_DATA_CHARS:
                    errors.append(
                        "sortie output : data dépasse "
                        f"{MAX_TEST_DATA_CHARS} caractères de JSON"
                    )
                    data = None
        payload = {
            "hits": [hit.model_dump(mode="json") for hit in bounded.hits],
            "passages": [item.model_dump(mode="json") for item in bounded.passages],
            "documents": [item.model_dump(mode="json") for item in bounded.documents],
            "data": data,
        }
        try:
            json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError):
            errors.append("sortie invalide : contenu non sérialisable en JSON")
            return result
        result["output"] = payload
        result["counts"] = raw_counts
        kept = {
            "hits": len(bounded.hits),
            "passages": len(bounded.passages),
            "documents": len(bounded.documents),
        }
        result["truncated"] = any(raw_counts[key] != kept[key] for key in kept)
        return result
    except Exception as exc:  # dernier filet : aucune exception ne sort
        errors.append(f"essai impossible ({_exc_text(exc)})")
        return result
    finally:
        result["duration_ms"] = round((time.monotonic() - started) * 1000.0, 1)
        result["ok"] = not errors


def test_plugin(
    name: str | None = None,
    root: str | Path | None = None,
    plugin: Any = None,
    brief: str = "",
    keyword_sets: Any = None,
    languages: Any = None,
    services: PluginServices | None = None,
    timeout_s: float | None = 5.0,
    include_disabled: bool = True,
    isolate: bool | None = None,
    allow_network: bool = False,
) -> dict[str, Any]:
    """Essai d'un plugin, **désactivé compris**, dans un bac à sable par défaut.

    ``isolate=None`` (défaut) exécute l'essai dans un sous-processus vidé de
    son environnement (:func:`sandbox.run_isolated`) dès que le plugin est
    désigné par son nom et sans services injectés — c'est le cas d'un essai
    depuis l'interface ou depuis l'agent, où le code du plugin est du code
    fraîchement écrit. Un objet ``plugin`` déjà chargé ou des ``services``
    fournis par l'appelant gardent le chemin en processus (le pipeline, qui a
    un orchestrateur à passer) ; ``isolate=False`` force ce chemin.

    ``allow_network`` ouvre le réseau **pour ce test seulement** dans le bac à
    sable (accord humain ponctuel) quand le manifeste ne le déclare pas ;
    il n'a d'effet que sur le chemin isolé.

    Les deux chemins rendent le **même rapport** ; celui du bac à sable porte en
    plus un bloc ``sandbox`` (réseau coupé, déclaré ou autorisé ponctuellement,
    processus tué ou non).
    """
    if isolate is None:
        isolate = plugin is None and services is None
    if isolate and plugin is None:
        from .sandbox import run_isolated

        return run_isolated(
            name or "",
            root=root,
            brief=brief,
            keyword_sets=keyword_sets,
            languages=languages,
            timeout_s=timeout_s,
            include_disabled=include_disabled,
            allow_network=bool(allow_network),
        )
    report = run_plugin_once(
        name=name,
        root=root,
        plugin=plugin,
        brief=brief,
        keyword_sets=keyword_sets,
        languages=languages,
        services=services,
        timeout_s=timeout_s,
        include_disabled=include_disabled,
    )
    if isinstance(report, dict):
        report.setdefault(
            "sandbox",
            {
                "isolated": False,
                "reason": (
                    "plugin fourni en mémoire"
                    if plugin is not None
                    else "services injectés par l'appelant"
                ),
            },
        )
    return report
