"""Outils MCP **dynamiques** : un outil par plugin de pipeline actif.

Un plugin de pipeline de cible ``output`` rend un *résultat* (``data``), pas une
contribution à la synthèse : dans l'onglet « Unified search » il alimente
``SearchResult.plugin_results``. Ce module expose ces mêmes plugins comme
outils MCP, sans nouvelle cible et sans changer le contrat des autres plugins.

Règles (sécurité et cohérence avec le reste du socle) :

- **Le listing ne charge aucun code** : ``tools/list`` est dérivé de
  ``describe_plugins`` (manifestes, ``enabled``, ``target``) et de l'allowlist
  ``BRAINED_PIPELINE_PLUGINS``. Un plugin n'est listé que s'il est **installé,
  activé et autorisé** (``target == "output"``).
- **L'appel charge le code** : importer ``plugin.py`` est un acte explicite de
  confiance (activation + allowlist). Le module n'est importé qu'au moment de
  l'appel de l'outil, jamais au listing.
- Nom stable : ``plugin_<name>`` ; collision avec un outil fixe
  (``ALL_TOOLS``/``TOOL_ALIASES``, passés par l'appelant) ou entre deux plugins
  ⇒ le plugin n'est pas exposé et la raison est journalisée.
- Aucun outil de gestion n'est exposé : ni ``test_plugin``, ni l'import, ni la
  racine, ni la configuration. Un outil de plugin ne rend que sa sortie
  (bornée par ``truncate_output``), sa cible, ses erreurs et sa durée.
- Bornes dures : délai par appel (``MAX_PLUGIN_TOOL_TIMEOUT_S``, 30 s) et
  concurrence (``MAX_CONCURRENT_PLUGIN_TOOL_CALLS``), sortie ``data`` plafonnée
  à 100 000 caractères de JSON (règle du runtime).
- **Aucune recherche Web n'est lancée** : l'outil exécute le plugin une fois.
  Un plugin peut lui-même lire une page, mais uniquement par
  ``services.fetch_url`` (scraper gardé du pipeline).
- Le chargement se fait à la **construction** du serveur MCP : ajouter un
  plugin, l'activer ou changer l'allowlist demande de reconstruire le serveur
  (restart de l'endpoint hébergé, relance du serveur autonome).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import weakref
from typing import Any, Iterable, Optional

from .fetch_service import complete_plugin_services
from .search_plugins import (
    describe_plugins,
    load_plugin,
    parse_plugin_specs,
    test_plugin,
    validate_plugin_specs,
)

logger = logging.getLogger(__name__)

#: Préfixe des outils MCP des plugins (nom stable ``plugin_<name>``).
PLUGIN_TOOL_PREFIX = "plugin_"
#: Délai maximal d'un appel d'outil de plugin (secondes), quel que soit le
#: délai déclaré par le plugin (celui du runtime est plafonné à 60 s).
MAX_PLUGIN_TOOL_TIMEOUT_S = 30.0
#: Délai utilisé quand le plugin n'en déclare aucun (comme le runtime).
DEFAULT_PLUGIN_TOOL_TIMEOUT_S = 10.0
#: Nombre d'appels d'outils de plugin simultanés (borne dure de concurrence).
MAX_CONCURRENT_PLUGIN_TOOL_CALLS = 2
#: Longueur maximale de la description d'un outil.
MAX_TOOL_DESCRIPTION_CHARS = 300

_PLUGIN_NAME_RE = re.compile(r"^[a-z0-9_]+$")

#: Schéma d'entrée, commun à tous les outils ``plugin_<name>`` (documentaire :
#: FastMCP le dérive aussi de la signature de la fonction enregistrée).
PLUGIN_TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Brief sent to the plugin (required).",
        },
        "keyword_sets": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string"}},
            "description": (
                "Optional keyword sets; defaults to [[query]] when omitted."
            ),
        },
        "lang": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Optional BCP 47 language codes (default: none).",
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}

#: Sémaphores de concurrence, un par boucle d'événements (les boucles sont des
#: clés faibles : rien ne survit à un redémarrage du serveur).
_GATES: "weakref.WeakKeyDictionary[Any, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _gate() -> asyncio.Semaphore:
    """Sémaphore de concurrence de la boucle courante (créé à la demande)."""
    loop = asyncio.get_running_loop()
    semaphore = _GATES.get(loop)
    if semaphore is None:
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_PLUGIN_TOOL_CALLS)
        _GATES[loop] = semaphore
    return semaphore


def plugin_tool_name(name: str) -> str:
    """Nom d'outil MCP stable d'un plugin (``plugin_<name>``)."""
    return f"{PLUGIN_TOOL_PREFIX}{str(name)}"


def plugin_name_from_tool(tool: str) -> Optional[str]:
    """Nom du plugin d'un outil ``plugin_<name>``, ou ``None``."""
    text = str(tool or "")
    if not text.startswith(PLUGIN_TOOL_PREFIX):
        return None
    name = text[len(PLUGIN_TOOL_PREFIX) :]
    return name if _PLUGIN_NAME_RE.match(name) else None


def is_plugin_tool_name(tool: str) -> bool:
    """Vrai si ``tool`` est un nom d'outil de plugin bien formé."""
    return plugin_name_from_tool(tool) is not None


def allowed_plugin_names(specs: Any = None) -> list[str]:
    """Entrées valides de l'allowlist (environnement si ``specs`` est ``None``)."""
    valid, _errors = validate_plugin_specs(parse_plugin_specs(specs))
    return valid


def _tool_description(entry: dict) -> str:
    """Description de l'outil : manifeste, sinon phrase générique explicite."""
    declared = entry.get("description")
    if isinstance(declared, str) and declared.strip():
        text = " ".join(declared.split())
    else:
        name = entry.get("name", "")
        text = (
            f"Direct output of the pipeline plugin « {name} »: runs it once "
            "with the query and returns its JSON output. It is not part of a "
            "search answer and no Web search is started."
        )
    return text[:MAX_TOOL_DESCRIPTION_CHARS]


def list_plugin_tools(
    specs: Any = None,
    root: Any = None,
    reserved: Iterable[str] = (),
) -> tuple[list[dict[str, Any]], list[str]]:
    """Outils MCP dynamiques disponibles, dérivés des **manifestes** seulement.

    ``specs`` remplace l'allowlist (``None`` = ``BRAINED_PIPELINE_PLUGINS``) ;
    ``root`` remplace ``BRAINED_PIPELINE_PLUGINS_DIR`` ; ``reserved`` liste les
    noms d'outils fixes à ne jamais masquer. Aucun ``plugin.py`` n'est importé :
    ``describe_plugins`` ne lit que les manifestes et les configurations.

    Retourne ``(specs, erreurs)`` ; chaque spec porte ``plugin``, ``tool``,
    ``description``, ``target``, ``timeout_s`` et ``effective_path``. Une erreur
    est un message court (nom réservé, collision, entrée ignorée), jamais une
    valeur de configuration.
    """
    reserved_names = {str(item) for item in reserved}
    errors: list[str] = []
    try:
        names = parse_plugin_specs(specs)
        valid, invalid_errors = validate_plugin_specs(names)
        errors.extend(f"allowlist : {message}" for message in invalid_errors)
        described = describe_plugins(root)
    except Exception as exc:  # pragma: no cover - dépend du disque
        return [], [f"plugins illisibles ({type(exc).__name__})"]

    by_name = {entry.get("name"): entry for entry in described}
    specs_out: list[dict[str, Any]] = []
    seen_tools: set[str] = set()
    for name in valid:
        entry = by_name.get(name)
        if entry is None:
            # Entrée ``module:Classe`` : pas de dossier, donc pas d'outil (un
            # plugin ``output`` exposé par MCP doit être un dossier versionné).
            continue
        if entry.get("target") != "output":
            continue  # seuls les plugins de sortie directe deviennent des outils
        if not entry.get("enabled"):
            continue  # désactivé : ni listé, ni appelable
        if entry.get("errors"):
            errors.append(
                f"{name} : entrée ignorée ({'; '.join(entry['errors'])[:160]})"
            )
            continue
        if not entry.get("has_plugin_py"):
            errors.append(f"{name} : plugin.py absent, outil non exposé")
            continue
        tool = plugin_tool_name(name)
        if tool in reserved_names:
            errors.append(
                f"{name} : nom d'outil {tool} en collision avec un outil fixe"
            )
            continue
        if tool in seen_tools:  # pragma: no cover - noms de dossier uniques
            errors.append(f"{name} : nom d'outil {tool} déjà exposé")
            continue
        seen_tools.add(tool)
        declared = entry.get("timeout_s")
        try:
            timeout = float(declared) if declared is not None else DEFAULT_PLUGIN_TOOL_TIMEOUT_S
        except (TypeError, ValueError):  # pragma: no cover - manifeste validé
            timeout = DEFAULT_PLUGIN_TOOL_TIMEOUT_S
        if not timeout > 0:
            timeout = DEFAULT_PLUGIN_TOOL_TIMEOUT_S
        specs_out.append(
            {
                "plugin": name,
                "tool": tool,
                "description": _tool_description(entry),
                "target": "output",
                "timeout_s": min(timeout, MAX_PLUGIN_TOOL_TIMEOUT_S),
                "effective_path": entry.get("effective_path"),
                "input_schema": dict(PLUGIN_TOOL_INPUT_SCHEMA),
            }
        )
    return specs_out, errors


def _error_result(
    name: str, errors: list[str], started: float
) -> dict[str, Any]:
    """Compte rendu d'échec, sérialisable et de forme stable."""
    return {
        "ok": False,
        "plugin": str(name or ""),
        "target": "output",
        "output": None,
        "errors": list(errors)[:10],
        "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
    }


def call_plugin_tool(
    plugin_name: str,
    query: str,
    keyword_sets: Any = None,
    lang: Any = None,
    root: Any = None,
    services: Any = None,
    timeout_s: Any = None,
) -> dict[str, Any]:
    """Exécute **une fois** un plugin ``output`` et rend un compte rendu JSON.

    Le plugin est chargé à l'appel (donc son code n'est importé qu'ici), avec
    ses services (SearXNG partagé, ``fetch_url``) et sa configuration. Il
    reçoit ``PluginContext(brief=query, keyword_sets=keyword_sets ou
    [[query]], languages=lang ou [])`` ; ``user_id`` reste ``None``.

    Le plugin doit être **dans l'allowlist** (``BRAINED_PIPELINE_PLUGINS``) :
    un plugin retiré de l'allowlist après la construction du serveur n'est plus
    exécutable, même si son outil est encore enregistré.

    Le résultat suit exactement le runtime : ``validate_plugin``,
    ``truncate_output``, ``validate_output_for_target``, ``data`` plafonné à
    100 000 caractères de JSON, délai propre au plugin. Aucune exception ne
    sort : un plugin en erreur, absent, désactivé ou d'une autre cible donne
    ``{"ok": false, "errors": [...]}``. Le retour ne contient **ni
    configuration ni secret** : seulement la sortie du plugin.
    """
    started = time.monotonic()
    name = str(plugin_name or "").strip()
    if not _PLUGIN_NAME_RE.match(name):
        return _error_result(name, ["nom de plugin invalide"], started)
    # Défense en profondeur : l'outil n'est enregistré que pour un plugin
    # autorisé, mais l'allowlist peut changer entre la construction du serveur
    # et l'appel. Un plugin retiré de l'allowlist n'est donc plus exécutable.
    try:
        allowed = set(allowed_plugin_names())
    except Exception:  # pragma: no cover - lecture d'environnement
        allowed = set()
    if name not in allowed:
        return _error_result(
            name,
            [f"plugin « {name} » : hors de l'allowlist des plugins de pipeline"],
            started,
        )
    # Les services sont complétés (``fetch_url`` par défaut) sans écraser
    # ceux de l'appelant : un plugin « page / URL » reste exécutable.
    services = complete_plugin_services(services)
    try:
        plugin, load_errors = load_plugin(
            name, root=root, services=services, include_disabled=False
        )
    except Exception as exc:  # pragma: no cover - load_plugin ne lève pas
        return _error_result(name, [f"chargement impossible ({type(exc).__name__})"], started)
    if plugin is None:
        return _error_result(
            name, load_errors or [f"plugin « {name} » : non chargé"], started
        )
    target = str(getattr(plugin, "target", ""))
    if target != "output":
        return _error_result(
            name,
            [f"plugin « {name} » : cible {target!r}, seul « output » est exposé"],
            started,
        )
    sets = keyword_sets if keyword_sets else [[str(query or "")]]
    try:
        report = test_plugin(
            plugin=plugin,
            brief=str(query or ""),
            keyword_sets=sets,
            languages=list(lang or []),
            timeout_s=timeout_s,
        )
    except Exception as exc:  # pragma: no cover - test_plugin ne lève pas
        return _error_result(name, [f"exécution impossible ({type(exc).__name__})"], started)
    errors = list(report.get("errors") or [])
    result = {
        "ok": not errors,
        "plugin": name,
        "target": "output",
        "output": report.get("output"),
        "errors": errors[:10],
        "duration_ms": report.get("duration_ms", round((time.monotonic() - started) * 1000.0, 1)),
    }
    warnings = report.get("warnings")
    if warnings:
        result["warnings"] = list(warnings)[:5]
    return result


async def call_plugin_tool_async(
    plugin_name: str,
    query: str,
    keyword_sets: Any = None,
    lang: Any = None,
    root: Any = None,
    services: Any = None,
    timeout_s: Any = None,
) -> dict[str, Any]:
    """Version asynchrone bornée de :func:`call_plugin_tool`.

    Applique la **borne dure** du socle : au plus
    ``MAX_CONCURRENT_PLUGIN_TOOL_CALLS`` appels simultanés et un délai total
    ``min(plugin, MAX_PLUGIN_TOOL_TIMEOUT_S) + marge`` ; un dépassement rend
    ``{"ok": false, "errors": [...]}`` au lieu de faire tomber le serveur MCP.
    """
    started = time.monotonic()
    try:
        budget = float(timeout_s) if timeout_s is not None else DEFAULT_PLUGIN_TOOL_TIMEOUT_S
    except (TypeError, ValueError):
        budget = DEFAULT_PLUGIN_TOOL_TIMEOUT_S
    if not budget > 0:
        budget = DEFAULT_PLUGIN_TOOL_TIMEOUT_S
    budget = min(budget, MAX_PLUGIN_TOOL_TIMEOUT_S)
    async with _gate():
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    call_plugin_tool,
                    plugin_name,
                    query,
                    keyword_sets=keyword_sets,
                    lang=lang,
                    root=root,
                    services=services,
                    timeout_s=budget,
                ),
                timeout=budget + 2.0,
            )
        except asyncio.TimeoutError:
            return _error_result(
                plugin_name, [f"délai dépassé ({budget:g} s)"], started
            )
        except Exception as exc:  # pragma: no cover - filet ultime
            return _error_result(
                plugin_name, [f"appel impossible ({type(exc).__name__})"], started
            )

def run_direct_plugin(
    root: Any = None,
    name: str = "",
    query: str = "",
    keyword_sets: Any = None,
    languages: Any = None,
    services: Any = None,
    timeout_s: Any = None,
) -> dict[str, Any]:
    """Appel **direct** d'un plugin ``output`` actif : alias public de l'outil MCP.

    C'est la fonction que l'interface utilise (bouton « exécuter ») et que
    ``create_server`` enregistre sous le nom d'outil ``plugin_<name>`` : même
    résultat, même contrat. Le plugin doit être installé, ``enabled`` et dans
    l'allowlist ``BRAINED_PIPELINE_PLUGINS``.

    Concrètement, appeler un plugin ``output`` actif signifie : exécution
    **une fois** avec ``PluginContext(brief=query, keyword_sets=… ou
    [[query]], languages=… ou [])`` ; si le plugin lit une page, il le fait par
    ``services.fetch_url`` (scraper gardé, ``robots.txt``, anti-SSRF, plafond
    d'octets, repli Jina configuré) et **attend la fin**, dans la limite de
    ``timeout_s`` (≤ 60 s pour le plugin, ≤ 30 s pour l'outil MCP). Aucune
    recherche Web n'est lancée, et le retour ne contient ni configuration ni
    secret : ``{"ok", "plugin", "target", "output", "errors", "duration_ms"}``.

    ``languages`` est l'alias de ``lang`` (nom du champ côté MCP).
    """
    return call_plugin_tool(
        name,
        query,
        keyword_sets=keyword_sets,
        lang=languages,
        root=root,
        services=services,
        timeout_s=timeout_s,
    )
