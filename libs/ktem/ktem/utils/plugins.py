"""Accès unique de l'UI aux plugins de pipeline (couche d'import défensive).

L'interface Gradio ne connaît que ce module : les fonctions de **gestion**
(activer, configurer, lire/écrire les fichiers, tester, versionner, importer,
exporter) vivent dans ``brained_search.search_plugins`` et sont construites par
le worker du socle. Chaque nom est résolu **à l'appel** : une API qui arrive
après le démarrage de l'application est donc utilisée sans redémarrage, et une
API encore absente produit un message explicite dans l'onglet au lieu de
casser la construction de la page.

Noms convenus :

=======================  =================================================
``describe_plugins``     métadonnées sûres d'une racine (aucun code chargé)
``plugin_dashboard_state`` racine résolue + allowlist effective + plugins
``set_plugin_enabled``   écrire ``enabled`` dans ``config.toml``
``set_plugin_config``    écrire les surcharges (max_results, timeout_s…)
``read_plugin_file``     lire un fichier de travail (texte)
``write_plugin_file``    écrire un fichier de travail (texte)
``test_plugin``          exécuter le plugin une fois, **sans l'activer**
``create_snapshot``      figer les fichiers de travail dans ``versions/vNNNN``
``activate_version``     charger un snapshot, ou les fichiers de travail
``create_plugin``        créer le squelette d'un plugin
``export_plugin_archive``  écrire une archive ZIP
``import_plugin_archive``  importer une archive ZIP
``apply_plugin_settings``  rendre les réglages de l'onglet effectifs (socle)
=======================  =================================================

Les signatures exposées par **ce module** (les wrappers adaptent celles du
socle, qui peuvent changer) ::

    set_plugin_enabled(root, name, enabled)
    set_plugin_config(root, name, values)
    read_plugin_file(root, name, filename)
    write_plugin_file(root, name, filename, content)
    test_plugin(root, name, brief, keyword_sets, languages)
    activate_version(root, name, version)   # version None = fichiers de travail
    create_plugin(root, name, target, uses)
    export_plugin_archive(root, name)        # -> chemin d'un ZIP téléchargeable
    import_plugin_archive(root, archive, overwrite=False)
    apply_plugin_settings(payload)

Le socle rend ``test_plugin`` en ``name=``/``root=``, les **octets** de
l'archive à l'export et lit les octets à l'import : ces trois écarts sont
absorbés ici (écriture du ZIP sous ``saves/plugins/``, lecture du fichier
uploadé, essai d'un plugin désactivé avec ``include_disabled=True``).

Les replis de ce module ne **chargent aucun code de plugin** : le rendu de la
page se contente des métadonnées de ``describe_plugins``.
"""

from __future__ import annotations

import html
import importlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import parse_qsl, urlsplit

from brained_search.config import _env_str
from brained_search.search_plugins import (
    DEFAULT_PLUGINS_DIR,
    PIPELINE_PROFILES,
    TARGETS,
    USES,
)
from brained_search.search_plugins import (
    create_snapshot as _create_snapshot,
)
from brained_search.search_plugins import (
    describe_plugins as _describe_plugins,
)
from brained_search.search_plugins import (
    plugins_root as _plugins_root,
)

try:  # constante publique du chargeur, avec repli si le module évolue
    from brained_search.search_plugins.loader import PLUGINS_ENV
except Exception:  # pragma: no cover - dépend du socle
    PLUGINS_ENV = "BRAINED_PIPELINE_PLUGINS"

#: Modules où le socle peut exposer la gestion ; le premier trouvé gagne.
_API_MODULES = (
    "brained_search.search_plugins",
    "brained_search.search_plugins.management",
    "brained_search.search_plugins.dashboard",
    "brained_search.search_plugins.storage",
    "brained_search.plugin_management",
    "brained_search.plugin_tools",
    # les réglages d'application (allowlist ordonnée, racine, effet immédiat
    # sur les orchestrateurs et le MCP hébergé) vivent dans le pont ktem
    "ktem.brained_search_bridge",
)

#: Fichiers éditables dans l'onglet (le dernier est créé s'il manque).
PLUGIN_FILES = ("plugin.py", "manifest.json", "config.toml", "README.md")

#: Taille maximale d'un rendu de sortie de test dans l'UI (caractères).
MAX_OUTPUT_CHARS = 4000


class PluginApiUnavailable(RuntimeError):
    """API de gestion absente (le socle n'a pas encore livré cette fonction)."""

    def __init__(self, name: str):
        super().__init__(
            f"L'API de gestion des plugins `{name}` n'est pas encore "
            "disponible. L'interface reste utilisable ; les fichiers du plugin "
            "peuvent toujours être modifiés à la main."
        )
        self.name = name


logger = logging.getLogger(__name__)


def _find(name: str):
    """Fonction ``name`` dans le premier module du socle qui la fournit."""
    for module_name in _API_MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            logger.warning(
                "Impossible de charger le module de plugins %s",
                module_name,
                exc_info=True,
            )
            continue
        candidate = getattr(module, name, None)
        if callable(candidate):
            return candidate
    return None


def _require(name: str):
    function = _find(name)
    if function is None:
        raise PluginApiUnavailable(name)
    return function


# ---------------------------------------------------------------------------
# Racine, allowlist, état du tableau de bord
# ---------------------------------------------------------------------------
def plugins_root(root: str | Path | None = None) -> Path:
    """Racine résolue (argument, sinon ``BRAINED_PIPELINE_PLUGINS_DIR``)."""
    function = _find("plugins_root")
    return function(root) if function is not None else _plugins_root(root)


def describe_plugins(root: str | Path | None = None) -> list[dict[str, Any]]:
    """Métadonnées des plugins d'une racine, **sans charger leur code**."""
    function = _find("describe_plugins")
    return function(root) if function is not None else _describe_plugins(root)


def _allowlist() -> list[str]:
    """Allowlist effective : celle du socle, sinon ``BRAINED_PIPELINE_PLUGINS``."""
    raw = (
        os.getenv(PLUGINS_ENV)
        or os.getenv("BRAINDED_PIPELINE_PLUGINS")
        or _env_str("PIPELINE_PLUGINS", "")
    )
    return [item.strip() for item in raw.split(",") if item.strip()]


def _normalize_state(state: Any, root: str | Path | None) -> dict[str, Any]:
    """Ramène un état de tableau de bord à la forme attendue par l'UI."""
    if isinstance(state, list):
        state = {"plugins": state}
    if not isinstance(state, dict):
        state = {}
    root_path = plugins_root(state.get("root") or root)
    allowlist = state.get("allowlist")
    if not isinstance(allowlist, (list, tuple)):
        allowlist = _allowlist()
    allowlist = [str(item) for item in allowlist]
    valid = list(state.get("allowlist_valid") or [])
    if not valid:
        valid = list(allowlist)
    valid_names = {str(item) for item in valid}
    plugins = []
    for plugin in state.get("plugins") or []:
        if not isinstance(plugin, dict):
            continue
        entry = dict(plugin)
        # le pont renvoie déjà ``allowed`` ; le repli le calcule pour que la
        # colonne « dans la liste » reste juste sans API de tableau de bord
        entry.setdefault("allowed", str(entry.get("name")) in valid_names)
        plugins.append(entry)
    errors = state.get("errors") or []
    if not isinstance(errors, (list, tuple)):
        errors = [str(errors)]
    exists = state.get("exists", state.get("root_exists"))
    return {
        "root": str(root_path),
        "exists": bool(root_path.is_dir() if exists is None else exists),
        "allowlist": allowlist,
        "plugins": plugins,
        "errors": [str(item) for item in errors],
        "mcp": str(state.get("mcp") or ""),
        "allowlist_valid": [str(item) for item in valid],
        "invalid": list(state.get("invalid") or []),
    }


def plugin_dashboard_state(root: str | Path | None = None) -> dict[str, Any]:
    """État affichable : racine, allowlist effective et description des plugins.

    Repli (API du socle absente) : ``describe_plugins`` + allowlist de
    l'environnement. Aucun plugin n'est importé.
    """
    import inspect

    function = _find("plugin_dashboard_state")
    if function is not None:
        parameters = inspect.signature(function).parameters
        state = function(root) if parameters else function()
        return _normalize_state(state, root)
    root_path = plugins_root(root)
    return _normalize_state(
        {
            "root": str(root_path),
            "exists": root_path.is_dir(),
            "allowlist": _allowlist(),
            "plugins": describe_plugins(root_path),
            "errors": [],
        },
        root,
    )


def safe_dashboard_state(root: str | Path | None = None) -> dict[str, Any]:
    """Comme :func:`plugin_dashboard_state`, mais ne lève jamais.

    La page doit se construire même si l'API du socle est encore incomplète :
    l'erreur est alors affichée dans l'onglet.
    """
    try:
        return plugin_dashboard_state(root)
    except Exception as exc:  # noqa: BLE001 - l'UI doit rester constructible
        try:
            root_text = str(plugins_root(root))
        except Exception:
            root_text = str(root or DEFAULT_PLUGINS_DIR)
        return {
            "root": root_text,
            "exists": False,
            "allowlist": _allowlist(),
            "plugins": [],
            "errors": [f"{type(exc).__name__}: {exc}"],
        }


def export_state(root: str | Path | None = None) -> dict[str, Any]:
    """Instantané JSON de l'état (pour ``add_export_control``)."""
    return safe_dashboard_state(root)


# ---------------------------------------------------------------------------
# Tableau et formatage
# ---------------------------------------------------------------------------
def table_rows(state: dict[str, Any]) -> list[list[Any]]:
    """Lignes du tableau : installé, dans la liste, actif, puis métadonnées.

    « actif » exige les deux conditions réellement appliquées par le
    chargeur : ``enabled = true`` **et** présence dans l'allowlist.
    """
    rows: list[list[Any]] = []
    for plugin in state.get("plugins") or []:
        versions = plugin.get("versions") or []
        active = plugin.get("active_version") or "fichiers de travail"
        errors = plugin.get("errors") or []
        installed = "oui" if plugin.get("name") else "non"
        in_list = "oui" if plugin.get("allowed") else "non"
        active_plugin = bool(plugin.get("enabled")) and bool(plugin.get("allowed"))
        source = str(plugin.get("source") or "")
        source_label = (
            "version active" if source == "version" else "fichiers de travail"
        )
        effective = plugin.get("effective_path") or plugin.get("path") or "—"
        rows.append(
            [
                str(plugin.get("name", "")),
                installed,
                in_list,
                "oui" if active_plugin else "non",
                str(plugin.get("target") or "—"),
                str(plugin.get("uses") or "—"),
                ", ".join(plugin.get("profiles") or PIPELINE_PROFILES),
                source_label,
                str(effective),
                str(active),
                ", ".join(str(item) for item in versions) or "—",
                " | ".join(str(item) for item in errors) or "—",
            ]
        )
    return rows


TABLE_HEADERS = [
    "nom",
    "installé",
    "dans la liste",
    "actif",
    "cible",
    "usages",
    "profils",
    "source",
    "chemin effectif",
    "version active",
    "versions",
    "erreurs",
]


def plugin_names(state: dict[str, Any]) -> list[str]:
    return [str(plugin.get("name")) for plugin in state.get("plugins") or []]


def find_plugin(state: dict[str, Any], name: str) -> Optional[dict[str, Any]]:
    for plugin in state.get("plugins") or []:
        if plugin.get("name") == name:
            return plugin
    return None


def bounded_text(value: Any, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Rend une sortie lisible et bornée (jamais tout un résultat en clair)."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
        except (TypeError, ValueError):
            text = repr(value)
    if len(text) > limit:
        text = text[:limit] + f"\n… [tronqué, {len(text)} caractères]"
    return text


def parse_csv(raw: Any) -> list[str]:
    """Découpe sur les virgules (liste d'éléments non vides)."""
    if isinstance(raw, (list, tuple)):
        items = [str(item).strip() for item in raw]
    else:
        items = str(raw or "").split(",")
    return [item.strip() for item in items if item and item.strip()]


def parse_key_values(raw: Any) -> tuple[dict[str, str], list[str]]:
    """Lit des lignes ``clé = valeur`` (les clés libres d'un plugin).

    Retourne ``(valeurs, erreurs)``. Une ligne vide est ignorée ; une ligne
    sans ``=`` ou avec une clé vide produit une erreur lisible, sans jamais
    recopier la valeur (elle peut être un secret).
    """
    values: dict[str, str] = {}
    errors: list[str] = []
    for lineno, line in enumerate(str(raw or "").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        key, separator, value = stripped.partition("=")
        key = key.strip()
        if not separator or not key:
            errors.append(f"ligne {lineno} : « clé = valeur » attendu")
            continue
        values[key] = value.strip()
    return values, errors


def format_key_values(values: dict[str, Any]) -> str:
    """Rend un dictionnaire en lignes ``clé = valeur`` (ordre stable)."""
    return "\n".join(f"{key} = {value}" for key, value in sorted(values.items()))


def _safe_http_url(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        parts = urlsplit(text)
    except ValueError:
        return ""
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return ""
    return text


def page_link_html(raw: Any) -> str:
    """Lien cliquable vers la page de téléchargement, ou message d'erreur.

    Aucun contenu distant n'est intégré (pas d'iframe, pas de requête) : la
    page est ouverte par le navigateur, dans un nouvel onglet.
    """
    url = _safe_http_url(raw)
    if not url:
        return (
            "<p>Saisissez d'abord une adresse absolue "
            "<code>http(s)://</code> ; rien n'est récupéré par l'application.</p>"
        )
    escaped = html.escape(url, quote=True)
    return (
        '<p><a href="'
        + escaped
        + '" target="_blank" rel="noopener noreferrer">Ouvrir la page de '
        + "téléchargement : "
        + html.escape(url)
        + "</a></p>"
        '<p><small>Aucun contenu distant n\'est intégré ; l\'archive se '
        "télécharge dans le navigateur puis s'importe avec "
        "« Importer une archive de plugin ».</small></p>"
    )


# ---------------------------------------------------------------------------
# Page de téléchargement : URL persistée dans les sauvegardes
# ---------------------------------------------------------------------------
_DOWNLOAD_PAGE_FILE = "plugins_page.json"


def download_page_path() -> Path:
    from ktem import saves

    return saves.saves_dir() / _DOWNLOAD_PAGE_FILE


def download_page_url() -> str:
    """URL configurée de la page de téléchargement (chaîne vide par défaut)."""
    from ktem import saves

    path = download_page_path()
    if not path.is_file():
        return ""
    try:
        data = saves.read_save(str(path))
    except ValueError:
        return ""
    if isinstance(data, dict):
        return _safe_http_url(data.get("url"))
    return ""


def save_download_page_url(raw: Any) -> Path:
    """Persiste l'URL de la page dans ``saves/plugins_page.json``.

    Le champ est **facultatif** : une chaîne vide efface l'adresse. Seules les
    URL http(s) absolues sont acceptées (une adresse ``javascript:`` ne doit
    jamais devenir un lien cliquable).
    """
    from ktem import saves

    text = str(raw or "").strip()
    if text and not _safe_http_url(text):
        raise ValueError("une adresse absolue http(s):// est attendue")
    return saves.save_part(
        _DOWNLOAD_PAGE_FILE,
        "Page de téléchargement des plugins",
        {"url": text},
    )


# ---------------------------------------------------------------------------
# Wrappers de gestion (résolus à l'appel : testables et remplaçables)
# ---------------------------------------------------------------------------
def set_plugin_enabled(root: str | Path, name: str, enabled: bool):
    return _require("set_plugin_enabled")(root, name, bool(enabled))


def set_plugin_config(root: str | Path, name: str, values: dict[str, Any]):
    return _require("set_plugin_config")(root, name, values)


def read_plugin_file(root: str | Path, name: str, filename: str) -> str:
    return _require("read_plugin_file")(root, name, filename)


def write_plugin_file(
    root: str | Path, name: str, filename: str, content: str
):
    return _require("write_plugin_file")(root, name, filename, content)


def test_plugin(
    root: str | Path,
    name: str,
    brief: str,
    keyword_sets: Iterable[Iterable[str]],
    languages: Iterable[str],
    services: Any = None,
):
    """Exécute le plugin une fois, **désactivé compris**, sans l'activer."""
    import inspect

    function = _require("test_plugin")
    sets = [list(item) for item in keyword_sets]
    codes = list(languages)
    parameters = inspect.signature(function).parameters
    if "name" in parameters and "root" in parameters:
        keywords = {
            "name": name,
            "root": root,
            "brief": brief,
            "keyword_sets": sets,
            "languages": codes,
            "include_disabled": True,
        }
        if services is not None and "services" in parameters:
            keywords["services"] = services
        return function(**keywords)
    return function(root, name, brief, sets, codes)


def create_snapshot(root: str | Path, name: str) -> Path:
    function = _find("create_snapshot")
    return function(root, name) if function is not None else _create_snapshot(root, name)


def activate_version(root: str | Path, name: str, version: Optional[str] = None):
    return _require("activate_version")(root, name, version)


def create_plugin(root: str | Path, name: str, target: str, uses: str):
    return _require("create_plugin")(root, name, target, uses)


def export_plugin_archive(root: str | Path, name: str) -> Path:
    """Écrit l'archive ZIP dans ``saves/plugins/<name>.zip`` et la retourne.

    Le socle rend les **octets** de l'archive (aucune écriture sur disque) :
    Gradio a besoin d'un chemin à télécharger, d'où ce seul point d'écriture.
    """
    from ktem import saves

    payload = _require("export_plugin_archive")(root, name)
    if isinstance(payload, (bytes, bytearray)):
        directory = saves.saves_dir() / "plugins"
        directory.mkdir(parents=True, exist_ok=True)
        # le nom vient de la liste des plugins, mais on ne construit jamais un
        # chemin à partir d'un nom non nettoyé
        target = directory / (Path(str(name)).name + ".zip")
        target.write_bytes(bytes(payload))
        return target
    return Path(payload)


def import_plugin_archive(
    root: str | Path, archive: str | Path, overwrite: bool = False
):
    """Importe une archive ZIP **locale** (chemin uploadé), bornée par le socle."""
    import inspect
    from pathlib import Path as _Path

    function = _require("import_plugin_archive")
    data = _Path(str(archive)).read_bytes()
    parameters = inspect.signature(function).parameters
    if "data" in parameters:
        if "replace" in parameters:
            return function(root, data, replace=bool(overwrite))
        return function(root, data)
    return function(root, archive, bool(overwrite))


def apply_plugin_settings(payload: dict[str, Any]):
    return _require("apply_plugin_settings")(payload)


def set_pipeline_plugin_allowlist(names):
    """Allowlist persistée (pont ktem) : ``{"plugins", "path", "message"}``."""
    return _require("set_pipeline_plugin_allowlist")(names)


def set_pipeline_plugins_root(path):
    """Racine persistée (pont ktem) : ``{"root", "path", "message"}``."""
    return _require("set_pipeline_plugins_root")(path)


def reserved_plugin_names() -> set[str]:
    """Noms refusés par le socle (cibles, réservés des fournisseurs)."""
    try:
        from brained_search.search_plugins.contract import RESERVED_NAMES

        return {str(item).lower() for item in RESERVED_NAMES}
    except Exception:
        return {"output", "llm1", "llm2", "scraper"}


def derive_url_plugin_name(
    url: str,
    existing: Iterable[str] = (),
    reserved: Optional[Iterable[str]] = None,
) -> str:
    """Dérive un nom ``^[a-z0-9_]+$`` du host/chemin, avec suffixe si collision.

    Le préfixe est ``page_`` pour une page fixe et ``search_`` quand l'URL
    contient ``{query}``. Les noms réservés du socle sont évités. Ne lève pas :
    une URL illisible donne ``page_url``/``search_url``.
    """
    text = str(url or "")
    prefix = "search_" if "{query}" in text else "page_"
    try:
        parts = urlsplit(text)
        host = (parts.hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        raw = f"{host}_{parts.path.strip('/')}"
    except Exception:
        raw = ""
    slug = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)[:40].strip("_") or "url"
    base = (prefix + slug)[:64].rstrip("_")
    forbidden = {
        str(item).lower()
        for item in (reserved if reserved is not None else reserved_plugin_names())
    }
    if base in forbidden:
        base = (base + "_url")[:64].rstrip("_")
    taken = {str(item) for item in existing}
    candidate = base
    suffix = 2
    while candidate in taken or candidate in forbidden:
        ending = f"_{suffix}"
        candidate = (base[: 64 - len(ending)] + ending).rstrip("_")
        suffix += 1
    return candidate


#: Paramètres d'URL qui ressemblent à un secret : avertissement seulement.
_TOKEN_QUERY_RE = re.compile(
    r"(^|_)(token|secret|password|passwd|api_?key|auth|authorization|"
    r"signature|sig|jwt|session|cookie|bearer|key)($|_)",
    re.IGNORECASE,
)


def url_security_warning(url: str) -> str:
    """Avertit (sans bloquer) sur userinfo et paramètres ressemblant à un jeton.

    Les paramètres de recherche légitimes (``q``, ``query``, ``search``,
    ``s``, ``page``…) ne déclenchent rien : seuls les noms de paramètres
    associés à une authentification ou à une clé sont signalés.
    """
    text = str(url or "")
    try:
        parts = urlsplit(text)
    except Exception:
        return ""
    warnings: list[str] = []
    if parts.username or parts.password:
        warnings.append(
            "l'URL contient des identifiants (`user:pass@`) : ils seraient "
            "enregistrés en clair dans `config.toml` et le socle refuse ces URL"
        )
    risky: list[str] = []
    try:
        for key, _value in parse_qsl(parts.query, keep_blank_values=True):
            if _TOKEN_QUERY_RE.search(str(key)):
                risky.append(str(key))
    except Exception:
        risky = []
    if risky:
        shown = ", ".join(sorted(set(risky))[:5])
        warnings.append(
            f"des paramètres ressemblent à un jeton ({shown}) : préférez une "
            "clé côté serveur, car l'URL est stockée en clair dans `config.toml`"
        )
    return "; ".join(warnings)


def restart_hosted_mcp(app) -> str:
    """Redémarre l'endpoint MCP hébergé et rend un statut **en français**.

    Le serveur autonome (autre processus) n'est pas concerné. Sans
    ``settings_state`` (page construite hors application), on ne tente rien et
    on le dit. Le message du socle est traduit ici pour que la zone Plugins
    reste entièrement française.
    """
    if getattr(app, "settings_state", None) is None:
        return (
            "Redémarrage du serveur MCP hébergé indisponible ici : redémarrez "
            "l'application pour que `tools/list` reflète les outils des "
            "plugins. Le serveur MCP autonome (autre processus) n'est pas "
            "modifié."
        )
    try:
        from ktem.mcp.server import restart_mcp_server

        raw = str(restart_mcp_server(app))
    except Exception as exc:  # noqa: BLE001
        return (
            f"Redémarrage du serveur MCP hébergé impossible ({exc}) : "
            "redémarrez l'application pour que `tools/list` reflète les outils "
            "des plugins. Le serveur MCP autonome (autre processus) n'est pas "
            "modifié."
        )
    lowered = raw.lower()
    if "restarted" in lowered:
        return (
            "Serveur MCP hébergé redémarré : `tools/list` reflète les outils "
            "exposés."
        )
    if "disabled" in lowered:
        return (
            "Sélection enregistrée ; endpoint MCP hébergé désactivé "
            "(`BRAINED_MCP_TOKEN` absent) : appliqué au prochain démarrage."
        )
    if "could not restart" in lowered:
        return "Endpoint MCP hébergé non redémarré (voir les logs)."
    return raw


def plugin_services(app) -> Any:
    """Services du pipeline (dont ``fetch_url``) pour tester/appeler un plugin.

    Retourne ``None`` si l'orchestrateur n'est pas disponible (page construite
    hors application) : l'appelant le signale au lieu d'inventer un réseau.
    """
    try:
        from brained_search.plugin_runtime import build_plugin_services

        from ktem.brained_search_bridge import get_orchestrator

        state = getattr(app, "user_id", None)
        user_id = getattr(state, "value", None) if state is not None else None
        return build_plugin_services(get_orchestrator(app, user_id))
    except Exception:
        return None


def create_url_plugin(
    root: str | Path,
    name: str,
    url: str,
    title: str = "",
):
    """Crée un plugin depuis une URL (page fixe ou modèle ``{query}``).

    Le plugin créé est **désactivé** : l'activer reste un geste explicite.
    L'API du socle peut ne pas encore exister ; l'appelant affiche alors le
    message de :class:`PluginApiUnavailable`.
    """
    import inspect

    function = _require("create_url_plugin")
    parameters = inspect.signature(function).parameters
    if "title" in parameters:
        try:
            return function(root=root, name=name, url=url, title=title)
        except TypeError:
            return function(root, name, url, title)
    try:
        return function(root=root, name=name, url=url)
    except TypeError:
        return function(root, name, url)


def run_direct_plugin(
    root: str | Path,
    name: str,
    query: str,
    services: Any = None,
):
    """Exécute un plugin pour une requête directe (hors recherche unifiée).

    API socle attendue : ``run_direct_plugin(root, name, query)`` (ou
    ``run_direct_plugin(name, root=…, query=…)``). Tant qu'elle n'existe pas,
    repli sur ``call_plugin_tool(name, query, root=…)``, l'outil MCP équivalent
    (même exécution bornée, même allowlist, même rapport JSON). Aucun mélange
    avec la réponse : l'appelant affiche le résultat dans son propre bloc.
    """
    import inspect

    function = _find("run_direct_plugin")
    if function is None:
        # Repli sur l'outil MCP équivalent du socle : même exécution bornée,
        # même allowlist, même rapport JSON ; il n'exige que ``output``.
        function = _find("call_plugin_tool")
        if function is None:
            raise PluginApiUnavailable("run_direct_plugin")
        keywords = {"root": root}
        if services is not None:
            keywords["services"] = services
        return function(name, query, **keywords)
    parameters = inspect.signature(function).parameters
    if "query" in parameters and "name" in parameters:
        keywords = {"name": name, "query": query}
        if "root" in parameters:
            keywords["root"] = root
        if services is not None and "services" in parameters:
            keywords["services"] = services
        try:
            return function(**keywords)
        except TypeError:
            pass
    return function(root, name, query)


__all__ = [
    "MAX_OUTPUT_CHARS",
    "PLUGIN_FILES",
    "PluginApiUnavailable",
    "TABLE_HEADERS",
    "TARGETS",
    "USES",
    "activate_version",
    "apply_plugin_settings",
    "bounded_text",
    "create_plugin",
    "create_url_plugin",
    "derive_url_plugin_name",
    "create_snapshot",
    "describe_plugins",
    "download_page_url",
    "export_plugin_archive",
    "export_state",
    "find_plugin",
    "format_key_values",
    "import_plugin_archive",
    "page_link_html",
    "parse_csv",
    "plugin_services",
    "parse_key_values",
    "plugin_dashboard_state",
    "plugin_names",
    "plugins_root",
    "reserved_plugin_names",
    "read_plugin_file",
    "run_direct_plugin",
    "safe_dashboard_state",
    "save_download_page_url",
    "set_pipeline_plugin_allowlist",
    "set_pipeline_plugins_root",
    "set_plugin_config",
    "set_plugin_enabled",
    "table_rows",
    "test_plugin",
    "url_security_warning",
    "write_plugin_file",
]