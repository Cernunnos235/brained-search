"""Accès unique de l'UI aux plugins de pipeline (pont direct et typé).

L'interface Gradio ne connaît que ce module : les fonctions de **gestion**
(activer, configurer, lire/écrire les fichiers, tester, versionner, importer,
exporter) vivent dans ``brained_search.search_plugins``, et les réglages
persistés (allowlist, racine, état du tableau de bord) dans
``ktem.brained_search_bridge``.

Ce module est un **pont**, pas un résolveur : les fonctions du socle sont
importées ici, une fois, sous leur nom public. Un décalage de version se voit
donc au démarrage — un message explicite dit quelle fonction manque — au lieu
de produire une cascade de formes d'appel décidées à l'exécution.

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

Les signatures exposées par **ce module** ; le pont adapte celles du socle
**une fois**, explicitement, à l'import :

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
absorbés ici, une fois (écriture du ZIP sous ``saves/plugins/``, lecture du
fichier uploadé, essai d'un plugin désactivé avec ``include_disabled=True``).

Le pont ne **charge aucun code de plugin** : le rendu de la page se contente
des métadonnées de ``describe_plugins``.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import parse_qsl, urlsplit

from ktem import saves


class PluginApiUnavailable(RuntimeError):
    """API de gestion des plugins incomplète (le socle ne fournit pas tout).

    Levée **à l'import de ce module** : un décalage de version se voit au
    démarrage, avec le nom de la fonction manquante, plutôt que par une suite
    de replis décidés à l'exécution.
    """

    def __init__(self, name: str, detail: str = ""):
        message = (
            f"L'API de gestion des plugins `{name}` est indisponible : "
            "l'onglet Plugins ne peut pas être construit."
        )
        if detail:
            message = f"{message} {detail}"
        super().__init__(message)
        self.name = name


try:
    from brained_search.search_plugins import (
        DEFAULT_PLUGINS_DIR,
        PIPELINE_PROFILES,
        RESERVED_NAMES,
        TARGETS,
        USES,
    )
    from brained_search.search_plugins import activate_version as _activate_version
    from brained_search.search_plugins import create_plugin as _create_plugin
    from brained_search.search_plugins import create_snapshot as _create_snapshot
    from brained_search.search_plugins import create_url_plugin as _create_url_plugin
    from brained_search.search_plugins import describe_plugins as _describe_plugins
    from brained_search.search_plugins import (
        export_plugin_archive as _export_plugin_archive,
    )
    from brained_search.search_plugins import (
        import_plugin_archive as _import_plugin_archive,
    )
    from brained_search.search_plugins import parse_plugin_specs
    from brained_search.search_plugins import plugins_root as _plugins_root
    from brained_search.search_plugins import read_plugin_file as _read_plugin_file
    from brained_search.search_plugins import run_direct_plugin as _run_direct_plugin
    from brained_search.search_plugins import set_plugin_config as _set_plugin_config
    from brained_search.search_plugins import set_plugin_enabled as _set_plugin_enabled
    from brained_search.search_plugins import test_plugin as _test_plugin
    from brained_search.search_plugins import (
        url_plugin_definition as _url_plugin_definition,
    )
    from brained_search.search_plugins import write_plugin_file as _write_plugin_file
    from ktem.brained_search_bridge import (
        apply_plugin_settings as _apply_plugin_settings,
    )
    from ktem.brained_search_bridge import (
        plugin_dashboard_state as _plugin_dashboard_state,
    )
    from ktem.brained_search_bridge import (
        set_pipeline_plugin_allowlist as _set_pipeline_plugin_allowlist,
    )
    from ktem.brained_search_bridge import (
        set_pipeline_plugins_root as _set_pipeline_plugins_root,
    )
except ImportError as exc:  # pragma: no cover - dépend des versions installées
    raise PluginApiUnavailable(
        getattr(exc, "name", "") or "socle",
        detail=(
            "Le pont importe l'API publique de `brained_search.search_plugins` "
            "et les réglages de `ktem.brained_search_bridge` ; réinstallez les "
            "deux paquets du dépôt (`libs/brained_search`, `libs/ktem`) au lieu "
            f"de mélanger des versions. Détail : {type(exc).__name__}: {exc}"
        ),
    ) from exc

#: Fichiers éditables dans l'onglet (le dernier est créé s'il manque).
PLUGIN_FILES = ("plugin.py", "manifest.json", "config.toml", "README.md")

#: Taille maximale d'un rendu de sortie de test dans l'UI (caractères).
MAX_OUTPUT_CHARS = 4000


# ---------------------------------------------------------------------------
# Racine, allowlist, état du tableau de bord
# ---------------------------------------------------------------------------
def plugins_root(root: str | Path | None = None) -> Path:
    """Racine résolue (argument, sinon ``BRAINED_PIPELINE_PLUGINS_DIR``)."""
    return _plugins_root(root)


def describe_plugins(root: str | Path | None = None) -> list[dict[str, Any]]:
    """Métadonnées des plugins d'une racine, **sans charger leur code**."""
    return _describe_plugins(root)


def _allowlist() -> list[str]:
    """Allowlist effective (``BRAINED_PIPELINE_PLUGINS``).

    Même découpage que le chargeur (:func:`parse_plugin_specs`) : l'interface
    ne peut pas inventer une liste différente de celle qui est appliquée.
    """
    return parse_plugin_specs(None)


def _dashboard_state(state: Any, root: str | Path | None) -> dict[str, Any]:
    """État de tableau de bord avec les clés garanties pour l'UI.

    Le pont du socle rend déjà cette forme ; ce passage à zéro comble les
    champs facultatifs (racine non résolue, listes absentes) pour que la page
    n'ait jamais à tester un ``None``. Les autres clés du pont (``sources``,
    ``persisted``, ``preview``…) sont conservées telles quelles : l'export JSON
    de l'état les reprend.
    """
    state = state if isinstance(state, dict) else {}
    result = dict(state)
    root_path = plugins_root(state.get("root") or root)
    exists = state.get("root_exists", state.get("exists"))
    allowlist = [str(item) for item in state.get("allowlist") or []]
    result.update(
        {
            "root": str(root_path),
            "exists": bool(root_path.is_dir() if exists is None else exists),
            "allowlist": allowlist,
            "allowlist_valid": [
                str(item) for item in state.get("allowlist_valid") or allowlist
            ],
            "invalid": list(state.get("invalid") or []),
            "plugins": [
                dict(entry)
                for entry in state.get("plugins") or []
                if isinstance(entry, dict)
            ],
            "errors": [str(item) for item in state.get("errors") or []],
            "mcp": str(state.get("mcp") or ""),
        }
    )
    return result


def plugin_dashboard_state(root: str | Path | None = None) -> dict[str, Any]:
    """État affichable : racine, allowlist effective et description des plugins.

    Racine, allowlist et persistance viennent du pont applicatif
    (:func:`ktem.brained_search_bridge.plugin_dashboard_state`), qui lit
    ``pipeline_plugins.json`` — le même fichier que le serveur MCP autonome.
    Aucun code de plugin n'est importé.
    """
    return _dashboard_state(_plugin_dashboard_state(root), root)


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
        return _dashboard_state(
            {
                "root": root_text,
                "root_exists": False,
                "allowlist": _allowlist(),
                "plugins": [],
                "errors": [f"{type(exc).__name__}: {exc}"],
            },
            root,
        )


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
        "<p><small>Aucun contenu distant n'est intégré ; l'archive se "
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
# Ponts de gestion (signatures adaptées une fois, pas devinées à l'appel)
# ---------------------------------------------------------------------------
def set_plugin_enabled(root: str | Path, name: str, enabled: bool):
    """Bascule ``enabled`` dans ``config.toml`` (état décrit en retour)."""
    return _set_plugin_enabled(root, name, bool(enabled))


def set_plugin_config(root: str | Path, name: str, values: dict[str, Any]):
    """Écrit les surcharges de ``config.toml`` sans rien perdre."""
    return _set_plugin_config(root, name, values)


def read_plugin_file(root: str | Path, name: str, filename: str) -> str:
    """Lit un fichier de travail autorisé (``PLUGIN_FILES``)."""
    return _read_plugin_file(root, name, filename)


def write_plugin_file(root: str | Path, name: str, filename: str, content: str):
    """Écrit un fichier de travail autorisé (``PLUGIN_FILES``)."""
    return _write_plugin_file(root, name, filename, content)


def test_plugin(
    root: str | Path,
    name: str,
    brief: str,
    keyword_sets: Iterable[Iterable[str]],
    languages: Iterable[str],
    services: Any = None,
):
    """Exécute le plugin une fois, **désactivé compris**, sans l'activer.

    Seul écart avec le chemin de production : ``include_disabled=True``, pour
    qu'un plugin créé (donc désactivé) reste testable depuis l'interface.
    """
    return _test_plugin(
        name=name,
        root=root,
        brief=brief,
        keyword_sets=[list(item) for item in keyword_sets],
        languages=[str(code) for code in languages],
        services=services,
        include_disabled=True,
    )


def create_snapshot(root: str | Path, name: str) -> Path:
    """Fige les fichiers de travail dans ``versions/vNNNN``."""
    return _create_snapshot(root, name)


def activate_version(root: str | Path, name: str, version: Optional[str] = None):
    """Active un snapshot, ou revient aux fichiers de travail (``None``)."""
    return _activate_version(root, name, version)


def create_plugin(root: str | Path, name: str, target: str, uses: str):
    """Crée le squelette d'un plugin, **désactivé**."""
    return _create_plugin(root, name, target, uses)


def export_plugin_archive(root: str | Path, name: str) -> Path:
    """Écrit l'archive ZIP dans ``saves/plugins/<name>.zip`` et la retourne.

    Le socle rend les **octets** de l'archive (aucune écriture sur disque) :
    Gradio a besoin d'un chemin à télécharger, d'où ce seul point d'écriture.
    """
    from ktem import saves

    payload = _export_plugin_archive(root, name)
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
    """Importe une archive ZIP **locale** (chemin uploadé), bornée par le socle.

    Le socle lit des **octets** ; l'interface, elle, reçoit un chemin du
    fichier téléversé : la lecture est faite ici, une fois.
    """
    data = Path(str(archive)).read_bytes()
    return _import_plugin_archive(root, data, replace=bool(overwrite))


def apply_plugin_settings(payload: dict[str, Any]):
    """Applique un formulaire de réglages (allowlist, racine, activations…)."""
    return _apply_plugin_settings(payload)


def set_pipeline_plugin_allowlist(names):
    """Allowlist persistée (pont ktem) : ``{"plugins", "path", "message"}``."""
    return _set_pipeline_plugin_allowlist(names)


def set_pipeline_plugins_root(path):
    """Racine persistée (pont ktem) : ``{"root", "path", "message"}``."""
    return _set_pipeline_plugins_root(path)


def reserved_plugin_names() -> set[str]:
    """Noms refusés par le socle (cibles, réservés des fournisseurs)."""
    return {str(item).lower() for item in RESERVED_NAMES}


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

    Le serveur autonome (autre processus) n'est pas concerné par ce
    redémarrage : il lit le même ``pipeline_plugins.json``, mais seulement à
    son démarrage. Sans ``settings_state`` (page construite hors application),
    on ne tente rien et on le dit. Le message du socle est traduit ici pour que
    la zone Plugins reste entièrement française.
    """
    if getattr(app, "settings_state", None) is None:
        return (
            "Redémarrage du serveur MCP hébergé indisponible ici : redémarrez "
            "l'application pour que `tools/list` reflète les outils des "
            "plugins. Le serveur MCP autonome (autre processus) n'est pas "
            "redémarré ici : relancez-le."
        )
    try:
        from ktem.mcp.server import restart_mcp_server

        raw = str(restart_mcp_server(app))
    except Exception as exc:  # noqa: BLE001
        return (
            f"Redémarrage du serveur MCP hébergé impossible ({exc}) : "
            "redémarrez l'application pour que `tools/list` reflète les outils "
            "des plugins. Le serveur MCP autonome (autre processus) n'est pas "
            "redémarré ici : relancez-le."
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
    Aucun appel réseau n'est fait à la création.
    """
    return _create_url_plugin(root, name, url, title)


def run_direct_plugin(
    root: str | Path,
    name: str,
    query: str,
    services: Any = None,
):
    """Exécute un plugin pour une requête directe (hors recherche unifiée).

    Appelle :func:`brained_search.search_plugins.run_direct_plugin`, le même
    chemin que l'outil MCP ``plugin_<nom>`` (mêmes bornes, même allowlist, même
    rapport JSON) avec les services du pipeline (``searxng`` partagé,
    ``fetch_url`` gardé). Aucun mélange avec la réponse : l'appelant affiche le
    résultat dans son propre bloc.

    Le plugin doit être installé, ``enabled`` et dans l'allowlist : hors de ces
    conditions le socle rend ``{"ok": false, "errors": [...]}``, il ne lève pas.
    """
    return _run_direct_plugin(root, name, query, services=services)


# ---------------------------------------------------------------------------
# Brouillons de plugin : ``saves/plugins/<nom>.json``
# ---------------------------------------------------------------------------
#: Sous-dossier de ``saves/`` qui porte les brouillons.
DRAFTS_KIND = "plugins"

#: Champs publics d'un plugin installé, seuls comparables sans charger son code.
_INSTALLED_FIELDS = (
    "name",
    "entry_point",
    "target",
    "uses",
    "max_results",
    "profiles",
    "local",
    "enabled",
    "description",
    "active_version",
)


def plugin_draft_definition(
    root: str | Path | None,
    name: str,
    url: str,
    title: str = "",
) -> dict[str, Any]:
    """Définition complète d'un brouillon, **sans rien installer**.

    C'est exactement ce que :func:`create_url_plugin` écrirait — URL validée,
    ``mode``, ``title``, ``manifest`` et ``config`` normalisés — plus
    l'avertissement de sécurité de l'URL. Un nom vide est dérivé du host et du
    chemin, comme dans le formulaire « Créer un plugin depuis une URL ».
    """
    label = str(name or "").strip()
    if not label:
        existing = [
            str(plugin.get("name"))
            for plugin in safe_dashboard_state(root).get("plugins") or []
            if plugin.get("name")
        ]
        label = derive_url_plugin_name(url, existing, reserved_plugin_names())
    definition = _url_plugin_definition(label, url, str(title or ""))
    definition["security_warning"] = url_security_warning(url)
    return definition


def save_plugin_draft(name, definition, overwrite: bool = False) -> Path:
    """Enregistre un brouillon dans ``saves/plugins/``, sans l'installer.

    Le brouillon est une **donnée** : aucun dossier de plugin n'est créé,
    aucune allowlist n'est touchée et aucun code n'est exécuté. Un brouillon
    existant n'est remplacé qu'avec ``overwrite=True``.
    """
    if not isinstance(definition, dict):
        raise ValueError("La définition d'un brouillon doit être un objet JSON.")
    draft = dict(definition)
    label = str(name or draft.get("name") or "").strip()
    if not label:
        raise ValueError("Nom du brouillon vide : indiquez un nom.")
    draft["name"] = label
    url = str(draft.get("url") or "").strip()
    return saves.save_item(
        DRAFTS_KIND,
        label,
        draft,
        metadata={"url": url, "summary": url or label},
        overwrite=overwrite,
    )


def list_plugin_drafts() -> list[dict[str, Any]]:
    """Brouillons enregistrés, les plus récents d'abord (nom, date, résumé)."""
    return saves.list_items(DRAFTS_KIND)


def load_plugin_draft(name) -> dict[str, Any]:
    """Enveloppe d'un brouillon : ``payload`` = la définition enregistrée."""
    return saves.load_item(DRAFTS_KIND, name)


def delete_plugin_draft(name) -> Path:
    """Supprime un brouillon (jamais le plugin installé du même nom)."""
    return saves.delete_item(DRAFTS_KIND, name)


def _installed_definition(root: str | Path | None, name: str) -> dict[str, Any]:
    """Champs publics d'un plugin installé, pour une comparaison en lecture seule.

    Les valeurs de ``config.toml`` ne sortent pas du socle : la comparaison
    porte donc sur le manifeste, pas sur les réglages locaux du plugin.
    """
    state = safe_dashboard_state(root)
    plugin = find_plugin(state, name)
    if plugin is None:
        raise ValueError(f"Aucun brouillon ni plugin installé nommé `{name}`.")
    return {field: plugin.get(field) for field in _INSTALLED_FIELDS}


def compare_plugin_drafts(
    name_a,
    name_b,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Écarts entre deux brouillons, ou entre un brouillon et un plugin installé.

    ``name_b`` est d'abord cherché parmi les brouillons ; à défaut, parmi les
    plugins installés (lecture seule). La comparaison avec un plugin installé
    porte sur son manifeste : ses réglages ne sont jamais exposés.
    """
    draft_a = load_plugin_draft(name_a)
    payload_a = draft_a.get("payload") or {}
    source_b = "draft"
    try:
        draft_b = load_plugin_draft(name_b)
    except saves.SaveError:
        installed = _installed_definition(root, name_b)
        payload_a = payload_a.get("manifest") or {}
        payload_b = installed
        source_b = "installed"
        label_b = str(installed.get("name") or name_b)
    else:
        payload_b = draft_b.get("payload") or {}
        label_b = str(draft_b.get("name") or name_b)
    diff = saves.diff_payloads(payload_a, payload_b)
    return {
        "a": str(draft_a.get("name") or name_a),
        "b": label_b,
        "source_b": source_b,
        **diff,
    }


__all__ = [
    "DRAFTS_KIND",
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
    "compare_plugin_drafts",
    "create_url_plugin",
    "delete_plugin_draft",
    "derive_url_plugin_name",
    "create_snapshot",
    "describe_plugins",
    "download_page_url",
    "export_plugin_archive",
    "export_state",
    "find_plugin",
    "format_key_values",
    "import_plugin_archive",
    "list_plugin_drafts",
    "load_plugin_draft",
    "page_link_html",
    "parse_csv",
    "plugin_services",
    "parse_key_values",
    "plugin_dashboard_state",
    "plugin_draft_definition",
    "plugin_names",
    "plugins_root",
    "reserved_plugin_names",
    "read_plugin_file",
    "run_direct_plugin",
    "safe_dashboard_state",
    "save_download_page_url",
    "save_plugin_draft",
    "set_pipeline_plugin_allowlist",
    "set_pipeline_plugins_root",
    "set_plugin_config",
    "set_plugin_enabled",
    "table_rows",
    "test_plugin",
    "url_security_warning",
    "write_plugin_file",
]
