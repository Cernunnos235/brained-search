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
``create_plugin``        créer le squelette d'un plugin (gabarit par cible)
``validate_plugin_folder`` valider sans exécuter (manifeste, syntaxe, entry point)
``plugin_template``      montrer un gabarit sans rien créer
``record_plugin_test``   enregistrer un verdict de test (empreinte SHA-256)
``plugin_test_state``    ``never``/``tested``/``failed``/``stale`` pour un plugin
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
    create_plugin(root, name, target, uses, template="echo")
    validate_plugin_folder(root, name)
    plugin_template(target, uses="both", template="echo", name="mon_plugin")
    plugin_test_state(root, name) / plugin_test_record(name, root)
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

import hashlib
import html
import json
import re
import secrets
import time
from datetime import datetime, timezone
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
        TEMPLATE_TARGETS,
        TEMPLATES,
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
    from brained_search.search_plugins import (
        render_plugin_template as _render_plugin_template,
    )
    from brained_search.search_plugins import run_direct_plugin as _run_direct_plugin
    from brained_search.search_plugins import set_plugin_config as _set_plugin_config
    from brained_search.search_plugins import set_plugin_enabled as _set_plugin_enabled
    from brained_search.search_plugins import test_plugin as _test_plugin
    from brained_search.search_plugins import (
        url_plugin_definition as _url_plugin_definition,
    )
    from brained_search.search_plugins import (
        validate_plugin_folder as _validate_plugin_folder,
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

#: Fichiers qui composent l'empreinte d'une version testée : ceux que le
#: chargeur lit réellement (le ``README.md`` n'influe pas sur l'exécution).
FINGERPRINT_FILES = ("plugin.py", "manifest.json", "config.toml")
#: Trace des tests, sous ``saves/`` : une entrée par plugin.
TESTS_FILE_NAME = "plugin_tests.json"

#: Autorisations de test délivrées par l'interface, sous ``saves/``.
#:
#: Un test importe et exécute le code du plugin : l'accord ne peut pas être un
#: booléen que le modèle écrit lui-même (`confirmed: true` ne prouve rien).
#: L'interface **délivre** un jeton à usage unique, lié à la racine, au nom, à
#: l'empreinte des fichiers et aux paramètres exacts du test ; le modèle ne
#: peut que le présenter, jamais le fabriquer.
AUTHORIZATION_FILE_NAME = "plugin_test_authorizations.json"
#: Durée de vie d'une autorisation (secondes) : courte par construction.
AUTHORIZATION_TTL_S = 900
#: Nombre d'autorisations conservées (les plus anciennes sont oubliées).
AUTHORIZATION_MAX_ENTRIES = 20
#: États de test affichés par l'interface et l'assistant.
TEST_STATE_LABELS = {
    "never": "jamais testé",
    "tested": "testé",
    "failed": "test en échec",
    "stale": "modifié depuis le test",
}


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
                _with_test_state(entry, root_path)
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
                _test_cell(plugin),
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
    "dernier test",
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
    allow_network: bool = False,
):
    """Exécute le plugin une fois, **désactivé compris**, sans l'activer.

    Écarts avec le chemin de production, tous voulus : ``include_disabled=True``
    pour qu'un plugin créé (donc désactivé) reste testable, et
    ``isolate=True`` parce qu'un essai exécute du code fraîchement écrit —
    il tourne dans un sous-processus à l'environnement vidé, au réseau coupé
    sauf déclaration du manifeste, tué à l'expiration du délai
    (:mod:`brained_search.search_plugins.sandbox`). ``allow_network`` ouvre le
    réseau **pour ce test seulement** quand le manifeste ne le déclare pas
    (accord humain ponctuel ; le ``manifest.json`` n'est pas modifié). Les
    ``services`` de l'application ne traversent donc pas : le bac à sable
    reconstruit les services par défaut (``fetch_url`` gardé, sans clé). Le
    code du plugin est **importé et exécuté** : c'est ce qui distingue un test
    d'une validation (:func:`validate_plugin_folder`).

    Le verdict est enregistré (:func:`record_plugin_test`) avec l'empreinte des
    fichiers testés, ce qui permet ensuite de signaler « modifié depuis le
    test » au lieu de présenter un code modifié comme vérifié.
    """
    report = _test_plugin(
        name=name,
        root=root,
        brief=brief,
        keyword_sets=[list(item) for item in keyword_sets],
        languages=[str(code) for code in languages],
        services=services,
        include_disabled=True,
        isolate=True,
        allow_network=bool(allow_network),
    )
    if isinstance(report, dict):
        record_plugin_test(root, name, report)
    return report


# ---------------------------------------------------------------------------
# Autorisation de test délivrée par l'interface (jamais par le modèle)
# ---------------------------------------------------------------------------
def _authorizations_path() -> Path:
    """Fichier des autorisations de test, sous ``saves/``."""
    return saves.saves_dir() / AUTHORIZATION_FILE_NAME


def _read_authorizations() -> dict[str, Any]:
    """Autorisations lisibles ; un fichier absent ou corrompu vaut ``{}``."""
    try:
        data = json.loads(_authorizations_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_authorizations(data: dict[str, Any]) -> None:
    """Écrit les autorisations (échec silencieux : rien n'est délivré alors)."""
    path = _authorizations_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _test_scope(
    brief: Any,
    keyword_sets: Iterable[Iterable[str]],
    languages: Iterable[str],
    allow_network: bool = False,
) -> str:
    """Empreinte des paramètres du test (brief, ensembles, langues, réseau).

    L'autorisation porte sur **ce** test, pas sur « un test » : un jeton obtenu
    pour un brief ne permet pas d'en exécuter un autre. Le réseau ponctuel fait
    partie de l'empreinte : l'agent ne peut pas demander plus de réseau que ce
    que l'utilisateur a accordé dans le jeton.
    """
    payload = json.dumps(
        {
            "brief": str(brief or ""),
            "sets": [[str(term) for term in terms] for terms in keyword_sets],
            "langs": [str(code) for code in languages],
            "allow_network": bool(allow_network),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def issue_test_authorization(
    root: str | Path,
    name: str,
    brief: str,
    keyword_sets: Iterable[Iterable[str]],
    languages: Iterable[str],
    allow_network: bool = False,
) -> dict[str, Any]:
    """Délivre un jeton de test à usage unique — **geste de l'interface**.

    Le jeton est lié à la racine résolue, au nom du plugin, à l'empreinte des
    fichiers **effectivement chargés** et aux paramètres du test. Il expire au
    bout de :data:`AUTHORIZATION_TTL_S` secondes et ne sert qu'une fois. Aucun
    modèle ne peut le produire : il est tiré ici, avec :mod:`secrets`, et seul
    le fichier d'autorisations le connaît.

    ``allow_network`` grave l'accord réseau **ponctuel** dans le jeton (et dans
    son empreinte ``scope``) : un jeton émis ``False`` ne peut jamais servir à
    un test avec réseau, quelle que soit la demande de l'agent.
    """
    sets = [[str(term) for term in terms] for terms in keyword_sets]
    langs = [str(code) for code in languages]
    fingerprint = plugin_fingerprint(root, name)
    if not fingerprint:
        raise ValueError(
            f"Plugin `{name}` introuvable dans la racine : rien à autoriser."
        )
    token = secrets.token_hex(16)
    now = datetime.now(timezone.utc)
    expires = now.timestamp() + AUTHORIZATION_TTL_S
    record = {
        "token": token,
        "root": str(plugins_root(root)),
        "name": str(name),
        "fingerprint": fingerprint,
        "scope": _test_scope(brief, sets, langs, allow_network=bool(allow_network)),
        "brief": bounded_text(brief, 200),
        "keyword_sets": len(sets),
        "languages": langs,
        "allow_network": bool(allow_network),
        "created_at": now.isoformat(timespec="seconds"),
        "expires_at": datetime.fromtimestamp(expires, timezone.utc).isoformat(
            timespec="seconds"
        ),
        "used_at": None,
    }
    data = {
        key: value
        for key, value in _read_authorizations().items()
        if isinstance(value, dict) and not value.get("used_at")
    }
    data[token] = record
    while len(data) > AUTHORIZATION_MAX_ENTRIES:
        oldest = min(data, key=lambda item: str(data[item].get("created_at") or ""))
        data.pop(oldest, None)
    _write_authorizations(data)
    return {
        "token": token,
        "name": record["name"],
        "root": record["root"],
        "fingerprint": fingerprint,
        "expires_at": record["expires_at"],
        "ttl_s": AUTHORIZATION_TTL_S,
        "hint": (
            "Collez ce jeton dans la conversation, pour l'agent : il ne vaut "
            "que pour ce plugin, ces fichiers et ces paramètres de test, une "
            "seule fois."
        ),
    }


def consume_test_authorization(
    root: str | Path,
    name: str,
    token: str,
    brief: str,
    keyword_sets: Iterable[Iterable[str]],
    languages: Iterable[str],
) -> dict[str, Any]:
    """Consomme un jeton de test, ou refuse par un message court.

    Un jeton inconnu, déjà utilisé, expiré, d'un autre plugin, d'une autre
    racine, obtenu pour d'autres paramètres ou pour un code depuis modifié est
    refusé : l'accord de l'utilisateur porte sur un test précis, pas sur
    « exécuter ce plugin » en général.

    Le réseau ponctuel fait partie des paramètres liés : ``allow_network`` vaut
    exactement ce que l'utilisateur a accordé dans le jeton (``False`` pour un
    jeton ancien). Un agent ne peut donc pas obtenir plus de réseau que la case
    cochée lors de l'émission.
    """
    wanted = str(token or "").strip()
    if not wanted:
        raise ValueError(
            "Test refusé : `authorization` est requis. L'utilisateur doit "
            "cliquer « Autoriser un test par l'agent » dans Resources → "
            "Plugins, puis vous donner le jeton."
        )
    data = _read_authorizations()
    record = data.get(wanted)
    if not isinstance(record, dict):
        raise ValueError("Test refusé : jeton d'autorisation inconnu.")
    if record.get("used_at"):
        raise ValueError("Test refusé : jeton déjà utilisé (usage unique).")
    expires = str(record.get("expires_at") or "")
    try:
        expired = (
            datetime.fromisoformat(expires).timestamp()
            < datetime.now(timezone.utc).timestamp()
        )
    except ValueError:
        expired = True
    if expired:
        data.pop(wanted, None)
        _write_authorizations(data)
        raise ValueError("Test refusé : jeton expiré, demandez-en un autre.")
    if str(record.get("name")) != str(name) or str(record.get("root")) != str(
        plugins_root(root)
    ):
        raise ValueError(
            "Test refusé : ce jeton autorise un autre plugin ou une autre racine."
        )
    current = plugin_fingerprint(root, name)
    if not current or current != str(record.get("fingerprint") or ""):
        data.pop(wanted, None)
        _write_authorizations(data)
        raise ValueError(
            "Test refusé : les fichiers du plugin ont changé depuis " "l'autorisation."
        )
    sets = [[str(term) for term in terms] for terms in keyword_sets]
    langs = [str(code) for code in languages]
    # Le réseau ponctuel fait partie des paramètres liés : on le relit depuis
    # le jeton (``False`` pour un jeton ancien), on ne le laisse jamais choisir
    # à l'appelant.
    allowed_network = bool(record.get("allow_network", False))
    if _test_scope(brief, sets, langs, allow_network=allowed_network) != str(
        record.get("scope") or ""
    ):
        raise ValueError(
            "Test refusé : les paramètres diffèrent de ceux autorisés (brief, "
            "ensembles de mots-clés, langues ou réseau)."
        )
    record["used_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data[wanted] = record
    _write_authorizations(data)
    return record


def authorize_and_test_plugin(
    root: str | Path,
    name: str,
    brief: str,
    keyword_sets: Iterable[Iterable[str]],
    languages: Iterable[str],
    *,
    allow_network: bool = False,
) -> dict[str, Any]:
    """Autorise **et** exécute un test en un clic, dans le bac à sable isolé.

    C'est le pendant « en un geste » du jeton copié-collé (:func:`issue_test_
    authorization` + :func:`consume_test_authorization`) : l'accord humain reste
    **strictement hors de la conversation** — un clic de l'interface émet le
    jeton puis le consomme immédiatement, donc aucun jeton ne reste traînard ni
    réutilisable, et la trace d'audit enregistre le test autorisé par l'humain.
    Le test lui-même tourne **toujours** dans le sous-processus isolé
    (``services=None``) : rien de l'application, aucune clé, ne le traverse.

    ``allow_network`` ouvre le réseau pour **ce test uniquement** (le
    ``manifest.json`` n'est pas modifié) ; il est gravé dans le jeton émis puis
    immédiatement consommé, exactement comme dans le flux copié-collé.

    Retourne un dictionnaire structuré (sans secret, sans jeton réutilisable) :
    ``{ok, plugin, authorization_used, allow_network, result, test_state,
    duration_ms, error}``. Une validation en échec avant exécution ne consume
    pas le jeton et laisse le plugin **désactivé**, l'allowlist inchangée.
    """
    sets = [[str(term) for term in terms] for terms in keyword_sets]
    langs = [str(code) for code in languages]
    brief_text = str(brief or "")
    allowed_network = bool(allow_network)
    started = time.monotonic()

    def _fail(error: str, **extra: Any) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ok": False,
            "plugin": str(name or ""),
            "authorization_used": False,
            "allow_network": allowed_network,
            "result": None,
            "test_state": plugin_test_state(root, name),
            "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
            "error": error,
        }
        result.update(extra)
        return result

    # L'émission échoue proprement (plugin introuvable, etc.) sans rien exécuter.
    try:
        granted = issue_test_authorization(
            root, name, brief_text, sets, langs, allow_network=allowed_network
        )
    except Exception as exc:  # noqa: BLE001 - l'UI affiche, elle ne lève pas
        return _fail(f"autorisation refusée : {type(exc).__name__}: {exc}")

    token = str(granted.get("token") or "")
    # Validation implicite avant de consommer le jeton : un plugin dont le
    # manifeste ou la syntaxe ne tient pas n'a pas besoin d'être exécuté, et un
    # test refusé ne doit pas brûler l'autorisation.
    validation = validate_plugin_folder(root, name)
    if not validation.get("ok"):
        return _fail(
            "validation statique en échec : aucun test exécuté",
            validation=validation,
            hint=(
                "Le jeton n'a pas été consommé ; il reste valable jusqu'à "
                "son expiration."
            ),
        )

    try:
        consume_test_authorization(root, name, token, brief_text, sets, langs)
    except Exception as exc:  # noqa: BLE001
        return _fail(f"autorisation refusée : {type(exc).__name__}: {exc}")

    # Le jeton est consommé : le test est enregistré par ``test_plugin``.
    report = test_plugin(
        root,
        name,
        brief_text,
        sets,
        langs,
        services=None,
        allow_network=allowed_network,
    )
    return {
        "ok": bool(report.get("ok")) if isinstance(report, dict) else False,
        "plugin": report.get("name") if isinstance(report, dict) else str(name),
        "authorization_used": True,
        "allow_network": allowed_network,
        "result": report if isinstance(report, dict) else None,
        "test_state": plugin_test_state(root, name),
        "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
        "error": "",
    }


# ---------------------------------------------------------------------------
# Validation et gabarits
# ---------------------------------------------------------------------------
def validate_plugin_folder(root: str | Path | None, name: str) -> dict[str, Any]:
    """Valide un plugin **sans importer son code**.

    Contrôle le manifeste et ``config.toml`` (règles du chargeur), la syntaxe de
    ``plugin.py`` et la forme de ``entry_point``. Aucun code n'est exécuté :
    c'est l'étape à faire avant un test, et la seule qui soit sûre pour un
    plugin dont on ne veut pas encore lancer le code.
    """
    return _validate_plugin_folder(root, name)


def plugin_template(
    target: str,
    uses: str = "both",
    template: str = "echo",
    name: str = "mon_plugin",
) -> dict[str, Any]:
    """Code et manifeste d'un gabarit, **sans rien créer sur le disque**."""
    return _render_plugin_template(target, uses=uses, template=template, name=name)


# ---------------------------------------------------------------------------
# Trace des tests : « ce code est-il celui qui a été testé ? »
# ---------------------------------------------------------------------------
def _tests_path() -> Path:
    """Fichier des traces de test, sous ``saves/``."""
    return saves.saves_dir() / TESTS_FILE_NAME


def _read_tests() -> dict[str, Any]:
    """Traces lisibles ; un fichier absent ou corrompu vaut un dictionnaire vide."""
    try:
        data = json.loads(_tests_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _describe_entry(root: str | Path | None, name: str) -> Optional[dict[str, Any]]:
    """Entrée décrite d'un plugin nommé, ou ``None``."""
    wanted = str(name or "").strip()
    if not wanted:
        return None
    for entry in describe_plugins(root):
        if str(entry.get("name")) == wanted:
            return entry
    return None


def _entry_fingerprint(entry: dict[str, Any]) -> str:
    """SHA-256 des fichiers que le chargeur lit pour ce plugin.

    Le dossier **effectif** est utilisé : quand un snapshot est actif, c'est son
    code qui s'exécute, pas celui des fichiers de travail.
    """
    base = Path(str(entry.get("effective_path") or entry.get("path") or ""))
    digest = hashlib.sha256()
    for filename in FINGERPRINT_FILES:
        try:
            payload = (base / filename).read_bytes()
        except OSError:
            payload = b""
        digest.update(filename.encode("utf-8"))
        digest.update(b"\0")
        digest.update(payload)
        digest.update(b"\0")
    return digest.hexdigest()


def plugin_fingerprint(root: str | Path | None, name: str) -> str:
    """Empreinte des fichiers effectivement chargés (``""`` si absent)."""
    entry = _describe_entry(root, name)
    return _entry_fingerprint(entry) if entry else ""


def plugin_test_record(
    name: str, root: str | Path | None = None
) -> Optional[dict[str, Any]]:
    """Dernier test enregistré pour un plugin, ou ``None``.

    ``root`` (facultatif) rattache la trace à **sa** racine : deux racines qui
    contiennent un plugin de même nom ne se présentent pas mutuellement comme
    testé. La trace est indexée par nom (le fichier reste lisible et les
    appels existants continuent de fonctionner) ; c'est à la lecture que la
    racine est vérifiée.
    """
    record = _read_tests().get(str(name or "").strip())
    if not isinstance(record, dict):
        return None
    if root is not None:
        recorded = str(record.get("root") or "")
        if recorded and recorded != str(plugins_root(root)):
            return None
    return record


def record_plugin_test(
    root: str | Path | None, name: str, result: dict[str, Any]
) -> dict[str, Any]:
    """Enregistre le verdict d'un test, avec l'empreinte des fichiers testés.

    N'échoue jamais : un test réussi reste un résultat utile même si la trace
    ne peut pas être écrite (disque plein, dossier en lecture seule).
    """
    duration = result.get("duration_ms") if isinstance(result, dict) else None
    record: dict[str, Any] = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fingerprint": plugin_fingerprint(root, name),
        "root": str(plugins_root(root)),
        "ok": bool(result.get("ok")) if isinstance(result, dict) else False,
        "duration_ms": duration if isinstance(duration, (int, float)) else None,
        "errors": (
            [
                bounded_text(item, 300)
                for item in (result.get("errors") or [])[:5]
                if str(item).strip()
            ]
            if isinstance(result, dict)
            else []
        ),
    }
    data = _read_tests()
    data[str(name).strip()] = record
    try:
        path = _tests_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    except OSError:
        pass
    return record


def _test_state(entry: dict[str, Any], record: Optional[dict[str, Any]]) -> str:
    """État de test d'une entrée : ``never``, ``tested``, ``failed`` ou ``stale``."""
    if not isinstance(record, dict):
        return "never"
    tested = str(record.get("fingerprint") or "")
    current = _entry_fingerprint(entry)
    if tested and current != tested:
        return "stale"
    return "tested" if record.get("ok") else "failed"


def plugin_test_state(root: str | Path | None, name: str) -> str:
    """État de test d'un plugin (voir :data:`TEST_STATE_LABELS`)."""
    entry = _describe_entry(root, name)
    if entry is None:
        return "never"
    return _test_state(entry, plugin_test_record(name, root))


def _with_test_state(
    entry: dict[str, Any], root: str | Path | None = None
) -> dict[str, Any]:
    """Entrée décrite + trace de test, sans jamais empêcher l'affichage."""
    item = dict(entry)
    try:
        record = plugin_test_record(str(item.get("name") or ""), root)
        item["last_test"] = record
        item["test_state"] = _test_state(item, record)
    except Exception:  # noqa: BLE001 - le tableau doit rester constructible
        item["last_test"] = None
        item["test_state"] = "never"
    return item


def _test_cell(plugin: dict[str, Any]) -> str:
    """Cellule « dernier test » du tableau : état, date et durée."""
    state = str(plugin.get("test_state") or "never")
    label = TEST_STATE_LABELS.get(state, state)
    record = (
        plugin.get("last_test") if isinstance(plugin.get("last_test"), dict) else {}
    )
    if not record:
        return label
    when = str(record.get("at") or "").replace("+00:00", "Z")
    duration = record.get("duration_ms")
    if isinstance(duration, (int, float)):
        return f"{label} ({when} · {duration:g} ms)"
    return f"{label} ({when})"


def create_snapshot(root: str | Path, name: str) -> Path:
    """Fige les fichiers de travail dans ``versions/vNNNN``."""
    return _create_snapshot(root, name)


def activate_version(root: str | Path, name: str, version: Optional[str] = None):
    """Active un snapshot, ou revient aux fichiers de travail (``None``)."""
    return _activate_version(root, name, version)


def create_plugin(
    root: str | Path,
    name: str,
    target: str,
    uses: str,
    template: str = "echo",
):
    """Crée le squelette d'un plugin, **désactivé** (gabarit par cible)."""
    return _create_plugin(root, name, target, uses, template=template)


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
# Brouillons de plugin : ``saves/plugin_drafts/<nom>.json``
# ---------------------------------------------------------------------------
#: Sous-dossier de ``saves/`` qui porte les brouillons. Il est **distinct** de
#: la racine des plugins (``saves/plugins/``) : un brouillon est une donnée,
#: jamais un dossier de plugin, et les deux ne se mélangent plus dans un même
#: dossier.
DRAFTS_KIND = "plugin_drafts"

#: Ancien emplacement des brouillons (dans la racine des plugins). Lu, jamais
#: écrit : une version précédente y écrivait ``<nom>.json``.
LEGACY_DRAFTS_KIND = "plugins"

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
    """Enregistre un brouillon dans ``saves/plugin_drafts/``, sans l'installer.

    Le brouillon est une **donnée** : aucun dossier de plugin n'est créé,
    aucune allowlist n'est touchée et aucun code n'est exécuté. Un brouillon
    existant n'est remplacé qu'avec ``overwrite=True``. Le dossier est distinct
    de la racine des plugins : on ne peut plus confondre un fichier de
    brouillon avec un plugin installé.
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
    """Brouillons enregistrés, les plus récents d'abord (nom, date, résumé).

    Les brouillons écrits par une version précédente dans la racine des
    plugins (``saves/plugins/<nom>.json``) restent listés, marqués
    ``legacy: true`` : ils ne disparaissent pas d'une mise à jour, et un
    enregistrement du même nom écrit la version à jour dans
    ``saves/plugin_drafts/`` (l'ancien fichier n'est alors plus listé).
    """
    rows = saves.list_items(DRAFTS_KIND)
    known = {str(row.get("name")) for row in rows}
    for row in saves.list_items(LEGACY_DRAFTS_KIND):
        name = str(row.get("name") or "")
        if not name or name in known:
            continue
        rows.append({**row, "legacy": True})
    rows.sort(key=lambda row: row.get("updated_at") or "", reverse=True)
    return rows


def load_plugin_draft(name) -> dict[str, Any]:
    """Enveloppe d'un brouillon : ``payload`` = la définition enregistrée.

    Le nouveau dossier est prioritaire ; à défaut, l'ancien emplacement sous
    ``saves/plugins/`` est lu (brouillons d'une version antérieure).
    """
    try:
        return saves.load_item(DRAFTS_KIND, name)
    except saves.SaveError:
        envelope = saves.load_item(LEGACY_DRAFTS_KIND, name)
        return {**envelope, "legacy": True}


def delete_plugin_draft(name) -> Path:
    """Supprime un brouillon (jamais le plugin installé du même nom)."""
    try:
        return saves.delete_item(DRAFTS_KIND, name)
    except saves.SaveError:
        return saves.delete_item(LEGACY_DRAFTS_KIND, name)


def install_plugin_draft(
    name,
    root: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Installe un brouillon comme plugin **désactivé**, puis le valide.

    C'est le chemin contrôlé qui manquait : un brouillon n'était jusqu'ici
    qu'un formulaire relisible, sans suite. L'installation passe par
    :func:`create_url_plugin` — donc par les mêmes validations d'URL, de nom
    et de manifeste que le formulaire —, le plugin est créé ``enabled = false``,
    et la validation statique (aucun code exécuté) est rendue avec le résultat.

    Rien n'est écrasé : un dossier de plugin existant est refusé tant que
    ``overwrite`` n'est pas accordé, et un brouillon sans URL est refusé (il a
    été écrit par autre chose que le formulaire).
    """
    envelope = load_plugin_draft(name)
    payload = envelope.get("payload") or {}
    url = str(payload.get("url") or "").strip()
    if not url:
        raise ValueError(
            f"Brouillon `{name}` sans URL : il n'a pas été écrit par le "
            "formulaire « Créer un plugin depuis une URL »."
        )
    label = str(payload.get("name") or name).strip()
    root_path = plugins_root(root)
    if (root_path / label).exists() and not overwrite:
        raise ValueError(
            f"Un dossier `{label}` existe déjà dans `{root_path}` : rien n'a "
            "été écrasé. Choisissez un autre nom ou relancez le « Créer » de "
            "l'interface pour le remplacer explicitement."
        )
    created = create_url_plugin(root_path, label, url, str(payload.get("title") or ""))
    validation = validate_plugin_folder(root_path, label)
    return {
        "installed": {
            "name": created.get("name") or label,
            "target": created.get("target"),
            "uses": created.get("uses"),
            "enabled": bool(created.get("enabled")),
            "path": created.get("path") or created.get("effective_path"),
        },
        "draft": str(envelope.get("name") or name),
        "validation": validation,
        "test_state": plugin_test_state(root_path, label),
        "next": (
            "Testez le plugin (jeton d'autorisation), puis activez-le dans "
            "Resources → Plugins : l'installation ne l'active jamais."
        ),
    }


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
    "AUTHORIZATION_FILE_NAME",
    "AUTHORIZATION_MAX_ENTRIES",
    "AUTHORIZATION_TTL_S",
    "DRAFTS_KIND",
    "FINGERPRINT_FILES",
    "LEGACY_DRAFTS_KIND",
    "MAX_OUTPUT_CHARS",
    "PLUGIN_FILES",
    "TEMPLATES",
    "TEMPLATE_TARGETS",
    "TEST_STATE_LABELS",
    "TESTS_FILE_NAME",
    "PluginApiUnavailable",
    "TABLE_HEADERS",
    "TARGETS",
    "USES",
    "activate_version",
    "apply_plugin_settings",
    "bounded_text",
    "create_plugin",
    "compare_plugin_drafts",
    "consume_test_authorization",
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
    "install_plugin_draft",
    "issue_test_authorization",
    "list_plugin_drafts",
    "load_plugin_draft",
    "page_link_html",
    "parse_csv",
    "plugin_services",
    "plugin_test_record",
    "plugin_test_state",
    "parse_key_values",
    "plugin_dashboard_state",
    "plugin_draft_definition",
    "plugin_names",
    "plugin_template",
    "plugin_fingerprint",
    "plugins_root",
    "reserved_plugin_names",
    "read_plugin_file",
    "record_plugin_test",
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
    "validate_plugin_folder",
    "write_plugin_file",
]
