"""Plugins de **pipeline** : étapes optionnelles déclarées explicitement.

Ce module est distinct de :mod:`brained_search.provider_plugins` : celui-ci
charge des *fournisseurs Web* (ils répondent des résultats de recherche, avec
la variable ``BRAINED_SEARCH_PLUGINS`` et le groupe d'entry points
``brained_search.providers``), alors qu'un plugin de pipeline est une **étape**
qui reçoit un :class:`PluginContext` et retourne un :class:`PluginOutput`
destiné à une cible précise du pipeline :

===========  ===========================================================
``llm2``     jugement de couverture / planification (hits comme contexte)
``scraper``  pages à scraper (hits)
``llm1``     texte déjà extrait à découper (passages ou documents)
``output``   sortie libre (``data``) ; l'orchestrateur décide de l'usage
===========  ===========================================================

Le contrat est volontairement transporté par des modèles Pydantic v2 et un
``Protocol`` structurel : un plugin n'a pas à importer une classe de base pour
être valide. Ce fichier ne modifie ni l'orchestrateur ni les fournisseurs ; il
fournit seulement le chargement, la validation et les bornes de sécurité.

Chargement — **explicite uniquement**, jamais de scan automatique
-----------------------------------------------------------------
``BRAINED_PIPELINE_PLUGINS`` est une liste séparée par des virgules de noms
de dossiers sous la racine. Une variable **présente**, même vide, est un
choix explicite (vide = aucun plugin autorisé) : aucun dossier n'est
parcouru à l'aveugle. Une variable **absente** laisse jouer les plugins
**intégrés au paquet** (``brained_search/builtin_plugins/``, actifs par
défaut : ``parallel_search`` et ``parallel_fast``) — une instance neuve
fonctionne sans rien installer. Un dossier de même nom sous la racine de
l'utilisateur **éclipse** la version intégrée.

La racine est ``BRAINED_PIPELINE_PLUGINS_DIR`` (défaut ``saves/plugins`` sous
la racine de l'application, à côté des autres sauvegardes). Elle n'est
**jamais créée** au chargement.

Arborescence versionnée (les noms sont imposés) ::

    <root>/<name>/manifest.json        # métadonnées, active_version
    <root>/<name>/plugin.py            # le code de travail
    <root>/<name>/config.toml          # optionnel (surcharges + paramètres libres)
    <root>/<name>/versions/v0001/
        manifest.json                  # snapshot figé (version entière)
        plugin.py
        config.toml                    # copié s'il existait

``manifest.json`` : ``name`` (doit égaler le nom de dossier), ``target``,
``uses``, ``max_results``, ``entry_point`` (défaut ``plugin:Plugin``),
``active_version`` (``str | null``), ``version`` (entier, pour un snapshot),
``profiles`` (liste blanche, défaut ``fast/balanced/extended`` ; alias ``deep``
et ``long`` ramenés à ``extended``, noms d'outils MCP ``fast_search``,
``brained_search`` et ``deep_brained_search`` ramenés aux trois profils) et
``local`` (booléen, défaut ``false``). Quand ``active_version`` est défini,
**seul** le snapshot correspondant est chargé ; sinon les fichiers de travail
sont lus.

``config.toml`` (``tomllib`` en Python 3.11+, sinon ``tomli``, sinon un
analyseur minimal ``clé = valeur``) surcharge ``max_results`` (les listes
rendues sont ensuite bornées par :func:`truncate_output`), ``enabled``
(``false`` désactive le plugin) ainsi que ``timeout_s``, ``weight`` (0 à 10),
``profiles`` et ``local``. Le manifeste et la configuration priment sur les
attributs de classe du plugin ; à défaut, l'attribut de classe est conservé,
puis sinon les valeurs par défaut s'appliquent. Toutes les autres clés sont
transmises telles quelles à ``PluginServices.config`` : ce sont les paramètres
du plugin (URL d'API, réglages métier…). Les clés et valeurs de configuration
ne sont **jamais** journalisées ; les erreurs ne les recopient pas.

Attributs publics d'un plugin chargé
------------------------------------
En plus du contrat ``SearchPlugin``, ``load_plugins`` expose sur l'instance :
``profiles``, ``local``, ``weight`` (défaut 0.8), ``timeout_s`` (défaut
``None``), ``plugin_config`` (configuration normalisée, susceptible de
contenir des valeurs sensibles) et ``manifest`` (métadonnées sûres). Pour une
entrée sans manifeste : tous les profils, ``local=False``,
``plugin_config={}``, ``weight=0.8``, ``timeout_s=None`` et ``manifest={}``,
sauf attributs explicitement définis par la classe.

Remarque : ``PluginOutput`` garantit qu'une sortie ne mélange pas les familles ;
:func:`validate_output_for_target` vérifie en plus qu'elle correspond bien à la
cible (``hits`` pour ``llm2``/``scraper``, ``passages``/``documents`` pour
``llm1``, ``data`` pour ``output``). L'orchestrateur l'appelle après
:func:`truncate_output`.

Sécurité
--------
- chemins confinés à la racine (rejet de ``..`` et des liens symboliques qui
  en sortent) ;
- nom validé par ``^[a-z0-9_]+$`` et interdit s'il est réservé (mêmes noms que
  :mod:`brained_search.provider_plugins`, plus ``output``, ``llm1``, ``llm2``,
  ``scraper``) ;
- un plugin défectueux ne lève pas : il produit une erreur lisible et il est
  ignoré ;
- ``PluginHit`` n'accepte que ``http``/``https``, mais **ne rejette pas** les
  IP privées : le manifeste ``local: true`` est une métadonnée **déclarative**
  (routage/affichage futur), jamais un contournement. C'est le scraping qui
  applique l'anti-SSRF (:func:`brained_search.scrape.is_safe_url` et la
  résolution DNS épinglée) et qui peut refuser une URL locale, même déclarée
  ``local``. :func:`is_private_or_local_url` n'est qu'une aide informative :
  aucune URL n'est filtrée dans ce module ;
- la troncature (``truncate_output``) protège la mémoire et les jetons : un
  plugin ne peut pas rendre un texte arbitrairement long.

Gestion depuis une interface (Resources → Plugins, Unified search)
-----------------------------------------------------------------
Toutes les fonctions de gestion prennent la **racine en premier** et ne
renvoient que l'état décrit (aucune valeur de ``config.toml``) :

- ``describe_plugins(root)`` / ``describe_plugin(root, name)`` : métadonnées
  sûres (``enabled``, ``has_plugin_py``, ``source`` = ``working``/``version``,
  ``effective_path``, ``versions`` + ``versions_detail`` actif, ``errors``) ;
- ``set_plugin_enabled(root, name, enabled)`` et
  ``set_plugin_config(root, name, values)`` : réécriture **conservatrice** de
  ``config.toml`` (clés libres préservées, types bornés, sections TOML
  refusées plutôt que perdues) ;
- ``create_plugin(root, name, target, uses, template)`` : squelette sans réseau,
  ``enabled = false`` ;
- ``activate_version(root, name, version)`` : snapshot existant, ou ``None``
  pour revenir aux fichiers de travail ;
- ``read_plugin_file`` / ``write_plugin_file(root, name, filename)`` : liste
  blanche ``plugin.py``, ``config.toml``, ``manifest.json``, ``README.md``,
  plafond de 200 000 octets, liens symboliques refusés ;
- ``import_plugin_archive(root, data, replace)`` /
  ``export_plugin_archive(root, name)`` : zip à un seul dossier racine,
  anti zip-slip, sans lien symbolique ; l'export remet ``active_version`` à
  ``null`` (les snapshots ne sont pas exportés) et **expurge** les clés
  sensibles de ``config.toml`` ;
- ``delete_snapshot(root, name, version)`` (jamais le snapshot actif) et
  ``remove_plugin(root, name, confirm=True)`` ;
- ``load_plugin(name, root, services, include_disabled)`` : un plugin, avec la
  raison explicite (``non trouvé``, ``désactivé``) ; ``load_plugins`` accepte
  désormais ``root=`` et ``include_disabled=`` ;
- ``test_plugin(name=…, root=…, plugin=…, brief, keyword_sets, languages)`` :
  exécute le plugin une fois (asynchrone ou ``blocking``), applique
  ``validate_plugin``, ``truncate_output`` et ``validate_output_for_target``,
  mesure la durée et ne lève jamais ; ``services`` est vide par défaut, donc
  aucun réseau implicite.

Allowlist et racine : une seule source de vérité
------------------------------------------------
L'allowlist et la racine sont persistées dans ``pipeline_plugins.json``, sous
le dossier des sauvegardes (``<racine de l'appli>/saves/``). :mod:`settings`
est le seul module qui connaît le chemin, la lecture, l'écriture atomique et la
précédence « fichier < variables d'environnement » ; l'application et le
serveur MCP autonome l'appellent tous les deux, donc ``list_plugin_tools`` et
``load_plugins`` voient la même liste de plugins des deux côtés.

L'état affichable et les gestes d'administration (écrire l'allowlist, choisir
la racine, appliquer un formulaire, redémarrer l'endpoint MCP hébergé) restent
côté application, dans ``ktem.brained_search_bridge`` :
``plugin_dashboard_state``, ``set_pipeline_plugin_allowlist``,
``set_pipeline_plugins_root``, ``apply_saved_pipeline_plugins`` et
``apply_plugin_settings``.

Organisation du paquet
-----------------------
- :mod:`contract` : modèles, constantes, validation et bornes (aucun import
  des deux autres modules) ;
- :mod:`storage` : manifestes, ``config.toml``, confinement des chemins,
  snapshots, fichiers, archives — donc aucune exécution de code de plugin ;
- :mod:`loader` : allowlist, import, instanciation, application du manifeste,
  essai d'un plugin (``test_plugin``) ;
- :mod:`settings` : ``pipeline_plugins.json`` — chemin, lecture, écriture
  atomique et application à l'environnement (source de vérité partagée avec le
  serveur MCP autonome).

Ce paquet est distinct de :mod:`brained_search.provider_plugins`. L'API
publique est réexportée ici : ``from .search_plugins import ...`` continue de
fonctionner à l'identique.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import contract as _contract
from .contract import (
    API_VERSION,
    DEFAULT_PLUGIN_LOCAL,
    DEFAULT_PLUGIN_NETWORK,
    DEFAULT_PLUGIN_WEIGHT,
    MAX_PASSAGE_CHARS,
    MAX_PLUGIN_RESULTS,
    MAX_SNIPPET_CHARS,
    MAX_TITLE_CHARS,
    PIPELINE_PROFILES,
    PROFILE_ALIASES,
    RESERVED_NAMES,
    TARGETS,
    USES,
    PluginContext,
    PluginDocument,
    PluginHit,
    PluginOutput,
    PluginPassage,
    PluginServices,
    SearchPlugin,
    Target,
    Uses,
    is_private_or_local_url,
    truncate_output,
    validate_output_for_target,
    validate_plugin,
    validate_url,
)
from .loader import (
    PLUGINS_ENV,
    default_plugin_specs,
    load_plugin,
    load_plugins,
    parse_plugin_specs,
    run_plugin_once,
    test_plugin,
    validate_plugin_specs,
)
from .settings import (
    ALLOWLIST_ENV,
    CONFIG_ENV,
    DEFAULT_APP_DATA_DIR,
    ROOT_ENV,
    SETTINGS_FILE_NAME,
    apply_settings_to_environment,
    environment_source,
    load_settings,
    save_settings,
    saves_dir,
    set_environment_value,
    settings_path,
)
from .storage import (
    BUILTIN_PLUGIN_SPECS,
    BUILTIN_PLUGINS_ROOT,
    DEFAULT_PLUGINS_DIR,
    DEFAULT_SAVES_DIR,
    MAX_ARCHIVE_BYTES,
    MAX_ARCHIVE_ENTRIES,
    MAX_ARCHIVE_UNCOMPRESSED,
    MAX_CONFIG_BYTES,
    MAX_PLUGIN_FILE_BYTES,
    PLUGIN_FILES,
    PLUGINS_DIR_ENV,
    TEMPLATE_TARGETS,
    TEMPLATES,
    URL_PLUGIN_TEMPLATE,
    URL_TEMPLATE_MARKER,
    activate_version,
    app_data_dir,
    app_root,
    create_plugin,
    create_snapshot,
    create_url_plugin,
    delete_snapshot,
    describe_plugin,
    describe_plugins,
    export_plugin_archive,
    import_plugin_archive,
    plugins_root,
    read_plugin_file,
    remove_plugin,
    render_plugin_template,
    set_plugin_config,
    set_plugin_enabled,
    url_plugin_definition,
    validate_page_url,
    validate_plugin_folder,
    write_plugin_file,
)

# Constantes accessibles sur l'ancien module sans figurer dans ``__all__`` :
# l'attribut est conservé, l'export par ``import *`` ne change pas.
DEFAULT_PLUGIN_RESULTS = _contract.DEFAULT_PLUGIN_RESULTS
MAX_ERROR_CHARS = _contract.MAX_ERROR_CHARS
MAX_URL_CHARS = _contract.MAX_URL_CHARS


def run_direct_plugin(
    root: str | Path | None = None,
    name: str = "",
    query: str = "",
    keyword_sets: Any = None,
    languages: Any = None,
    services: Any = None,
    timeout_s: Any = None,
) -> dict[str, Any]:
    """Appel direct d'un plugin ``output`` actif (même contrat que l'outil MCP).

    Réexport de commodité : :func:`brained_search.plugin_tools.run_direct_plugin`
    (import paresseux, ``plugin_tools`` dépendant de ce paquet). Utilisé par
    l'interface pour exécuter un plugin à la demande, avec les services de
    l'appelant (``searxng`` partagé, ``config``, ``fetch_url``) ; un plugin
    ``output`` actif qui lit une page y accède par ``services.fetch_url``
    (scraper gardé) et attend la fin, dans la limite de ``timeout_s``.
    """
    from ..plugin_tools import run_direct_plugin as _run

    return _run(
        root,
        name,
        query,
        keyword_sets=keyword_sets,
        languages=languages,
        services=services,
        timeout_s=timeout_s,
    )


__all__ = [
    "ALLOWLIST_ENV",
    "API_VERSION",
    "CONFIG_ENV",
    "DEFAULT_APP_DATA_DIR",
    "DEFAULT_PLUGIN_LOCAL",
    "DEFAULT_PLUGIN_NETWORK",
    "DEFAULT_PLUGIN_WEIGHT",
    "DEFAULT_PLUGINS_DIR",
    "DEFAULT_SAVES_DIR",
    "MAX_ARCHIVE_BYTES",
    "MAX_ARCHIVE_ENTRIES",
    "MAX_ARCHIVE_UNCOMPRESSED",
    "MAX_CONFIG_BYTES",
    "MAX_PLUGIN_FILE_BYTES",
    "MAX_PLUGIN_RESULTS",
    "MAX_PASSAGE_CHARS",
    "MAX_SNIPPET_CHARS",
    "MAX_TITLE_CHARS",
    "PIPELINE_PROFILES",
    "PLUGINS_DIR_ENV",
    "PLUGINS_ENV",
    "PLUGIN_FILES",
    "PROFILE_ALIASES",
    "RESERVED_NAMES",
    "ROOT_ENV",
    "SETTINGS_FILE_NAME",
    "TARGETS",
    "TEMPLATES",
    "TEMPLATE_TARGETS",
    "USES",
    "PluginContext",
    "PluginDocument",
    "PluginHit",
    "PluginOutput",
    "PluginPassage",
    "PluginServices",
    "SearchPlugin",
    "Target",
    "Uses",
    "URL_PLUGIN_TEMPLATE",
    "URL_TEMPLATE_MARKER",
    "BUILTIN_PLUGINS_ROOT",
    "BUILTIN_PLUGIN_SPECS",
    "activate_version",
    "app_data_dir",
    "app_root",
    "apply_settings_to_environment",
    "create_plugin",
    "create_snapshot",
    "create_url_plugin",
    "default_plugin_specs",
    "delete_snapshot",
    "describe_plugin",
    "environment_source",
    "describe_plugins",
    "export_plugin_archive",
    "import_plugin_archive",
    "is_private_or_local_url",
    "load_plugin",
    "load_settings",
    "load_plugins",
    "parse_plugin_specs",
    "plugins_root",
    "read_plugin_file",
    "remove_plugin",
    "render_plugin_template",
    "save_settings",
    "saves_dir",
    "set_environment_value",
    "set_plugin_config",
    "set_plugin_enabled",
    "settings_path",
    "test_plugin",
    "truncate_output",
    "run_direct_plugin",
    "run_plugin_once",
    "url_plugin_definition",
    "validate_page_url",
    "validate_plugin_folder",
    "validate_plugin_specs",
    "write_plugin_file",
    "validate_output_for_target",
    "validate_plugin",
    "validate_url",
]
