"""Kit d'outils du **Créateur de plugins** (onglet CHAT).

Cet agent écrit du code de plugin, il a donc besoin de plus que des brouillons
JSON : créer un plugin (désactivé), lire et écrire ses fichiers, valider sans
exécuter, tester, figer une version. Ces outils sont **locaux** au sens de
:class:`~ktem.brained_search_tools.LocalTool` : ils n'appellent pas l'endpoint
MCP, qui garde sa surface publique inchangée pour un client externe.

Ce que le kit ne donne **jamais**, parce que c'est le geste de l'utilisateur :

- activer ou désactiver un plugin (``enabled``, allowlist) ;
- supprimer un plugin ou importer une archive ;
- lire ``.env``, une clé API ou un secret ;
- exécuter un shell.

La séparation utile est entre **valider** (:func:`validate_plugin`, aucun code
exécuté) et **tester** (:func:`test_plugin`, qui importe et exécute le code) :
le second exige le jeton d'autorisation délivré par l'interface (un booléen
écrit par le modèle ne prouve rien), et le test enregistre l'empreinte des
fichiers testés pour que « modifié depuis le test » reste vrai.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from brained_search.mcp_local import ToolSpec
from ktem.brained_search_tools import LocalTool

#: Nombre maximal d'ensembles de mots-clés acceptés par un test.
MAX_KEYWORD_SETS = 10
#: Longueur maximale d'un brief transmis à un test (caractères).
MAX_BRIEF_CHARS = 2000
#: Taille maximale du rendu d'une sortie de test renvoyée au modèle.
MAX_TEST_CHARS = 4000


def _json(value: Any) -> str:
    """Charge utile d'un outil local : du JSON, jamais une ``repr`` Python."""
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _root() -> str:
    """Racine réellement utilisée par l'interface (réglages persistés compris)."""
    from ktem.utils import plugins as plugins_api

    state = plugins_api.safe_dashboard_state()
    return str(state.get("root") or plugins_api.plugins_root())


def _name(arguments: dict) -> str:
    """Nom de plugin demandé, nettoyé ; vide est refusé."""
    name = str(arguments.get("name") or "").strip()
    if not name:
        raise ValueError("`name` est requis : le nom du plugin.")
    return name


def _text(value: Any, limit: int) -> str:
    """Texte borné (une sortie de test ne doit pas saturer la conversation)."""
    text = value if isinstance(value, str) else _json(value)
    return text[:limit] + ("\n[sortie tronquée]" if len(text) > limit else "")


def _plugin_summary(entry: dict[str, Any]) -> dict[str, Any]:
    """Vue courte d'un plugin : ce qui décide d'un test ou d'une activation."""
    return {
        "name": entry.get("name"),
        "target": entry.get("target"),
        "uses": entry.get("uses"),
        "api_version": entry.get("api_version"),
        "enabled": bool(entry.get("enabled")),
        "allowed": bool(entry.get("allowed")),
        "active": bool(entry.get("enabled")) and bool(entry.get("allowed")),
        "source": entry.get("source"),
        "active_version": entry.get("active_version"),
        "versions": list(entry.get("versions") or []),
        "test_state": entry.get("test_state"),
        "last_test": entry.get("last_test"),
        "errors": [str(item) for item in entry.get("errors") or []][:5],
    }


def _schema(properties: dict, required: list[str]) -> dict:
    """Schéma JSON des arguments d'un outil (forme attendue par le modèle)."""
    return {"type": "object", "properties": properties, "required": required}


def plugin_agent_tools() -> tuple[LocalTool, ...]:
    """Les outils de création et de gestion d'un plugin de pipeline."""
    from ktem.utils import plugins as plugins_api

    def list_plugins(arguments: dict) -> str:
        state = plugins_api.safe_dashboard_state()
        return _json(
            {
                "root": state.get("root"),
                "allowlist": state.get("allowlist"),
                "plugins": [
                    _plugin_summary(entry) for entry in state.get("plugins") or []
                ],
                "errors": [str(item) for item in state.get("errors") or []][:5],
                "templates": list(plugins_api.TEMPLATES),
                "hint": (
                    "`active` exige `enabled` ET la présence dans l'allowlist. "
                    "Activer reste un geste de l'utilisateur dans Resources → "
                    "Plugins : aucun outil ne le fait ici."
                ),
            }
        )

    def plugin_template(arguments: dict) -> str:
        return _json(
            plugins_api.plugin_template(
                str(arguments.get("target") or "output"),
                uses=str(arguments.get("uses") or "both"),
                template=str(arguments.get("template") or "echo"),
                name=str(arguments.get("name") or "mon_plugin").strip(),
            )
        )

    def create_plugin(arguments: dict) -> str:
        name = _name(arguments)
        state = plugins_api.create_plugin(
            _root(),
            name,
            str(arguments.get("target") or "output"),
            str(arguments.get("uses") or "both"),
            template=str(arguments.get("template") or "echo"),
        )
        return _json(
            {
                "created": _plugin_summary({**state, "test_state": "never"}),
                "hint": (
                    "Créé **désactivé** : `enabled = false`. Écrivez "
                    "`plugin.py`, validez, testez, puis laissez l'utilisateur "
                    "activer le plugin."
                ),
            }
        )

    def create_url_plugin(arguments: dict) -> str:
        url = str(arguments.get("url") or "").strip()
        if not url:
            raise ValueError("`url` est requise : l'adresse de la page ou du modèle.")
        state = plugins_api.create_url_plugin(
            _root(),
            str(arguments.get("name") or "").strip(),
            url,
            str(arguments.get("title") or ""),
        )
        return _json(
            {
                "created": _plugin_summary({**state, "test_state": "never"}),
                "security_warning": plugins_api.url_security_warning(url),
                "hint": (
                    "Créé **désactivé** depuis une URL : vérifiez le résultat "
                    "avec un test avant de demander l'activation."
                ),
            }
        )

    def read_plugin_file(arguments: dict) -> str:
        name = _name(arguments)
        filename = str(arguments.get("filename") or "plugin.py").strip()
        return _json(
            {
                "name": name,
                "filename": filename,
                "content": plugins_api.read_plugin_file(_root(), name, filename),
            }
        )

    def write_plugin_file(arguments: dict) -> str:
        name = _name(arguments)
        filename = str(arguments.get("filename") or "plugin.py").strip()
        content = arguments.get("content")
        if not isinstance(content, str):
            raise ValueError("`content` est requis : le contenu complet du fichier.")
        info = plugins_api.write_plugin_file(_root(), name, filename, content)
        validation = plugins_api.validate_plugin_folder(_root(), name)
        return _json(
            {
                "written": {"name": name, "filename": filename, **info},
                "validation": validation,
                "test_state": plugins_api.plugin_test_state(_root(), name),
            }
        )

    def validate_plugin(arguments: dict) -> str:
        return _json(plugins_api.validate_plugin_folder(_root(), _name(arguments)))

    def test_plugin(arguments: dict) -> str:
        name = _name(arguments)
        brief = str(arguments.get("brief") or "").strip()[:MAX_BRIEF_CHARS]
        sets = arguments.get("keyword_sets")
        if sets is None:
            sets = [[brief]] if brief else []
        if not isinstance(sets, list) or not sets:
            raise ValueError(
                "`keyword_sets` doit être une liste non vide de listes de termes "
                "(par défaut `[[brief]]`)."
            )
        languages = arguments.get("languages") or []
        if not isinstance(languages, list):
            languages = [str(languages)]
        sets = [
            [str(term) for term in terms if str(term).strip()]
            for terms in sets[:MAX_KEYWORD_SETS]
            if isinstance(terms, (list, tuple))
        ]
        languages = [str(code) for code in languages]
        # L'accord de l'utilisateur n'est pas un booléen du modèle : il faut le
        # jeton délivré par l'interface (Resources → Plugins). Il est lié à ce
        # plugin, à l'empreinte de ses fichiers et à ces paramètres exacts.
        plugins_api.consume_test_authorization(
            _root(),
            name,
            str(arguments.get("authorization") or ""),
            brief,
            sets,
            languages,
        )
        report = plugins_api.test_plugin(
            _root(),
            name,
            brief,
            sets,
            languages,
            services=None,
        )
        return _text(
            {
                "ok": bool(report.get("ok")),
                "plugin": report.get("name"),
                "target": report.get("target"),
                "duration_ms": report.get("duration_ms"),
                "output": report.get("output"),
                "errors": list(report.get("errors") or [])[:10],
                "warnings": list(report.get("warnings") or [])[:5],
                "counts": report.get("counts"),
                "truncated": report.get("truncated"),
                "test_state": plugins_api.plugin_test_state(_root(), name),
                "hint": (
                    "Un test ne change pas l'activation. `test_state` vaut "
                    "`tested`, `failed` ou `stale` (fichiers modifiés depuis "
                    "le test)."
                ),
            },
            MAX_TEST_CHARS,
        )

    def snapshot_plugin(arguments: dict) -> str:
        name = _name(arguments)
        path = plugins_api.create_snapshot(_root(), name)
        return _json(
            {
                "snapshot": str(path),
                "name": name,
                "hint": (
                    "Le snapshot fige les fichiers de travail. Il n'est pas "
                    "activé : la version active reste celle de l'interface."
                ),
            }
        )

    def list_plugin_versions(arguments: dict) -> str:
        name = _name(arguments)
        state = plugins_api.safe_dashboard_state()
        entry = plugins_api.find_plugin(state, name) or {}
        return _json(
            {
                "name": name,
                "versions": list(entry.get("versions") or []),
                "active_version": entry.get("active_version"),
                "source": entry.get("source"),
                "test_state": plugins_api.plugin_test_state(_root(), name),
                "hint": (
                    "Activer une version ou revenir aux fichiers de travail "
                    "reste un geste de l'utilisateur (Resources → Plugins → "
                    "Versions)."
                ),
            }
        )

    def spec(
        name: str, description: str, parameters: dict, handler: Callable[[dict], str]
    ) -> LocalTool:
        return LocalTool(
            spec=ToolSpec(name=name, description=description, parameters=parameters),
            handler=handler,
        )

    name_property = {
        "type": "string",
        "description": "Plugin name, lowercase letters, digits and underscores.",
    }
    return (
        spec(
            "list_plugins",
            "List pipeline plugins of this deployment: root, allowlist, and per "
            "plugin target, uses, enabled, allowed, active_version, versions, "
            "test_state and errors. No plugin code is imported.",
            _schema({}, []),
            list_plugins,
        ),
        spec(
            "plugin_template",
            "Show the exact `plugin.py` and manifest that `create_plugin` would "
            "write for a target (llm2, scraper, llm1, output) and template "
            "(echo, data, fetch, hits, passages). Nothing is written: use it to "
            "read the shape of the contract before creating a plugin.",
            _schema(
                {
                    "target": {
                        "type": "string",
                        "enum": ["llm2", "scraper", "llm1", "output"],
                        "description": "Pipeline stage the plugin feeds.",
                    },
                    "uses": {
                        "type": "string",
                        "enum": ["brief", "keywords", "both"],
                        "description": "Context fields the plugin consumes.",
                    },
                    "template": {
                        "type": "string",
                        "enum": ["echo", "data", "fetch", "hits", "passages"],
                        "description": (
                            "echo: no network, any target; data: output; "
                            "fetch: scraper; hits: llm2/scraper; passages: llm1."
                        ),
                    },
                    "name": name_property,
                },
                ["target"],
            ),
            plugin_template,
        ),
        spec(
            "create_plugin",
            "Create a pipeline plugin folder, **disabled** (config.toml "
            "enabled = false), with manifest.json, plugin.py, config.toml and "
            "README.md. Refuses an existing folder, an invalid or reserved name, "
            "and a template incompatible with the target.",
            _schema(
                {
                    "name": name_property,
                    "target": {
                        "type": "string",
                        "enum": ["llm2", "scraper", "llm1", "output"],
                        "description": "Pipeline stage the plugin feeds.",
                    },
                    "uses": {
                        "type": "string",
                        "enum": ["brief", "keywords", "both"],
                        "description": "Context fields the plugin consumes.",
                    },
                    "template": {
                        "type": "string",
                        "enum": ["echo", "data", "fetch", "hits", "passages"],
                        "description": "Starting skeleton, by target.",
                    },
                },
                ["name", "target"],
            ),
            create_plugin,
        ),
        spec(
            "create_url_plugin",
            "Create a **disabled** plugin from a single URL (page watch or URL "
            "search model). The name is derived from the host when omitted. The "
            "result is the page or the model output, never an analysed SERP.",
            _schema(
                {
                    "url": {
                        "type": "string",
                        "description": "Page to read, or URL model with {query}.",
                    },
                    "name": {
                        "type": "string",
                        "description": "Plugin name; derived from the URL if empty.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Display title of the source.",
                    },
                },
                ["url"],
            ),
            create_url_plugin,
        ),
        spec(
            "read_plugin_file",
            "Read one whitelisted file of a plugin (plugin.py, manifest.json, "
            "config.toml, README.md). Confined to the plugin folder and bounded "
            "in size.",
            _schema(
                {
                    "name": name_property,
                    "filename": {
                        "type": "string",
                        "enum": [
                            "plugin.py",
                            "manifest.json",
                            "config.toml",
                            "README.md",
                        ],
                        "description": "File to read (default plugin.py).",
                    },
                },
                ["name"],
            ),
            read_plugin_file,
        ),
        spec(
            "write_plugin_file",
            "Write one whitelisted file of a plugin. plugin.py is compiled "
            "before being written (a syntax error is refused), manifest.json is "
            "validated again (name, api_version, target, uses), config.toml must "
            "stay readable. Writing never activates the plugin; the validation "
            "result is returned with the test_state.",
            _schema(
                {
                    "name": name_property,
                    "filename": {
                        "type": "string",
                        "enum": [
                            "plugin.py",
                            "manifest.json",
                            "config.toml",
                            "README.md",
                        ],
                        "description": "File to write (default plugin.py).",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete new content of the file.",
                    },
                },
                ["name", "filename", "content"],
            ),
            write_plugin_file,
        ),
        spec(
            "validate_plugin",
            "Validate a plugin **without executing it**: manifest and config.toml "
            "rules, plugin.py syntax, entry_point shape. Returns ok, errors and "
            "warnings. This is the safe step before a test.",
            _schema({"name": name_property}, ["name"]),
            validate_plugin,
        ),
        spec(
            "test_plugin",
            "Run the plugin once with a brief and keyword sets. **This imports "
            "and executes the plugin code** (not sandboxed), so it requires "
            "`authorization`: the single-use token the user gets by clicking "
            "« Autoriser un test par l'agent » in Resources → Plugins. The "
            "token is bound to this plugin, its current files and these exact "
            "test parameters; it cannot be invented. Does not activate the "
            "plugin; records the tested files' fingerprint.",
            _schema(
                {
                    "name": name_property,
                    "brief": {
                        "type": "string",
                        "description": "Minimal realistic brief for the plugin.",
                    },
                    "keyword_sets": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "description": "Keyword sets; defaults to [[brief]].",
                    },
                    "languages": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "BCP 47 language codes (default: none).",
                    },
                    "authorization": {
                        "type": "string",
                        "description": (
                            "Single-use token issued by the interface "
                            "(Resources → Plugins → « Autoriser un test par "
                            "l'agent »). Never invent one: it must come from "
                            "the user."
                        ),
                    },
                },
                ["name", "authorization"],
            ),
            test_plugin,
        ),
        spec(
            "snapshot_plugin",
            "Freeze the working files of a plugin into versions/vNNNN (rollback "
            "point). Does not activate the snapshot.",
            _schema({"name": name_property}, ["name"]),
            snapshot_plugin,
        ),
        spec(
            "list_plugin_versions",
            "List snapshots of a plugin, the active version (or working files) "
            "and the test state. Activation stays a user gesture in Resources → "
            "Plugins → Versions.",
            _schema({"name": name_property}, ["name"]),
            list_plugin_versions,
        ),
    )


__all__ = ["plugin_agent_tools"]
