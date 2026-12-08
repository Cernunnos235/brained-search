"""Outils locaux de l'agent d'optimisation : voir l'état réel et les mesures.

L'agent d'optimisation ne peut pas optimiser ce qu'il ne lit pas. Deux choses
lui manquaient, et ce module les lui donne — en **lecture seule** :

- :func:`effective_config` — la configuration **réellement** appliquée (profil,
  surcharges du fichier, environnement, verrous, budgets d'étape), avec la
  provenance de chaque valeur et l'état ``configured`` des fournisseurs. Les
  clés d'API ne sortent jamais : seulement leur présence.
- :func:`recent_searches` / :func:`search_metrics` — le journal des recherches
  (une ligne compacte par recherche, voir ``brained_search.trace_journal``) :
  durées, échecs de page, moteurs en panne, part d'affirmations vérifiées,
  appels réellement envoyés par fournisseur, et ce que le second tour a ajouté.

Ces outils sont **locaux** (comme ceux des runs) : ils ne sont pas enregistrés
sur l'endpoint MCP, donc ils ne changent pas la surface publique vue par un
client externe, et ils ne peuvent rien écrire.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from brained_search import settings_reference, trace_journal
from brained_search.config import BrainedSearchConfig
from brained_search.mcp_local import ToolSpec

from . import brained_search_bridge as bridge
from . import saves
from .brained_search_tools import LocalTool

#: Nombre de recherches rendues par défaut (borne de sortie pour un modèle).
DEFAULT_TRACE_LIMIT = 10

#: Longueur maximale d'une réponse d'outil (un modèle n'a pas besoin de plus).
MAX_TOOL_CHARS = 24_000


def journal_path() -> Path:
    """Journal des recherches de l'application : ``saves/optimization/``.

    Il vit à côté des runs enregistrés : un run cite l'empreinte de
    configuration et les recherches de la même période, donc les comparer ne
    demande pas de chercher ailleurs.
    """
    return saves.kind_dir("optimization") / trace_journal.JOURNAL_FILE_NAME


def journal() -> trace_journal.TraceJournal:
    """Journal borné de l'application (lecture des métriques)."""
    return trace_journal.TraceJournal(journal_path(), trace_journal.DEFAULT_MAX_RECORDS)


def _json(value: Any) -> str:
    """Charge utile d'un outil local, bornée."""
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    return text if len(text) <= MAX_TOOL_CHARS else text[: MAX_TOOL_CHARS - 1] + "…"


def _profile_overrides() -> dict[str, Any]:
    """Contenu du fichier de profils appliqué par l'application (clé → valeurs)."""
    try:
        payload = bridge.load_profile_settings()
    except Exception:  # noqa: BLE001 - un fichier illisible ne doit rien casser
        return {}
    profiles = payload.get("profiles") if isinstance(payload, dict) else None
    return profiles if isinstance(profiles, dict) else {}


def _provider_states(config: BrainedSearchConfig) -> list[dict[str, Any]]:
    """État de chaque fournisseur : configuré **ou non**, jamais la clé.

    ``configured`` dit seulement si la valeur est présente et non vide. Un
    fournisseur à clé facultative (Keenable, OpenAlex, Semantic Scholar) reste
    utilisable sans clé : ``available`` le dit, ``configured`` non.
    """
    states: list[dict[str, Any]] = []
    for item in settings_reference.PROVIDERS:
        attr = str(item.get("key_attr") or "")
        key_value = str(getattr(config, attr, "") or "") if attr else ""
        enabled_attr = f"{item['name']}_enabled"
        enabled = getattr(config, enabled_attr, None)
        if item["name"] == "searxng":
            available = bool(str(getattr(config, "searxng_url", "") or "").strip())
            configured = available
        elif item["name"] == "jina":
            available = bool(key_value)
            configured = available
        elif item["cost"] == "free" and not attr:
            available = True
            configured = True
        else:
            configured = bool(key_value)
            available = configured or item["name"] in _FREE_WITHOUT_KEY
        row: dict[str, Any] = {
            "name": item["name"],
            "env": item["env"],
            "cost": item["cost"],
            "role": item["role"],
            "configured": configured,
            "available": available,
        }
        if enabled is not None:
            row["enabled_by_config"] = bool(enabled)
        if item["name"] == "brightdata":
            row["zone_configured"] = bool(
                str(getattr(config, "brightdata_zone", "") or "").strip()
            )
        states.append(row)
    return states


#: Fournisseurs qui répondent sans clé : leur ``configured`` est faux et leur
#: ``available`` vrai. C'est la différence entre « rien à configurer » et
#: « configuré ».
_FREE_WITHOUT_KEY = ("keenable", "openalex", "semantic_scholar")


def _runtime_values(config: BrainedSearchConfig) -> dict[str, Any]:
    """Réglages d'exécution (scraping, plafonds, caches), sans secret."""
    values: dict[str, Any] = {}
    for item in settings_reference.RUNTIME_SETTINGS:
        value = getattr(config, str(item["attr"]), None)
        if isinstance(value, (int, float, bool, str)) or value is None:
            values[item["name"]] = value
    values["use_jina_fallback"] = bool(str(getattr(config, "jina_api_key", "") or ""))
    return values


def effective_config() -> dict[str, Any]:
    """Configuration effective, provenance comprise, **sans aucune clé**.

    ``source`` vaut ``surcharge`` quand la valeur vient de ``profiles.json``
    (modifiable, appliquée par l'application) et ``profil`` sinon. Les clés
    ``code_only`` (budgets d'étape, verrous) ne sont pas modifiables : elles
    décrivent le pipeline.
    """
    overrides = _profile_overrides()
    config = BrainedSearchConfig()
    profiles: dict[str, Any] = {}
    for profile in settings_reference.PROFILES:
        effective = settings_reference.effective_profile(profile, overrides)
        profiles[profile] = {
            "tool": effective["tool"],
            "values": {
                name: {
                    "value": row["value"],
                    "source": row["source"],
                    "editable": row["editable"],
                    "bounds": row["bounds"],
                }
                for name, row in effective["values"].items()
            },
            "code_only": effective["code_only"],
            "rejected_overrides": effective["rejected_overrides"],
            "fingerprint": effective["fingerprint"],
        }
    return {
        "settings_fingerprint": settings_reference.settings_fingerprint(),
        "config_fingerprint": bridge.configuration_fingerprint(),
        "profiles_file": str(bridge.profile_settings_path()),
        "profiles": profiles,
        "overrides_applied": sorted(overrides),
        "request_options": settings_reference.request_settings_catalog(),
        "runtime": _runtime_values(config),
        "providers": _provider_states(config),
        "quota_mode": getattr(config, "quota_mode", ""),
        "journal": str(journal_path()),
        "notes": [
            "Aucune valeur secrète n'est rendue : `configured` dit seulement si "
            "une clé est présente.",
            "`code_only` (budgets d'étape, verrous) n'est pas modifiable.",
            "Une valeur `source: surcharge` vient de profiles.json et s'applique "
            "à la recherche suivante.",
        ],
    }


def reference(section: str = "") -> str:
    """Référence des réglages, générée depuis le code (Markdown).

    ``section`` filtre grossièrement : ``profils``, ``requete``, ``fournisseurs``
    ou ``execution`` ; vide rend le document entier.
    """
    markdown = settings_reference.render_markdown()
    wanted = str(section or "").strip().lower()
    if not wanted:
        return markdown
    headings = {
        "profils": ("## Profil",),
        "requete": ("## Options de requête",),
        "fournisseurs": ("## Fournisseurs",),
        "execution": ("## Réglages d'exécution",),
    }
    matched = headings.get(wanted)
    if not matched:
        raise ValueError(
            "`section` vaut `profils`, `requete`, `fournisseurs`, `execution` "
            "ou vide (document entier)."
        )
    kept: list[str] = []
    keep = False
    for line in markdown.splitlines():
        if line.startswith("## "):
            keep = line.startswith(matched)
        if keep:
            kept.append(line)
    return "\n".join(kept) or markdown


def recent_searches(limit: int = DEFAULT_TRACE_LIMIT) -> dict[str, Any]:
    """Dernières recherches journalisées (métadonnées seulement)."""
    bounded = max(1, min(int(limit or DEFAULT_TRACE_LIMIT), 50))
    records = journal().records(bounded)
    return {
        "count": len(records),
        "journal": str(journal_path()),
        "searches": records,
        "hint": (
            "Aucun brief, extrait ni réponse n'est journalisé : seulement des "
            "compteurs, des durées et des statuts."
        )
        if not records
        else "Les plus récentes d'abord.",
    }


def search_metrics(limit: int = 200) -> dict[str, Any]:
    """Agrégats du journal : médiane et p90 des durées, échecs, vérifications.

    C'est la ligne de base du réglage actuel : sans elle, un écart entre deux
    configurations ne peut pas être distingué du bruit des moteurs.
    """
    bounded = max(1, min(int(limit or 200), trace_journal.DEFAULT_MAX_RECORDS))
    summary = journal().summary(bounded)
    summary["settings_fingerprint"] = settings_reference.settings_fingerprint()
    summary["config_fingerprint"] = bridge.configuration_fingerprint()
    summary["hint"] = (
        "Compare deux périodes de même empreinte : une empreinte différente "
        "signifie que la configuration a changé entre les deux mesures."
    )
    return summary


def optimizer_local_tools() -> tuple[LocalTool, ...]:
    """Les quatre outils de lecture offerts à l'agent d'optimisation."""

    def spec(
        name: str,
        description: str,
        parameters: dict,
        handler,
    ) -> LocalTool:
        return LocalTool(
            spec=ToolSpec(name=name, description=description, parameters=parameters),
            handler=handler,
        )

    def effective(arguments: dict) -> str:
        return _json(effective_config())

    def settings_doc(arguments: dict) -> str:
        return reference(str(arguments.get("section") or ""))

    def traces(arguments: dict) -> str:
        return _json(
            recent_searches(int(arguments.get("limit") or DEFAULT_TRACE_LIMIT))
        )

    def metrics(arguments: dict) -> str:
        return _json(search_metrics(int(arguments.get("limit") or 200)))

    return (
        spec(
            "effective_config",
            "Read the **effective** search configuration: every profile setting "
            "with its value, provenance (file override or profile), bounds and "
            "editability, the code-only stage budgets and locks, the request "
            "options, the runtime settings, and each provider's "
            "`configured`/`available` state. No API key value is ever returned.",
            {"type": "object", "properties": {}, "required": []},
            effective,
        ),
        spec(
            "settings_reference",
            "Generated reference of every search setting (profiles, request "
            "options, providers, runtime). Read it instead of recalling a list: "
            "it is rendered from the code.",
            {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "description": (
                            "`profils`, `requete`, `fournisseurs`, `execution`, "
                            "or empty for the whole document."
                        ),
                    }
                },
                "required": [],
            },
            settings_doc,
        ),
        spec(
            "recent_searches",
            "Last journalised searches: profile, configuration fingerprint, "
            "duration, stage times, providers, per-provider call counts, URL and "
            "page counters, engines failed, claim verification counts, partial "
            "errors, and the first/second pass snapshot. Metadata only.",
            {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": f"1–50 (default {DEFAULT_TRACE_LIMIT}).",
                    }
                },
                "required": [],
            },
            traces,
        ),
        spec(
            "search_metrics",
            "Aggregates of the search journal over the last N searches: duration "
            "min/median/p90/max, page-failure ratio, verified-claims ratio, "
            "per-provider calls, second-pass count. This is the baseline of the "
            "**current** settings: measure it before claiming a gain.",
            {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Number of searches to aggregate (default 200).",
                    }
                },
                "required": [],
            },
            metrics,
        ),
    )


__all__ = [
    "DEFAULT_TRACE_LIMIT",
    "effective_config",
    "journal",
    "journal_path",
    "optimizer_local_tools",
    "recent_searches",
    "reference",
    "search_metrics",
]
