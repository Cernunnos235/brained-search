"""Outils locaux de l'agent d'optimisation : lire l'état réel, mesurer, écrire.

Trois familles, toutes **locales** (aucune n'est enregistrée sur l'endpoint MCP,
donc la surface publique vue par un client externe ne change pas) :

- **lecture** — :func:`effective_config` (valeur effective, provenance, bornes,
  verrous, état ``configured``/``available`` des fournisseurs, jamais une clé) et
  :func:`reference` (la référence générée depuis le code) ;
- **mesure** — :func:`recent_searches` / :func:`search_metrics`, qui lisent le
  journal des recherches (``brained_search.trace_journal``) : durées, échecs de
  page, moteurs en panne, part d'affirmations vérifiées, appels réellement
  envoyés par fournisseur, et ce que le second tour a ajouté ;
- **écriture contrôlée** — :func:`propose_config_change` (diff chiffré, bornes,
  avertissements, aucune écriture), :func:`apply_config_change` (application par
  les fonctions validées du socle, sauvegarde versionnée, relecture),
  :func:`list_config_backups` et :func:`rollback_config_change`.

Quatre garde-fous tiennent l'écriture :

1. **seules les clés modifiables** de ``PROFILE_OVERRIDE_KEYS`` passent ; les
   budgets d'étape et les verrous (``stage_caps``, ``stage_share``, ``locks``)
   restent dans le code et sont refusés ;
2. l'application passe par ``ktem.brained_search_bridge.save_profile_settings``
   (bornes et types validés par ``config.apply_profile_overrides``), jamais par
   une écriture de fichier à la main ;
3. chaque application est précédée d'une **sauvegarde versionnée** dans
   ``saves/optimization/config_history/`` et suivie d'une relecture de la valeur
   réellement obtenue ;
4. une application dont le ``change_id`` ne correspond plus à la configuration
   courante est refusée (quelqu'un a changé les réglages entre-temps), et une
   hausse de coût (appels fournisseurs) exige un accord explicite. Activer un
   fournisseur payant n'est pas un réglage de profil : cela reste un geste dans
   l'interface.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from brained_search import settings_reference, trace_journal
from brained_search.config import (
    PROFILE_OVERRIDE_KEYS,
    PROFILE_TOOLS,
    PROFILES,
    BrainedSearchConfig,
    resolve_profile,
)
from brained_search.mcp_local import ToolSpec

from . import brained_search_bridge as bridge
from . import saves
from .brained_search_tools import LocalTool

#: Nombre de recherches rendues par défaut (borne de sortie pour un modèle).
DEFAULT_TRACE_LIMIT = 10

#: Longueur maximale d'une réponse d'outil (un modèle n'a pas besoin de plus).
MAX_TOOL_CHARS = 24_000

#: Sous-dossier des sauvegardes de configuration appliquées.
CONFIG_HISTORY_DIRNAME = "config_history"

#: Nombre de sauvegardes de configuration conservées.
CONFIG_HISTORY_MAX = 40

#: Réglages dont la **hausse** augmente le nombre d'appels aux fournisseurs,
#: donc la facture quand un fournisseur à quota ou payant est configuré.
COST_KEYS = (
    "results_per_query",
    "max_keyword_sets",
    "query_variants",
    "max_urls",
    "reserve_urls",
)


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
    """Surcharges appliquées, **par clé de profil** (``balanced``, …).

    Le fichier parle noms d'outils (``brained_search``) : sans traduction, la
    provenance d'une valeur venue du fichier serait annoncée comme ``profil``
    au lieu de ``surcharge``.
    """
    try:
        payload = bridge.load_profile_settings()
    except Exception:  # noqa: BLE001 - un fichier illisible ne doit rien casser
        return {}
    profiles = payload.get("profiles") if isinstance(payload, dict) else None
    if not isinstance(profiles, dict):
        return {}
    return {
        resolve_profile(str(name)): dict(values)
        for name, values in profiles.items()
        if isinstance(values, dict)
    }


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
                    key: row[key]
                    for key in ("value", "source", "editable", "bounds", "pending")
                    if key in row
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


# ---------------------------------------------------------------------------
# Écriture contrôlée des réglages (cycle propose → applique → relis → rollback)
# ---------------------------------------------------------------------------
def history_dir() -> Path:
    """Sauvegardes versionnées des configurations appliquées."""
    return saves.kind_dir("optimization") / CONFIG_HISTORY_DIRNAME


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _profiles_file_sha() -> str:
    """Empreinte du fichier de réglages (``absent`` s'il n'existe pas).

    C'est la détection de conflit : si cette empreinte change entre la
    proposition et l'application (ou avant un retour arrière), quelqu'un a
    touché aux réglages et l'écriture est refusée.
    """
    try:
        return hashlib.sha256(bridge.profile_settings_path().read_bytes()).hexdigest()
    except FileNotFoundError:
        return "absent"


def _history() -> list[dict[str, Any]]:
    """Sauvegardes présentes, de la plus récente à la plus ancienne."""
    records: list[dict[str, Any]] = []
    directory = history_dir()
    if not directory.is_dir():
        return records
    for path in sorted(directory.glob("v*.json"), reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _write_history(record: dict[str, Any]) -> Path:
    """Écrit une sauvegarde et élague les plus anciennes."""
    directory = history_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record['version']}.json"
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    versions = sorted(
        (item for item in directory.glob("v*.json")),
        key=lambda item: item.name,
    )
    for stale in versions[:-CONFIG_HISTORY_MAX]:
        try:
            stale.unlink()
        except OSError:
            pass
    return path


def _coerce(name: str, value: Any, rule: tuple[str, float, float]) -> tuple[Any, str]:
    """Valeur validée pour une clé modifiable, ou un refus expliqué.

    Même règle que :func:`brained_search.config.apply_profile_overrides` (types
    et bornes), avec un message lisible en plus : un booléen n'accepte que
    ``true``/``false``/0/1, pas la chaîne ``"false"`` qui vaut ``True`` en
    Python.
    """
    kind, low, high = rule
    try:
        if kind == "bool":
            if isinstance(value, bool):
                clean: Any = value
            elif isinstance(value, int) and value in (0, 1):
                clean = bool(value)
            elif isinstance(value, str) and value.strip().lower() in (
                "true",
                "false",
                "oui",
                "non",
                "1",
                "0",
            ):
                clean = value.strip().lower() in ("true", "oui", "1")
            else:
                return None, f"{name}: booléen attendu (true ou false)"
        elif kind == "int":
            clean = int(value)
        else:
            clean = float(value)
    except (TypeError, ValueError):
        return None, f"{name}: {kind} attendu, reçu {value!r}"
    if not low <= clean <= high:
        return (
            None,
            f"{name}: {clean} hors bornes ({settings_reference._number(low)} – "
            f"{settings_reference._number(high)})",
        )
    return clean, ""


def _validate(profile: str, changes: dict[str, Any]) -> tuple[str, dict, list[str]]:
    """Profil résolu, valeurs nettoyées, et refus (jamais d'écriture ici)."""
    key = resolve_profile(str(profile or ""))
    if key not in PROFILES:
        return key, {}, [f"profil inconnu : `{profile}`"]
    if not isinstance(changes, dict) or not changes:
        return key, {}, ["`changes` doit être un objet non vide {réglage: valeur}"]
    clean: dict[str, Any] = {}
    refused: list[str] = []
    for name, value in changes.items():
        name = str(name)
        if name in settings_reference.CODE_ONLY_KEYS:
            refused.append(
                f"{name}: non modifiable — le découpage des étapes vit dans le code"
            )
            continue
        rule = PROFILE_OVERRIDE_KEYS.get(name)
        if rule is None:
            refused.append(f"{name}: réglage inconnu ou non modifiable")
            continue
        coerced, error = _coerce(name, value, rule)
        if error:
            refused.append(error)
            continue
        clean[name] = coerced
    return key, clean, refused


def _current(key: str, name: str) -> Any:
    """Valeur effective actuelle d'un réglage de profil."""
    return (settings_reference.effective_profile(key)["values"].get(name) or {}).get(
        "value"
    )


def _paid_configured() -> list[str]:
    """Fournisseurs facturés réellement configurés (nom seul, jamais la clé)."""
    config = BrainedSearchConfig()
    names = []
    for item in settings_reference.PROVIDERS:
        if item["cost"] != "paid" or not item.get("key_attr"):
            continue
        if str(getattr(config, str(item["key_attr"]), "") or "").strip():
            names.append(item["name"])
    return names


def propose_config_change(
    profile: str, changes: dict[str, Any], objective: str = ""
) -> dict[str, Any]:
    """Diff chiffré d'un changement de profil — **aucune écriture**.

    Rend la valeur avant/après, les bornes, les avertissements (plusieurs
    leviers à la fois, hausse de coût, deadline raccourcie, contexte élargi
    sans garantie de citation) et un ``change_id`` qui lie la proposition à
    l'empreinte de la configuration courante. C'est cet identifiant qui rend
    une application différée sûre : si les réglages changent entre-temps, il ne
    correspond plus et l'écriture est refusée.
    """
    key, clean, refused = _validate(profile, changes)
    if refused:
        return {
            "ok": False,
            "refused": refused,
            "hint": (
                "Seules les clés modifiables de `PROFILE_OVERRIDE_KEYS` "
                "s'appliquent ; `effective_config` donne les bornes."
            ),
        }
    if not clean:
        return {"ok": False, "refused": ["aucun changement à proposer"]}

    diff: dict[str, Any] = {}
    unchanged: dict[str, Any] = {}
    warnings: list[str] = []
    cost_rise: list[str] = []
    for name, after in clean.items():
        before = _current(key, name)
        rule = PROFILE_OVERRIDE_KEYS[name]
        if before == after:
            unchanged[name] = after
            continue
        diff[name] = {
            "before": before,
            "after": after,
            "bounds": (
                f"{settings_reference._number(rule[1])} – "
                f"{settings_reference._number(rule[2])}"
            ),
        }
        try:
            if name in COST_KEYS and after > before:
                cost_rise.append(name)
            if name in ("max_passages", "max_tokens", "rag_top_k") and after > before:
                warnings.append(
                    f"{name} augmente le contexte de synthèse sans garantir que "
                    "davantage de passages seront cités"
                )
            if name == "deadline_s" and after < before:
                warnings.append(
                    "deadline_s raccourcie : une étape coupée transforme la "
                    "réponse en `partial_errors` (échec visible, pas un gain)"
                )
        except TypeError:  # pragma: no cover - valeurs non comparables
            pass
    if not diff:
        return {
            "ok": False,
            "refused": ["les valeurs proposées sont déjà en place"],
            "unchanged": unchanged,
        }
    if len(diff) > 1:
        warnings.append(
            f"{len(diff)} réglages changent à la fois : le gain ne sera pas "
            "attribuable. Un levier principal par expérience."
        )
    paid = _paid_configured()
    if cost_rise and paid:
        warnings.append(
            "hausse d'appels fournisseurs ("
            + ", ".join(cost_rise)
            + ") alors que des fournisseurs facturés sont configurés ("
            + ", ".join(paid)
            + ") : le coût en crédits est **inconnu**, seuls les appels sont "
            "comptés"
        )
    payload = json.dumps(
        {"profile": key, "changes": diff, "config": bridge.configuration_fingerprint()},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    change_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return {
        "ok": True,
        "change_id": change_id,
        "profile": key,
        "tool": PROFILE_TOOLS.get(key, ""),
        "objective": str(objective or ""),
        "diff": diff,
        "unchanged": unchanged,
        "warnings": warnings,
        "cost_rise": cost_rise,
        "paid_configured": paid,
        "settings_fingerprint": settings_reference.settings_fingerprint(),
        "config_fingerprint": bridge.configuration_fingerprint(),
        "profiles_file_sha": _profiles_file_sha(),
        "hint": (
            "Applique avec `apply_config_change` et le même `change_id`. Sauvegarde "
            "d'abord un run (`save_run`) : c'est la trace de la ligne de base."
        ),
    }


def apply_config_change(
    profile: str,
    changes: dict[str, Any],
    change_id: str,
    reason: str = "",
    accept_cost_increase: bool = False,
) -> dict[str, Any]:
    """Applique un changement **déjà proposé**, par les fonctions validées.

    Refus explicites : réglage non modifiable ou hors bornes, ``change_id``
    périmé (la configuration a changé depuis la proposition), hausse de coût
    sans accord. Une sauvegarde versionnée est écrite **avant** l'écriture, et
    la valeur réellement obtenue est relue après.
    """
    proposal = propose_config_change(profile, changes, objective=reason)
    if not proposal.get("ok"):
        return {"ok": False, "refused": proposal.get("refused"), "applied": False}
    wanted = str(change_id or "").strip()
    if not wanted:
        return {
            "ok": False,
            "applied": False,
            "refused": ["`change_id` requis : appelle `propose_config_change` d'abord"],
        }
    if wanted != proposal["change_id"]:
        return {
            "ok": False,
            "applied": False,
            "refused": [
                "change_id périmé : la configuration a changé depuis la "
                "proposition. Relis `effective_config` et repropose."
            ],
        }
    if (
        proposal["cost_rise"]
        and proposal["paid_configured"]
        and not (accept_cost_increase)
    ):
        return {
            "ok": False,
            "applied": False,
            "refused": [
                "hausse d'appels fournisseurs alors que des fournisseurs "
                "facturés sont configurés : repasse avec "
                "`accept_cost_increase: true` après l'accord de l'utilisateur"
            ],
            "cost_rise": proposal["cost_rise"],
            "paid_configured": proposal["paid_configured"],
        }

    key = proposal["profile"]
    payload_before = bridge.load_profile_settings()
    version = _next_version()
    record = {
        "version": version,
        "at": _now(),
        "kind": "apply",
        "profile": key,
        "tool": PROFILE_TOOLS.get(key, ""),
        "diff": proposal["diff"],
        "reason": str(reason or "")[:500],
        "config_fingerprint_before": proposal["config_fingerprint"],
        "profiles_file_sha_before": proposal["profiles_file_sha"],
        "profiles_file_before": payload_before,
        "applied": False,
    }
    _write_history(record)

    path, rejected = bridge.save_profile_settings(
        None, {PROFILE_TOOLS.get(key, key): dict(changes)}
    )
    reread = {
        name: {
            "requested": row["after"],
            "effective": _current(key, name),
            "matched": _current(key, name) == row["after"],
        }
        for name, row in proposal["diff"].items()
    }
    record.update(
        applied=not rejected,
        rejected=rejected,
        reread=reread,
        profiles_file=str(path),
        profiles_file_sha_after=_profiles_file_sha(),
        config_fingerprint_after=bridge.configuration_fingerprint(),
    )
    _write_history(record)
    return {
        "ok": not rejected and all(row["matched"] for row in reread.values()),
        "applied": not rejected,
        "profile": key,
        "tool": PROFILE_TOOLS.get(key, ""),
        "diff": proposal["diff"],
        "rejected": rejected,
        "reread": reread,
        "backup": version,
        "profiles_file": str(path),
        "warnings": proposal["warnings"],
        "next": (
            "Mesure maintenant avec `search_metrics` sur des requêtes comparables "
            "et la même empreinte. En cas de régression : "
            f"`rollback_config_change` avec `version='{version}'`."
        ),
    }


def _next_version() -> str:
    """Identifiant de version suivant (``vNNNN``, jamais réutilisé)."""
    numbers = []
    for record in _history():
        version = str(record.get("version") or "")
        if version.startswith("v") and version[1:].isdigit():
            numbers.append(int(version[1:]))
    return f"v{max(numbers, default=0) + 1:04d}"


def list_config_backups() -> dict[str, Any]:
    """Sauvegardes de configuration appliquées (la plus récente d'abord)."""
    records = _history()
    return {
        "count": len(records),
        "directory": str(history_dir()),
        "backups": [
            {
                "version": record.get("version"),
                "at": record.get("at"),
                "profile": record.get("profile"),
                "tool": record.get("tool"),
                "reason": record.get("reason"),
                "diff": record.get("diff"),
                "applied": record.get("applied"),
                "profiles_file_sha_after": record.get("profiles_file_sha_after"),
            }
            for record in records
        ],
    }


def rollback_config_change(version: str, force: bool = False) -> dict[str, Any]:
    """Remet les valeurs d'avant une application, en refusant d'écraser autrui.

    Les réglages de la version visée sont réappliqués par le chemin validé
    (``save_profile_settings``). Si le fichier de réglages a changé depuis la
    dernière action connue — par exemple quelqu'un a bougé un curseur dans
    l'interface — le retour arrière est refusé : ``force`` n'est pas un confort,
    c'est un écrasement, et il faut le demander explicitement.
    """
    wanted = str(version or "").strip()
    records = _history()
    target = next((item for item in records if item.get("version") == wanted), None)
    if target is None:
        return {
            "ok": False,
            "refused": [f"sauvegarde `{wanted}` introuvable"],
            "available": [item.get("version") for item in records],
        }
    latest = records[0] if records else {}
    expected = str(latest.get("profiles_file_sha_after") or "")
    current = _profiles_file_sha()
    if not force and expected and current != expected:
        return {
            "ok": False,
            "refused": [
                "les réglages ont changé depuis la dernière application "
                "(interface ou autre agent) : relis `effective_config` avant de "
                "revenir en arrière, ou force explicitement"
            ],
            "profiles_file_sha": current,
            "expected": expected,
        }
    restore = {
        name: row["before"]
        for name, row in (target.get("diff") or {}).items()
        if row.get("before") is not None
    }
    if not restore:
        return {"ok": False, "refused": ["rien à restaurer dans cette sauvegarde"]}
    key = str(target.get("profile") or "")
    payload_before = bridge.load_profile_settings()
    record = {
        "version": _next_version(),
        "at": _now(),
        "kind": "rollback",
        "profile": key,
        "tool": PROFILE_TOOLS.get(key, ""),
        "restores": wanted,
        "diff": restore,
        "profiles_file_before": payload_before,
        "profiles_file_sha_before": current,
        "applied": False,
    }
    _write_history(record)
    path, rejected = bridge.save_profile_settings(
        None, {PROFILE_TOOLS.get(key, key): restore}
    )
    reread = {
        name: {"restored": value, "effective": _current(key, name)}
        for name, value in restore.items()
    }
    matched = all(row["effective"] == row["restored"] for row in reread.values())
    record.update(
        applied=not rejected,
        rejected=rejected,
        reread=reread,
        profiles_file=str(path),
        profiles_file_sha_after=_profiles_file_sha(),
    )
    _write_history(record)
    return {
        "ok": not rejected and matched,
        "applied": not rejected,
        "profile": key,
        "restored_from": wanted,
        "rejected": rejected,
        "reread": reread,
        "backup": record["version"],
        "hint": (
            "La valeur d'avant est réécrite comme surcharge explicite : elle est "
            "effective à l'identique, mais sa provenance devient `surcharge`."
        ),
    }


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
    """Les huit outils de l'agent : quatre de lecture, quatre d'écriture."""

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

    def propose(arguments: dict) -> str:
        return _json(
            propose_config_change(
                str(arguments.get("profile") or ""),
                arguments.get("changes") or {},
                objective=str(arguments.get("objective") or ""),
            )
        )

    def apply(arguments: dict) -> str:
        return _json(
            apply_config_change(
                str(arguments.get("profile") or ""),
                arguments.get("changes") or {},
                str(arguments.get("change_id") or ""),
                reason=str(arguments.get("reason") or ""),
                accept_cost_increase=bool(arguments.get("accept_cost_increase")),
            )
        )

    def backups(arguments: dict) -> str:
        return _json(list_config_backups())

    def rollback(arguments: dict) -> str:
        return _json(
            rollback_config_change(
                str(arguments.get("version") or ""),
                force=bool(arguments.get("force")),
            )
        )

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
        spec(
            "propose_config_change",
            "Compute the **chiffré** diff of a profile change: before/after, "
            "bounds, warnings (several levers at once, cost increase, shortened "
            "deadline, wider context without more citations) and a `change_id` "
            "bound to the current configuration. Writes nothing. Only the keys "
            "listed as editable in `effective_config` are accepted.",
            {
                "type": "object",
                "properties": {
                    "profile": {
                        "type": "string",
                        "description": (
                            "`fast`, `balanced`, `extended` (or a tool name / "
                            "legacy alias)."
                        ),
                    },
                    "changes": {
                        "type": "object",
                        "description": "{setting: new value}, e.g. max_urls: 10.",
                    },
                    "objective": {
                        "type": "string",
                        "description": "The measurable goal this change serves.",
                    },
                },
                "required": ["profile", "changes"],
            },
            propose,
        ),
        spec(
            "apply_config_change",
            "Apply a **proposed** change through the validated path: bounds and "
            "types are checked again, the settings file is backed up under "
            "saves/optimization/config_history/ before writing, and the value "
            "actually obtained is re-read. Refused when `change_id` is stale (the "
            "configuration changed meanwhile) or when provider calls rise while a "
            "paid provider is configured (then pass `accept_cost_increase: true`). "
            "Enabling a paid provider stays a gesture in the interface.",
            {
                "type": "object",
                "properties": {
                    "profile": {"type": "string", "description": "Profile key."},
                    "changes": {
                        "type": "object",
                        "description": "Same object as proposed.",
                    },
                    "change_id": {
                        "type": "string",
                        "description": (
                            "`change_id` returned by `propose_config_change`."
                        ),
                    },
                    "reason": {
                        "type": "string",
                        "description": "Why this change, stored with the backup.",
                    },
                    "accept_cost_increase": {
                        "type": "boolean",
                        "description": (
                            "true only after the user agreed to a higher number "
                            "of provider calls while a paid provider is configured."
                        ),
                    },
                },
                "required": ["profile", "changes", "change_id"],
            },
            apply,
        ),
        spec(
            "list_config_backups",
            "List the versioned configuration backups (newest first): version, "
            "date, profile, diff, reason, whether it was applied, and the "
            "settings-file fingerprint after it. Use a version with "
            "`rollback_config_change`.",
            {"type": "object", "properties": {}, "required": []},
            backups,
        ),
        spec(
            "rollback_config_change",
            "Restore the values from before a given backup, through the validated "
            "write path. Refused when the settings changed since the last known "
            "action (someone touched the interface): re-read `effective_config` "
            "instead, or force explicitly.",
            {
                "type": "object",
                "properties": {
                    "version": {
                        "type": "string",
                        "description": "Backup version, e.g. `v0003`.",
                    },
                    "force": {
                        "type": "boolean",
                        "description": (
                            "Overwrite settings changed by someone else. Only on "
                            "an explicit user request."
                        ),
                    },
                },
                "required": ["version"],
            },
            rollback,
        ),
    )


__all__ = [
    "CONFIG_HISTORY_DIRNAME",
    "CONFIG_HISTORY_MAX",
    "COST_KEYS",
    "DEFAULT_TRACE_LIMIT",
    "apply_config_change",
    "effective_config",
    "history_dir",
    "journal",
    "journal_path",
    "list_config_backups",
    "optimizer_local_tools",
    "propose_config_change",
    "recent_searches",
    "reference",
    "rollback_config_change",
    "search_metrics",
]
