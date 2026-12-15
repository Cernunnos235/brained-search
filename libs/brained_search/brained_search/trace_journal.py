"""Journal local des recherches : ce que la trace ne gardait pas.

L'orchestrateur remplit un objet :class:`~brained_search.models.Trace` par
recherche, puis le perd : il n'y a aucun historique, donc aucune distribution à
comparer. Sans historique, un « gain » ne se prouve pas — c'est la principale
lacune de l'agent d'optimisation.

Ce module écrit **une ligne compacte par recherche** dans un fichier JSONL
borné (:class:`TraceJournal`) et construit cette ligne depuis un
:class:`~brained_search.models.SearchResult` (:func:`build_record`).

Deux règles tenues ici :

- **des métadonnées, pas des contenus** : ni brief, ni extraits, ni réponse, ni
  affirmations. On garde des compteurs, des durées, des statuts, le profil, la
  langue, les catégories et l'empreinte de configuration ;
- **les deux tours séparés** : la seconde synthèse remplace la première, et la
  trace ne conserve alors que le second tour. Le journal garde l'instantané du
  premier (``first_pass``) à côté de celui du second (``second_pass``).
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

#: Nom du fichier par défaut, sous ``<données>/optimization/``.
JOURNAL_FILE_NAME = "search_traces.jsonl"

#: Nombre de lignes conservées par défaut (rotation : les plus anciennes
#: partent). 400 recherches suffisent à une distribution ; au-delà, le fichier
#: grossit sans rien apprendre de plus.
DEFAULT_MAX_RECORDS = 400

#: Longueur maximale d'un message d'erreur conservé.
ERROR_CHARS = 200

_VERIFICATIONS = ("verified", "unverified", "uncheckable", "not_checked")

_LOCK = threading.Lock()


def _claim_counts(result: Any) -> dict[str, int]:
    """Répartition des affirmations par état de vérification (compteurs)."""
    counts = {name: 0 for name in _VERIFICATIONS}
    for claim in getattr(result, "claims", None) or []:
        state = str(getattr(claim, "verification", "not_checked") or "not_checked")
        counts[state if state in counts else "not_checked"] += 1
    counts["total"] = sum(counts[name] for name in _VERIFICATIONS)
    return counts


def _errors(result: Any) -> list[dict[str, str]]:
    """Erreurs partielles normalisées, bornées, sans secret."""
    out: list[dict[str, str]] = []
    for error in getattr(result, "partial_errors", None) or []:
        out.append(
            {
                "stage": str(getattr(error, "stage", "") or "")[:40],
                "target": str(getattr(error, "target", "") or "")[:120],
                "error": " ".join(str(getattr(error, "error", "") or "").split())[
                    :ERROR_CHARS
                ],
            }
        )
    return out


def _memory_meta(trace: Any) -> dict[str, Any]:
    """Métadonnées de mémoire : **des compteurs, jamais des URL ni du texte**.

    ``trace.memory`` garde ce que la mémoire a apporté (``urls_from_memory``
    est une liste d'URL) et son écriture après réponse (``wrote.origin`` est
    du texte). Rien de tout cela n'a sa place dans le journal : seuls les
    compteurs, durées et statuts y entrent — une URL de souvenir est un
    contenu, pas une métrique.
    """
    memory = dict(getattr(trace, "memory", None) or {}) if trace is not None else {}
    raw_wrote = memory.get("wrote")
    wrote: dict[str, Any] = raw_wrote if isinstance(raw_wrote, dict) else {}
    return {
        "enabled": bool(memory.get("enabled")),
        "recall_ms": memory.get("recall_ms"),
        "hits": memory.get("hits"),
        "urls_from_memory": len(memory.get("urls_from_memory") or []),
        "impasses_skipped": memory.get("impasses_skipped"),
        "wrote": {
            key: wrote.get(key)
            for key in ("enabled", "submitted", "entries", "urls_ok", "urls_failed")
            if key in wrote
        },
    }


def _selection(trace: Any) -> dict[str, Any]:
    """Route de la présélection, délai accordé, et mesures du modèle.

    Recopiés depuis ``trace.selection`` (écrit par l'orchestrateur) : sans eux,
    une recherche qui a rendu deux URL faute de modèle ressemble à une
    recherche qui a jugé deux URL suffisantes. ``cached``, ``fallback_reason``,
    ``model_count`` et ``overlap_with_rules`` disent *pourquoi* le modèle n'a
    pas fourni la sélection et ce qu'il apportait — des compteurs et des codes,
    jamais du contenu.
    """
    selection = (
        dict(getattr(trace, "selection", None) or {}) if trace is not None else {}
    )
    overlap = selection.get("overlap_with_rules")
    return {
        "route": str(selection.get("route") or ""),
        "used_fallback": bool(selection.get("used_fallback")),
        "timeout_s": selection.get("timeout_s"),
        "cached": bool(selection.get("cached")),
        "fallback_reason": str(selection.get("fallback_reason") or ""),
        "model_count": int(selection.get("model_count") or 0),
        "overlap_with_rules": None if overlap is None else float(overlap),
    }


def build_record(
    result: Any,
    *,
    profile: str = "",
    config_fingerprint: str = "",
    provider_calls: Optional[dict] = None,
    first_pass: Optional[dict] = None,
    quota_mode: str = "",
    lang: Optional[list[str]] = None,
    categories: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Ligne de journal d'une recherche : des compteurs, jamais du contenu.

    ``first_pass`` est l'instantané pris **avant** la seconde synthèse (tokens,
    étapes, nombre d'affirmations vérifiées du premier tour) : c'est la seule
    façon de savoir si le second tour a vraiment apporté quelque chose.
    ``provider_calls`` vient de :func:`brained_search.usage.delta` : appels
    réellement envoyés par fournisseur, échecs et durée cumulée.
    """
    # import tardif : ``config`` importe ce module, et ``models`` importe
    # ``categories``, qui importe ``config`` — un import en tête fermerait le
    # cycle avant que ``config`` n'existe.
    from .models import rejection_reasons

    trace = getattr(result, "trace", None)
    request = getattr(result, "request", None) or {}
    settings_echo = request.get("settings") if isinstance(request, dict) else None
    tokens = dict(getattr(trace, "tokens", None) or {}) if trace is not None else {}
    second_pass = tokens.get("second_pass")
    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "search_id": str(getattr(result, "search_id", "") or ""),
        "profile": profile or str(request.get("profile") or ""),
        "config": config_fingerprint,
        "quota_mode": quota_mode,
        "sources": list(request.get("sources") or [])
        if isinstance(request, dict)
        else [],
        "lang": list(
            lang
            if lang is not None
            else (settings_echo.get("lang") if isinstance(settings_echo, dict) else [])
            or []
        ),
        "categories": list(
            categories
            if categories is not None
            else (
                settings_echo.get("categories")
                if isinstance(settings_echo, dict)
                else []
            )
            or []
        ),
        "settings": settings_echo if isinstance(settings_echo, dict) else {},
        "duration_s": getattr(trace, "duration_s", None) if trace is not None else None,
        "stages": dict(getattr(trace, "stages", None) or {})
        if trace is not None
        else {},
        "memory": _memory_meta(trace),
        "providers": list(getattr(trace, "providers", None) or [])
        if trace is not None
        else [],
        "provider_calls": dict(provider_calls or {}),
        "counts": {
            "queries": len(getattr(trace, "queries", None) or [])
            if trace is not None
            else 0,
            "urls_selected": len(getattr(trace, "urls_selected", None) or [])
            if trace is not None
            else 0,
            "urls_reserve": len(getattr(trace, "urls_reserve", None) or [])
            if trace is not None
            else 0,
            "urls_rejected": len(getattr(trace, "urls_rejected", None) or [])
            if trace is not None
            else 0,
            "pages_failed": len(getattr(trace, "pages_failed", None) or [])
            if trace is not None
            else 0,
            "engines_failed": len(getattr(trace, "engines_failed", None) or [])
            if trace is not None
            else 0,
            "passages": len(getattr(result, "passages", None) or []),
            "missing": len(getattr(result, "missing", None) or []),
            "contradictions": len(getattr(result, "contradictions", None) or []),
        },
        "claims": _claim_counts(result),
        "tokens": {
            key: tokens[key]
            for key in (
                "llm1_input_tokens_est",
                "llm1_output_chars",
                "llm1_configured",
                "strict_answer",
                "coverage",
            )
            if key in tokens
        },
        "selection": _selection(trace),
        # ``urls_rejected`` ne dit que « combien » ; l'histogramme dit
        # **pourquoi** une recherche a retenu deux pages sur dix-neuf, et c'est
        # ce qui se compare d'une recherche à l'autre.
        "rejected_reasons": rejection_reasons(
            getattr(trace, "urls_rejected", None) or [] if trace is not None else []
        ),
        "errors": _errors(result),
        "second_pass": second_pass,
        "first_pass": first_pass,
    }


class TraceJournal:
    """Journal JSONL borné : append, lecture des derniers, agrégats.

    Le fichier est relu pour la rotation et pour les agrégats ; il reste petit
    (``max_records`` lignes compactes). Toute erreur d'écriture est silencieuse
    au niveau de l'appelant : une recherche ne doit jamais échouer parce que son
    journal n'a pas pu être écrit (disque plein, dossier en lecture seule).
    """

    def __init__(self, path: str | Path, max_records: int = DEFAULT_MAX_RECORDS):
        self.path = Path(path)
        self.max_records = max(1, int(max_records))

    # -- écriture ------------------------------------------------------
    def append(self, record: dict[str, Any]) -> bool:
        """Ajoute une ligne, puis élague. Vrai si le journal a été écrit."""
        line = json.dumps(record, ensure_ascii=False, default=str)
        with _LOCK:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError:
                return False
            try:
                lines = self._read_lines()
            except OSError:
                return True
            if len(lines) > self.max_records:
                self._rewrite(lines[-self.max_records :])
            return True

    def _read_lines(self) -> list[str]:
        """Lignes non vides du journal (fichier absent = liste vide)."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        return [line for line in text.splitlines() if line.strip()]

    def _rewrite(self, lines: list[str]) -> None:
        """Réécrit le journal (troncature) par fichier temporaire + remplacement."""
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=str(self.path.parent),
                delete=False,
            ) as handle:
                handle.write("\n".join(lines) + "\n")
                temp_name = handle.name
            os.replace(temp_name, self.path)
        except OSError:
            try:
                os.unlink(temp_name)  # type: ignore[possibly-undefined]
            except (OSError, UnboundLocalError):
                pass

    # -- lecture -------------------------------------------------------
    def records(self, limit: int = 0) -> list[dict[str, Any]]:
        """Enregistrements, les plus récents d'abord (``limit`` = 0 : tous)."""
        try:
            lines = self._read_lines()
        except OSError:
            return []
        records: list[dict[str, Any]] = []
        for line in reversed(lines):
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict):
                records.append(item)
            if limit and len(records) >= limit:
                break
        return records

    def summary(self, limit: int = 200) -> dict[str, Any]:
        """Agrégats sur les ``limit`` dernières recherches (médiane et p90).

        C'est la mesure qui tranche avant de croire à un écart entre deux
        réglages : la dispersion des durées, le taux d'échec de page et la part
        d'affirmations vérifiées du **réglage actuel**, sans rien modifier.
        """
        records = self.records(limit)
        durations = sorted(
            float(item.get("duration_s") or 0.0)
            for item in records
            if item.get("duration_s")
        )
        pages = [
            (item.get("counts") or {}).get("pages_failed", 0)
            + (item.get("counts") or {}).get("urls_selected", 0)
            for item in records
        ]
        # mémoire : les métriques safe, agrégées sur la fenêtre. Les anciennes
        # lignes (avant le champ ``memory``) sont ignorées, pas comptées comme
        # zéro — la mémoire désactivée et l'absence de données ne sont pas la
        # même chose.
        memory_recall_ms: list[float] = []
        for item in records:
            recall = (item.get("memory") or {}).get("recall_ms")
            if recall is not None:
                memory_recall_ms.append(float(recall))
        memory_urls_total = sum(
            int((item.get("memory") or {}).get("urls_from_memory") or 0)
            for item in records
        )
        failed = sum(
            (item.get("counts") or {}).get("pages_failed", 0) for item in records
        )
        claims = sum((item.get("claims") or {}).get("total", 0) for item in records)
        verified = sum(
            (item.get("claims") or {}).get("verified", 0) for item in records
        )
        profiles: dict[str, int] = {}
        calls: dict[str, int] = {}
        routes: dict[str, int] = {}
        reasons: dict[str, int] = {}
        for item in records:
            name = str(item.get("profile") or "?")
            profiles[name] = profiles.get(name, 0) + 1
            for provider, entry in (item.get("provider_calls") or {}).items():
                calls[provider] = calls.get(provider, 0) + int(entry.get("calls") or 0)
            route = str((item.get("selection") or {}).get("route") or "")
            if route:
                routes[route] = routes.get(route, 0) + 1
            for reason, count in (item.get("rejected_reasons") or {}).items():
                reasons[reason] = reasons.get(reason, 0) + int(count)
        return {
            "records": len(records),
            "window": limit,
            "profiles": profiles,
            "duration_s": {
                "min": round(durations[0], 2) if durations else None,
                "median": round(_percentile(durations, 50), 2) if durations else None,
                "p90": round(_percentile(durations, 90), 2) if durations else None,
                "max": round(durations[-1], 2) if durations else None,
            },
            "pages_failed_ratio": (
                round(failed / sum(pages), 3) if sum(pages) else None
            ),
            "claims_verified_ratio": round(verified / claims, 3) if claims else None,
            "provider_calls": calls,
            "selection_routes": routes,
            "rejected_reasons": reasons,
            "second_passes": sum(1 for item in records if item.get("second_pass")),
            "memory": {
                "with_memory": sum(
                    1 for item in records if (item.get("memory") or {}).get("enabled")
                ),
                "recall_ms_median": (
                    round(_percentile(memory_recall_ms, 50), 2)
                    if memory_recall_ms
                    else None
                ),
                "urls_from_memory_total": memory_urls_total,
            },
            "journal": str(self.path),
        }


def _percentile(values: list[float], rank: float) -> float:
    """Percentile par rang le plus proche (pas d'interpolation, liste triée)."""
    if not values:
        return 0.0
    index = int(round((rank / 100.0) * (len(values) - 1)))
    return values[max(0, min(index, len(values) - 1))]


__all__ = [
    "DEFAULT_MAX_RECORDS",
    "JOURNAL_FILE_NAME",
    "TraceJournal",
    "build_record",
]
