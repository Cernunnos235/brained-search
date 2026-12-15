"""Banc d'essai de la recherche : cas de référence, exécution, verdict.

Un réglage n'est « meilleur » que sur des cas précis, répétés, et avec un écart
plus grand que le bruit des moteurs. Ce module fournit les trois pièces qui
manquaient à l'agent d'optimisation :

- :data:`DEFAULT_CASES` et :func:`load_cases` / :func:`save_cases` — un jeu de
  briefs issus d'un usage réel, **par catégorie**, que l'utilisateur complète
  avec ses propres requêtes (`saves/optimization/benchmark_cases.json`) ;
- :func:`run` — exécution bornée (durée maximale, reprise possible) des cas ×
  répétitions sur l'orchestrateur réel, une ligne de journal par recherche ;
- :func:`summarize` / :func:`compare` — agrégats et **verdict honnête** :
  ``gain``, ``régression`` ou ``non concluant``, ce dernier quand l'écart ne
  dépasse pas la dispersion observée.

Aucun contenu n'est conservé au-delà des briefs du banc (qui sont les tiens) :
les résultats sont des compteurs et des durées, pas des réponses.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from . import trace_journal, usage
from .models import MAX_KEYWORD_SETS, MAX_TERMS_PER_SET, SearchOptions, SearchRequest

#: Fichier des cas (dans les sauvegardes), et fichier des résultats.
CASES_FILE_NAME = "benchmark_cases.json"
RESULTS_DIRNAME = "benchmarks"

#: Nombre de répétitions par défaut : deux suffisent à voir la dispersion.
DEFAULT_REPETITIONS = 2

#: Durée maximale d'une exécution (secondes) : une exécution interrompue reste
#: exploitable et se reprend, plutôt que de bloquer une conversation.
DEFAULT_MAX_SECONDS = 120.0

#: Plafond d'appels aux fournisseurs pour une exécution. C'est le seul coût
#: que l'application sait compter (des appels, pas des crédits) : il borne donc
#: ce qui est mesurable, et le rapport dit « crédits inconnus » pour le reste.
DEFAULT_MAX_PROVIDER_CALLS = 200

#: Jeu de cas livré : des briefs variés, chacun avec un identifiant stable.
#:
#: Ce ne sont pas des cas « de laboratoire » : ils couvrent ce que la recherche
#: unifiée sert réellement (actualité, documentation technique, droit,
#: académique, documents internes, multilingue, question ambiguë). Remplace-les
#: par tes propres requêtes : le banc vaut ce que valent ses cas.
DEFAULT_CASES: tuple[dict[str, str], ...] = (
    {
        "id": "it-doc",
        "category": "it",
        "brief": (
            "Je veux la documentation officielle de l'API de streaming HTTP/2 "
            "d'un serveur Go, avec un exemple minimal côté serveur."
        ),
    },
    {
        "id": "it-erreur",
        "category": "it",
        "brief": (
            "Une application Python lève « RuntimeError: Event loop is closed » "
            "au moment de fermer un client HTTP asynchrone : cause probable et "
            "correctif."
        ),
    },
    {
        "id": "news-politique",
        "category": "actualite",
        "brief": (
            "Quelles décisions ont été prises cette semaine sur la régulation "
            "européenne de l'intelligence artificielle, et par quelles instances ?"
        ),
    },
    {
        "id": "news-verif",
        "category": "actualite",
        "brief": (
            "Une affirmation circule sur une hausse des tarifs de l'électricité "
            "en France : quelle est la source officielle et le chiffre exact ?"
        ),
    },
    {
        "id": "droit-fr",
        "category": "juridique",
        "brief": (
            "Que dit le Code du travail français sur la durée maximale d'une "
            "période d'essai pour un cadre, et quelles conventions la modifient ?"
        ),
    },
    {
        "id": "droit-rgpd",
        "category": "juridique",
        "brief": (
            "Un sous-traitant RGPD peut-il transférer des données hors de l'Union "
            "européenne sans clause contractuelle type, et à quelles conditions ?"
        ),
    },
    {
        "id": "academique",
        "category": "academique",
        "brief": (
            "Quelles publications récentes évaluent la décohérence quantique comme "
            "ressource de calcul, et quels résultats expérimentaux rapportent-elles ?"
        ),
    },
    {
        "id": "interne-doc",
        "category": "interne",
        "brief": (
            "Retrouve dans les documents internes la procédure d'escalade d'un "
            "incident de production, avec les délais et les responsables."
        ),
        "sources": "rag",
    },
    {
        "id": "interne-chiffres",
        "category": "interne",
        "brief": (
            "Quel était le chiffre d'affaires du dernier exercice dans les "
            "documents internes, et comment se décompose-t-il par activité ?"
        ),
        "sources": "rag",
    },
    {
        "id": "mixte",
        "category": "mixte",
        "brief": (
            "Compare ce que disent nos notes internes sur la latence de l'API avec "
            "les chiffres publics du fournisseur."
        ),
    },
    {
        "id": "ambigu",
        "category": "ambigu",
        "brief": "Ça marche comment, le nouveau système de facturation ?",
    },
    {
        "id": "multilingue",
        "category": "multilingue",
        "brief": (
            "Quelles sont les obligations de maintenance d'un serveur de base de "
            "données postgresql en production, en français et en anglais ?"
        ),
    },
    {
        "id": "chiffre-prec",
        "category": "factuel",
        "brief": (
            "Quel est le nombre exact de communes françaises au 1er janvier, selon "
            "l'INSEE, et l'évolution sur cinq ans ?"
        ),
    },
    {
        "id": "comparaison",
        "category": "analyse",
        "brief": (
            "Compare deux méthodes de recherche hybride (BM25 + vecteurs) sur des "
            "documents techniques : avantages mesurés, coûts et limites."
        ),
    },
    {
        "id": "procedural",
        "category": "procedural",
        "brief": (
            "Donne les étapes concrètes pour renouveler un certificat TLS "
            "automatiquement sur un serveur Linux, avec les commandes."
        ),
    },
    {
        "id": "veille-concurrentielle",
        "category": "veille",
        "brief": (
            "Qu'a annoncé publiquement ce trimestre le principal concurrent de "
            "notre offre, et quelles sources le confirment ?"
        ),
    },
)

#: Métriques suivies, avec leur sens de lecture.
#: ``lower`` = plus petit est meilleur ; ``higher`` = plus grand est meilleur.
METRICS: dict[str, str] = {
    "duration_s": "lower",
    "pages_failed": "lower",
    "urls_selected": "higher",
    "passages": "higher",
    "claims_verified_ratio": "higher",
    "llm1_input_tokens_est": "lower",
    "provider_calls": "lower",
    "memory_recall_ms": "lower",
    "urls_from_memory": "higher",
}

#: Écart minimal qui a un sens pour chaque métrique (au-delà : bruit).
MIN_DELTA: dict[str, float] = {
    "duration_s": 2.0,
    "pages_failed": 0.5,
    "urls_selected": 1.0,
    "passages": 2.0,
    "claims_verified_ratio": 0.05,
    "llm1_input_tokens_est": 1000.0,
    "provider_calls": 1.0,
    "memory_recall_ms": 50.0,
    "urls_from_memory": 1.0,
}


# ---------------------------------------------------------------------------
# Cas de référence
# ---------------------------------------------------------------------------
def default_cases() -> list[dict[str, str]]:
    """Copie du jeu livré (jamais la constante elle-même)."""
    return [dict(case) for case in DEFAULT_CASES]


def _clean_case(raw: Any) -> Optional[dict[str, str]]:
    """Cas normalisé, ou ``None`` si l'entrée est inutilisable."""
    if not isinstance(raw, dict):
        return None
    brief = " ".join(str(raw.get("brief") or "").split())
    if len(brief) < 10:
        return None
    category = " ".join(str(raw.get("category") or "divers").split()).lower()
    case_id = " ".join(str(raw.get("id") or "").split()).lower()
    if not case_id:
        case_id = f"{category}-{len(brief)}-{brief[:12]}".replace(" ", "-").lower()
    case = {"id": case_id, "category": category or "divers", "brief": brief}
    sources = " ".join(str(raw.get("sources") or "").split()).lower()
    if sources in ("rag", "web", "rag, web", "rag,web"):
        case["sources"] = sources.replace(" ", "")
    profile = " ".join(str(raw.get("profile") or "").split()).lower()
    if profile:
        case["profile"] = profile
    return case


def _file_cases(path: str | Path) -> list[dict[str, str]]:
    """Cas **du fichier** (sans le jeu livré), proprement normalisés."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    extra = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(extra, list):
        return []
    cases: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in extra:
        case = _clean_case(item)
        if case is not None and case["id"] not in seen:
            cases.append(case)
            seen.add(case["id"])
    return cases


def load_cases(path: str | Path) -> list[dict[str, str]]:
    """Jeu livré **complété** par les cas du fichier (identifiants uniques).

    Le fichier utilisateur ne remplace pas le jeu livré : il l'enrichit, sans
    quoi éditer le fichier ferait perdre les cas par défaut. Un cas du fichier
    qui porte le même identifiant **remplace** celui du jeu livré.
    """
    overrides = {case["id"]: case for case in _file_cases(path)}
    cases = [overrides.pop(case["id"], case) for case in default_cases()] + list(
        overrides.values()
    )
    return cases


def save_cases(path: str | Path, cases: Iterable[dict[str, Any]]) -> Path:
    """Ajoute ou remplace des cas dans le **fichier** utilisateur."""
    target = Path(path)
    merged = {case["id"]: case for case in _file_cases(target)}
    for item in cases:
        case = _clean_case(item)
        if case is not None:
            merged[case["id"]] = case
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {"cases": sorted(merged.values(), key=lambda item: item["id"])},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return target


# ---------------------------------------------------------------------------
# Exécution
# ---------------------------------------------------------------------------
#: Mots vides retirés quand un cas ne donne pas ses groupes de mots-clés.
_STOPWORDS = frozenset(
    """les des une pour avec dans sur que qui par est sont aux cette leur leurs
    plus comment quels quelles quand quoi dont vers chez sans sous entre the and
    with from this that when what how which about into over than then""".split()
)


def _keyword_sets(case: dict[str, Any]) -> list[list[str]]:
    """Groupes de mots-clés d'un cas : les siens, sinon tirés de son brief.

    Un cas réel donne ses groupes (`keywords`) ; sinon le brief sert de matière
    — même règle pour tous les cas, donc les comparaisons restent valables.
    """
    raw = case.get("keywords")
    if isinstance(raw, list):
        sets = []
        for item in raw[:MAX_KEYWORD_SETS]:
            terms = item if isinstance(item, list) else [item]
            terms = [str(term).strip() for term in terms if str(term).strip()]
            if terms:
                sets.append(terms[:MAX_TERMS_PER_SET])
        if sets:
            return sets
    words = [word.strip("«»\"'()[],.;:!?") for word in str(case["brief"]).split()]
    kept = [word for word in words if len(word) > 3 and word.lower() not in _STOPWORDS]
    if not kept:
        kept = words[:3] or [str(case["brief"])[:40]]
    return [[" ".join(kept[:MAX_TERMS_PER_SET])]]


def _request(case: dict[str, Any], profile: str) -> SearchRequest:
    """Requête de banc : sections du cas (Web par défaut), son profil éventuel."""
    sources = str(case.get("sources") or "web").replace(" ", "")
    if sources == "rag":
        sections = ["rag"]
    elif sources in ("rag,web", "ragweb"):
        sections = ["rag", "web"]
    else:
        sections = ["web"]
    return SearchRequest(
        brief=str(case["brief"]),
        keyword_sets=_keyword_sets(case),
        sources=sections,
        profile=str(case.get("profile") or profile or "balanced"),
        options=SearchOptions(lang=["fr", "en"]),
    )


def _metrics(record: dict[str, Any]) -> dict[str, Any]:
    """Métriques comparables d'une ligne de journal."""
    counts = record.get("counts") or {}
    claims = record.get("claims") or {}
    total = int(claims.get("total") or 0)
    verified = int(claims.get("verified") or 0)
    calls = sum(
        int(entry.get("calls") or 0)
        for entry in (record.get("provider_calls") or {}).values()
    )
    memory = record.get("memory") or {}
    # mémoire absente (ancien journal) ou désactivée : des zéros, pour ne pas
    # fausser la médiane ; ``recall_ms``/``urls_from_memory`` n'existent que
    # quand la mémoire a tourné (``enabled`` posé par l'orchestrateur)
    return {
        "duration_s": float(record.get("duration_s") or 0.0),
        "pages_failed": float(counts.get("pages_failed") or 0),
        "urls_selected": float(counts.get("urls_selected") or 0),
        "passages": float(counts.get("passages") or 0),
        "claims_verified_ratio": (verified / total) if total else None,
        "llm1_input_tokens_est": float(
            (record.get("tokens") or {}).get("llm1_input_tokens_est") or 0
        ),
        "provider_calls": float(calls),
        "provider_calls_detail": {
            name: int(entry.get("calls") or 0)
            for name, entry in (record.get("provider_calls") or {}).items()
        },
        "partial_errors": len(record.get("errors") or []),
        "memory_recall_ms": float(memory.get("recall_ms") or 0.0),
        "urls_from_memory": float(memory.get("urls_from_memory") or 0),
    }


def run(
    orchestrator: Any,
    cases: list[dict[str, Any]],
    *,
    profile: str = "balanced",
    repetitions: int = DEFAULT_REPETITIONS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    max_provider_calls: int | None = DEFAULT_MAX_PROVIDER_CALLS,
    start_index: int = 0,
    reverse_order: bool = False,
    clock: Callable[[], float] = time.monotonic,
    config_fingerprint: str = "",
) -> dict[str, Any]:
    """Exécute les cas × répétitions, borné en durée **et en appels**.

    Rend ``results`` (une entrée par recherche : cas, répétition, métriques),
    ``completed`` / ``total``, ``partial`` (vrai quand un plafond a coupé
    l'exécution), ``provider_calls`` (total compté) et ``stopped_reason``
    (``duration``, ``provider_calls`` ou ``None``). ``start_index`` reprend
    après une interruption : un banc long ne bloque jamais une conversation, il
    se continue.

    ``max_provider_calls`` est un **plafond explicite** : les appels aux
    fournisseurs sont comptés après chaque cas, et l'exécution s'arrête dès que
    le plafond est atteint. C'est le seul coût mesurable localement (des appels,
    pas des crédits) ; le plafond évite qu'un banc parti de travers consomme un
    quota sans que personne ne l'ait décidé.

    ``reverse_order=True`` joue les **mêmes** cas sélectionnés, dans l'ordre
    inverse (dernier cas d'abord) : utiles pour répartir l'usure des quotas
    quand le banc est long. Le drapeau est consigné dans la sortie.
    """
    reps = max(1, int(repetitions))
    selected = list(cases)
    if reverse_order:
        selected.reverse()
    total = len(selected) * reps
    ceiling = None if max_provider_calls is None else max(1, int(max_provider_calls))
    started = clock()
    results: list[dict[str, Any]] = []
    index = max(0, int(start_index))
    calls_total = 0
    stopped_reason: Optional[str] = None
    while index < total:
        # les budgets sont vérifiés **entre** les recherches : une recherche en
        # cours n'est pas interrompue de force (elle est bornée par sa deadline)
        if clock() - started >= max_seconds:
            stopped_reason = "duration"
            break
        if ceiling is not None and calls_total >= ceiling:
            stopped_reason = "provider_calls"
            break
        case_index, repetition = divmod(index, reps)
        case = selected[case_index]
        request = _request(case, profile)
        # compteurs de fournisseurs autour de **ce** cas : le coût (appels) est
        # attribuable au cas, pas au processus
        calls_before = usage.snapshot()
        try:
            result = orchestrator.research_sync(request)
        except Exception as exc:  # noqa: BLE001 - un cas qui casse n'arrête pas le banc
            results.append(
                {
                    "case": case["id"],
                    "category": case.get("category"),
                    "repetition": repetition + 1,
                    "error": " ".join(str(exc).split())[:200],
                }
            )
            index += 1
            continue
        record = trace_journal.build_record(
            result,
            profile=str(case.get("profile") or profile),
            config_fingerprint=config_fingerprint,
            provider_calls=usage.delta(calls_before, usage.snapshot()),
            lang=list(request.options.lang or []),
        )
        row = {
            "case": case["id"],
            "category": case.get("category"),
            "repetition": repetition + 1,
            "metrics": _metrics(record),
            "claims": record.get("claims"),
            "stages": record.get("stages"),
            "duration_s": record.get("duration_s"),
        }
        results.append(row)
        calls_total += int((row["metrics"] or {}).get("provider_calls") or 0)
        index += 1
    return {
        "results": results,
        "completed": index,
        "total": total,
        "partial": index < total,
        "elapsed_s": round(clock() - started, 2),
        "provider_calls": calls_total,
        "provider_calls_ceiling": ceiling,
        "stopped_reason": stopped_reason,
        "cases": [case["id"] for case in cases],
        "profile": profile,
        "repetitions": reps,
        "reverse_order": bool(reverse_order),
    }


# ---------------------------------------------------------------------------
# Agrégats et verdict
# ---------------------------------------------------------------------------
def _median(values: list[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _percentile(values: list[float], rank: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    position = (rank / 100.0) * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(run_result: dict[str, Any]) -> dict[str, Any]:
    """Médiane, p90 et dispersion de chaque métrique sur un banc."""
    rows = [row for row in run_result.get("results") or [] if row.get("metrics")]
    summary: dict[str, Any] = {
        "cases": run_result.get("cases") or [],
        "searches": len(rows),
        "errors": len(run_result.get("results") or []) - len(rows),
        "profile": run_result.get("profile"),
        "repetitions": run_result.get("repetitions"),
        "partial": bool(run_result.get("partial")),
        "provider_calls": int(run_result.get("provider_calls") or 0),
        "provider_calls_ceiling": run_result.get("provider_calls_ceiling"),
        "stopped_reason": run_result.get("stopped_reason"),
        "metrics": {},
    }
    for name in METRICS:
        values = [
            float(row["metrics"][name])
            for row in rows
            if row["metrics"].get(name) is not None
        ]
        summary["metrics"][name] = {
            "median": _median(values),
            "p90": _percentile(values, 90),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "count": len(values),
        }
    return summary


def _per_case_metric(run_result: dict[str, Any], metric: str) -> dict[str, float]:
    """Moyenne par cas d'une métrique (toutes répétitions confondues)."""
    buckets: dict[str, list[float]] = {}
    for row in run_result.get("results") or []:
        metrics = row.get("metrics") or {}
        value = metrics.get(metric)
        if value is None:
            continue
        buckets.setdefault(str(row.get("case")), []).append(float(value))
    return {
        case: sum(values) / len(values) for case, values in buckets.items() if values
    }


def _mad(values: list[float]) -> float:
    """Écart absolu médian : dispersion robuste, insensible aux extrêmes."""
    if not values:
        return 0.0
    centre = _median(values) or 0.0
    return _median([abs(value - centre) for value in values]) or 0.0


def _verdict(direction: str, delta: float, noise: float, minimum: float) -> str:
    """Verdict d'une métrique : gain / régression / non concluant."""
    magnitude = abs(delta)
    if magnitude <= max(minimum, 2.0 * noise):
        return "non concluant"
    improved = delta < 0 if direction == "lower" else delta > 0
    return "gain" if improved else "regression"


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare deux bancs et rend un verdict **qui peut être « non concluant »**.

    Les deux bancs doivent porter les **mêmes cas** : comparer deux jeux
    différents ne mesure pas un réglage, il mesure deux questions. L'écart doit
    ensuite dépasser à la fois le minimum utile de la métrique et le double de
    la dispersion observée entre cas, sans quoi le bruit des moteurs explique
    aussi bien le résultat.
    """
    cases_before = sorted(before.get("cases") or [])
    cases_after = sorted(after.get("cases") or [])
    if cases_before != cases_after:
        return {
            "comparable": False,
            "refused": [
                "les deux bancs n'ont pas les mêmes cas : "
                f"{len(cases_before)} contre {len(cases_after)}"
            ],
        }
    comparison = _compare_cases(before, after, cases_before)
    per_category = _compare_by_category(before, after, cases_before)
    overall = comparison["verdict"]
    gains = comparison["gains"]
    regressions = comparison["regressions"]
    return {
        "comparable": True,
        "cases": len(cases_before),
        "verdict": overall,
        "gains": gains,
        "regressions": regressions,
        "metrics": comparison["metrics"],
        "per_category": per_category,
        "hint": (
            "« non concluant » est un résultat : relance avec plus de répétitions "
            "avant de trancher."
            if overall == "non concluant"
            else "Vérifie les métriques non concluantes avant de généraliser."
        ),
    }


def _compare_cases(
    before: dict[str, Any],
    after: dict[str, Any],
    case_ids: list[str],
) -> dict[str, Any]:
    """Verdict des métriques sur un ensemble de cas (global ou par catégorie)."""
    metrics: dict[str, Any] = {}
    overall = "non concluant"
    regressions: list[str] = []
    gains: list[str] = []
    for name, direction in METRICS.items():
        left = _per_case_metric(before, name)
        right = _per_case_metric(after, name)
        shared = sorted(set(case_ids) & set(left) & set(right))
        if not shared:
            metrics[name] = {"verdict": "non concluant", "reason": "aucune donnée"}
            continue
        deltas = [right[case] - left[case] for case in shared]
        delta = _median(deltas) or 0.0
        noise = _mad(deltas)
        verdict = _verdict(direction, delta, noise, MIN_DELTA.get(name, 0.0))
        metrics[name] = {
            "direction": direction,
            "before": _median([left[case] for case in shared]),
            "after": _median([right[case] for case in shared]),
            "delta": round(delta, 3),
            "noise": round(noise, 3),
            "min_delta": MIN_DELTA.get(name, 0.0),
            "cases": len(shared),
            "verdict": verdict,
        }
        if verdict == "regression":
            regressions.append(name)
        elif verdict == "gain":
            gains.append(name)
    # une régression, même unique, interdit d'annoncer un gain global
    if regressions:
        overall = "regression"
    elif gains:
        overall = "gain"
    return {
        "verdict": overall,
        "gains": gains,
        "regressions": regressions,
        "metrics": metrics,
    }


def _compare_by_category(
    before: dict[str, Any],
    after: dict[str, Any],
    case_ids: list[str],
) -> dict[str, Any]:
    """Verdict par catégorie : une catégorie à < 2 cas reste « non concluant »."""
    # la catégorie de chaque cas (du banc « before » ; les deux portent les
    # mêmes cas, la catégorie est donc la même des deux côtés)
    by_case: dict[str, str] = {}
    for row in before.get("results") or []:
        if str(row.get("case")) in by_case:
            continue
        category = str(row.get("category") or "sans catégorie")
        by_case[str(row.get("case"))] = category
    categories: dict[str, list[str]] = {}
    for case in case_ids:
        categories.setdefault(by_case.get(case, "sans catégorie"), []).append(case)
    out: dict[str, Any] = {}
    for category in sorted(categories):
        ids = categories[category]
        if len(ids) < 2:
            out[category] = {
                "cases": len(ids),
                "verdict": "non concluant",
                "gains": [],
                "regressions": [],
                "metrics": {},
                "reason": "moins de 2 cas",
            }
            continue
        comparison = _compare_cases(before, after, ids)
        out[category] = {
            "cases": len(ids),
            "metrics": comparison["metrics"],
            "gains": comparison["gains"],
            "regressions": comparison["regressions"],
            "verdict": comparison["verdict"],
        }
    return out


__all__ = [
    "CASES_FILE_NAME",
    "DEFAULT_CASES",
    "DEFAULT_MAX_SECONDS",
    "DEFAULT_REPETITIONS",
    "METRICS",
    "MIN_DELTA",
    "RESULTS_DIRNAME",
    "compare",
    "default_cases",
    "load_cases",
    "run",
    "save_cases",
    "summarize",
]
