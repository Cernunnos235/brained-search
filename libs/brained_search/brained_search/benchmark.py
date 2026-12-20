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

import hashlib
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from . import trace_journal, usage
from .citations import normalize_for_match
from .models import MAX_KEYWORD_SETS, MAX_TERMS_PER_SET, SearchOptions, SearchRequest
from .relevance import RELEVANCE_METRICS, evaluate_passages

logger = logging.getLogger(__name__)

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
#:
#: Ils sont tagués ``split`` : **8 train / 8 holdout**, répartis au mieux entre
#: les catégories (un cas par catégorie en holdout là où la catégorie en compte
#: deux). Le holdout ne doit jamais servir à choisir un réglage ; sans tag, un
#: cas est ``train`` (:func:`partition_cases`).
DEFAULT_CASES: tuple[dict[str, str], ...] = (
    {
        "id": "it-doc",
        "split": "train",
        "category": "it",
        "brief": (
            "Je veux la documentation officielle de l'API de streaming HTTP/2 "
            "d'un serveur Go, avec un exemple minimal côté serveur."
        ),
    },
    {
        "id": "it-erreur",
        "split": "holdout",
        "category": "it",
        "brief": (
            "Une application Python lève « RuntimeError: Event loop is closed » "
            "au moment de fermer un client HTTP asynchrone : cause probable et "
            "correctif."
        ),
    },
    {
        "id": "news-politique",
        "split": "train",
        "category": "actualite",
        "brief": (
            "Quelles décisions ont été prises cette semaine sur la régulation "
            "européenne de l'intelligence artificielle, et par quelles instances ?"
        ),
    },
    {
        "id": "news-verif",
        "split": "holdout",
        "category": "actualite",
        "brief": (
            "Une affirmation circule sur une hausse des tarifs de l'électricité "
            "en France : quelle est la source officielle et le chiffre exact ?"
        ),
    },
    {
        "id": "droit-fr",
        "split": "train",
        "category": "juridique",
        "brief": (
            "Que dit le Code du travail français sur la durée maximale d'une "
            "période d'essai pour un cadre, et quelles conventions la modifient ?"
        ),
    },
    {
        "id": "droit-rgpd",
        "split": "holdout",
        "category": "juridique",
        "brief": (
            "Un sous-traitant RGPD peut-il transférer des données hors de l'Union "
            "européenne sans clause contractuelle type, et à quelles conditions ?"
        ),
    },
    {
        "id": "academique",
        "split": "holdout",
        "category": "academique",
        "brief": (
            "Quelles publications récentes évaluent la décohérence quantique comme "
            "ressource de calcul, et quels résultats expérimentaux rapportent-elles ?"
        ),
    },
    {
        "id": "interne-doc",
        "split": "train",
        "category": "interne",
        "brief": (
            "Retrouve dans les documents internes la procédure d'escalade d'un "
            "incident de production, avec les délais et les responsables."
        ),
        "sources": "rag",
    },
    {
        "id": "interne-chiffres",
        "split": "holdout",
        "category": "interne",
        "brief": (
            "Quel était le chiffre d'affaires du dernier exercice dans les "
            "documents internes, et comment se décompose-t-il par activité ?"
        ),
        "sources": "rag",
    },
    {
        "id": "mixte",
        "split": "train",
        "category": "mixte",
        "brief": (
            "Compare ce que disent nos notes internes sur la latence de l'API avec "
            "les chiffres publics du fournisseur."
        ),
    },
    {
        "id": "ambigu",
        "split": "holdout",
        "category": "ambigu",
        "brief": "Ça marche comment, le nouveau système de facturation ?",
    },
    {
        "id": "multilingue",
        "split": "train",
        "category": "multilingue",
        "brief": (
            "Quelles sont les obligations de maintenance d'un serveur de base de "
            "données postgresql en production, en français et en anglais ?"
        ),
    },
    {
        "id": "chiffre-prec",
        "split": "holdout",
        "category": "factuel",
        "brief": (
            "Quel est le nombre exact de communes françaises au 1er janvier, selon "
            "l'INSEE, et l'évolution sur cinq ans ?"
        ),
    },
    {
        "id": "comparaison",
        "split": "train",
        "category": "analyse",
        "brief": (
            "Compare deux méthodes de recherche hybride (BM25 + vecteurs) sur des "
            "documents techniques : avantages mesurés, coûts et limites."
        ),
    },
    {
        "id": "procedural",
        "split": "train",
        "category": "procedural",
        "brief": (
            "Donne les étapes concrètes pour renouveler un certificat TLS "
            "automatiquement sur un serveur Linux, avec les commandes."
        ),
    },
    {
        "id": "veille-concurrentielle",
        "split": "holdout",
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
    "passages_expected_found": "higher",
    # pertinence mesurée contre un gold set : nDCG et MRR à 10, rappel à 20,
    # part de sources officielles dans les 5 premières
    "ndcg_at_10": "higher",
    "mrr_at_10": "higher",
    "recall_at_20": "higher",
    "authority_share_at_5": "higher",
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
    "passages_expected_found": 0.05,
    "ndcg_at_10": 0.02,
    "mrr_at_10": 0.02,
    "recall_at_20": 0.05,
    "authority_share_at_5": 0.02,
}

#: Métriques qui disent quelque chose de la **qualité du résultat** : celles
#: qui peuvent racheter une perte bornée (voir :func:`compare`). Seules les
#: métriques de **résultat** y figurent : ``urls_selected``, ``passages`` et
#: ``urls_from_memory`` sont des volumes (des moyens), pas des fins — un gain
#: de volume ne rachète donc jamais une latence tolérée.
QUALITY_METRICS: frozenset[str] = frozenset(
    {
        "claims_verified_ratio",
        "passages_expected_found",
        "ndcg_at_10",
        "mrr_at_10",
        "recall_at_20",
        "authority_share_at_5",
    }
)

#: Métriques dont on accepte une **perte bornée** sans la compter comme une
#: régression : ce sont des coûts (latence, jetons, appels fournisseurs,
#: rappel mémoire), pas des résultats. Une borne déclarée plus petite que
#: :data:`MIN_DELTA` n'apprend rien et est refusée. Un plafond de banc
#: (``max_provider_calls``) reste un plafond **dur** : la tolérance porte sur
#: un banc mesuré, pas sur un budget d'exécution.
TOLERABLE: frozenset[str] = frozenset(
    {"duration_s", "llm1_input_tokens_est", "memory_recall_ms", "provider_calls"}
)

#: Nombre minimal de cas réellement mesurés pour qu'un verdict global ait un
#: sens : en dessous, deux bancs ne disent rien, même si la médiane bouge.
#: Il porte sur les cas **mesurés** (au moins une métrique des deux côtés),
#: jamais sur la qualité — voir ``quality_cases``.
MIN_DECISION_CASES = 8

#: Nombre maximal d'éléments de réponse attendus conservés par cas.
MAX_EXPECT_TERMS = 10

#: Rééchantillonnages du bootstrap de l'intervalle de confiance (par métrique).
BOOTSTRAP_RESAMPLES = 1000

#: Bornes de l'intervalle de confiance (centiles, en pourcentage).
BOOTSTRAP_CI = (2.5, 97.5)

#: Préfixe du tirage : la graine dépend de la métrique et des cas, jamais d'un
#: état global, donc deux appels identiques donnent le même intervalle.
BOOTSTRAP_SEED_NAMESPACE = "benchmark.compare"


# ---------------------------------------------------------------------------
# Cas de référence
# ---------------------------------------------------------------------------
def default_cases() -> list[dict[str, str]]:
    """Copie du jeu livré (jamais la constante elle-même)."""
    return [dict(case) for case in DEFAULT_CASES]


def _clean_case(raw: Any) -> Optional[dict[str, str]]:
    """Cas normalisé, ou ``None`` si l'entrée est inutilisable.

    Un cas peut déclarer ses **éléments de réponse attendus** (``expect``) :
    eux seuls permettent de dire qu'un passage *répond* à la question, sans
    juge LLM. Ils sont normalisés comme le texte des passages
    (:func:`~brained_search.citations.normalize_for_match`) pour que la
    comparaison soit insensible à la casse, aux accents et à la ponctuation.

    ``split`` (``train`` ou ``holdout``) n'apparaît en sortie que si le cas
    déclare une valeur **explicite et valide** : sans tag, la clé est absente
    (et :func:`partition_cases` traite le cas comme ``train``). C'est ce qui
    permet à une surcharge de fichier de ne pas effacer le tag d'un cas livré.
    """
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
    expect_raw = raw.get("expect")
    if isinstance(expect_raw, (list, tuple)):
        expect: list[str] = []
        for item in expect_raw:
            term = normalize_for_match(str(item or ""))
            if term and term not in expect:
                expect.append(term)
        if expect:
            case["expect"] = expect[:MAX_EXPECT_TERMS]
    # train / holdout : absent plutôt que « train » — ``load_cases`` peut ainsi
    # conserver le tag du cas livré qu'une surcharge remplace
    split = " ".join(str(raw.get("split") or "").split()).lower()
    if split in ("train", "holdout"):
        case["split"] = split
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
    cases: list[dict[str, str]] = []
    for shipped in default_cases():
        replacement = overrides.pop(shipped["id"], None)
        if replacement is None:
            cases.append(shipped)
            continue
        # une surcharge sans tag ne doit pas **perdre** le split du cas livré :
        # sans quoi annoter un brief ferait sortir son cas du holdout
        if "split" not in replacement and shipped.get("split"):
            replacement["split"] = shipped["split"]
        cases.append(replacement)
    cases.extend(overrides.values())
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


def _passage_quality(result: Any, case: dict[str, Any]) -> dict[str, Optional[float]]:
    """Part des éléments de réponse du cas **retrouvés dans les passages**.

    C'est la seule mesure de justesse qui ne demande ni réseau ni modèle : le
    cas déclare ce qu'une bonne réponse doit contenir (``expect``), et le texte
    des passages — titre compris — est fouillé pour chacun de ces éléments,
    après normalisation (casse, accents, ponctuation). Un ratio, jamais un
    extrait : la ligne de banc ne conserve aucun contenu.

    ``None`` quand le cas ne déclare aucun ``expect`` : c'est une absence de
    donnée, pas un zéro. Un cas **annoté** dont la recherche ne rend aucun
    passage vaut ``0.0`` : l'échec de rappel est un résultat mesuré.
    """
    terms = [str(term) for term in (case.get("expect") or []) if str(term).strip()]
    if not terms:
        return {"passages_expected_found": None}
    passages = list(getattr(result, "passages", None) or [])
    if not passages:
        return {"passages_expected_found": 0.0}
    # ``getattr`` : un passage dict ou mal formé (plugin, vieux journal) ne doit
    # pas faire tomber tout le banc — il ne contribue simplement à aucun terme
    blob = normalize_for_match(
        " \n ".join(
            f"{getattr(passage, 'title', '') or ''} "
            f"{getattr(passage, 'text', '') or ''}"
            for passage in passages
        )
    )
    found = sum(1 for term in terms if term in blob)
    return {"passages_expected_found": found / len(terms)}


#: Nombre de messages d'erreur et d'étapes conservés dans un diagnostic.
DIAGNOSIS_ERRORS = 3
DIAGNOSIS_STAGES = 4

#: Part de la durée totale à partir de laquelle une étape est « dominante ».
DOMINANT_STAGE_SHARE = 0.6


def _compact_stages(stages: Any, limit: Optional[int] = None) -> dict[str, float]:
    """Durées d'étapes arrondies, les plus longues d'abord (``limit`` optionnel).

    La ligne de banc porte ces durées même sans diagnostic : c'est ce qui
    permet de ventiler globalement le temps (recherche, sélection, scraping,
    synthèse) sans relire le journal de chaque recherche.
    """
    cleaned = {
        str(name): float(value)
        for name, value in (stages or {}).items()
        if isinstance(value, (int, float))
    }
    ordered = sorted(cleaned.items(), key=lambda kv: (-kv[1], kv[0]))
    if limit is not None:
        ordered = ordered[:limit]
    return {name: round(value, 2) for name, value in ordered}


#: Étapes **agrégées** : leur durée est une somme, donc jamais « dominante ».
#: On juge leurs feuilles (``search``, ``select``, ``scrape``, ``synthesis``…),
#: sinon le plus gros agrégat gagne presque toujours et ne dit rien.
STAGE_BRANCHES = frozenset({"web", "rag", "parallel", "memory", "plugins"})

#: Feuilles dont la part se calcule **dans** la branche ``web`` : rapporter
#: ``select`` à la durée totale noierait le fait que la sélection prend 80 %
#: du temps Web (le diagnostic ne distinguerait plus select de scrape).
STAGE_BRANCH_LEAVES = {"select": "web", "scrape": "web"}


def _dominant_stage(
    stages: dict[str, float], duration: float
) -> tuple[Optional[tuple[str, float]], float]:
    """Étape dominante (feuille) et sa part, ou ``(None, 0.0)``.

    Les étapes agrégées sont écartées (repli sur toutes si le record n'a
    qu'elles) ; pour ``select`` et ``scrape``, la part se calcule sur la
    branche ``web`` quand elle existe — c'est ce qui les rend comparables et
    distincts l'un de l'autre.
    """
    leaves = [
        (name, value) for name, value in stages.items() if name not in STAGE_BRANCHES
    ]
    if not leaves:
        leaves = list(stages.items())
    if not leaves:
        return None, 0.0
    dominant = max(leaves, key=lambda kv: (kv[1], kv[0]))
    parent = STAGE_BRANCH_LEAVES.get(dominant[0])
    base = float(stages.get(parent) or 0.0) if parent else 0.0
    if base <= 0:
        base = duration
    return dominant, (dominant[1] / base if base > 0 else 0.0)


def _passages_by_kind(result: Any) -> Optional[dict[str, int]]:
    """Comptes de passages par origine (``rag``, ``web``, ``plugin``), ou ``None``."""
    passages = getattr(result, "passages", None)
    if passages is None:
        return None
    counts = {"rag": 0, "web": 0, "plugin": 0}
    for passage in passages:
        kind = str(getattr(passage, "kind", "") or "")
        if kind in counts:
            counts[kind] += 1
    return counts


def _diagnosis(
    record: dict[str, Any],
    result: Any,
    quality: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Diagnostic compact d'un cas, **seulement quand un signal utile existe**.

    Le banc ne conserve que des compteurs : sans ce bloc, une régression de
    ``passages`` ne dit pas si ce sont les mots-clés, un moteur, le scraping
    ou le RAG qui ont manqué, et il faut relire tout le journal. Les signaux
    sont ceux déjà calculés par le journal et par :func:`_passage_quality` —
    aucune classification nouvelle, aucune requête supplémentaire.

    Un cas sain (passages rendus, aucun signal) n'a **pas** de diagnostic : le
    champ est absent, pas vide.
    """
    counts = record.get("counts") or {}
    errors = list(record.get("errors") or [])
    stages = {
        name: float(value or 0.0)
        for name, value in (record.get("stages") or {}).items()
        if isinstance(value, (int, float))
    }
    duration = float(record.get("duration_s") or 0.0)
    passages_total = int(counts.get("passages") or 0)
    by_kind = _passages_by_kind(result) or {}
    sources = [str(item) for item in record.get("sources") or []]
    found = None if quality is None else quality.get("passages_expected_found")
    dominant, dominant_share = _dominant_stage(stages, duration)
    selection = dict(record.get("selection") or {})
    selection_fallback = bool(selection.get("used_fallback")) or (
        str(selection.get("route") or "") == "rules"
    )
    signals: list[str] = []
    if errors:
        signals.append("errors")
    if not passages_total:
        signals.append("no_passages")
    if found == 0.0:
        signals.append("expected_missing")
    if "rag" in sources and not by_kind.get("rag"):
        signals.append("rag_empty")
    if dominant and dominant_share >= DOMINANT_STAGE_SHARE:
        signals.append("dominant_stage")
    if selection_fallback:
        signals.append("selection_fallback")
    if not signals:
        return None
    diagnosis: dict[str, Any] = {"signals": signals}
    search_id = str(record.get("search_id") or "")
    if search_id:
        diagnosis["search_id"] = search_id
    diagnosis["queries"] = int(counts.get("queries") or 0)
    if errors:
        # jamais ``target`` : c'est une requête ou une URL, donc du contenu
        diagnosis["errors"] = [
            {
                "stage": str((error or {}).get("stage") or "")[:40],
                "error": str((error or {}).get("error") or ""),
            }
            for error in errors[:DIAGNOSIS_ERRORS]
        ]
    if selection_fallback:
        # ``selection`` dit déjà *pourquoi* : route de présélection et délai
        # accordé. Le booléen suffit ici ; le détail reste sur la ligne.
        diagnosis["fallback"] = True
    rejected = record.get("rejected_reasons") or {}
    if rejected:
        diagnosis["rejected_reasons"] = dict(rejected)
    if by_kind:
        diagnosis["passages_by_kind"] = by_kind
    provider_calls = record.get("provider_calls") or {}
    if provider_calls:
        diagnosis["provider_calls"] = {
            str(name): {
                "calls": int(entry.get("calls") or 0),
                "errors": int(entry.get("errors") or 0),
                "duration_s": round(float(entry.get("duration_s") or 0.0), 3),
            }
            for name, entry in provider_calls.items()
        }
    if stages:
        diagnosis["stages"] = _compact_stages(stages, DIAGNOSIS_STAGES)
        if "dominant_stage" in signals and dominant:
            diagnosis["dominant_stage"] = {
                "stage": dominant[0],
                "share": round(dominant_share, 3),
            }
    return diagnosis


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

    Chaque ligne porte les métriques du journal plus ``passages_expected_found``
    (part des éléments de réponse du cas — ``expect`` — retrouvés dans les
    passages : ``0.0`` quand un cas annoté ne rend aucun passage, ``None`` quand
    le cas n'est pas annoté), les métriques de **pertinence** quand le cas
    porte un gold set (``relevant`` : ``ndcg_at_10``, ``mrr_at_10``,
    ``recall_at_20``, ``authority_share_at_5``, voir :mod:`brained_search.relevance`),
    et un bloc ``diagnosis`` **seulement** quand un
    signal utile existe (erreurs, aucun passage, réponse attendue absente, RAG
    demandé sans passage RAG, étape dominante, repli de présélection). ``stages``
    (durées arrondies) est présent sur chaque ligne, diagnostic ou non. Ni
    extrait ni texte : des compteurs et un ratio.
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
            # les durées d'étapes sont utiles même sans diagnostic : c'est la
            # ventilation globale (recherche / sélection / scraping / synthèse)
            "stages": _compact_stages(record.get("stages")),
            "duration_s": record.get("duration_s"),
        }
        # la qualité du passage se lit sur le résultat lui-même (que le journal
        # ne conserve jamais) : un ratio, jamais un extrait
        quality = _passage_quality(result, case)
        row["metrics"].update(quality)
        # pertinence : seulement quand le cas porte une vérité terrain
        # (``relevant``, produit par ``relevance.gold_cases``) ; une entrée mal
        # formée ne doit pas faire tomber le banc — les métriques valent alors
        # ``None``, ce qui est une absence de donnée, pas un zéro
        if case.get("relevant"):
            try:
                row["metrics"].update(evaluate_passages(result.passages, case))
            except Exception as exc:  # noqa: BLE001 - le banc continue
                logger.warning(
                    "pertinence non mesurée pour %s : %s", case.get("id"), exc
                )
                row["metrics"].update(dict.fromkeys(RELEVANCE_METRICS))
        diagnosis = _diagnosis(record, result, quality)
        if diagnosis:
            row["diagnosis"] = diagnosis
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


def _per_case_values(run_result: dict[str, Any], metric: str) -> dict[str, list[float]]:
    """Valeurs d'une métrique **par cas et par répétition**.

    C'est la matière brute de l'incertitude : la moyenne par cas sert aux
    deltas appariés, ces listes servent à la variance intra-cas et au
    bootstrap. Les répétitions sont conservées dans l'ordre d'exécution.
    """
    buckets: dict[str, list[float]] = {}
    for row in run_result.get("results") or []:
        metrics = row.get("metrics") or {}
        value = metrics.get(metric)
        if value is None:
            continue
        buckets.setdefault(str(row.get("case")), []).append(float(value))
    return {case: values for case, values in buckets.items() if values}


def _per_case_metric(run_result: dict[str, Any], metric: str) -> dict[str, float]:
    """Moyenne par cas d'une métrique (toutes répétitions confondues).

    C'est la valeur qui entre dans les deltas appariés — elle ne change pas :
    la variance intra-cas et l'intervalle de confiance lisent, eux, les valeurs
    par répétition (:func:`_per_case_values`).
    """
    return {
        case: sum(values) / len(values)
        for case, values in _per_case_values(run_result, metric).items()
    }


def _sample_variance(values: list[float]) -> float:
    """Variance d'échantillon (``ddof=1``) ; ``0.0`` pour moins de deux valeurs."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / (len(values) - 1)


def _intra_case_variance(
    run_result: dict[str, Any], metric: str, case_ids: list[str]
) -> float:
    """Variance entre répétitions : par cas, puis **médiane** des cas.

    Zéro quand aucun cas n'a deux répétitions : c'est un manque de données
    (une seule mesure ne donne aucune dispersion), pas un bruit nul.
    """
    buckets = _per_case_values(run_result, metric)
    variances = [
        _sample_variance(buckets[case]) for case in case_ids if buckets.get(case)
    ]
    return round(_median(variances) or 0.0, 6)


def _intra_case_variance_cases(
    before: dict[str, Any], after: dict[str, Any], metric: str, case_ids: list[str]
) -> int:
    """Cas réellement répétés : au moins **deux** valeurs dans **chaque** bras.

    Une variance intra-cas n'a de sens que si les deux bras ont répété le cas ;
    un cas répété d'un seul côté ne prouve pas que la mesure est stable. C'est
    ce comptage qui dit si ``intra_case_variance`` vaut ``0.0`` par manque de
    répétitions ou parce que les mesures sont réellement identiques.
    """
    left = _per_case_values(before, metric)
    right = _per_case_values(after, metric)
    return sum(
        1
        for case in case_ids
        if len(left.get(case) or []) >= 2 and len(right.get(case) or []) >= 2
    )


def _bootstrap_seed(metric: str, case_ids: list[str]) -> int:
    """Graine déterministe : métrique + cas, jamais l'état aléatoire global."""
    material = f"{BOOTSTRAP_SEED_NAMESPACE}:{metric}:{','.join(case_ids)}"
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")


def _bootstrap_median_ci(
    deltas: list[float], metric: str, case_ids: list[str]
) -> list[float]:
    """IC à 95 % de la **médiane** des deltas appariés (bootstrap, 1000 tirages).

    Rééchantillonnage avec remise des deltas par cas, médiane recalculée à
    chaque tirage, puis centiles : c'est la dispersion de la statistique qui
    est mesurée, pas celle des cas. La graine venant de la métrique et des cas,
    deux comparaisons identiques rendent le même intervalle.
    """
    count = len(deltas)
    if not count:
        return [0.0, 0.0]
    rng = random.Random(_bootstrap_seed(metric, case_ids))
    medians: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [deltas[rng.randrange(count)] for _ in range(count)]
        medians.append(_median(sample) or 0.0)
    low, high = BOOTSTRAP_CI
    return [
        round(_percentile(medians, low) or 0.0, 3),
        round(_percentile(medians, high) or 0.0, 3),
    ]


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


def _validate_absolute(metric: str, raw: Any) -> tuple[Optional[float], Optional[str]]:
    """Borne absolue validée, ou le refus qui l'explique."""
    try:
        bound = float(raw)
    except (TypeError, ValueError):
        return None, f"borne non numérique pour {metric} : {raw!r}"
    if not math.isfinite(bound) or bound <= 0:
        return None, f"borne invalide pour {metric} : {bound}"
    if bound <= MIN_DELTA.get(metric, 0.0):
        return None, (
            f"borne inutile pour {metric} : {bound} ≤ écart minimal "
            f"{MIN_DELTA.get(metric, 0.0)}"
        )
    return bound, None


def _validate_relative(metric: str, raw: Any) -> tuple[Optional[float], Optional[str]]:
    """Borne relative validée (fraction de la valeur d'avant, ``0.10`` = 10 %)."""
    try:
        ratio = float(raw)
    except (TypeError, ValueError):
        return None, f"borne relative non numérique pour {metric} : {raw!r}"
    if not math.isfinite(ratio) or ratio <= 0:
        return None, f"borne relative invalide pour {metric} : {ratio}"
    if ratio > 1.0:
        return None, f"borne relative hors bornes pour {metric} : {ratio} (> 1.0)"
    return ratio, None


def validate_tolerances(tolerances: Any) -> tuple[dict[str, Any], list[str]]:
    """Bornes validées, et les refus qui les rendent inutilisables.

    Une borne ne peut porter que sur une métrique **tolérable** (un coût, pas
    un résultat). Elle s'exprime de deux façons :

    - un **nombre** : borne absolue (compatibilité) — finie, strictement
      positive, et plus grande que :data:`MIN_DELTA` (sinon elle n'achète rien
      que le bruit n'accordait déjà pas) ;
    - un **objet** ``{"absolute": x, "relative": r}`` (l'un ou l'autre, ou les
      deux) : ``relative`` est une fraction de la valeur d'avant (``0.10`` =
      +10 %), finie, strictement positive et ``≤ 1.0`` ; quand les deux sont
      données, **les deux** doivent être respectées.

    Une borne relative n'a pas de sens sans valeur d'avant : elle ne tolère
    alors qu'une perte nulle (voir :func:`_tolerates`).

    Publique pour être appelée **avant** de lancer un banc coûteux : refuser
    une tolérance invalide là coûte une exception, la découvrir après coûte une
    exécution réelle. :func:`compare` s'en sert et refuse de la même façon.
    Les nombres restent des nombres en sortie ; les objets sont normalisés en
    ``{"absolute": …, "relative": …}`` (clé absente = ``None``).
    """
    if tolerances is None:
        return {}, []
    if not isinstance(tolerances, dict):
        return {}, ["`tolerances` doit être un objet {métrique: borne}"]
    bounds: dict[str, Any] = {}
    refused: list[str] = []
    for name, raw in tolerances.items():
        metric = str(name)
        if metric not in METRICS:
            refused.append(f"métrique inconnue : {metric}")
            continue
        if metric not in TOLERABLE:
            refused.append(
                f"métrique non tolérable : {metric} (tolérables : "
                f"{', '.join(sorted(TOLERABLE))})"
            )
            continue
        if isinstance(raw, dict):
            absolute_raw = raw.get("absolute")
            relative_raw = raw.get("relative")
            if absolute_raw is None and relative_raw is None:
                refused.append(
                    f"aucune borne pour {metric} : clés attendues "
                    "`absolute` et/ou `relative`"
                )
                continue
            detail: dict[str, Optional[float]] = {"absolute": None, "relative": None}
            if absolute_raw is not None:
                absolute, error = _validate_absolute(metric, absolute_raw)
                if error:
                    refused.append(error)
                    continue
                detail["absolute"] = absolute
            if relative_raw is not None:
                relative, error = _validate_relative(metric, relative_raw)
                if error:
                    refused.append(error)
                    continue
                detail["relative"] = relative
            bounds[metric] = detail
            continue
        absolute, error = _validate_absolute(metric, raw)
        if error:
            refused.append(error)
            continue
        bounds[metric] = absolute
    return bounds, refused


def _tolerates(tolerance: Any, delta: float, before: Optional[float]) -> bool:
    """La perte ``delta`` respecte-t-elle **toutes** les bornes déclarées ?

    Un nombre est une borne absolue ; un objet porte ``absolute`` et/ou
    ``relative`` (fraction de la valeur d'avant) et les deux doivent tenir.
    Une valeur d'avant nulle rend la borne relative inopérante : seule une
    perte nulle passe, donc aucune régression n'est tolérée en relatif seul.
    """
    if tolerance is None:
        return False
    if isinstance(tolerance, dict):
        absolute = tolerance.get("absolute")
        relative = tolerance.get("relative")
        if absolute is not None and abs(delta) > float(absolute):
            return False
        if relative is not None:
            base = abs(float(before or 0.0))
            if abs(delta) > float(relative) * base:
                return False
        return True
    return abs(delta) <= float(tolerance)


def _overall_verdict(
    regressions: list[str],
    gains: list[str],
    tolerated: list[str],
    objective: Optional[str] = None,
    metrics: Optional[dict[str, Any]] = None,
) -> str:
    """Verdict : une régression ferme la porte, sauf perte bornée acceptée.

    - une régression **non tolérée** interdit tout gain ;
    - avec un ``objective`` déclaré, son verdict de métrique commande : « gain »
      ⇒ gain (les autres métriques non régressées), sinon régression si des
      pertes ont été tolérées, sinon « non concluant » — un objectif non
      concluant ne rachète rien. Un objectif **hors qualité** (latence, appels)
      ne rachète pas non plus une perte tolérée tant qu'aucune métrique de
      :data:`QUALITY_METRICS` ne progresse : gagner 10 s en consommant 10 %
      d'appels de plus n'est pas un gain de résultat ;
    - sans objectif, une perte tolérée n'est rachetée que par un gain de
      **qualité** (:data:`QUALITY_METRICS`), jamais par un volume.
    """
    if regressions:
        return "regression"
    if objective:
        verdict = (metrics or {}).get(objective, {}).get("verdict")
        if verdict == "gain":
            # un objectif de coût ne rachète pas une perte tolérée : sans gain
            # de qualité, le bilan est une régression
            if (
                tolerated
                and objective not in QUALITY_METRICS
                and not (QUALITY_METRICS & set(gains))
            ):
                return "regression"
            return "gain"
        return "regression" if tolerated else "non concluant"
    if tolerated:
        return "gain" if QUALITY_METRICS & set(gains) else "regression"
    if gains:
        return "gain"
    return "non concluant"


def compare(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    tolerances: Optional[dict[str, Any]] = None,
    objective: Optional[str] = None,
    only: Optional[Iterable[str]] = None,
    min_cases: int = 1,
) -> dict[str, Any]:
    """Compare deux bancs et rend un verdict **qui peut être « non concluant »**.

    Sans ``only``, les deux bancs doivent porter les **mêmes cas** : comparer
    deux jeux différents ne mesure pas un réglage, il mesure deux questions.
    L'écart doit ensuite dépasser à la fois le minimum utile de la métrique et
    le double de la dispersion observée entre cas, sans quoi le bruit des
    moteurs explique aussi bien le résultat.

    ``tolerances`` déclare, pour une métrique **tolérable** (:data:`TOLERABLE`),
    une perte acceptée — absolue (un nombre), relative (``{"relative": 0.10}``)
    ou les deux. Une régression qui reste dans la borne est listée dans
    ``tolerated`` au lieu de fermer le verdict, mais elle n'ouvre un « gain »
    que si une métrique de qualité progresse aussi (ou si l'``objective``
    progresse, quand il est déclaré). La borne ne remplace jamais le bruit.

    ``objective`` nomme la métrique qui décide : ``gain`` sur elle ⇒ gain
    global, sinon pas de gain. Elle ne peut pas être aussi une tolérance.

    ``only`` restreint la comparaison à ces identifiants (early stopping,
    hold-out) : **les jeux complets peuvent différer**, seuls les ids demandés
    comptent — et chacun doit exister dans les deux bancs, sinon refus avec la
    liste ``missing``. ``min_cases`` est alors le garde-fou de couverture : sans
    assez de cas réellement mesurés, le verdict est « non concluant » (il ne dit
    rien de la qualité, exposée séparément en ``quality_cases``).

    **Le verdict prime** : il vient du couple médiane des deltas + dispersion
    (MAD). ``bootstrap_ci`` et ``ci_excludes_zero`` décrivent la dispersion de
    la médiane et **ne changent jamais le verdict** — un IC étroit ne promeut
    pas un « non concluant », un IC large n'annule pas un « gain ».
    """
    bounds, refused = validate_tolerances(tolerances)
    if refused:
        return {"comparable": False, "refused": refused}
    objective_name: Optional[str] = None
    if objective is not None:
        objective_name = str(objective)
        if objective_name not in METRICS:
            return {
                "comparable": False,
                "refused": [f"objectif inconnu : {objective_name}"],
            }
        if objective_name in bounds:
            return {
                "comparable": False,
                "refused": [
                    "l'objectif est aussi une tolérance : "
                    f"{objective_name} — une métrique ne peut pas être à la "
                    "fois le critère et la perte acceptée"
                ],
            }
    minimum_cases = max(0, int(min_cases or 0))
    tolerance_map = bounds if tolerances is not None else None
    cases_before = sorted(before.get("cases") or [])
    cases_after = sorted(after.get("cases") or [])
    compared = cases_before
    if only is None:
        if cases_before != cases_after:
            return {
                "comparable": False,
                "refused": [
                    "les deux bancs n'ont pas les mêmes cas : "
                    f"{len(cases_before)} contre {len(cases_after)}"
                ],
            }
    else:
        if isinstance(only, (str, bytes)):
            return {
                "comparable": False,
                "refused": [
                    "`only` doit être une liste d'identifiants de cas, pas une "
                    "chaîne"
                ],
            }
        wanted = list(dict.fromkeys(str(item) for item in only))
        if not wanted:
            return {
                "comparable": False,
                "refused": ["`only` est vide : aucun cas à comparer"],
            }
        missing = [
            case
            for case in wanted
            if case not in set(cases_before) or case not in set(cases_after)
        ]
        if missing:
            return {
                "comparable": False,
                "refused": [
                    "cas demandés absents d'un des deux bancs : " + ", ".join(missing)
                ],
                "missing": missing,
            }
        compared = sorted(wanted)
    comparison = _compare_cases(before, after, compared, tolerance_map, objective_name)
    per_category = _compare_by_category(
        before, after, compared, tolerance_map, objective_name
    )
    gains = comparison["gains"]
    regressions = comparison["regressions"]
    tolerated = comparison["tolerated"]
    measured = comparison["measured"]
    overall = _overall_verdict(
        regressions, gains, tolerated, objective_name, comparison["metrics"]
    )
    hint = "Vérifie les métriques non concluantes avant de généraliser."
    if len(measured) < minimum_cases:
        overall = "non concluant"
        hint = (
            f"Couverture insuffisante : {len(measured)} cas réellement mesurés "
            f"pour un minimum de {minimum_cases} — relance sur plus de cas (ou "
            "plus de répétitions pour ceux déjà joués) avant de trancher."
        )
    elif overall == "non concluant":
        hint = (
            "« non concluant » est un résultat : relance avec plus de répétitions "
            "avant de trancher."
        )
    result: dict[str, Any] = {
        "comparable": True,
        "cases": len(compared),
        "verdict": overall,
        "gains": gains,
        "regressions": regressions,
        "metrics": comparison["metrics"],
        "per_category": per_category,
        "measured_cases": len(measured),
        "quality_cases": len(comparison["quality"]),
        "min_cases": minimum_cases,
        "hint": hint,
    }
    if tolerance_map is not None:
        result["tolerated"] = tolerated
    if objective_name is not None:
        result["objective"] = objective_name
    if only is not None:
        result["only"] = compared
    return result


def _compare_cases(
    before: dict[str, Any],
    after: dict[str, Any],
    case_ids: list[str],
    tolerances: Optional[dict[str, Any]] = None,
    objective: Optional[str] = None,
) -> dict[str, Any]:
    """Verdict des métriques sur un ensemble de cas (global ou par catégorie).

    ``tolerances`` (bornes déjà validées) sort une régression bornée de la
    liste ``regressions`` : son verdict de métrique reste ``regression``, le
    détail de la borne est rappelé dans la métrique, et le nom part dans
    ``tolerated``. ``measured`` liste les cas mesurés, ``quality`` ceux qui
    portent au moins une métrique de qualité : ce sont deux comptages
    différents (un cas peut être mesuré sans être jugé sur la qualité).

    Chaque métrique porte en plus l'incertitude — ``bootstrap_ci``,
    ``ci_excludes_zero``, ``effect_size``, ``intra_case_variance`` et
    ``intra_case_variance_cases``. Ce sont des indications : le verdict reste
    celui de ``_verdict`` (médiane des deltas contre ``max(min_delta, 2×MAD)``)
    et n'en dépend jamais.
    """
    tolerance_map = tolerances or {}
    metrics: dict[str, Any] = {}
    regressions: list[str] = []
    gains: list[str] = []
    tolerated: list[str] = []
    measured: set[str] = set()
    quality: set[str] = set()
    for name, direction in METRICS.items():
        left = _per_case_metric(before, name)
        right = _per_case_metric(after, name)
        shared = sorted(set(case_ids) & set(left) & set(right))
        if not shared:
            metrics[name] = {"verdict": "non concluant", "reason": "aucune donnée"}
            continue
        measured.update(shared)
        if name in QUALITY_METRICS:
            quality.update(shared)
        deltas = [right[case] - left[case] for case in shared]
        delta = _median(deltas) or 0.0
        noise = _mad(deltas)
        verdict = _verdict(direction, delta, noise, MIN_DELTA.get(name, 0.0))
        before_median = _median([left[case] for case in shared])
        after_median = _median([right[case] for case in shared])
        interval = _bootstrap_median_ci(deltas, name, shared)
        metrics[name] = {
            "direction": direction,
            "before": before_median,
            "after": after_median,
            "delta": round(delta, 3),
            "noise": round(noise, 3),
            "min_delta": MIN_DELTA.get(name, 0.0),
            "cases": len(shared),
            "verdict": verdict,
            # incertitude : l'IC porte sur la **médiane** des deltas appariés
            "bootstrap_ci": interval,
            "ci_excludes_zero": not (interval[0] <= 0.0 <= interval[1]),
            "effect_size": (
                round(delta / abs(before_median), 3) if before_median else None
            ),
            "intra_case_variance": {
                "before": _intra_case_variance(before, name, shared),
                "after": _intra_case_variance(after, name, shared),
            },
            "intra_case_variance_cases": _intra_case_variance_cases(
                before, after, name, shared
            ),
        }
        tolerance = tolerance_map.get(name)
        if tolerance is not None:
            metrics[name]["tolerance"] = tolerance
        if verdict == "regression":
            if _tolerates(tolerance, delta, before_median):
                tolerated.append(name)
            else:
                regressions.append(name)
        elif verdict == "gain":
            gains.append(name)
    return {
        "verdict": _overall_verdict(regressions, gains, tolerated, objective, metrics),
        "gains": gains,
        "regressions": regressions,
        "tolerated": tolerated,
        "metrics": metrics,
        "measured": sorted(measured),
        "quality": sorted(quality),
    }


def _compare_by_category(
    before: dict[str, Any],
    after: dict[str, Any],
    case_ids: list[str],
    tolerances: Optional[dict[str, Any]] = None,
    objective: Optional[str] = None,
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
            entry: dict[str, Any] = {
                "cases": len(ids),
                "verdict": "non concluant",
                "gains": [],
                "regressions": [],
                "metrics": {},
                "reason": "moins de 2 cas",
            }
            if tolerances is not None:
                entry["tolerated"] = []
            if objective is not None:
                entry["objective"] = objective
            out[category] = entry
            continue
        comparison = _compare_cases(before, after, ids, tolerances, objective)
        entry = {
            "cases": len(ids),
            "metrics": comparison["metrics"],
            "gains": comparison["gains"],
            "regressions": comparison["regressions"],
            "verdict": comparison["verdict"],
        }
        if tolerances is not None:
            entry["tolerated"] = comparison["tolerated"]
        if objective is not None:
            entry["objective"] = objective
        out[category] = entry
    return out


def partition_cases(cases: Iterable[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Identifiants ``(train, holdout)`` d'un jeu de cas **tagués**.

    Le tag vit dans le cas (``split``), donc il voyage avec le fichier
    utilisateur et les cas livrés : un cas sans tag est ``train`` (anciennes
    données comprises). Les deux listes sont triées pour être comparables.
    """
    train: list[str] = []
    holdout: list[str] = []
    for case in cases or []:
        if not isinstance(case, dict):
            continue
        case_id = str(case.get("id") or "")
        if not case_id:
            continue
        (holdout if str(case.get("split") or "") == "holdout" else train).append(
            case_id
        )
    return sorted(train), sorted(holdout)


def split_cases(case_ids: Iterable[str], salt: str = "") -> tuple[list[str], list[str]]:
    """Partition **stable** ``(tuning, validation)`` d'identifiants de cas.

    Le tirage est un simple ordre par ``sha256("<salt>:<id>")`` : aucun aléa
    Python, donc la même partition à chaque exécution et sur toute machine. La
    validation prend la moitié **plafond** (16 cas → 8/8, 15 → 8/7, 8 → 4/4) :
    c'est le jeu qui ne doit jamais servir à choisir un réglage.

    **Repli** conservé pour les jeux **sans tags** : dès que des cas portent
    ``split="holdout"``, :func:`partition_cases` est la partition de référence
    et ``experiment`` ne l'utilise plus (le tirage par sel reste, lui,
    reproductible et documenté pour les anciens jeux).
    """

    def digest(case_id: str) -> str:
        return hashlib.sha256(f"{salt}:{case_id}".encode("utf-8")).hexdigest()

    ordered = sorted(
        {str(case_id) for case_id in case_ids}, key=lambda c: (digest(c), c)
    )
    validation_size = (len(ordered) + 1) // 2
    return sorted(ordered[validation_size:]), sorted(ordered[:validation_size])


__all__ = [
    "CASES_FILE_NAME",
    "DEFAULT_CASES",
    "DEFAULT_MAX_SECONDS",
    "DEFAULT_REPETITIONS",
    "METRICS",
    "MIN_DECISION_CASES",
    "MIN_DELTA",
    "QUALITY_METRICS",
    "RESULTS_DIRNAME",
    "TOLERABLE",
    "BOOTSTRAP_RESAMPLES",
    "compare",
    "default_cases",
    "load_cases",
    "partition_cases",
    "run",
    "save_cases",
    "split_cases",
    "summarize",
    "validate_tolerances",
]
