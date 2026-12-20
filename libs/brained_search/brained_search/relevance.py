"""Métriques de pertinence du banc : nDCG, MRR, rappel et part d'autorité.

Le banc compare des réglages, pas des réponses : il ne conserve ni extrait ni
texte. Une **vérité terrain** (gold set) déclare, pour chaque requête, les
sources qui devraient sortir — par URL exacte ou par domaine, avec une note
(``2`` : pertinente **et** officielle, ``1`` : pertinente) — et ces fonctions la
confrontent au classement rendu par l'orchestrateur. Tout est local : aucune
requête réseau.

Le gold set livré (``data/gold_consumer_fr.json``, 20 requêtes de la vie
quotidienne) se valide avec ``python -m brained_search.relevance [fichier]``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from .citations import normalize_for_match
from .llm2 import root_domain
from .providers.base import normalize_url

#: Découpages du classement : part d'autorité à 5, nDCG/MRR à 10, rappel à 20.
DEFAULT_KS: tuple[int, int, int] = (5, 10, 20)

#: Noms des métriques de pertinence d'une ligne de banc (découpages par défaut).
RELEVANCE_METRICS: tuple[str, ...] = (
    "ndcg_at_10",
    "mrr_at_10",
    "recall_at_20",
    "authority_share_at_5",
)

#: Gold set livré : des requêtes de consommation courante en français.
DEFAULT_GOLD_PATH = Path(__file__).resolve().parent / "data" / "gold_consumer_fr.json"

#: Champs obligatoires d'un cas de gold set.
GOLD_FIELDS: tuple[str, ...] = ("id", "query", "category", "lang", "country")

#: Notes admises : ``2`` officielle et pertinente, ``1`` pertinente.
GOLD_GRADES: tuple[int, ...] = (2, 1)


def _relevant_entries(gold: Any) -> list[dict[str, Any]]:
    """Entrées pertinentes d'un cas de gold set, ou d'une liste d'entrées."""
    if isinstance(gold, dict):
        gold = gold.get("relevant")
    if not isinstance(gold, (list, tuple)):
        return []
    return [entry for entry in gold if isinstance(entry, dict)]


def _entry_url(entry: dict[str, Any]) -> str:
    """URL normalisée de l'entrée (chaîne vide si elle n'en déclare pas)."""
    raw = str(entry.get("url") or "").strip()
    return normalize_url(raw) if raw else ""


def _entry_domain(entry: dict[str, Any]) -> str:
    """Domaine de l'entrée, sans ``www.`` (l'entrée peut le donner en clair)."""
    raw = str(entry.get("domain") or "").strip().lower()
    if not raw:
        return ""
    if "://" not in raw:
        raw = "https://" + raw.strip("/")
    return root_domain(raw)


def _entry_grade(entry: dict[str, Any]) -> float:
    """Note de pertinence de l'entrée ; ``1`` quand elle est absente."""
    try:
        grade = float(entry.get("grade"))
    except (TypeError, ValueError):
        return 1.0
    return grade if grade >= 1 else 1.0


def _matches(entry: dict[str, Any], url: str, host: str, norm: str) -> bool:
    """L'entrée désigne-t-elle cette URL : URL exacte ou domaine suffixe."""
    target = _entry_url(entry)
    if target and target == norm:
        return True
    domain = _entry_domain(entry)
    return bool(domain) and (host == domain or host.endswith("." + domain))


def _matched_indexes(entries: list[dict[str, Any]], url: str) -> list[int]:
    """Indices des entrées pertinentes qui désignent ``url``."""
    norm = normalize_url(url)
    host = root_domain(url)
    if not norm or not host:
        return []
    return [
        index for index, entry in enumerate(entries) if _matches(entry, url, host, norm)
    ]


def _grades(
    ranked_urls: Iterable[str], entries: list[dict[str, Any]], k: int
) -> list[float]:
    """Note de chaque URL classée (0 sans correspondance), tronquée à ``k``."""
    grades: list[float] = []
    for url in list(ranked_urls)[: max(0, int(k))]:
        indexes = _matched_indexes(entries, str(url or ""))
        grades.append(max((_entry_grade(entries[i]) for i in indexes), default=0.0))
    return grades


def _dcg(grades: Sequence[float]) -> float:
    """DCG à gain linéaire : ``sum(grade_i / log2(i + 1))``."""
    return sum(
        grade / math.log2(position + 1) for position, grade in enumerate(grades, 1)
    )


def ndcg_at_k(ranked_urls: Iterable[str], gold: Any, k: int) -> float:
    """nDCG@k à gain **linéaire** (la note du gold), idéal trié par note.

    ``1.0`` quand le classement place les sources du gold dans l'ordre idéal,
    ``0.0`` sans aucune correspondance — ou sans entrée pertinente.
    """
    entries = _relevant_entries(gold)
    if not entries:
        return 0.0
    actual = _dcg(_grades(ranked_urls, entries, k))
    ideal = _dcg(sorted((_entry_grade(entry) for entry in entries), reverse=True)[:k])
    return actual / ideal if ideal else 0.0


def mrr_at_k(ranked_urls: Iterable[str], gold: Any, k: int) -> float:
    """Inverse du rang de la **première** source pertinente (note ≥ 1) à ``k``."""
    entries = _relevant_entries(gold)
    for position, grade in enumerate(_grades(ranked_urls, entries, k), 1):
        if grade >= 1:
            return 1.0 / position
    return 0.0


def recall_at_k(ranked_urls: Iterable[str], gold: Any, k: int) -> float:
    """Part des entrées du gold retrouvées dans les ``k`` premières URL."""
    entries = _relevant_entries(gold)
    if not entries:
        return 0.0
    found: set[int] = set()
    for url in list(ranked_urls)[: max(0, int(k))]:
        found.update(_matched_indexes(entries, str(url or "")))
    return len(found) / len(entries)


def authority_share_at_k(ranked_urls: Iterable[str], gold: Any, k: int) -> float:
    """Part des ``k`` premières URL dont le domaine est **officiel** au gold.

    Un domaine est officiel quand une entrée du gold le déclare
    ``official: true`` (entrée ``domain``, ou hôte d'une entrée ``url``) : c'est
    le gold qui tranche, jamais une liste de suffixes codée en dur. ``0.0``
    quand le top-k est vide.
    """
    official = {
        domain
        for entry in _relevant_entries(gold)
        if entry.get("official") is True
        for domain in (_entry_domain(entry) or root_domain(_entry_url(entry)),)
        if domain
    }
    top = list(ranked_urls)[: max(0, int(k))]
    if not top:
        return 0.0
    hits = 0
    for url in top:
        host = root_domain(str(url or ""))
        if host and any(
            host == domain or host.endswith("." + domain) for domain in official
        ):
            hits += 1
    return hits / len(top)


def _passage_urls(passages: Iterable[Any]) -> list[str]:
    """URL des passages, dans l'ordre du classement final et sans doublon.

    Un même document rend plusieurs passages : les compter plusieurs fois
    gonflerait artificiellement le nDCG. ``source`` sert de repli quand ``url``
    manque (vieux journal, passage RAG).
    """
    urls: list[str] = []
    seen: set[str] = set()
    for passage in passages or []:
        url = getattr(passage, "url", None) or getattr(passage, "source", None)
        if not isinstance(url, str) or not url.strip():
            continue
        norm = normalize_url(url)
        if norm and norm not in seen:
            seen.add(norm)
            urls.append(url)
    return urls


def evaluate_passages(
    passages: Iterable[Any],
    gold_case: dict[str, Any],
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, Optional[float]]:
    """Métriques de pertinence d'un résultat, aux découpages ``ks``.

    ``ks`` fixe les trois découpages, du plus serré au plus large : part
    d'autorité, nDCG/MRR, rappel. Les valeurs par défaut donnent les quatre
    clés du banc (``ndcg_at_10``, ``mrr_at_10``, ``recall_at_20``,
    ``authority_share_at_5``). Tout vaut ``None`` quand le cas ne déclare aucune
    entrée pertinente : c'est une absence de donnée, pas un zéro.
    """
    cutoffs = [int(k) for k in ks]
    if len(cutoffs) != 3:
        raise ValueError("ks doit donner trois découpages (autorité, nDCG/MRR, rappel)")
    small, middle, large = cutoffs
    names = (
        f"ndcg_at_{middle}",
        f"mrr_at_{middle}",
        f"recall_at_{large}",
        f"authority_share_at_{small}",
    )
    entries = _relevant_entries(gold_case)
    if not entries:
        return dict.fromkeys(names)
    urls = _passage_urls(passages)
    return {
        names[0]: ndcg_at_k(urls, entries, middle),
        names[1]: mrr_at_k(urls, entries, middle),
        names[2]: recall_at_k(urls, entries, large),
        names[3]: authority_share_at_k(urls, entries, small),
    }


def _clean_url(entry_label: str, url: str) -> str:
    """URL absolue http(s) d'une entrée, ou ``ValueError`` explicite."""
    norm = normalize_url(url)
    parts = norm.split("://", 1)
    host = parts[1].split("/")[0] if len(parts) == 2 else ""
    if parts[0] not in ("http", "https") or not host:
        raise ValueError(f"{entry_label}: URL invalide « {url} » (http(s) attendu)")
    return url


def _clean_domain(entry_label: str, domain: str) -> str:
    """Domaine nu d'une entrée, ou ``ValueError`` explicite."""
    if "://" in domain or "/" in domain:
        raise ValueError(
            f"{entry_label}: « {domain} » n'est pas un domaine nu "
            "(pas de schéma ni de chemin — utilisez « url » pour une page)"
        )
    cleaned = domain.strip().strip(".").lower()
    if "." not in cleaned or " " in cleaned:
        raise ValueError(f"{entry_label}: domaine invalide « {domain} »")
    return cleaned


def _clean_relevant(case_label: str, raw: Any) -> list[dict[str, Any]]:
    """Entrées ``relevant`` validées (URL ou domaine, note, caractère officiel)."""
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{case_label}: « relevant » doit être une liste non vide")
    entries: list[dict[str, Any]] = []
    for position, entry in enumerate(raw):
        entry_label = f"{case_label}, relevant[{position}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{entry_label}: objet attendu")
        url = str(entry.get("url") or "").strip()
        domain = str(entry.get("domain") or "").strip()
        if not url and not domain:
            raise ValueError(f"{entry_label}: « url » ou « domain » est requis")
        grade = entry.get("grade")
        if isinstance(grade, bool) or grade not in GOLD_GRADES:
            raise ValueError(
                f"{entry_label}: « grade » doit valoir 2 (officielle) ou 1 (pertinente)"
            )
        official = entry.get("official")
        if not isinstance(official, bool):
            raise ValueError(f"{entry_label}: « official » doit être un booléen")
        cleaned: dict[str, Any] = {"grade": int(grade), "official": official}
        if url:
            cleaned["url"] = _clean_url(entry_label, url)
        if domain:
            cleaned["domain"] = _clean_domain(entry_label, domain)
        entries.append(cleaned)
    return entries


def load_gold(path: str | Path) -> list[dict[str, Any]]:
    """Charge et valide un gold set ; ``ValueError`` clair si mal formé.

    Format : ``{"cases": [...]}`` (ou directement la liste). Chaque cas porte
    ``id``, ``query``, ``category``, ``lang``, ``country``, une liste
    ``relevant`` non vide, et éventuellement ``expect`` (termes qu'une bonne
    réponse contient). Les entrées ``relevant`` sont rendues normalisées :
    ``{"grade": 2, "official": true, "domain": "ameli.fr"}`` par exemple.
    """
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"gold set illisible : {source} ({exc})") from exc
    except ValueError as exc:
        raise ValueError(
            f"gold set n'est pas du JSON valide : {source} ({exc})"
        ) from exc
    cases = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(cases, list) or not cases:
        raise ValueError("gold set vide : « cases » doit être une liste non vide")
    loaded: list[dict[str, Any]] = []
    seen: set[str] = set()
    for position, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"cas #{position + 1}: objet attendu")
        case_id = str(case.get("id") or "").strip()
        label = f"cas « {case_id} »" if case_id else f"cas #{position + 1}"
        for field in GOLD_FIELDS:
            value = case.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label}: champ « {field} » manquant ou vide")
        if case_id in seen:
            raise ValueError(f"{label}: identifiant déjà présent dans le gold set")
        seen.add(case_id)
        cleaned: dict[str, Any] = {
            field: str(case[field]).strip() for field in GOLD_FIELDS
        }
        cleaned["id"] = case_id
        expect_raw = case.get("expect")
        if expect_raw is not None:
            if not isinstance(expect_raw, list):
                raise ValueError(f"{label}: « expect » doit être une liste de termes")
            expect = [
                normalize_for_match(str(term))
                for term in expect_raw
                if str(term or "").strip()
            ]
            if expect:
                cleaned["expect"] = list(dict.fromkeys(expect))
        cleaned["relevant"] = _clean_relevant(label, case.get("relevant"))
        loaded.append(cleaned)
    return loaded


def gold_cases(gold: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cas de banc dérivés du gold set (format attendu par ``benchmark.run``).

    ``brief`` porte la requête (c'est le champ que lit :func:`benchmark.run`),
    ``query`` la conserve telle quelle, et ``relevant`` voyage avec le cas :
    c'est la vérité terrain que lit ``evaluate_passages``. ``expect`` est
    normalisé comme le texte des passages (casse, accents, ponctuation).
    """
    cases: list[dict[str, Any]] = []
    for case in gold:
        label = f"cas « {case.get('id')} »"
        relevant = _clean_relevant(label, case.get("relevant"))
        query = str(case["query"])
        built: dict[str, Any] = {
            "id": str(case["id"]),
            "category": str(case["category"]),
            "brief": query,
            "query": query,
            "relevant": relevant,
        }
        expect = [
            normalize_for_match(str(term))
            for term in (case.get("expect") or [])
            if str(term or "").strip()
        ]
        if expect:
            built["expect"] = list(dict.fromkeys(expect))
        cases.append(built)
    return cases


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Valide un gold set et imprime ses comptes par cas (hors ligne)."""
    args = list(sys.argv[1:] if argv is None else argv)
    path = Path(args[0]) if args else DEFAULT_GOLD_PATH
    try:
        cases = load_gold(path)
    except ValueError as exc:
        print(f"gold set invalide : {exc}")
        return 1
    print(f"{len(cases)} cas — {path}")
    for case in cases:
        relevant = case["relevant"]
        official = sum(1 for entry in relevant if entry["official"])
        grade2 = sum(1 for entry in relevant if entry["grade"] == 2)
        print(
            f"{case['id']:<32} {case['category']:<8} "
            f"pertinents={len(relevant):>2} officiels={official} "
            f"grade2={grade2} expect={len(case.get('expect') or [])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
