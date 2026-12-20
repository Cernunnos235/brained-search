"""Fusion des résultats : RRF (Reciprocal Rank Fusion), déduplication,
plafond de passages. Les scores d'origine (BM25, distance vectorielle, rang
SearXNG) ne sont pas comparables : on fusionne les *rangs*, puis un
cross-encoder unique classe l'ensemble (voir orchestrator.rerank).
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Iterable, Optional
from urllib.parse import urlsplit


def text_fingerprint(text: str) -> str:
    """Empreinte robuste d'un texte pour la déduplication (insensible à la
    casse, aux espaces et à la ponctuation)."""
    norm = re.sub(r"[^\w]+", " ", (text or "").lower()).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def ranking_key(identifier) -> str:
    """Clé de tri texte d'un identifiant (départage déterministe du RRF).

    Une URL reste elle-même — le tri est donc alphabétique —, un tuple
    ``(doc_id, extrait)`` devient son texte, et tout autre type passe par
    ``str()``. Comme on ne compare ensuite que ces textes, un mélange
    d'identifiants de types différents (donc non comparables) ne lève pas ;
    deux identifiants identiques partagent la même clé et ont déjà cumulé
    leurs scores.
    """
    if isinstance(identifier, str):
        return identifier
    try:
        return str(identifier)
    except Exception:  # un objet sans __str__ exploitable : nom du type suffit
        return f"<{type(identifier).__name__}>"


#: Index réel derrière chaque moteur ou fournisseur. Les moteurs ne sont pas
#: indépendants : Startpage, Decodo, ReefAPI et SerpApi lisent l'index Google,
#: DuckDuckGo interroge Bing. Deux d'entre eux qui rendent la même URL n'ont
#: donc pas corroboré l'information. La table est **extensible** : tout nom
#: absent est sa propre famille, il suffit d'ajouter une ligne pour rattacher
#: un nouveau fournisseur à un index déjà connu.
INDEX_FAMILIES: dict[str, str] = {
    "startpage": "google",
    "duckduckgo": "bing",
    "decodo": "google",
    "reefapi": "google",
    "keenable": "google",
    "serpapi": "google",
}


def index_family(name: Optional[str]) -> Optional[str]:
    """Famille (index réel) d'un nom de moteur ou de fournisseur, None si vide."""
    if not name:
        return None
    return INDEX_FAMILIES.get(name, name)


def rrf(
    ranked_lists: Iterable[list],
    k: int = 60,
    *,
    id_of=lambda x: x,
    weights: Optional[list[float]] = None,
) -> list[tuple]:
    """Reciprocal Rank Fusion sur plusieurs listes ordonnées.

    Retourne une liste [(item, score_rrf)] triée par score décroissant.
    Chaque liste est un classement (le rang 1 = meilleur). ``weights``
    pondère les classements : une liste issue d'une requête ou d'un moteur
    plus fiable pèse davantage. Un item présent dans plusieurs listes cumule
    donc les contributions, ce qui fait remonter les URL trouvées par
    plusieurs requêtes ou moteurs.

    À score égal, le départage ne dépend pas de l'ordre d'arrivée des listes :
    le tri est ``(-score, ranking_key(id_of(item)))``. Deux exécutions sur les
    mêmes classements rendent donc le même ordre, quel que soit l'ordre des
    sources (et l'ordre des plugins ajoutés).
    """
    scores: dict = {}
    items: dict = {}
    for i, lst in enumerate(ranked_lists):
        weight = 1.0
        if weights is not None and i < len(weights) and weights[i] is not None:
            weight = float(weights[i])
        if weight <= 0:
            continue
        for rank, item in enumerate(lst, start=1):
            key = id_of(item)
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
            # le premier classement rencontré fait foi pour l'objet renvoyé
            items.setdefault(key, item)
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], ranking_key(kv[0])))
    return [(items[key], score) for key, score in ranked]


def rrf_by_family(
    ranked_lists: Iterable[list],
    k: int = 60,
    *,
    id_of=lambda x: x,
    weights: Optional[list[float]] = None,
    family_of=lambda item: None,
) -> tuple[list[tuple], dict]:
    """RRF où un **index** ne vote qu'une fois par identifiant.

    La contribution d'un item reste ``weight/(k+rank)``, comme dans :func:`rrf`,
    mais elle est plafonnée par couple ``(id, famille)`` : pour chaque famille
    on garde le **maximum** des contributions, et le score d'un identifiant est
    la somme de ses familles. Deux moteurs qui lisent le même index ne
    comptent donc qu'une fois — Startpage et Google ne valent pas Google et
    Brave —, tandis qu'une URL réellement reprise par plusieurs index remonte.

    ``family_of(item)`` rend le nom de famille (un moteur, un fournisseur ou
    déjà un index : le nom est ramené à son index par :data:`INDEX_FAMILIES`),
    ou None quand il est inconnu — on retombe alors sur ``engine``, puis sur
    ``"unknown"``. Quand chaque famille n'apparaît qu'une fois par identifiant,
    le classement est identique à celui de :func:`rrf`.

    Retourne ``(classement [(item, score)], {id: familles triées})`` : le
    second membre porte la corroboration réelle de chaque identifiant.
    """
    best: dict = {}
    items: dict = {}
    families: dict = {}
    for i, lst in enumerate(ranked_lists):
        weight = 1.0
        if weights is not None and i < len(weights) and weights[i] is not None:
            weight = float(weights[i])
        if weight <= 0:
            continue
        for rank, item in enumerate(lst, start=1):
            key = id_of(item)
            family = index_family(
                family_of(item) or getattr(item, "engine", None) or "unknown"
            )
            contribution = weight / (k + rank)
            pair = (key, family)
            if contribution > best.get(pair, 0.0):
                best[pair] = contribution
            families.setdefault(key, set()).add(family)
            items.setdefault(key, item)
    scores: dict = {}
    for (key, _family), contribution in best.items():
        scores[key] = scores.get(key, 0.0) + contribution
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], ranking_key(kv[0])))
    return (
        [(items[key], score) for key, score in ranked],
        {key: sorted(names) for key, names in families.items()},
    )


def dedupe_by_text(
    items: list, text_of=lambda x: x.text, seen: set | None = None
) -> list:
    """Supprime les doublons de contenu (même empreinte normalisée)."""
    seen = seen if seen is not None else set()
    out = []
    for item in items:
        fp = text_fingerprint(text_of(item))
        if fp in seen:
            continue
        seen.add(fp)
        out.append(item)
    return out


# --- déduplication approximative (MinHash) --------------------------------
#
# Les pages copiées (syndication, miroirs, pagination) ne sont pas identiques
# au caractère près : l'empreinte exacte les laisse passer. MinHash estime la
# similarité de Jaccard des ensembles de shingles (3 mots) : deux textes dont
# la signature se ressemble à ``threshold`` près sont considérés comme une
# même page. Coût linéaire par page, et O(n²) sur les seules signatures.

_MINHASH_PERM = 64
_MINHASH_THRESHOLD = 0.8
_SHINGLE = 3
_MERSENNE = (1 << 61) - 1


def _permutation_salts(count: int = _MINHASH_PERM) -> list[tuple[int, int]]:
    """Coefficients (a, b) déterministes des ``count`` permutations."""
    salts = []
    for i in range(count):
        digest = hashlib.sha256(f"brained-minhash-{i}".encode()).digest()
        a = int.from_bytes(digest[:8], "big") % _MERSENNE or 1
        b = int.from_bytes(digest[8:16], "big") % _MERSENNE
        salts.append((a, b))
    return salts


_SALTS = _permutation_salts()


def _shingles(text: str, size: int = _SHINGLE) -> set[str]:
    words = re.findall(r"\w+", (text or "").lower(), re.UNICODE)
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def minhash_signature(text: str, num_perm: int = _MINHASH_PERM) -> tuple[int, ...]:
    """Signature MinHash d'un texte (minima des permutations de shingles)."""
    shingles = _shingles(text)
    if not shingles:
        return ()
    values = [
        int.from_bytes(
            hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big"
        )
        % _MERSENNE
        for s in shingles
    ]
    signature = []
    for a, b in _SALTS[:num_perm]:
        signature.append(min((a * value + b) % _MERSENNE for value in values))
    return tuple(signature)


def jaccard_estimate(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    """Similarité de Jaccard estimée depuis deux signatures MinHash."""
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def dedupe_near_duplicates(
    items: list,
    text_of=lambda x: x.text,
    *,
    threshold: float = _MINHASH_THRESHOLD,
    signatures: Optional[list[tuple[int, ...]]] = None,
) -> list:
    """Écarte les quasi-doublons (pages copiées) au-delà de ``threshold``."""
    known = list(signatures or [])
    out = []
    for item in items:
        signature = minhash_signature(text_of(item))
        if any(jaccard_estimate(signature, other) >= threshold for other in known):
            continue
        known.append(signature)
        out.append(item)
    return out


# --- fraîcheur ------------------------------------------------------------

_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%Y-%m")
_FRESHNESS_WINDOW = {
    "day": timedelta(days=1),
    "week": timedelta(days=7),
    "month": timedelta(days=31),
    "year": timedelta(days=365),
}


def parse_date(value: Optional[str]) -> Optional[date]:
    """Date d'une chaîne (ISO, RFC 2822, formats courants), ou None."""
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        pass
    try:
        return parsedate_to_datetime(text).date()
    except (TypeError, ValueError):
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def freshness_bonus(
    published: Optional[str],
    freshness: Optional[str],
    *,
    today: Optional[date] = None,
) -> float:
    """Bonus de classement pour une date de publication dans la fenêtre
    demandée (1.0 dans la fenêtre, dégressif ensuite, 0 si inconnue)."""
    day = parse_date(published)
    if day is None:
        return 0.0
    window = _FRESHNESS_WINDOW.get(freshness or "")
    now = today or date.today()
    age = (now - day).days
    if age < 0:
        return 0.5  # date future : suspecte, mais pas nulle
    if window is None:
        # sans fraîcheur demandée, on récompense seulement l'actualité
        window = _FRESHNESS_WINDOW["year"]
    if timedelta(days=age) <= window:
        return 1.0
    return max(0.0, 1.0 - age / max(1.0, window.days * 2))


#: Périodes reconnues, de la plus courte à la plus longue.
TIME_RANGE_ORDER = ("day", "week", "month", "year")
#: La date des moteurs est approximative : un jour de battement.
TIME_RANGE_TOLERANCE_DAYS = 1
#: Facteurs appliqués au score d'un hit selon sa date et la période demandée.
FRESHNESS_FACTOR_IN_WINDOW = 1.0
FRESHNESS_FACTOR_UNKNOWN = 0.6
FRESHNESS_FACTOR_OUT_OF_WINDOW = 0.2


def normalize_time_range(value) -> Optional[str]:
    """Période canonique (``day``, ``week``, ``month``, ``year``), sinon None."""
    if not value:
        return None
    text = str(value).strip().lower()
    return text if text in TIME_RANGE_ORDER else None


def most_restrictive_time_range(ranges: Iterable[Optional[str]]) -> Optional[str]:
    """La plus courte des périodes de la liste, ``None`` si aucune."""
    present = {normalize_time_range(value) for value in ranges or ()}
    for candidate in TIME_RANGE_ORDER:
        if candidate in present:
            return candidate
    return None


def time_range_start(
    time_range, *, today: Optional[date] = None
) -> Optional[date]:
    """Premier jour couvert par la période (tolérance comprise), ou None."""
    period = normalize_time_range(time_range)
    if period is None:
        return None
    now = today or datetime.now(timezone.utc).date()
    return (
        now
        - _FRESHNESS_WINDOW[period]
        - timedelta(days=TIME_RANGE_TOLERANCE_DAYS)
    )


def is_before_time_range(
    published: Optional[str], time_range, *, today: Optional[date] = None
) -> Optional[bool]:
    """Vrai si la date est connue et antérieure à la fenêtre ; None sans date
    ou sans période ; faux si la date est dans la fenêtre ou future."""
    start = time_range_start(time_range, today=today)
    day = parse_date(published)
    if start is None or day is None:
        return None
    return day < start


def split_by_time_range(
    hits: list, time_range, *, today: Optional[date] = None
) -> tuple[list, list]:
    """``(gardés, écartés)`` : écarte les hits datés avant la fenêtre.

    Les hits sans date et à date future sont gardés.
    """
    kept: list = []
    dropped: list = []
    for hit in hits:
        if (
            is_before_time_range(
                getattr(hit, "published", None), time_range, today=today
            )
            is True
        ):
            dropped.append(hit)
        else:
            kept.append(hit)
    return kept, dropped


def freshness_factor(
    published: Optional[str], time_range, *, today: Optional[date] = None
) -> float:
    """Multiplicateur de fraîcheur : 1.0 sans période ou dans la fenêtre,
    0.6 si la date est inconnue ou future, 0.2 si elle précède la fenêtre."""
    period = normalize_time_range(time_range)
    if period is None:
        return FRESHNESS_FACTOR_IN_WINDOW
    day = parse_date(published)
    if day is None:
        return FRESHNESS_FACTOR_UNKNOWN
    now = today or datetime.now(timezone.utc).date()
    if day > now:
        return FRESHNESS_FACTOR_UNKNOWN
    start = time_range_start(period, today=now)
    if start is not None and day < start:
        return FRESHNESS_FACTOR_OUT_OF_WINDOW
    return FRESHNESS_FACTOR_IN_WINDOW


def date_from_url(url: Optional[str]) -> Optional[str]:
    """Date ``AAAA-MM-JJ`` lue dans le chemin (``/2026/12/19/`` ou
    ``/2026-12-19``), format des sites d'actualité ; None sinon.

    Indice pour sel_LLM uniquement, jamais utilisé pour exclure ou pénaliser.
    """
    path = urlsplit(url or "").path
    match = re.search(r"/(\d{4})/(\d{1,2})/(\d{1,2})(?:/|$)", path) or re.search(
        r"/(\d{4})-(\d{1,2})-(\d{1,2})(?:/|$)", path
    )
    if not match:
        return None
    year, month, day = (int(part) for part in match.groups())
    try:
        date(year, month, day)
    except ValueError:
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def estimate_tokens(text: str) -> int:
    """Estimation grossière du nombre de tokens (~4 caractères par token).

    À défaut de tokenizer, c'est l'unité utilisée pour plafonner l'entrée de
    sum_LLM : ``max_tokens`` doit rester des tokens, pas des caractères.
    """
    return max(1, len(text or "") // 4)


def cap_passages(
    passages: list, max_passages: int, max_tokens: int, token_of=estimate_tokens
) -> list:
    """Applique les plafonds globaux (nombre de passages, tokens)."""
    out = passages[:max_passages]
    total = 0
    kept: list = []
    for p in out:
        t = token_of(p.text if hasattr(p, "text") else str(p))
        if total + t > max_tokens and kept:
            break
        kept.append(p)
        total += t
    return kept


def cap_per_source(
    passages: list,
    *,
    max_per_url: int = 7,
    max_per_domain: int = 10,
    url_of=lambda p: getattr(p, "url", "") or getattr(p, "source", ""),
    round_robin: bool = True,
) -> list:
    """Plafonne les passages par URL puis par domaine.

    Sans ce plafond, une page très longue (ou dupliquée par domaine) remplit
    tout le contexte et masque les autres sources. ``round_robin`` conserve
    la diversité : à ordre d'entrée égal, on alterne les sources au lieu de
    servir d'abord tous les passages de la première page.
    """
    from urllib.parse import urlsplit

    def _domain(p) -> str:
        url = url_of(p)
        host = (urlsplit(url).netloc or "").lower() if url else ""
        return host[4:] if host.startswith("www.") else host

    if round_robin:
        buckets: dict[str, list] = {}
        order: list[str] = []
        for p in passages:
            key = url_of(p) or _domain(p) or "?"
            if key not in buckets:
                buckets[key] = []
                order.append(key)
            buckets[key].append(p)
        interleaved: list = []
        position = 0
        while True:
            added = False
            for key in order:
                bucket = buckets[key]
                if position < len(bucket):
                    interleaved.append(bucket[position])
                    added = True
            if not added:
                break
            position += 1
        passages = interleaved

    per_url: dict[str, int] = {}
    per_domain: dict[str, int] = {}
    kept = []
    for p in passages:
        url_key = url_of(p) or "?"
        domain_key = _domain(p)
        if per_url.get(url_key, 0) >= max_per_url:
            continue
        if domain_key and per_domain.get(domain_key, 0) >= max_per_domain:
            continue
        per_url[url_key] = per_url.get(url_key, 0) + 1
        if domain_key:
            per_domain[domain_key] = per_domain.get(domain_key, 0) + 1
        kept.append(p)
    return kept


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", (text or "").lower(), re.UNICODE)


def bm25_scores(
    query: str, texts: list[str], k1: float = 1.5, b: float = 0.75
) -> list[float]:
    """Score BM25 de chaque texte par rapport à ``query`` (pur Python, sans
    dépendance) : repli de classement local quand aucun cross-encoder n'est
    configuré, pour que les passages Web ne soient pas pénalisés à l'arrivée.
    """
    q_tokens = _tokenize(query)
    docs_tokens = [_tokenize(t) for t in texts]
    n = len(docs_tokens)
    if not n:
        return []
    avgdl = sum(len(d) for d in docs_tokens) / n
    df: dict[str, int] = {}
    for d in docs_tokens:
        for term in set(d):
            df[term] = df.get(term, 0) + 1
    scores: list[float] = []
    for d in docs_tokens:
        dl = len(d)
        tf: dict[str, int] = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        score = 0.0
        for t in q_tokens:
            if t not in df:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            f = tf.get(t, 0)
            score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / (avgdl or 1.0)))
        scores.append(score)
    return scores
