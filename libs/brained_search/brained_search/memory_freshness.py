"""Classes de fraîcheur de la mémoire de recherche (Mémoire/12.md, étape 1).

Le pipeline paie à chaque recherche une sélection, un scraping et une
synthèse, puis jette tout. La mémoire garde ce qui est déjà payé, mais une
page d'actualité n'a pas la même durée de vie qu'une définition de
mathématiques : chaque entrée reçoit donc une **fenêtre de validité**,
calculée à l'écriture à partir de sa classe métier.

Cinq classes fixes, mappées depuis les 21 catégories applicatives de
``categories.py`` — aucun bouton, aucun réglage exposé à l'agent : la classe
se déduit de la catégorie de la recherche qui a produit l'entrée.

- ``perishable`` : actualité et réseaux sociaux — 24 h pour un passage,
  72 h pour une synthèse ;
- ``conjuncture`` : finance, économie, géopolitique — 7 j / 30 j ;
- ``technical`` : IT, code, IA, cybersécurité — 30 j / 90 j ;
- ``general`` : tout le reste du web mouvant — 14 j / 60 j ;
- ``stable`` : académique, médical, juridique, sciences, histoire… —
  180 j / 365 j.

L'« archive permanente » (12.md, correction 4) est réservée aux classes
``general`` et ``stable``, **et** seulement si la page porte une date de
publication explicite et ancienne d'au moins un an : un pied de page
« © 2021 » sur une page de tarifs mouvante ne doit jamais rendre une page
immortelle. Une date absente ou ambiguë retombe sur le TTL de la classe,
ancré sur la date de collecte. Les classes périssables, conjoncturelles et
techniques n'ont jamais d'archive permanente : une doc Python de 2023
n'est pas éternellement vraie, elle est datée de 2023.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from .categories import SEARCH_CATEGORIES

#: Fenêtres par classe : ``passage_ttl_s`` (extraits), ``synthesis_ttl_s``
#: (synthèses), en secondes. Ordres de grandeur du dossier Mémoire
#: (Synthèse §5.2, 12.md) — la fraîcheur vit dans la fenêtre, pas dans un
#: score de récence.
CLASS_WINDOWS: dict[str, dict[str, int]] = {
    "perishable": {"passage_ttl_s": 24 * 3600, "synthesis_ttl_s": 72 * 3600},
    "conjuncture": {"passage_ttl_s": 7 * 86400, "synthesis_ttl_s": 30 * 86400},
    "technical": {"passage_ttl_s": 30 * 86400, "synthesis_ttl_s": 90 * 86400},
    "general": {"passage_ttl_s": 14 * 86400, "synthesis_ttl_s": 60 * 86400},
    "stable": {"passage_ttl_s": 180 * 86400, "synthesis_ttl_s": 365 * 86400},
}

#: Classes autorisées à devenir une archive permanente (12.md, correction 4).
PERMANENT_ALLOWED_CLASSES = frozenset({"general", "stable"})

#: Âge minimal (en jours) d'une date de publication explicite pour ouvrir une
#: archive permanente : en dessous, la fenêtre normale de la classe s'applique.
PERMANENT_MIN_AGE_DAYS = 365

#: Récence : simple départage à faible poids (Synthèse §5.2), jamais une
#: politique de fraîcheur. La fraîcheur réelle vit dans ``valid_until``.
RECENCY_WEIGHTS: dict[str, float] = {
    "perishable": 0.2,
    "conjuncture": 0.15,
    "technical": 0.15,
    "general": 0.1,
    "stable": 0.1,
}

#: Mapping catégorie applicative → classe. Toute catégorie de
#: ``SEARCH_CATEGORIES`` doit y figurer : le garde-fous ci-dessous lève sinon
#: à l'import, au moment précis où une catégorie est ajoutée.
CATEGORY_CLASSES: dict[str, str] = {
    "news": "perishable",
    "social_media": "perishable",
    "finance": "conjuncture",
    "economy": "conjuncture",
    "geopolitics": "conjuncture",
    "it": "technical",
    "coding": "technical",
    "ai": "technical",
    "cybersecurity": "technical",
    "general": "general",
    "legal": "stable",
    "medical": "stable",
    "academic": "stable",
    "astronomy": "stable",
    "chemistry": "stable",
    "history": "stable",
    "mythology": "stable",
    "physics": "stable",
    "psychology": "stable",
    "mathematics": "stable",
    "science_other": "stable",
}

for _name in SEARCH_CATEGORIES:
    assert _name in CATEGORY_CLASSES, f"Classe de fraîcheur manquante : {_name}"

#: Date ISO (``YYYY-MM-DD``) ou datetime ISO complet, sinon année seule
#: ``YYYY``. Les extracteurs Web rendent du texte libre (« il y a 3 jours »,
#: « © 2021 ») : une valeur qui ne colle pas à ces formes est **absente**
#: (``None``), jamais devinée — le TTL de la classe s'applique alors depuis
#: la date de collecte.
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
_YEAR_RE = re.compile(r"^\d{4}$")


def parse_iso_date(value: object) -> Optional[datetime]:
    """Date de publication normalisée depuis le texte libre de l'extraction.

    Rend une date UTC, ou ``None`` si la valeur est absente, ambiguë ou hors
    des formes reconnues. Le web rend des dates de pied de page et de gabarit
    sur des pages mouvantes : la prudence (pas de date) vaut mieux qu'une
    fausse date qui ouvrirait une archive permanente.
    """
    if not value:
        return None
    text = str(value).strip()
    if _ISO_DATE_RE.match(text):
        try:
            return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    if _ISO_DATETIME_RE.match(text):
        try:
            parsed = datetime.fromisoformat(text.replace(" ", "T", 1))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    # année seule (« 2023 ») : le 1ᵉʳ janvier de cette année, borne basse
    if _YEAR_RE.match(text):
        year = int(text)
        if 1990 <= year <= 2100:
            return datetime(year, 1, 1, tzinfo=timezone.utc)
    return None


def freshness_class(category: object) -> str:
    """Classe de fraîcheur d'une catégorie applicative (défaut ``general``)."""
    return CATEGORY_CLASSES.get(str(category or "general").strip().lower(), "general")


def recency_weight(category: object) -> float:
    """Poids de départage par récence d'une catégorie (0,1–0,2)."""
    return RECENCY_WEIGHTS.get(freshness_class(category), 0.1)


def validity_window(
    *,
    kind: str,
    category: object,
    published_at: Optional[datetime],
    fetched_at: Optional[datetime],
    now: Optional[datetime] = None,
) -> tuple[datetime, Optional[datetime]]:
    """Fenêtre ``[valid_from, valid_until)`` d'une entrée, calculée à l'écriture.

    - ``kind`` : ``passage`` (extrait) ou ``synthesis`` (synthèse) — les
      synthèses vivent plus longtemps parce qu'elles condensent plusieurs
      sources, mais jamais moins que leurs extraits ;
    - l'ancrage est ``published_at`` quand il est **connu et fiable**
      (``parse_iso_date``), sinon la date de collecte ``fetched_at`` ;
    - archive permanente (``valid_until=None``) : classe ``general`` ou
      ``stable``, date de publication explicite et âgée d'au moins un an —
      jamais pour les autres classes, même avec une vieille date.

    Rien n'est écrit sans fenêtre : ``valid_until`` vaut au pire l'horizon
    TTL de la classe, au mieux ``None`` (archive sans expiration).
    """
    now = now or datetime.now(timezone.utc)
    fetched = fetched_at or now
    anchor = published_at or fetched
    cls = freshness_class(category)
    ttl_s = CLASS_WINDOWS[cls][
        "synthesis_ttl_s" if kind == "synthesis" else "passage_ttl_s"
    ]
    valid_until: Optional[datetime] = anchor + timedelta(seconds=ttl_s)
    if (
        published_at is not None
        and cls in PERMANENT_ALLOWED_CLASSES
        and (now - published_at).days >= PERMANENT_MIN_AGE_DAYS
    ):
        valid_until = None
    return anchor, valid_until


def is_valid(valid_until: Optional[datetime], now: Optional[datetime] = None) -> bool:
    """Une entrée est-elle encore dans sa fenêtre (``None`` = archive) ?"""
    if valid_until is None:
        return True
    now = now or datetime.now(timezone.utc)
    return valid_until > now
