"""Plan de recherche déduit du brief par sel_LLM (interface graphique seulement).

Onglet « Unified search » : l'utilisateur n'a plus à inventer ses ensembles de
mots-clés. À partir du seul brief, sel_LLM propose :

- 2 à 4 requêtes (un ensemble de mots-clés par requête, comme le champ de
  saisie) ;
- les langues de recherche (une requête SearXNG par langue, voir
  ``models.MAX_LANGUAGES``) ;
- la fraîcheur (``day``, ``week``, ``month``, ``year`` ou aucune) ;
- la catégorie SearXNG (``general``, ``news``, ``science``, ``it``).

Réglage d'interface : le **serveur MCP** (port 8765) n'appelle jamais ce
module, ses clients choisissant explicitement leurs requêtes. Le plan ne
remplace que les champs laissés vides : une valeur saisie l'emporte toujours.

Repli silencieux : sel_LLM indisponible, JSON invalide ou délai dépassé ->
``(None, raison)``, et l'interface redemande les mots-clés comme avant.

Budget : ``config.plan_timeout_s`` (``BRAINED_PLAN_TIMEOUT_S``, 45 s par
défaut), **distinct** de ``llm2_timeout_s`` qui borne les appels sel_LLM de la
recherche elle-même : un petit modèle met couramment plus de 15 s à rédiger un
plan complet, et le plan s'exécute avant que la deadline de la recherche ne
commence.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional

from .config import LLMCallable
from .llm2 import _parse_payload, call_llm
from .models import MAX_LANGUAGES, MAX_TERMS_PER_SET

logger = logging.getLogger(__name__)

# Bornes du plan (le prompt les annonce au modèle et le parseur les applique :
# un modèle bavard ne peut pas faire exploser le nombre de requêtes).
MIN_QUERIES = 2
MAX_QUERIES = 4
MAX_PLAN_TERMS = MAX_TERMS_PER_SET

# Catégories que le plan peut demander : les quatre qui couvrent les besoins
# courants. Les autres catégories de l'instance restent sélectionnables à la
# main dans l'onglet.
PLAN_CATEGORIES = ("general", "news", "science", "it")

PLAN_FRESHNESS = ("day", "week", "month", "year")

# Codes de langue acceptés (ceux proposés par l'interface) et noms complets
# que le modèle rend parfois à la place du code.
PLAN_LANGUAGES = (
    "fr",
    "en",
    "de",
    "es",
    "it",
    "pt",
    "nl",
    "ar",
    "zh",
    "ja",
    "ru",
)
_LANGUAGE_ALIASES = {
    "french": "fr",
    "francais": "fr",
    "français": "fr",
    "english": "en",
    "anglais": "en",
    "german": "de",
    "allemand": "de",
    "spanish": "es",
    "espagnol": "es",
    "italian": "it",
    "italien": "it",
    "portuguese": "pt",
    "portugais": "pt",
    "dutch": "nl",
    "neerlandais": "nl",
    "néerlandais": "nl",
    "arabic": "ar",
    "arabe": "ar",
    "chinese": "zh",
    "chinois": "zh",
    "japanese": "ja",
    "japonais": "ja",
    "russian": "ru",
    "russe": "ru",
}

_FRESHNESS_ALIASES = {
    "today": "day",
    "24h": "day",
    "last 24 hours": "day",
    "7d": "week",
    "last 7 days": "week",
    "30d": "month",
    "last 30 days": "month",
    "12m": "year",
    "last 12 months": "year",
}
_NO_FRESHNESS = ("", "any", "none", "all", "all dates", "any date", "no")


PLAN_PROMPT = """Tu es un planificateur de requêtes de recherche web.

Brief :
{brief}

Déduis de ce brief un plan de recherche minimal : {min_queries} à {max_queries}
requêtes, les langues dans lesquelles chercher, la fraîcheur attendue des
résultats et la catégorie SearXNG la plus adaptée.

Règles :
- "queries" : {min_queries} à {max_queries} requêtes, chacune 1 à {max_terms}
  termes. Un terme de plusieurs mots reste une expression (sans guillemets).
  Chaque requête couvre un aspect distinct du brief : pas {max_queries}
  reformulations du même mot. Aucun opérateur (`site:`, `after:`, `before:`,
  `filetype:`) : la fraîcheur est transmise séparément.
- "lang" : 1 à {max_languages} codes parmi {languages}, du plus probable au
  moins probable (une requête SearXNG est émise par langue). Choisis la langue
  des sources attendues, pas celle du brief.
- "freshness" : \"day\", \"week\", \"month\", \"year\", ou \"\" quand le brief
  ne demande aucune fraîcheur particulière.
- "category" : une seule valeur parmi {categories}. \"news\" pour l'actualité
  récente, \"science\" pour la recherche académique, \"it\" pour
  l'informatique et les logiciels, \"general\" sinon.

Réponds UNIQUEMENT en JSON valide :
{{"queries": [["terme", "expression"], ["terme"]], "lang": ["fr"], \
"freshness": "week", "category": "general"}}
"""


@dataclass
class ResearchPlan:
    """Plan de recherche proposé par sel_LLM (champs tous exploitables tels quels)."""

    keyword_sets: list[list[str]] = field(default_factory=list)
    lang: list[str] = field(default_factory=list)
    freshness: Optional[str] = None
    categories: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Résumé d'une ligne, affiché dans le statut de la recherche."""
        queries = " | ".join(", ".join(terms) for terms in self.keyword_sets)
        parts = [f"queries: {queries}"]
        if self.lang:
            parts.append("lang: " + ", ".join(self.lang))
        parts.append("freshness: " + (self.freshness or "any"))
        parts.append("category: " + (", ".join(self.categories) or "general"))
        return " · ".join(parts)

    def keyword_text(self) -> str:
        """Le plan au format du champ de saisie (une requête par ligne)."""
        return "\n".join(", ".join(terms) for terms in self.keyword_sets)


def _as_items(value) -> list:
    """Valeurs d'un champ : liste telle quelle, chaîne découpée sur les virgules."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, dict):
        return list(value.values())
    return [value]


def _terms_of(query) -> list[str]:
    """Termes d'une requête : liste, ou chaîne découpée sur les virgules.

    Le modèle rend tantôt ``["rag", "hybride"]``, tantôt ``"rag, hybride"`` :
    les deux formes donnent le même ensemble de mots-clés. Les guillemets
    éventuels sont retirés (le terme sera recité pour SearXNG).
    """
    terms: list[str] = []
    for item in _as_items(query):
        for part in str(item).split(","):
            term = " ".join(part.split()).strip().strip('"').strip()
            if term and term.lower() not in {t.lower() for t in terms}:
                terms.append(term)
            if len(terms) >= MAX_PLAN_TERMS:
                return terms
    return terms


def _normalize_languages(value) -> list[str]:
    """Codes de langue valides, dédupliqués et bornés à ``MAX_LANGUAGES``."""
    out: list[str] = []
    for item in _as_items(value):
        for part in str(item).split(","):
            code = part.strip().lower().replace("_", "-").split("-")[0]
            code = _LANGUAGE_ALIASES.get(code, code)
            if code in PLAN_LANGUAGES and code not in out:
                out.append(code)
            if len(out) >= MAX_LANGUAGES:
                return out
    return out


def _normalize_freshness(value) -> Optional[str]:
    """Fraîcheur valide, ou ``None`` (aucune contrainte de date)."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    text = " ".join(str(value or "").split()).lower()
    if text in _NO_FRESHNESS:
        return None
    text = _FRESHNESS_ALIASES.get(text, text)
    return text if text in PLAN_FRESHNESS else None


def _normalize_categories(value) -> list[str]:
    """Une seule catégorie SearXNG, parmi celles que le plan peut demander."""
    for item in _as_items(value):
        for part in str(item).split(","):
            name = " ".join(part.split()).lower()
            if name in PLAN_CATEGORIES:
                return [name]
    return []


def parse_plan(raw: str, *, max_queries: int = MAX_QUERIES) -> Optional[ResearchPlan]:
    """Plan depuis la sortie JSON de sel_LLM, ou ``None`` si inexploitable.

    Tolère les fences Markdown et le texte autour du JSON (comme
    ``llm2.parse_selection_numbers``), les synonymes de clés et les deux formes de
    requêtes (liste de termes ou chaîne à virgules). Une réponse sans requête
    exploitable est rejetée : un plan vide ne vaut pas mieux que la saisie
    manuelle.
    """
    parsed = _parse_payload(raw or "")
    if parsed is None:
        return None
    raw_queries = (
        parsed.get("queries")
        or parsed.get("keyword_sets")
        or parsed.get("keywordSets")
        or []
    )
    if isinstance(raw_queries, str) and "\n" in raw_queries:
        # une requête par ligne : forme fréquente chez les petits modèles
        raw_queries = raw_queries.splitlines()
    keyword_sets: list[list[str]] = []
    seen: set[str] = set()
    for query in _as_items(raw_queries):
        terms = _terms_of(query)
        if not terms:
            continue
        key = " ".join(t.lower() for t in terms)
        if key in seen:
            continue
        seen.add(key)
        keyword_sets.append(terms)
        if len(keyword_sets) >= max_queries:
            break
    if not keyword_sets:
        return None
    return ResearchPlan(
        keyword_sets=keyword_sets,
        lang=_normalize_languages(parsed.get("lang") or parsed.get("languages")),
        freshness=_normalize_freshness(parsed.get("freshness")),
        categories=_normalize_categories(
            parsed.get("category") or parsed.get("categories")
        ),
    )


async def plan_research(
    llm2: Optional[LLMCallable],
    brief: str,
    *,
    timeout_s: float = 45.0,
) -> tuple[Optional[ResearchPlan], str]:
    """sel_LLM déduit le plan de recherche du brief.

    Retourne ``(plan, "")`` en cas de succès, sinon ``(None, raison)`` où la
    raison est une phrase courte affichable dans l'interface (« no answer
    within 45 s », « the answer was not a usable plan: … ») : l'utilisateur
    doit savoir s'il a affaire à un modèle trop lent, absent ou bavard, au lieu
    d'un « échec » indifférencié.

    Un seul appel, borné par ``timeout_s`` (``config.plan_timeout_s``, et non
    le budget sel_LLM de la recherche : le plan s'exécute avant elle). Rien n'est
    levé : en cas d'échec, l'interface redemande les mots-clés.
    """
    if llm2 is None:
        return None, "no sel_LLM configured"
    brief = (brief or "").strip()
    if not brief:
        return None, "empty brief"
    prompt = PLAN_PROMPT.format(
        brief=brief,
        min_queries=MIN_QUERIES,
        max_queries=MAX_QUERIES,
        max_terms=MAX_PLAN_TERMS,
        max_languages=MAX_LANGUAGES,
        languages=", ".join(PLAN_LANGUAGES),
        categories=", ".join(PLAN_CATEGORIES),
    )
    try:
        # pas de découpage en tentatives de 15 s : le plan est un seul appel
        # long (un petit modèle met souvent plus de 15 s à le rédiger), donc
        # chaque modèle de la cascade garde le budget entier du plan
        raw = await call_llm(llm2, prompt, timeout_s, attempt_timeout_s=timeout_s)
    except asyncio.TimeoutError:
        logger.warning("sel_LLM research plan: aucun plan en %.0f s", timeout_s)
        return None, (f"no answer within {timeout_s:.0f} s (BRAINED_PLAN_TIMEOUT_S)")
    except Exception as e:
        logger.warning("sel_LLM research plan failed: %s", e)
        return None, f"sel_LLM call failed: {e}"
    plan = parse_plan(raw or "")
    if plan is None:
        snippet = " ".join((raw or "").split())[:160]
        logger.warning("sel_LLM research plan: sortie inexploitable (%r)", snippet)
        return None, f"the answer was not a usable plan: {snippet or '(empty)'}"
    return plan, ""
