"""Application-level search categories and their ordered source lists.

These categories select sources; they are deliberately distinct from SearXNG's
own ``categories`` parameter. For example, ``academic`` can select OpenAlex
without activating every SearXNG engine in its ``science`` category.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .config import DEFAULT_LANGSEARCH_URL, _env_str
from .routing import (
    engines_for_language,
    fallback_engines,
    language_profile,
    serves_language,
)

#: Source unique des catégories : ``SearchCategory`` et ``SEARCH_CATEGORIES`` en
#: dérivent, et les garde-fous plus bas vérifient que ``CATEGORY_LABELS`` et
#: ``DEFAULT_CATEGORY_SOURCES`` les couvrent toutes. Ajouter une catégorie
#: demande donc une ligne ici, un libellé et une liste de sources.
_CATEGORY_NAMES = (
    "general",
    "news",
    "it",
    "medical",
    "academic",
    "ai",
    "astronomy",
    "chemistry",
    "coding",
    "economy",
    "geopolitics",
    "history",
    "mythology",
    "physics",
    "psychology",
    "mathematics",
    "science_other",
    "social_media",
)
SearchCategory = Literal[_CATEGORY_NAMES]  # type: ignore[valid-type]
TimeRange = Literal["any", "day", "week", "month", "year"]
SEARCH_CATEGORIES: tuple[str, ...] = _CATEGORY_NAMES
TIME_RANGES: tuple[str, ...] = ("any", "day", "week", "month", "year")

#: Catégories servies par le **canal chinois** (SerpApi/Baidu, §4.25).
#:
#: Ce sont les disciplines où la documentation, les articles et les mémoires
#: chinois sont nombreux et souvent absents des index occidentaux : un ensemble
#: de mots-clés en chinois y ajoute des sources que ni SearXNG, ni le SERP
#: Google, ni LangSearch ne rendent. Les autres catégories (actualités,
#: économie, géopolitique, histoire…) n'en ont pas besoin : Baidu y rend
#: surtout de la reprise d'agence.
BAIDU_CATEGORIES: tuple[str, ...] = (
    "it",
    "academic",
    "ai",
    "astronomy",
    "chemistry",
    "coding",
    "physics",
    "mathematics",
    "science_other",
)

#: Idéogrammes chinois (SIP,扩展 A, compatibilité). Sert à reconnaître un
#: ensemble de mots-clés chinois : SearXNG et Baidu acceptent une requête
#: chinoise dans n'importe quel champ de langue, mais seul le texte dit ce
#: qu'elle est réellement.
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

#: Nom affiché d'une catégorie (l'identifiant reste la clé des réglages, des
#: variables d'environnement et du schéma MCP). Sans cette table, la GUI
#: afficherait « Ai » et « Science_other ».
CATEGORY_LABELS: dict[str, str] = {
    "general": "General",
    "news": "News",
    "it": "IT",
    "medical": "Medical",
    "academic": "Academic",
    "ai": "AI",
    "astronomy": "Astronomy",
    "chemistry": "Chemistry",
    "coding": "Coding",
    "economy": "Economy",
    "geopolitics": "Geopolitics",
    "history": "History",
    "mythology": "Mythology",
    "physics": "Physics",
    "psychology": "Psychology",
    "mathematics": "Mathematics",
    "science_other": "Science other",
    "social_media": "Social media",
}

# Display labels are aliases only. The values sent to SearXNG are its canonical
# engine names (in particular ``brave.news`` and ``duckduckgo news``). The
# topical lists are starting points: SearXNG has no history or mythology
# engine, so those categories rely on the encyclopaedic engines plus the paid
# SERP/LangSearch providers, and every list is editable in Resources >
# Categories.
DEFAULT_CATEGORY_SOURCES: dict[str, tuple[str, ...]] = {
    "general": ("brave", "duckduckgo", "google", "startpage"),
    "news": ("brave.news", "duckduckgo news", "google news"),
    "it": ("github", "stackoverflow", "wikipedia"),
    "medical": ("europepmc", "pubmed"),
    "academic": ("openalex", "google scholar", "semantic scholar", "crossref"),
    "ai": ("arxiv", "semantic scholar", "openalex"),
    "astronomy": ("arxiv", "openalex", "crossref"),
    "chemistry": ("openalex", "pubmed", "crossref"),
    "coding": ("stackoverflow", "github", "arxiv"),
    "economy": ("openalex", "google scholar", "crossref"),
    "geopolitics": ("brave.news", "google news", "wikipedia"),
    "history": ("wikipedia", "wikidata", "openalex", "crossref"),
    "mythology": ("wikipedia", "wikidata"),
    "physics": ("arxiv", "openalex", "crossref"),
    "psychology": ("pubmed", "openalex", "crossref"),
    "mathematics": ("arxiv", "openalex", "crossref"),
    "science_other": ("openalex", "semantic scholar", "crossref"),
    # Les réseaux sociaux indexés par SearXNG : discussions, avis et retours
    # d'expérience, que les moteurs généraux noient sous les articles. Le
    # premier ensemble va aussi au SERP Google (Decodo), qui rend les pages
    # sociales bien référencées.
    "social_media": ("reddit", "mastodon", "lemmy"),
}
#: Libellé lisible de chaque moteur SearXNG cité par les défauts.
ENGINE_LABELS: dict[str, str] = {
    "brave": "Brave",
    "duckduckgo": "DuckDuckGo",
    "google": "Google",
    "startpage": "Startpage",
    "gmx": "GMX",
    "brave.news": "Brave News",
    "duckduckgo news": "DuckDuckGo News",
    "google news": "Google News",
    "arxiv": "arXiv",
    "europepmc": "Europe PMC",
    "pubmed": "PubMed",
    "crossref": "Crossref",
    "openalex": "OpenAlex",
    "google scholar": "Google Scholar",
    "semantic scholar": "Semantic Scholar",
    "github": "GitHub",
    "stackoverflow": "Stack Overflow",
    "wikipedia": "Wikipedia",
    "wikidata": "Wikidata",
    "reddit": "Reddit",
    "mastodon": "Mastodon",
    "lemmy": "Lemmy",
}
CATEGORY_SOURCE_LABELS: dict[str, tuple[tuple[str, str], ...]] = {
    category: tuple(
        (ENGINE_LABELS.get(engine, engine), engine)
        for engine in DEFAULT_CATEGORY_SOURCES[category]
    )
    for category in SEARCH_CATEGORIES
}
#: Garde-fou : une catégorie déclarée dans ``_CATEGORY_NAMES`` mais oubliée dans
#: l'une de ces deux tables casse l'affichage et la recherche bien plus tard.
#: L'assertion échoue ici, à l'import, avec le nom de la catégorie manquante.
for _name in SEARCH_CATEGORIES:
    assert _name in CATEGORY_LABELS, f"Label manquant : {_name}"
    assert _name in DEFAULT_CATEGORY_SOURCES, f"Sources manquantes : {_name}"
ENGINE_ALIASES = {
    "brave news": "brave.news",
    "duckduckgo.news": "duckduckgo news",
    "ddg news": "duckduckgo news",
    "google.news": "google news",
    "europe pmc": "europepmc",
    "europe_pmc": "europepmc",
    "google.scholar": "google scholar",
    "semantic.scholar": "semantic scholar",
    "stack overflow": "stackoverflow",
    "git hub": "github",
    "open alex": "openalex",
}
LANGSEARCH_COUNT = 15

#: Nom du fournisseur OpenAlex dans :meth:`CategorySourceRegistry.dispatch` et
#: dans la trace. C'est **aussi** le nom du moteur SearXNG des listes de
#: sources : une catégorie qui cite ``openalex`` (les catégories scientifiques)
#: est servie par l'API OpenAlex elle-même, et le moteur homonyme ne lui est
#: **plus** demandé (4.md §4.35, option B).
OPENALEX_PROVIDER = "openalex"

#: Idem pour Semantic Scholar (4.md §4.36) : même nom que le moteur SearXNG,
#: servi par l'API Graph — mais seulement pour les langues que ce moteur sert
#: réellement (l'anglais, ``routing.ENGINE_LANGUAGES``).
SEMANTIC_SCHOLAR_PROVIDER = "semantic scholar"

#: Moteurs SearXNG des listes de sources que l'application sert par une **API**
#: et non plus par l'instance : leur nom sert de déclencheur, il n'est plus
#: transmis à SearXNG (:func:`without_api_engines`).
API_ENGINES: tuple[str, ...] = (OPENALEX_PROVIDER, SEMANTIC_SCHOLAR_PROVIDER)


def searxng_relay_name(engine: str) -> str:
    """Nom du relais dans la trace : ``searxng:openalex`` (4.md §4.35, §4.36)."""
    return f"searxng:{engine}"


#: Nom du relais dans la trace : l'instance SearXNG a répondu pour OpenAlex
#: parce que l'API avait échoué ou n'avait rien rendu (4.md §4.35, option C).
OPENALEX_RELAY = searxng_relay_name(OPENALEX_PROVIDER)

#: Même chose pour Semantic Scholar, dont l'API répond ``429`` presque en
#: continu sans clé (4.md §4.36).
SEMANTIC_SCHOLAR_RELAY = searxng_relay_name(SEMANTIC_SCHOLAR_PROVIDER)

#: Catégories SearXNG qui ouvrent les API scientifiques dans l'onglet : le
#: chemin sans groupes (``keyword_sets``) ne porte pas de catégorie applicative,
#: et ``science`` est la seule case de l'interface qui dit « recherche
#: scientifique ». Nommer un des moteurs servis par une API suffit également.
SCIENCE_CATEGORIES: tuple[str, ...] = ("science",)


def science_apis_requested(categories=None, engines=None) -> bool:
    """Vrai quand l'onglet demande la recherche scientifique (donc les API).

    Une seule règle, lisible dans l'interface : la catégorie SearXNG
    ``science``, ou un moteur servi par une API nommé (``openalex``,
    ``semantic scholar``), ouvre les API scientifiques. Aucune heuristique sur
    les mots de la requête — le fournisseur ne devine pas le sujet.
    """
    wanted = {str(item).strip().lower() for item in (categories or []) if str(item).strip()}
    named = {str(item).strip().lower() for item in (engines or []) if str(item).strip()}
    return bool(wanted & set(SCIENCE_CATEGORIES)) or bool(named & set(API_ENGINES))


def parse_engine_list(value) -> list[str]:
    """Parse a comma/newline-separated engine list or an existing sequence."""
    if value is None:
        return []
    if isinstance(value, str):
        values = value.replace("\n", ",").split(",")
    else:
        values = value
    result: list[str] = []
    for item in values:
        name = " ".join(str(item).strip().lower().split())
        name = ENGINE_ALIASES.get(name, name)
        if name and name not in result:
            result.append(name)
    return result


def without_api_engines(engines) -> list[str]:
    """Moteurs SearXNG d'une liste, sans les noms servis par une **API**.

    ``openalex`` et ``semantic scholar`` (4.md §4.35, §4.36) sont servis par
    leur API : envoyer les deux interrogerait deux fois la même source et ferait
    arriver les mêmes travaux avec des URL différentes. Ces noms restent dans
    les listes de sources — c'est eux qui déclenchent les API — mais ils ne sont
    plus transmis à l'instance, qui garde les autres moteurs de la catégorie.
    """
    return [name for name in parse_engine_list(engines) if name not in API_ENGINES]


def default_category_sources() -> dict[str, list[str]]:
    """Return independent, ordered lists with optional environment overrides."""
    return {
        category: parse_engine_list(
            _env_str(f"CATEGORY_{category.upper()}_ENGINES")
        )
        or list(DEFAULT_CATEGORY_SOURCES[category])
        for category in SEARCH_CATEGORIES
    }


def category_config_path() -> Optional[Path]:
    """Application-owned JSON file, overridden by ``BRAINED_CATEGORY_CONFIG``."""
    explicit = _env_str("CATEGORY_CONFIG").strip()
    if explicit:
        return Path(explicit).expanduser()
    app_data = _env_str("APP_DATA_DIR").strip()
    return Path(app_data) / "category_engines.json" if app_data else None


class WebQuery(BaseModel):
    """One keyword set and the source controls that belong only to that set."""

    keywords: list[str] = Field(..., min_length=1, max_length=8)
    language: str = Field(
        "en", min_length=2, max_length=35, description="BCP 47 language code"
    )
    category: SearchCategory = "general"
    time_range: TimeRange = "any"

    @field_validator("keywords")
    @classmethod
    def _nonempty_keywords(cls, value: list[str]) -> list[str]:
        keywords = [str(item).strip() for item in value if str(item).strip()]
        if not keywords:
            raise ValueError("Each keyword set requires at least one keyword")
        return keywords

    @field_validator("language")
    @classmethod
    def _language_code(cls, value: str) -> str:
        # SearXNG accepts language codes and sometimes regional codes (fr-CA).
        # Reject punctuation/query syntax rather than passing arbitrary text.
        import re

        code = str(value).strip().replace("_", "-")
        if not re.fullmatch(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", code):
            raise ValueError("language must be a BCP 47 code such as en or fr-FR")
        return code

    @property
    def query(self) -> str:
        return " ".join(self.keywords)


def has_cjk(text: str) -> bool:
    """Vrai quand un texte contient des idéogrammes chinois."""
    return bool(_CJK.search(str(text or "")))


def is_chinese_language(code: str) -> bool:
    """Vrai pour un code de langue chinois (``zh``, ``zh-Hans``, ``zh-CN``…)."""
    return str(code or "").strip().lower().split("-")[0] == "zh"


def is_chinese_group(group: WebQuery) -> bool:
    """Vrai pour un ensemble de mots-clés **chinois** (§4.25).

    Deux signaux, dans cet ordre : la langue déclarée de l'ensemble, puis les
    idéogrammes présents dans les mots-clés. Le second rattrape l'appelant qui
    écrit une requête chinoise en laissant ``language`` à ``en`` : sans lui, le
    canal Baidu ne serait pas sollicité et l'ensemble chinois serait perdu.
    """
    if is_chinese_language(group.language):
        return True
    return any(has_cjk(keyword) for keyword in group.keywords)


def is_baidu_group(group: WebQuery) -> bool:
    """Vrai pour l'ensemble que sert le canal chinois (Baidu via SerpApi).

    Il faut **les deux** : une catégorie servie par le canal chinois
    (:data:`BAIDU_CATEGORIES`) *et* un ensemble chinois. Un ensemble chinois en
    catégorie ``news`` reste sur les moteurs habituels, et un ensemble anglais
    en catégorie ``it`` ne paie pas un appel Baidu pour rien.
    """
    return group.category in BAIDU_CATEGORIES and is_chinese_group(group)


def route_category(
    category: str, language: str, sources=None
) -> dict:
    """Route d'un couple **(catégorie, langue)** : moteurs, API sollicitées.

    C'est la seule décision de routage de l'application, et celle que décrit
    ``routage-langues.md`` :

    - **moteurs SearXNG** : les sources de la catégorie qui rendent réellement
      cette langue, dans leur ordre ; si la catégorie n'en a aucun (``medical``
      en français), les **moteurs généraux de la langue** prennent le relais
      (:func:`routing.fallback_engines`) — un ensemble muet n'apprend rien ;
    - **canal chinois** : un ensemble chinois d'une catégorie technique ou
      scientifique part chez Baidu (Bright Data), et c'est alors son **seul**
      appel payant ;
    - **SERP à quota** : il sert les autres ensembles (Google est multilingue,
      il reçoit le pays et la langue de l'ensemble) ;
    - **LangSearch** : sans champ de langue, il ne double jamais le canal
      chinois sur le même ensemble.
    """
    local = list(sources if sources is not None else DEFAULT_CATEGORY_SOURCES.get(category, ()))
    kept = engines_for_language(local, language)
    baidu = category in BAIDU_CATEGORIES and is_chinese_language(language)
    if baidu:
        # ensemble chinois d'une discipline : l'index chinois gratuit (le moteur
        # Baidu de SearXNG) passe en tête, les moteurs multilingues de la
        # catégorie restent — crossref et openalex publient aussi en chinois.
        native = [name for name in language_profile(language).native if name not in kept]
        engines = native + kept
    else:
        engines = kept
    return {
        "category": category,
        "language": language,
        "profile": language_profile(language).code,
        "engines": engines or fallback_engines(language),
        "fallback": not engines,
        "sources": local,
        "baidu": baidu,
        "paid": not baidu,
        "langsearch": not baidu,
    }


class CategorySourceRegistry:
    """Resolve per-query sources, including installed search provider plugins.

    ``config`` supplies persistent application settings and a plugin registry.
    Optional callables keep this module independent from the ktem database/UI.
    """

    def __init__(
        self,
        config=None,
        *,
        loader: Optional[Callable[[], Mapping]] = None,
        plugin_registry=None,
    ):
        self.config = config
        self.loader = loader
        self.plugin_registry = plugin_registry

    def sources(self) -> dict[str, list[str]]:
        configured = default_category_sources()
        overrides = getattr(self.config, "category_engines", None)
        if overrides is None and self.loader is not None:
            try:
                overrides = self.loader()
            except Exception:
                overrides = None
        if isinstance(overrides, Mapping):
            for category in SEARCH_CATEGORIES:
                engines = parse_engine_list(overrides.get(category))
                if engines:
                    configured[category] = engines
        return configured

    def searxng_engines(
        self, category: str, index: int, language: Optional[str] = None
    ) -> list[str]:
        """Moteurs de la catégorie qui servent la langue de l'ensemble.

        ``language=None`` garde la liste telle quelle (contrat d'origine, et
        sélection explicite de l'utilisateur). Avec une langue, les moteurs qui
        n'y rendent rien sont écartés (``github`` et ``arxiv`` sont anglophones,
        ``gmx`` germanophone…) ; si la catégorie n'a plus aucun moteur pour
        cette langue (``medical`` en français), la liste retombe sur les moteurs
        généraux de la langue plutôt que de rendre l'ensemble muet.
        """
        engines = self.sources().get(category, [])
        if not engines:
            return []
        if language:
            engines = route_category(category, language, engines)["engines"]
        # les API servent ``openalex`` et ``semantic scholar`` (§4.35, §4.36) :
        # ces moteurs ne sont plus demandés, et l'index porte sur les restants
        engines = without_api_engines(engines)
        if not engines:
            # la catégorie n'avait que des moteurs servis par une API pour cette
            # langue (``ai`` en français : arxiv et semantic scholar sont
            # anglophones) : les moteurs généraux de la langue prennent le
            # relais, comme la règle 3 de ``routing`` — un ensemble muet
            # n'apprend rien
            engines = fallback_engines(language) if language else []
        if not engines:
            return []
        return [engines[index % len(engines)]]

    def providers(self, category: str) -> list[str]:
        """Additional provider names selected for a category.

        Built-in SearXNG and LangSearch routing is fixed by the tool contract.
        Plugins are optional and do not silently replace either provider.
        """
        extra = getattr(self.config, "category_providers", None)
        if isinstance(extra, Mapping):
            return [str(v) for v in extra.get(category, []) if str(v)]
        return []

    def dispatch(
        self,
        query: WebQuery,
        index: int,
        *,
        paid: str = "decodo",
        paid_all: bool = False,
    ) -> list[dict]:
        """Describe the parallel web requests for one keyword set.

        SearXNG serves every group (one configured engine per group). The
        provider with a quota takes the **first** keyword set (``paid`` —
        Bright Data by default, or ReefAPI when it is the one configured) and
        LangSearch the **second and later** ones, so no two providers spend
        their quota on the same query. ``paid=""`` means no provider with a
        quota is configured, or that this search does not solicit it: the group
        then asks SearXNG alone.

        ``paid_all`` (mode « utilisation légère », 4.md §4.24) asks the
        provider with a quota for **every** group, LangSearch keeping its own
        groups: the account's quota is wide enough that coverage wins.

        A category whose source list cites ``openalex`` (the scientific ones)
        receives the **OpenAlex API** (4.md §4.35) : free, keyless and outside
        every quota, it takes no slot and replaces nobody. It **replaces** the
        SearXNG engine of the same name, which is therefore not requested —
        see :func:`without_openalex_engine`.
        """
        requests = [
            {
                "provider": "searxng",
                "query": query.query,
                "language": query.language,
                "engines": self.searxng_engines(
                    query.category, index, query.language
                ),
                # An application category is not sent as SearXNG `categories`.
                "categories": [],
                "time_range": query.time_range,
            }
        ]
        if index == 0 or (paid_all and paid):
            if paid:
                requests.append(
                    {
                        "provider": paid,
                        "query": query.query,
                        # The SERP is requested in the language of the group (``hl``).
                        "language": query.language,
                        "category": query.category,
                        "time_range": query.time_range,
                    }
                )
        if index > 0:
            requests.append(
                {
                    "provider": "langsearch",
                    "query": query.query,
                    # LangSearch has no language field (official OpenAPI spec).
                    "language": None,
                    "count": LANGSEARCH_COUNT,
                    "freshness": query.time_range,
                    "contents": {"text": False},
                }
            )
        for name in self.providers(query.category):
            requests.append(
                {
                    "provider": name,
                    "query": query.query,
                    "language": query.language,
                    "time_range": query.time_range,
                }
            )
        # API OpenAlex (4.md §4.35) : une catégorie qui cite ``openalex`` dans ses
        # sources est une catégorie scientifique ; son index est interrogé
        # directement — gratuit, sans clé, sans quota à arbitrer, et en parallèle
        # des autres fournisseurs. Le nom reste dans la liste des sources
        # (Resources → Categories) : l'utilisateur n'a rien à changer.
        # L'API Semantic Scholar suit la même règle (§4.36), sauf que son index
        # est anglophone : elle n'est interrogée que pour une langue qu'elle sert
        # réellement (``routing.ENGINE_LANGUAGES``), comme le moteur qu'elle
        # remplace.
        sources = self.sources().get(query.category, ())
        for name, wanted in (
            (OPENALEX_PROVIDER, True),
            (
                SEMANTIC_SCHOLAR_PROVIDER,
                serves_language(SEMANTIC_SCHOLAR_PROVIDER, query.language),
            ),
        ):
            if name in sources and wanted:
                requests.append(
                    {
                        "provider": name,
                        "query": query.query,
                        "language": query.language,
                        "time_range": query.time_range,
                    }
                )
        return requests

    def trace(
        self,
        query: WebQuery,
        index: int,
        *,
        paid: str = "decodo",
        paid_all: bool = False,
        extra: tuple[str, ...] = (),
    ) -> str:
        """Ligne de trace d'un ensemble : fournisseurs **réellement** interrogés.

        ``extra`` nomme les fournisseurs qui ne viennent pas de
        :meth:`dispatch` mais d'une décision de l'orchestrateur — aujourd'hui le
        canal chinois (``serpapi``), qui sert un ensemble sans passer par le
        créneau payant. Sans lui, la trace affichait ``langsearch`` seul pour un
        ensemble servi par Baidu : la ligne mentait sur qui avait répondu.
        """
        details = []
        for item in self.dispatch(query, index, paid=paid, paid_all=paid_all):
            suffix = ""
            if item["provider"] == "searxng":
                suffix = f" engines={','.join(item['engines'])}"
            details.append(item["provider"] + suffix)
        details.extend(name for name in extra if name and name not in details)
        return (
            f"web: {query.query} [language={query.language}; "
            f"category={query.category}; time_range={query.time_range}; "
            + "; ".join(details)
            + "]"
        )


def engine_to_searxng(name: str) -> str:
    """Normalize a user-facing engine alias to its SearXNG engine name."""
    values = parse_engine_list(name)
    if len(values) != 1:
        raise ValueError(f"Invalid SearXNG engine name: {name!r}")
    return values[0]
