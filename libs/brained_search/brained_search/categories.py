"""Application-level search categories and their ordered source lists.

These categories select sources; they are deliberately distinct from SearXNG's
own ``categories`` parameter. For example, ``academic`` can select OpenAlex
without activating every SearXNG engine in its ``science`` category.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .config import _env_str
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
    "legal",
    "cybersecurity",
    "medical",
    "academic",
    "ai",
    "astronomy",
    "chemistry",
    "coding",
    "finance",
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
    "legal": "Legal",
    "cybersecurity": "Cybersecurity",
    "medical": "Medical",
    "academic": "Academic",
    "ai": "AI",
    "astronomy": "Astronomy",
    "chemistry": "Chemistry",
    "coding": "Coding",
    "finance": "Finance",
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
    "news": ("brave.news", "duckduckgo news", "google news", "gdelt"),
    "it": ("github", "github_code", "stackoverflow", "dblp", "wikipedia"),
    # Droit : doctrine et articles de revues (OpenAlex, Crossref), textes et
    # commentaires (Google Scholar), définitions et notions (Wikipédia).
    "legal": ("openalex", "crossref", "hal", "google scholar", "wikipedia"),
    # Cybersécurité : avis et correctifs des éditeurs (GitHub), questions
    # d'exploitation (Stack Overflow), préprints et articles (arXiv, OpenAlex).
    "cybersecurity": (
        "github",
        "github_code",
        "stackoverflow",
        "arxiv",
        "openalex",
    ),
    "medical": ("europepmc", "pubmed"),
    "academic": (
        "openalex",
        "google scholar",
        "semantic scholar",
        "crossref",
        "hal",
        "dblp",
    ),
    "ai": ("arxiv", "semantic scholar", "openalex"),
    "astronomy": ("arxiv", "openalex", "crossref"),
    "chemistry": ("openalex", "pubmed", "crossref"),
    # Programmation : les questions (Stack Overflow), le code et ses dépôts
    # (GitHub), les discussions de praticiens (HN Algolia), les préprints et la
    # bibliographie informatique (arXiv, DBLP).
    "coding": (
        "stackoverflow",
        "github",
        "github_code",
        "hackernews",
        "arxiv",
        "dblp",
    ),
    # Finance de marché : actualités et communiqués (les moteurs d'actualité),
    # définitions et notices (Wikipédia). Les API de cotation et de données
    # fondamentales sont des consultations de fiche, pas des recherches : la
    # catégorie garde donc les moteurs, et AnySearch lui donne son index
    # financier (§4.37, ``finance.news`` / ``type: general``).
    "finance": ("google news", "brave.news", "duckduckgo news", "wikipedia"),
    "economy": ("openalex", "google scholar", "crossref", "hal"),
    # Géopolitique : les actualités (GDELT les date et les rattache à un pays)
    # puis les moteurs d'actualité et l'encyclopédie.
    "geopolitics": ("gdelt", "brave.news", "google news", "wikipedia"),
    "history": ("wikipedia", "wikidata", "openalex", "crossref", "hal"),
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
    "hal": "HAL",
    "dblp": "DBLP",
    "openalex": "OpenAlex",
    "google scholar": "Google Scholar",
    "semantic scholar": "Semantic Scholar",
    "github": "GitHub",
    "github_code": "GitHub code",
    "stackoverflow": "Stack Overflow",
    "hackernews": "HN Algolia",
    "gdelt": "GDELT",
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
#: Catégories dont les **sources** sont détaillées dans les docstrings d'outils
#: MCP. Les autres n'y sont que nommées, avec un renvoi à l'outil ``settings`` :
#: une description d'outil part à chaque ``tools/list``, sa taille est donc
#: bornée (``tests/test_mcp_server.py`` la plafonne).
DOC_CATEGORIES: tuple[str, ...] = (
    "general",
    "it",
    "legal",
    "cybersecurity",
    "finance",
    "ai",
    "coding",
    "academic",
    "social_media",
)
#: Les catégories qui ne sont que nommées dans les docstrings (dérivé).
OTHER_CATEGORIES: tuple[str, ...] = tuple(
    category for category in SEARCH_CATEGORIES if category not in DOC_CATEGORIES
)

#: Repères des docstrings d'outils MCP, remplacés au moment où l'outil est
#: enregistré (``mcp_server._maybe_tool``). Ces listes étaient recopiées à la
#: main et avaient divergé : la docstring annonçait « it: GitHub, Stack
#: Overflow, Wikipedia » — sans DBLP, qui est dans la liste de la catégorie — et
#: oubliait HAL dans ``legal``. Chaque repère est **seul sur sa ligne**, sans
#: indentation : le texte généré porte la sienne (il s'aligne sur la docstring).
CATEGORIES_DOC_PLACEHOLDER = "{category_sources}"
OTHER_CATEGORIES_DOC_PLACEHOLDER = "{other_categories}"


def categories_doc(indent: str = "        ") -> str:
    """Liste « identifiant : sources » des catégories détaillées (docstring MCP).

    Dérivée de :data:`DEFAULT_CATEGORY_SOURCES` et de :data:`ENGINE_LABELS` : une
    catégorie ou une source ajoutée apparaît dans les docstrings sans retoucher
    ``mcp_server``. Les sources sont nommées par leur libellé (``DBLP``,
    ``Stack Overflow``), c'est ce que lit l'appelant.
    """
    return "\n".join(
        f"{indent}- {category}: "
        + ", ".join(label for label, _engine in CATEGORY_SOURCE_LABELS[category])
        for category in DOC_CATEGORIES
    )


def other_categories_doc() -> str:
    """Noms des catégories dont les sources ne sont pas détaillées (docstring)."""
    return ", ".join(OTHER_CATEGORIES)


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
    # HN Algolia et GDELT n'ont pas de moteur SearXNG de ce nom : leur
    # identifiant est celui du fournisseur, et ces alias servent au champ
    # « engines » de l'onglet et aux listes de sources.
    "hn algolia": "hackernews",
    "hacker news": "hackernews",
    "hn": "hackernews",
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

#: Les quatre index bibliographiques ajoutés avec la même règle (4.md §4.38) :
#: ``arxiv`` et ``crossref`` portent déjà le nom d'un moteur SearXNG des listes
#: de sources ; ``hal`` et ``dblp`` n'en ont pas et sont donc servis seuls.
ARXIV_PROVIDER = "arxiv"
CROSSREF_PROVIDER = "crossref"
HAL_PROVIDER = "hal"
DBLP_PROVIDER = "dblp"

#: Les quatre API ajoutées pour le code et l'actualité (4.md §4.39) :
#: ``stackoverflow`` et ``github`` portent le nom d'un moteur SearXNG et sont
#: relayées par lui ; ``hackernews`` (index Algolia) et ``gdelt`` (presse
#: mondiale) n'ont pas de moteur d'instance et sont servies seules.
STACKEXCHANGE_PROVIDER = "stackoverflow"
GITHUB_PROVIDER = "github"
#: Recherche de **code** de GitHub (les fichiers des dépôts) : même API, un
#: autre chemin, et **aucun** moteur SearXNG de ce nom.
GITHUB_CODE_PROVIDER = "github_code"
HACKERNEWS_PROVIDER = "hackernews"
GDELT_PROVIDER = "gdelt"

#: Moteurs SearXNG des listes de sources que l'application sert par une **API**
#: et non plus par l'instance : leur nom sert de déclencheur, il n'est plus
#: transmis à SearXNG (:func:`without_api_engines`).
#:
#: La valeur est le moteur d'instance qui **relaie** l'API quand elle échoue ou
#: ne rend rien (4.md §4.35, option C), ou ``""`` quand l'instance n'a pas de
#: moteur de ce nom — un échec est alors nommé tel quel, sans relais mort.
API_ENGINE_RELAYS: dict[str, str] = {
    OPENALEX_PROVIDER: OPENALEX_PROVIDER,
    SEMANTIC_SCHOLAR_PROVIDER: SEMANTIC_SCHOLAR_PROVIDER,
    ARXIV_PROVIDER: ARXIV_PROVIDER,
    CROSSREF_PROVIDER: CROSSREF_PROVIDER,
    HAL_PROVIDER: "",
    DBLP_PROVIDER: "",
    STACKEXCHANGE_PROVIDER: STACKEXCHANGE_PROVIDER,
    GITHUB_PROVIDER: GITHUB_PROVIDER,
    GITHUB_CODE_PROVIDER: "",
    HACKERNEWS_PROVIDER: "",
    GDELT_PROVIDER: "",
}

#: Les sources servies par une **API** (dans l'ordre où ``dispatch`` les ajoute).
API_ENGINES: tuple[str, ...] = tuple(API_ENGINE_RELAYS)


def relay_engine(name: str) -> str:
    """Moteur SearXNG qui relaie une API, sinon ``""`` (pas de relais)."""
    return API_ENGINE_RELAYS.get(str(name or "").strip().lower(), "")


#: Fournisseur Web **sans quota à arbitrer** (AnySearch, quota gratuit de
#: 1 000 recherches par jour) : il sert **tous** les ensembles de mots-clés,
#: comme LangSearch, et son index vertical suit la catégorie de l'ensemble.
ANYSEARCH_PROVIDER = "anysearch"

#: Les **17 domaines** de l'API AnySearch, avec leur libellé. C'est la liste
#: dans laquelle :data:`ANYSEARCH_CATEGORY_TAGS` choisit : ``GET
#: /v1/sub-domains`` prend un paramètre ``domain`` de cette liste, et ``POST
#: /v1/search`` demande une capacité par un ``tag`` de la forme
#: ``{domain}.{sub_domain}``.
ANYSEARCH_DOMAINS: dict[str, str] = {
    "general": "General search",
    "resource": "Media assets",
    "social_media": "Social media",
    "finance": "Finance",
    "academic": "Academic research",
    "legal": "Law",
    "health": "Health",
    "business": "Business",
    "ip": "Intellectual property",
    "code": "Code",
    "energy": "Energy",
    "environment": "Environment",
    "agriculture": "Agriculture",
    "travel": "Travel",
    "film": "Film",
    "gaming": "Gaming",
    "cybersecurity": "Cybersecurity",
}

#: Les 43 capacités publiées, par domaine (relevées sur ``GET
#: /v1/sub-domains``). Sert à valider un tag et à documenter l'interface ; un
#: tag absent de cette table reste accepté par l'API.
ANYSEARCH_TAGS: dict[str, tuple[str, ...]] = {
    "general": ("general.general",),
    "resource": ("resource.image", "resource.video"),
    "social_media": ("social_media.social_media",),
    "finance": (
        "finance.calendar",
        "finance.fundamental",
        "finance.macro",
        "finance.news",
        "finance.quote",
        "finance.screen",
    ),
    "academic": (
        "academic.citation",
        "academic.dataset",
        "academic.paper",
        "academic.person",
    ),
    "legal": ("legal.enforcement", "legal.judicial", "legal.legislation"),
    "health": ("health.drug", "health.stats", "health.trial"),
    "business": ("business.company", "business.jobs", "business.people"),
    "ip": ("ip.global",),
    "code": ("code.doc", "code.qa", "code.snippet"),
    "energy": ("energy.electricity", "energy.production"),
    "environment": ("environment.aqi",),
    "agriculture": ("agriculture.stats",),
    "travel": ("travel.flight", "travel.flight_status"),
    "film": ("film.info",),
    "gaming": ("gaming.esports", "gaming.store"),
    "cybersecurity": (
        "cybersecurity.asset",
        "cybersecurity.malware",
        "cybersecurity.threat_intel",
        "cybersecurity.vuln",
    ),
}

#: **La** décision de routage par catégorie applicative : catégorie → ``tag``
#: AnySearch, c'est-à-dire le domaine interrogé. Une chaîne vide = recherche
#: générale (aucun ``tag``), que l'API route selon l'intention.
#:
#: Deux tags retenus **acceptent une requête en texte libre** sans paramètre :
#: ``academic.paper``, ``code.qa``, ``code.snippet``, ``legal.*``,
#: ``health.trial``, ``social_media.social_media``. Quand une capacité exige un
#: paramètre obligatoire mais que les mots-clés peuvent **le** fournir, le nom du
#: paramètre est déclaré dans :data:`ANYSEARCH_CATEGORY_PARAMS` (c'est le cas de
#: ``cybersecurity`` : ses quatre capacités exigent ``target``, ``ioc`` ou
#: ``type``+``value``, et ``target`` accepte la requête telle quelle). Les tags
#: qui demandent un identifiant qu'aucun mot-clé ne donne (``finance.quote``
#: exige ``type``, ``health.drug`` exige ``type``, ``code.doc`` exige
#: ``library``, ``travel.flight_status`` exige ``flight_number``) restent hors
#: table : leur catégorie garde la recherche générale — et
#: ``BRAINED_ANYSEARCH_<CATÉGORIE>_TAG`` permet de changer tout cela sans
#: toucher au code.
ANYSEARCH_CATEGORY_TAGS: dict[str, str] = {
    "general": "",
    "news": "",
    "it": "code.qa",
    "legal": "legal.legislation",
    "cybersecurity": "cybersecurity.threat_intel",
    "medical": "health.trial",
    "academic": "academic.paper",
    "ai": "academic.paper",
    "astronomy": "academic.paper",
    "chemistry": "academic.paper",
    "coding": "code.snippet",
    "finance": "finance.news",
    "economy": "",
    "geopolitics": "",
    "history": "",
    "mythology": "",
    "physics": "academic.paper",
    "psychology": "academic.paper",
    "mathematics": "academic.paper",
    "science_other": "academic.paper",
    "social_media": "social_media.social_media",
}

#: Paramètres obligatoires d'une capacité verticale, par catégorie :
#: catégorie → ``{nom du paramètre: valeur}``. Une valeur **vide** reçoit la
#: requête telle quelle, une valeur littérale est envoyée telle quelle.
#:
#: - ``cybersecurity.threat_intel`` exige ``target`` (IOC, campagne, acteur,
#:   technique ATT&CK) : l'ensemble de mots-clés y est envoyé sans transformation ;
#: - ``finance.news`` exige ``type``, et ``type: general`` est la seule valeur
#:   qui ne demande aucun identifiant (« global English financial news »). Les
#:   autres valeurs du domaine (`quote`, `fundamental`, `macro`, `calendar`,
#:   `screen`) exigent un symbole ou un indicateur : elles resteraient
#:   inutilisables depuis des mots-clés.
#:
#: Si la capacité refuse la valeur ou ne rend rien, la requête est rejouée sur
#: l'index général (``providers/anysearch.py``), donc la catégorie ne perd rien.
ANYSEARCH_CATEGORY_PARAMS: dict[str, dict[str, str]] = {
    "cybersecurity": {"target": ""},
    "finance": {"type": "general"},
}

#: Même choix pour le chemin **sans catégorie applicative** (l'onglet envoie
#: ``keyword_sets``) : la catégorie SearXNG demandée est le seul signal
#: disponible. Une catégorie SearXNG absente d'ici ne force aucun domaine.
ANYSEARCH_SEARXNG_TAGS: dict[str, str] = {
    "science": "academic.paper",
    "it": "code.qa",
    "social media": "social_media.social_media",
}


def _anysearch_tag(override: str) -> str:
    """Tag explicite d'une requête ; ``general``/``none`` = aucun tag."""
    explicit = str(override or "").strip()
    if not explicit:
        return ""
    return "" if explicit.lower() in ("general", "none") else explicit


def anysearch_params(category: str, query: str, override: dict | None = None) -> dict:
    """Paramètres obligatoires d'un tag, remplis par la requête ou par une constante.

    ``override`` (le champ ``anysearch_params`` d'une requête) l'emporte, puis
    :data:`ANYSEARCH_CATEGORY_PARAMS` : une valeur vide reçoit ``query`` tel
    quel, une valeur littérale est envoyée telle quelle. Aucun paramètre
    inventé, aucune extraction d'identifiant dans le texte : une valeur refusée
    est rejouée sur l'index général.
    """
    if isinstance(override, dict) and override:
        return {str(k): str(v) for k, v in override.items() if str(v).strip()}
    text = str(query or "").strip()
    built: dict[str, str] = {}
    for name, value in ANYSEARCH_CATEGORY_PARAMS.get(str(category or ""), {}).items():
        filled = text if not str(value).strip() else str(value).strip()
        if filled:
            built[name] = filled
    return built


def anysearch_tag(category: str, override: str = "") -> str:
    """Tag AnySearch d'une **catégorie applicative**.

    Ordre de décision, sans heuristique : le ``tag`` explicite de la requête,
    puis ``BRAINED_ANYSEARCH_<CATÉGORIE>_TAG``, puis
    :data:`ANYSEARCH_CATEGORY_TAGS`. Une valeur vide, ``general`` ou ``none``
    demande la recherche générale (aucun ``tag``, donc aucun domaine vertical).
    """
    explicit = str(override or "").strip()
    if explicit:
        return _anysearch_tag(explicit)
    env = _env_str(f"ANYSEARCH_{str(category or '').upper()}_TAG").strip()
    if env:
        return _anysearch_tag(env)
    return ANYSEARCH_CATEGORY_TAGS.get(str(category or ""), "")


def anysearch_tag_for_searxng(categories, override: str = "") -> str:
    """Tag du chemin **sans** catégorie applicative (catégories SearXNG).

    La première catégorie SearXNG qui a un index vertical l'emporte (``science``
    → ``academic.paper``, ``it`` → ``code.qa``) ; le tag explicite de la requête
    reste prioritaire, et aucune catégorie ne force un domaine.
    """
    explicit = str(override or "").strip()
    if explicit:
        return _anysearch_tag(explicit)
    for name in categories or []:
        tag = ANYSEARCH_SEARXNG_TAGS.get(str(name).strip().lower(), "")
        if tag:
            return tag
    return ""


def searxng_relay_name(engine: str) -> str:
    """Nom du relais dans la trace : ``searxng:openalex`` (4.md §4.35, §4.36)."""
    return f"searxng:{engine}"


#: Nom du relais dans la trace : l'instance SearXNG a répondu pour OpenAlex
#: parce que l'API avait échoué ou n'avait rien rendu (4.md §4.35, option C).
OPENALEX_RELAY = searxng_relay_name(OPENALEX_PROVIDER)

#: Même chose pour Semantic Scholar, dont l'API répond ``429`` presque en
#: continu sans clé (4.md §4.36).
SEMANTIC_SCHOLAR_RELAY = searxng_relay_name(SEMANTIC_SCHOLAR_PROVIDER)

#: Catégories **SearXNG** de l'onglet qui ouvrent des API, et lesquelles : le
#: chemin sans groupes (``keyword_sets``) ne porte pas de catégorie applicative,
#: la case cochée dans l'interface est donc le seul signal. Nommer un des
#: moteurs servis par une API (``openalex``, ``gdelt``…) suffit également.
API_SEARXNG_CATEGORIES: dict[str, tuple[str, ...]] = {
    "science": (
        OPENALEX_PROVIDER,
        SEMANTIC_SCHOLAR_PROVIDER,
        ARXIV_PROVIDER,
        CROSSREF_PROVIDER,
        HAL_PROVIDER,
        DBLP_PROVIDER,
    ),
    "it": (GITHUB_PROVIDER, STACKEXCHANGE_PROVIDER, HACKERNEWS_PROVIDER),
    "news": (GDELT_PROVIDER,),
}


def apis_requested(categories=None, engines=None) -> set[str]:
    """API que l'onglet demande, d'après ses catégories SearXNG ou ses moteurs.

    Une seule règle, lisible dans l'interface : une source servie par une API et
    **nommée** (``openalex``, ``github``, ``gdelt``…) l'ouvre, et une catégorie
    SearXNG de :data:`API_SEARXNG_CATEGORIES` ouvre celles qu'elle cite
    (``science`` → les index bibliographiques, ``it`` → Git/Stack Overflow/HN,
    ``news`` → GDELT). Aucune heuristique sur les mots de la requête — un
    fournisseur ne devine pas le sujet.
    """
    wanted = {
        str(item).strip().lower() for item in (categories or []) if str(item).strip()
    }
    named = {str(item).strip().lower() for item in (engines or []) if str(item).strip()}
    names = {name for name in API_ENGINES if name in named}
    for category in wanted:
        names |= set(API_SEARXNG_CATEGORIES.get(category, ()))
    return {name for name in API_ENGINES if name in names}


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

    ``openalex``, ``semantic scholar``, ``arxiv`` et ``crossref`` (4.md §4.35,
    §4.36, §4.38) sont servis par leur API : envoyer les deux interrogerait deux
    fois la même source et ferait arriver les mêmes travaux avec des URL
    différentes. Ces noms restent dans les listes de sources — c'est eux qui
    déclenchent les API — mais ils ne sont plus transmis à l'instance, qui garde
    les autres moteurs de la catégorie. ``hal`` et ``dblp`` n'ont pas de moteur
    d'instance : les retirer ne change donc rien pour eux.
    """
    return [name for name in parse_engine_list(engines) if name not in API_ENGINES]


def default_category_sources() -> dict[str, list[str]]:
    """Return independent, ordered lists with optional environment overrides."""
    return {
        category: parse_engine_list(_env_str(f"CATEGORY_{category.upper()}_ENGINES"))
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


#: Moteurs SearXNG du **premier** ensemble d'une recherche ``general`` : les
#: deux agrégateurs qui répondent dans toutes les langues, demandés ensemble
#: (une seule requête SearXNG, deux moteurs) plutôt qu'en tournant d'un
#: ensemble à l'autre.
GENERAL_SEARXNG_ENGINES: tuple[str, ...] = ("brave", "duckduckgo")

#: Plafond du premier ensemble ``general`` : les deux agrégateurs ci-dessus,
#: dans **un seul** appel SearXNG.
GENERAL_SEARXNG_COUNT = 15

#: **Le** plan de la catégorie ``general`` : quel fournisseur interroge quel
#: ensemble de mots-clés, et combien de résultats on lui demande. Les trois
#: outils Web (``fast_search``, ``brained_search``, ``deep_brained_search``)
#: l'appliquent tel quel ; les autres catégories gardent le routage par liste
#: de sources (:meth:`CategorySourceRegistry.dispatch`).
#:
#: ``("searxng", 15)`` = l'instance SearXNG, moteurs
#: :data:`GENERAL_SEARXNG_ENGINES`, 15 résultats. L'entrée ``decodo`` est le
#: **SERP à quota** du créneau (Decodo → Google ; ReefAPI en relais de panne).
#: Les plafonds sont ceux de ``little`` : ``medium`` les relève de moitié
#: (:func:`slot_count`, ``llm2.size_factor``).
GENERAL_SLOTS: tuple[tuple[tuple[str, int], ...], ...] = (
    (("searxng", GENERAL_SEARXNG_COUNT), ("decodo", 15)),
    (("anysearch", 12),),
    (("keenable", 17), ("anysearch", 17)),
)

#: Dernier ensemble : Baidu pour un ensemble **chinois**, LangSearch sinon
#: (gratuit, sans champ de langue). C'est le seul appel qui dépend de la
#: langue de l'ensemble, et il ne dépend pas de la catégorie : en ``general``,
#: un ensemble chinois part chez Baidu au lieu de rester sans index chinois.
GENERAL_LAST_CHINESE: tuple[str, int] = ("baidu", 12)
GENERAL_LAST: tuple[str, int] = ("langsearch", 10)


def slot_count(count: int, factor: float = 1.0) -> int:
    """Plafond d'un fournisseur, relevé par ``factor`` (``medium`` : × 1,5).

    L'arrondi est fait **au demi supérieur** (``15 × 1,5 = 22,5 → 23``) :
    l'arrondi bancaire de :func:`round` donnerait 22 pour 15 et 26 pour 17, deux
    plafonds de même nature arrondis dans deux sens.
    """
    return max(1, int(int(count) * float(factor or 1.0) + 0.5))


def general_engines(language: str) -> list[str]:
    """Moteurs SearXNG du premier ensemble ``general``, pour cette langue.

    Brave et DuckDuckGo ne déclarent aucune restriction de langue
    (:data:`routing.ENGINE_LANGUAGES`) : le filtre ne retire donc rien
    aujourd'hui, mais il garde la règle de langue au même endroit que le reste
    du routage — et une langue sans moteur général retombe sur ceux de
    :func:`routing.fallback_engines`.
    """
    return engines_for_language(GENERAL_SEARXNG_ENGINES, language) or fallback_engines(
        language
    )


def general_searxng_spec(language: str = "en", factor: float = 1.0) -> dict:
    """L'appel SearXNG du plan ``general``, seul appel de repli des ensembles.

    C'est le seul fournisseur du plan qui ne dépend d'aucune clé : quand tous
    les autres d'un ensemble sont absents (pas de clé, interrupteur fermé,
    mode « fréquente »), l'ensemble tombe sur lui plutôt que de rester muet.
    """
    return {
        "provider": "searxng",
        "count": slot_count(GENERAL_SEARXNG_COUNT, factor),
        "engines": general_engines(language),
    }


def general_specs(
    index: int,
    last_index: int,
    *,
    language: str = "en",
    chinese: bool = False,
    factor: float = 1.0,
) -> list[dict]:
    """Appels Web d'un ensemble de mots-clés en catégorie ``general``.

    Rend, dans l'ordre du plan, des dictionnaires ``{"provider", "count"}``
    (plus ``"engines"`` pour SearXNG) — la même forme que
    :meth:`CategorySourceRegistry.dispatch`, sans les champs propres à
    l'exécution.

    ``last_index`` est la position du dernier ensemble de la recherche : il
    reçoit en plus Baidu (``chinese``) ou LangSearch, quel que soit son rang,
    pour qu'une recherche à deux ensembles ne se termine jamais sans l'un des
    deux. Un rang au-delà de :data:`GENERAL_SLOTS` (second tour, appelant
    généreux) n'a que ce dernier créneau : l'appelant applique alors son repli
    s'il ne reste rien.
    """
    slots: list[tuple[str, int]] = (
        list(GENERAL_SLOTS[index]) if 0 <= index < len(GENERAL_SLOTS) else []
    )
    if index == last_index:
        slots.append(GENERAL_LAST_CHINESE if chinese else GENERAL_LAST)
    specs: list[dict] = []
    for name, count in slots:
        if name == "searxng":
            specs.append(general_searxng_spec(language, factor))
        else:
            specs.append({"provider": name, "count": slot_count(count, factor)})
    return specs


def route_category(category: str, language: str, sources=None) -> dict:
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
    local = list(
        sources if sources is not None else DEFAULT_CATEGORY_SOURCES.get(category, ())
    )
    kept = engines_for_language(local, language)
    baidu = category in BAIDU_CATEGORIES and is_chinese_language(language)
    if baidu:
        # ensemble chinois d'une discipline : l'index chinois gratuit (le moteur
        # Baidu de SearXNG) passe en tête, les moteurs multilingues de la
        # catégorie restent — crossref et openalex publient aussi en chinois.
        native = [
            name for name in language_profile(language).native if name not in kept
        ]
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
        # les API servent ``openalex``, ``semantic scholar``, ``arxiv`` et
        # ``crossref`` (§4.35, §4.36, §4.38) : ces moteurs ne sont plus
        # demandés, et l'index porte sur les restants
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

        **AnySearch** takes no slot at all: its free quota (1 000 searches a
        day) is treated as unlimited, so every group asks it, and its ``tag``
        — the only field that selects a domain on ``POST /v1/search`` — comes
        from the group's category (``providers/anysearch.CATEGORY_TAGS``).

        A category whose source list cites an **API-served** source
        (``openalex`` §4.35, ``semantic scholar`` §4.36, ``arxiv``,
        ``crossref``, ``hal``, ``dblp`` §4.38) receives that API : free,
        keyless and outside every quota, it takes no slot and replaces nobody.
        For the names that are also SearXNG engines (``openalex``,
        ``semantic scholar``, ``arxiv``, ``crossref``) the API **replaces** the
        engine, which is therefore not requested — see
        :func:`without_api_engines`; for ``hal`` and ``dblp`` no such engine
        exists, so there is nothing to replace and no relay.

        ``github_code`` (the **file** search of GitHub) is served the same way,
        with one extra rule: the API allows 10 requests per minute, so only the
        **first** keyword set asks it.
        """
        requests: list[dict] = [
            {
                "provider": "searxng",
                "query": query.query,
                "language": query.language,
                "engines": self.searxng_engines(query.category, index, query.language),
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
        # API AnySearch (quota gratuit de 1 000 recherches par jour, traité
        # comme illimité) : elle reçoit **tous** les ensembles, comme
        # LangSearch, et son index vertical suit la catégorie de l'ensemble —
        # ``tag`` est le seul champ qui choisit le domaine côté recherche, et
        # ``params`` porte les paramètres obligatoires que la catégorie sait
        # remplir (``cybersecurity`` → ``target``).
        requests.append(
            {
                "provider": ANYSEARCH_PROVIDER,
                "query": query.query,
                "language": query.language,
                "time_range": query.time_range,
                "tag": anysearch_tag(query.category),
                "params": anysearch_params(query.category, query.query),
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
        # APIs bibliographiques (4.md §4.35, §4.36, §4.38) : une catégorie qui
        # cite ``openalex``, ``semantic scholar``, ``arxiv``, ``crossref``,
        # ``hal`` ou ``dblp`` dans ses sources est servie par l'API elle-même —
        # gratuite, sans clé, sans quota à arbitrer, et en parallèle des autres
        # fournisseurs. Le nom reste dans la liste des sources (Resources →
        # Categories) : l'utilisateur n'a rien à changer. Une API dont l'index
        # est anglophone (``semantic scholar``, ``arxiv``, ``dblp``) ou
        # francophone et anglophone (``hal``) n'est interrogée que pour une
        # langue qu'elle sert réellement (``routing.ENGINE_LANGUAGES``), comme
        # le moteur qu'elle remplace.
        sources = self.sources().get(query.category, ())
        for name in API_ENGINES:
            if name in sources and serves_language(name, query.language):
                if name == GITHUB_CODE_PROVIDER and index:
                    # la recherche de code est limitée à 10 requêtes par minute :
                    # seul le premier ensemble la demande (créneau à quota)
                    continue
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
        skip: tuple[str, ...] = (),
    ) -> str:
        """Ligne de trace d'un ensemble : fournisseurs **réellement** interrogés.

        ``extra`` nomme les fournisseurs qui ne viennent pas de
        :meth:`dispatch` mais d'une décision de l'orchestrateur — aujourd'hui le
        canal chinois (``serpapi``), qui sert un ensemble sans passer par le
        créneau payant. Sans lui, la trace affichait ``langsearch`` seul pour un
        ensemble servi par Baidu : la ligne mentait sur qui avait répondu.

        ``skip`` fait l'inverse : ``dispatch`` décrit tous les appels
        *possibles*, et un fournisseur qui n'est pas configuré (AnySearch sans
        clé) ne doit pas figurer dans la ligne — la trace dit qui a répondu, pas
        qui aurait pu.
        """
        details = []
        for item in self.dispatch(query, index, paid=paid, paid_all=paid_all):
            if item["provider"] in skip:
                continue
            suffix = ""
            if item["provider"] == "searxng":
                suffix = f" engines={','.join(item['engines'])}"
            elif item["provider"] == ANYSEARCH_PROVIDER:
                # quel domaine a servi l'ensemble (``general`` = aucun tag)
                suffix = f" tag={item['tag'] or 'general'}"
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
