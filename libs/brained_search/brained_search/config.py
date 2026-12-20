"""Configuration de la recherche unifiée : profils et réglages par défaut.

Les variables d'environnement sont lues avec le préfixe **BRAINED_** (nom
correct). L'ancien préfixe ``BRAINDED_`` (faute de frappe historique) reste
accepté pour ne pas casser une configuration existante, mais un
avertissement est journalisé une fois par variable.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional, Union

from . import trace_journal
from .authority import (
    AUTHORITY_COUNTRY_DEFAULT,
    AUTHORITY_MODE_DEFAULT,
    normalize_authority_country,
    normalize_authority_mode,
)

logger = logging.getLogger(__name__)

#: Valeurs admises du réglage d'usage (voir :attr:`BrainedSearchConfig.quota_mode`).
QUOTA_MODES = ("light", "frequent")
QUOTA_MODE_DEFAULT = "light"


def normalize_quota_mode(value) -> str:
    """``light`` ou ``frequent``, quelle que soit la saisie (défaut ``light``).

    Accepte les formes courtes et les libellés d'interface (``light``,
    ``légère``, ``frequent``, ``fréquente``) : un réglage mal orthographié ne
    doit pas changer silencieusement le comportement de la recherche.
    """
    text = str(value or "").strip().lower()
    return "frequent" if text.startswith(("freq", "fréq")) else QUOTA_MODE_DEFAULT


def _quota_mode() -> str:
    return normalize_quota_mode(_env_str("QUOTA_MODE", QUOTA_MODE_DEFAULT))


def _authority_mode() -> str:
    return normalize_authority_mode(_env_str("AUTHORITY_MODE", AUTHORITY_MODE_DEFAULT))


def _authority_country() -> str:
    return normalize_authority_country(
        _env_str("AUTHORITY_COUNTRY", AUTHORITY_COUNTRY_DEFAULT)
    )


# préfixes acceptés, du plus récent au plus ancien
_ENV_PREFIXES = ("BRAINED_", "BRAINDED_")
_warned_legacy: set[str] = set()

# Réglages partagés avec kotaemon, documentés et lus sans préfixe (README,
# table « Recherche unifiée » ; le @WebSearch du chat et le lanceur local
# exportent ces noms bruts). Le préfixe BRAINED_ reste prioritaire s'il est
# posé explicitement.
_SHARED_ENV_NAMES = frozenset(
    {
        "SEARXNG_URL",
        "SEARXNG_TIMEOUT_S",
        "JINA_API_KEY",
        "LANGSEARCH_API_KEY",
        # SerpApi est un service tiers : sa clé est documentée sans préfixe,
        # comme celle de LangSearch. ``BRAINED_SERPAPI_API_KEY`` reste accepté
        # et prioritaire.
        "SERPAPI_API_KEY",
        "SERPAPI_URL",
        # Decodo est un service tiers, comme LangSearch et SerpApi : ses clés
        # sont documentées sans préfixe. La variable du `.env` existant s'appelle
        # simplement ``DECODO``.
        "DECODO",
        "DECODO_API_KEY",
        # OpenAlex aussi (clé facultative) : elle se crée sur
        # https://openalex.org/settings/api, donc elle est documentée sans
        # préfixe comme les autres services tiers. ``BRAINED_OPENALEX_API_KEY``
        # reste accepté et prioritaire.
        "OPENALEX_API_KEY",
        # Idem pour Semantic Scholar, dont la clé se crée sur son propre site.
        "SEMANTIC_SCHOLAR_API_KEY",
        # Keenable, Stack Exchange et GitHub sont des services tiers dont la
        # clé (facultative) se crée sur leur site : documentée sans préfixe,
        # comme celles de LangSearch et Decodo. ``BRAINED_*`` reste prioritaire.
        "KEENABLE",
        "KEENABLE_API_KEY",
        "STACKEXCHANGE_API_KEY",
        "GITHUB_TOKEN",
    }
)


def _env_str(name: str, default: str = "") -> str:
    """Valeur d'environnement ``BRAINED_<name>`` (repli ``BRAINDED_<name>``,
    puis nom brut pour ``_SHARED_ENV_NAMES``)."""
    for prefix in _ENV_PREFIXES:
        value = os.getenv(f"{prefix}{name}")
        if value not in (None, ""):
            if prefix != _ENV_PREFIXES[0] and f"{prefix}{name}" not in _warned_legacy:
                _warned_legacy.add(f"{prefix}{name}")
                logger.warning(
                    "%s%s est obsolète (faute de frappe) : préférez %s%s",
                    prefix,
                    name,
                    _ENV_PREFIXES[0],
                    name,
                )
            return str(value)
    if name in _SHARED_ENV_NAMES:
        value = os.getenv(name)
        if value not in (None, ""):
            return str(value)
    return default


def _env_int(name: str, default: int) -> int:
    """Entier depuis l'environnement, avec repli silencieux sur ``default``."""
    try:
        value = _env_str(name)
        return int(value) if value else int(default)
    except (TypeError, ValueError):
        return int(default)


def _env_float(name: str, default: float) -> float:
    try:
        value = _env_str(name)
        return float(value) if value else float(default)
    except (TypeError, ValueError):
        return float(default)


def _env_optional_float(name: str) -> Optional[float]:
    """Flottant, ou ``None`` quand la variable est absente : un réglage
    facultatif (température de présélection) ne prend pas de valeur inventée."""
    try:
        value = _env_str(name)
        return float(value) if value else None
    except (TypeError, ValueError):
        return None


def _env_bool(name: str, default: bool) -> bool:
    value = _env_str(name)
    if not value:
        return bool(default)
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def _env_list(name: str, default: Optional[list[str]] = None) -> list[str]:
    value = _env_str(name)
    if not value:
        return list(default or [])
    return [item.strip() for item in value.split(",") if item.strip()]


# Profils : chaque profil décrit le comportement d'un des trois outils de
# recherche web + RAG (``PROFILE_TOOLS``). Les valeurs ci-dessous sont donc
# celles que l'outil applique, et les mêmes que celles de l'onglet « Unified
# search » et des agents du chat — le serveur MCP, lui, les passe explicitement.
#
# Plafond d'**une tentative** de la cascade sum_LLM/sel_LLM (un seul modèle). C'est
# aussi le pas dont l'enveloppe d'un appel s'allonge par repli disponible
# (``orchestrator._llm_budget``). À 30 s par modèle, trois tentatives coûtaient
# plus que le budget de synthèse : la deadline était mangée avant qu'un modèle
# ne réponde.
#
# Mesuré le 2026-12-11 sur le prompt de synthèse du dépôt (5 passages,
# 3,1 k caractères) : `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`
# rend un JSON valide en 10,7 s, `nvidia/nemotron-3-ultra-550b-a55b:free` en
# 33,9 s — tandis que `nvidia/nemotron-3.5-super-vl:free`, essayé le même
# jour, brûle son plafond de sortie en jetons de raisonnement et rend un
# contenu vide : un plafond bas ne fait pas que couper, il vide la réponse.
# Un plafond de 15 s éliminerait donc les plus lents avant leur réponse
# (synthèse vide à chaque appel) ; 45 s les laisse passer et borne toujours un
# modèle bloqué. Ce plafond ne concerne que les modèles LENTS : sel_LLM
# (présélection) reste servie en priorité par `llm2_timeout_s`, bien plus court.
DEFAULT_LLM_ATTEMPT_TIMEOUT_S = 45.0

# ``locks`` liste les options que l'outil n'expose pas : l'onglet « Unified
# search » les verrouille (contrôle désactivé) au lieu de laisser croire qu'un
# curseur peut les changer. Le moteur, lui, n'impose rien : le serveur MCP
# expose ces paramètres et garde la main. Les autres valeurs restent des
# valeurs par défaut qu'un curseur peut relever. ``synthesize`` vaut ``False``
# pour ``fast`` (l'outil ``fast_search`` ne fait pas de synthèse sum_LLM : il rend
# les extraits bruts), ``max_keyword_sets`` borne les ensembles de mots-clés de
# l'interface et du chat comme le fait chaque outil.
#
# ``max_passages_per_url`` vaut 4 / 6 / 7 selon le profil (fast, balanced,
# extended) ; délais globaux : 27, 87 et 159 s (le budget client du MCP pour
# ``fast_search``, un budget plus large pour les deux outils qui synthétisent :
# 75 et 135 s, relevés de 12 et 24 s pour laisser à sum_LLM le temps d'une
# synthèse lente sans que le client coupe).
#
# ``stage_caps`` plafonne **chaque étape** du pipeline, en secondes
# (``orchestrator._stage_budget``). Sans plafond, la première étape lente
# consommait toute la deadline : une instance SearXNG lente et deux reprises
# mangeaient ainsi la deadline de ``fast_search``, la présélection puis le
# scraping ne recevaient plus rien et la recherche rendait **zéro** passage,
# à l'échéance, justement quand le client coupait. Les trois plafonds de
# ``fast`` — recherche Web 8,5 s, présélection 6 s, lecture 12,5 s — font
# exactement les 27 s de la deadline : la lecture reçoit le reste, elle n'a pas
# de plafond à elle. Ce sont des **plafonds**, pas des réservations : chaque
# étape prend ``min(plafond, temps restant)`` et rend son temps aux suivantes,
# d'où une réponse bien avant les 30 s que coupent la plupart des chatbots,
# avec une seconde de marge pour la sérialisation et le transport. Mesuré dans
# l'application : la recherche rend en ~4 s (8,5 s quand une source est lente :
# c'est son délai client, la reprise est coupée par le plafond), la
# présélection est un seul appel court borné à 6 s, la lecture prend le reste.
#
# La répartition vient d'une raison de fond (4.md §4.45 et §4.46) : la
# présélection est la **seule** étape dont le résultat est un choix — les
# autres peuvent être coupées sans que la recherche change de nature, pas elle.
# Le plafond de recherche vaut pour l'étape entière (un seul budget partagé
# par les ensembles de mots-clés, voir ``orchestrator._stage_clock``) : appliqué
# par ensemble, il laissait la recherche durer trois fois son quota et ne
# laissait que 2,5 s à la présélection sur une échéance de 87 s. La lecture,
# elle, n'est plafonnée que pour les profils qui synthétisent
# (``scrape_left``) : pour ``fast`` elle prend le reste de la deadline, et ses
# 12,5 s ne bornent que la vague spéculative lancée pendant la présélection
# (40 % du quota, soit 5 s) et la vague des plugins ``scraper``. Ces 5 s
# tiennent sous les 6 s de présélection : quand sel_LLM est coupé et que les
# règles classent à sa place, le pari a déjà rendu ses pages — ce sont les
# premières de la sélection, réutilisées telles quelles
# (``orchestrator._scrape_web_hits``).
#
# ``stage_share`` fait le même travail en **parts de la deadline**
# (``balanced`` et ``extended``), pour une raison mesurée : sans plafond,
# l'étape ``web`` d'une
# recherche ``balanced`` a pris 56,8 s sur 75 s, la synthèse sum_LLM n'a reçu que
# les 18 s restantes et a été coupée avant de répondre (22 passages, zéro
# synthèse — 4.md §4.28/§4.29). Une part fixe garde le temps de sum_LLM quelle que
# soit la deadline demandée par l'appelant : 16 % recherche + 12 % présélection
# + 30 % scraping laissent **42 %** à la fusion et à la synthèse (31,5 s à 75 s,
# 37 s à 87 s, 67 s à 159 s), pour une synthèse mesurée entre 10 et 31 s selon le
# modèle. La présélection est passée de 10 à 12 % après mesure (4.md §4.45).
PROFILES: dict[str, dict] = {
    "fast": {
        "results_per_query": 24,
        "max_urls": 8,
        # deux pages de secours au lieu de quatre (4.md §4.47) : la présélection
        # demande ``max_urls + reserve_urls`` URL, et les classer coûte le plus
        # cher de la recherche. Une réserve de 2 couvre un refus isolé ;
        # au-delà, `fast` préfère rendre huit pages plus tôt que remplacer la
        # troisième — les profils `balanced` (4) et `extended` (6) gardent la
        # leur.
        "reserve_urls": 2,
        "rag_top_k": 15,
        "max_passages": 26,
        "max_tokens": 42_000,
        "deadline_s": 27.0,
        "max_passages_per_url": 4,
        # plafond par domaine resserré pour `fast` (balanced/extended : 10) :
        # 2 URL × 4 passages, pour ne pas couper la seconde URL du domaine
        "max_per_domain": 8,
        "use_llm2": True,
        "query_variants": 0,
        "second_pass": False,
        "synthesize": False,
        "max_keyword_sets": 3,
        "stage_caps": {"search": 8.5, "select": 6.0, "scrape": 12.5},
        "locks": {"query_variants": 0, "second_pass": False},
    },
    "balanced": {
        "results_per_query": 24,
        "max_urls": 8,
        "reserve_urls": 4,
        "rag_top_k": 15,
        "max_passages": 32,
        "max_tokens": 60_000,
        "deadline_s": 87.0,
        "max_passages_per_url": 6,
        "use_llm2": True,
        "query_variants": 0,
        "second_pass": False,
        "synthesize": True,
        "max_keyword_sets": 3,
        "stage_caps": {},
        "stage_share": {"search": 0.16, "select": 0.12, "scrape": 0.30},
        "locks": {"query_variants": 0},
    },
    "extended": {
        "results_per_query": 30,
        "max_urls": 10,
        "reserve_urls": 6,
        "rag_top_k": 27,
        "max_passages": 60,
        "max_tokens": 120_000,
        "deadline_s": 159.0,
        "max_passages_per_url": 7,
        "use_llm2": True,
        "query_variants": 3,
        "second_pass": True,
        "synthesize": True,
        "max_keyword_sets": 4,
        "stage_caps": {},
        "stage_share": {"search": 0.16, "select": 0.12, "scrape": 0.30},
        "locks": {"second_pass": True},
    },
}

#: Nom de l'outil MCP qui applique chaque profil : c'est sous ce nom que
#: l'onglet « Unified search » les propose, et c'est cette valeur qu'il envoie
#: dans ``SearchRequest.profile``. Les clés courtes de :data:`PROFILES` restent
#: la référence interne (MCP, agents du chat). Le profil ``extended`` (outil
#: ``deep_brained_search``, qui garde son nom) s'appelait ``deep`` puis
#: ``long`` : les anciens noms restent admis par :func:`resolve_profile` pour
#: ne pas casser un appelant existant.
PROFILE_TOOLS: dict[str, str] = {
    "fast": "fast_search",
    "balanced": "brained_search",
    "extended": "deep_brained_search",
}

#: Anciens noms du profil ``extended`` : ils sont traduits pour qu'un appelant
#: — ou une requête antérieure au renommage — garde le profil attendu au lieu
#: du repli ``balanced`` silencieux.
PROFILE_ALIASES: dict[str, str] = {
    "deep": "extended",
    "long": "extended",
}


def resolve_profile(profile: str) -> str:
    """Ramène un nom d'outil (``fast_search``) à sa clé de :data:`PROFILES`.

    Une clé courte est renvoyée telle quelle ; un nom inconnu aussi, pour que
    :meth:`BrainedSearchConfig.profile_settings` garde son repli. Les anciens
    noms du profil ``extended`` (``deep``, ``long``) sont traduits par
    :data:`PROFILE_ALIASES`.
    """
    for key, tool in PROFILE_TOOLS.items():
        if profile == tool:
            return key
    return PROFILE_ALIASES.get(profile, profile)


def profile_max_keyword_sets(profile: str) -> int:
    """Nombre d'ensembles de mots-clés que le profil accepte (2, 3 ou 5)."""
    entry = PROFILES.get(resolve_profile(profile), PROFILES["balanced"])
    return int(entry.get("max_keyword_sets", 10))


def profile_synthesizes(profile: str) -> bool:
    """``False`` pour le profil ``fast`` : sum_LLM n'est pas appelé."""
    entry = PROFILES.get(resolve_profile(profile), PROFILES["balanced"])
    return bool(entry.get("synthesize", True))


# ---------------------------------------------------------------------------
# Réglages de profils modifiables (GUI ktem « Outils MCP », fichier
# ``profiles.json`` relu au démarrage et après chaque enregistrement).
#
# Seuls les curseurs scalaires sont modifiables : ``stage_caps``, ``stage_share``
# et ``locks`` décrivent le découpage du pipeline et restent définis dans le
# code — un réglage écrit à la main dans le fichier pour ces clés est ignoré.
PROFILE_OVERRIDE_KEYS: dict[str, tuple[str, float, float]] = {
    # clé -> (type, minimum, maximum) — les bornes couvrent celles des
    # curseurs de l'onglet « Unified search » : un réglage visible doit
    # pouvoir être appliqué à l'outil sans être refusé.
    "deadline_s": ("float", 5.0, 600.0),
    "results_per_query": ("int", 1, 100),
    "max_urls": ("int", 1, 50),
    "reserve_urls": ("int", 0, 20),
    "rag_top_k": ("int", 1, 100),
    "max_passages": ("int", 1, 200),
    "max_tokens": ("int", 1_000, 1_000_000),
    "max_passages_per_url": ("int", 1, 20),
    "max_keyword_sets": ("int", 1, 10),
    "query_variants": ("int", 0, 5),
    "use_llm2": ("bool", 0, 1),
    "second_pass": ("bool", 0, 1),
    "synthesize": ("bool", 0, 1),
}


def apply_profile_overrides(overrides: dict) -> list[str]:
    """Applique des réglages de profils par-dessus :data:`PROFILES`, en place.

    ``overrides`` lie une clé de :data:`PROFILES` (``"balanced"``,
    ``"extended"``) aux valeurs à modifier. Chaque valeur est validée par
    :data:`PROFILE_OVERRIDE_KEYS` (type, bornes) ; une clé inconnue, un
    profil inconnu ou une valeur hors bornes est **ignorée** et nommée dans
    la liste retournée — le moteur garde alors sa valeur précédente au lieu
    d'accepter un réglage qui casserait le pipeline (une deadline nulle, un
    plafond de passages négatif…).

    Idempotent : appliquer deux fois le même dictionnaire ne change rien.
    C'est ce que fait l'app ktem avec le fichier ``profiles.json``
    (au démarrage, puis après chaque enregistrement depuis la GUI).
    """
    rejected: list[str] = []
    for profile, values in (overrides or {}).items():
        key = resolve_profile(profile)
        entry = PROFILES.get(key)
        if not isinstance(values, dict) or entry is None:
            rejected.append(f"{profile}: unknown profile")
            continue
        for setting, value in values.items():
            rule = PROFILE_OVERRIDE_KEYS.get(setting)
            if rule is None:
                rejected.append(f"{profile}.{setting}: not editable")
                continue
            kind, low, high = rule
            try:
                clean: Union[bool, int, float]
                if kind == "bool":
                    clean = bool(value)
                elif kind == "int":
                    clean = int(value)
                else:
                    clean = float(value)
            except (TypeError, ValueError):
                rejected.append(f"{profile}.{setting}: {value!r} is not a {kind}")
                continue
            if not low <= clean <= high:
                rejected.append(f"{profile}.{setting}: {clean} out of [{low}, {high}]")
                continue
            entry[setting] = clean
            # Un réglage verrouillé (``locks``) l'était pour figer la valeur
            # du code ; une valeur choisie par l'administrateur la remplace,
            # et le verrou disparaît avec elle (l'onglet redevient libre).
            locks = entry.get("locks")
            if isinstance(locks, dict) and setting in locks:
                del locks[setting]
    return rejected


# Moteurs et catégorie interrogés quand rien n'est précisé dans la requête.
# Ce ne sont PAS les seuls moteurs disponibles : l'instance SearXNG charge tout
# son catalogue (searxng/settings.yml) et un appelant peut nommer n'importe quel
# moteur (`engines`) ou n'importe quelle catégorie, qui l'emporte alors sur ce
# défaut (SearXNGProvider.select_scope). « general » n'est qu'une portée par
# défaut : SearXNG fait l'UNION du paramètre `engines` et des moteurs de la
# catégorie demandée, donc l'envoyer ajouterait ses ~55 moteurs à ces quatre-là.
DEFAULT_SEARXNG_ENGINES = ("brave", "duckduckgo", "google", "startpage", "gmx")
DEFAULT_SEARXNG_CATEGORIES = ("general",)

# Point d'entrée de l'API LangSearch (second fournisseur Web).
DEFAULT_LANGSEARCH_URL = "https://api.langsearch.com/v1/web-search"

# API AnySearch (https://www.anysearch.com/docs/api-endpoints) : trois
# endpoints (recherche, découverte des capacités, extraction), un quota gratuit
# de **1 000 recherches par jour**, sans arbitrage local — le fournisseur sert
# donc tous les ensembles de mots-clés. La clé, gratuite, est **requise** :
# sans elle l'API ne rend que quelques requêtes anonymes par adresse IP avant
# de répondre ``402``. Elle n'est jamais journalisée.
DEFAULT_ANYSEARCH_URL = "https://api.anysearch.com/v1/search"

# MCP public de Parallel : **aucune inscription, aucune clé, aucun quota**. Le
# seul chemin autorisé est ``parallel_service`` (endpoint figé, outil
# ``web_search`` seul) ; le fournisseur ``providers/parallel.py`` le ramène au
# contrat commun des fournisseurs Web.
DEFAULT_PARALLEL_URL = "https://mcp.parallel.ai/mcp"

# API OpenAlex (https://docs.openalex.org) : l'index scientifique gratuit et
# **sans clé** des catégories de :data:`brained_search.categories` qui citent
# ``openalex``. Aucun quota à arbitrer : le fournisseur ne demande que l'adresse
# de contact facultative (« file courtoise ») et accepte une clé facultative
# pour disposer d'un budget quotidien propre.
DEFAULT_OPENALEX_URL = "https://api.openalex.org/works"

# API Graph de Semantic Scholar (https://api.semanticscholar.org) : l'autre
# index scientifique gratuit des catégories qui citent ``semantic scholar``.
# Clé facultative (elle relève la limite et isole de la file partagée) ; sans
# elle, la file publique répond très souvent ``429``.
DEFAULT_SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

# APIs bibliographiques ajoutées après OpenAlex et Semantic Scholar (4.md
# §4.38) : toutes **gratuites et sans clé**, donc sans quota à arbitrer — un
# simple interrupteur et, pour Crossref et Unpaywall, une adresse de contact
# facultative (la « file polie » du fournisseur).
#: HAL (https://api.archives-ouvertes.fr/docs) : l'archive ouverte française,
#: API Solr (``q``, ``fq``, ``fl``, ``rows``).
DEFAULT_HAL_URL = "https://api.archives-ouvertes.fr/search/"
#: arXiv (https://info.arxiv.org/help/api) : les préprints, réponse **Atom**.
DEFAULT_ARXIV_URL = "https://export.arxiv.org/api/query"
#: Crossref (https://api.crossref.org) : les DOI et leurs métadonnées.
DEFAULT_CROSSREF_URL = "https://api.crossref.org/works"
#: DBLP (https://dblp.org/faq/How+to+use+the+dblp+search+API.html) : la
#: bibliographie de l'informatique.
DEFAULT_DBLP_URL = "https://dblp.org/search/publ/api"
#: Unpaywall (https://unpaywall.org/products/api) : le lien **libre** d'un DOI.
#: Ce n'est pas un moteur de recherche mais un résolveur : il remplace l'URL
#: d'un DOI par celle de l'article en accès libre, avant le scraping.
DEFAULT_UNPAYWALL_URL = "https://api.unpaywall.org/v2"

# API SERP de Bright Data (https://api.brightdata.com/request) : depuis le
# §4.26 elle ne sert plus que **Baidu**, c'est-à-dire le canal chinois (§4.25) —
# l'ensemble de mots-clés en chinois d'une catégorie technique ou scientifique.
# Elle rend du **HTML brut** (format par défaut de la zone SERP), que
# ``providers/brightdata.py`` parse lui-même : Bright Data n'expose pas de JSON
# parsé pour ce moteur.
DEFAULT_BRIGHTDATA_URL = "https://api.brightdata.com/request"

# API « search » de Decodo
# (https://help.decodo.com/docs/web-data-api-search-parameters) :
# le SERP Google du créneau payant, à la place du SERP Google de Bright Data.
# ``gl``/``locale`` valent **US/en** par défaut ; la langue du groupe de
# mots-clés les remplace à l'appel (BCP 47 : ``fr`` → Google France en
# français, ``fr-CA`` → Google Canada), voir ``providers/decodo.py``.
DEFAULT_DECODO_URL = "https://data.decodo.com/v1/search"
DEFAULT_DECODO_GL = "US"
DEFAULT_DECODO_LOCALE = "en"

# API de recherche ReefAPI (SERP Bing ou Brave, voir
# https://reefapi.com/docs) : **relais** du créneau payant depuis le §4.26. Il
# ne sert que si Decodo échoue (clé révoquée, 5xx, panne) : un appel échoué
# n'est facturé par personne, donc rejouer ne coûte rien — et une panne du
# fournisseur du créneau ne doit pas rendre l'ensemble muet (§4.23).
DEFAULT_REEFAPI_URL = "https://api.reefapi.com"
DEFAULT_REEFAPI_ENGINE = "bing"

# API « search » de Keenable (https://docs.keenable.ai/api-reference/search.md) :
# un index Web sémantique qui rend des pages classées avec leur extrait. Il
# occupe le **créneau à quota** comme Decodo, mais il est le seul à fonctionner
# **sans rien configurer** : sans clé, le chemin ``/public`` est gratuit et
# limité par adresse IP (l'appel doit alors nommer l'application dans
# ``X-Keenable-Title``) ; avec une clé, chaque appel réussi est facturé au
# crédit. C'est le réglage ``light`` / ``frequent`` de §4.24 qui décide de sa
# fréquence, comme pour les autres fournisseurs du créneau.
DEFAULT_KEENABLE_URL = "https://api.keenable.ai/v1/search"
DEFAULT_KEENABLE_PUBLIC_URL = "https://api.keenable.ai/v1/search/public"
#: Mode de recherche : ``pro`` (récupération plus profonde, meilleur classement)
#: ou ``realtime`` (le plus rapide). ``realtime`` par défaut : l'appel part dans
#: un budget d'étape de 9,5 à 30 s, et l'extrait suffit à présélectionner.
DEFAULT_KEENABLE_MODE = "realtime"

# API Stack Exchange (https://api.stackexchange.com/docs) : les questions d'un
# site du réseau — Stack Overflow pour l'informatique. Gratuite et sans clé
# (300 requêtes par jour et par adresse IP) ; une clé donne un quota propre.
DEFAULT_STACKEXCHANGE_URL = "https://api.stackexchange.com/2.3/search/advanced"

# API de recherche GitHub (https://docs.github.com/rest/search) : les dépôts
# publics qui répondent à un sujet de code. Gratuite ; un jeton personnel
# relève la limite de 10 à 30 requêtes par minute.
DEFAULT_GITHUB_URL = "https://api.github.com/search/repositories"

# API HN Algolia (https://hn.algolia.com/api) : les histoires de Hacker News,
# sans clé ni quota annoncé. Aucun moteur SearXNG ne porte ce nom.
DEFAULT_HACKERNEWS_URL = "https://hn.algolia.com/api/v1/search"

# API DOC 2.0 de GDELT (https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) :
# la presse mondiale en ligne, plus de 65 langues. Gratuite, sans clé ; GDELT
# demande **un appel toutes les 5 secondes au plus**.
DEFAULT_GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

# SerpApi (https://serpapi.com) : **conservé mais hors routage** depuis le
# §4.26. Il assurait le canal chinois (moteur ``baidu``) ; Bright Data le
# remplace, et SerpApi reste un fournisseur complet, testé, appelable
# explicitement (``serpapi_enabled`` / option de requête), désactivé par défaut
# en attendant l'« autre chose » à laquelle il est destiné. Aucune catégorie ne
# le sollicite : le brancher de nouveau est un changement de configuration, pas
# de code.
DEFAULT_SERPAPI_URL = "https://serpapi.com/search"
DEFAULT_SERPAPI_ENGINE = "baidu"
#: ``ct`` de SerpApi : ``1`` toutes les langues, ``2`` chinois simplifié,
#: ``3`` chinois traditionnel. Un ensemble chinois se lit en simplifié ; ce
#: réglage est le seul « filtre de langue » que le moteur ``baidu`` accepte.
DEFAULT_SERPAPI_CT = "2"

#: Domaines rejetés sur le canal chinois, dans l'ordre où ils apparaissent dans
#: la requête (``-site:kaifa.baidu.com -site:csdn.net …``). Un seul propriétaire
#: — :mod:`brained_search.providers.blocklist` — les deux filtres en dérivent :
#: les opérateurs ``-site:`` de la requête et le rejet après parsing.
#:
#: - ``kaifa.baidu.com`` : 开发者搜索, l'agrégateur de développement de Baidu, qui
#:   renvoie une page de résultats au lieu du document ;
#: - ``csdn.net`` : ferme de contenu qui recopie la documentation officielle ;
#: - ``zhihu.com`` : réponses recopiées, souvent sans source ;
#: - ``juejin.cn`` : billets recyclés, très bien référencés sur Baidu ;
#: - ``baijiahao.baidu.com``, ``mbd.baidu.com``, ``word.baidu.com`` : les
#:   propres fermes de Baidu (百家号, fil mobile, « notes »), mesurées comme la
#:   première source de bruit sur une requête technique chinoise ;
#: - ``book118.com`` : banque de documents (PDF/DOCX payants) qui remonte sur
#:   toutes les requêtes scolaires et techniques ;
#: - ``51cto.com`` : même ferme de recopie que CSDN, mesurée sur « 机器学习
#:   入门 » (billet SEO recopié d'un outil de traduction).
#:
#: La liste de départ est modifiable (``BRAINED_BAIDU_BLOCK_DOMAINS``) et peut
#: être étendue par un fichier **uBlacklist** (``BRAINED_UBLACKLIST_FILES``).
DEFAULT_BLOCKED_DOMAINS: tuple[str, ...] = (
    "kaifa.baidu.com",
    "csdn.net",
    "zhihu.com",
    "juejin.cn",
    "baijiahao.baidu.com",
    "mbd.baidu.com",
    "word.baidu.com",
    "recommend_list.baidu.com",
    "top.baidu.com",
    "book118.com",
    "51cto.com",
)


#: Appelable LLM accepté par le pipeline : ``prompt -> str`` **synchrone**
#: (LLM kotaemon wrappé) ou **coroutine** (client HTTP asynchrone natif,
#: :class:`~brained_search.cascade.LLMCascade`). C'est ``llm2.call_llm`` qui
#: choisit comment l'invoquer ; le type des deux formes est donc déclaré ici.
LLMCallable = Union[Callable[[str], str], Callable[[str], Awaitable[str]]]


@dataclass
class BrainedSearchConfig:
    """Réglages de l'orchestrateur.

    llm1 / llm2 : :data:`LLMCallable` (``prompt: str -> str`` synchrone ou
    coroutine ; typiquement des LLM kotaemon wrappés). llm2 doit être un petit
    modèle économique.
    search_provider : fournisseur de recherche Web (SearXNG par défaut).
    rag_backend : backend RAG (branche documents internes).
    reranker : callable ``(query, passages) -> passages triés avec score``.
    """

    searxng_url: str = field(
        default_factory=lambda: _env_str("SEARXNG_URL", "") or "http://searxng:8080"
    )
    # 5 s, **une** reprise : deux tentatives (≈ 10,7 s avec le backoff) tiennent
    # dans les 12 s que le profil ``balanced`` réserve à la recherche Web, donc
    # la reprise sert encore à quelque chose. À 25 s et deux reprises (76 s au
    # pire), une seule instance SearXNG lente mangeait l'étape entière et
    # l'échéance avec elle (4.md §4.28, §4.29) — alors que les trois autres
    # fournisseurs avaient répondu en quelques secondes.
    #
    # Le plafond côté serveur (`searxng/settings.yml`, `outgoing`) est plus bas
    # encore (4 s) : SearXNG rend la main avec les résultats déjà obtenus par
    # ses moteurs, donc ce délai client ne coupe pas la collecte, il coupe une
    # instance bloquée. À 8,5 s, une tentative tient dans la part de recherche
    # des trois profils (8,5 s pour `fast`, soit tout juste son délai client,
    # 12 s pour `balanced`) ; la reprise n'a plus que le mou restant, elle n'est
    # donc plus rejouée en entier.
    searxng_timeout_s: float = field(
        default_factory=lambda: _env_float("SEARXNG_TIMEOUT_S", 8.5)
    )
    searxng_max_retries: int = field(
        default_factory=lambda: _env_int("SEARXNG_MAX_RETRIES", 1)
    )
    searxng_engine_cooldown_s: float = field(
        default_factory=lambda: _env_float("SEARXNG_ENGINE_COOLDOWN_S", 3600.0)
    )
    # nombre max de requêtes SearXNG simultanées, tous utilisateurs confondus
    searxng_max_concurrency: int = field(
        default_factory=lambda: _env_int("SEARXNG_MAX_CONCURRENCY", 4)
    )
    # Moteurs et catégories par défaut, utilisés quand la requête n'en nomme
    # aucun. L'instance SearXNG, elle, charge tout son catalogue : nommer un
    # moteur ou une catégorie dans la requête remplace ce défaut.
    searxng_engines: list[str] = field(
        default_factory=lambda: _env_list(
            "SEARXNG_ENGINES", list(DEFAULT_SEARXNG_ENGINES)
        )
    )
    searxng_categories: list[str] = field(
        default_factory=lambda: _env_list(
            "SEARXNG_CATEGORIES", list(DEFAULT_SEARXNG_CATEGORIES)
        )
    )
    searxng_safesearch: str = field(
        default_factory=lambda: _env_str("SEARXNG_SAFESEARCH", "0")
    )
    # Ordered application-category engines. Injected by the ktem GUI/settings;
    # environment fallbacks are used by the standalone server.
    category_engines: Optional[dict[str, list[str]]] = None
    # Additional installed search provider names per application category.
    # Only administrator-selected plugins are queried, never arbitrary tool input.
    category_providers: dict[str, list[str]] = field(default_factory=dict)
    # Optional in-process plugin registry; constructed lazily by the orchestrator.
    provider_plugins: Any = None
    # LangSearch : second fournisseur Web, interrogé **en parallèle** de
    # SearXNG. Ses résultats s'ajoutent à ceux de SearXNG, puis l'ensemble part
    # en un seul appel de présélection à sel_LLM. Sans clé API, la recherche
    # LangSearch est simplement ignorée (SearXNG reste seul).
    langsearch_enabled: bool = field(
        default_factory=lambda: _env_bool("LANGSEARCH_ENABLED", True)
    )
    langsearch_api_key: str = field(
        default_factory=lambda: _env_str("LANGSEARCH_API_KEY")
    )
    langsearch_url: str = field(
        default_factory=lambda: _env_str("LANGSEARCH_URL", DEFAULT_LANGSEARCH_URL)
    )
    # même ordre de grandeur que SearXNG : les deux recherches partent
    # ensemble, un délai plus long ne servirait qu'à retarder la fusion
    langsearch_timeout_s: float = field(
        default_factory=lambda: _env_float("LANGSEARCH_TIMEOUT_S", 10.0)
    )
    langsearch_max_retries: int = field(
        default_factory=lambda: _env_int("LANGSEARCH_MAX_RETRIES", 1)
    )
    # ``count`` de l'API LangSearch (1–50) ; 0 = celui de la requête
    # (results_per_query), pour ne rien régler deux fois
    langsearch_count: int = field(
        default_factory=lambda: _env_int("LANGSEARCH_COUNT", 0)
    )
    # préréglage de fraîcheur de l'API (noLimit, oneDay, oneWeek, oneMonth,
    # oneYear) ; vide = la fraîcheur de la requête (Recency de l'interface)
    langsearch_freshness: str = field(
        default_factory=lambda: _env_str("LANGSEARCH_FRESHNESS")
    )
    # 0 = extraits (snippet) ; > 0 = texte des pages, borné à N caractères
    # (contents.text.maxCharacters)
    langsearch_text_max_chars: int = field(
        default_factory=lambda: _env_int("LANGSEARCH_TEXT_MAX_CHARS", 0)
    )
    # --- AnySearch : fournisseur Web à **17 domaines** ---
    # Quota gratuit de 1 000 recherches par jour, traité comme **illimité**
    # (comme LangSearch) : il est donc interrogé sur **tous** les ensembles de
    # mots-clés, sans créneau ni compteur. Sans clé, il est ignoré (l'API ne
    # rend que quelques requêtes anonymes par IP avant un ``402``).
    anysearch_enabled: bool = field(
        default_factory=lambda: _env_bool("ANYSEARCH_ENABLED", True)
    )
    anysearch_api_key: str = field(
        default_factory=lambda: _env_str("ANYSEARCH_API_KEY")
    )
    anysearch_url: str = field(
        default_factory=lambda: _env_str("ANYSEARCH_URL", DEFAULT_ANYSEARCH_URL)
    )
    # même ordre de grandeur que les autres fournisseurs : l'appel part en
    # parallèle, un délai plus long ne servirait qu'à retarder la fusion
    anysearch_timeout_s: float = field(
        default_factory=lambda: _env_float("ANYSEARCH_TIMEOUT_S", 10.0)
    )
    anysearch_max_retries: int = field(
        default_factory=lambda: _env_int("ANYSEARCH_MAX_RETRIES", 1)
    )
    #: Résultats demandés par requête ; 0 = ceux de la requête
    #: (``results_per_query``). L'API borne à 10 (au-delà : 400).
    anysearch_max_results: int = field(
        default_factory=lambda: _env_int("ANYSEARCH_MAX_RESULTS", 0)
    )
    #: Zone de l'index : ``cn`` ou ``intl``. Vide = déduite de l'ensemble
    #: (chinois → cn, sinon intl).
    anysearch_zone: str = field(default_factory=lambda: _env_str("ANYSEARCH_ZONE"))
    # --- Parallel : troisième fournisseur Web, **sans clé ni quota** ---
    # Le serveur MCP public de Parallel (``https://mcp.parallel.ai/mcp``) ne
    # demande ni inscription ni clé, et ne facture rien : comme LangSearch et
    # AnySearch, il n'y a donc **rien à arbitrer**, seulement un interrupteur.
    # C'est un fournisseur comme les autres (``providers/parallel.py``) : un
    # appel par ensemble de mots-clés, ses URL entrent dans le RRF et dans la
    # présélection, et les pages retenues sont scrapées.
    parallel_enabled: bool = field(
        default_factory=lambda: _env_bool("PARALLEL_ENABLED", True)
    )
    # endpoint figé du MCP public (aucune clé à joindre)
    parallel_url: str = field(
        default_factory=lambda: _env_str("PARALLEL_URL", DEFAULT_PARALLEL_URL)
    )
    # même ordre de grandeur que SearXNG et LangSearch : l'appel part en
    # parallèle, un délai plus long ne servirait qu'à retarder la fusion. Une
    # session MCP (poignée de main + appel) tient dans ce budget, et le service
    # le plafonne à 30 s.
    parallel_timeout_s: float = field(
        default_factory=lambda: _env_float("PARALLEL_TIMEOUT_S", 12.0)
    )
    #: Résultats demandés par requête ; 0 = ceux de la requête
    #: (``results_per_query``). Le service plafonne à 50.
    parallel_max_results: int = field(
        default_factory=lambda: _env_int("PARALLEL_MAX_RESULTS", 0)
    )
    # --- OpenAlex : l'index scientifique, gratuit et sans clé (§4.35) ---
    # Il sert les catégories dont la liste de sources cite ``openalex``
    # (``academic``, ``ai``, ``astronomy``, ``chemistry``, ``economy``,
    # ``history``, ``physics``, ``psychology``, ``mathematics``,
    # ``science_other``) et, dans l'onglet, une recherche dont la catégorie
    # SearXNG ``science`` (ou un moteur ``openalex``) est demandée. Aucun quota
    # à arbitrer : il n'y a rien à économiser, seulement un appel de plus en
    # parallèle — d'où un simple interrupteur.
    openalex_enabled: bool = field(
        default_factory=lambda: _env_bool("OPENALEX_ENABLED", True)
    )
    # Adresse de contact de la « file courtoise » : ni obligatoire, ni secrète.
    # Vide = file partagée de l'adresse IP, que le fournisseur documente comme
    # plus lente et plus étroite.
    openalex_mailto: str = field(default_factory=lambda: _env_str("OPENALEX_MAILTO"))
    # Clé facultative (https://openalex.org/settings/api) : budget quotidien
    # propre au lieu du budget partagé. Jamais écrite dans les journaux.
    openalex_api_key: str = field(default_factory=lambda: _env_str("OPENALEX_API_KEY"))
    openalex_url: str = field(
        default_factory=lambda: _env_str("OPENALEX_URL", DEFAULT_OPENALEX_URL)
    )
    # même ordre de grandeur que les autres fournisseurs : l'appel part en
    # parallèle, un délai plus long ne servirait qu'à retarder la fusion
    openalex_timeout_s: float = field(
        default_factory=lambda: _env_float("OPENALEX_TIMEOUT_S", 10.0)
    )
    openalex_max_retries: int = field(
        default_factory=lambda: _env_int("OPENALEX_MAX_RETRIES", 1)
    )
    # --- Semantic Scholar : le second index scientifique (§4.36) ---
    # Il sert les catégories dont la liste de sources cite ``semantic scholar``
    # (``academic``, ``ai``, ``science_other``) et, dans l'onglet, une recherche
    # de catégorie SearXNG ``science``. L'index est anglophone : le routage
    # (``routing.py``) ne l'interroge que pour un ensemble en anglais.
    semantic_scholar_enabled: bool = field(
        default_factory=lambda: _env_bool("SEMANTIC_SCHOLAR_ENABLED", True)
    )
    # Clé facultative (https://www.semanticscholar.org/product/api) : elle isole
    # de la file partagée, qui répond ``429`` presque en continu. Jamais écrite
    # dans les journaux.
    semantic_scholar_api_key: str = field(
        default_factory=lambda: _env_str("SEMANTIC_SCHOLAR_API_KEY")
    )
    semantic_scholar_url: str = field(
        default_factory=lambda: _env_str(
            "SEMANTIC_SCHOLAR_URL", DEFAULT_SEMANTIC_SCHOLAR_URL
        )
    )
    semantic_scholar_timeout_s: float = field(
        default_factory=lambda: _env_float("SEMANTIC_SCHOLAR_TIMEOUT_S", 10.0)
    )
    semantic_scholar_max_retries: int = field(
        default_factory=lambda: _env_int("SEMANTIC_SCHOLAR_MAX_RETRIES", 1)
    )
    # Après un ``429``, plus aucun appel ne part pendant ce délai : insister sur
    # une file saturée ne rend pas la main plus vite, et le relais SearXNG sert
    # la même source entre-temps (§4.36).
    semantic_scholar_cooldown_s: float = field(
        default_factory=lambda: _env_float("SEMANTIC_SCHOLAR_COOLDOWN_S", 900.0)
    )
    # --- HAL, arXiv, Crossref, DBLP : quatre index de plus (4.md §4.38) ---
    # Même règle qu'OpenAlex (§4.35) : un nom de source cité par la liste d'une
    # catégorie (``hal``, ``arxiv``, ``crossref``, ``dblp``) est servi par l'API
    # elle-même, qui remplace le moteur SearXNG homonyme — sauf pour ``hal`` et
    # ``dblp``, qui n'ont pas de moteur d'instance et sont donc servis seuls.
    # Gratuits et sans clé, ils n'ont rien à arbitrer : un interrupteur chacun.
    hal_enabled: bool = field(default_factory=lambda: _env_bool("HAL_ENABLED", True))
    hal_url: str = field(default_factory=lambda: _env_str("HAL_URL", DEFAULT_HAL_URL))
    # même ordre de grandeur que les autres fournisseurs : l'appel part en
    # parallèle, un délai plus long ne servirait qu'à retarder la fusion
    hal_timeout_s: float = field(
        default_factory=lambda: _env_float("HAL_TIMEOUT_S", 10.0)
    )
    hal_max_retries: int = field(default_factory=lambda: _env_int("HAL_MAX_RETRIES", 1))
    arxiv_enabled: bool = field(
        default_factory=lambda: _env_bool("ARXIV_ENABLED", True)
    )
    arxiv_url: str = field(
        default_factory=lambda: _env_str("ARXIV_URL", DEFAULT_ARXIV_URL)
    )
    arxiv_timeout_s: float = field(
        default_factory=lambda: _env_float("ARXIV_TIMEOUT_S", 10.0)
    )
    arxiv_max_retries: int = field(
        default_factory=lambda: _env_int("ARXIV_MAX_RETRIES", 1)
    )
    crossref_enabled: bool = field(
        default_factory=lambda: _env_bool("CROSSREF_ENABLED", True)
    )
    # Adresse de contact de la « file polie » : facultative, ni secrète ni
    # obligatoire. À défaut, celle d'OpenAlex sert (une seule adresse à régler).
    crossref_mailto: str = field(
        default_factory=lambda: _env_str("CROSSREF_MAILTO")
        or _env_str("OPENALEX_MAILTO")
    )
    crossref_url: str = field(
        default_factory=lambda: _env_str("CROSSREF_URL", DEFAULT_CROSSREF_URL)
    )
    crossref_timeout_s: float = field(
        default_factory=lambda: _env_float("CROSSREF_TIMEOUT_S", 10.0)
    )
    crossref_max_retries: int = field(
        default_factory=lambda: _env_int("CROSSREF_MAX_RETRIES", 1)
    )
    # Désactivé par défaut : DBLP est passé derrière le contrôle anti-robot
    # Anubis (réponse ``202`` et une page HTML au lieu du JSON), donc depuis une
    # adresse ordinaire l'appel échoue **à chaque recherche** — un échec nommé
    # dans les erreurs partielles pour rien. ``BRAINED_DBLP_ENABLED=true`` le
    # remet dans la recherche depuis une adresse qui passe ce contrôle.
    dblp_enabled: bool = field(
        default_factory=lambda: _env_bool("DBLP_ENABLED", False)
    )
    dblp_url: str = field(
        default_factory=lambda: _env_str("DBLP_URL", DEFAULT_DBLP_URL)
    )
    dblp_timeout_s: float = field(
        default_factory=lambda: _env_float("DBLP_TIMEOUT_S", 10.0)
    )
    # DBLP demande une requête par seconde au plus : aucune reprise n'est
    # ajoutée par défaut (elle ne ferait qu'insister).
    dblp_max_retries: int = field(
        default_factory=lambda: _env_int("DBLP_MAX_RETRIES", 0)
    )
    # --- Unpaywall : le lien libre d'un DOI (4.md §4.38) ---
    # Ce n'est pas un moteur mais un **résolveur** : il remplace l'URL d'un DOI
    # (``doi.org/…``, souvent un péage) par celle de l'article en accès libre,
    # avant le scraping. L'API exige une adresse de contact : sans elle, le
    # résolveur n'est pas construit et la recherche n'en sait rien.
    unpaywall_enabled: bool = field(
        default_factory=lambda: _env_bool("UNPAYWALL_ENABLED", True)
    )
    unpaywall_email: str = field(
        default_factory=lambda: _env_str("UNPAYWALL_EMAIL")
        or _env_str("OPENALEX_MAILTO")
    )
    unpaywall_url: str = field(
        default_factory=lambda: _env_str("UNPAYWALL_URL", DEFAULT_UNPAYWALL_URL)
    )
    unpaywall_timeout_s: float = field(
        default_factory=lambda: _env_float("UNPAYWALL_TIMEOUT_S", 5.0)
    )
    unpaywall_max_retries: int = field(
        default_factory=lambda: _env_int("UNPAYWALL_MAX_RETRIES", 0)
    )
    #: Nombre de DOI résolus par recherche (un appel réseau chacun).
    unpaywall_max_dois: int = field(
        default_factory=lambda: _env_int("UNPAYWALL_MAX_DOIS", 5)
    )
    # --- Keenable : l'index Web du créneau à quota, gratuit sans clé ---
    # Il occupe le créneau des fournisseurs à quota (``paid_web_providers``),
    # après Decodo et ReefAPI : il sert le premier ensemble quand aucun des deux
    # n'a de clé, et il relaie leurs pannes. Sans clé, l'appel passe par le
    # chemin public (/v1/search/public) et ne coûte rien ; avec une clé, chaque
    # appel réussi est facturé au crédit. La fréquence est celle du réglage
    # ``quota_mode`` (§4.24), comme pour les autres fournisseurs du créneau.
    keenable_enabled: bool = field(
        default_factory=lambda: _env_bool("KEENABLE_ENABLED", True)
    )
    #: Clé facultative (https://docs.keenable.ai/auth.md). Jamais journalisée.
    keenable_api_key: str = field(
        default_factory=lambda: _env_str("KEENABLE_API_KEY") or _env_str("KEENABLE")
    )
    keenable_url: str = field(
        default_factory=lambda: _env_str("KEENABLE_URL", DEFAULT_KEENABLE_URL)
    )
    keenable_public_url: str = field(
        default_factory=lambda: _env_str(
            "KEENABLE_PUBLIC_URL", DEFAULT_KEENABLE_PUBLIC_URL
        )
    )
    #: Nom de l'application, exigé par le chemin public (``X-Keenable-Title``).
    keenable_title: str = field(
        default_factory=lambda: _env_str("KEENABLE_TITLE", "Brained Search")
    )
    #: ``pro`` ou ``realtime`` (une valeur inconnue retombe sur ``realtime``).
    keenable_mode: str = field(
        default_factory=lambda: _env_str("KEENABLE_MODE", DEFAULT_KEENABLE_MODE)
    )
    keenable_timeout_s: float = field(
        default_factory=lambda: _env_float("KEENABLE_TIMEOUT_S", 10.0)
    )
    keenable_max_retries: int = field(
        default_factory=lambda: _env_int("KEENABLE_MAX_RETRIES", 1)
    )
    # --- Stack Exchange, GitHub, HN Algolia, GDELT : quatre API gratuites ---
    # Même règle que les index bibliographiques (§4.35, §4.38) : un nom cité par
    # la liste de sources d'une catégorie (``stackoverflow``, ``github``,
    # ``hackernews``, ``gdelt``) est servi par l'API elle-même. Gratuites, elles
    # ne prennent aucun créneau : un interrupteur chacune.
    stackexchange_enabled: bool = field(
        default_factory=lambda: _env_bool("STACKEXCHANGE_ENABLED", True)
    )
    #: Site du réseau interrogé : ``stackoverflow`` par défaut (les autres —
    #: ``serverfault``, ``superuser``, ``askubuntu``… — se règlent ici).
    stackexchange_site: str = field(
        default_factory=lambda: _env_str("STACKEXCHANGE_SITE", "stackoverflow")
    )
    #: Clé facultative : elle donne un quota propre au lieu des 300 requêtes
    #: par jour et par adresse IP. Jamais journalisée.
    stackexchange_api_key: str = field(
        default_factory=lambda: _env_str("STACKEXCHANGE_API_KEY")
    )
    stackexchange_url: str = field(
        default_factory=lambda: _env_str("STACKEXCHANGE_URL", DEFAULT_STACKEXCHANGE_URL)
    )
    stackexchange_timeout_s: float = field(
        default_factory=lambda: _env_float("STACKEXCHANGE_TIMEOUT_S", 10.0)
    )
    stackexchange_max_retries: int = field(
        default_factory=lambda: _env_int("STACKEXCHANGE_MAX_RETRIES", 1)
    )
    #: Veille appliquée quand l'API signale un quota épuisé sans ``backoff`` :
    #: insister sur un quota à zéro ne rend pas la main plus vite.
    stackexchange_cooldown_s: float = field(
        default_factory=lambda: _env_float("STACKEXCHANGE_COOLDOWN_S", 900.0)
    )
    github_enabled: bool = field(
        default_factory=lambda: _env_bool("GITHUB_ENABLED", True)
    )
    #: Jeton personnel facultatif : 30 requêtes par minute au lieu de 10.
    #: Jamais journalisé.
    github_token: str = field(default_factory=lambda: _env_str("GITHUB_TOKEN"))
    github_url: str = field(
        default_factory=lambda: _env_str("GITHUB_URL", DEFAULT_GITHUB_URL)
    )
    github_timeout_s: float = field(
        default_factory=lambda: _env_float("GITHUB_TIMEOUT_S", 10.0)
    )
    github_max_retries: int = field(
        default_factory=lambda: _env_int("GITHUB_MAX_RETRIES", 1)
    )
    hackernews_enabled: bool = field(
        default_factory=lambda: _env_bool("HACKERNEWS_ENABLED", True)
    )
    hackernews_url: str = field(
        default_factory=lambda: _env_str("HACKERNEWS_URL", DEFAULT_HACKERNEWS_URL)
    )
    hackernews_timeout_s: float = field(
        default_factory=lambda: _env_float("HACKERNEWS_TIMEOUT_S", 10.0)
    )
    hackernews_max_retries: int = field(
        default_factory=lambda: _env_int("HACKERNEWS_MAX_RETRIES", 1)
    )
    gdelt_enabled: bool = field(
        default_factory=lambda: _env_bool("GDELT_ENABLED", True)
    )
    gdelt_url: str = field(
        default_factory=lambda: _env_str("GDELT_URL", DEFAULT_GDELT_URL)
    )
    gdelt_timeout_s: float = field(
        default_factory=lambda: _env_float("GDELT_TIMEOUT_S", 10.0)
    )
    gdelt_max_retries: int = field(
        default_factory=lambda: _env_int("GDELT_MAX_RETRIES", 1)
    )
    #: Espacement minimal entre deux appels GDELT (l'API demande 5 s).
    gdelt_min_interval_s: float = field(
        default_factory=lambda: _env_float("GDELT_MIN_INTERVAL_S", 5.0)
    )
    # --- Usage des fournisseurs à quota : ``light`` ou ``frequent`` ---
    # Seul réglage du quota, sans compteur (voir 4.md §4.24) :
    # - ``light``    (défaut) : le quota du compte est loin d'être atteint, donc
    #   le fournisseur à quota est sollicité sur **toutes** les recherches, tous
    #   ensembles de mots-clés compris ;
    # - ``frequent`` : le quota est une ressource à économiser, donc il n'est
    #   sollicité que sur les recherches où il apporte ce que le reste
    #   n'apporte pas (vue verticale, localisation, moteur gratuit muet ou
    #   faible). Au plus un appel à quota par recherche.
    quota_mode: str = field(default_factory=lambda: _quota_mode())
    #: Registre d'autorité des sources (``authority.py``) : ``registry``
    #: (défaut : les sources officielles reconnues par pays passent devant à
    #: qualité comparable), ``weighted`` (quatre leviers de classement les
    #: favorisent franchement, place réservée comprise) ou ``off`` (aucune
    #: pondération).
    authority_mode: str = field(default_factory=lambda: _authority_mode())
    #: Pays du registre d'autorité ; ``auto`` le déduit de la langue de la
    #: requête (``fr-CA`` → Canada), l'entrée internationale s'appliquant
    #: toujours.
    authority_country: str = field(default_factory=lambda: _authority_country())
    # --- Bright Data SERP API : le canal chinois (Baidu, §4.26) ---
    # Il ne sert que l'ensemble de mots-clés **en chinois** d'une catégorie de
    # ``BAIDU_CATEGORIES`` (voir ``serpapi_enabled`` : SerpApi est hors routage).
    # Aucun rationnement local : le fournisseur est sollicité dès qu'il a une
    # clé et une zone.
    brightdata_enabled: bool = field(
        default_factory=lambda: _env_bool("BRIGHTDATA_ENABLED", True)
    )
    brightdata_api_key: str = field(
        default_factory=lambda: _env_str("BRIGHTDATA_API_KEY")
    )
    #: Zone SERP créée dans la console Bright Data (elle ouvre le moteur
    #: Baidu ; sans elle, l'API répond ``401 Customer not found``).
    brightdata_zone: str = field(default_factory=lambda: _env_str("BRIGHTDATA_ZONE"))
    brightdata_url: str = field(
        default_factory=lambda: _env_str("BRIGHTDATA_URL", DEFAULT_BRIGHTDATA_URL)
    )
    #: Le canal rend une **page HTML Baidu** (~850 Ko) et non un JSON de
    #: résultats : 4-5 s en régime normal, davantage à froid. Un délai de 8 s
    #: (l'ancien SERP JSON) faisait perdre l'ensemble chinois sur ``ReadTimeout``.
    brightdata_timeout_s: float = field(
        default_factory=lambda: _env_float("BRIGHTDATA_TIMEOUT_S", 20.0)
    )
    brightdata_max_retries: int = field(
        default_factory=lambda: _env_int("BRIGHTDATA_MAX_RETRIES", 1)
    )
    # --- Decodo « search » : le SERP Google du créneau payant (§4.26) ---
    # Il sert le **premier** ensemble de mots-clés (ou tous, en usage ``light``) ;
    # le deuxième et les suivants partent chez LangSearch, qui n'a pas de quota.
    # Chaque appel est facturé au succès (« pay only for successful requests »),
    # sans compteur local : un cache hit n'émet rien.
    decodo_enabled: bool = field(
        default_factory=lambda: _env_bool("DECODO_ENABLED", True)
    )
    decodo_api_key: str = field(
        default_factory=lambda: _env_str("DECODO_API_KEY") or _env_str("DECODO")
    )
    decodo_url: str = field(
        default_factory=lambda: _env_str("DECODO_URL", DEFAULT_DECODO_URL)
    )
    #: Pays du SERP Google (``gl``) : **US** par défaut, remplacé à l'appel par
    #: la région de la langue du groupe (``fr-FR``) ou son pays usuel (``fr``).
    decodo_gl: str = field(
        default_factory=lambda: _env_str("DECODO_GL", DEFAULT_DECODO_GL)
    )
    #: Langue d'interface de la page Google (``locale``) : **en** par défaut,
    #: remplacée à l'appel par la langue du groupe de mots-clés.
    decodo_locale: str = field(
        default_factory=lambda: _env_str("DECODO_LOCALE", DEFAULT_DECODO_LOCALE)
    )
    #: Localisation précise (``uule``), vide par défaut : Decodo substitue
    #: ``geo`` à ``gl`` quand les deux sont envoyés, donc ``gl`` reste seul.
    decodo_uule: str = field(default_factory=lambda: _env_str("DECODO_UULE"))
    decodo_timeout_s: float = field(
        default_factory=lambda: _env_float("DECODO_TIMEOUT_S", 10.0)
    )
    decodo_max_retries: int = field(
        default_factory=lambda: _env_int("DECODO_MAX_RETRIES", 1)
    )
    # --- ReefAPI : second fournisseur à quota (SERP Bing ou Brave) ---
    # Même créneau que Bright Data : le **premier** ensemble de mots-clés. Les
    # deux ne consomment jamais leur quota sur la même requête — Bright Data
    # passe d'abord, ReefAPI prend le créneau quand Bright Data n'a ni clé ni
    # zone. Chaque appel consomme le quota du compte (1 crédit par recherche
    # Bing, 2 par Brave), sans compteur local.
    reefapi_enabled: bool = field(
        default_factory=lambda: _env_bool("REEFAPI_ENABLED", True)
    )
    reefapi_api_key: str = field(default_factory=lambda: _env_str("REEFAPI_API_KEY"))
    reefapi_url: str = field(
        default_factory=lambda: _env_str("REEFAPI_URL", DEFAULT_REEFAPI_URL)
    )
    #: Moteur ReefAPI : ``bing`` (défaut, 1 crédit) ou ``brave`` (2 crédits).
    reefapi_engine: str = field(
        default_factory=lambda: _env_str("REEFAPI_ENGINE", DEFAULT_REEFAPI_ENGINE)
    )
    reefapi_timeout_s: float = field(
        default_factory=lambda: _env_float("REEFAPI_TIMEOUT_S", 8.0)
    )
    reefapi_max_retries: int = field(
        default_factory=lambda: _env_int("REEFAPI_MAX_RETRIES", 1)
    )
    #: ``gl`` (Bing) ou ``country`` (Brave) quand la langue n'a pas de région.
    reefapi_country: str = field(default_factory=lambda: _env_str("REEFAPI_COUNTRY"))
    # --- SerpApi (moteur ``baidu``) : le canal chinois du créneau payant ---
    # Il ne sert que l'ensemble de mots-clés **en chinois** des catégories
    # ``BAIDU_CATEGORIES`` (4.md §4.25) : LangSearch et les SERP occidentaux ne
    # rendent pas la documentation chinoise, et Baidu n'indexe pas le français.
    # Chaque appel consomme un crédit du compte SerpApi, sans compteur local.
    serpapi_enabled: bool = field(
        default_factory=lambda: _env_bool("SERPAPI_ENABLED", False)
    )
    serpapi_api_key: str = field(default_factory=lambda: _env_str("SERPAPI_API_KEY"))
    serpapi_url: str = field(
        default_factory=lambda: _env_str("SERPAPI_URL", DEFAULT_SERPAPI_URL)
    )
    #: Moteur SerpApi : ``baidu`` (canal chinois). Un autre moteur est accepté
    #: (``google``, ``bing``…) mais ses paramètres ne sont pas ceux de Baidu :
    #: le réglage existe pour un essai, pas pour remplacer les SERP du créneau.
    serpapi_engine: str = field(
        default_factory=lambda: _env_str("SERPAPI_ENGINE", DEFAULT_SERPAPI_ENGINE)
    )
    serpapi_ct: str = field(
        default_factory=lambda: _env_str("SERPAPI_CT", DEFAULT_SERPAPI_CT)
    )
    #: Mesuré sur le moteur ``baidu`` (2026-12-03) : 9,5 s sur une requête
    #: jamais vue, 2,1 s sur une requête déjà en cache, et un dépassement de
    #: 12 s sur une autre — SerpApi interroge Baidu en direct, la latence est
    #: celle du moteur. 15 s laisse passer le cas courant ; le quota d'étape de
    #: ``fast_search`` (10,5 s) coupe de toute façon l'appel trop lent.
    serpapi_timeout_s: float = field(
        default_factory=lambda: _env_float("SERPAPI_TIMEOUT_S", 15.0)
    )
    serpapi_max_retries: int = field(
        default_factory=lambda: _env_int("SERPAPI_MAX_RETRIES", 1)
    )
    #: Domaines rejetés sur le canal chinois — la **même** liste sert aux
    #: opérateurs ``-site:`` de la requête et au rejet après parsing
    #: (``providers/blocklist.py``). Liste vide = aucun filtrage.
    baidu_block_domains: list[str] = field(
        default_factory=lambda: _env_list(
            "BAIDU_BLOCK_DOMAINS", list(DEFAULT_BLOCKED_DOMAINS)
        )
    )
    #: Fichiers au format **uBlacklist** qui étendent la liste ci-dessus (un
    #: motif par ligne : ``site:csdn.net``, ``*.csdn.net``, ``*://*.csdn.net/*``).
    ublacklist_files: list[str] = field(
        default_factory=lambda: _env_list("UBLACKLIST_FILES")
    )
    jina_reader_base: str = field(
        default_factory=lambda: _env_str("JINA_READER_BASE", "https://r.jina.ai/")
    )
    jina_api_key: str = field(default_factory=lambda: _env_str("JINA_API_KEY"))
    # repli Jina Reader : envoie les URL à un tiers, d'où un interrupteur
    use_jina_fallback: bool = field(
        default_factory=lambda: _env_bool("JINA_FALLBACK", True)
    )
    llm1: Optional[LLMCallable] = None
    llm2: Optional[LLMCallable] = None
    # budget par défaut des appels LLM ; l'orchestrateur le réduit au temps
    # restant de la deadline globale
    llm1_timeout_s: float = field(
        default_factory=lambda: _env_float("LLM1_TIMEOUT_S", 60.0)
    )
    llm2_timeout_s: float = field(
        default_factory=lambda: _env_float("LLM2_TIMEOUT_S", 15.0)
    )
    # Taille du modèle de présélection (``little``, ``medium``), celle que
    # l'onglet choisit sous « LLM2 » : elle fixe le vivier de candidats envoyé
    # à sel_LLM (``llm2.candidate_factor``) et relève de moitié les plafonds
    # par fournisseur du plan ``general`` (``categories.general_specs``). Un
    # serveur MCP n'a pas de formulaire : cette valeur est son défaut.
    llm2_size: str = field(default_factory=lambda: _env_str("LLM2_SIZE", "little"))
    # Réglages d'appel de sel_LLM, choisis dans l'onglet par un **preset**
    # (``saves/sel_LLM/presets.json``) : instructions ajoutées devant le prompt
    # de présélection, niveau de raisonnement demandé au fournisseur, plafond
    # de tokens d'entrée (prompt ramené à cette taille) et de sortie. Les
    # surfaces sans formulaire prennent le preset **par défaut** de ce fichier :
    # le pont ktem l'injecte (``brained_search_bridge.sel_llm_preset_settings``),
    # donc GUI, MCP hébergé et agents du chat partagent un seul réglage. Restent
    # les variables d'environnement, pour le seul serveur **autonome**
    # (``python -m brained_search.mcp_server``), qui ne lit pas un fichier de
    # ktem : vides et sans plafond par défaut, soit le comportement d'avant les
    # presets.
    llm2_system_prompt: str = field(
        default_factory=lambda: _env_str("LLM2_SYSTEM_PROMPT", "")
    )
    llm2_reasoning: str = field(default_factory=lambda: _env_str("LLM2_REASONING", ""))
    llm2_max_input_tokens: int = field(
        default_factory=lambda: _env_int("LLM2_MAX_INPUT_TOKENS", 0)
    )
    llm2_max_output_tokens: int = field(
        default_factory=lambda: _env_int("LLM2_MAX_OUTPUT_TOKENS", 0)
    )
    # Température de l'appel de **présélection** seulement (le plan de recherche
    # et les variantes de requêtes ne la reçoivent pas, voir
    # ``llm2.SelLLMSettings``) : ``None`` n'envoie rien, ``0.0`` demande une
    # réponse déterministe. Le preset du fichier la porte
    # (``sel_llm_preset_settings``) ; la variable d'environnement ne sert qu'au
    # serveur MCP autonome.
    llm2_temperature: Optional[float] = field(
        default_factory=lambda: _env_optional_float("LLM2_TEMPERATURE")
    )
    # plafond d'une tentative d'une cascade sum_LLM/sel_LLM, et pas d'allongement de
    # l'enveloppe par repli (voir ``cascade.LLMCascade`` et
    # ``orchestrator._llm_budget``). Un modèle isolé n'utilise que ce plafond :
    # relevez-le si votre synthèse dépasse 15 s sur le premier modèle.
    llm_attempt_timeout_s: float = field(
        default_factory=lambda: _env_float(
            "LLM_ATTEMPT_TIMEOUT_S", DEFAULT_LLM_ATTEMPT_TIMEOUT_S
        )
    )
    # Budget du **plan de recherche** de l'interface (un appel sel_LLM hors
    # pipeline, voir planner). Distinct de ``llm2_timeout_s``, qui borne la
    # présélection d'URL et les variantes *pendant* la recherche : un petit
    # modèle met souvent plus de 15 s à rendre un plan complet, et ce budget
    # n'entame pas la deadline de la recherche (elle démarre après le plan).
    plan_timeout_s: float = field(
        default_factory=lambda: _env_float("PLAN_TIMEOUT_S", 45.0)
    )
    verifier_timeout_s: float = field(
        default_factory=lambda: _env_float("VERIFIER_TIMEOUT_S", 20.0)
    )
    # resolveur par requête : (nom demandé ou None, rôle "llm1"|"llm2",
    # replis demandés, réglages d'appel de sel_LLM ou None) -> callable
    # prompt->str (ou None). Permet de choisir le LLM, ses replis et les
    # réglages du preset sel_LLM dans la GUI sans reconstruire l'orchestrateur.
    llm_resolver: Optional[Callable[..., Optional[LLMCallable]]] = None
    # juge sémantique des affirmations : prompt -> réponse brute, interprétée
    # par ``citations.parse_verifier_verdict``. sel_LLM convient (petit modèle).
    # Le prompt est construit par l'orchestrateur (``build_verifier_prompt``) :
    # le juge n'a donc qu'une entrée, comme les autres LLM de la cascade.
    claim_verifier: Optional[LLMCallable] = None
    search_provider: Any = None  # SearchProvider, construit si None
    rag_backend: Any = None  # RAGBackend
    reranker: Optional[Callable[[str, list], list]] = None
    # choix du reranker depuis la requête : nom (ou None) -> callable
    reranker_resolver: Optional[
        Callable[[Optional[str]], Optional[Callable[[str, list], list]]]
    ] = None
    user_agent: str = field(
        default_factory=lambda: _env_str(
            "USER_AGENT", "brained-search/0.1 (+kotaemon unified research)"
        )
    )
    page_timeout_s: float = field(
        default_factory=lambda: _env_float("PAGE_TIMEOUT_S", 10.0)
    )
    max_page_bytes: int = field(
        default_factory=lambda: _env_int("MAX_PAGE_BYTES", 2_000_000)
    )
    passage_chars: int = field(default_factory=lambda: _env_int("PASSAGE_CHARS", 1200))
    # Huit pages lues en parallèle (sept jusqu'à la 43ᵉ passe) : le profil
    # ``fast`` lit ``max_urls`` pages de front plus la vague de réserve, et le
    # délai d'étape est la ressource rare — une page de plus en vol coûte une
    # requête HTTP, pas un tour de boucle.
    scrape_concurrency: int = field(
        default_factory=lambda: _env_int("SCRAPE_CONCURRENCY", 8)
    )
    # Plafond d'URL **retenues** par domaine, pour qu'un site ne monopolise pas
    # la lecture. Il se compte par document sur les hôtes qui hébergent des
    # documents distincts (``github.com/<propriétaire>``, ``arxiv.org``) — voir
    # ``llm2.quota_group`` : sans cela, deux URL d'un même dépôt écartaient tout
    # le reste de la liste.
    max_urls_per_domain: int = field(
        default_factory=lambda: _env_int("MAX_URLS_PER_DOMAIN", 2)
    )
    max_passages_per_url: int = field(
        default_factory=lambda: _env_int("MAX_PASSAGES_PER_URL", 7)
    )
    max_passages_per_domain: int = field(
        default_factory=lambda: _env_int("MAX_PASSAGES_PER_DOMAIN", 10)
    )
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    # Cache des résultats (voir cache.TTLCache). URL vide = cache mémoire du
    # processus ; sinon Valkey/Redis, ex. redis://valkey:6379/1.
    cache_url: str = field(default_factory=lambda: _env_str("CACHE_URL", ""))
    search_cache_ttl_s: int = field(
        default_factory=lambda: _env_int("SEARCH_CACHE_TTL_S", 86400)
    )
    page_cache_ttl_s: int = field(
        default_factory=lambda: _env_int("PAGE_CACHE_TTL_S", 3600)
    )
    robots_cache_ttl_s: int = field(
        default_factory=lambda: _env_int("ROBOTS_CACHE_TTL_S", 21600)
    )
    # --- Journal des recherches (observabilité pour l'agent d'optimisation) ---
    # Une ligne compacte par recherche (compteurs, durées, statuts, empreinte de
    # configuration) écrite dans ce fichier JSONL borné. Vide = aucun journal :
    # le serveur MCP autonome reste muet tant que l'appelant ne l'active pas.
    # Le contenu des pages, les briefs et les réponses n'y entrent jamais.
    trace_journal_path: str = field(
        default_factory=lambda: _env_str("TRACE_JOURNAL_PATH", "")
    )
    trace_journal_max_records: int = field(
        default_factory=lambda: _env_int(
            "TRACE_JOURNAL_MAX_RECORDS", trace_journal.DEFAULT_MAX_RECORDS
        )
    )
    #: Empreinte non secrète de la configuration effective (calculée par
    #: l'application). Un run comparé à un autre doit porter la même empreinte.
    config_fingerprint: str = field(default_factory=lambda: "")
    # --- Mémoire de recherche & mémoire personnelle (Mémoire/12.md) ---
    #: Mémoire **de recherche** : garder ce que le pipeline a déjà payé
    #: (sélection, scraping, synthèse) pour ne pas le repayer. Cœur de la
    #: valeur ajoutée : active par défaut, et son rappel est interne — une
    #: chatbox qui n'appelle que ``brained_search`` en bénéficie sans rien
    #: savoir (étape 4).
    web_memory_enabled: bool = field(
        default_factory=lambda: _env_bool("WEB_MEMORY_ENABLED", True)
    )
    #: Mémoire **personnelle** (faits explicites « retiens que… ») : inactive
    #: par défaut — un client MCP externe pourrait appeler ``memory_save_fact``
    #: sans demande de l'utilisateur ; l'option est le consent gate, et la
    #: base ``personal_memory.db`` n'est même pas ouverte quand elle vaut
    #: false (12.md, correction 5).
    personal_memory_enabled: bool = field(
        default_factory=lambda: _env_bool("PERSONAL_MEMORY_ENABLED", False)
    )
    #: Dossier racine des deux bases (un sous-dossier par utilisateur).
    #: Vide = mémoire désactivée : aucun fichier n'est créé à l'aveugle.
    #: L'app ktem le fixe à ``ktem_app_data/memory`` ; un serveur autonome
    #: le règle par ``BRAINED_MEMORY_DIR``.
    memory_dir: str = field(default_factory=lambda: _env_str("MEMORY_DIR", ""))
    #: Utilisateur du magasin (l'app ktem injecte l'utilisateur connecté ;
    #: un serveur autonome laisse ``default``).
    memory_user_id: str = field(default_factory=lambda: _env_str("MEMORY_USER", "default"))
    #: Embedder de la mémoire : ``list[str] -> list[list[float]]``, **le même
    #: modèle que celui de l'utilisateur** (celui du RAG), jamais un second —
    #: sinon les scores ne sont pas comparables et le coût double (Synthèse
    #: §4, décision finale). ``None`` = recherche 100 % lexicale (FTS5).
    memory_embedder: Optional[Callable[[list[str]], list[list[float]]]] = None
    #: Nom informatif de l'embedder, figé dans la table ``meta`` de la base.
    memory_embed_model: str = field(
        default_factory=lambda: _env_str("MEMORY_EMBED_MODEL", "")
    )
    #: Plafond disque par magasin (~1 Go) : au-delà, éviction des fenêtres
    #: expirées puis des entrées les moins utilisées.
    memory_max_db_bytes: int = field(
        default_factory=lambda: _env_int("MEMORY_MAX_DB_BYTES", 1_000_000_000)
    )
    #: File d'écriture : 256 entrées, drop si pleine — une recherche ne doit
    #: jamais attendre sa mémoire (étape 3).
    memory_queue_size: int = field(
        default_factory=lambda: _env_int("MEMORY_QUEUE_SIZE", 256)
    )
    #: Rappel : nombre de souvenirs injectés par recherche et budget (ms) —
    #: fail-open : un rappel en échec ou trop lent ne doit jamais casser une
    #: recherche.
    memory_recall_k: int = field(default_factory=lambda: _env_int("MEMORY_RECALL_K", 5))
    memory_recall_budget_ms: int = field(
        default_factory=lambda: _env_int("MEMORY_RECALL_BUDGET_MS", 200)
    )
    #: Seuil de similarité cosinus pour un souvenir **purement** vectoriel :
    #: sous ce seuil, il n'est pas rappelé (un cosinus 0,14 remontait hors
    #: sujet). Une correspondance lexicale (FTS) suffit à l'admettre.
    memory_min_similarity: float = field(
        default_factory=lambda: _env_float("MEMORY_MIN_SIMILARITY", 0.30)
    )
    #: Le brief est tronqué à cette longueur pour le rappel : c'est une clé de
    #: recherche, pas un contexte.
    memory_recall_brief_chars: int = field(
        default_factory=lambda: _env_int("MEMORY_RECALL_BRIEF_CHARS", 600)
    )
    #: Chemin brut (``fast_search``) : top-N passages retenus écrits en
    #: mémoire, `cited_count = 0` — sans cela, un utilisateur qui n'utilise
    #: que ``fast_search`` ne remplit jamais sa mémoire (12.md, correction 2).
    memory_raw_top_n: int = field(default_factory=lambda: _env_int("MEMORY_RAW_TOP_N", 5))
    #: Poids de la branche mémoire dans la fusion : délibérément inférieur à
    #: une source fraîche — la mémoire ne peut ni être noyée ni dominer.
    memory_fusion_weight: float = field(
        default_factory=lambda: _env_float("MEMORY_FUSION_WEIGHT", 0.7)
    )
    #: Impasses de scraping : une URL n'est plus candidate après ce nombre
    #: d'échecs **répétés** dans la fenêtre (un seul échec reste une panne
    #: passagère).
    memory_url_fail_skip_count: int = field(
        default_factory=lambda: _env_int("MEMORY_URL_FAIL_SKIP_COUNT", 2)
    )
    memory_url_fail_window_s: float = field(
        default_factory=lambda: _env_float("MEMORY_URL_FAIL_WINDOW_S", 7 * 86400)
    )
    #: Purge physique des fenêtres expirées : au plus une passe par jour et
    #: par magasin, dans le worker (jamais dans le chemin d'une recherche).
    memory_purge_interval_s: float = field(
        default_factory=lambda: _env_float("MEMORY_PURGE_INTERVAL_S", 86400)
    )
    extra: dict = field(default_factory=dict)

    def profile_settings(self, profile: str) -> dict:
        """Réglages du profil, accepté en clé courte ou en nom d'outil MCP."""
        return dict(PROFILES.get(resolve_profile(profile), PROFILES["balanced"]))
