"""Orchestrateur de recherche unifiée (RAG + Web), asynchrone.

Un seul orchestrateur, appelé :
- par l'interface Gradio (dans un thread, via ``research_sync``) ;
- par le serveur MCP ``brained_search``.

Déroulement : branches RAG et Web en parallèle → fusion RRF → reranking
commun → plafond de passages/tokens → sum_LLM (JSON structuré) → vérification
des citations → sortie structurée avec erreurs partielles et trace.

Les réglages viennent de :class:`SearchOptions` (curseurs de l'interface,
appels MCP) ; le **profil** fournit les valeurs par défaut des options laissées
à ``None``, et **impose** celles qu'il verrouille (``config.PROFILES``,
clé ``locks``) : c'est ainsi que l'interface et le chat se comportent comme les
trois outils de recherche (``fast_search`` sans synthèse sum_LLM, second passage
du profil ``long``, aucune variante de requête hors ``long``).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import html
import logging
import os
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from . import usage
from .authority import (
    FUSION_BOOST,
    RERANK_BOOST,
    TOP_N,
    authority_tier,
    normalize_authority_country,
    normalize_authority_mode,
)
from .cascade import attempts_of
from .categories import (
    ANYSEARCH_PROVIDER,
    API_ENGINES,
    ARXIV_PROVIDER,
    CROSSREF_PROVIDER,
    DBLP_PROVIDER,
    GDELT_PROVIDER,
    GENERAL_LAST,
    GITHUB_CODE_PROVIDER,
    GITHUB_PROVIDER,
    HACKERNEWS_PROVIDER,
    HAL_PROVIDER,
    LANGSEARCH_COUNT,
    OPENALEX_PROVIDER,
    SEMANTIC_SCHOLAR_PROVIDER,
    STACKEXCHANGE_PROVIDER,
    CategorySourceRegistry,
    WebQuery,
    anysearch_params,
    anysearch_tag,
    anysearch_tag_for_searxng,
    apis_requested,
    general_searxng_spec,
    general_specs,
    is_baidu_group,
    is_chinese_group,
    is_chinese_language,
    relay_engine,
    searxng_relay_name,
    slot_count,
    without_api_engines,
)
from .citations import (
    build_verifier_prompt,
    parse_verifier_verdict,
    supported_segments,
    verify_claim,
)
from .config import (
    BrainedSearchConfig,
    LLMCallable,
    _env_float,
    normalize_quota_mode,
    resolve_profile,
)
from .fusion import (
    bm25_scores,
    cap_passages,
    cap_per_source,
    dedupe_by_text,
    dedupe_near_duplicates,
    freshness_factor,
    is_before_time_range,
    most_restrictive_time_range,
    parse_date,
    rrf,
    rrf_by_family,
    split_by_time_range,
)
from .llm1 import (
    SECOND_PASS_SETS_FREQUENT,
    SECOND_PASS_SETS_LIGHT,
    FollowUpPlan,
    followup_plan,
    synthesize,
    to_claims,
)
from .llm2 import (
    SelLLMSettings,
    _url_keys,
    call_llm,
    expand_queries,
    guess_page_type,
    queries_for_gaps,
    rule_based_select,
    select_urls,
    size_factor,
)
from .memory_writer import SearchMemory
from .models import (
    Claim,
    Contradiction,
    PartialError,
    Passage,
    SearchOptions,
    SearchRequest,
    SearchResult,
    Trace,
)

# Constantes de ``plugin_runtime`` réexportées pour les tests : le noqa doit
# rester sur chaque ligne, sinon isort découpe le bloc et autoflake supprime
# les noms.
from .plugin_runtime import MAX_ERROR_CHARS_PLUGIN  # noqa: F401 - réexport (tests)
from .plugin_runtime import PLUGIN_DEFAULT_TIMEOUT_S  # noqa: F401 - réexport (tests)
from .plugin_runtime import PLUGIN_HIT_WEIGHT  # noqa: F401 - réexport (tests)
from .plugin_runtime import PLUGIN_LOAD_TIMEOUT_S  # noqa: F401 - réexport (tests)
from .plugin_runtime import PLUGIN_MAX_DATA_CHARS  # noqa: F401 - réexport (tests)
from .plugin_runtime import PLUGIN_MAX_TIMEOUT_S  # noqa: F401 - réexport (tests)
from .plugin_runtime import PLUGIN_SCRAPE_QUOTA  # noqa: F401 - réexport (tests)
from .plugin_runtime import PLUGIN_SOURCE_PREFIX  # noqa: F401 - réexport (tests)
from .plugin_runtime import PLUGINS_UNSET as _PLUGINS_UNSET
from .plugin_runtime import PluginBatch as _PluginBatch
from .plugin_runtime import PluginRuntime
from .plugin_runtime import plugin_error_text as _plugin_error_text
from .providers.anysearch import AnySearchProvider
from .providers.arxiv import ArxivProvider
from .providers.base import (
    SearchHit,
    SearchProvider,
    freshness_cache_ttl,
    normalize_url,
)
from .providers.blocklist import DomainBlocklist
from .providers.brightdata import BrightDataProvider
from .providers.crossref import CrossrefProvider
from .providers.dblp import DblpProvider
from .providers.decodo import DecodoProvider
from .providers.gdelt import GdeltProvider
from .providers.github import GitHubCodeProvider, GitHubProvider
from .providers.hackernews import HackerNewsProvider
from .providers.hal import HalProvider
from .providers.keenable import KeenableProvider
from .providers.langsearch import LangSearchProvider
from .providers.openalex import OpenAlexProvider
from .providers.parallel import ParallelProvider
from .providers.reefapi import ReefApiProvider
from .providers.searxng import SearXNGProvider
from .providers.semanticscholar import SemanticScholarProvider
from .providers.serpapi import SerpApiBaiduProvider
from .providers.stackexchange import StackExchangeProvider
from .providers.unpaywall import UnpaywallResolver, doi_of, retarget
from .rag import RAGHit, build_rag_queries
from .routing import serves_language
from .scrape import scrape_urls
from .search_plugins import SearchPlugin
from .trace_journal import DEFAULT_MAX_RECORDS as JOURNAL_DEFAULT_MAX_RECORDS
from .trace_journal import TraceJournal, build_record

logger = logging.getLogger(__name__)

#: En deçà de ce nombre d'URL uniques rendues par SearXNG, la recherche est
#: « faible » : en mode ``frequent``, le fournisseur à quota prend le relais
#: (4.md §4.24). Cinq URL est un seuil de départ, à ajuster sur les mesures.
QUOTA_WEAK_SEARXNG_URLS = 5

#: Fournisseurs Web facturés au crédit, interchangeables sur le même créneau :
#: le SERP Google du **premier** ensemble de mots-clés (un seul appel payant par
#: ensemble). ``paid_web_provider`` choisit lequel, dans cet ordre : **Decodo**
#: (Google américain, en anglais), **ReefAPI** en relais sur panne (§4.26), puis
#: **Keenable** — l'index Web sémantique qui fonctionne **sans clé** (gratuit et
#: limité par adresse IP) et sert donc le créneau d'une installation qui n'a
#: configuré ni Decodo ni ReefAPI (§4.39).
PAID_PROVIDER_NAMES = ("decodo", "reefapi", "keenable")

#: Délai (secondes) avant qu'un second relais payant ne parte **en parallèle**
#: du premier (requête « hedged », :meth:`Orchestrator._relay_paid_call`) : un
#: relais lent ne fait plus attendre toute la chaîne. ``0`` rend la chaîne
#: strictement sérielle (relais suivant seulement après un échec). Lu à
#: l'import depuis ``BRAINED_PAID_HEDGE_DELAY_S``.
PAID_HEDGE_DELAY_S = _env_float("PAID_HEDGE_DELAY_S", 1.5)

#: Fournisseur du **canal chinois** (Bright Data, moteur Baidu) : quatrième
#: fournisseur payant, mais il ne prend pas le même créneau que les autres — il
#: sert spécifiquement l'ensemble de mots-clés **en chinois** d'une catégorie de
#: :data:`BAIDU_CATEGORIES` (4.md §4.25, §4.26). Un ensemble servi par Baidu
#: n'appelle donc ni Decodo ni ReefAPI, et réciproquement : un seul appel payant
#: par ensemble. SerpApi a occupé ce rôle jusqu'au §4.26 ; il est conservé hors
#: routage (``serpapi_provider`` reste disponible, rien ne l'appelle).
BAIDU_PROVIDER = "brightdata"
#: Nom du fournisseur **Parallel** (MCP public ``web_search``) : sans clé, sans
#: inscription et sans quota, il sert **tous** les ensembles de mots-clés comme
#: AnySearch, mais sans tag ni créneau — la trace et ``partial_errors`` le
#: nomment ainsi.
PARALLEL_PROVIDER = "parallel"

# Pool dédié aux étapes bloquantes : distinct de l'executor par défaut, que
# ``asyncio.run`` attend à son arrêt (une synthèse abandonnée ne doit pas
# retenir l'appelant). Les threads restent bornés par le pool.
_SYNC_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=int(
        os.getenv("BRAINED_SYNC_WORKERS") or os.getenv("BRAINDED_SYNC_WORKERS") or "4"
    ),
    thread_name_prefix="brained-sync",
)

# Nombre de recherches dont les passages restent consultables (get_source,
# MCP) : un dictionnaire par recherche, et non un seul « dernier résultat »
# partagé entre utilisateurs.
MAX_TRACKED_SEARCHES = 32

# Poids RRF : les requêtes demandées comptent plus que les variantes générées
# par sel_LLM (une URL trouvée par plusieurs requêtes cumule les contributions).
VARIANT_WEIGHT = 0.7

# Un passage commercial cède la place à une source informative.
# Mesuré : le comparateur 32.2 × 0.8 = 25.8 passe derrière l'officiel
# 20.9 × 1.3 = 27.2 (voir RERANK_BOOST dans authority.py).
COMMERCIAL_PENALTY = 0.8

#: Expressions (minuscules) signalant une page d'affiliation : au moins deux
#: distinctes dans le titre et les 3000 premiers caractères du texte rendent
#: la page commerciale même si son hôte est inconnu.
AFFILIATE_PHRASES = (
    "liens affiliés",
    "lien affilié",
    "partenaire amazon",
    "programme de partenariat",
    "commission sur les achats",
    "sans frais supplémentaires",
    "affiliate links",
    "as an amazon associate",
)

# URL de réserve : la présélection vise ``max_urls + RESERVE_URLS``. Les pages
# qui échouent (HTTP, délai, robots) sont remplacées par les suivantes de la
# sélection, au lieu de rendre 4 pages à sum_LLM quand 8 étaient demandées.
RESERVE_URLS = 3

#: Budget minimal (secondes) pour lancer encore une page de **réserve** : en
#: dessous, la page suivante n'a pas le temps d'être lue et ne ferait que
#: consommer la fin de l'étape (4.md §8.2).
RESERVE_MIN_BUDGET_S = 1.0

# URL aspirées **avant** que la présélection sel_LLM ne réponde : le classement par
# règles est disponible immédiatement, donc son scraping peut courir pendant
# l'appel sel_LLM au lieu de l'attendre (4.md §4.29). Quatre pages : c'est la
# moitié des huit pages lues par ``fast``, donc de quoi couvrir l'attente d'un
# appel court sans immobiliser la vague principale. Le repli par règles rend
# **ces** pages-là en tête (même classement, même ordre), elles sont donc
# réutilisées telles quelles ; les passages ne sont gardés que si la sélection
# finale retient leur URL, donc le pari ne peut pas dégrader la sélection.
SPECULATIVE_URLS = 4

#: Part du quota de l'étape que le scraping spéculatif peut consommer, et
#: plancher de son budget. Le pari court **pendant** sel_LLM : quand la
#: présélection dépasse son plafond et retombe sur les règles, attendre la fin
#: du pari laissait la vague principale avec le plancher de 1 s pour toutes les
#: pages (mesuré : huit pages à 1 s). Fraction + attente bornée par le temps
#: qui lui restait, donc la vague principale garde la majorité du quota.
SPECULATIVE_SHARE = 0.4
SPECULATIVE_MIN_BUDGET_S = 1.5

#: Marge gardée entre la fin de la lecture et l'échéance globale, sur le chemin
#: brut (``research_raw``, ``fast_search``). Une vague qui rend ses pages après
#: l'échéance ne rend rien : la branche Web est encore en vol, ``_retrieve``
#: l'annule et la réponse ne garde **aucun** des passages déjà lus (une seule
#: entrée « étape interrompue à l'échéance »). Perdre une seconde de lecture
#: coûte au plus une page lente ; la perdre coûtait toute la recherche.
SCRAPE_RETURN_MARGIN_S = 1.0

# Poids d'un hit récupéré sur une recherche coupée par le quota de l'étape
# (option A, §4.16). Il reste utilisable, mais perd face aux hits d'une
# recherche menée à son terme : une liste incomplète ne doit pas écraser une
# liste complète dans la fusion RRF.
PARTIAL_HIT_WEIGHT = 0.3


class PartialSearchTimeout(TimeoutError):
    """Recherche coupée au quota de l'étape, avec les hits déjà reçus.

    ``TimeoutError`` reste la classe levée (les appelants existants la
    reconnaissent) ; le tampon partiel voyage avec, sous ``hits``.
    """

    def __init__(self, message: str, hits: Optional[list] = None):
        super().__init__(message)
        self.hits: list = list(hits or [])


# Un dépassement de délai se reconnaît à sa classe : sur Python 3.10
# ``asyncio.TimeoutError`` n'est **pas** le ``TimeoutError`` intégré, et son
# texte est vide (d'où le message explicite de ``_synthesize``).
_TIMEOUT_ERRORS = (asyncio.TimeoutError, TimeoutError, concurrent.futures.TimeoutError)


@dataclass(frozen=True)
class EffectiveSettings:
    """Réglages effectifs : options explicites, sinon valeurs du profil."""

    max_urls: int
    max_passages: int
    max_tokens: int
    deadline_s: float
    results_per_query: int
    query_variants: int
    rag_top_k: int
    second_pass: bool
    page_timeout_s: float
    max_page_bytes: int
    passage_chars: int
    use_jina_fallback: bool
    jina_api_key: str
    max_urls_per_domain: int
    max_passages_per_url: int
    max_passages_per_domain: int
    use_llm2: bool
    use_cache: bool
    llm1_timeout_s: float
    llm2_timeout_s: float
    reranker_name: Optional[str]
    #: Pages de **réserve** sélectionnées en plus des ``max_urls`` lues
    #: (``PROFILES[...]["reserve_urls"]``) : chacune remplace une page refusée
    #: (403, délai, page vide, habillage du site) tant que le budget de l'étape
    #: de lecture le permet (4.md §8.2).
    reserve_urls: int = RESERVE_URLS
    #: Plafond par étape, en secondes (``PROFILES[...]["stage_caps"]``) : la
    #: somme des étapes d'un profil tient dans sa deadline, sinon la première
    #: étape lente consommait tout le budget et les suivantes ne recevaient plus
    #: rien (résultat vide à l'échéance).
    stage_caps: dict[str, float] = field(default_factory=dict)


def _pick(value, profile: dict, key: str, default):
    """Valeur explicite, sinon profil, sinon défaut."""
    if value is not None:
        return value
    return profile.get(key, default)


def effective_settings(
    request: SearchRequest, profile: dict, config: BrainedSearchConfig
) -> EffectiveSettings:
    """Fusionne options explicites et valeurs par défaut du profil.

    Aucune borne n'est appliquée ici : une limite demandée (curseur) l'emporte
    même si elle dépasse la valeur du profil — c'était le bug « les curseurs ne
    peuvent que baisser les limites ». Les options que ``PROFILES[...]["locks"]``
    déclare verrouillées le sont par l'interface (contrôle désactivé), pas ici :
    un appelant MCP garde la main sur un paramètre qu'il expose.
    """
    opts = request.options
    deadline = float(_pick(opts.deadline_s, profile, "deadline_s", 67.5))
    return EffectiveSettings(
        max_urls=int(_pick(opts.max_urls, profile, "max_urls", 8)),
        max_passages=int(_pick(opts.max_passages, profile, "max_passages", 40)),
        max_tokens=int(_pick(opts.max_tokens, profile, "max_tokens", 60_000)),
        deadline_s=deadline,
        results_per_query=int(
            _pick(opts.results_per_query, profile, "results_per_query", 20)
        ),
        query_variants=int(_pick(opts.query_variants, profile, "query_variants", 0)),
        rag_top_k=int(_pick(opts.rag_top_k, profile, "rag_top_k", 15)),
        second_pass=bool(_pick(opts.second_pass, profile, "second_pass", False)),
        page_timeout_s=float(
            opts.page_timeout_s
            if opts.page_timeout_s is not None
            else config.page_timeout_s
        ),
        max_page_bytes=int(
            opts.max_page_bytes
            if opts.max_page_bytes is not None
            else config.max_page_bytes
        ),
        passage_chars=int(
            opts.passage_chars
            if opts.passage_chars is not None
            else config.passage_chars
        ),
        use_jina_fallback=bool(
            opts.use_jina_fallback
            if opts.use_jina_fallback is not None
            else config.use_jina_fallback
        ),
        jina_api_key=(
            opts.jina_api_key if opts.jina_api_key is not None else config.jina_api_key
        ),
        max_urls_per_domain=int(
            opts.max_urls_per_domain
            if opts.max_urls_per_domain is not None
            else config.max_urls_per_domain
        ),
        max_passages_per_url=int(
            _pick(
                opts.max_passages_per_url,
                profile,
                "max_passages_per_url",
                config.max_passages_per_url,
            )
        ),
        max_passages_per_domain=int(
            _pick(
                opts.max_passages_per_domain,
                profile,
                "max_per_domain",
                config.max_passages_per_domain,
            )
        ),
        use_llm2=bool(opts.use_llm2),
        use_cache=bool(opts.use_cache),
        llm1_timeout_s=float(
            opts.llm1_timeout_s
            if opts.llm1_timeout_s is not None
            else config.llm1_timeout_s
        ),
        llm2_timeout_s=float(
            opts.llm2_timeout_s
            if opts.llm2_timeout_s is not None
            else config.llm2_timeout_s
        ),
        reranker_name=opts.reranker_name,
        reserve_urls=int(_pick(None, profile, "reserve_urls", RESERVE_URLS)),
        # plafonds d'étape : secondes déclarées par le profil (``fast``, calibré
        # sous la coupure des clients à 30 s), puis parts de la deadline
        # (``stage_share`` de ``balanced``/``deep``) — proportionnelles, elles
        # réservent le temps de la synthèse même quand l'appelant change la
        # deadline.
        stage_caps={
            **{
                str(stage): float(cap)
                for stage, cap in (profile.get("stage_caps") or {}).items()
            },
            **{
                str(stage): round(float(share) * deadline, 2)
                for stage, share in (profile.get("stage_share") or {}).items()
            },
        },
    )


def _format_raw_answer(
    brief: str,
    passages: list[Passage],
    errors: Optional[list["PartialError"]] = None,
) -> str:
    """Réponse textuelle d'une recherche brute, construite **sans LLM**.

    Utilisée par :meth:`UnifiedSearchOrchestrator.research_raw` : la réponse
    est la liste des résultats retenus (id, titre, source, extrait), pas une
    synthèse. Quand rien n'est retenu, les erreurs partielles disent **pourquoi**
    : sans elles, un appelant (chatbox, agent, MCP) ne pouvait pas distinguer
    un web muet, une sélection vide et un budget de lecture épuisé.
    """
    if not passages:
        lines = [f"No passages retained for: {brief}"]
        reasons = [e for e in (errors or []) if getattr(e, "error", "")]
        if reasons:
            lines += ["", "Why nothing was retained:", ""]
            for error in reasons[:5]:
                target = f" {error.target}:" if getattr(error, "target", "") else ""
                lines.append(f"- [{error.stage}]{target} {error.error}")
            if len(reasons) > 5:
                lines.append(f"- (+{len(reasons) - 5} other partial error(s))")
        return "\n".join(lines)
    lines = [f"Raw results (without synthesis) for: {brief}", ""]
    for p in passages:
        title = p.title or p.source
        where = f" — {p.url}" if p.url and p.url != p.source else ""
        if p.page_label:
            where += f" (p. {p.page_label})"
        lines.append(f"[{p.id}] {title}{where}")
        excerpt = (p.quote or p.text)[:300]
        lines.append(f"    {excerpt}")
    return "\n".join(lines)


#: Marge de candidats au-delà des URL à lire : la présélection classe
#: ``max_urls + reserve_urls`` URL, on veut donc de quoi choisir sans attendre
#: un fournisseur qui n'ajoute qu'une queue de liste (4.md §4.47). La marge est
#: large **exprès** : 16 résultats arrêtaient la vague avant le fournisseur à
#: quota, qui est justement celui qu'on veut voir répondre (Decodo passe après
#: SearXNG). Avec 12 de marge, `fast` attend 22 candidats pour huit pages lues,
#: donc tous les fournisseurs ouverts sauf un traînard isolé.
ENOUGH_CANDIDATE_SLACK = 12


def _enough_hits(settings: "EffectiveSettings", category: str = "general") -> int:
    """Nombre de résultats au-delà duquel la vague n'attend plus les traînards."""
    enough = max(1, int(settings.max_urls) + int(settings.reserve_urls)) + (
        ENOUGH_CANDIDATE_SLACK
    )
    return enough


def _with_search_budget(provider, kwargs: dict, budget_s: Optional[float]) -> dict:
    """Ajoute ``budget_s`` au fournisseur qui déclare ``accepts_budget = True``."""
    if budget_s is None or getattr(provider, "accepts_budget", False) is not True:
        return kwargs
    return {**kwargs, "budget_s": float(budget_s)}


def _selection_route(asked_llm: bool, used_fallback: bool) -> str:
    """Route de la présélection, telle qu'elle part dans la trace.

    Trois cas, et non deux : ``rules`` (aucun modèle interrogé — pas de clé, ou
    ``use_llm2`` faux), ``llm`` (le modèle a rempli le quota) et ``llm+rules``
    (réponse partielle complétée par les règles). Une trace qui ne dit que
    « repli » laisse croire que le modèle n'a pas été appelé, alors qu'il a
    souvent répondu à moitié — c'est la distinction qui manquait.
    """
    if not asked_llm:
        return "rules"
    return "llm+rules" if used_fallback else "llm"


def _render_verified_answer(claims: list[Claim], verified_ids: set[str]) -> str:
    """Réponse du mode strict : rendue à partir des seules affirmations vérifiées.

    Le texte de sum_LLM ne peut pas être filtré phrase par phrase (rien ne dit à
    quelle affirmation appartient une phrase) : il est donc remplacé par la
    liste des affirmations confirmées. Les références ne citent que les
    passages rattachés à des affirmations confirmées.
    """
    if not claims:
        return (
            "No claim could be verified in the cited passages; see missing "
            "information."
        )
    lines: list[str] = []
    for claim in claims:
        refs = " ".join(f"[{pid}]" for pid in claim.evidence if pid in verified_ids)
        lines.append(f"- {claim.text} {refs}".rstrip())
    return "\n".join(lines)


def _heuristic_followup_sets(missing: list[str]) -> list[list[str]]:
    """Repli du second tour : les huit premiers mots de chaque manque.

    Strictement déterministe, donc reproductible et gratuit, mais aveugle à la
    formulation (« manquante sur le » est une requête vide) : il ne sert que
    quand sel_LLM ne peut pas reformuler.
    """
    sets = [[w for w in m.split() if w][:8] for m in missing[:3]]
    sets = [[w.strip('",.:;()[]') for w in s] for s in sets]
    sets = [[w for w in s if len(w) > 2] for s in sets]
    return [s for s in sets if s]


class UnifiedSearchOrchestrator:
    """Moteur de recherche unifié RAG + Web."""

    def __init__(self, config: Optional[BrainedSearchConfig] = None):
        self.config = config or BrainedSearchConfig()
        # passages de la dernière recherche (compatibilité get_source) et
        # registre par identifiant de recherche (une instance peut servir
        # plusieurs utilisateurs)
        self.last_passages: dict = {}
        # trace de la dernière recherche, publiée dès sa création puis remplie
        # étape par étape : une exception laisse ainsi une trace partielle
        # exploitable par l'appelant
        self.last_trace: Optional[Trace] = None
        # fournisseur Web construit à la demande quand `config.search_provider`
        # est absent : il est mémorisé ici pour que toutes les recherches de
        # cet orchestrateur partagent la même instance (cooldown des moteurs,
        # cache de `/config`, clients HTTP) au lieu d'en créer une par appel
        self._default_web_provider: Optional[SearchProvider] = None
        self._searches: "OrderedDict[str, dict[str, Passage]]" = OrderedDict()
        #: Bloc Parallel des recherches **sans synthèse** (profil ``fast``,
        #: sortie « extraits ») : les extraits du MCP public y sont rendus à
        #: côté de la réponse, jamais mêlés aux passages (4.md §4.43). Indexé
        #: par recherche, borné comme ``_searches``.
        self._parallel_blocks: "OrderedDict[str, dict]" = OrderedDict()
        #: Dernier bloc Parallel publié, lisible **sans** ``search_id`` : une
        #: garde d'échéance rend un résultat partiel sans identifiant, et les
        #: extraits déjà reçus ne doivent pas être perdus pour autant.
        self.last_parallel_results: dict = {}
        # Plugins de pipeline : leur runtime (chargement, exécution, conversion)
        # vit dans ``plugin_runtime.PluginRuntime``. Le chargement se fait
        # **par recherche**, jamais à la construction, parce qu'il lit
        # l'environnement et le disque ; l'état par recherche (dernières
        # sorties ``output``, compteur des passages ``x…``, drapeau du second
        # tour) est tenu par le runtime, donc deux recherches simultanées sur
        # la même instance ne le mélangent pas.
        self.plugin_runtime = PluginRuntime(self)
        # Mémoire de recherche (Mémoire/12.md) : garde ce qui est déjà payé.
        # ``None`` quand elle est désactivée ou sans dossier de base — aucune
        # lecture, aucune écriture, rien dans la trace.
        self.memory = SearchMemory(self.config)
        if self.config.provider_plugins is None:
            from .provider_plugins import SearchPluginRegistry

            self.config.provider_plugins = SearchPluginRegistry(self.config)
        self.category_sources = CategorySourceRegistry(
            self.config, plugin_registry=self.config.provider_plugins
        )

    # ------------------------------------------------------- journal des traces
    def journal(self) -> Optional[TraceJournal]:
        """Journal des recherches, ou ``None`` quand il n'est pas configuré."""
        path = str(getattr(self.config, "trace_journal_path", "") or "").strip()
        if not path:
            return None
        max_records = int(
            getattr(self.config, "trace_journal_max_records", 0)
            or JOURNAL_DEFAULT_MAX_RECORDS
        )
        return TraceJournal(path, max_records)

    def record_search(
        self,
        result: SearchResult,
        *,
        request: SearchRequest,
        profile: str,
        provider_calls: Optional[dict] = None,
        first_pass: Optional[dict] = None,
    ) -> Optional[dict]:
        """Écrit la ligne de journal d'une recherche (**jamais bloquant**).

        Retourne l'enregistrement écrit, ou ``None`` quand aucun journal n'est
        configuré ou que l'écriture a échoué : une recherche ne doit pas
        échouer parce que son journal n'a pas pu être écrit.
        """
        journal = self.journal()
        if journal is None:
            return None
        try:
            record = build_record(
                result,
                profile=profile,
                config_fingerprint=str(
                    getattr(self.config, "config_fingerprint", "") or ""
                ),
                provider_calls=provider_calls,
                first_pass=first_pass,
                quota_mode=self.quota_mode(request.options),
                lang=list(request.options.lang or []),
                categories=list(request.options.categories or []),
            )
            journal.append(record)
        except Exception as exc:  # noqa: BLE001 - le journal ne casse pas la recherche
            logger.info("journal des recherches indisponible: %s", exc)
            return None
        return record

    # ------------------------------------------------------------------ sel_LLM
    def sel_llm_settings(self, request: SearchRequest) -> SelLLMSettings:
        """Réglages d'appel de sel_LLM : requête (preset), sinon configuration.

        Une valeur laissée à ``None`` par la requête retombe sur la
        configuration — c'est ce que reçoit un appel MCP, qui n'a pas de
        formulaire. Des valeurs par défaut vides reproduisent le comportement
        sans preset : aucun prompt ajouté, aucun raisonnement demandé, aucun
        plafond de tokens, aucune température imposée.
        """
        opts = request.options
        config = self.config

        def _int(value, fallback) -> int:
            return int(fallback if value is None else value)

        return SelLLMSettings(
            system_prompt=(opts.llm2_system_prompt or config.llm2_system_prompt or ""),
            reasoning=(opts.llm2_reasoning or config.llm2_reasoning or ""),
            max_input_tokens=_int(
                opts.llm2_max_input_tokens, config.llm2_max_input_tokens
            ),
            max_output_tokens=_int(
                opts.llm2_max_output_tokens, config.llm2_max_output_tokens
            ),
            # contrairement aux autres, 0.0 est une valeur : seul ``None``
            # retombe sur la configuration
            temperature=(
                config.llm2_temperature
                if opts.llm2_temperature is None
                else opts.llm2_temperature
            ),
        )

    def resolve_llm2(
        self,
        name: Optional[str] = None,
        fallbacks: Optional[list] = None,
        sel: Optional[SelLLMSettings] = None,
    ) -> Optional[LLMCallable]:
        """sel_LLM effectif d'une requête : nom demandé, sinon la configuration.

        Public parce que l'interface l'utilise aussi **hors** du pipeline, pour
        le plan de recherche déduit du brief (``planner.plan_research``) : le
        modèle doit être le même que celui qui présélectionnera les URL.

        ``sel`` porte les réglages d'appel du preset choisi dans l'onglet (niveau
        de raisonnement, plafond de sortie) : le résolveur les applique à chaque
        modèle de la chaîne, donc à chaque tentative de repli.
        """
        llm2 = self.config.llm2
        if name and self.config.llm_resolver is not None:
            llm2 = self.config.llm_resolver(name, "llm2", fallbacks or [], sel) or llm2
        return llm2

    # ----------------------------------------------------------- enveloppes
    def _llm_budget(self, base: float, llm, remaining: Callable[[], float]) -> float:
        """Enveloppe d'un appel sum_LLM/sel_LLM, en secondes.

        ``base`` est le budget de référence (``llm1_timeout_s`` /
        ``llm2_timeout_s``) et **chaque repli que la cascade peut encore
        essayer en ajoute un pas** (``llm_attempt_timeout_s``) : une chaîne de
        trois modèles dispose de trois tentatives, pas d'une. Sans cet
        allongement, le budget sel_LLM (15 s) était consommé par la première
        tentative et le repli n'avait plus le temps de répondre.

        Le plafond reste le temps restant de la recherche : hors de la
        deadline, aucune enveloppe n'est accordée. Une tentative reste bornée
        séparément par la cascade, donc cette enveloppe ne peut pas être mangée
        par un seul modèle lent.
        """
        step = float(self.config.llm_attempt_timeout_s)
        wanted = float(base) + step * (attempts_of(llm) - 1)
        return min(wanted, max(1.0, remaining()))

    @staticmethod
    def _partial_hits_of(provider: Any) -> list[SearchHit]:
        """Hits qu'un fournisseur coupé avait déjà rendus (option A, §4.16).

        Un fournisseur peut publier son tampon ``last_partial_hits`` pendant
        son travail ; quand le quota de l'étape l'annule, ce tampon contient
        ce qui était déjà arrivé. Un travail payé ne se jette pas : ces hits
        partent en présélection comme les autres, simplement en priorité
        basse (``RRF`` via ``PARTIAL_HIT_WEIGHT``).
        """
        buffer = getattr(provider, "last_partial_hits", None)
        try:
            return list(buffer) if buffer else []
        except TypeError:  # propriété cassée : on ne force pas
            return []

    @staticmethod
    def _report_failed_engines(
        provider: Any,
        hits: list[SearchHit],
        group: Any,
        trace: Trace,
        errors: list[PartialError],
    ) -> None:
        """Verse dans la trace les moteurs que l'instance signale en échec.

        Une requête peut revenir vide parce qu'**aucun** moteur n'a répondu
        (cas mesuré : moteur ``arxiv`` suspendu par SearXNG, HTTP 403
        ``suspended_time=180``, réponse vide en 0,4 s). Sans ce signal,
        l'appelant lit « aucun passage » et cherche une erreur ailleurs. On
        inscrit donc les échecs dans ``Trace.engines_failed``, et quand toute
        la sélection a échoué **et** qu'aucun résultat n'est revenu, une
        ``PartialError(stage="web_search")`` nomme la cause.
        """
        report = getattr(provider, "last_engine_report", None)
        if report is None or not getattr(report, "failed", None):
            return
        query = getattr(group, "query", "")
        known = {
            (item.get("engine"), item.get("query")) for item in trace.engines_failed
        }
        for engine, reason in report.failed:
            if (engine, query) not in known:
                trace.engines_failed.append(
                    {"engine": engine, "reason": reason, "query": query}
                )
        if not hits and getattr(report, "all_failed", False):
            errors.append(
                PartialError(
                    stage="web_search",
                    target=f"{query} [{report.describe()}]",
                    error=(
                        "aucun résultat : tous les moteurs demandés sont "
                        f"signalés en échec par l'instance ({report.describe()})"
                    ),
                )
            )

    @staticmethod
    def _stage_budget(
        settings: EffectiveSettings, stage: str, remaining: Callable[[], float]
    ) -> float:
        """Budget d'une étape, en secondes : le temps restant, plafonné par son quota.

        Les profils déclarent leurs plafonds dans ``PROFILES[...]["stage_caps"]``
        (secondes, ``fast``) ou ``["stage_share"]`` (parts de la deadline,
        ``balanced``/``deep``, converties par :func:`effective_settings`). Sans
        plafond, l'étape reçoit tout le temps restant — comportement historique.
        Avec, une étape lente ne peut plus manger la deadline : les suivantes
        gardent leur part, dont la synthèse, qui sinon recevait les miettes
        (4.md §4.29 : 18 s pour une réponse qui en coûte 31).
        """
        left = max(1.0, remaining())
        cap = settings.stage_caps.get(stage)
        if cap is None:
            return left
        return max(0.5, min(left, float(cap)))

    @staticmethod
    async def _wait_enough(
        tasks: set, budget: float, enough: int
    ) -> tuple[set, set]:
        """Attend les tâches **jusqu'à en avoir assez**, puis rend la main.

        Une vague de fournisseurs rend la main quand tous ont répondu, donc au
        rythme du plus lent : mesuré sur 37 recherches ``fast``, 5,0 s en
        médiane de vague pour un fournisseur à 4,5 s et un autre à 3,6 s — les
        0,9 s de différence ne servaient qu'à recevoir une queue de liste
        (4.md §4.47). Dès que ``enough`` résultats sont arrivés, les tâches
        encore en vol sont laissées à l'appelant, qui les annule et nomme
        l'interruption comme avant : rien n'est perdu des résultats déjà reçus.
        """
        pending = set(tasks)
        done: set = set()
        deadline = time.monotonic() + budget
        received = 0
        while pending:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            finished, pending = await asyncio.wait(
                pending, timeout=left, return_when=asyncio.FIRST_COMPLETED
            )
            done |= finished
            for task in finished:
                if task.cancelled() or task.exception() is not None:
                    continue
                received += len(task.result() or ())
            if received >= enough and pending:
                break
        return done, pending

    @classmethod
    def _stage_clock(
        cls,
        settings: EffectiveSettings,
        stage: str,
        remaining: Callable[[], float],
    ) -> Callable[[], float]:
        """Quota d'étape vu comme une **enveloppe**, rendu comme une horloge.

        ``_stage_budget`` donne un plafond par appel ; la recherche Web en fait
        plusieurs (un par ensemble de mots-clés, jusqu'à ``max_keyword_sets``),
        si bien qu'un plafond de 9,5 s appliqué à chacun laissait l'étape durer
        près de 30 s et manger la présélection — mesuré : ``timeout_s`` de
        présélection à 2,5 s sur une échéance de 87 s (4.md §4.46). L'enveloppe
        est calculée **une fois**, à l'entrée de l'étape, puis décrémentée du
        temps écoulé : le plafond redevient une durée d'étape, pas une durée
        d'appel.
        """
        cap = cls._stage_budget(settings, stage, remaining)
        started = time.monotonic()

        def left() -> float:
            return cap - (time.monotonic() - started)

        return left

    # -------------------------------------------------------------- registre
    def register_passages(
        self, search_id: str, passages: list[Passage]
    ) -> dict[str, Passage]:
        """Enregistre les passages d'une recherche sous son identifiant."""
        index = {p.id: p for p in passages}
        if search_id:
            self._searches[search_id] = index
            while len(self._searches) > MAX_TRACKED_SEARCHES:
                self._searches.popitem(last=False)
        self.last_passages = index
        return index

    def passages_for(
        self, search_id: Optional[str] = None
    ) -> Optional[dict[str, Passage]]:
        """Passages d'une recherche : celle demandée, sinon la dernière.

        Un ``search_id`` explicite mais inconnu (recherche purgée du registre,
        identifiant d'une autre instance) renvoie ``None`` : jamais de repli sur
        ``last_passages``, qui appartient à une autre recherche — donc
        potentiellement à un autre utilisateur. Seul un appel sans identifiant
        (l'appelant ne sait pas de quelle recherche il parle) retombe sur la
        dernière.
        """
        if search_id:
            return self._searches.get(search_id)
        return self.last_passages or {}

    # ------------------------------------------------------- plugins de pipeline
    # Tout le runtime des plugins (chargement, sélection, exécution, conversion)
    # vit dans :mod:`brained_search.plugin_runtime`. Ne restent ici que ces
    # délégations — noms et signatures conservés pour les tests et les
    # intégrateurs — et, plus bas, les appels de pipeline qui les utilisent.
    @property
    def plugin_loader(self) -> Optional[Callable[..., Any]]:
        """Chargeur de plugins injectable (``None`` = chargeur par défaut).

        Point d'injection des tests : un appelable ``loader(services=…) ->
        (plugins, erreurs)``.
        """
        return self.plugin_runtime.loader

    @plugin_loader.setter
    def plugin_loader(self, loader: Optional[Callable[..., Any]]) -> None:
        self.plugin_runtime.loader = loader

    def _call_plugin_loader(self, loader):
        return self.plugin_runtime.call_loader(loader)

    async def _load_runtime_plugins(
        self, remaining: Callable[[], float]
    ) -> tuple[list[SearchPlugin], list[str]]:
        return await self.plugin_runtime.load_runtime_plugins(remaining)

    @staticmethod
    def _plugin_timeout(plugin: Any, remaining: Callable[[], float]) -> float:
        return PluginRuntime.plugin_timeout(plugin, remaining)

    @staticmethod
    def _run_blocking_plugin(plugin: Any, ctx: Any):
        return PluginRuntime.run_blocking_plugin(plugin, ctx)

    @staticmethod
    def _profile_key(value: Any) -> str:
        return PluginRuntime.profile_key(value)

    def _selected_plugins(
        self, plugins: list[SearchPlugin], request: SearchRequest
    ) -> list[SearchPlugin]:
        return self.plugin_runtime.selected_plugins(plugins, request)

    def _coerce_plugin_output(
        self,
        raw: Any,
        plugin: Any,
        stage: str,
        errors: list[PartialError],
    ) -> Optional[Any]:
        return self.plugin_runtime.coerce_output(raw, plugin, stage, errors)

    async def _run_plugins(
        self,
        plugins: list[SearchPlugin],
        request: SearchRequest,
        settings: EffectiveSettings,
        remaining: Callable[[], float],
        search_id: str = "",
        errors: Optional[list[PartialError]] = None,
    ) -> dict[str, Any]:
        return await self.plugin_runtime.run_plugins(
            plugins, request, settings, remaining, search_id, errors
        )

    @staticmethod
    def _plugin_batch_for(
        plugins: list[SearchPlugin], outputs: dict[str, Any]
    ) -> _PluginBatch:
        return PluginRuntime.batch_for(plugins, outputs)

    async def _runtime_plugin_batch(
        self,
        targets: tuple[str, ...],
        request: SearchRequest,
        settings: EffectiveSettings,
        remaining: Callable[[], float],
        errors: list[PartialError],
    ) -> _PluginBatch:
        return await self.plugin_runtime.runtime_batch(
            targets, request, settings, remaining, errors
        )

    async def _resolve_plugin_outputs(self, plugin_outputs: Any) -> _PluginBatch:
        return await self.plugin_runtime.resolve_outputs(plugin_outputs)

    @staticmethod
    def _plugin_hits_for_rrf(name: str, output: Any) -> list[SearchHit]:
        return PluginRuntime.hits_for_rrf(name, output)

    def _plugin_inputs_for_web(
        self, batch: _PluginBatch, trace: Trace
    ) -> tuple[
        list[tuple[str, list[SearchHit], float]], list[SearchHit], dict[str, str]
    ]:
        return self.plugin_runtime.inputs_for_web(batch, trace)

    def _plugin_passages(
        self, batch: _PluginBatch, settings: EffectiveSettings
    ) -> list[Passage]:
        return self.plugin_runtime.passages(batch, settings)

    def _plugin_results_for(self, search_id: str) -> dict[str, dict]:
        return self.plugin_runtime.results_for(search_id)

    def parallel_results_for(self, search_id: str) -> dict:
        """Bloc Parallel d'une recherche sans synthèse (``{}`` s'il n'y en a pas).

        Rend ``{title, summary, items}`` : les extraits du MCP public, tels
        quels, **hors** passages et hors synthèse — l'appelant les présente à
        côté de la réponse, comme le faisait le plugin ``parallel_fast``.
        """
        block = self._parallel_blocks.get(search_id or "")
        return dict(block) if block else {}

    @staticmethod
    def _prune_parallel_block(block: dict, passages: list) -> dict:
        """Retire du bloc Parallel les items dont l'URL est déjà un passage.

        Le bloc reste **hors** des passages (4.md §4.43), mais un même résultat
        n'est pas servi deux fois : seuls les items dont l'URL normalisée n'est
        portée par aucun passage sont gardés, dans l'ordre et le texte reçus.
        Les passages peuvent être des ``Passage`` ou des dicts sérialisés.
        """
        if not block:
            return block
        items = block.get("items")
        if not items:
            return block
        served: set[str] = set()
        for passage in passages or []:
            if isinstance(passage, dict):
                urls = (passage.get("url"), passage.get("source"))
            else:
                urls = (getattr(passage, "url", None), getattr(passage, "source", None))
            for url in urls:
                if url:
                    served.add(_url_keys(str(url))[1])
        kept: list = []
        for item in items:
            if (
                isinstance(item, dict)
                and item.get("url")
                and _url_keys(str(item["url"]))[1] in served
            ):
                continue
            if isinstance(item, dict) and isinstance(item.get("title"), str):
                # titre affiché : entités HTML décodées une seule fois, ici
                item = {**item, "title": html.unescape(item["title"])}
            kept.append(item)
        if len(kept) == len(items) and kept == items:
            return block
        return {**block, "items": kept}

    def _store_parallel_block(self, search_id: str, block: dict) -> None:
        """Mémorise le bloc Parallel d'une recherche (FIFO bornée).

        Publie aussi ``last_parallel_results`` : la garde d'échéance de
        ``mcp_server`` rend un résultat sans ``search_id``, et une lecture de
        pages coupée ne doit pas emporter les extraits que Parallel avait déjà
        rendus (4.md §4.44).
        """
        self.last_parallel_results = dict(block)
        if not search_id:
            return
        self._parallel_blocks[search_id] = block
        while len(self._parallel_blocks) > MAX_TRACKED_SEARCHES:
            self._parallel_blocks.popitem(last=False)

    @staticmethod
    def _output_results(batch: _PluginBatch) -> dict[str, dict]:
        return PluginRuntime.output_results(batch)

    def _plugin_scrape_urls(
        self,
        hits: Optional[list[SearchHit]],
        names: Optional[dict[str, str]],
        web_urls: list[str],
        trace: Trace,
    ) -> tuple[list[str], dict[str, str], dict[str, str]]:
        return self.plugin_runtime.scrape_urls(hits, names, web_urls, trace)

    # -------------------------------------------------- fusion des classements
    @staticmethod
    def _record_date_filter(
        trace: Trace,
        time_range: str,
        kept: list[SearchHit],
        dropped: list[SearchHit],
        *,
        group: Optional[str] = None,
        active: bool = True,
    ) -> None:
        """Compte dans la trace les hits écartés par période et les sans-date gardés."""
        if not active:
            return
        unknown = sum(
            1 for hit in kept if parse_date(getattr(hit, "published", None)) is None
        )
        data = trace.date_filter
        data["dropped"] = int(data.get("dropped", 0)) + len(dropped)
        data["unknown_kept"] = int(data.get("unknown_kept", 0)) + unknown
        if group is None:
            return
        by_group = data.setdefault("by_group", {})
        entry = by_group.setdefault(
            group, {"time_range": time_range, "dropped": 0, "unknown_kept": 0}
        )
        entry["time_range"] = time_range
        entry["dropped"] += len(dropped)
        entry["unknown_kept"] += unknown

    @staticmethod
    def _global_freshness(request: SearchRequest) -> Optional[str]:
        """Période globale la plus restrictive des groupes ; sinon options."""
        if request.web_queries:
            return most_restrictive_time_range(
                group.time_range for group in request.web_queries
            )
        return request.options.freshness

    @staticmethod
    def _ranked_lists(
        entries: list[tuple[list[SearchHit], float]],
    ) -> tuple[list[list[SearchHit]], list[float]]:
        """Classements RRF d'une suite de ``(hits, poids de base)``.

        Les hits d'une recherche **coupée** par le quota partent à part, pondérés
        bas (§4.16) : une liste incomplète ne peut pas déloger un hit d'une
        recherche menée à son terme. Les variantes sel_LLM portent leur propre
        poids de base (``VARIANT_WEIGHT``).
        """
        ranked_lists: list[list[SearchHit]] = []
        weights: list[float] = []
        for hits, base_weight in entries:
            full = [h for h in hits if not getattr(h, "partial", False)]
            cut = [h for h in hits if getattr(h, "partial", False)]
            for part, factor in ((full, 1.0), (cut, PARTIAL_HIT_WEIGHT)):
                if part:
                    ranked_lists.append(part)
                    weights.append(base_weight * factor)
        return ranked_lists, weights

    @staticmethod
    def _tag_engine_ranks(hits: list[SearchHit], provider: str) -> None:
        """Étiquette les hits d'un fournisseur : son nom et le rang qu'il leur a donné.

        Le rang local est la seule information de classement que le moteur
        transmet : ``SearchHit`` n'a ni fournisseur ni rang, on les attache
        donc dynamiquement (même procédé que ``partial``). Ils servent à la
        fusion par familles d'index et à la provenance publiée des passages.
        """
        for rank, hit in enumerate(hits, start=1):
            setattr(hit, "provider", provider)
            setattr(hit, "engine_rank", rank)

    def _merge_web_hits(
        self,
        ranked_lists: list[list[SearchHit]],
        weights: list[float],
        *,
        authority_mode: str = "",
        country: str = "auto",
        lang: Optional[str] = None,
    ) -> list[SearchHit]:
        """Fusion RRF des classements, puis déduplication par URL normalisée.

        La fusion compte les **index**, pas les moteurs : la famille d'un hit
        est son moteur ramené à l'index qu'il lit (Startpage et Decodo lisent
        Google, DuckDuckGo lit Bing). Une URL trouvée par Google *et*
        Startpage n'a donc pas la même corroboration qu'une URL trouvée par
        Google *et* Brave. Chaque hit retenu porte le détail de sa fusion
        (``fusion`` : rang, score, familles d'index, corroboration), que les
        passages publient en ``provenance``.

        Chaque hit reçoit aussi son niveau d'autorité (``authority_tier``,
        ``""`` quand le registre ne connaît pas le domaine). En mode
        ``weighted``, ce niveau pèse sur le score fusionné avant le tri : une
        page officielle remonte ainsi jusqu'à la présélection de sel_LLM. En
        mode ``registry``, l'ordre de la fusion reste intact — le registre ne
        départage qu'au rerank.
        """
        if not ranked_lists:
            return []
        tagged = any(
            getattr(hit, "provider", None) or getattr(hit, "engine", None)
            for hits in ranked_lists
            for hit in hits
        )
        families: dict = {}
        if tagged:
            fused, families = rrf_by_family(
                ranked_lists,
                k=self.config.rrf_k,
                id_of=lambda h: h.url,
                weights=weights,
                # le moteur d'abord : c'est lui qui nomme l'index réellement
                # interrogé ; le fournisseur n'est qu'un repli quand le hit
                # n'en porte pas (page de plugin, relais)
                family_of=lambda h: getattr(h, "engine", None)
                or getattr(h, "provider", None),
            )
        else:
            # aucun hit étiqueté : toutes les familles seraient « unknown »,
            # donc rien à corréler — le RRF simple donne le même classement
            fused = rrf(
                ranked_lists,
                k=self.config.rrf_k,
                id_of=lambda h: h.url,
                weights=weights,
            )
        all_hits: list[SearchHit] = []
        seen_urls: set[str] = set()
        merged: list[tuple[SearchHit, float, list[str]]] = []
        boost = FUSION_BOOST.get(authority_mode) or {}
        for hit, score in fused:
            url = normalize_url(hit.url)
            if url and url not in seen_urls:
                seen_urls.add(url)
                index_families = families.get(hit.url, [])
                tier = authority_tier(hit.url or "", country, lang)
                setattr(hit, "authority_tier", tier)
                merged.append((hit, score * boost.get(tier, 1.0), index_families))
        if boost:
            # tri stable : à score égal, l'ordre de la fusion est conservé
            merged.sort(key=lambda item: item[1], reverse=True)
        for position, (hit, score, index_families) in enumerate(merged, start=1):
            setattr(
                hit,
                "fusion",
                {
                    "rank": position,
                    "score": score,
                    "families": index_families,
                    "corroboration": len(index_families),
                },
            )
            all_hits.append(hit)
        return all_hits

    # ------------------------------------------------------------- Parallel
    async def _run_parallel(
        self,
        request: SearchRequest,
        settings: EffectiveSettings,
        trace: Trace,
        errors: list[PartialError],
        remaining: Callable[[], float],
        *,
        search_id: str = "",
        synthesis: bool = True,
    ) -> tuple[list[Passage], list[PartialError]]:
        """Parallel : **un** appel MCP pour toute la recherche (4.md §4.43).

        Le service public ne demande ni clé ni quota, et il rend des extraits :
        un appel ``web_search`` porte donc le brief et **tous** les ensembles de
        mots-clés (une session MCP par recherche, pas une par ensemble).

        Deux destinations, et c'est la synthèse qui décide — les mêmes qu'avant
        le passage aux plugins :

        - ``synthesis=True`` (``balanced``, ``extended``) : les extraits
          deviennent des passages ``web`` versés au corpus de sum_LLM. Ils ne
          passent **ni** par la présélection de sel_LLM **ni** par le scraping :
          ce sont des extraits déjà lus, et la page n'a pas à être rechargée ;
        - ``synthesis=False`` (profil ``fast``, sortie « extraits ») : ils
          restent **hors** des passages et partent dans ``parallel_results``,
          rendu à côté de la réponse (``_store_parallel_block``).

        Aucune erreur n'interrompt la recherche : le 429, le délai ou la réponse
        illisible devient une ``PartialError(stage="parallel")``.
        """
        local_errors: list[PartialError] = []
        provider = self.parallel_provider(request.options)
        if provider is None:
            return [], local_errors
        keyword_sets: list[list[str]] = (
            [list(group.keywords) for group in request.web_queries]
            if request.web_queries
            else [list(terms) for terms in request.keyword_sets]
        )
        if not keyword_sets:
            return [], local_errors
        target = " ".join(str(request.brief or "").split())[:120]
        if PARALLEL_PROVIDER not in trace.providers:
            trace.providers.append(PARALLEL_PROVIDER)
        budget = min(float(provider.timeout_s), max(1.0, float(remaining())))
        try:
            hits = await provider.search_many(
                request.brief,
                keyword_sets,
                max_results=provider.max_results or settings.results_per_query,
                timeout_s=budget,
                use_cache=settings.use_cache,
            )
        except asyncio.TimeoutError:
            local_errors.append(
                PartialError(
                    stage=PARALLEL_PROVIDER,
                    target=target,
                    error=f"délai dépassé ({budget:g} s)",
                )
            )
            return [], local_errors
        except Exception as exc:  # 429, erreur MCP, réponse illisible
            local_errors.append(
                PartialError(
                    stage=PARALLEL_PROVIDER,
                    target=target,
                    error=str(exc) or exc.__class__.__name__,
                )
            )
            return [], local_errors
        if not hits:
            return [], local_errors
        if not synthesis:
            # profil sans synthèse : le bloc part à côté de la réponse, jamais
            # dans les passages (ni dans la fusion, ni dans le plafond)
            self._store_parallel_block(
                search_id,
                {
                    "title": "Parallel — extraits web (MCP sans clé)",
                    "summary": f"web_search parallel.ai pour : {request.brief}".strip()[
                        :400
                    ],
                    "items": [
                        {
                            "title": hit.title,
                            "url": hit.url,
                            "date": hit.published,
                            "text": hit.snippet,
                        }
                        for hit in hits
                    ],
                },
            )
            return [], local_errors
        passages = [
            Passage(
                # identifiant provisoire : ``_retrieve`` le réécrit en ``w…``
                # à la suite des pages Web, une fois leur nombre connu
                id=f"parallel{index}",
                kind="web",
                text=hit.snippet or hit.title,
                quote=(hit.snippet or hit.title)[:300],
                source=hit.url,
                url=hit.url,
                title=hit.title,
                date=hit.published,
                date_source="engine" if hit.published else "none",
                metadata={"provider": PARALLEL_PROVIDER},
            )
            for index, hit in enumerate(hits, start=1)
        ]
        return passages, local_errors

    # ------------------------------------------------------------------ RAG
    async def _run_rag(
        self, request: SearchRequest, settings: EffectiveSettings, trace: Trace
    ) -> tuple[list[Passage], list[PartialError]]:
        backend = self.config.rag_backend
        errors: list[PartialError] = []
        if backend is None or "rag" not in request.sources:
            return [], errors
        queries = build_rag_queries(request.brief, request.keyword_sets)
        trace.queries.extend(f"rag: {q}" for q in queries)
        top_k = settings.rag_top_k

        def _one(query: str) -> list[RAGHit]:
            try:
                return backend.search(
                    query,
                    collections=request.collections or None,
                    top_k=top_k,
                    mode="hybrid",
                )
            except Exception as e:
                errors.append(PartialError(stage="rag", target=query, error=str(e)))
                return []

        loop = asyncio.get_running_loop()
        results = await asyncio.gather(
            *(loop.run_in_executor(_SYNC_POOL, _one, q) for q in queries)
        )
        ranked_lists = [r for r in results if r]
        fused = rrf(
            ranked_lists, k=self.config.rrf_k, id_of=lambda h: (h.doc_id, h.text[:80])
        )
        passages: list[Passage] = []
        for i, (hit, score) in enumerate(fused, start=1):
            passages.append(
                Passage(
                    id=f"p{i}",
                    kind="rag",
                    text=hit.text,
                    quote=hit.text[:300],
                    source=hit.file_name or hit.doc_id,
                    page_label=str(hit.page_label)
                    if hit.page_label is not None
                    else None,
                    score=hit.score,
                    rerank_score=score,
                    metadata=dict(hit.metadata),
                )
            )
        return passages, errors

    # -------------------------------------------------------- fournisseurs Web
    def base_web_provider(self) -> SearchProvider:
        """Fournisseur principal de la recherche Web (SearXNG par défaut).

        L'instance est **unique par orchestrateur** : le pont ktem l'injecte
        (``config.search_provider``) ; sinon elle est construite une fois puis
        mémorisée, pour que deux recherches ne repartent pas avec un tampon
        ``last_partial_hits`` neuf et des moteurs suspendus oubliés.
        """
        if self.config.search_provider is not None:
            return self.config.search_provider
        if self._default_web_provider is None:
            self._default_web_provider = SearXNGProvider(
                self.config.searxng_url,
                self.config.searxng_timeout_s,
                cache_ttl_s=self.config.search_cache_ttl_s,
                max_retries=self.config.searxng_max_retries,
                engine_cooldown_s=self.config.searxng_engine_cooldown_s,
                max_concurrency=self.config.searxng_max_concurrency,
                engines=self.config.searxng_engines,
                categories=self.config.searxng_categories,
                safesearch=self.config.searxng_safesearch,
            )
        return self._default_web_provider

    @property
    def shared_searxng(self) -> Optional[SearXNGProvider]:
        """Instance SearXNG partagée par l'orchestrateur (lecture seule).

        Destinée aux plugins : elle porte le cache, la suspension des moteurs
        et le tampon de résultats partiels, donc un plugin doit la recevoir
        plutôt que d'en construire une autre. ``None`` quand le fournisseur
        injecté n'est pas un ``SearXNGProvider`` (fournisseur factice ou
        plugin).
        """
        provider = self.base_web_provider()
        return provider if isinstance(provider, SearXNGProvider) else None

    def langsearch_provider(self, opts: SearchOptions) -> Optional[LangSearchProvider]:
        """Fournisseur LangSearch de la requête, ou ``None``.

        ``None`` quand la recherche parallèle est désactivée ou qu'aucune clé
        n'est disponible (GUI, MCP) : SearXNG reste alors seul, sans échec.
        LangSearch n'a ni langues, ni moteurs, ni catégories : seuls la
        fraîcheur, le nombre de résultats, le mode texte et les domaines
        transmis par l'orchestrateur le pilotent.
        """
        enabled = (
            self.config.langsearch_enabled
            if opts.langsearch_enabled is None
            else bool(opts.langsearch_enabled)
        )
        api_key = (
            opts.langsearch_api_key or ""
        ).strip() or self.config.langsearch_api_key
        if not enabled:
            return None
        if not api_key:
            logger.info(
                "LangSearch ignoré : aucune clé API (LANGSEARCH_API_KEY ou champ "
                "« LangSearch API key » de l'onglet de recherche unifiée)"
            )
            return None
        text_chars = (
            self.config.langsearch_text_max_chars
            if opts.langsearch_text_max_chars is None
            else int(opts.langsearch_text_max_chars)
        )
        timeout_s = (
            self.config.langsearch_timeout_s
            if opts.langsearch_timeout_s is None
            else float(opts.langsearch_timeout_s)
        )
        return LangSearchProvider(
            api_key,
            self.config.langsearch_url,
            timeout_s,
            max_retries=self.config.langsearch_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
            text_max_chars=text_chars,
        )

    def anysearch_provider(self, opts: SearchOptions) -> Optional[AnySearchProvider]:
        """Fournisseur AnySearch de la recherche, ou ``None``.

        Son quota gratuit (1 000 recherches par jour) est traité comme
        **illimité**, comme LangSearch : rien à arbitrer, donc un simple
        interrupteur. Il faut en revanche une **clé** : l'API n'accorde que
        quelques requêtes anonymes par jour et par adresse IP avant de répondre
        ``402`` « A valid API key is required ». Sans clé, le fournisseur est
        donc ignoré (SearXNG et LangSearch restent seuls), jamais en échec.

        Le domaine interrogé n'est pas décidé ici : il dépend de la catégorie de
        chaque ensemble, donc de ``tag``, que les deux chemins Web calculent
        (``categories.ANYSEARCH_CATEGORY_TAGS``).
        """
        enabled = (
            self.config.anysearch_enabled
            if opts.anysearch_enabled is None
            else bool(opts.anysearch_enabled)
        )
        if not enabled:
            return None
        api_key = (
            opts.anysearch_api_key or ""
        ).strip() or self.config.anysearch_api_key
        if not api_key:
            logger.info(
                "AnySearch ignoré : aucune clé API (BRAINED_ANYSEARCH_API_KEY ou "
                "champ « AnySearch API key » de l'onglet de recherche unifiée)"
            )
            return None
        timeout_s = (
            self.config.anysearch_timeout_s
            if opts.anysearch_timeout_s is None
            else float(opts.anysearch_timeout_s)
        )
        return AnySearchProvider(
            api_key,
            self.config.anysearch_url,
            timeout_s,
            max_retries=self.config.anysearch_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
            zone=self.config.anysearch_zone,
            max_results=self.config.anysearch_max_results,
        )

    def parallel_provider(self, opts: SearchOptions) -> Optional[ParallelProvider]:
        """Fournisseur Parallel de la requête, ou ``None``.

        Parallel est un index Web **sans inscription, sans clé et sans quota**
        (MCP public ``web_search``) : comme LangSearch et AnySearch, il n'y a
        rien à arbitrer, donc un simple interrupteur — celui de la requête s'il
        est posé, sinon ``BRAINED_PARALLEL_ENABLED``. Aucune clé à chercher : la
        seule façon de l'éteindre est l'interrupteur.
        """
        enabled = (
            self.config.parallel_enabled
            if opts.parallel_enabled is None
            else bool(opts.parallel_enabled)
        )
        if not enabled:
            return None
        return ParallelProvider(
            self.config.parallel_url,
            self.config.parallel_timeout_s,
            cache_ttl_s=self.config.search_cache_ttl_s,
            max_results=self.config.parallel_max_results,
        )

    def openalex_provider(self, opts: SearchOptions) -> Optional[OpenAlexProvider]:
        """API OpenAlex de la requête, ou ``None``.

        Gratuite, **sans clé** et sans quota : elle ne dépend donc d'aucune
        option de requête, seulement de ``BRAINED_OPENALEX_ENABLED`` et de la
        configuration (adresse de contact, clé facultative). C'est le seul
        fournisseur qui n'a rien à arbitrer — il n'ajoute qu'un appel parallèle.
        """
        if not self.config.openalex_enabled:
            return None
        return OpenAlexProvider(
            mailto=self.config.openalex_mailto,
            api_key=self.config.openalex_api_key,
            base_url=self.config.openalex_url,
            timeout_s=self.config.openalex_timeout_s,
            max_retries=self.config.openalex_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def semantic_scholar_provider(
        self, opts: SearchOptions
    ) -> Optional[SemanticScholarProvider]:
        """API Semantic Scholar de la requête, ou ``None``.

        Gratuite elle aussi, avec une clé **facultative** : sans clé, la file
        partagée répond ``429`` presque en continu, d'où le cooldown du
        fournisseur (§4.36) — le relais SearXNG sert alors la même source.
        """
        if not self.config.semantic_scholar_enabled:
            return None
        return SemanticScholarProvider(
            api_key=self.config.semantic_scholar_api_key,
            base_url=self.config.semantic_scholar_url,
            timeout_s=self.config.semantic_scholar_timeout_s,
            max_retries=self.config.semantic_scholar_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
            cooldown_s=self.config.semantic_scholar_cooldown_s,
        )

    def arxiv_provider(self, opts: SearchOptions) -> Optional[ArxivProvider]:
        """API arXiv de la requête, ou ``None`` (§4.38).

        Gratuite et sans clé, comme OpenAlex : aucun créneau à arbitrer, donc un
        simple interrupteur. Son index est anglophone — c'est le routage qui
        décide de l'interroger — et il rend de l'Atom, pas du JSON.
        """
        if not self.config.arxiv_enabled:
            return None
        return ArxivProvider(
            base_url=self.config.arxiv_url,
            timeout_s=self.config.arxiv_timeout_s,
            max_retries=self.config.arxiv_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def crossref_provider(self, opts: SearchOptions) -> Optional[CrossrefProvider]:
        """API Crossref de la requête, ou ``None`` (§4.38).

        Gratuite et sans clé ; l'adresse de contact (``CROSSREF_MAILTO``, à
        défaut celle d'OpenAlex) place les appels dans la file polie.
        """
        if not self.config.crossref_enabled:
            return None
        return CrossrefProvider(
            base_url=self.config.crossref_url,
            mailto=self.config.crossref_mailto,
            timeout_s=self.config.crossref_timeout_s,
            max_retries=self.config.crossref_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def hal_provider(self, opts: SearchOptions) -> Optional[HalProvider]:
        """API HAL de la requête, ou ``None`` (§4.38).

        Gratuite et sans clé. Aucun moteur SearXNG ne porte ce nom : l'API est
        donc servie seule, et un échec est nommé tel quel dans la trace.
        """
        if not self.config.hal_enabled:
            return None
        return HalProvider(
            base_url=self.config.hal_url,
            timeout_s=self.config.hal_timeout_s,
            max_retries=self.config.hal_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def dblp_provider(self, opts: SearchOptions) -> Optional[DblpProvider]:
        """API DBLP de la requête, ou ``None`` (§4.38).

        Gratuite et sans clé ; DBLP demande une requête par seconde au plus,
        d'où l'absence de reprise par défaut.
        """
        if not self.config.dblp_enabled:
            return None
        return DblpProvider(
            base_url=self.config.dblp_url,
            timeout_s=self.config.dblp_timeout_s,
            max_retries=self.config.dblp_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def stackexchange_provider(
        self, opts: SearchOptions
    ) -> Optional[StackExchangeProvider]:
        """API Stack Exchange de la requête, ou ``None`` (§4.39).

        Gratuite et sans clé (300 requêtes par jour et par adresse IP) ; une
        clé facultative donne un quota propre. Le site interrogé vient de
        ``BRAINED_STACKEXCHANGE_SITE`` (``stackoverflow`` par défaut), et
        l'API annonce elle-même ses limites : ``backoff`` et quota épuisé
        mettent le fournisseur en veille au lieu d'insister.
        """
        if not self.config.stackexchange_enabled:
            return None
        return StackExchangeProvider(
            base_url=self.config.stackexchange_url,
            api_key=self.config.stackexchange_api_key,
            site=self.config.stackexchange_site,
            cooldown_s=self.config.stackexchange_cooldown_s,
            timeout_s=self.config.stackexchange_timeout_s,
            max_retries=self.config.stackexchange_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def github_provider(self, opts: SearchOptions) -> Optional[GitHubProvider]:
        """API GitHub de la requête, ou ``None`` (§4.39).

        Gratuite ; le jeton personnel est facultatif (30 requêtes par minute au
        lieu de 10). Un dépassement rend un ``403`` nommé, que le moteur
        SearXNG homonyme relaie.
        """
        if not self.config.github_enabled:
            return None
        return GitHubProvider(
            base_url=self.config.github_url,
            token=self.config.github_token,
            timeout_s=self.config.github_timeout_s,
            max_retries=self.config.github_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def github_code_provider(self, opts: SearchOptions) -> Optional[GitHubCodeProvider]:
        """Recherche de **code** GitHub (fichiers), ou ``None``.

        L'API refuse les appels sans jeton (``401 Requires authentication``) :
        le fournisseur n'existe donc que si ``GITHUB_TOKEN`` est configuré,
        comme les fournisseurs à clé. Il réutilise le jeton, le délai et les
        reprises de la recherche de dépôts ; limité à 10 requêtes par minute, il
        n'est interrogé que pour le premier ensemble (``categories.dispatch``).
        Aucun moteur SearXNG ne porte ce nom : un échec est nommé tel quel.
        """
        if not self.config.github_enabled:
            return None
        token = (self.config.github_token or "").strip()
        if not token:
            return None
        return GitHubCodeProvider(
            base_url=self.config.github_url,
            token=token,
            timeout_s=self.config.github_timeout_s,
            max_retries=self.config.github_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def hackernews_provider(self, opts: SearchOptions) -> Optional[HackerNewsProvider]:
        """API HN Algolia de la requête, ou ``None`` (§4.39).

        Gratuite et sans clé. Aucun moteur SearXNG ne porte ce nom : l'API est
        servie seule, et son échec est nommé dans la trace.
        """
        if not self.config.hackernews_enabled:
            return None
        return HackerNewsProvider(
            base_url=self.config.hackernews_url,
            timeout_s=self.config.hackernews_timeout_s,
            max_retries=self.config.hackernews_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def gdelt_provider(self, opts: SearchOptions) -> Optional[GdeltProvider]:
        """API GDELT de la requête, ou ``None`` (§4.39).

        Gratuite et sans clé ; GDELT demande **un appel toutes les 5 secondes**
        (``BRAINED_GDELT_MIN_INTERVAL_S``) et le fournisseur espace donc ses
        appels. Aucun moteur SearXNG ne porte ce nom.
        """
        if not self.config.gdelt_enabled:
            return None
        return GdeltProvider(
            base_url=self.config.gdelt_url,
            min_interval_s=self.config.gdelt_min_interval_s,
            timeout_s=self.config.gdelt_timeout_s,
            max_retries=self.config.gdelt_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def api_providers(self, opts: SearchOptions) -> dict[str, SearchProvider]:
        """APIs construites pour cette requête (nom → fournisseur).

        Toutes sont gratuites et sans clé (4.md §4.35, §4.36, §4.38, §4.39) :
        elles ne prennent aucun créneau et ne s'arbitrent pas. Reste à décider
        **laquelle interroger** : la voie groupée le lit dans ``dispatch`` (la
        liste de sources de la catégorie de l'ensemble), la voie de l'onglet
        dans ``apis_requested`` puis dans la langue de la requête.
        """
        found = {
            OPENALEX_PROVIDER: self.openalex_provider(opts),
            SEMANTIC_SCHOLAR_PROVIDER: self.semantic_scholar_provider(opts),
            ARXIV_PROVIDER: self.arxiv_provider(opts),
            CROSSREF_PROVIDER: self.crossref_provider(opts),
            HAL_PROVIDER: self.hal_provider(opts),
            DBLP_PROVIDER: self.dblp_provider(opts),
            STACKEXCHANGE_PROVIDER: self.stackexchange_provider(opts),
            GITHUB_PROVIDER: self.github_provider(opts),
            GITHUB_CODE_PROVIDER: self.github_code_provider(opts),
            HACKERNEWS_PROVIDER: self.hackernews_provider(opts),
            GDELT_PROVIDER: self.gdelt_provider(opts),
        }
        return {
            name: provider for name, provider in found.items() if provider is not None
        }

    def unpaywall_resolver(self, opts: SearchOptions) -> Optional[UnpaywallResolver]:
        """Résolveur Unpaywall de la requête, ou ``None`` (§4.38).

        Ce n'est pas un moteur de recherche : il remplace l'URL d'un DOI par
        celle de l'article en accès libre, avant le scraping. L'API **exige une
        adresse de contact** : sans elle, aucun appel ne part (le message le dit
        une fois, comme pour AnySearch sans clé).
        """
        if not self.config.unpaywall_enabled:
            return None
        email = (self.config.unpaywall_email or "").strip()
        if not email:
            logger.info(
                "Unpaywall ignoré : aucune adresse de contact "
                "(BRAINED_UNPAYWALL_EMAIL ou BRAINED_OPENALEX_MAILTO)"
            )
            return None
        return UnpaywallResolver(
            base_url=self.config.unpaywall_url,
            email=email,
            timeout_s=self.config.unpaywall_timeout_s,
            max_retries=self.config.unpaywall_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    async def _open_access_urls(
        self,
        request: SearchRequest,
        trace: Trace,
        hits: list[SearchHit],
        remaining: Callable[[], float],
    ) -> list[SearchHit]:
        """L'URL d'un DOI devient le lien **libre** du même article (Unpaywall).

        Les API bibliographiques rendent souvent des URL ``doi.org`` qui mènent à
        un **péage** : la page est scrapée, son contenu utile est absent et le
        passage est perdu. Le résolveur rend un dépôt libre du **même** article :
        la source citée ne change pas, seule la page lue devient lisible.

        Trois bornes, pour qu'un résolveur ne coûte jamais une recherche :
        quelques DOI seulement (``BRAINED_UNPAYWALL_MAX_DOIS``), les appels en
        parallèle, et le plus court de (temps restant, délai du fournisseur).
        Aucune erreur ne remonte : un DOI inconnu ou une panne laisse le hit
        avec son URL d'origine.
        """
        resolver = self.unpaywall_resolver(request.options)
        if resolver is None or not hits:
            return hits
        targets: list[tuple[int, str]] = []
        seen_dois: set[str] = set()
        for index, hit in enumerate(hits):
            doi = doi_of(hit.url)
            if doi and doi not in seen_dois:
                seen_dois.add(doi)
                targets.append((index, doi))
        limit = max(0, int(self.config.unpaywall_max_dois))
        targets = targets[:limit]
        if not targets:
            return hits
        budget = min(
            max(0.0, remaining()), float(self.config.unpaywall_timeout_s) + 0.5
        )
        if budget <= 0:
            return hits
        try:
            answers = await asyncio.wait_for(
                asyncio.gather(
                    *(resolver.resolve(doi) for _index, doi in targets),
                    return_exceptions=True,
                ),
                timeout=budget,
            )
        except Exception as exc:
            # un résolveur lent ou en panne laisse les URL d'origine : il
            # apporte un confort de lecture, il ne doit pas coûter la recherche
            logger.info("Unpaywall interrompu (%s) : URL d'origine conservées", exc)
            return hits
        replacement: dict[int, str] = {}
        for (index, _doi), answer in zip(targets, answers):
            if isinstance(answer, str) and answer:
                replacement[index] = answer
        if not replacement:
            return hits
        kept: list[SearchHit] = []
        seen_urls: set[str] = set()
        for index, hit in enumerate(hits):
            url = replacement.get(index)
            moved = retarget(hit, url) if url else hit
            key = normalize_url(moved.url)
            if key in seen_urls:
                continue
            seen_urls.add(key)
            kept.append(moved)
        if resolver.name not in trace.providers:
            trace.providers.append(resolver.name)
        logger.info(
            "Unpaywall : %d URL de DOI remplacée(s) par un lien libre",
            len(replacement),
        )
        return kept

    async def _api_then_searxng(
        self,
        engine: str,
        query: str,
        api_call,
        relay_kwargs: dict,
        trace: Trace,
        errors: list[PartialError],
        *,
        budget_s: Optional[float] = None,
    ) -> list[SearchHit]:
        """API scientifique d'abord, moteur SearXNG du même nom en relais.

        Une seule mécanique pour les quatre APIs qui portent aussi le nom d'un
        moteur SearXNG — OpenAlex (§4.35), Semantic Scholar (§4.36), arXiv et
        Crossref (§4.38) :

        - l'API **remplace** le moteur homonyme (option B) : l'instance SearXNG
          n'est plus interrogée pour cette source, ce qui supprime la requête en
          double et les mêmes travaux arrivant avec des URL différentes ;
        - le moteur reprend la main (option C) quand l'API **échoue** ou ne rend
          **rien**. Ces APIs sont gratuites, donc ce relais ne coûte rien qu'un
          peu du budget de l'étape : un relais lent est coupé avec la vague, il
          ne l'allonge pas ;
        - le relais entre dans la trace (``searxng:<moteur>``) pour que la ligne
          dise qui a réellement répondu, et deux pannes à la suite donnent une
          ``PartialError`` qui les nomme toutes les deux.
        """
        failure = ""
        try:
            hits = await api_call()
        except Exception as exc:
            failure = str(exc) or exc.__class__.__name__
            hits = []
        if hits:
            return hits
        try:
            relay_provider = self.base_web_provider()
            relayed = await relay_provider.search(
                query,
                **_with_search_budget(relay_provider, relay_kwargs, budget_s),
            )
        except Exception as exc:
            detail = str(exc) or exc.__class__.__name__
            errors.append(
                PartialError(
                    stage="web_search",
                    target=f"{query} [{engine}]",
                    error=(failure or "aucun résultat")
                    + f" ; relais SearXNG impossible : {detail}",
                )
            )
            return []
        if relayed:
            logger.warning(
                "%s %s (%s) : relais sur le moteur SearXNG « %s »",
                engine,
                "en échec" if failure else "muet",
                failure or "0 résultat",
                engine,
            )
            relay_name = searxng_relay_name(engine)
            if relay_name not in trace.providers:
                trace.providers.append(relay_name)
            return relayed
        if failure:
            errors.append(
                PartialError(
                    stage="web_search",
                    target=f"{query} [{engine}]",
                    error=failure + " ; relais SearXNG : 0 résultat",
                )
            )
        return []

    def brightdata_provider(self, opts: SearchOptions) -> Optional[BrightDataProvider]:
        """Fournisseur du **canal chinois** (Bright Data, moteur Baidu).

        ``None`` quand la recherche est désactivée, ou sans clé API ni zone :
        l'ensemble chinois reste alors sur SearXNG (langue ``zh``) et
        LangSearch, sans échec. Aucun compteur local : le fournisseur est
        sollicité dès qu'il est configuré, et seulement pour les ensembles que
        :func:`is_baidu_group` reconnaît (4.md §4.25).
        """
        enabled = (
            self.config.brightdata_enabled
            if opts.brightdata_enabled is None
            else bool(opts.brightdata_enabled)
        )
        if not enabled:
            return None
        api_key = (
            opts.brightdata_api_key or ""
        ).strip() or self.config.brightdata_api_key
        zone = (opts.brightdata_zone or "").strip() or self.config.brightdata_zone
        if not api_key or not zone:
            logger.info(
                "Canal chinois ignoré : clé API ou zone absente "
                "(BRAINED_BRIGHTDATA_API_KEY / BRAINED_BRIGHTDATA_ZONE ou les "
                "champs Bright Data de l'onglet de recherche unifiée)"
            )
            return None
        return BrightDataProvider(
            api_key,
            zone,
            self.config.brightdata_url,
            timeout_s=(
                self.config.brightdata_timeout_s
                if opts.brightdata_timeout_s is None
                else float(opts.brightdata_timeout_s)
            ),
            max_retries=self.config.brightdata_max_retries,
            blocklist=DomainBlocklist(
                self.config.baidu_block_domains, self.config.ublacklist_files
            ),
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def decodo_provider(self, opts: SearchOptions) -> Optional[DecodoProvider]:
        """Fournisseur SERP du créneau (Decodo, Google — US/anglais par défaut).

        ``None`` quand la recherche est désactivée ou sans clé API : le premier
        ensemble reste alors sur SearXNG (ou LangSearch, voir
        ``_run_grouped_web``). La locale posée ici est le **défaut** : la
        langue du groupe de mots-clés la remplace à l'appel (``fr`` → Google
        France en français, ``fr-CA`` → Google Canada). Chaque appel réussi est
        facturé, sans compteur local ; le relais ReefAPI prend la suite en cas
        de panne (§4.23).
        """
        enabled = (
            self.config.decodo_enabled
            if opts.decodo_enabled is None
            else bool(opts.decodo_enabled)
        )
        if not enabled:
            return None
        api_key = (opts.decodo_api_key or "").strip() or self.config.decodo_api_key
        if not api_key:
            logger.info(
                "Decodo ignoré : aucune clé API (DECODO_API_KEY / DECODO ou le "
                "champ Decodo de l'onglet de recherche unifiée)"
            )
            return None
        return DecodoProvider(
            api_key,
            self.config.decodo_url,
            gl=self.config.decodo_gl,
            locale=self.config.decodo_locale,
            uule=self.config.decodo_uule,
            timeout_s=(
                self.config.decodo_timeout_s
                if opts.decodo_timeout_s is None
                else float(opts.decodo_timeout_s)
            ),
            max_retries=self.config.decodo_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def reefapi_provider(self, opts: SearchOptions) -> Optional[ReefApiProvider]:
        """Fournisseur ReefAPI de la requête, ou ``None``.

        Relais du créneau de :meth:`decodo_provider` : le premier ensemble de
        mots-clés. ``None`` quand la recherche est désactivée ou sans clé API —
        le premier ensemble reste alors sur SearXNG (ou LangSearch, voir
        ``_run_grouped_web``).
        """
        enabled = (
            self.config.reefapi_enabled
            if opts.reefapi_enabled is None
            else bool(opts.reefapi_enabled)
        )
        if not enabled:
            return None
        api_key = (opts.reefapi_api_key or "").strip() or self.config.reefapi_api_key
        if not api_key:
            logger.info(
                "ReefAPI ignorée : aucune clé API (BRAINED_REEFAPI_API_KEY ou le "
                "champ ReefAPI de l'onglet de recherche unifiée)"
            )
            return None
        return ReefApiProvider(
            api_key,
            self.config.reefapi_url,
            timeout_s=(
                self.config.reefapi_timeout_s
                if opts.reefapi_timeout_s is None
                else float(opts.reefapi_timeout_s)
            ),
            max_retries=self.config.reefapi_max_retries,
            engine=(opts.reefapi_engine or "").strip() or self.config.reefapi_engine,
            country=self.config.reefapi_country,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def keenable_provider(self, opts: SearchOptions) -> Optional[KeenableProvider]:
        """API Keenable de la requête, ou ``None`` (§4.39).

        Elle occupe le **créneau à quota** — le premier ensemble, ou tous en
        usage ``light`` — mais elle est la seule du créneau à fonctionner sans
        rien configurer : sans clé, l'appel passe par le chemin public (gratuit,
        limité par adresse IP) ; avec une clé, il est facturé au crédit. Rien à
        arbitrer ici : ``quota_mode`` et le relais s'en chargent.
        """
        enabled = (
            self.config.keenable_enabled
            if opts.keenable_enabled is None
            else bool(opts.keenable_enabled)
        )
        if not enabled:
            return None
        api_key = (opts.keenable_api_key or "").strip() or self.config.keenable_api_key
        timeout_s = (
            self.config.keenable_timeout_s
            if opts.keenable_timeout_s is None
            else float(opts.keenable_timeout_s)
        )
        return KeenableProvider(
            api_key=api_key,
            base_url=self.config.keenable_url,
            public_url=self.config.keenable_public_url,
            mode=self.config.keenable_mode,
            title=self.config.keenable_title,
            timeout_s=timeout_s,
            max_retries=self.config.keenable_max_retries,
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def serpapi_provider(self, opts: SearchOptions) -> Optional[SerpApiBaiduProvider]:
        """SerpApi (moteur ``baidu``) : **conservé, hors routage** (§4.26).

        Il a servi de canal chinois jusqu'au §4.26, où Bright Data l'a remplacé
        (:meth:`brightdata_provider`). La fabrique reste disponible — et testée —
        pour l'« autre chose » à laquelle SerpApi est destiné, mais **aucune
        voie de recherche ne l'appelle** : ``serpapi_enabled`` vaut ``false``
        par défaut, et un appelant qui le veut explicitement construit le
        fournisseur lui-même. Le remettre dans un créneau est une décision de
        configuration, pas une modification de code.
        """
        enabled = (
            self.config.serpapi_enabled
            if opts.serpapi_enabled is None
            else bool(opts.serpapi_enabled)
        )
        if not enabled:
            return None
        api_key = (opts.serpapi_api_key or "").strip() or self.config.serpapi_api_key
        if not api_key:
            logger.info(
                "SerpApi/Baidu ignorée : aucune clé API (SERPAPI_API_KEY ou le "
                "champ SerpApi de l'onglet de recherche unifiée)"
            )
            return None
        return SerpApiBaiduProvider(
            api_key,
            self.config.serpapi_url,
            engine=(opts.serpapi_engine or "").strip() or self.config.serpapi_engine,
            ct=self.config.serpapi_ct,
            timeout_s=(
                self.config.serpapi_timeout_s
                if opts.serpapi_timeout_s is None
                else float(opts.serpapi_timeout_s)
            ),
            max_retries=self.config.serpapi_max_retries,
            blocklist=DomainBlocklist(
                self.config.baidu_block_domains, self.config.ublacklist_files
            ),
            cache_ttl_s=self.config.search_cache_ttl_s,
        )

    def paid_web_providers(
        self, opts: SearchOptions
    ) -> list[tuple[str, SearchProvider]]:
        """Les API facturées du créneau, dans l'ordre d'appel.

        ``[("decodo", provider), ("reefapi", provider), ("keenable",
        provider)]``, filtré par la configuration : **Decodo** d'abord s'il a
        une clé, puis **ReefAPI** en relais s'il en a une, puis **Keenable** —
        qui n'a besoin d'aucune clé et sert donc le créneau d'une installation
        qui n'a configuré ni l'un ni l'autre (§4.39). Le premier sert le premier
        ensemble (voir :meth:`paid_web_provider`) ; les suivants ne servent
        qu'en **relais** quand l'appel du précédent échoue (§4.23) — un appel
        échoué n'est facturé par aucune des deux API, donc rejouer la requête
        sur la suivante ne coûte rien.
        """
        chain: list[tuple[str, SearchProvider]] = []
        for name, factory in (
            ("decodo", self.decodo_provider),
            ("reefapi", self.reefapi_provider),
            ("keenable", self.keenable_provider),
        ):
            provider = factory(opts)
            if provider is not None:
                chain.append((name, provider))
        return chain

    def paid_web_provider(
        self, opts: SearchOptions
    ) -> tuple[str, Optional[SearchProvider]]:
        """Fournisseur Web facturé du premier ensemble : ``(nom, fournisseur)``.

        Un seul appel payant par ensemble : **Decodo** s'il a une clé, sinon
        **ReefAPI** s'il en a une, sinon ``("", None)``. Les deux ne facturent
        donc jamais la même requête, et l'ordre est stable : c'est Decodo qui
        interroge Google (américain, en anglais) depuis le §4.26, et ReefAPI
        n'est qu'un relais. En cas d'échec de l'appel, le relais défini par
        :meth:`paid_web_providers` prend la suite.
        """
        chain = self.paid_web_providers(opts)
        return chain[0] if chain else ("", None)

    # ------------------------------------------------------- réglage du quota
    def quota_mode(self, opts) -> str:
        """``light`` ou ``frequent`` : le seul réglage du quota (4.md §4.24).

        ``light`` (défaut) sollicite le fournisseur à quota sur **toutes** les
        recherches ; ``frequent`` seulement quand il apporte ce que le reste
        n'apporte pas. Aucun compteur : le mode est la seule politique.
        """
        return normalize_quota_mode(
            getattr(opts, "quota_mode", None) or self.config.quota_mode
        )

    # ----------------------------------------------------- réglage de l'autorité
    def authority_settings(self, opts) -> tuple[str, str]:
        """``(mode, pays)`` du registre d'autorité pour cette recherche.

        ``SearchOptions`` explicite l'emporte ; ``None`` suit la configuration
        (``registry`` et ``auto`` par défaut). Le mode ``registry`` ne touche
        pas à la fusion, il départage au rerank ; ``weighted`` pèse aussi la
        fusion et réserve des places officielles dans les ``k`` premières URL ;
        ``off`` n'applique aucun bonus.
        """
        return (
            normalize_authority_mode(
                getattr(opts, "authority_mode", None)
                or getattr(self.config, "authority_mode", None)
            ),
            normalize_authority_country(
                getattr(opts, "authority_country", None)
                or getattr(self.config, "authority_country", None)
            ),
        )

    def paid_allowed(self, opts) -> bool:
        """Les fournisseurs à quota sont-ils autorisés pour cette recherche ?

        ``SearchOptions.paid_web`` explicite l'emporte ; ``None`` suit le
        réglage d'usage. Le second tour du mode ``frequent`` le met à ``False``
        (4.md §4.34) : les ensembles supplémentaires sont servis par SearXNG et
        LangSearch seuls, pour ne pas consommer le quota.
        """
        flag = getattr(opts, "paid_web", None)
        return True if flag is None else bool(flag)

    def second_pass_sets(self, request, settings, mode: str) -> int:
        """Nombre d'ensembles de mots-clés demandés à sum_LLM pour le second tour.

        Zéro quand le second tour est impossible (profil sans second passage,
        recherche sans Web) : le prompt de sum_LLM ne demande alors aucun
        jugement de couverture. ``light`` en demande
        :data:`SECOND_PASS_SETS_LIGHT` (le quota du compte est loin),
        ``frequent`` :data:`SECOND_PASS_SETS_FREQUENT` seulement — et ces
        ensembles ne sollicitent aucun fournisseur à quota.
        """
        if not getattr(settings, "second_pass", False):
            return 0
        if "web" not in (getattr(request, "sources", None) or []):
            return 0
        return (
            SECOND_PASS_SETS_FREQUENT if mode == "frequent" else SECOND_PASS_SETS_LIGHT
        )

    def quota_is_relevant(
        self, category: str = "general", located: Optional[bool] = None
    ) -> bool:
        """Raisons connues **avant** l'appel : vue verticale, localisation.

        Ce sont les deux cas où un SERP sait faire ce qu'un moteur agrégé ne
        sait pas : une vue verticale (actualités, images, shopping) et une
        localisation précise.
        """
        if (category or "general") != "general":
            return True
        if located is None:
            located = bool(self.config.decodo_uule)
        return bool(located)

    @staticmethod
    def quota_opens_after_gap(searx_hits: list[SearchHit]) -> bool:
        """Raison connue **après** : le moteur gratuit est muet ou faible.

        Moins de :data:`QUOTA_WEAK_SEARXNG_URLS` URL uniques (zéro compris) :
        la recherche ne tient pas debout sur SearXNG seul.
        """
        unique = {normalize_url(hit.url) for hit in searx_hits if hit.url}
        return len(unique) < QUOTA_WEAK_SEARXNG_URLS

    async def _relay_paid_call(
        self,
        query: str,
        kwargs: dict,
        relays: list[tuple[str, SearchProvider]],
        errors: list[PartialError],
        failed_name: str,
        failure: BaseException,
        *,
        budget_s: Optional[float] = None,
    ) -> tuple[list[SearchHit], str]:
        """Rejoue sur l'API à quota suivante un appel qui vient d'échouer.

        Rend ``(hits, nom_du_relais)``, ou ``([], "")`` quand aucun relais n'a
        répondu. Le relais n'est tenté que sur une **panne** (zone absente,
        clé révoquée, 5xx) : l'appel échoué n'a consommé le quota de personne.
        Chaque échec est nommé dans ``errors`` (fournisseur fautif et relais
        retenu), pour que la trace dise qui a réellement répondu.

        Avec au moins deux relais et :data:`PAID_HEDGE_DELAY_S` > 0, le relais
        suivant part **en parallèle** du premier au bout de ce délai : le
        premier qui répond **réussit** est retenu, l'autre est annulé (un
        relais qui répond vite ne coûte donc jamais un second appel). Un relais
        qui échoue laisse sa place dans la chaîne, comme en série.
        """

        def _record_failure(name: str, exc: BaseException) -> None:
            errors.append(
                PartialError(
                    stage="web_search",
                    target=f"{query} [{name}]",
                    error=str(exc) or exc.__class__.__name__,
                )
            )

        def _record_relay(name: str) -> None:
            errors.append(
                PartialError(
                    stage="web_search",
                    target=f"{query} [{failed_name}]",
                    error=(
                        f"{str(failure) or failure.__class__.__name__}"
                        f" ; relais {name}"
                    ),
                )
            )

        if PAID_HEDGE_DELAY_S <= 0 or len(relays) < 2:
            for name, provider in relays:
                try:
                    hits = await provider.search(
                        query,
                        **_with_search_budget(provider, kwargs, budget_s),
                    )
                except Exception as exc:
                    _record_failure(name, exc)
                    continue
                _record_relay(name)
                return hits, name
            return [], ""

        pending: dict[asyncio.Task, str] = {}
        next_index = 0
        hedge_deadline = 0.0

        def _launch(index: int) -> None:
            """Démarre le relais ``index`` et repousse l'échéance du hedge."""
            nonlocal next_index, hedge_deadline
            name, provider = relays[index]
            pending[
                asyncio.create_task(
                    provider.search(
                        query,
                        **_with_search_budget(provider, kwargs, budget_s),
                    )
                )
            ] = name
            next_index = index + 1
            hedge_deadline = time.monotonic() + PAID_HEDGE_DELAY_S

        try:
            while True:
                if not pending:
                    if next_index >= len(relays):
                        return [], ""
                    _launch(next_index)
                    continue
                timeout = (
                    None
                    if next_index >= len(relays)
                    else max(0.0, hedge_deadline - time.monotonic())
                )
                done, _ = await asyncio.wait(
                    list(pending),
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    # aucun relais n'a répondu dans le délai : le suivant part
                    logger.debug(
                        "hedge : relais %s lancé sans réponse après %.2fs",
                        relays[next_index][0],
                        PAID_HEDGE_DELAY_S,
                    )
                    _launch(next_index)
                    continue
                winner: Optional[tuple[str, list[SearchHit]]] = None
                for task in done:
                    name = pending.pop(task)
                    if task.cancelled():
                        continue
                    exc = task.exception()
                    if exc is not None:
                        if not isinstance(exc, Exception):
                            # même contrat qu'en série : seule une ``Exception``
                            # est nommée et relayée
                            raise exc
                        _record_failure(name, exc)
                        continue
                    if winner is None:
                        winner = (name, task.result() or [])
                if winner is not None:
                    logger.debug("hedge : relais %s a répondu", winner[0])
                    _record_relay(winner[0])
                    return winner[1], winner[0]
        finally:
            # aucun appel de fournisseur ne reste en vol sans être attendu
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    async def _langsearch_last_resort(
        self,
        provider: LangSearchProvider,
        query: str,
        freshness: Optional[str],
        settings,
        opts,
    ) -> list[SearchHit]:
        """Un appel LangSearch quand **aucun** fournisseur n'a rendu d'URL.

        Dernier recours seulement (§4.23) : LangSearch garde son propre
        ensemble de mots-clés et n'est pas le secours d'une API payante qui
        aurait répondu — mais quand SearXNG est muet **et** que les API
        facturées sont en panne, mieux vaut une réponse nommée qu'un vide.
        """
        try:
            return await provider.search(
                query,
                max_results=LANGSEARCH_COUNT,
                lang=[],
                freshness=freshness,
                engines=None,
                categories=[],
                include_domains=opts.include_domains or None,
                exclude_domains=opts.exclude_domains or None,
                use_cache=settings.use_cache,
            )
        except Exception as exc:  # un dernier recours qui casse ne casse rien
            logger.info("LangSearch en dernier recours indisponible : %s", exc)
            return []

    # ------------------------------------------------------------------ Web
    async def _run_grouped_web(
        self,
        request: SearchRequest,
        settings: EffectiveSettings,
        trace: Trace,
        remaining: Callable[[], float],
        *,
        plugin_outputs: Any = _PLUGINS_UNSET,
        synthesis: bool = True,
    ) -> tuple[list[Passage], list[PartialError]]:
        """Web retrieval with independent controls for each keyword set.

        SearXNG receives exactly one configured engine per group. Les deux
        fournisseurs à quota se partagent les ensembles pour ne jamais
        consommer deux fois pour la même requête : le **premier** ensemble va au
        SERP (Bright Data, ou ReefAPI quand c'est lui qui est configuré), le
        **deuxième et les suivants** à LangSearch (count=15, extraits seuls).
        Le mode d'usage décide de l'ampleur (4.md §4.24) : ``light`` sollicite
        le fournisseur à quota sur **tous** les ensembles, ``frequent``
        seulement sur le premier et seulement s'il est très pertinent (vue
        verticale, localisation) ou si SearXNG n'a pas suffi. Sans SERP
        configuré (ni clé ni zone), LangSearch sert aussi le premier ensemble :
        une recherche à un seul ensemble n'a jamais SearXNG pour unique
        fournisseur. Registered plugins are added only by an administrator's
        category map.

        L'**API OpenAlex** (4.md §4.35) s'ajoute quand l'interface demande la
        recherche scientifique (catégorie SearXNG ``science``, ou moteur
        ``openalex`` nommé) : gratuite et sans clé, elle ne prend aucun créneau.

        Le **canal chinois** (SerpApi/Baidu, 4.md §4.25) a son propre créneau :
        il sert le **premier** ensemble chinois d'une catégorie de
        :data:`BAIDU_CATEGORIES`, et cet ensemble ne part donc ni chez Bright
        Data ni chez ReefAPI. Un seul appel payant par ensemble, comme avant.

        L'**API OpenAlex** (4.md §4.35) s'ajoute, gratuitement, aux ensembles
        d'une catégorie dont la liste de sources cite ``openalex`` (catégories
        scientifiques) : elle ne prend aucun créneau, ne demande aucune clé et
        ne remplace personne.
        """
        errors: list[PartialError] = []
        if "web" not in request.sources:
            return [], errors
        opts = request.options
        base_provider = self.base_web_provider()
        lang_provider = self.langsearch_provider(opts)
        # AnySearch (17 domaines, quota gratuit traité comme illimité) : il
        # reçoit **tous** les ensembles, sans créneau ; ``dispatch`` porte son
        # ``tag``, donc le domaine de la catégorie de chaque ensemble.
        anysearch = self.anysearch_provider(opts)
        # APIs bibliographiques (4.md §4.35, §4.36, §4.38) : gratuites et sans
        # clé, elles ne prennent aucun créneau. Elles sont résolues ici et
        # servies aux ensembles plus bas — ``dispatch`` dit lesquelles, d'après
        # la liste de sources de la catégorie et la langue de l'ensemble.
        api_providers = self.api_providers(opts)
        # ``paid_web=False`` (second tour du mode « fréquente », 4.md §4.34) :
        # aucun fournisseur à quota, donc aucun relais non plus
        paid_chain = self.paid_web_providers(opts) if self.paid_allowed(opts) else []
        serp_name, serp_provider = paid_chain[0] if paid_chain else ("", None)
        # API facturées de secours : une panne du fournisseur du créneau (zone
        # absente, clé révoquée) ne doit pas rendre le premier ensemble muet,
        # l'appel échoué n'étant facturé par personne
        relays = paid_chain[1:]
        plugins = self.config.provider_plugins
        # enveloppe de l'étape de recherche : un seul plafond pour **tous** les
        # ensembles de mots-clés, sinon chacun en reçoit un et l'étape dure
        # ``max_keyword_sets`` fois plus (4.md §4.46)
        search_left = self._stage_clock(settings, "search", remaining)
        # Réglage du quota (4.md §4.24) : ``light`` ouvre le créneau sur tous
        # les ensembles, ``frequent`` seulement sur le premier et s'il est très
        # pertinent. La trace ne liste que les fournisseurs réellement ouverts.
        mode = self.quota_mode(opts)
        paid_ok = self.paid_allowed(opts)
        # Plan de la catégorie ``general`` (``categories.general_specs``) : les
        # trois outils Web y envoient chaque ensemble vers un fournisseur
        # distinct au lieu de partager les créneaux à quota. Il ne s'applique
        # que si **tous** les ensembles sont en ``general`` : sinon les rangs ne
        # correspondent plus au plan, et le routage par liste de sources
        # (``dispatch``) garde la main.
        general_plan = bool(request.web_queries) and all(
            group.category == "general" for group in request.web_queries
        )
        last_index = len(request.web_queries) - 1
        # ``little`` (défaut) ou ``medium`` : le second relève de moitié les
        # plafonds du plan, son vivier de candidats étant plus large.
        plan_factor = size_factor(opts.llm2_size or self.config.llm2_size)
        # Keenable n'a besoin d'aucune clé (voie publique gratuite) : il n'est
        # pas arbitré par ``quota_mode``, seul ``paid_web`` le ferme.
        keenable = self.keenable_provider(opts) if paid_ok else None
        # Canal chinois (4.md §4.25) : un seul ensemble y a droit, le premier
        # qui soit à la fois chinois et d'une catégorie technique/scientifique.
        # Les autres ensembles chinois (deuxième langue d'un même sujet) et les
        # catégories non concernées restent sur les fournisseurs habituels.
        baidu_provider = self.brightdata_provider(opts) if paid_ok else None
        baidu_index = next(
            (
                index
                for index, group in enumerate(request.web_queries)
                if is_baidu_group(group)
            ),
            None,
        )
        if general_plan:
            # en ``general``, Baidu sert le **dernier** ensemble s'il est
            # chinois : c'est le plan, pas le premier ensemble chinois
            baidu_index = (
                last_index
                if is_chinese_group(request.web_queries[last_index])
                else None
            )
        if baidu_provider is None:
            baidu_index = None
        located = bool(getattr(serp_provider, "uule", ""))
        first_group = request.web_queries[0] if request.web_queries else None
        serp_in_wave = serp_provider is not None and (
            mode == "light"
            or (
                first_group is not None
                and self.quota_is_relevant(first_group.category, located)
            )
        )
        # LangSearch ne sert que les ensembles 2 et suivants — ou le premier
        # quand aucun fournisseur à quota n'est ouvert pour cette vague.
        lang_used = lang_provider is not None and (
            len(request.web_queries) > 1 or not serp_in_wave
        )

        def _plan_specs(
            group_index: int, group: WebQuery, variant: bool = False
        ) -> list[dict]:
            """Appels d'un ensemble en catégorie ``general``.

            Même contrat que :meth:`CategorySourceRegistry.dispatch` (un
            dictionnaire par appel), mais les fournisseurs viennent du plan
            (:func:`categories.general_specs`) et non des créneaux à quota. Les
            règles de repli tiennent en quatre lignes :

            - un fournisseur **non configuré** (pas de clé, interrupteur fermé)
              disparaît ; l'ensemble garde les autres ;
            - ``paid_web=False`` et le mode « fréquente » retirent les appels
              **facturés** (SERP à quota, Baidu) : un ensemble chinois repasse
              alors à LangSearch, les autres restent sur AnySearch, Keenable et
              l'instance ;
            - une **variante** de requête n'ouvre jamais le canal chinois
              (§4.25) : elle multiplierait les crédits Baidu ;
            - s'il ne reste rien, SearXNG interroge ses moteurs généraux
              (:func:`categories.general_searxng_spec`) : un ensemble muet
              n'apprend rien.
            """
            available = {
                "langsearch": lang_provider,
                ANYSEARCH_PROVIDER: anysearch,
                "keenable": keenable,
            }
            metered = not paid_ok or mode == "frequent"

            def _call(name: str, count: int, engines=None) -> dict:
                call: dict[str, Any] = {
                    "provider": name,
                    "query": group.query,
                    "language": None if name == "langsearch" else group.language,
                    "time_range": group.time_range,
                    "categories": [],
                    "count": count,
                }
                if name == "langsearch":
                    call["freshness"] = group.time_range
                if engines:
                    call["engines"] = engines
                return call

            def _langsearch(count: int) -> dict:
                return _call("langsearch", count)

            kept: list[dict] = []
            # un ensemble chinois dont Baidu est écarté garde un index : c'est
            # LangSearch qui le sert, comme pour un ensemble non chinois
            fallback_to_lang = False
            for spec in general_specs(
                group_index,
                last_index,
                language=group.language,
                chinese=is_chinese_group(group),
                factor=plan_factor,
            ):
                name, count = spec["provider"], spec["count"]
                if name == "searxng":
                    kept.append(_call(name, count, spec["engines"]))
                elif name == "decodo":
                    # le SERP que l'installation a réellement configuré :
                    # Decodo, ou ReefAPI quand c'est lui qui a la clé
                    if serp_provider is not None and not metered:
                        kept.append(_call(serp_name, count))
                elif name == "baidu":
                    # le plan nomme l'index chinois ; le fournisseur qui le sert
                    # est Bright Data (:data:`BAIDU_PROVIDER`)
                    if baidu_provider is None or metered or variant:
                        fallback_to_lang = True
                    else:
                        kept.append(_call(BAIDU_PROVIDER, count))
                elif available.get(name) is not None:
                    kept.append(_call(name, count))
            if fallback_to_lang and lang_provider is not None:
                kept.append(_langsearch(slot_count(GENERAL_LAST[1], plan_factor)))
            if kept:
                return kept
            fallback = general_searxng_spec(group.language, plan_factor)
            return [_call("searxng", fallback["count"], fallback["engines"])]

        def _general_trace_line(index: int, group: WebQuery, relay: str = "") -> str:
            """Ligne de trace d'un ensemble du plan ``general``.

            Elle nomme les fournisseurs **retenus** (donc configurés) et le
            plafond demandé à chacun : c'est le seul endroit où le plan est
            lisible après coup, ``dispatch`` n'étant pas consulté. ``relay``
            remplace le SERP du plan quand une panne l'a fait répondre
            (:meth:`_relay_paid_call`) : la ligne nomme celui qui a répondu.
            """
            details = []
            for spec in _plan_specs(index, group):
                name = spec["provider"]
                if relay and name == serp_name:
                    name = relay
                details.append(
                    f"{name}({spec['count']})"
                    + (
                        f" engines={','.join(spec['engines'])}"
                        if spec.get("engines")
                        else ""
                    )
                )
            return (
                f"web: {group.query} [language={group.language}; "
                f"category={group.category}; time_range={group.time_range}; "
                + "; ".join(details)
                + "]"
            )

        # APIs bibliographiques : la catégorie de l'ensemble dit si son index est
        # interrogé. ``dispatch`` est la seule source de vérité (il applique
        # aussi la règle de langue), donc la trace en dérive au lieu de la
        # recalculer.
        api_used: list[str] = []
        if general_plan:
            # Le plan tient tout le routage : aucun index bibliographique n'y
            # figure, et la trace se déduit des appels retenus.
            used: list[str] = []
            for index, group in enumerate(request.web_queries):
                for spec in _plan_specs(index, group):
                    if spec["provider"] not in used:
                        used.append(spec["provider"])
            serp_in_wave = serp_name in used
            lang_used = "langsearch" in used
            trace.providers = ["searxng"] + [n for n in used if n != "searxng"]
        else:
            for index, group in enumerate(request.web_queries):
                for spec in self.category_sources.dispatch(
                    group, index, paid="", paid_all=False
                ):
                    name = spec["provider"]
                    if name in api_providers and name not in api_used:
                        api_used.append(name)
            trace.providers = (
                ["searxng"]
                + ([serp_name] if serp_in_wave else [])
                + ([BAIDU_PROVIDER] if baidu_index is not None else [])
                + (["langsearch"] if lang_used else [])
                # AnySearch sert **tous** les ensembles dès qu'il est activé
                + ([ANYSEARCH_PROVIDER] if anysearch is not None else [])
                + api_used
            )

        async def _serp(query: str, kwargs: dict, state: dict) -> list[SearchHit]:
            """Appel à l'API à quota ; une **panne** est relayée tout de suite.

            L'API suivante du créneau prend alors la requête : l'appel échoué
            n'a été décompté par personne.
            """
            serp = serp_provider
            assert serp is not None  # _serp n'est créé qu'avec un SERP ouvert
            budget = max(0.5, search_left())
            try:
                return await serp.search(
                    query, **_with_search_budget(serp, kwargs, budget)
                )
            except Exception as exc:
                hits, relay = await self._relay_paid_call(
                    query, kwargs, relays, errors, serp_name, exc, budget_s=budget
                )
                if not relay:
                    raise
                state["relay"] = relay
                logger.warning("%s en panne (%s), relais sur %s", serp_name, exc, relay)
                return hits

        async def _baidu(query: str, kwargs: dict) -> list[SearchHit]:
            """Appel au canal chinois : aucun relais, une erreur est nommée.

            Relayer une requête chinoise vers Bright Data consommerait un crédit
            d'un autre compte pour un index qui n'indexe pas le chinois : une
            panne du canal est donc nommée ici, et le dernier recours LangSearch
            (§4.23) reste le filet quand plus rien n'a rendu d'URL.
            """
            baidu = baidu_provider
            assert baidu is not None  # _baidu n'est créé qu'avec le canal chinois
            try:
                return await baidu.search(
                    query,
                    **_with_search_budget(
                        baidu, kwargs, max(0.5, search_left())
                    ),
                )
            except Exception as exc:
                errors.append(
                    PartialError(
                        stage="web_search",
                        target=f"{query} [{BAIDU_PROVIDER}]",
                        error=str(exc) or exc.__class__.__name__,
                    )
                )
                return []

        def _paid_kwargs(group: WebQuery, count: Optional[int] = None) -> dict:
            """Arguments d'un appel au fournisseur à quota, pour un ensemble.

            Le même dictionnaire sert à la vague parallèle et au relais d'après
            coup (mode ``frequent``) : la requête doit être identique.
            ``count`` est le plafond du plan ``general`` ; sans lui, celui du
            profil.
            """
            return {
                "max_results": int(count or settings.results_per_query),
                "lang": [group.language],
                "freshness": None if group.time_range == "any" else group.time_range,
                "category": group.category,
                "engines": None,
                "categories": [],
                "include_domains": opts.include_domains or None,
                "exclude_domains": opts.exclude_domains or None,
                "use_cache": settings.use_cache,
            }

        def _api_relay_kwargs(group: WebQuery, engine: str) -> dict:
            """Arguments du relais SearXNG d'une API (§4.35, §4.36, option C).

            Le moteur homonyme est demandé **seul** : le relais doit rendre la
            même source que l'API, pas élargir la recherche aux moteurs
            généraux. ``strict_engines`` garde l'échec explicite : si
            l'instance ne charge pas ce moteur, l'erreur le dit au lieu de
            faire passer une recherche généraliste pour un relais.
            """
            return {
                "max_results": settings.results_per_query,
                "lang": [group.language],
                "freshness": None if group.time_range == "any" else group.time_range,
                "engines": [engine],
                "categories": [],
                "safesearch": opts.safesearch,
                "strict_engines": True,
                "include_domains": opts.include_domains or None,
                "exclude_domains": opts.exclude_domains or None,
                "use_cache": settings.use_cache,
            }

        def _alone_in_group(group_index: int) -> bool:
            """Le premier ensemble n'aura **aucun** second index gratuit.

            Vrai quand aucun fournisseur à quota n'est configuré, ou quand le
            mode ``frequent`` ne l'ouvre pas : LangSearch prend alors le relais
            pour que ce premier ensemble ne dépende pas du seul SearXNG.
            """
            return (
                group_index == 0
                and lang_provider is not None
                and not serp_in_wave
                and group_index != baidu_index
            )

        async def _one(
            group_index: int, group: WebQuery, variant: bool = False
        ) -> list[SearchHit]:
            calls = []
            serp_state: dict = {}
            # mode ``light`` : le fournisseur à quota sert **tous** les
            # ensembles. Mode ``frequent`` : le premier seulement, et seulement
            # s'il est très pertinent (vue verticale, localisation) — sinon il
            # est appelé après la vague si SearXNG n'a pas suffi.
            opens_now = serp_provider is not None and (
                mode == "light" or self.quota_is_relevant(group.category, located)
            )
            # une **variante** sel_LLM ne paie jamais le canal chinois : elle
            # arriverait avec ``group_index`` 0 et multiplierait les crédits
            # Baidu par le nombre de variantes (§4.25)
            baidu_here = (
                baidu_index is not None and group_index == baidu_index and not variant
            )
            if general_plan:
                # plan ``general`` : les fournisseurs et les plafonds sont
                # fixés par l'ensemble, aucun créneau à arbitrer
                specs = _plan_specs(group_index, group, variant)
            else:
                # un ensemble ne consomme qu'un seul quota : celui de Baidu
                # quand c'est le canal chinois qui le sert
                specs = self.category_sources.dispatch(
                    group,
                    group_index,
                    paid="" if baidu_here else (serp_name if opens_now else ""),
                    paid_all=mode == "light" and not baidu_here,
                )
                if baidu_here:
                    specs.append(
                        {
                            "provider": BAIDU_PROVIDER,
                            "query": group.query,
                            "language": group.language,
                            "time_range": group.time_range,
                        }
                    )
                if _alone_in_group(group_index):
                    specs.append(
                        {
                            "provider": "langsearch",
                            "query": group.query,
                            "language": None,
                            "count": LANGSEARCH_COUNT,
                            "freshness": group.time_range,
                        }
                    )
            # budget de l'étape encore disponible, partagé par les appels de
            # cette vague (les fournisseurs qui l'acceptent le reçoivent)
            budget = max(0.5, search_left())
            for spec in specs:
                name = spec["provider"]
                # plafond du plan ``general`` quand il y en a un, sinon celui
                # du profil (comme avant)
                cap = int(spec.get("count") or settings.results_per_query)
                if name == "searxng":
                    provider = base_provider
                    kwargs = {
                        "max_results": cap,
                        "lang": [spec["language"]],
                        "freshness": None
                        if spec["time_range"] == "any"
                        else spec["time_range"],
                        "engines": spec["engines"],
                        "categories": spec["categories"],
                        "safesearch": opts.safesearch,
                        "strict_engines": True,
                    }
                elif name == "langsearch":
                    if lang_provider is None:
                        continue
                    provider = lang_provider
                    kwargs = {
                        "max_results": spec["count"],
                        "lang": [],
                        "freshness": spec["freshness"],
                        "engines": None,
                        "categories": [],
                    }
                elif name == BAIDU_PROVIDER:
                    if baidu_provider is None:
                        continue
                    provider = baidu_provider
                    kwargs = _paid_kwargs(group, spec.get("count"))
                elif name == "keenable":
                    # Keenable du plan ``general`` : le troisième ensemble de
                    # ``deep_brained_search``, sans passer par le créneau à
                    # quota ni par son relais
                    if keenable is None:
                        continue
                    provider = keenable
                    kwargs = _paid_kwargs(group, spec.get("count"))
                elif name == ANYSEARCH_PROVIDER:
                    if anysearch is None:
                        continue
                    provider = anysearch
                    kwargs = {
                        # l'API borne ``max_results`` à 10 ; ``tag`` est le
                        # domaine de la catégorie de l'ensemble, ``params`` ses
                        # paramètres obligatoires remplis par les mots-clés
                        "max_results": cap,
                        "lang": [group.language],
                        "freshness": None
                        if group.time_range == "any"
                        else group.time_range,
                        "engines": None,
                        "categories": [],
                        "tag": anysearch_tag(group.category, opts.anysearch_tag or ""),
                        "params": anysearch_params(
                            group.category,
                            group.query,
                            opts.anysearch_params,
                        ),
                    }
                elif name in API_ENGINES:
                    # API bibliographique (OpenAlex §4.35, Semantic Scholar
                    # §4.36, arXiv, Crossref, HAL, DBLP §4.38)
                    api_provider = api_providers.get(name)
                    if api_provider is None:
                        continue
                    provider = api_provider
                    kwargs = {
                        "max_results": cap,
                        "lang": [spec["language"]],
                        "freshness": None
                        if spec["time_range"] == "any"
                        else spec["time_range"],
                        "engines": None,
                        "categories": [],
                    }
                elif name in PAID_PROVIDER_NAMES:
                    serp = serp_provider
                    if serp is None or name != serp_name:
                        continue
                    provider = serp
                    kwargs = _paid_kwargs(group, spec.get("count"))
                else:
                    plugin_provider = plugins.get(name) if plugins is not None else None
                    if plugin_provider is None:
                        errors.append(
                            PartialError(
                                stage="web_search",
                                target=f"{group.query} [{name}]",
                                error="Search provider plugin is unavailable",
                            )
                        )
                        continue
                    provider = plugin_provider
                    kwargs = {
                        "max_results": settings.results_per_query,
                        "lang": [spec["language"]],
                        "freshness": None
                        if spec["time_range"] == "any"
                        else spec["time_range"],
                    }
                kwargs.update(
                    include_domains=opts.include_domains or None,
                    exclude_domains=opts.exclude_domains or None,
                    use_cache=settings.use_cache,
                )
                if name in PAID_PROVIDER_NAMES and name == serp_name:
                    calls.append((provider, _serp(group.query, kwargs, serp_state)))
                elif name == BAIDU_PROVIDER:
                    calls.append((provider, _baidu(group.query, kwargs)))
                elif name in API_ENGINES:
                    # API d'abord, moteur SearXNG du même nom en relais — sauf
                    # pour ``hal`` et ``dblp``, dont l'instance n'a pas le
                    # moteur : l'API est alors servie seule, et son échec est
                    # nommé par le ramassage des résultats ci-dessous.
                    relay = relay_engine(name)
                    if relay:
                        calls.append(
                            (
                                provider,
                                self._api_then_searxng(
                                    name,
                                    group.query,
                                    lambda provider=provider, api_kwargs=_with_search_budget(
                                        provider, kwargs, budget
                                    ): provider.search(
                                        group.query, **api_kwargs
                                    ),
                                    _api_relay_kwargs(group, relay),
                                    trace,
                                    errors,
                                    budget_s=budget,
                                ),
                            )
                        )
                    else:
                        calls.append(
                            (
                                provider,
                                provider.search(
                                    group.query,
                                    **_with_search_budget(provider, kwargs, budget),
                                ),
                            )
                        )
                else:
                    calls.append(
                        (
                            provider,
                            provider.search(
                                group.query,
                                **_with_search_budget(provider, kwargs, budget),
                            ),
                        )
                    )
            if not calls:
                return []
            # quota de l'étape : les fournisseurs lents sont coupés, les
            # résultats déjà arrivés sont conservés (``asyncio.gather`` les
            # perdait tous en cas d'échéance). C'est le **reste** de l'enveloppe
            # de recherche, pas un plafond neuf par ensemble.
            tasks = {asyncio.create_task(coro): provider for provider, coro in calls}
            try:
                done, pending = await self._wait_enough(
                    set(tasks), budget, _enough_hits(settings, group.category)
                )
            except asyncio.CancelledError:
                # deadline de la recherche : aucun appel de fournisseur ne doit
                # rester en vol sans être attendu (tâches orphelines)
                for task in tasks:
                    task.cancel()
                raise
            partial_hits: list[SearchHit] = []
            for task in pending:
                provider = tasks[task]
                task.cancel()
                salvaged = self._partial_hits_of(provider)
                self._tag_engine_ranks(salvaged, provider.name)
                partial_hits.extend(salvaged)
                detail = (
                    f"recherche interrompue après {budget:g} s"
                    if not salvaged
                    else f"recherche interrompue après {budget:g} s "
                    f"({len(salvaged)} résultat(s) conservé(s))"
                )
                errors.append(
                    PartialError(
                        stage="web_search",
                        target=f"{group.query} [{provider.name}]",
                        error=detail,
                    )
                )
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for hit in partial_hits:
                setattr(hit, "partial", True)
            hits: list[SearchHit] = list(partial_hits)
            searx_hits: list[SearchHit] = []
            for task in done:
                provider = tasks[task]
                try:
                    result = task.result()
                except BaseException as e:
                    errors.append(
                        PartialError(
                            stage="web_search",
                            target=f"{group.query} [{provider.name}]",
                            error=str(e) or e.__class__.__name__,
                        )
                    )
                    continue
                hits.extend(result)
                self._tag_engine_ranks(result, provider.name)
                if provider is base_provider:
                    searx_hits.extend(result)
                self._report_failed_engines(provider, result, group, trace, errors)
            if serp_state.get("relay") and serp_state["relay"] not in trace.providers:
                # l'API qui a réellement répondu figure dans la trace
                trace.providers.append(serp_state["relay"])
            if serp_state.get("relay"):
                relays_used[group_index] = serp_state["relay"]
            if (
                not general_plan
                and mode == "frequent"
                and serp_provider is not None
                and group_index == 0
                and not opens_now
                and self.quota_opens_after_gap(searx_hits)
            ):
                # SearXNG n'a pas suffi : le fournisseur à quota prend le
                # relais, une seule fois par recherche (mode « fréquente »).
                extra_state: dict = {}
                try:
                    extra = await _serp(group.query, _paid_kwargs(group), extra_state)
                except Exception as exc:
                    errors.append(
                        PartialError(
                            stage="web_search",
                            target=f"{group.query} [{serp_name}]",
                            error=str(exc) or exc.__class__.__name__,
                        )
                    )
                else:
                    hits.extend(extra)
                    if (
                        extra_state.get("relay")
                        and extra_state["relay"] not in trace.providers
                    ):
                        trace.providers.append(extra_state["relay"])
                    if serp_name not in trace.providers:
                        trace.providers.append(serp_name)
            for hit in hits:
                hit.time_range = group.time_range
            kept, dropped = split_by_time_range(hits, group.time_range)
            self._record_date_filter(
                trace,
                group.time_range,
                kept,
                dropped,
                group=group.query,
                active=bool(self._global_freshness(request)),
            )
            return kept

        async def _variants(queries: list[str]) -> list[str]:
            llm2 = self.resolve_llm2(
                request.llm2_name,
                request.llm2_fallbacks,
                self.sel_llm_settings(request),
            )
            if not (
                settings.query_variants
                and settings.use_llm2
                and llm2 is not None
                and remaining() > 2.0
            ):
                return []
            try:
                return await expand_queries(
                    llm2,
                    request.brief,
                    queries,
                    settings.query_variants,
                    timeout_s=self._llm_budget(
                        settings.llm2_timeout_s, llm2, remaining
                    ),
                )
            except Exception as exc:
                logger.info("Query variants unavailable: %s", exc)
                return []

        queries = request.queries()
        #: ensemble -> API payante qui a réellement répondu (relais compris)
        relays_used: dict[int, str] = {}
        variants_task = asyncio.create_task(_variants(queries))
        results = await asyncio.gather(
            *(_one(index, group) for index, group in enumerate(request.web_queries))
        )
        variants = await variants_task
        if variants:
            # Generated variants inherit the first group's language, category
            # and recency; they never bypass that group's selected engines.
            # ``variant=True`` : le canal chinois ne les sert pas (§4.25).
            results += await asyncio.gather(
                *(
                    _one(
                        0,
                        request.web_queries[0].model_copy(update={"keywords": [v]}),
                        variant=True,
                    )
                    for v in variants
                )
            )
        if general_plan:
            trace.queries.extend(
                _general_trace_line(index, group, relays_used.get(index, ""))
                for index, group in enumerate(request.web_queries)
            )
        else:
            trace.queries.extend(
                self.category_sources.trace(
                    group,
                    index,
                    # l'ensemble servi par Baidu n'a pas vu le SERP du créneau :
                    # ni ``paid`` ni les relais ne le concernent
                    paid=""
                    if index == baidu_index
                    else relays_used.get(index, serp_name),
                    paid_all=mode == "light" and index != baidu_index,
                    # le canal chinois ne vient pas de ``dispatch`` : la ligne
                    # de trace le nomme explicitement, sinon elle annoncerait
                    # un fournisseur qui n'a pas répondu
                    extra=(BAIDU_PROVIDER,) if index == baidu_index else (),
                    # AnySearch sans clé n'est pas interrogé : la ligne ne doit
                    # pas l'annoncer. Idem pour une API **désactivée** — DBLP
                    # par défaut, derrière le contrôle anti-robot Anubis :
                    # ``dispatch`` la cite (elle est dans la liste des sources),
                    # la recherche ne l'appelle pas, et une ligne de trace qui
                    # la nomme annonce un fournisseur qui n'a pas répondu.
                    skip=tuple(
                        [name for name in API_ENGINES if name not in api_providers]
                        + ([] if anysearch is not None else [ANYSEARCH_PROVIDER])
                    ),
                )
                for index, group in enumerate(request.web_queries)
            )
        trace.queries.extend(f"web variant: {q}" for q in variants)
        # un hit récupéré sur une recherche coupée ne peut pas déloger un hit
        # d'une recherche menée à son terme : il part dans un classement à
        # part, pondéré bas (§4.16)
        ranked_lists, weights = self._ranked_lists(
            [
                (hits, VARIANT_WEIGHT if index >= len(queries) else 1.0)
                for index, hits in enumerate(results)
            ]
        )
        # Plugins ``llm2`` : leurs hits sont des résultats bruts comme les
        # autres, donc ils concourent au RRF avec leur poids déclaré. Leur
        # provenance est nommée dans la trace dès qu'ils fournissent un hit.
        # Le runtime résout les trois formes de ``plugin_outputs`` : absent
        # (appel direct du chemin Web : il charge et exécute les plugins),
        # ``None`` (aucun plugin) ou la tâche des plugins lancée par
        # ``_retrieve``, jointe ici avant la fusion RRF. Le second tour de
        # ``research`` n'exécute aucun plugin.
        plugin_batch = await self.plugin_runtime.web_batch(
            plugin_outputs, request, settings, remaining, errors
        )
        (
            plugin_llm2_hits,
            plugin_scraper_hits,
            plugin_scraper_names,
        ) = self._plugin_inputs_for_web(plugin_batch, trace)
        for name, hits, weight in plugin_llm2_hits:
            if hits:
                ranked_lists.append(hits)
                weights.append(weight)
        if not ranked_lists and lang_provider is not None and not lang_used:
            # Dernier recours (§4.23) : SearXNG muet **et** API facturées en
            # panne. LangSearch répond alors pour le premier ensemble — sans
            # double facturation, l'appel payant n'ayant rien rendu.
            rescue = await self._langsearch_last_resort(
                lang_provider,
                request.web_queries[0].query,
                request.web_queries[0].time_range,
                settings,
                opts,
            )
            if rescue:
                rescue_range = request.web_queries[0].time_range
                for hit in rescue:
                    hit.time_range = rescue_range
                kept, dropped = split_by_time_range(rescue, rescue_range)
                self._record_date_filter(
                    trace,
                    rescue_range,
                    kept,
                    dropped,
                    group=request.web_queries[0].query,
                    active=bool(self._global_freshness(request)),
                )
                rescue = kept
            if rescue:
                ranked_lists.append(rescue)
                weights.append(1.0)
                if "langsearch" not in trace.providers:
                    trace.providers.append("langsearch")
                trace.queries.append(
                    f"web last resort: {request.web_queries[0].query} [langsearch]"
                )
        if not ranked_lists and not plugin_scraper_hits:
            # Un vide silencieux est indétectable par l'appelant : sans cette
            # ligne, un SearXNG muet et un SERP non configuré rendaient
            # ``passages: []`` sans aucun ``partial_error``. Une étape déjà
            # interrompue a nommé sa cause : on ne la répète pas. Des pages
            # fournies par un plugin ``scraper`` comptent comme une source :
            # il n'y a alors rien à signaler.
            if not any(error.stage == "web_search" for error in errors):
                errors.append(
                    PartialError(
                        stage="web_search",
                        target=", ".join(queries),
                        error=(
                            "aucun fournisseur n'a rendu d'URL (SearXNG vide ou "
                            "moteurs en échec ; SERP non configuré"
                        ),
                    )
                )
            return [], errors
        authority_mode, authority_country = self.authority_settings(opts)
        all_hits = self._merge_web_hits(
            ranked_lists,
            weights,
            authority_mode=authority_mode,
            country=authority_country,
            # la langue du premier ensemble : les suivants peuvent différer,
            # mais la fusion ne rend qu'un classement
            lang=request.web_queries[0].language if request.web_queries else None,
        )
        return await self._scrape_web_hits(
            request,
            settings,
            trace,
            errors,
            remaining,
            all_hits,
            plugin_scraper_hits=plugin_scraper_hits,
            plugin_scraper_names=plugin_scraper_names,
            synthesis=synthesis,
        )

    async def _run_web(
        self,
        request: SearchRequest,
        settings: EffectiveSettings,
        trace: Trace,
        remaining: Callable[[], float],
        *,
        plugin_outputs: Any = _PLUGINS_UNSET,
        synthesis: bool = True,
    ) -> tuple[list[Passage], list[PartialError]]:
        errors: list[PartialError] = []
        if "web" not in request.sources:
            return [], errors
        # même enveloppe que ``_run_grouped_web`` : le plafond de recherche vaut
        # pour l'étape entière (4.md §4.46)
        search_left = self._stage_clock(settings, "search", remaining)
        opts = request.options
        base_provider = self.base_web_provider()
        lang_provider = self.langsearch_provider(opts)
        # AnySearch (quota gratuit traité comme illimité) : ce chemin n'a pas de
        # catégorie applicative, le domaine vient donc des catégories SearXNG
        # demandées (``anysearch_tag_for_searxng``) ou du tag explicite de la
        # requête ; sans signal, la recherche générale est demandée.
        anysearch = self.anysearch_provider(opts)
        domain_tag = anysearch_tag_for_searxng(
            opts.categories, opts.anysearch_tag or ""
        )
        # APIs gratuites (4.md §4.35, §4.36, §4.38, §4.39) : ce chemin n'a pas
        # de catégorie applicative, le signal est donc celui de l'interface —
        # catégorie SearXNG ``science``, ``it`` ou ``news``, ou source servie par
        # une API nommée. Gratuites et sans clé, elles n'occupent aucun créneau.
        # Une API dont l'index est anglophone (Semantic Scholar, arXiv, DBLP,
        # Stack Overflow, GitHub, HN) ou français et anglais (HAL) n'est
        # interrogée que si une langue de la requête est servie (routing.py) :
        # la même règle que son moteur.
        api_names = apis_requested(opts.categories, opts.engines)
        api_providers_used = {
            name: provider
            for name, provider in self.api_providers(opts).items()
            if name in api_names
            and any(serves_language(name, code) for code in (opts.lang or ["en"]))
        }
        # ``paid_web=False`` (second tour du mode « fréquente », 4.md §4.34) :
        # aucun fournisseur à quota, donc aucun relais non plus
        paid_chain = self.paid_web_providers(opts) if self.paid_allowed(opts) else []
        serp_name, serp_provider = paid_chain[0] if paid_chain else ("", None)
        # Fournisseurs à quota de secours, comme dans la voie groupée (§4.23)
        relays = paid_chain[1:]
        # Réglage du quota (4.md §4.24) : ``light`` sert **toutes** les
        # requêtes, ``frequent`` la première seulement, et seulement si elle est
        # très pertinente (localisation) ou si SearXNG n'a pas suffi.
        mode = self.quota_mode(opts)
        located = bool(getattr(serp_provider, "uule", ""))
        quota_relevant = self.quota_is_relevant("general", located)
        providers = (
            [base_provider]
            + ([lang_provider] if lang_provider else [])
            + ([anysearch] if anysearch else [])
            + list(api_providers_used.values())
        )
        # Canal chinois (4.md §4.25) : ce chemin n'a pas de catégorie
        # applicative (l'onglet envoie ``keyword_sets``), le seul signal est donc
        # la langue demandée. Une recherche en ``zh`` sollicite Baidu **une
        # fois**, sur sa première requête.
        baidu_provider = (
            self.brightdata_provider(opts) if self.paid_allowed(opts) else None
        )
        baidu_wanted = baidu_provider is not None and any(
            is_chinese_language(code) for code in (opts.lang or [])
        )
        trace.providers = [p.name for p in providers]
        if serp_provider is not None and (mode == "light" or quota_relevant):
            trace.providers.append(serp_name)
        if baidu_wanted:
            trace.providers.append(BAIDU_PROVIDER)
        # ``count`` de LangSearch : sa propre valeur si elle est réglée, sinon
        # le nombre de résultats par requête de la recherche
        lang_count = int(opts.langsearch_count or self.config.langsearch_count or 0)
        # sel_LLM résolu d'abord : il peut aussi réécrire les requêtes (variantes
        # synonymes, FR/EN, site:) avant/pendant la recherche
        llm2 = self.resolve_llm2(
            request.llm2_name, request.llm2_fallbacks, self.sel_llm_settings(request)
        )
        queries = request.queries()

        def _targets(index: int) -> list:
            """Fournisseurs d'une requête, selon le réglage du quota.

            Mode ``light`` : le fournisseur à quota sert **toutes** les
            requêtes (le quota du compte est loin). Mode ``frequent`` : la
            première seulement, et uniquement si elle est très pertinente ; les
            autres restent chez SearXNG et LangSearch. Dans les deux cas, les
            variantes sel_LLM ne prennent jamais le créneau à quota (elles arrivent
            avec ``index >= len(queries)``).

            Le canal chinois (SerpApi/Baidu) s'ajoute pour la **première**
            requête d'une recherche demandée en chinois : il ne remplace pas le
            SERP du créneau (aucune catégorie applicative ici, donc aucune règle
            de catégorie), il ajoute un index que les autres n'ont pas.
            """
            targets = [base_provider]
            # une API bibliographique sert **toutes** les requêtes de la
            # recherche : elle ne consomme aucun créneau, et sa liste de sources
            # est déjà celle de la catégorie demandée — sauf la recherche de
            # code (10 requêtes par minute), qui ne sert que la première
            targets.extend(
                provider
                for name, provider in api_providers_used.items()
                if index == 0 or name != GITHUB_CODE_PROVIDER
            )
            # AnySearch sert **toutes** les requêtes (quota gratuit illimité),
            # sans créneau : son domaine est celui du tag calculé plus haut
            if anysearch is not None:
                targets.append(anysearch)
            serp = serp_provider
            opens = serp is not None and (
                mode == "light" or (index == 0 and quota_relevant)
            )
            if serp is not None and opens:
                targets.append(serp)
            elif index > 0 and lang_provider is not None:
                targets.append(lang_provider)
            baidu = baidu_provider
            if baidu is not None and baidu_wanted and index == 0:
                targets.append(baidu)
            return targets

        async def _one(provider, q: str) -> list[SearchHit]:
            is_langsearch = provider is lang_provider
            is_serp = provider is serp_provider
            max_results = (
                (lang_count or settings.results_per_query)
                if is_langsearch
                else settings.results_per_query
            )
            # LangSearch : son préréglage s'il est réglé, sinon la fraîcheur
            # de la requête (traduite par le fournisseur)
            freshness = (
                (opts.langsearch_freshness or opts.freshness)
                if is_langsearch
                else opts.freshness
            )
            # un fournisseur lent (SearXNG : 25 s et deux reprises) ne doit pas
            # manger la deadline : la requête est plafonnée par le reste de
            # l'enveloppe de recherche, et l'échec est rapporté comme les autres
            budget = max(0.5, search_left())
            # arguments construits à part : le relais d'une API payante en
            # panne rejoue exactement la même requête (§4.23)
            call_kwargs: dict[str, Any] = dict(
                max_results=max_results,
                lang=([opts.lang[0]] if opts.lang else None) if is_serp else opts.lang,
                freshness=freshness,
                # l'API OpenAlex remplace le moteur homonyme (§4.35, option B) :
                # le nom n'est plus transmis à l'instance
                engines=None
                if is_serp
                else (without_api_engines(opts.engines) or None),
                categories=[] if is_serp else opts.categories,
                safesearch=opts.safesearch,
                include_domains=opts.include_domains or None,
                exclude_domains=opts.exclude_domains or None,
                use_cache=settings.use_cache,
            )
            if is_serp:
                call_kwargs.update(category="general")
            if provider is anysearch:
                # les deux champs qui choisissent le domaine et le remplissent
                call_kwargs.update(
                    tag=domain_tag,
                    params=dict(opts.anysearch_params or {}),
                )
            search_kwargs = _with_search_budget(provider, call_kwargs, budget)
            relay = relay_engine(provider.name) if provider.name in API_ENGINES else ""
            if relay:
                # API d'abord, moteur SearXNG du même nom en relais (§4.35,
                # §4.36, §4.38) : les deux appels partagent le budget de l'étape,
                # donc un relais lent ne peut pas allonger la recherche
                coro = self._api_then_searxng(
                    provider.name,
                    q,
                    lambda: provider.search(q, **search_kwargs),
                    dict(
                        call_kwargs,
                        max_results=settings.results_per_query,
                        engines=[relay],
                        categories=[],
                        strict_engines=True,
                    ),
                    trace,
                    errors,
                    budget_s=budget,
                )
            else:
                coro = provider.search(q, **search_kwargs)
            try:
                return await asyncio.wait_for(coro, timeout=budget)
            except asyncio.TimeoutError:
                # ``asyncio`` ne donne aucun texte : l'erreur doit dire pourquoi.
                # Les hits déjà reçus par le fournisseur ne sont pas perdus :
                # ils voyagent avec l'exception (``PartialSearchTimeout``).
                salvaged = self._partial_hits_of(provider)
                raise PartialSearchTimeout(
                    f"recherche interrompue après {budget:g} s"
                    + (
                        f" ({len(salvaged)} résultat(s) conservé(s))"
                        if salvaged
                        else ""
                    ),
                    hits=salvaged,
                ) from None
            except Exception as exc:
                if not is_serp or not relays:
                    raise
                hits, relay = await self._relay_paid_call(
                    q,
                    call_kwargs,
                    relays,
                    errors,
                    serp_name,
                    exc,
                    budget_s=budget,
                )
                if not relay:
                    raise
                if relay not in trace.providers:
                    trace.providers.append(relay)
                return hits

        async def _search(q: str, index: int = 0) -> list[SearchHit]:
            """Une requête, envoyée **en parallèle** à ses fournisseurs.

            Les résultats sont additionnés (SearXNG d'abord, puis le SERP de la
            première requête ou LangSearch) : l'ensemble part ensuite en un
            seul appel de présélection à sel_LLM. Un fournisseur en échec n'annule
            pas les résultats de l'autre — l'erreur est remontée à part, par
            fournisseur.
            """
            targets = _targets(index)
            results = await asyncio.gather(
                *(_one(p, q) for p in targets), return_exceptions=True
            )
            hits: list[SearchHit] = []
            for provider, result in zip(targets, results):
                if isinstance(result, BaseException):
                    salvaged = getattr(result, "hits", []) or []
                    for hit in salvaged:
                        setattr(hit, "partial", True)
                    self._tag_engine_ranks(salvaged, provider.name)
                    hits.extend(salvaged)
                    errors.append(
                        PartialError(
                            stage="web_search",
                            target=f"{q} [{provider.name}]",
                            error=str(result),
                        )
                    )
                    continue
                self._tag_engine_ranks(result, provider.name)
                hits.extend(result)
            for hit in hits:
                hit.time_range = opts.freshness or "any"
            kept, dropped = split_by_time_range(hits, opts.freshness)
            self._record_date_filter(
                trace,
                opts.freshness or "any",
                kept,
                dropped,
                group=q,
                active=bool(opts.freshness),
            )
            return kept

        # les requêtes demandées partent immédiatement : les variantes sel_LLM
        # sont générées en parallèle au lieu de les précéder
        async def _variants() -> list[str]:
            if not (
                settings.query_variants
                and settings.use_llm2
                and llm2 is not None
                and remaining() > 2.0
            ):
                return []
            try:
                return await expand_queries(
                    llm2,
                    request.brief,
                    queries,
                    settings.query_variants,
                    timeout_s=self._llm_budget(
                        settings.llm2_timeout_s, llm2, remaining
                    ),
                )
            except Exception as e:  # pragma: no cover - expand_queries replie
                logger.info("variantes de requêtes indisponibles: %s", e)
                return []

        variants_task = asyncio.create_task(_variants())
        base_results = await asyncio.gather(
            *(_search(q, index) for index, q in enumerate(queries))
        )
        if (
            mode == "frequent"
            and serp_provider is not None
            and not quota_relevant
            and queries
            and self.quota_opens_after_gap(base_results[0])
        ):
            # SearXNG n'a pas suffi sur la première requête : le fournisseur à
            # quota prend le relais, une seule fois par recherche.
            try:
                extra = await _one(serp_provider, queries[0])
            except BaseException as exc:
                errors.append(
                    PartialError(
                        stage="web_search",
                        target=f"{queries[0]} [{serp_name}]",
                        error=str(exc) or exc.__class__.__name__,
                    )
                )
            else:
                for hit in extra:
                    hit.time_range = opts.freshness or "any"
                extra, dropped = split_by_time_range(extra, opts.freshness)
                self._record_date_filter(
                    trace,
                    opts.freshness or "any",
                    extra,
                    dropped,
                    group=queries[0],
                    active=bool(opts.freshness),
                )
                base_results[0] = list(base_results[0]) + list(extra)
                if serp_name not in trace.providers:
                    trace.providers.append(serp_name)
        variants = await variants_task
        variant_results: list[list[SearchHit]] = []
        if variants:
            logger.info("variantes de requêtes sel_LLM: %s", variants)
            # les variantes ne consomment pas le quota : elles ne prennent pas
            # la place du SERP, elles restent chez SearXNG et LangSearch
            variant_results = await asyncio.gather(
                *(_search(q, len(queries)) for q in variants)
            )
        trace.queries.extend(f"web: {q}" for q in queries)
        trace.queries.extend(f"web: {q}" for q in variants)

        # Fusion RRF des classements par requête : une URL trouvée par
        # plusieurs requêtes (ou moteurs) remonte. L'ancien empilement
        # bout à bout donnait presque toute la place à la première requête.
        # même règle qu'au chemin groupé : les hits récupérés sur une
        # recherche coupée sont classés à part et pondérés bas (§4.16)
        ranked_lists, weights = self._ranked_lists(
            [(hits, 1.0) for hits in base_results]
            + [(hits, VARIANT_WEIGHT) for hits in variant_results]
        )
        # Plugins ``llm2`` : hits bruts versés dans le RRF avec leur poids ;
        # ``scraper`` : pages déjà filtrées, lues sans passer par sel_LLM.
        # Le runtime résout les trois formes de ``plugin_outputs`` : absent
        # (appel direct du chemin Web : il charge et exécute les plugins),
        # ``None`` (aucun plugin) ou la tâche des plugins lancée par
        # ``_retrieve``, jointe ici avant la fusion RRF. Le second tour de
        # ``research`` n'exécute aucun plugin.
        plugin_batch = await self.plugin_runtime.web_batch(
            plugin_outputs, request, settings, remaining, errors
        )
        (
            plugin_llm2_hits,
            plugin_scraper_hits,
            plugin_scraper_names,
        ) = self._plugin_inputs_for_web(plugin_batch, trace)
        for name, hits, weight in plugin_llm2_hits:
            if hits:
                ranked_lists.append(hits)
                weights.append(weight)
        if not ranked_lists and lang_provider is not None:
            # même dernier recours qu'en voie groupée (§4.23), sur la première
            # requête : elle n'a jamais été envoyée à LangSearch
            rescue = await self._langsearch_last_resort(
                lang_provider,
                queries[0] if queries else request.brief,
                opts.langsearch_freshness or opts.freshness,
                settings,
                opts,
            )
            if rescue:
                for hit in rescue:
                    hit.time_range = opts.freshness or "any"
                kept, dropped = split_by_time_range(rescue, opts.freshness)
                self._record_date_filter(
                    trace,
                    opts.freshness or "any",
                    kept,
                    dropped,
                    group=queries[0] if queries else request.brief,
                    active=bool(opts.freshness),
                )
                rescue = kept
            if rescue:
                ranked_lists.append(rescue)
                weights.append(1.0)
                if "langsearch" not in trace.providers:
                    trace.providers.append("langsearch")
                trace.queries.append(
                    "web last resort: "
                    f"{queries[0] if queries else request.brief} [langsearch]"
                )
        if not ranked_lists and not plugin_scraper_hits:
            # même règle qu'en voie groupée : un vide doit être nommé, sans
            # répéter une interruption déjà rapportée. Des pages de plugin
            # ``scraper`` sont une source : rien à signaler alors.
            if not any(error.stage == "web_search" for error in errors):
                errors.append(
                    PartialError(
                        stage="web_search",
                        target=", ".join(request.queries()),
                        error=(
                            "aucun fournisseur n'a rendu d'URL (SearXNG vide ou "
                            "moteurs en échec ; SERP non configuré"
                        ),
                    )
                )
            return [], errors
        authority_mode, authority_country = self.authority_settings(opts)
        all_hits = self._merge_web_hits(
            ranked_lists,
            weights,
            authority_mode=authority_mode,
            country=authority_country,
            lang=(opts.lang or [None])[0],
        )
        return await self._scrape_web_hits(
            request,
            settings,
            trace,
            errors,
            remaining,
            all_hits,
            plugin_scraper_hits=plugin_scraper_hits,
            plugin_scraper_names=plugin_scraper_names,
            synthesis=synthesis,
        )

    def _speculative_urls(
        self,
        all_hits: list[SearchHit],
        request: SearchRequest,
        opts: SearchOptions,
        settings: EffectiveSettings,
        freshness: Optional[str],
    ) -> list[str]:
        """URL du scraping spéculatif : la tête du classement **par règles**.

        Ce classement ne dépend d'aucun modèle, donc il est disponible avant
        l'appel de présélection sel_LLM et son scraping peut courir pendant cet
        appel (4.md §4.29). Il applique les mêmes filtres que la présélection
        (domaines demandés/exclus, vidéos, quota par domaine) : les pages
        aspirées sont donc des candidates plausibles, et seules celles que la
        sélection finale retient sont gardées.
        """
        k = min(SPECULATIVE_URLS, max(0, int(settings.max_urls)))
        if not all_hits or k <= 0:
            return []
        preselection = rule_based_select(
            all_hits,
            request.brief,
            k,
            include_domains=opts.include_domains or [],
            exclude_domains=opts.exclude_domains or [],
            max_per_domain=settings.max_urls_per_domain,
            freshness=freshness,
        )
        return [item["url"] for item in preselection.selected][:k]

    def _memory_known_pages(
        self, urls: list[str], *, freshness: Optional[str] = None
    ) -> dict[str, dict]:
        """Pages déjà lues et **encore valides**, par URL, pour le court-circuit.

        Rend des dictionnaires au format de :func:`scrape_urls`
        (``url``/``text``/``title``/``date``), augmentés de
        ``memory_hit_id``/``memory_fetched_at`` : la mémoire rend ici le
        travail qu'une recherche précédent a payé, scrape compris. Fail-open
        par construction (:meth:`SearchMemory.passages_for_urls` ne lève
        jamais) — une mémoire muette redonne le scraping réseau, sans
        dégrader la recherche.
        """
        if self.memory is None or not self.memory.enabled:
            return {}
        hits = self.memory.passages_for_urls(urls, freshness=freshness)
        pages: dict[str, dict] = {}
        for url in urls:
            canon = normalize_url(url or "")
            hit = hits.get(canon)
            if hit is None:
                continue
            pages[url] = {
                "url": url,
                "text": str(getattr(hit, "text", "") or ""),
                "title": str(getattr(hit, "title", "") or ""),
                "date": str(getattr(hit, "published_at", "") or ""),
                "memory_hit_id": getattr(hit, "id", ""),
                "memory_fetched_at": str(getattr(hit, "fetched_at", "") or ""),
            }
        return pages

    async def _scrape_web_hits(
        self,
        request: SearchRequest,
        settings: EffectiveSettings,
        trace: Trace,
        errors: list[PartialError],
        remaining: Callable[[], float],
        all_hits: list[SearchHit],
        *,
        plugin_scraper_hits: Optional[list[SearchHit]] = None,
        plugin_scraper_names: Optional[dict[str, str]] = None,
        synthesis: bool = True,
    ) -> tuple[list[Passage], list[PartialError]]:
        """Select, scrape and normalize candidates for either Web input form.

        ``plugin_scraper_hits`` sont des pages qu'un plugin de cible
        ``scraper`` a **déjà choisies** : elles ne passent ni par sel_LLM ni par
        la réserve, ne comptent ni dans ``max_urls`` ni dans le quota de
        remplacement, et sont lues par un appel ``scrape_urls`` séparé (même
        budget d'étape, mêmes garde-fous) limité à
        :data:`PLUGIN_SCRAPE_QUOTA` URL uniques. Une URL déjà sélectionnée par
        le Web n'est pas relue. ``plugin_scraper_names`` nomme le plugin à
        créditer, par URL normalisée.

        ``synthesis`` dit si un appel sum_LLM suit la lecture : si non
        (``research_raw``), la vague principale dispose de tout le temps restant
        au lieu du seul quota d'étape, puisque rien ne suit.
        """
        opts = request.options
        # réglages du registre d'autorité, résolus une fois pour la recherche :
        # ``prefer_authority`` à la présélection et la langue du premier
        # ensemble (celle de la requête en voie simple)
        authority_mode, authority_country = self.authority_settings(opts)
        page_lang = (
            request.web_queries[0].language
            if request.web_queries
            else (opts.lang or [None])[0]
        )
        # Unpaywall (4.md §4.38) : l'URL d'un DOI devient le lien **libre** du
        # même article, avant le scraping — une page de péage ne rend aucun
        # passage utile. L'enrichissement est borné (quelques DOI, temps
        # restant) et ne lève jamais : au pire, les URL d'origine sont lues.
        all_hits = await self._open_access_urls(request, trace, all_hits, remaining)
        # Mémoire, impasses (étape 4) : une URL en échec **répété** et récent
        # (404, paywall) ne consomme plus ni sélection ni vague de scraping —
        # un seul échec reste une panne passagère et est retenté.
        memory_known: dict[str, dict] = {}
        if self.memory is not None and self.memory.enabled:
            trace.memory.setdefault("enabled", True)
            impasses = self.memory.failed_urls()
            if impasses:
                kept_hits = [h for h in all_hits if h.url not in impasses]
                trace.memory["impasses_skipped"] = len(all_hits) - len(kept_hits)
                all_hits = kept_hits
        sel = self.sel_llm_settings(request)
        llm2 = self.resolve_llm2(request.llm2_name, request.llm2_fallbacks, sel)
        selection_freshness = opts.freshness
        if request.web_queries:
            ranges = {
                group.time_range
                for group in request.web_queries
                if group.time_range != "any"
            }
            selection_freshness = ranges.pop() if len(ranges) == 1 else None
        global_freshness = self._global_freshness(request)
        page_cache_ttl_s = self.config.page_cache_ttl_s
        freshness_ttl = freshness_cache_ttl(global_freshness)
        if freshness_ttl is not None:
            page_cache_ttl_s = (
                min(int(page_cache_ttl_s), freshness_ttl)
                if page_cache_ttl_s
                else freshness_ttl
            )
        # Repli Jina = envoi de l'URL d'une page à un tiers (r.jina.ai). Il ne
        # porte que sur des **pages Web** : `scrape_urls` n'est appelé que par
        # `_scrape_web_hits`, les passages des documents internes venant du
        # backend RAG. Une recherche mixte garde donc le repli pour sa branche
        # Web ; ce qu'un tiers peut corréler, ce sont les URL publiques lues,
        # jamais le contenu ni l'identité des documents internes (4.md §8.2).
        use_jina = bool(settings.use_jina_fallback)
        # requête du lot lu : un PDF est découpé sur les pages qui répondent à
        # la demande (BM25) au lieu des premières du document. C'est la requête
        # du premier ensemble — celle du groupe en voie groupée, la principale
        # en voie simple.
        scrape_query = next(iter(request.queries()), "")

        scrape_kwargs: dict[str, Any] = dict(
            timeout_s=settings.page_timeout_s,
            max_bytes=settings.max_page_bytes,
            user_agent=self.config.user_agent,
            respect_robots=opts.respect_robots,
            passage_chars=settings.passage_chars,
            max_concurrency=self.config.scrape_concurrency,
            jina_base=self.config.jina_reader_base,
            jina_api_key=settings.jina_api_key,
            use_jina_fallback=use_jina,
            page_cache_ttl_s=page_cache_ttl_s,
            robots_cache_ttl_s=self.config.robots_cache_ttl_s,
            use_cache=settings.use_cache,
            query=scrape_query,
        )
        # le scraping est plafonné par le quota de l'étape : une page lente
        # n'emporte plus le budget (les pages déjà lues sont rendues)
        scrape_started = time.monotonic()
        scrape_budget = self._stage_budget(settings, "scrape", remaining)

        def scrape_left() -> float:
            """Temps encore disponible pour lire des pages.

            Avec synthèse, le quota de l'étape est la borne : la synthèse garde
            sa part. Sans synthèse (``research_raw``, ``fast_search``), plus rien
            ne suit la lecture : elle peut prendre tout le temps restant de
            l'échéance au lieu de s'arrêter au quota d'étape — moins
            :data:`SCRAPE_RETURN_MARGIN_S`, pour que la branche rende ses pages
            **avant** l'échéance au lieu de se faire annuler avec elles.
            """
            if not synthesis:
                return max(0.0, remaining() - SCRAPE_RETURN_MARGIN_S)
            return scrape_budget - (time.monotonic() - scrape_started)

        # Scraping spéculatif (4.md §4.29) : le classement par règles ne dépend
        # d'aucun modèle, donc ses premières URL partent **pendant** la
        # présélection sel_LLM — seul étage sérialisé du chemin Web, qui coûtait
        # donc son délai en plus du scraping. Une page n'est gardée que si la
        # sélection retient son URL **parmi celles à scraper** : le pari ne peut
        # pas changer la sélection ni le rôle de la réserve (un remplacement),
        # il ne coûte au pire que des requêtes inutiles.
        speculative = self._speculative_urls(
            all_hits, request, opts, settings, global_freshness
        )
        # Mémoire, pages déjà lues (étape 4) : une URL connue et encore
        # fraîche est servie par le souvenir, pas par le réseau — le critère
        # physique (« zéro requête réseau pour une URL connue valide ») et le
        # critère de fusion (« réponse sourcée quand le web tombe ») restent
        # ainsi deux mécanismes distincts et diagnosticables.
        if self.memory is not None and self.memory.enabled:
            memory_known = self._memory_known_pages(
                speculative, freshness=global_freshness
            )
            speculative = [u for u in speculative if u not in memory_known]
        # le pari ne reçoit qu'une **fraction** du quota de l'étape : il ne peut
        # donc pas laisser la vague principale avec le plancher
        speculative_budget = max(
            SPECULATIVE_MIN_BUDGET_S, scrape_budget * SPECULATIVE_SHARE
        )
        speculative_started = time.monotonic()
        # Une tâche par URL, pas une vague unique : à la fin de la présélection
        # on garde les pages **déjà** lues et on annule celles encore en vol
        # (``await`` plus bas), au lieu d'attendre le budget du pari. Un modèle
        # qui répond en 1,3 s laissait sinon 4 s de lecture s'écouler à ne rien
        # faire, puis la vague principale relisait tout.
        speculative_tasks = [
            asyncio.create_task(
                scrape_urls([url], budget_s=speculative_budget, **scrape_kwargs)
            )
            for url in speculative
        ]

        async def _cancel_speculative() -> None:
            """Annule le pari (échec de la sélection, plus aucune page retenue)."""
            for task in speculative_tasks:
                task.cancel()
            if speculative_tasks:
                await asyncio.gather(*speculative_tasks, return_exceptions=True)

        # présélection sel_LLM (ou repli règles) à partir des seules métadonnées.
        # Le modèle classe ``max_urls + reserve_urls`` URL — les pages lues
        # **plus** la réserve, soit environ une fois et demie les pages lues :
        # sans elles, une recherche à 8 URL rendait 4 pages (4.md §8.2).
        # Délai **effectivement** accordé à sel_LLM (budget du modèle borné par
        # le quota de l'étape) : c'est ce chiffre, et non le réglage nominal,
        # qui explique un repli — il part donc dans la trace.
        ask_llm2 = bool(settings.use_llm2 and llm2 is not None)
        select_started = time.monotonic()
        select_timeout_s = min(
            self._llm_budget(settings.llm2_timeout_s, llm2, remaining),
            self._stage_budget(settings, "select", remaining),
        )
        try:
            selection = await select_urls(
                llm2 if ask_llm2 else None,
                request.brief,
                all_hits,
                settings.max_urls + settings.reserve_urls,
                read_count=settings.max_urls,
                include_domains=opts.include_domains,
                exclude_domains=opts.exclude_domains,
                use_llm2=settings.use_llm2,
                llm2_timeout_s=select_timeout_s,
                freshness=selection_freshness,
                time_ranges=[g.time_range for g in request.web_queries]
                if request.web_queries
                else None,
                max_per_domain=settings.max_urls_per_domain,
                # taille du vivier envoyé à sel_LLM : 4 × k (little) ou
                # 7 × k (medium), choisi dans l'onglet
                llm2_size=opts.llm2_size,
                # preset de sel_LLM : instructions ajoutées devant le prompt et
                # plafond de tokens d'entrée (les candidats en trop sont
                # retirés, les consignes et le schéma JSON restent entiers)
                system_prompt=sel.system_prompt,
                max_input_tokens=sel.max_input_tokens,
                # température du preset pour **cet** appel : le plan de
                # recherche et les variantes de requêtes ne la reçoivent pas
                temperature=sel.temperature,
                # mode ``weighted`` : une phrase de plus demande au modèle de
                # préférer les sources officielles du registre
                prefer_authority=(authority_mode == "weighted"),
            )
        except BaseException:
            # une présélection qui échoue ne doit pas laisser le scraping
            # spéculatif tourner dans le vide
            await _cancel_speculative()
            raise
        trace.urls_selected = [s["url"] for s in selection.selected]
        trace.urls_rejected = selection.rejected
        # durée **réelle** de l'étape, à côté du plafond qu'elle a reçu : sans
        # elle, une trace ne dit pas si la présélection a consommé son quota ou
        # dix fois moins (4.md §4.46)
        trace.stages["select"] = round(time.monotonic() - select_started, 2)
        trace.selection = {
            "route": _selection_route(ask_llm2, selection.used_fallback),
            "used_fallback": bool(selection.used_fallback),
            "timeout_s": round(select_timeout_s, 2),
            # mesures du modèle, à côté de la route : sans elles, un repli ne
            # dit pas *pourquoi* (délai, 429, réponse vide) ni ce que le modèle
            # apportait vraiment (numéros rendus, recouvrement avec les règles)
            "cached": bool(selection.cached),
            "fallback_reason": selection.fallback_reason,
            "model_count": int(selection.model_count),
            "overlap_with_rules": selection.overlap_with_rules,
        }
        # note, type de page et date rendus par sel_LLM : transmis à sum_LLM avec le
        # passage correspondant
        selection_meta = {s["url"]: s for s in selection.selected}
        candidates = [s["url"] for s in selection.selected]
        urls = candidates[: settings.max_urls]
        reserve = candidates[settings.max_urls :]
        # la mémoire étend son court-circuit aux URL retenues et à la
        # réserve : elles ne seront pas téléchargées une seconde fois
        if self.memory is not None and self.memory.enabled:
            memory_known.update(
                self._memory_known_pages(
                    [u for u in urls + reserve if u not in memory_known],
                    freshness=global_freshness,
                )
            )

        # Pages d'un plugin ``scraper`` : le plugin a déjà filtré, elles ne
        # passent donc ni par sel_LLM ni par la réserve. Quota et dédup d'URL
        # avant tout scraping, pour ne pas lire deux fois la même page : une
        # URL de plugin déjà **sélectionnée** (``urls``) ou présente dans la
        # **réserve** (``reserve``) est écartée ici, sinon la réserve la
        # relirait au moment de remplacer une page en échec.
        # ``None`` = appel direct de cette méthode, hors pipeline : les plugins
        # ``scraper`` sont alors chargés et exécutés ici (un appel via
        # ``_run_web`` passe toujours une liste, éventuellement vide).
        if plugin_scraper_hits is None:
            batch = await self._runtime_plugin_batch(
                ("scraper",), request, settings, remaining, errors
            )
            _, plugin_scraper_hits, plugin_scraper_names = self._plugin_inputs_for_web(
                batch, trace
            )
        plugin_urls, plugin_owners, plugin_titles = self._plugin_scrape_urls(
            plugin_scraper_hits, plugin_scraper_names, urls + reserve, trace
        )
        plugin_task = (
            asyncio.create_task(
                scrape_urls(plugin_urls, budget_s=scrape_budget, **scrape_kwargs)
            )
            if plugin_urls
            else None
        )

        if not urls and plugin_task is None:
            await _cancel_speculative()
            return [], errors

        # pages déjà aspirées : celles que la sélection écarte sont abandonnées
        # (leur échec n'intéresse personne, la vague suivante les rejoue si la
        # sélection les retient)
        raw_passages: list[dict] = []
        scrape_errors: list[dict] = []
        skipped_out_of_window: set[str] = set()
        # date moteur par URL, normalisée comme ``hits_by_url`` plus bas : la
        # date de page ne tranche qu'en son absence
        engine_dates = {
            normalize_url(url): meta.get("date")
            for url, meta in selection_meta.items()
        }

        def _keep_scraped_page(page: dict) -> bool:
            """Garde une page lue ; la date de page ne tranche que sans date moteur.

            La date moteur a déjà été validée contre la fenêtre par le filtre
            des hits : quand elle existe (article à jour sous un <meta> de
            première publication), la page est gardée quelle que soit la date
            lue par le scraper. Sans date moteur, une page datée avant la
            fenêtre est écartée et comptée comme manquante pour que la réserve
            en lise une autre ; une page sans date reste admise. L'erreur
            ``out_of_window`` n'est écrite qu'une fois par URL, pas par chunk.
            """
            url = page.get("url", "")
            if engine_dates.get(normalize_url(url)):
                return True
            if (
                global_freshness
                and global_freshness != "any"
                and is_before_time_range(page.get("date"), global_freshness) is True
            ):
                if url not in skipped_out_of_window:
                    skipped_out_of_window.add(url)
                    scrape_errors.append(
                        {
                            "url": url,
                            "error": (
                                f"page datée du {page.get('date')} antérieure à la "
                                f"période {global_freshness}"
                            ),
                            "code": "out_of_window",
                        }
                    )
                return False
            return True

        if speculative_tasks:
            # Aucune attente du budget du pari : à cet instant le modèle a
            # répondu, et chaque seconde passée à attendre une page en vol est
            # prise à la vague principale qui, elle, commence tout de suite.
            # On garde donc les pages **déjà** lues, on annule celles encore en
            # vol (la vague principale les refetche, robots.txt et cache de
            # pages aidant), et la lecture enchaîne.
            speculative_done, speculative_pending = await asyncio.wait(
                speculative_tasks, timeout=0
            )
            for task in speculative_pending:
                task.cancel()
            if speculative_pending:
                await asyncio.gather(*speculative_pending, return_exceptions=True)
            speculative_pages: list[dict] = []
            for task in speculative_done:
                try:
                    pages, _speculative_errors = task.result()
                except BaseException:  # page coupée : la principale la rejoue
                    continue
                speculative_pages.extend(pages)
            logger.info(
                "scraping spéculatif : %d page(s) déjà lue(s) gardée(s), "
                "%d requête(s) en vol annulée(s) après %.1f s de sel_LLM",
                len(speculative_pages),
                len(speculative_pending),
                time.monotonic() - speculative_started,
            )
            raw_passages = [
                p
                for p in speculative_pages
                if p.get("url") in set(urls) and _keep_scraped_page(p)
            ]
        scraped = {p["url"] for p in raw_passages}
        # pages servies par la mémoire : elles comptent comme lues sans avoir
        # été scrapées (le texte a été payé lors d'une recherche précédente)
        served_from_memory: list[str] = []
        for url in urls:
            page = memory_known.get(url)
            if page is not None and url not in scraped and _keep_scraped_page(page):
                raw_passages.append(page)
                scraped.add(url)
                served_from_memory.append(url)
        if served_from_memory:
            trace.memory["urls_from_memory"] = sorted(served_from_memory)
        missing = [
            u
            for u in urls
            if u not in scraped and u not in skipped_out_of_window
        ]
        if missing:
            pages, main_errors = await scrape_urls(
                missing, budget_s=max(1.0, scrape_left()), **scrape_kwargs
            )
            scrape_errors.extend(main_errors)
            raw_passages.extend(p for p in pages if _keep_scraped_page(p))
        scraped = {p["url"] for p in raw_passages}
        [u for u in urls if u not in scraped]
        # la vague de réserve partage le quota de l'étape : elle ne relance pas
        # un budget complet (les deux vagues tenaient chacune leur plafond, donc
        # le scrapping pouvait coûter deux fois l'étape)
        reserve = [u for u in reserve if u not in scraped]
        # Réserve : chaque page **manquante** est remplacée par la suivante de
        # la liste, et on recommence tant que le budget de l'étape de lecture
        # le permet (4.md §8.2). Une seule vague ne suffisait pas : les pages
        # refusées (403, délai, page vide) le sont par lots, et une seconde
        # vague ne repartait jamais quand la première avait épuisé son lot.
        target = min(int(settings.max_urls), len(urls))
        kept_reserve: set[str] = set()
        while reserve:
            read = {p["url"] for p in raw_passages}
            deficit = target - len(read)
            if deficit <= 0:
                break
            left = scrape_left()
            if left < RESERVE_MIN_BUDGET_S:
                logger.info(
                    "réserve arrêtée : %.1f s restantes pour l'étape de lecture "
                    "(%d page(s) manquante(s), %d URL de réserve en attente)",
                    left,
                    deficit,
                    len(reserve),
                )
                break
            reserve_batch = reserve[: min(deficit, len(reserve))]
            reserve = reserve[len(reserve_batch) :]
            logger.info(
                "remplacement de %d page(s) par %d URL de réserve: %s",
                min(deficit, len(reserve_batch)),
                len(reserve_batch),
                reserve_batch,
            )
            reserve_pages, reserve_errors = await scrape_urls(
                reserve_batch, budget_s=left, **scrape_kwargs
            )
            for page in reserve_pages:
                if page["url"] not in kept_reserve and _keep_scraped_page(page):
                    kept_reserve.add(page["url"])
                    raw_passages.append(page)
            scrape_errors.extend(reserve_errors)
            trace.urls_reserve = sorted(kept_reserve)
        # Pages des plugins ``scraper`` : lues en parallèle des pages Web, avec
        # le même budget d'étape ; elles n'entrent ni dans ``max_urls`` ni dans
        # le déficit de la réserve (calculé plus haut sur les seules pages Web).
        plugin_pages: list[dict] = []
        if plugin_task is not None:
            plugin_pages, plugin_errors = await plugin_task
            scrape_errors.extend(plugin_errors)
            plugin_pages = [p for p in plugin_pages if _keep_scraped_page(p)]
        # durée réelle de la lecture, plafond reçu à côté : c'est le seul moyen
        # de voir qu'une étape prend tout le reste de la deadline (4.md §4.46)
        trace.stages["scrape"] = round(time.monotonic() - scrape_started, 2)
        for e in scrape_errors:
            errors.append(
                PartialError(
                    stage="scrape",
                    target=e["url"],
                    error=e["error"],
                    # ``code`` (HTTP 403, timeout…) n'existe pas toujours : il
                    # vient du scraper, qui l'ajoute quand il le connaît
                    code=e.get("code"),
                )
            )
            trace.pages_failed.append(e)
        passages: list[Passage] = []
        hits_by_url = {normalize_url(hit.url): hit for hit in all_hits}
        for i, p in enumerate(raw_passages, start=1):
            info = selection_meta.get(p["url"]) or {}
            hit = hits_by_url.get(normalize_url(p["url"]))
            hit_range = (
                getattr(hit, "time_range", None)
                if hit is not None
                else info.get("time_range")
            )
            memory_meta: Optional[dict] = None
            if p.get("memory_hit_id"):
                # page servie par la mémoire : le marqueur porte les trois
                # contrats (balisage sum_LLM, poids de fusion, anti-boucle à
                # l'écriture) et l'interface peut dire « source connue, non
                # re-fetchée »
                memory_meta = {
                    "hit_id": p["memory_hit_id"],
                    "url": p["url"],
                    "fetched_at": p.get("memory_fetched_at", ""),
                    "published_at": p.get("date", ""),
                }
            page_label = p.get("page_label") or None
            fusion_meta = getattr(hit, "fusion", None) or {}
            provenance = {
                "provider": getattr(hit, "provider", None),
                "engine": getattr(hit, "engine", None),
                "engine_rank": getattr(hit, "engine_rank", None),
                "index_families": list(fusion_meta.get("families") or []),
                "fusion_rank": fusion_meta.get("rank"),
                "fusion_score": fusion_meta.get("score"),
                "corroboration_count": fusion_meta.get("corroboration"),
                # le scraper les ajoute quand il les connaît (PDF paginé,
                # type de contenu) : absents, la provenance le dit
                "content_type": p.get("content_type") or None,
                "page_label": page_label,
                # niveau du registre d'autorité (``None`` si le domaine est
                # inconnu) : le rerank le relit pour pondérer la page
                "authority_tier": getattr(hit, "authority_tier", "") or None,
            }
            # la date retenue est la plus récente des deux (comparées en dates,
            # les formats diffèrent) : la date moteur l'emporte à égalité, et
            # une date de page illisible ne cache pas une date moteur
            page_date = p.get("date")
            engine_date = info.get("date") or engine_dates.get(
                normalize_url(p["url"])
            )
            page_day = parse_date(page_date)
            engine_day = parse_date(engine_date)
            if engine_day is not None and (page_day is None or engine_day >= page_day):
                passage_date, passage_date_source = engine_date, "engine"
            elif page_day is not None:
                passage_date, passage_date_source = page_date, "page"
            elif page_date:
                passage_date, passage_date_source = page_date, "page"
            elif engine_date:
                passage_date, passage_date_source = engine_date, "engine"
            else:
                passage_date, passage_date_source = None, "none"
            passages.append(
                Passage(
                    id=f"w{i}",
                    kind="web",
                    text=p["text"],
                    quote=p["text"][:300],
                    source=p["url"],
                    url=p["url"],
                    title=p.get("title") or "",
                    date=passage_date,
                    date_source=passage_date_source,
                    page_label=page_label,
                    metadata={
                        "selection": {
                            "score": info.get("score"),
                            "page_type": info.get("page_type"),
                            "date": info.get("date"),
                            "reason": info.get("reason", ""),
                            "used_fallback": selection.used_fallback,
                        },
                        "provenance": provenance,
                        **({"time_range": hit_range} if hit_range else {}),
                        **({"memory": memory_meta} if memory_meta else {}),
                    },
                )
            )
        # Les pages de plugin continuent la numérotation ``w…`` (ce sont des
        # pages Web) : aucun identifiant ``x…`` ici, ceux-là sont réservés aux
        # passages fournis par la cible ``llm1``.
        web_urls = {p["url"] for p in raw_passages}
        for p in plugin_pages:
            url = p["url"]
            if url in web_urls:
                # URL déjà lue comme page Web : une seule entrée, provenance Web
                continue
            web_urls.add(url)
            owner = plugin_owners.get(normalize_url(url), "")
            passages.append(
                Passage(
                    id=f"w{len(passages) + 1}",
                    kind="web",
                    text=p["text"],
                    quote=p["text"][:300],
                    source=url,
                    url=url,
                    title=p.get("title") or plugin_titles.get(normalize_url(url), ""),
                    date=p.get("date"),
                    date_source="page" if p.get("date") else "none",
                    metadata={
                        "selection": {
                            "plugin": owner,
                            "reason": "plugin scraper",
                            "used_fallback": False,
                            "score": None,
                            "page_type": guess_page_type(
                                url, authority_country, page_lang
                            ),
                            "date": p.get("date"),
                        },
                        # même convention que la trace (plugin_runtime) : le
                        # plugin nommé, ou « plugin » quand il ne l'est pas
                        "provenance": {
                            "provider": f"plugin:{owner}" if owner else "plugin"
                        },
                    },
                )
            )
        return passages, errors

    # -------------------------------------------------------------- fusion
    def _reranker_for(self, request: SearchRequest):
        """Reranker demandé (nom) ou reranker par défaut de la configuration.

        Le reranking est désactivé par défaut : sans ``options.use_reranker``,
        aucun reranker n'est appelé et les passages restent triés par la fusion
        RRF puis le score BM25 (voir :meth:`_fuse_and_rerank`).
        """
        if not request.options.use_reranker:
            return None
        name = request.options.reranker_name
        if name and self.config.reranker_resolver is not None:
            resolved = self.config.reranker_resolver(name)
            if resolved is not None:
                return resolved
            logger.warning("reranker '%s' introuvable, repli sur le défaut", name)
        return self.config.reranker

    def _fuse_and_rerank(
        self,
        request: SearchRequest,
        settings: EffectiveSettings,
        rag_passages: list[Passage],
        web_passages: list[Passage],
        freshness: Optional[str] = None,
    ) -> list[Passage]:
        # déduplication de contenu cross-source (RAG vs Web), exacte puis
        # approximative (pages copiées : syndication, miroirs)
        allp = dedupe_by_text(rag_passages + web_passages)
        allp = dedupe_near_duplicates(allp)
        # le brief seul décrit l'intention, pas le vocabulaire des pages :
        # brief + mots-clés servent de requête de reranking
        query_hint = request.query_hint()
        reranker = self._reranker_for(request)
        reranked = False
        if reranker is not None:
            try:
                ranked = reranker(query_hint, allp)
                if ranked:
                    allp = ranked
                    reranked = True
            except Exception as e:
                logger.warning("reranker failed: %s", e)
        if not reranked and allp:
            scores = bm25_scores(query_hint, [p.text for p in allp])
            for p, s in zip(allp, scores):
                p.rerank_score = s
        scoring_kind = "reranker" if reranked else "bm25"
        # un score de 0 est un score valide : ne pas le remplacer par le rang
        for i, p in enumerate(allp, start=1):
            p.metadata["scoring"] = {"kind": scoring_kind}
            if not p.rerank_score:
                p.rerank_score = 1.0 / (60 + i)
        for p in allp:
            period = (p.metadata or {}).get("time_range") or (
                freshness if p.kind == "web" else None
            )
            p.rerank_score *= freshness_factor(p.date, period)
        # passages servis par la mémoire : poids délibérément inférieur à une
        # source fraîche (étape 4) — la mémoire comble les trous quand le
        # scraping s'écroule, elle ne domine jamais un web qui répond
        memory_weight = float(getattr(self.config, "memory_fusion_weight", 0.7) or 0)
        if memory_weight and memory_weight != 1.0:
            for p in allp:
                if (p.metadata or {}).get("memory"):
                    p.rerank_score *= memory_weight
        # registre d'autorité : une page Web officielle remonte au rerank, en
        # ``registry`` comme en ``weighted``. La provenance du passage porte le
        # niveau (``None`` pour un domaine inconnu) ; les passages non Web et
        # le mode ``off`` ne sont jamais pondérés.
        authority_mode = self.authority_settings(request.options)[0]
        boosts = RERANK_BOOST.get(authority_mode) or {}
        if boosts:
            for p in allp:
                if p.kind != "web":
                    continue
                provenance = (p.metadata or {}).get("provenance") or {}
                tier = provenance.get("authority_tier") or ""
                p.rerank_score *= boosts.get(tier, 1.0)
        # pénalité commerciale : seulement au rerank, la sélection sel_LLM ne
        # change pas ; le type de page vient de la sélection quand elle l'a
        # fourni, sinon de l'URL (``guess_page_type``). Une page d'affiliation
        # sur un hôte inconnu est reconnue par ses mentions explicites ; les
        # sites du registre (officiel, institutionnel, référence) en sont
        # protégés.
        for p in allp:
            if p.kind != "web":
                continue
            selection = (p.metadata or {}).get("selection") or {}
            page_type = selection.get("page_type") or guess_page_type(
                p.url or p.source or ""
            )
            commercial = page_type == "commercial"
            provenance = (p.metadata or {}).get("provenance") or {}
            if provenance.get("authority_tier") not in (
                "official",
                "institutional",
                "reference",
            ):
                haystack = f"{p.title or ''} {(p.text or '')[:3000]}".lower()
                if (
                    sum(1 for phrase in AFFILIATE_PHRASES if phrase in haystack)
                    >= 2
                ):
                    commercial = True
                    p.metadata["commercial_signal"] = "affiliate_text"
            if commercial:
                p.rerank_score *= COMMERCIAL_PENALTY
        allp.sort(key=lambda p: p.rerank_score, reverse=True)
        # une page très longue ne doit pas remplir tout le contexte
        allp = cap_per_source(
            allp,
            max_per_url=settings.max_passages_per_url,
            max_per_domain=settings.max_passages_per_domain,
        )
        allp = cap_passages(allp, settings.max_passages, settings.max_tokens)
        if authority_mode == "weighted":
            allp = self._promote_official(allp)
        return allp

    @staticmethod
    def _promote_official(passages: list[Passage]) -> list[Passage]:
        """Réserve des places officielles dans les ``TOP_N`` premières (``weighted``).

        Quand le vivier contient des pages officielles, ``min_official``
        d'entre elles figurent dans les ``k`` premières. Une page officielle
        classée au-delà de ``k`` prend la place de la moins bien classée des
        non-officielles du top ``k`` (les ordres relatifs ne changent pas), à
        condition que son score atteigne 20 % du plus faible score du top
        ``k`` : une page officielle hors sujet ne remonte pas. Sans candidat
        éligible, rien ne bouge.
        """
        rule = TOP_N.get("weighted") or {}
        k = min(int(rule.get("k") or 0), len(passages))
        needed = int(rule.get("min_official") or 0)
        if k <= 0 or needed <= 0:
            return passages

        def tier(p: Passage) -> str:
            provenance = (p.metadata or {}).get("provenance") or {}
            return provenance.get("authority_tier") or ""

        present = sum(1 for p in passages[:k] if tier(p) == "official")
        if present >= needed:
            return passages
        floor = 0.2 * min((p.rerank_score or 0.0) for p in passages[:k])
        # candidats au-delà de k, du meilleur au moins bon
        candidates = [
            index
            for index in sorted(
                range(k, len(passages)),
                key=lambda i: passages[i].rerank_score or 0.0,
                reverse=True,
            )
            if tier(passages[index]) == "official"
            and (passages[index].rerank_score or 0.0) >= floor
        ]
        # victimes : les non-officielles du top k, de la moins bien classée
        victims = [
            index
            for index in range(k - 1, -1, -1)
            if tier(passages[index]) != "official"
        ]
        promoted = list(passages)
        for victim, candidate in zip(victims, candidates):
            promoted[victim], promoted[candidate] = (
                promoted[candidate],
                promoted[victim],
            )
            present += 1
            if present >= needed:
                break
        return promoted

    # ------------------------------------------------------- synthèse sum_LLM
    async def _synthesize(
        self,
        request: SearchRequest,
        settings: EffectiveSettings,
        passages: list[Passage],
        errors: list[PartialError],
        trace: Trace,
        remaining: Callable[[], float],
    ) -> tuple[str, list[Claim], list[Contradiction], list[str], FollowUpPlan]:
        llm1 = self.config.llm1
        if request.llm1_name and self.config.llm_resolver is not None:
            llm1 = (
                self.config.llm_resolver(
                    request.llm1_name, "llm1", request.llm1_fallbacks
                )
                or llm1
            )
        if llm1 is None:
            answer = "No sum_LLM is configured; here are the most relevant passages."
            trace.tokens = {"llm1_configured": False}
            return answer, [], [], ["sum_LLM is not configured"], FollowUpPlan()
        # budget sum_LLM : plafond configuré (+ un pas par repli disponible),
        # réduit au temps restant de la deadline
        attempts = attempts_of(llm1)
        budget = self._llm_budget(settings.llm1_timeout_s, llm1, remaining)
        # Second tour : c'est sum_LLM qui juge la couverture du brief et écrit
        # les ensembles de mots-clés — même appel, donc aucun coût de latence.
        # Le réglage d'usage décide du **nombre** d'ensembles demandés.
        mode = self.quota_mode(request.options)
        followup_max = self.second_pass_sets(request, settings, mode)
        try:
            parsed = await synthesize(
                llm1,
                request.brief,
                passages,
                output=request.options.output,
                timeout_s=budget,
                next_sets=followup_max,
                quota_mode=mode,
            )
        except Exception as e:
            # un TimeoutError n'a pas de texte : sans ce repli sur le nom de la
            # classe, l'échec s'affichait « synthèse sum_LLM en échec: » (vide) et
            # passait pour un bug silencieux au lieu d'un dépassement de délai.
            # ``asyncio.TimeoutError`` n'est pas le ``TimeoutError`` intégré
            # avant Python 3.11 : les deux doivent être reconnus.
            reason = str(e).strip() or type(e).__name__
            if isinstance(e, _TIMEOUT_ERRORS):
                reason = (
                    f"synthesis timeout exceeded ({budget:g} s for "
                    f"{attempts} model(s))"
                )
            errors.append(
                PartialError(stage="synthesis", target="sum_LLM", error=reason)
            )
            return "", [], [], ["synthèse sum_LLM en échec: " + reason], FollowUpPlan()
        claims, contradictions, missing = to_claims(parsed, passages)
        followup = followup_plan(parsed, followup_max)
        answer = parsed.get("answer", "")

        input_chars = sum(len(p.text) for p in passages) + len(request.brief)
        trace.tokens = {
            "llm1_input_chars": input_chars,
            "llm1_input_tokens_est": input_chars // 4,
        }

        # vérification des citations : **chaque phrase probante** de
        # l'affirmation doit être étayée par un passage cité (l'ancien test ne
        # regardait que les 200 premiers caractères). Un passage n'est marqué
        # vérifié que s'il apporte réellement un segment de preuve : l'id fourni
        # par le modèle ne suffit pas.
        #
        # ``Passage.verified`` reste ``None`` tant qu'aucun contrôle n'a lieu :
        # un ``false`` y affirmait un rejet alors que rien n'avait été vérifié
        # (voie brute ``research_raw``, ``fast_search``). Les passages sont donc
        # tranchés **en fin de boucle**, et seulement si
        # ``verify_citations`` a été demandé.
        by_id = {p.id: p for p in passages}
        verified_ids: set[str] = set()
        verifier = self.config.claim_verifier
        use_semantic = (
            request.options.verify_citations
            and request.options.semantic_verify
            and verifier is not None
        )
        for claim in claims:
            verified = False
            cited = [by_id[pid] for pid in claim.evidence if pid in by_id]
            supporting_ids = {
                p.id for p in cited if supported_segments(claim.text, p.text)
            }
            if cited:
                verified = verify_claim(
                    claim.text, [p.text for p in cited], threshold=0.6
                )
            unverified_passages = [p for p in cited if p.id not in supporting_ids]
            # repli sémantique : le test lexical échoue sur les paraphrases
            # correctes — un LLM juge tranche sur les passages non confirmés
            if not verified and use_semantic:
                for p in unverified_passages[:3]:
                    try:
                        raw = await call_llm(
                            verifier,
                            build_verifier_prompt(claim.text, p.text),
                            timeout_s=min(
                                self.config.verifier_timeout_s,
                                max(1.0, remaining()),
                            ),
                        )
                    except Exception as e:
                        logger.info("claim verifier failed: %s", e)
                        break
                    if parse_verifier_verdict(raw or "") is True:
                        supporting_ids.add(p.id)
                        verified = True
                        break
            # Les ids cités par le modèle ne sont pas des preuves en soi : on ne
            # garde que ceux qui ont réellement contribué au verdict.
            claim.evidence = [pid for pid in claim.evidence if pid in supporting_ids]
            verified_ids |= supporting_ids
            claim.verified = verified
            if not cited:
                claim.verification = "uncheckable"
            elif verified:
                claim.verification = "verified"
            elif request.options.verify_citations:
                claim.verification = "unverified"
            else:
                claim.verification = "not_checked"
            if (
                request.options.verify_citations
                and request.options.strict_citations
                and not verified
            ):
                missing.append(
                    f"Affirmation non vérifiable dans ses sources : {claim.text[:120]}"
                )
        # verdict par passage : ``true`` s'il étaye une affirmation vérifiée,
        # ``false`` si le contrôle a eu lieu sans le retenir, ``null`` si aucun
        # contrôle n'a été demandé.
        if request.options.verify_citations:
            for passage in passages:
                passage.verified = passage.id in verified_ids
        # mode strict : seules les affirmations vérifiées sont présentées. Le
        # texte de sum_LLM est donc réécrit à partir d'elles : une phrase non
        # rattachée à une claim n'est pas vérifiable, et la laisser en place
        # afficherait dans la réponse ce que le tableau vient de rejeter.
        if request.options.verify_citations and request.options.strict_citations:
            kept = [c for c in claims if c.verified]
            kept_ids = {pid for claim in kept for pid in claim.evidence if pid in by_id}
            answer = _render_verified_answer(kept, kept_ids)
            trace.tokens["strict_answer"] = {
                "claims_dropped": len(claims) - len(kept),
                "claims_kept": len(kept),
            }
            claims = kept
        trace.tokens["llm1_output_chars"] = len(answer)
        if followup_max:
            trace.tokens["coverage"] = {
                "sufficient": followup.sufficient,
                "next_sets": len(followup.sets),
            }
        return answer, claims, contradictions, missing, followup

    # ------------------------------------------------------------- public
    async def _run_bounded(self, fn, timeout_s: float, *args, **kwargs):
        """Exécute ``fn`` dans un thread sans dépasser ``timeout_s``.

        ``asyncio.wait_for(asyncio.to_thread(...))`` attendrait la fin du thread
        (une fonction bloquante n'est pas interruptible) : à l'expiration on
        abandonne la tâche et le thread se termine en arrière-plan.
        """
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            _SYNC_POOL, functools.partial(fn, *args, **kwargs)
        )
        done, _pending = await asyncio.wait({future}, timeout=timeout_s)
        if not done:
            future.cancel()
            raise asyncio.TimeoutError()
        return future.result()

    # ------------------------------------------------------------- mémoire
    async def _memory_recall(
        self,
        request: SearchRequest,
        trace: Trace,
        remaining: Callable[[], float],
    ) -> list:
        """Rappel des souvenirs sur le brief, borné et fail-open.

        Le budget est le sien (``MEMORY_RECALL_BUDGET_MS``, 200 ms par
        défaut), plafonné par le temps restant de la recherche : le rappel
        court **en parallèle** du RAG et du Web, il ne doit pas retarder la
        réponse. Un échec (base indisponible, délai) laisse la trace dire
        « mémoire silencieuse » au lieu de casser la recherche.
        """
        if self.memory is None or not self.memory.enabled:
            return []
        t0 = time.monotonic()
        budget_s = max(
            0.05,
            min(remaining(), float(self.config.memory_recall_budget_ms) / 1000.0),
        )
        brief = (request.brief or "")[
            : max(1, int(self.config.memory_recall_brief_chars))
        ]
        try:
            hits = await self._run_bounded(
                self.memory.recall,
                budget_s,
                brief,
                freshness=self._global_freshness(request),
            )
        except Exception as e:
            logger.info("rappel mémoire en échec: %s", e)
            hits = []
        trace.memory.update(
            {
                "enabled": True,
                "recall_ms": round((time.monotonic() - t0) * 1000, 1),
                "hits": len(hits),
            }
        )
        return list(hits)

    def _memory_passages(self, hits: list) -> list[Passage]:
        """Souvenirs du rappel en passages Web marqués ``memory``.

        Ils gardent leur URL et leur citation exacte : la vérification
        lexicale des citations continue de fonctionner contre le texte
        stocké. Le marqueur ``metadata["memory"]`` porte trois contrats —
        balisage ``<memory_source>`` côté sum_LLM (llm1), poids réduit dans
        la fusion, et **exclusion de l'écriture** (un rappel ne doit pas se
        réécrire à chaque recherche).
        """
        passages: list[Passage] = []
        for i, hit in enumerate(hits, start=1):
            text = str(getattr(hit, "text", "") or "")
            if not text.strip():
                continue
            url = str(getattr(hit, "url", "") or "")
            passages.append(
                Passage(
                    id=f"m{i}",
                    kind="web",
                    text=text,
                    quote=str(getattr(hit, "quote", "") or text[:300]),
                    source=url or "mémoire de recherche",
                    url=url or None,
                    title=str(getattr(hit, "title", "") or ""),
                    date=str(getattr(hit, "published_at", "") or "") or None,
                    date_source=(
                        "page" if getattr(hit, "published_at", None) else "none"
                    ),
                    metadata={
                        "memory": {
                            "hit_id": getattr(hit, "id", ""),
                            "url": url,
                            "fetched_at": str(getattr(hit, "fetched_at", "") or ""),
                            "published_at": str(
                                getattr(hit, "published_at", "") or ""
                            ),
                            "score": getattr(hit, "score", 0.0),
                        },
                        "selection": {
                            "page_type": "memory",
                            "reason": "souvenir d'une recherche précédente",
                            "used_fallback": False,
                            "score": None,
                            "date": str(getattr(hit, "published_at", "") or ""),
                        },
                        "provenance": {"provider": "memory"},
                    },
                )
            )
        return passages

    def _memory_after(self, result: SearchResult, *, raw: bool) -> None:
        """Écrit la recherche finie en mémoire (après la réponse, jamais bloquant)."""
        if self.memory is None or not self.memory.enabled:
            return
        try:
            info = self.memory.after_research(result, raw=raw)
            result.trace.memory["wrote"] = info
        except Exception as e:  # noqa: BLE001 - la mémoire ne casse jamais la réponse
            logger.info("écriture mémoire impossible: %s", e)

    async def _retrieve(
        self,
        request: SearchRequest,
        settings: EffectiveSettings,
        trace: Trace,
        errors: list[PartialError],
        remaining: Callable[[], float],
        *,
        search_id: str = "",
        synthesis: bool = True,
    ) -> list[Passage]:
        """Branches RAG + Web + plugins en parallèle, puis fusion/reranking.

        Phase commune à :meth:`research` (qui poursuit par la synthèse sum_LLM)
        et :meth:`research_raw` (qui s'arrête là et renvoie les passages).
        ``synthesis=False`` (chemin brut) dit au scraping que rien ne suit :
        il peut alors consommer le temps restant de l'échéance.

        Les plugins de pipeline sont chargés **à chaque recherche** (aucun
        cache : l'environnement et les dossiers sont relus) puis exécutés dans
        une troisième branche, en parallèle du RAG et du Web. Les plugins
        ``llm2``/``scraper`` sont liés au chemin Web : la branche Web attend
        leur sortie juste avant la fusion RRF (elle court donc pendant les
        appels aux fournisseurs), tandis que ``llm1``/``output`` n'attendent
        personne. Une branche qui échoue ou est interrompue ne fait perdre ni
        les autres ni la recherche.
        """
        # sorties de plugins de la dernière recherche : réinitialisées ici,
        # comme ``last_trace``, pour qu'une recherche sans plugin n'hérite pas
        # des données de la précédente
        self.plugin_runtime.reset_search_state()

        # Pas d'ensemble chinois automatique : un groupe non demandé coûte
        # un appel sel_LLM, un crédit Baidu et du temps. Le canal chinois ne
        # sert que les groupes explicitement fournis par l'appelant.
        async def _branch(stage: str, coro):
            t0 = time.monotonic()
            try:
                return await coro
            finally:
                trace.stages[stage] = round(time.monotonic() - t0, 2)

        # Le chargement des plugins part **avec** le RAG et le Web, pas avant :
        # il lit l'environnement et le disque (jusqu'à PLUGIN_LOAD_TIMEOUT_S)
        # et ne doit pas prélever ce temps sur le début de la recherche. Une
        # seule lecture par recherche : les deux groupes attendent cette tâche,
        # et le chemin Web ne charge jamais les plugins lui-même.
        load_task: asyncio.Task = asyncio.create_task(
            self.plugin_runtime.active_plugins(request, remaining, errors)
        )

        # Deux groupes de plugins : ceux qui alimentent le chemin Web
        # (``llm2``/``scraper``, dont les hits sont joints avant le RRF) et les
        # autres (``llm1``/``output``), qui n'attendent personne. Les séparer
        # évite qu'un plugin ``llm1`` lent retarde le scraping Web.
        async def _run_plugin_group(targets: tuple[str, ...]) -> _PluginBatch:
            plugins = [
                plugin
                for plugin in await load_task
                if getattr(plugin, "target", "") in targets
            ]
            if not plugins:
                return _PluginBatch()
            outputs = await self._run_plugins(
                plugins, request, settings, remaining, search_id, errors
            )
            return self._plugin_batch_for(plugins, outputs)

        web_plugin_task = asyncio.create_task(_run_plugin_group(("llm2", "scraper")))
        plugin_task = asyncio.create_task(_run_plugin_group(("llm1", "output")))

        # Branche mémoire (Mémoire/12.md, étape 4) : rappel sur le brief, en
        # parallèle du RAG et du Web. Budget propre (200 ms par défaut) et
        # fail-open : un rappel lent ou en échec vaut une mémoire vide, la
        # recherche ne l'attend jamais.
        memory_task: Optional[asyncio.Task] = None
        if self.memory is not None and self.memory.enabled:
            memory_task = asyncio.create_task(
                _branch("memory", self._memory_recall(request, trace, remaining))
            )

        rag_task = asyncio.create_task(
            _branch("rag", self._run_rag(request, settings, trace))
        )
        # le chemin Web reçoit la **tâche** des plugins ``llm2``/``scraper``
        # (pas leur résultat) : ils courent pendant les appels aux
        # fournisseurs, et leurs hits sont joints juste avant la fusion RRF.
        # Elle est transmise **toujours**, même vide : hors ``_retrieve``, seul
        # un appel direct explicite fait charger les plugins par le chemin Web.
        web_task = asyncio.create_task(
            _branch(
                "web",
                (
                    self._run_grouped_web(
                        request,
                        settings,
                        trace,
                        remaining,
                        plugin_outputs=web_plugin_task,
                        synthesis=synthesis,
                    )
                    if request.web_queries
                    else self._run_web(
                        request,
                        settings,
                        trace,
                        remaining,
                        plugin_outputs=web_plugin_task,
                        synthesis=synthesis,
                    )
                ),
            )
        )
        # Parallel (4.md §4.43) : une branche à part, comme le RAG et le Web.
        # Ses extraits ne passent ni par la présélection ni par le scraping ;
        # ils rejoignent le corpus (synthèse) ou le bloc de la réponse (fast).
        parallel_task = asyncio.create_task(
            _branch(
                PARALLEL_PROVIDER,
                self._run_parallel(
                    request,
                    settings,
                    trace,
                    errors,
                    remaining,
                    search_id=search_id,
                    synthesis=synthesis,
                ),
            )
        )
        tasks = {rag_task, web_task, plugin_task, parallel_task}
        if memory_task is not None:
            tasks.add(memory_task)
        done, pending = await asyncio.wait(tasks, timeout=remaining())

        # une branche interrompue ne doit pas faire perdre l'autre : ce qui est
        # terminé est conservé (avant, l'échéance rendait 0 passage des deux
        # côtés, y compris le RAG déjà prêt)
        collected: dict[str, tuple[list[Passage], list[PartialError]]] = {}
        for stage, task in (
            ("rag", rag_task),
            ("web", web_task),
            (PARALLEL_PROVIDER, parallel_task),
        ):
            if task in done and not task.cancelled():
                try:
                    collected[stage] = task.result()
                except Exception as e:
                    collected[stage] = (
                        [],
                        [
                            PartialError(
                                stage=stage,
                                target="",
                                error=str(e) or e.__class__.__name__,
                            )
                        ],
                    )
            else:
                errors.append(
                    PartialError(
                        stage="retrieval",
                        target=stage,
                        error=(
                            "étape interrompue à l'échéance "
                            f"({settings.deadline_s:g} s)"
                        ),
                    )
                )
        plugin_batch = _PluginBatch()
        if plugin_task in done and not plugin_task.cancelled():
            try:
                plugin_batch = plugin_task.result()
            except Exception as e:
                errors.append(
                    PartialError(
                        stage="plugin",
                        target="plugins",
                        error=_plugin_error_text(e),
                    )
                )
        else:
            errors.append(
                PartialError(
                    stage="retrieval",
                    target="plugins",
                    error=(
                        "branche de plugins interrompue à l'échéance "
                        f"({settings.deadline_s:g} s)"
                    ),
                )
            )
        if pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        for subtask in (web_plugin_task, plugin_task):
            # une branche annulée laisse ses groupes de plugins sans lecteur :
            # ils ne doivent pas rester en vol
            if not subtask.done():
                subtask.cancel()
                await asyncio.gather(subtask, return_exceptions=True)
        if not load_task.done():
            # les deux groupes annulés n'attendent plus le chargement
            load_task.cancel()
            await asyncio.gather(load_task, return_exceptions=True)

        (rag_p, rag_e) = collected.get("rag", ([], []))
        (web_p, web_e) = collected.get("web", ([], []))
        (parallel_p, parallel_e) = collected.get(PARALLEL_PROVIDER, ([], []))
        errors.extend(rag_e)
        errors.extend(web_e)
        errors.extend(parallel_e)
        # extraits de Parallel : ce sont des passages ``web``, donc la
        # numérotation continue celle des pages lues (aucun ``x…`` : ceux-là
        # restent aux plugins ``llm1``)
        for offset, passage in enumerate(parallel_p, start=len(web_p) + 1):
            passage.id = f"w{offset}"

        # passages ``llm1`` : joints aux passages Web **avant** la fusion, qui
        # déduplique déjà le texte entre sources
        plugin_p = self.plugin_runtime.passages(plugin_batch, settings)
        # indexé par recherche : deux recherches simultanées sur la même
        # instance ne mélangent pas leurs données de plugins ``output``
        self.plugin_runtime.store_outputs(search_id, plugin_batch, MAX_TRACKED_SEARCHES)

        # souvenirs du rappel : des passages Web déjà lus, marqués ``memory``
        # (poids de fusion réduit, balisage ``<memory_source`` côté sum_LLM,
        # jamais réécrits en mémoire — anti-boucle)
        memory_hits: list = []
        if memory_task is not None:
            if memory_task in done and not memory_task.cancelled():
                try:
                    memory_hits = memory_task.result()
                except Exception as e:
                    logger.info("rappel mémoire en échec: %s", e)
            memory_hits = memory_hits or []
        memory_p = self._memory_passages(memory_hits)

        # publication **anticipée** des passages collectés : si le reranking est
        # coupé ou si l'appelant MCP atteint sa garde dure, « ce qui a été
        # trouvé » reste lisible (``passages_for`` / ``last_passages``) au lieu
        # d'une réponse vide. Les passages finaux, eux, écrasent cette entrée.
        if search_id:
            self.register_passages(
                search_id, rag_p + web_p + parallel_p + plugin_p + memory_p
            )

        # le reranking a son propre budget : il ne doit pas manger la synthèse
        try:
            return await self._run_bounded(
                self._fuse_and_rerank,
                remaining(),
                request,
                settings,
                rag_p,
                web_p + parallel_p + plugin_p + memory_p,
                freshness=self._global_freshness(request),
            )
        except asyncio.TimeoutError:
            errors.append(
                PartialError(stage="rerank", target="", error="deadline dépassée")
            )
            trace.stages.setdefault("rerank", round(remaining(), 2))
            # le reranking est coupé : les passages déjà lus valent mieux que rien
            return list(self._searches.get(search_id, {}).values())

    async def research_raw(self, request: SearchRequest) -> SearchResult:
        """Recherche sans synthèse sum_LLM : les passages retenus sont la réponse.

        Même récupération que :meth:`research` (RAG + Web, fusion, reranking),
        mais **aucun appel à sum_LLM** et pas de second pass : ``answer`` est la
        liste textuelle des résultats (titre, source, extrait) construite sans
        LLM, et ``passages`` contient les extraits complets, enregistrés sous
        ``search_id`` pour ``get_source``. Seul sel_LLM peut intervenir (variantes
        de requêtes, présélection d'URL) si ``use_llm2`` est vrai.
        """
        start = time.monotonic()
        profile = self.config.profile_settings(request.profile)
        settings = effective_settings(request, profile, self.config)
        trace = Trace(queries=[])
        self.last_trace = trace
        errors: list[PartialError] = []
        search_id = uuid.uuid4().hex[:12]
        usage_before = usage.snapshot()

        def _remaining() -> float:
            return max(1.0, settings.deadline_s - (time.monotonic() - start))

        passages = await self._retrieve(
            request,
            settings,
            trace,
            errors,
            _remaining,
            search_id=search_id,
            synthesis=False,
        )
        trace.duration_s = round(time.monotonic() - start, 2)
        trace.tokens = {"synthesis": "skipped (raw)"}
        self.register_passages(search_id, passages)
        parallel_results = self._prune_parallel_block(
            self.parallel_results_for(search_id), passages
        )
        result = SearchResult(
            search_id=search_id,
            answer=_format_raw_answer(request.brief, passages, errors),
            passages=passages,
            partial_errors=errors,
            plugin_results=self._plugin_results_for(search_id),
            parallel_results=parallel_results,
            trace=trace,
            request={
                "profile": request.profile,
                "sources": request.sources,
                "collections": request.collections,
                "keyword_sets": request.keyword_sets,
                "web_queries": [q.model_dump() for q in request.web_queries],
                "llm2_name": request.llm2_name,
                "raw": True,
                "settings": {
                    "max_urls": settings.max_urls,
                    "max_passages": settings.max_passages,
                    "deadline_s": settings.deadline_s,
                    "results_per_query": settings.results_per_query,
                    "query_variants": settings.query_variants,
                    "rag_top_k": settings.rag_top_k,
                },
            },
        )
        # chemin brut : top-N final en mémoire, cited_count = 0 (correction 2)
        self._memory_after(result, raw=True)
        self.record_search(
            result,
            request=request,
            profile=resolve_profile(str(request.profile or "")),
            provider_calls=usage.delta(usage_before, usage.snapshot()),
        )
        return result

    async def _second_pass_plan(
        self,
        request: SearchRequest,
        settings: EffectiveSettings,
        missing: list[str],
        coverage: FollowUpPlan,
        mode: str,
        remaining: Callable[[], float],
    ) -> tuple[list[WebQuery], list[list[str]], str]:
        """Ensembles du second tour : ceux de sum_LLM, sinon ceux de sel_LLM.

        Rend ``(web_queries, keyword_sets, origine)``. Trois cas, dans l'ordre :

        1. **sum_LLM a jugé le brief non couvert et a écrit des ensembles** : ils
           partent tels quels (langue et catégorie comprises), donc par la voie
           groupée — c'est elle qui applique le routage langue × catégorie ;
        2. **sum_LLM a jugé le brief couvert** : aucun second tour. C'est le
           point de la demande : la recherche s'arrête quand la réponse suffit,
           au lieu de relancer un tour sur des manques de forme ;
        3. **sum_LLM ne s'est pas prononcé** (sortie d'une version antérieure,
           JSON tronqué) : comportement historique — les ``missing`` passent à
           sel_LLM (:meth:`_followup_sets`), avec repli déterministe.

        Le **réglage d'usage** borne le nombre d'ensembles : ``light`` garde tout
        ce que sum_LLM a écrit (le quota est loin), ``frequent`` n'en garde que
        :data:`SECOND_PASS_SETS_FREQUENT` — les autres ne sont pas utilisés, et
        l'appelant les sert sans aucun fournisseur à quota.
        """
        max_sets = (
            SECOND_PASS_SETS_FREQUENT if mode == "frequent" else SECOND_PASS_SETS_LIGHT
        )
        if coverage.wants_more:
            return coverage.sets[:max_sets], [], "sum_LLM"
        if coverage.sufficient is True:
            logger.info(
                "second tour : sum_LLM juge le brief couvert, aucun second tour"
            )
            return [], [], "sum_LLM brief couvert"
        sets = await self._followup_sets(request, settings, missing, remaining)
        return [], sets[:max_sets], "sel_LLM"

    async def _followup_sets(
        self,
        request: SearchRequest,
        settings: EffectiveSettings,
        missing: list[str],
        remaining: Callable[[], float],
    ) -> list[list[str]]:
        """Requêtes du second tour (profil ``long``), déduites des ``missing``.

        Les manques sont des phrases : « il manque le coût de X », pas une
        requête. sel_LLM — déjà résolu pour la présélection — les reformule en 2 à
        3 requêtes ciblées, chacune devenant un ensemble d'un seul terme (une
        expression, transmise telle quelle au moteur). Sans sel_LLM (désactivé,
        absent, JSON illisible ou délai dépassé), l'heuristique d'origine
        s'applique : les huit premiers mots de chaque manque.
        """
        llm2 = self.resolve_llm2(
            request.llm2_name, request.llm2_fallbacks, self.sel_llm_settings(request)
        )
        if settings.use_llm2 and llm2 is not None:
            try:
                queries = await queries_for_gaps(
                    llm2,
                    request.brief,
                    missing,
                    3,
                    # l'appel ne doit pas manger le second tour qu'il prépare
                    timeout_s=min(
                        self._llm_budget(settings.llm2_timeout_s, llm2, remaining),
                        max(1.0, remaining() - 5.0),
                    ),
                )
            except Exception as e:  # pragma: no cover - queries_for_gaps replie
                logger.info("requêtes de suivi sel_LLM indisponibles: %s", e)
                queries = []
            if queries:
                logger.info("second tour (deep) : requêtes sel_LLM %s", queries)
                return [[q] for q in queries]
            logger.info("second tour (deep) : repli heuristique sur les manques")
        return _heuristic_followup_sets(missing)

    async def research(self, request: SearchRequest) -> SearchResult:
        """Exécute une recherche unifiée (async).

        ``deadline_s`` borne l'ensemble des étapes (récupération, reranking,
        synthèse) : chaque étape ne reçoit que le temps restant. Un profil qui
        ne synthétise pas (``synthesize: False``, c'est-à-dire ``fast_search``)
        est exécuté par :meth:`research_raw` : sum_LLM n'est pas appelé.
        """
        profile = self.config.profile_settings(request.profile)
        if not profile.get("synthesize", True):
            return await self.research_raw(request)
        start = time.monotonic()
        settings = effective_settings(request, profile, self.config)
        deadline = settings.deadline_s
        trace = Trace(queries=[])
        self.last_trace = trace
        errors: list[PartialError] = []
        search_id = uuid.uuid4().hex[:12]
        # compteurs de fournisseurs avant la recherche : le journal ne garde que
        # les appels réellement partis pendant cette recherche (usage.snapshot)
        usage_before = usage.snapshot()

        def _remaining() -> float:
            return max(1.0, deadline - (time.monotonic() - start))

        passages = await self._retrieve(
            request, settings, trace, errors, _remaining, search_id=search_id
        )

        # la synthèse est bornée par le temps restant (asynchrone natif :
        # annulable, contrairement à un thread bloqué) ; en cas de
        # dépassement, les passages déjà retenus sont quand même renvoyés
        try:
            answer, claims, contradictions, missing, coverage = await asyncio.wait_for(
                self._synthesize(
                    request, settings, passages, errors, trace, _remaining
                ),
                timeout=_remaining(),
            )
        except asyncio.TimeoutError:
            errors.append(
                PartialError(
                    stage="synthesis", target="sum_LLM", error="deadline dépassée"
                )
            )
            answer, claims, contradictions = "", [], []
            missing = ["synthèse interrompue : délai global dépassé"]
            coverage = FollowUpPlan()

        # Second tour : sum_LLM a dit s'il avait assez d'informations pour le
        # brief et, sinon, a écrit les ensembles de mots-clés (4.md §4.34).
        # Repli : les manques repartent chez sel_LLM, comme avant.
        second_pass: dict = {}
        # instantané du premier tour : la seconde synthèse réinitialise
        # ``trace.tokens`` (et remplace la réponse), donc sans cette copie le
        # journal ne dirait plus ce que le premier tour avait trouvé — ni si le
        # second a apporté quoi que ce soit
        first_pass = {
            "stages": dict(trace.stages),
            "tokens": {
                key: trace.tokens[key]
                for key in ("llm1_input_tokens_est", "coverage", "strict_answer")
                if key in trace.tokens
            },
            "claims_total": len(claims),
            "claims_verified": sum(
                1 for claim in claims if claim.verification == "verified"
            ),
            "missing": len(missing),
            "duration_s": round(time.monotonic() - start, 2),
        }
        if settings.second_pass and "web" in request.sources and _remaining() > 10.0:
            mode = self.quota_mode(request.options)
            web_queries, followup_sets, origin = await self._second_pass_plan(
                request, settings, missing, coverage, mode, _remaining
            )
            if web_queries or followup_sets:
                logger.info(
                    "second tour (%s, usage %s) : %s",
                    origin,
                    mode,
                    [q.query for q in web_queries] or followup_sets,
                )
                followup = request.model_copy(
                    update={
                        "keyword_sets": followup_sets
                        or [q.keywords for q in web_queries],
                        "web_queries": web_queries,
                        "sources": ["web"],
                        "options": request.options.model_copy(
                            update={
                                "query_variants": 0,
                                # mode « fréquente » : le second tour ne consomme
                                # aucun quota, il cherche avec SearXNG et
                                # LangSearch seulement
                                "paid_web": mode != "frequent",
                            }
                        ),
                    }
                )
                # les réglages sont recalculés pour la requête de suivi :
                # réutiliser ceux du premier tour rejouait ses variantes sel_LLM
                # (le `query_variants=0` de la requête n'était jamais lu)
                followup_settings = effective_settings(followup, profile, self.config)
                # la voie groupée est celle qui applique le routage
                # langue × catégorie (un moteur SearXNG et une API par ensemble)
                runner = self._run_grouped_web if web_queries else self._run_web
                t0_second = time.monotonic()
                # le second tour réaffecte ``trace.providers`` dans les deux
                # chemins Web : les fournisseurs du premier tour (dont
                # ``plugin:<nom>``) sont mémorisés pour être rétablis ensuite
                providers_first_pass = list(trace.providers)
                try:
                    # second tour **sans plugin** : le contexte empêche le
                    # chemin Web de recharger les plugins quand il est appelé
                    # sans ``plugin_outputs`` (premier tour uniquement)
                    with self.plugin_runtime.suppress_direct_load():
                        web_p2, web_e2 = await asyncio.wait_for(
                            runner(followup, followup_settings, trace, _remaining),
                            timeout=_remaining(),
                        )
                except asyncio.TimeoutError:
                    web_p2, web_e2 = [], []
                # union sans doublon, dans l'ordre : premier tour, puis ce que
                # le second a ajouté — un plugin ``llm2`` du premier tour
                # reste donc nommé dans la trace finale
                trace.providers = providers_first_pass + [
                    provider
                    for provider in trace.providers
                    if provider not in providers_first_pass
                ]
                errors.extend(web_e2)
                # la trace est écrite à la fin : la seconde synthèse réinitialise
                # ``trace.tokens``, ce qui effacerait cette ligne
                second_pass = {
                    "origin": origin,
                    "mode": mode,
                    "sets": len(web_queries) or len(followup_sets),
                    "paid_web": mode != "frequent",
                }
                if web_p2:
                    try:
                        passages = await self._run_bounded(
                            self._fuse_and_rerank,
                            _remaining(),
                            request,
                            settings,
                            passages,
                            web_p2,
                            freshness=self._global_freshness(request),
                        )
                    except asyncio.TimeoutError:
                        pass
                    try:
                        (
                            answer,
                            claims,
                            contradictions,
                            missing2,
                            _again,
                        ) = await asyncio.wait_for(
                            self._synthesize(
                                request, settings, passages, errors, trace, _remaining
                            ),
                            timeout=_remaining(),
                        )
                        missing = missing2
                    except asyncio.TimeoutError:
                        pass
                trace.stages["web_second_pass"] = round(time.monotonic() - t0_second, 2)
            else:
                # rien à relancer : on le dit dans la trace au lieu de laisser
                # croire que le second tour a tourné
                second_pass = {"skipped": origin, "mode": mode}
        if second_pass:
            trace.tokens["second_pass"] = second_pass
        trace.duration_s = round(time.monotonic() - start, 2)
        self.register_passages(search_id, passages)
        result = SearchResult(
            search_id=search_id,
            answer=answer,
            claims=claims,
            passages=passages,
            contradictions=contradictions,
            missing=missing,
            partial_errors=errors,
            plugin_results=self._plugin_results_for(search_id),
            trace=trace,
            request={
                "profile": request.profile,
                "sources": request.sources,
                "collections": request.collections,
                "keyword_sets": request.keyword_sets,
                "web_queries": [q.model_dump() for q in request.web_queries],
                "llm1_name": request.llm1_name,
                "llm2_name": request.llm2_name,
                "settings": {
                    "max_urls": settings.max_urls,
                    "max_passages": settings.max_passages,
                    "max_tokens": settings.max_tokens,
                    "deadline_s": settings.deadline_s,
                    "results_per_query": settings.results_per_query,
                    "query_variants": settings.query_variants,
                    "rag_top_k": settings.rag_top_k,
                    "second_pass": settings.second_pass,
                },
            },
        )
        # chemin avec synthèse : passages cités + entrée de synthèse
        self._memory_after(result, raw=False)
        self.record_search(
            result,
            request=request,
            profile=resolve_profile(str(request.profile or "")),
            provider_calls=usage.delta(usage_before, usage.snapshot()),
            first_pass=first_pass,
        )
        return result

    def research_sync(self, request: SearchRequest) -> SearchResult:
        """Version synchrone (pour Gradio) : exécute la boucle async dans un thread."""
        return asyncio.run(self.research(request))
