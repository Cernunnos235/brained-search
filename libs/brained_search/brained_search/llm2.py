"""sel_LLM : petit modèle économique qui présélectionne les URL à scraper.

Entrée : le brief et une liste **numérotée** de candidats (une ligne par page :
``[7] conseilutil.fr/machin | Titre | extrait``). Sortie : des **numéros**
seulement (« 3, 7, 1 »), ce qui ne demande ni JSON ni schéma de réponse et
reste compatible avec n'importe quel modèle. Un pré-filtre par règles (doublons
d'URL, vidéos, spam, domaines exclus, quota par domaine) passe **avant** le
modèle : un numéro rendu désigne toujours une page réelle.

Si sel_LLM est indisponible, sature (429), dépasse son délai ou rend une
réponse sans numéro exploitable, le **repli par règles** s'applique
automatiquement (score BM25 titre+extrait contre le brief, fraîcheur,
diversité de domaine, domaines inclus/exclus) — ce repli sert aussi de
référence de comparaison, et complète une sélection partielle.

Un seul appel modèle est tenté par présélection (``max_attempts=1``) : la
présélection n'est pas le lieu où l'on paie un repli de modèle, elle est
bornée par le budget de l'étape et laisse les règles finir le travail.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import date
from typing import Awaitable, Callable, Optional, cast
from urllib.parse import urlsplit

from .authority import authority_tier
from .cache import TTLCache
from .cascade import LLM_POOL, LLMCascade, is_async_callable
from .categories import has_cjk
from .config import DEFAULT_LLM_ATTEMPT_TIMEOUT_S, LLMCallable
from .fusion import (
    TIME_RANGE_ORDER,
    bm25_scores,
    date_from_url,
    freshness_bonus,
    freshness_factor,
    normalize_time_range,
    parse_date,
    time_range_start,
)
from .providers.base import SearchHit, normalize_url
from .providers.blocklist import DomainBlocklist

logger = logging.getLogger(__name__)


def today_iso() -> str:
    """Date du jour ``AAAA-MM-JJ``.

    Elle est écrite dans les prompts de sum_LLM et sel_LLM : sans elle, un modèle ne
    peut pas situer « maintenant » et juge la fraîcheur d'une page (2024, 2025…)
    à l'aveugle. Calculée à chaque appel, jamais figée à l'import.
    """
    return date.today().isoformat()


async def call_llm(
    llm: Optional[LLMCallable],
    prompt: str,
    timeout_s: float = DEFAULT_LLM_ATTEMPT_TIMEOUT_S,
    attempt_timeout_s: Optional[float] = None,
    *,
    max_attempts: Optional[int] = None,
    **overrides,
) -> Optional[str]:
    """Appelle un callable LLM avec un timeout effectif.

    ``timeout_s`` est l'**enveloppe** de l'appel ; ``attempt_timeout_s`` borne
    chaque tentative quand ``llm`` est une cascade
    (:class:`~brained_search.cascade.LLMCascade`) — laissé à ``None``, la
    cascade applique son propre plafond. Le plan de recherche passe l'enveloppe
    entière pour que chaque modèle puisse rédiger un plan complet.

    ``max_attempts`` borne le nombre de **modèles** essayés pour cet appel : la
    présélection passe ``1`` (un 429, un délai ou une réponse vide ne déclenche
    pas un second modèle, les règles finissent la sélection).

    ``overrides`` sont des réglages de génération valables pour **cet appel
    seulement** (``max_tokens``…), fusionnés par la cascade par-dessus ceux de
    son preset : la présélection retire le plafond de sortie
    (``max_tokens=None``, clé écartée par le client) sans changer les autres
    appels du même modèle (plan de recherche, variantes de requêtes), qui
    gardent le ``max_tokens`` du preset. Un callable simple (« prompt -> str »)
    ne porte pas de réglages : les overrides y restent sans effet.

    Si le callable est une coroutine (asynchrone natif, ex. endpoint HTTP), il
    est awaité directement (annulable) ; sinon il tourne dans le pool dédié
    ``LLM_POOL`` avec ``asyncio.wait_for`` : un appel bloqué est abandonné à
    l'expiration même si le thread poursuit en arrière-plan, et la saturation
    reste bornée par le pool.
    """
    if llm is None:
        return None
    if isinstance(llm, LLMCascade):
        return await asyncio.wait_for(
            llm(
                prompt,
                attempt_timeout_s=attempt_timeout_s,
                max_attempts=max_attempts,
                **overrides,
            ),
            timeout=timeout_s,
        )
    if is_async_callable(llm):
        async_llm = cast(Callable[[str], Awaitable[str]], llm)
        return await asyncio.wait_for(async_llm(prompt), timeout=timeout_s)
    loop = asyncio.get_running_loop()
    sync_llm = cast(Callable[[str], str], llm)
    future = loop.run_in_executor(LLM_POOL, sync_llm, prompt)
    return await asyncio.wait_for(future, timeout=timeout_s)


#: Taille du vivier de candidats envoyé à sel_LLM, en multiples de ``k``
#: (pages lues + réserve). ``little`` : modèle économique, prompt court, le
#: vivier reste à 4 × k — assez pour choisir sans payer un long prompt.
#: ``medium`` : modèle plus capable, 7 × k candidats — un meilleur classement
#: quand la recherche rend beaucoup de résultats proches.
LLM2_CANDIDATE_FACTORS: dict[str, int] = {"little": 4, "medium": 7}

#: Facteur des **plafonds de résultats** demandés aux fournisseurs Web, par
#: taille de sel_LLM (``categories.general_specs``) : ``medium`` reçoit un
#: vivier plus large (7 × k candidats au lieu de 4 × k) et peut donc absorber
#: environ une fois et demie plus de résultats par source sans que la
#: présélection soit noyée.
LLM2_SIZE_FACTORS: dict[str, float] = {"little": 1.0, "medium": 1.5}

#: Taille retenue par défaut (celle des profils et de l'interface).
DEFAULT_LLM2_SIZE = "little"

#: Caractères par token retenus pour estimer la taille d'un prompt (même
#: approximation que ``fusion.estimate_tokens``, côté budget de synthèse).
CHARS_PER_TOKEN = 4

#: Plafond de tokens de **la seule** réponse de présélection. ``None`` = aucun
#: plafond (décision du propriétaire) : la réponse attendue est une liste de
#: numéros, mais un plafond serré coupait les modèles à raisonnement avant le
#: premier chiffre. ``None`` remplace donc le ``max_tokens`` du preset pour cet
#: appel, et les clients retirent la clé au lieu de l'envoyer : les autres
#: appels du même modèle (plan de recherche, variantes) gardent le leur.
SELECT_MAX_TOKENS: Optional[int] = None

#: Longueurs d'une ligne de candidat, en caractères : titre et extrait.
SELECT_LINE_TITLE_CHARS = 80
SELECT_LINE_SNIPPET_CHARS = 120

#: Nombre de lignes de candidats envoyées au modèle, encadré : le classement
#: par règles en propose toujours entre 16 et 20 (``k`` fois le facteur de
#: taille, borné). Moins de 16 : le modèle ne voit pas la réserve ; plus de 20 :
#: un petit modèle se perd et le prompt coûte plus qu'il ne rapporte.
SELECT_MIN_CANDIDATES = 16
SELECT_MAX_CANDIDATES = 20

#: Pages gardées **par domaine** par le pré-filtre, avant tout appel au modèle.
SELECT_CANDIDATES_PER_DOMAIN = 4

#: Durée de vie et taille du cache des décisions de sel_LLM (voir
#: :func:`_selection_cache`).
SELECTION_CACHE_TTL_S = 15 * 60
SELECTION_CACHE_SIZE = 512

#: Valeur de ``reasoning`` qui demande explicitement **aucun** raisonnement :
#: elle part en ``{"reasoning": {"enabled": false}}`` (syntaxe OpenRouter, pour
#: les modèles dont le raisonnement est optionnel).
DISABLED_REASONING = "disabled"

#: Valeurs qui n'envoient **rien** (contrairement à ``disabled``, qui demande
#: explicitement aucun raisonnement).
NO_REASONING = ("", "off", "none")


@dataclass(frozen=True)
class SelLLMSettings:
    """Réglages d'appel de sel_LLM, indépendants du modèle choisi.

    Ils viennent d'un preset de l'onglet (fichier ``saves/sel_LLM/presets.json``)
    ou, à défaut, de la configuration — un appel MCP n'a pas de formulaire.
    Aucune valeur n'est obligatoire : tout est vide/à zéro par défaut, ce qui
    reproduit exactement le comportement sans preset.

    ``system_prompt`` est placé **devant** le prompt de présélection, qui garde
    ses consignes et son contrat de sortie (des numéros) : un preset oriente le
    modèle (ton, critères propres à un domaine), il ne remplace pas le contrat.
    Le ``system_prompt`` d'un preset n'est **pas** envoyé par la présélection :
    elle a sa propre consigne système (:data:`SELECTION_SYSTEM_PROMPT`).
    """

    #: Instructions ajoutées devant le prompt de présélection.
    system_prompt: str = ""
    #: Niveau de raisonnement demandé au fournisseur (``low``, ``high``…, ou
    #: ``disabled`` pour demander explicitement aucun raisonnement).
    reasoning: str = ""
    #: Plafond approximatif de tokens d'entrée du prompt de présélection.
    max_input_tokens: int = 0
    #: Plafond de tokens de sortie envoyé au fournisseur à chaque appel.
    max_output_tokens: int = 0
    #: Température de l'appel de **présélection** seulement (``None`` = rien
    #: n'est envoyé, comportement par défaut). Un preset décrit un modèle : un
    #: modèle à raisonnement n'accepte pas toujours la valeur par défaut.
    temperature: Optional[float] = None

    def generation_kwargs(self) -> dict:
        """Paramètres de génération à passer au modèle, pour chaque appel.

        Un niveau vide ou un plafond nul n'est **pas** transmis : le modèle
        garde ses propres réglages plutôt que de recevoir une valeur inventée.
        ``reasoning_effort`` est le nom OpenAI-compatible ; un fournisseur qui
        l'ignore le laisse sans effet, un fournisseur qui le refuse fait échouer
        l'étape — la cascade essaie alors le modèle suivant.

        ``reasoning: "disabled"`` n'est pas un niveau : c'est la demande
        explicite « ne raisonne pas », qui part en
        ``{"reasoning": {"enabled": false}}`` (syntaxe OpenRouter, pour les
        modèles dont le raisonnement est optionnel). Un modèle qui ne connaît
        pas ce champ le refuse : il faut alors ``off`` (rien n'est envoyé).
        """
        kwargs: dict = {}
        level = (self.reasoning or "").strip()
        if level.lower() not in NO_REASONING:
            if level.lower() == DISABLED_REASONING:
                kwargs["reasoning"] = {"enabled": False}
            else:
                kwargs["reasoning_effort"] = level
        if self.max_output_tokens:
            kwargs["max_tokens"] = int(self.max_output_tokens)
        return kwargs


def size_factor(llm2_size: Optional[str]) -> float:
    """Facteur des plafonds de résultats pour la taille de sel_LLM choisie.

    Une valeur absente ou inconnue vaut la taille par défaut (``little``,
    × 1) : un réglage enregistré ne doit jamais élargir les appels facturés.
    """
    key = str(llm2_size or DEFAULT_LLM2_SIZE).strip().lower()
    return LLM2_SIZE_FACTORS.get(key, LLM2_SIZE_FACTORS[DEFAULT_LLM2_SIZE])


def candidate_factor(llm2_size: Optional[str]) -> int:
    """Facteur du vivier de candidats pour la taille de sel_LLM choisie.

    Une valeur absente ou inconnue vaut la taille par défaut (``little``,
    4 × k) : un réglage enregistré ne doit jamais vider ni noyer le prompt.
    """
    key = str(llm2_size or DEFAULT_LLM2_SIZE).strip().lower()
    return LLM2_CANDIDATE_FACTORS.get(key, LLM2_CANDIDATE_FACTORS[DEFAULT_LLM2_SIZE])


#: Consigne **système** de la présélection, envoyée telle quelle (en anglais :
#: les petits modèles gratuits suivent mieux une consigne en anglais). Elle
#: décrit la tâche, les critères et le contrat de sortie ; le preset de
#: l'onglet n'ajoute rien ici — deux consignes concurrentes se contredisaient.
SELECTION_SYSTEM_PROMPT = """You rank web search results for a search engine.
Pick the results most likely to contain a direct, reliable answer to the query.

Prefer: primary or official sources, specialized and reputable sites, recent pages when the query is time-sensitive, pages in the query's language.
Avoid: duplicates of the same content, SEO/listicle pages, videos, forums (unless the query asks for opinions), login or paywalled pages, results off-topic.
Keep domain diversity: at most 2 results from the same domain.
A candidate line may carry a publication date (YYYY-MM-DD) right after the domain. When a period is requested, prefer results inside it and ignore those clearly older.

Output ONLY the numbers of the chosen results, best first, separated by commas.
No words, no explanation, no JSON."""

#: Consigne ajoutée au message utilisateur quand le registre d'autorité est
#: actif (``prefer_authority``) : une seule phrase, et rien de plus.
AUTHORITY_PREFERENCE_LINE = (
    "For administrative, health and consumer questions, prefer pages whose "
    "type is official and cite them first.\n"
)

#: Message **utilisateur** : la demande, la date, le quota, la liste numérotée
#: et le rappel du format de réponse. Aucun schéma de réponse n'est demandé
#: (ni ``response_format`` ni JSON) : le modèle rend des numéros, ce que tous
#: les modèles savent faire, et le parseur les reconnaît même dans une phrase.
LLM2_PROMPT = """Query: {brief}
Today: {today}
{period_line}{authority_line}Choose exactly {k} results.

{hits}

Answer (numbers only):"""


#: Libellés des périodes dans le prompt de présélection.
_TIME_RANGE_LABELS = {
    "day": "last 24 hours",
    "week": "last 7 days",
    "month": "last 31 days",
    "year": "last year",
}


def period_requested_line(time_ranges) -> str:
    """Ligne « Period requested: … » du prompt, ou chaîne vide sans période.

    Plusieurs périodes sont listées de la plus courte à la plus longue, avec
    « prefer the most recent » ; chaque libellé porte la date de début de la
    fenêtre (tolérance comprise) quand elle est calculable.
    """
    periods = sorted(
        {
            period
            for period in (
                normalize_time_range(value) for value in (time_ranges or ())
            )
            if period is not None
        },
        key=TIME_RANGE_ORDER.index,
    )
    if not periods:
        return ""
    labels: list[str] = []
    for period in periods:
        label = _TIME_RANGE_LABELS[period]
        start = time_range_start(period)
        if start is not None:
            label += f" (since {start.isoformat()})"
        labels.append(label)
    line = ", ".join(labels)
    if len(labels) > 1:
        line += "; prefer the most recent"
    return f"Period requested: {line}\n"


@dataclass
class URLSelection:
    # selected : [{url, reason, score, page_type, date}] — score sur 10,
    # page_type dans PAGE_TYPES, date AAAA-MM-JJ (None si inconnus)
    selected: list[dict]
    rejected: list[dict]  # [{url, reason}]
    used_fallback: bool = False
    #: Sélection relue dans le cache de présélection : aucun appel au modèle.
    cached: bool = False
    #: Pourquoi le modèle n'a pas fourni la sélection (``None`` = il l'a
    #: fournie) : ``timeout``, ``rate_limited`` (429), ``error``, ``empty``
    #: (réponse sans numéro) ou ``partial`` (moins de numéros que le quota).
    fallback_reason: Optional[str] = None
    #: Nombre de numéros exploitables rendus par le modèle (0 sans modèle) :
    #: c'est la mesure du taux de repli, à côté de ``fallback_reason``.
    model_count: int = 0
    #: Part de la sélection du modèle qui figure aussi dans les ``k`` premières
    #: URL des règles (``|modèle ∩ règles| / k``), ``None`` sans numéro rendu :
    #: mesure de ce que le modèle apporte vraiment.
    overlap_with_rules: Optional[float] = None


def root_domain(url: str) -> str:
    """Domaine sans préfixe ``www.`` (identique pour le filtre et les quotas)."""
    domain = (urlsplit(url).netloc or "").lower()
    if "@" in domain:
        domain = domain.split("@", 1)[1]
    if ":" in domain:
        domain = domain.split(":", 1)[0]
    return domain[4:] if domain.startswith("www.") else domain


#: Hôtes qui hébergent des **documents distincts** sous un même domaine :
#: ``github.com/<propriétaire>`` (un dépôt par propriétaire) et ``arxiv.org``
#: (un article par identifiant). Leur appliquer le quota par domaine revient à
#: interdire la troisième URL du même sujet : mesuré sur une recherche ``it``,
#: 19 résultats et **2** URL retenues, toutes ``github.com``. Le quota s'y compte
#: donc par document, tandis que les domaines éditoriaux (un site, un blog, une
#: documentation) gardent le plafond par domaine, qui est leur raison d'être.
DOCUMENT_HOSTS: frozenset[str] = frozenset({"github.com", "arxiv.org"})


def quota_group(url: str) -> str:
    """Clé du **quota par domaine** : le domaine, ou le document qu'il héberge.

    Voir :data:`DOCUMENT_HOSTS`. Un hôte absent de la table garde son domaine
    nu — donc le plafond par domaine inchangé. Un chemin vide (page d'accueil
    d'un hôte multi-documents) retombe aussi sur le domaine.
    """
    domain = root_domain(url)
    if domain not in DOCUMENT_HOSTS:
        return domain
    path = (urlsplit(url).path or "").strip("/")
    if not path:
        return domain
    if domain == "github.com":
        # un propriétaire = un document ; ses dépôts et ses pages ne comptent
        # donc que pour une seule entrée du quota
        return f"{domain}/{path.split('/', 1)[0]}"
    # arXiv : chaque article est un document (``abs/…`` comme ``pdf/…``)
    return f"{domain}/{path}"


# Types de page demandés à sel_LLM : une page officielle et un fil de forum ne se
# lisent pas avec la même confiance. Le type est transmis à sum_LLM avec le
# passage, comme la note de sélection et la date de publication.
PAGE_TYPES = ("official", "press", "forum", "commercial", "unknown")

# Synonymes rendus par les modèles (FR/EN, casse, variantes) → type canonique
_PAGE_TYPE_ALIASES = {
    "official": "official",
    "officiel": "official",
    "officielle": "official",
    "institution": "official",
    "institutionnel": "official",
    "government": "official",
    "gouvernement": "official",
    "vendor": "official",
    "editeur": "official",
    "éditeur": "official",
    "press": "press",
    "presse": "press",
    "news": "press",
    "actualite": "press",
    "actualité": "press",
    "media": "press",
    "média": "press",
    "forum": "forum",
    "community": "forum",
    "communaute": "forum",
    "communauté": "forum",
    "blog": "forum",
    "social": "forum",
    "commercial": "commercial",
    "commerce": "commercial",
    "shop": "commercial",
    "ecommerce": "commercial",
    "e-commerce": "commercial",
    "product": "commercial",
    "produit": "commercial",
    "marketing": "commercial",
    "unknown": "unknown",
    "inconnu": "unknown",
    "inconnue": "unknown",
    "autre": "unknown",
    "other": "unknown",
}

# Heuristique de repli (sans LLM) : suffixes institutionnels, hôtes de forum et
# marqueurs commerciaux suffisent à qualifier grossièrement la page.
_OFFICIAL_SUFFIXES = (
    ".gov",
    ".gouv.fr",
    ".gouv",
    ".edu",
    ".ac.uk",
    ".int",
    ".mil",
    "europa.eu",
    "who.int",
    "un.org",
)
_FORUM_MARKERS = (
    "reddit.com",
    "quora.com",
    "stackoverflow.com",
    "stackexchange.com",
    "superuser.com",
    "discourse.org",
    "news.ycombinator.com",
    "forum.",
    "community.",
)
_PRESS_HOSTS = (
    "reuters.com",
    "lemonde.fr",
    "lesechos.fr",
    "lefigaro.fr",
    "liberation.fr",
    "bbc.co.uk",
    "bbc.com",
    "nytimes.com",
    "theguardian.com",
    "washingtonpost.com",
    "ft.com",
    "arstechnica.com",
    "theregister.com",
    "zdnet.com",
    "01net.com",
    "numerama.com",
)
_COMMERCIAL_MARKERS = (
    "amazon.",
    "ebay.",
    "etsy.",
    "aliexpress.",
    "cdiscount.",
    "fnac.com",
    "shop.",
    "store.",
    "/shop/",
    "/store/",
    "/product/",
    "/produit/",
    "/panier",
    "/cart",
    "/pricing",
    "/tarifs",
)
# Hôtes de comparateurs / palmarès : motif sur le nom d'hôte seulement (le
# chemin ``/comparateur`` d'un site officiel ne déclenche rien). Le préfixe
# ``meilleurs-`` s'accroche au début d'une étiquette ; ``comparateur`` est une
# étiquette délimitée par les tirets (``le-comparateur.fr``,
# ``comparateur-xyz.fr``). ``root_domain`` retire déjà ``www.`` : les hôtes
# exacts couvrent aussi leur forme ``www.``.
_COMMERCIAL_HOST_PREFIXES = ("meilleurs-",)
_COMMERCIAL_HOST_LABELS = ("comparateur",)
_COMMERCIAL_HOSTS = ("moicombien.fr", "maniaques.fr")


# Hôtes jamais exploitables en texte : plateformes vidéo (le prompt le demande
# déjà à sel_LLM, mais le repli par règles ne l'appliquait pas) et sites de
# retranscription d'entretiens (leur page publique ne rend qu'un formulaire).
NEVER_USEFUL_HOSTS = (
    "youtube.com",
    "youtu.be",
    "vimeo.com",
    "dailymotion.com",
    "twitch.tv",
    "tiktok.com",
    "instagram.com",
    "facebook.com",
    "interviewjet.com",
    "interview-jet.com",
)


def is_useless_url(url: str) -> bool:
    """Vrai pour une URL de vidéo ou d'entretien : jamais de contenu textuel utile."""
    host = root_domain(url)
    return any(
        host == never or host.endswith("." + never) for never in NEVER_USEFUL_HOSTS
    )


# Texte de page qui n'est que l'habillage d'un site (menu, droits d'auteur,
# liens de plateforme) : une page de suivi JavaScript rend souvent exactement
# cela, et Trafilatura n'a alors aucune couche de contenu à choisir.
_CHROME_MARKERS = (
    "droits d'auteur",
    "© ",
    "tous droits réservés",
    "all rights reserved",
    "cookie",
    "nous contacter",
    "conditions d'utilisation",
    "règles et sécurité",
    "créateurs",
    "résilier vos abonnements",
    "tester de nouvelles fonctionnalités",
    "terms of service",
    "privacy policy",
    "politique de confidentialité",
)


def looks_like_page_chrome(text: str) -> bool:
    """Vrai quand un texte de page n'est que l'habillage du site, pas du contenu.

    Un titre de vidéo (« Runnable vs Thread in Java ») ou une réponse
    d'entretien (« The technical storage… ») suivi de menus, de mentions
    « © 2026 » et de liens de plateforme n'a aucune valeur de preuve : ce n'est
    pas un passage qu'il faut citer, c'est un échec de scraping à signaler.

    Une seule forme suffit ici — les marqueurs d'habillage (au moins 5, et au
    moins un marqueur pour 25 mots) — parce qu'une page **courte mais propre**
    reste un contenu : `html_to_passages` écarte déjà les miettes de moins de
    40 caractères. Et un texte sans aucun espace (« xxxxx… », page de test) a
    déjà été marginalisé par Trafilatura comme encadré de site.
    """
    words = (text or "").split()
    if len(words) < 5:
        return False
    low = " ".join(words).lower()
    markers = sum(low.count(marker) for marker in _CHROME_MARKERS)
    return markers >= 5 and markers * 25 >= len(words)


def normalize_score(value) -> Optional[float]:
    """Note 0-10 ; hors barème ou illisible → None (aucune note inventée)."""
    if isinstance(value, bool):
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if score != score:  # NaN
        return None
    return round(max(0.0, min(10.0, score)), 1)


def normalize_page_type(value) -> str:
    """Type de page canonique (voir ``PAGE_TYPES``) ; le reste devient inconnu."""
    key = " ".join(str(value or "").split()).strip().lower()
    return _PAGE_TYPE_ALIASES.get(key, "unknown")


def normalize_date(value) -> Optional[str]:
    """Date ``AAAA-MM-JJ`` (accepte ``AAAA/MM/JJ`` et un horodatage ISO)."""
    text = str(value or "").strip()
    if not text:
        return None
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if not m:
        return None
    year, month, day = (int(part) for part in m.groups())
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def guess_page_type(url: str, country: str = "auto", lang: Optional[str] = None) -> str:
    """Type de page déduit de l'URL (repli sans LLM).

    Le registre d'autorité (:mod:`authority`) passe en premier : il connaît les
    domaines officiels pays par pays (``ameli.fr``, ``bundesregierung.de``…)
    que les suffixes ne disent pas, et il couvre aussi les établissements
    institutionnels, comptés comme officiels pour la lecture. Les suffixes
    historiques restent le repli quand le registre ne dit rien.
    """
    low = (url or "").lower()
    host = root_domain(low)
    if any(marker in low for marker in _COMMERCIAL_MARKERS):
        return "commercial"
    labels = host.split(".")
    if (
        any(label.startswith(p) for label in labels for p in _COMMERCIAL_HOST_PREFIXES)
        or any(
            token in _COMMERCIAL_HOST_LABELS
            for label in labels
            for token in label.split("-")
        )
        or host in _COMMERCIAL_HOSTS
    ):
        return "commercial"
    if authority_tier(url, country, lang) in ("official", "institutional"):
        return "official"
    if host.endswith(_OFFICIAL_SUFFIXES):
        return "official"
    if any(marker in low for marker in _FORUM_MARKERS) or "/forum" in low:
        return "forum"
    if any(host == known or host.endswith("." + known) for known in _PRESS_HOSTS):
        return "press"
    return "unknown"


def _domain_allowed(url: str, include: list[str], exclude: list[str]) -> bool:
    root = root_domain(url)
    for ex in exclude:
        ex = ex.lower().lstrip(".")
        if root == ex or root.endswith("." + ex):
            return False
    if include:
        return any(
            root == inc.lower().lstrip(".")
            or root.endswith("." + inc.lower().lstrip("."))
            for inc in include
        )
    return True


def _url_keys(url: str) -> tuple[str, str]:
    """Deux clés de rapprochement : URL normalisée et forme schéma/``www`` libre.

    sel_LLM recopie rarement l'URL à l'octet près : le rapprochement tolère le
    schéma (http/https), le ``www.`` et le slash final.
    """
    norm = normalize_url(url)
    parts = urlsplit(norm)
    host = root_domain(norm)
    path = (parts.path or "/").rstrip("/") or "/"
    return norm, f"{host}{path}?{parts.query}".rstrip("?")


#: Liste de blocage du dépôt (fermes de contenu, modifiable par
#: ``BRAINED_BAIDU_BLOCK_DOMAINS`` / fichiers uBlacklist) : c'est elle qui sert
#: de filtre « spam » au pré-filtre, plutôt qu'une seconde liste à maintenir.
_SPAM_BLOCKLIST = DomainBlocklist()


def is_spam_url(url: str) -> bool:
    """Vrai pour un domaine de la liste de blocage du dépôt."""
    return _SPAM_BLOCKLIST.blocks(url)


def prefilter_candidates(
    hits: list[SearchHit],
    *,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    max_per_domain: int = SELECT_CANDIDATES_PER_DOMAIN,
) -> tuple[list[SearchHit], list[dict]]:
    """Pré-filtre **par règles**, avant tout appel au modèle.

    Doublons d'URL normalisée, vidéos, domaines de spam, domaines exclus et
    quota par domaine sont écartés ici : le prompt ne porte que des candidats
    exploitables, donc un numéro rendu par le modèle désigne toujours une page
    réelle. L'ordre reçu (RRF des moteurs, du plus prometteur au moins
    prometteur) est conservé : c'est lui qui numérote le prompt.
    """
    include_domains = include_domains or []
    exclude_domains = exclude_domains or []
    kept: list[SearchHit] = []
    rejected: list[dict] = []
    seen: set[str] = set()
    per_domain: dict[str, int] = {}
    for hit in hits:
        # clé sans schéma ni ``www.`` : deux copies de la même page rendues par
        # deux moteurs (http/https, slash final) ne comptent qu'une fois
        key = _url_keys(hit.url)[1]
        domain = root_domain(hit.url)
        if key in seen:
            rejected.append({"url": hit.url, "reason": "doublon d'URL"})
        elif is_useless_url(hit.url):
            rejected.append({"url": hit.url, "reason": "vidéo"})
        elif is_spam_url(hit.url):
            rejected.append({"url": hit.url, "reason": "spam"})
        elif not _domain_allowed(hit.url, include_domains, exclude_domains):
            rejected.append({"url": hit.url, "reason": "domaine exclu"})
        elif per_domain.get(domain, 0) >= max_per_domain:
            rejected.append({"url": hit.url, "reason": "quota domaine atteint"})
        else:
            seen.add(key)
            per_domain[domain] = per_domain.get(domain, 0) + 1
            kept.append(hit)
    return kept, rejected


def rule_based_select(
    hits: list[SearchHit],
    brief: str,
    k: int,
    *,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    max_per_domain: int = 2,
    freshness: str | None = None,
    fallback: bool = True,
) -> URLSelection:
    """Repli déterministe sans LLM.

    Classement = BM25(titre + extrait) contre le brief et rang moteur, puis
    diversité de domaine. Quand une période est demandée (celle du hit, sinon
    ``freshness``), le score est multiplié par un facteur de fraîcheur
    (1.0 dans la fenêtre, 0.6 date inconnue ou future, 0.2 avant la fenêtre) ;
    sans période, l'ancien bonus additif de fraîcheur est conservé.

    La diversité se compte par :func:`quota_group` : par domaine, sauf sur les
    hôtes qui hébergent des documents distincts (GitHub, arXiv), où le quota
    s'applique par document — sinon deux URL d'un même dépôt suffisaient à
    écarter le reste de la liste.
    """
    include_domains = include_domains or []
    exclude_domains = exclude_domains or []
    allowed: list[SearchHit] = []
    rejected: list[dict] = []
    for hit in hits:
        if is_useless_url(hit.url):
            # prompt sel_LLM : « mets-les dans rejected avec la raison "vidéo" »
            rejected.append({"url": hit.url, "reason": "vidéo"})
        elif _domain_allowed(hit.url, include_domains, exclude_domains):
            allowed.append(hit)
        else:
            rejected.append({"url": hit.url, "reason": "domaine exclu"})
    if not allowed:
        return URLSelection(selected=[], rejected=rejected, used_fallback=True)

    scores = bm25_scores(brief, [f"{h.title} {h.snippet}" for h in allowed])
    if len(scores) != len(allowed):  # pragma: no cover - défensif
        scores = [0.0] * len(allowed)
    best = max(scores) or 1.0
    ranked: list[tuple[float, int, SearchHit, Optional[str]]] = []
    for rank, (hit, score) in enumerate(zip(allowed, scores)):
        if hasattr(hit, "time_range") and getattr(hit, "time_range") is not None:
            period = normalize_time_range(getattr(hit, "time_range"))
        else:
            period = normalize_time_range(freshness)
        base = 0.5 * (score / best if best else 0.0)
        base += 0.2 * (1.0 / (1 + rank))  # rang du moteur
        if period is not None:
            value = (base / 0.7) * freshness_factor(hit.published, period)
        else:
            value = base + 0.3 * freshness_bonus(hit.published, None)
        ranked.append((value, rank, hit, period))
    ranked.sort(key=lambda item: item[0], reverse=True)

    selected: list[dict] = []
    domain_count: dict[str, int] = {}
    for value, rank, hit, period in ranked:
        if len(selected) >= k:
            rejected.append({"url": hit.url, "reason": "quota d'URL atteint"})
            continue
        domain = quota_group(hit.url)
        if domain_count.get(domain, 0) >= max_per_domain:
            rejected.append({"url": hit.url, "reason": "quota domaine atteint"})
            continue
        domain_count[domain] = domain_count.get(domain, 0) + 1
        reason = (
            f"règles : score {value:.2f} "
            f"(rang moteur #{rank + 1}, domaine diversifié)"
        )
        if fallback:
            # seul le vrai repli (appel direct, used_fallback=True) porte « repli »
            reason = f"repli {reason}"
        selected.append(
            {
                "url": hit.url,
                "reason": reason,
                # mêmes métadonnées que la voie sel_LLM (note ramenée sur 10)
                "score": normalize_score(round(value * 10, 1)),
                "page_type": guess_page_type(hit.url),
                "date": normalize_date(hit.published),
                "time_range": period or "any",
            }
        )
    return URLSelection(selected=selected, rejected=rejected, used_fallback=True)


def _parse_payload(raw: str) -> dict | None:
    """Extraction tolérante d'un objet JSON (fences markdown, texte autour)."""
    if not raw:
        return None
    candidate = raw.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?", "", candidate).strip()
        candidate = re.sub(r"```$", "", candidate).strip()
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


# Un seul balayage des entiers de la réponse : c'est tout le contrat de sortie.
_NUMBERS = re.compile(r"\d+")


#: Bloc de code (```` ``` ```` … ```` ``` ````) : un petit modèle enveloppe
#: parfois sa liste dedans. Retiré avant de chercher les numéros, sinon une
#: réponse vide y ressemble à un numéro.
_CODE_FENCE = re.compile(r"```.*?(?:```|$)", re.DOTALL)


def parse_selection_numbers(raw: str, candidates: int) -> list[int]:
    r"""Numéros retenus dans la réponse du modèle, dans l'ordre d'apparition.

    La consigne demande des numéros nus (« 3, 7, 1 »), mais un petit modèle
    répond aussi ```3, 7```, ``[3,7]``, ``{"keep":[3,7]}`` ou une phrase : les
    blocs de code sont d'abord retirés, puis un seul motif ``\d+`` couvre ces
    formes. On ne garde que 1..``candidates`` (un numéro hors liste ne désigne
    rien), sans doublon, et **l'ordre de la réponse** est conservé : c'est le
    classement du modèle, de la source la plus utile à la moins utile.
    """
    kept: list[int] = []
    seen: set[int] = set()
    for token in _NUMBERS.findall(_CODE_FENCE.sub(" ", raw or "")):
        number = int(token)
        if 1 <= number <= candidates and number not in seen:
            seen.add(number)
            kept.append(number)
    return kept


def candidate_line(
    url: str, title: str, snippet: str, date: Optional[str] = None
) -> str:
    """Une ligne de candidat : ``conseilutil.fr/machin/truc | Titre | extrait``.

    Le **domaine vient en tête**, sans schéma ni ``www.`` (le modèle n'en a pas
    besoin, et le recopie mal quand on le lui donne) ; espaces réduits, titre
    coupé à :data:`SELECT_LINE_TITLE_CHARS`, extrait à
    :data:`SELECT_LINE_SNIPPET_CHARS`. Quand ``date`` est donnée, elle suit le
    domaine : ``domaine | AAAA-MM-JJ | Titre | extrait``.
    """
    parts = [_url_keys(url)[1]]
    if date:
        parts.append(str(date))
    if " ".join(str(title or "").split()):
        parts.append(" ".join(str(title).split())[:SELECT_LINE_TITLE_CHARS])
    parts.append(" ".join(str(snippet or "").split())[:SELECT_LINE_SNIPPET_CHARS])
    return " | ".join(parts)


_SELECTION_CACHE: Optional[TTLCache] = None


def _selection_cache() -> TTLCache:
    """Cache mémoire des décisions de sel_LLM, créé au premier usage.

    La clé est la liste **ordonnée** des URL candidates : deux recherches qui
    rendent les mêmes hits dans le même ordre reçoivent la même sélection sans
    second appel au modèle (TTL : :data:`SELECTION_CACHE_TTL_S`, borné en
    entrées). ``url=""`` force le backend mémoire : ce cache est propre au
    processus, il n'a rien à faire dans un Redis partagé.
    """
    global _SELECTION_CACHE
    if _SELECTION_CACHE is None:
        _SELECTION_CACHE = TTLCache(
            "",
            ttl_s=SELECTION_CACHE_TTL_S,
            max_size=SELECTION_CACHE_SIZE,
            prefix="brained_sel",
        )
    return _SELECTION_CACHE


def _is_rate_limited(error: BaseException) -> bool:
    """Vrai pour un 429 (modèle saturé), quelle que soit la bibliothèque HTTP.

    Un client ``httpx`` porte ``response.status_code``, un client OpenAI lève un
    message qui contient « 429 » : les deux formes sont reconnues, en suivant la
    chaîne des causes.
    """
    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if getattr(getattr(current, "response", None), "status_code", None) == 429:
            return True
        if "429" in str(current):
            return True
        current = current.__cause__ or current.__context__
    return False


def overlap_with_rules(
    chosen: list[dict], rules: list[dict], quota: int
) -> Optional[float]:
    """Part de la sélection du modèle déjà présente dans les règles (0-1).

    ``None`` quand le modèle n'a rien rendu (aucun chevauchement à mesurer) ou
    quand le quota est nul. Le dénominateur est le quota demandé, pas la taille
    de la réponse : un modèle qui rend deux numéros sur douze ne peut pas
    afficher un chevauchement de 1,0.
    """
    if not chosen or quota <= 0:
        return None
    rules_urls = {item["url"] for item in rules[:quota]}
    model_urls = {item["url"] for item in chosen}
    return round(len(model_urls & rules_urls) / quota, 2)


def _ranked_candidates(
    hits: list[SearchHit],
    brief: str,
    *,
    include_domains: list[str],
    exclude_domains: list[str],
    freshness: str | None,
) -> list[dict]:
    """Candidats classés par les règles, du plus prometteur au moins prometteur.

    ``rule_based_select`` avec le quota désactivé rend **tous** les candidats
    (le pré-filtre a déjà appliqué le sien) : la numérotation du prompt et la
    complétion suivent donc le même classement que le repli par règles. Les
    métadonnées (note, type de page, date, raison) sont celles des règles, pour
    tous les items retenus, que le modèle les ait choisis ou non.
    """
    ranked = rule_based_select(
        hits,
        brief,
        max(1, len(hits)),
        include_domains=include_domains,
        exclude_domains=exclude_domains,
        max_per_domain=max(1, len(hits)),
        freshness=freshness,
        fallback=False,
    )
    return ranked.selected


def fit_hits_to_budget(
    blocks: list[str],
    render: Callable[[list[str]], str],
    max_input_tokens: int,
) -> list[str]:
    """Candidats d'un prompt de présélection, ramenés à ``max_input_tokens``.

    ``render`` produit le prompt final pour une liste de candidats : le plafond
    est mesuré sur ce prompt (gabarit, consignes et consigne de sortie
    comprises), pas sur la seule liste, sinon un prompt déjà long dépassait le
    budget annoncé.
    La coupe se fait **par la fin** : les résultats les mieux classés par le
    moteur restent dans le prompt. Le premier candidat reste toujours, sauf si
    les consignes seules dépassent le plafond : un prompt sans aucun candidat
    n'aurait plus rien à classer.
    """
    if not blocks or int(max_input_tokens) <= 0:
        return list(blocks)
    budget = int(max_input_tokens) * CHARS_PER_TOKEN
    kept = list(blocks)
    prompt = render(kept)
    while len(kept) > 1 and len(prompt) > budget:
        # au moins un candidat retiré, davantage quand le dépassement vaut
        # plusieurs fois la taille d'un bloc (prompt très au-dessus du budget)
        average = max(1, len(prompt) // len(kept))
        drop = max(1, (len(prompt) - budget) // average)
        kept = kept[: max(1, len(kept) - drop)]
        prompt = render(kept)
    return kept


async def select_urls(
    llm2: Optional[LLMCallable],
    brief: str,
    hits: list[SearchHit],
    k: int,
    *,
    read_count: Optional[int] = None,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    use_llm2: bool = True,
    llm2_timeout_s: float = 15.0,
    freshness: str | None = None,
    time_ranges: list[str] | None = None,
    max_per_domain: int = 2,
    llm2_size: str | None = DEFAULT_LLM2_SIZE,
    system_prompt: str = "",
    max_input_tokens: int = 0,
    temperature: Optional[float] = None,
    prefer_authority: bool = False,
) -> URLSelection:
    """Présélection des URL : numéros rendus par sel_LLM, complétés par les règles.

    Le modèle reçoit **une ligne numérotée par candidat** et une consigne :
    « réponds uniquement par les numéros des ``k`` sources les plus utiles ».
    ``k`` est le quota classé (les pages lues **plus** la réserve, soit environ
    une fois et demie les pages lues) ; ``read_count`` n'est plus demandé au
    modèle — les ``read_count`` premières URL rendues sont celles qui seront
    lues, les suivantes la réserve. Le paramètre reste accepté pour l'appelant.

    Quatre temps, dans cet ordre :

    1. **pré-filtre par règles** (:func:`prefilter_candidates`) : doublons
       d'URL, vidéos, spam, domaines exclus, quota par domaine — aucun modèle
       n'est appelé pour écarter cela ;
    2. **numérotation** dans l'ordre des règles (``_ranked_candidates``), du
       plus prometteur au moins prometteur ;
    3. **un seul appel modèle** (``max_attempts=1``, sans plafond de sortie ni
       température imposée), relu du cache quand les mêmes candidats
       reviennent ;
    4. **complétion par les règles** du quota non rempli, et repli par règles
       quand le modèle n'a rien rendu d'exploitable. ``fallback_reason`` et
       ``model_count`` disent pourquoi, pour mesurer le taux de repli.

    Le modèle reçoit deux messages : la consigne **système** fixe
    (:data:`SELECTION_SYSTEM_PROMPT`) et le message utilisateur de
    :data:`LLM2_PROMPT` (demande, date, quota, liste numérotée, rappel du
    format). Le vivier fait entre :data:`SELECT_MIN_CANDIDATES` et
    :data:`SELECT_MAX_CANDIDATES` lignes, dans l'ordre des règles ; ``llm2_size``
    ne joue que dans cette bande (4 × ``k`` pour ``little``, 7 × ``k`` pour
    ``medium``, puis bornage).

    ``system_prompt`` (preset de l'onglet) n'est **pas** envoyé : cette méthode
    a sa propre consigne système, et deux consignes concurrentes se
    contredisaient. Le paramètre reste accepté pour l'appelant.

    ``temperature`` est la température du preset pour **cet appel** seulement
    (``None`` = rien n'est envoyé, et c'est le défaut) : un modèle à
    raisonnement peut refuser celle du fournisseur. Absente, la valeur portée
    par la cascade (``LLMCascade.selection_temperature``, posée par le pont
    ktem depuis le preset) est utilisée.
    ``max_input_tokens`` plafonne la taille du message utilisateur : les
    derniers candidats sont alors retirés, jamais les consignes.
    ``prefer_authority`` ajoute **une seule phrase** au message (registre
    d'autorité actif) : les pages officielles d'abord.
    """
    include_domains = include_domains or []
    exclude_domains = exclude_domains or []
    raw_ranges = list(time_ranges) if time_ranges is not None else [freshness]
    requested_periods = sorted(
        {
            period
            for period in map(normalize_time_range, raw_ranges)
            if period is not None
        },
        key=TIME_RANGE_ORDER.index,
    )
    period_token = ",".join(requested_periods) if requested_periods else "any"
    period_line = period_requested_line(requested_periods)
    if (system_prompt or "").strip():
        logger.info(
            "sel_LLM : consigne de preset non envoyée (la présélection a sa "
            "propre consigne système)"
        )
    quota = max(0, int(k))
    filtered, rejected_rules = prefilter_candidates(
        hits, include_domains=include_domains, exclude_domains=exclude_domains
    )
    if not filtered or quota <= 0:
        return URLSelection(selected=[], rejected=rejected_rules, used_fallback=True)
    ranked = _ranked_candidates(
        filtered,
        brief,
        include_domains=include_domains,
        exclude_domains=exclude_domains,
        freshness=freshness,
    )

    def _fallback(seen: set[str], count: int) -> URLSelection:
        """Repli (et complétion) par règles, sans aucun appel au modèle."""
        remaining = [h for h in filtered if h.url not in seen]
        return rule_based_select(
            remaining,
            brief,
            max(0, count),
            include_domains=include_domains,
            exclude_domains=exclude_domains,
            max_per_domain=max_per_domain,
            freshness=freshness,
        )

    if not (use_llm2 and llm2 is not None):
        sel = _fallback(set(), quota)
        sel.rejected.extend(rejected_rules)
        return sel

    def _from_ranked(
        chosen: list[dict],
        *,
        cached: bool,
        model_count: int,
        reason: Optional[str],
        overlap: Optional[float] = None,
    ) -> URLSelection:
        """Sélection bâtie sur des candidats classés, puis complétée par les règles."""
        sel = URLSelection(
            selected=list(chosen),
            rejected=list(rejected_rules),
            used_fallback=len(chosen) < quota,
            cached=cached,
            fallback_reason=reason,
            model_count=model_count,
            overlap_with_rules=overlap,
        )
        if len(sel.selected) < quota:
            extra = _fallback(
                {item["url"] for item in sel.selected}, quota - len(sel.selected)
            )
            if extra.selected:
                sel.selected.extend(extra.selected)
                sel.rejected.extend(extra.rejected)
                sel.used_fallback = True
        return sel

    hits_by_url = {hit.url: hit for hit in filtered}
    # vivier borné (16 à 20 lignes) : au-delà, un petit modèle se perd
    pool_size = min(
        max(max(1, quota) * candidate_factor(llm2_size), SELECT_MIN_CANDIDATES),
        SELECT_MAX_CANDIDATES,
    )
    entries = [
        (info, hits_by_url[info["url"]])
        for info in ranked[:pool_size]
        if info["url"] in hits_by_url
    ]

    def _render(blocks_: list[str]) -> str:
        """Message utilisateur complet pour un vivier (mesure du budget comprise)."""
        return LLM2_PROMPT.format(
            brief=brief,
            today=today_iso(),
            period_line=period_line,
            authority_line=AUTHORITY_PREFERENCE_LINE if prefer_authority else "",
            hits="\n".join(
                f"[{index}] {line}" for index, line in enumerate(blocks_, 1)
            ),
            k=quota,
        )

    blocks = []
    for _info, hit in entries:
        published = parse_date(hit.published)
        blocks.append(
            candidate_line(
                hit.url,
                hit.title,
                hit.snippet,
                published.isoformat() if published else date_from_url(hit.url),
            )
        )
    fitted = fit_hits_to_budget(blocks, _render, max_input_tokens)
    if len(fitted) < len(blocks):
        logger.info(
            "sel_LLM : vivier ramené de %d à %d candidats (plafond de %d "
            "tokens d'entrée)",
            len(blocks),
            len(fitted),
            int(max_input_tokens),
        )
    candidates = entries[: len(fitted)]
    keys = [_url_keys(info["url"])[1] for info, _hit in candidates]
    by_key = {key: info for key, (info, _hit) in zip(keys, candidates)}

    # le prompt demande « Choose exactly K results » : un même vivier ne donne
    # pas la même réponse pour un autre quota, ni pour une autre requête, ni
    # avec la consigne « officiel d'abord » en plus
    cache_token = [brief, int(quota), period_token, bool(prefer_authority), *keys]
    cached_keys = _selection_cache().get("sel_urls", cache_token)
    if isinstance(cached_keys, list) and cached_keys:
        picked = [by_key[key] for key in cached_keys if key in by_key]
        if picked:
            logger.info("sel_LLM : sélection relue du cache (%d URL)", len(picked))
            return _from_ranked(
                picked,
                cached=True,
                model_count=len(picked),
                reason="partial" if len(picked) < quota else None,
                overlap=overlap_with_rules(picked, _fallback(set(), quota).selected, quota),
            )

    prompt = _render(fitted)
    if temperature is None:
        # preset porté par la cascade du pont ktem (le pont le pose à la
        # construction : la présélection n'a pas d'autre canal jusqu'ici)
        temperature = getattr(llm2, "selection_temperature", None)
    reason: Optional[str] = None
    numbers: list[int] = []
    started = time.monotonic()
    try:
        raw = await call_llm(
            llm2,
            prompt,
            llm2_timeout_s,
            max_attempts=1,
            system=SELECTION_SYSTEM_PROMPT,
            max_tokens=SELECT_MAX_TOKENS,
            temperature=temperature,
        )
    except asyncio.TimeoutError:
        reason = "timeout"
        logger.info("sel_LLM: délai dépassé, repli par règles")
    except Exception as e:  # 429, 5xx, modèle retiré…
        reason = "rate_limited" if _is_rate_limited(e) else "error"
        logger.info("sel_LLM: erreur (%s), repli par règles", e)
    else:
        numbers = parse_selection_numbers(raw or "", len(candidates))
        if not numbers:
            reason = "empty"
            logger.info("sel_LLM: réponse sans numéro exploitable, repli par règles")
    elapsed = time.monotonic() - started

    if numbers:
        chosen = [candidates[number - 1][0] for number in numbers]
        sel = _from_ranked(
            chosen,
            cached=False,
            model_count=len(numbers),
            reason=None if len(numbers) >= quota else "partial",
            overlap=overlap_with_rules(
                chosen, _fallback(set(), quota).selected, quota
            ),
        )
        _selection_cache().set(
            "sel_urls", cache_token, [keys[number - 1] for number in numbers]
        )
    else:
        sel = _fallback(set(), quota)
        sel.rejected.extend(rejected_rules)
        sel.fallback_reason = reason
    # une ligne par appel : ce qu'il faut pour mesurer le taux de repli et ce
    # que le modèle apporte par rapport aux règles
    logger.info(
        "sel_LLM : %d numéros retenus, repli=%s (%s), chevauchement règles=%s, %.2f s",
        sel.model_count,
        sel.used_fallback,
        sel.fallback_reason or "-",
        "-"
        if sel.overlap_with_rules is None
        else f"{sel.overlap_with_rules:.2f}",
        elapsed,
    )
    return sel


QUERY_VARIANTS_PROMPT = """You are a web search query variant generator.

Brief:
{brief}

Current queries:
{queries}

Generate at most {k} USEFUL variants that are different from the current queries:
synonyms, FR<->EN translations, alternative technical terms, and at most one
site: operator when a reference domain is obvious.
Do NOT use ANY other operator (after:, before:, filetype:, inurl:):
they are ignored or misinterpreted by most engines, and
freshness is already passed separately. No duplicates.

Respond ONLY in valid JSON: {{"variants": ["...", "..."]}}
"""

# opérateurs non fiables : retirés des variantes rendues par le modèle
_UNSUPPORTED_OPERATORS = re.compile(
    r"\b(?:after|before|filetype|inurl|intitle|allinurl|allintitle|cache):[^\s]+",
    re.IGNORECASE,
)


def clean_variant(variant: str) -> str:
    """Nettoie une variante : opérateurs non fiables retirés, espaces réduits."""
    cleaned = _UNSUPPORTED_OPERATORS.sub(" ", variant or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -")
    return cleaned


async def expand_queries(
    llm2: Optional[LLMCallable],
    brief: str,
    queries: list[str],
    max_variants: int,
    timeout_s: float = 15.0,
) -> list[str]:
    """sel_LLM génère des variantes de requêtes (synonymes, FR/EN, ``site:``).

    Repli silencieux : liste vide (les requêtes d'origine sont utilisées).
    Les variantes ne portant plus aucun terme après nettoyage sont écartées :
    une variante vide ferait une recherche inutile.
    """
    if llm2 is None or max_variants <= 0 or not queries:
        return []
    prompt = QUERY_VARIANTS_PROMPT.format(
        brief=brief,
        queries="\n".join(f"- {q}" for q in queries),
        k=max_variants,
    )
    try:
        raw = await call_llm(llm2, prompt, timeout_s)
        parsed = _parse_payload(raw or "")
        if not parsed:
            return []
        variants = parsed.get("variants") or []
        out: list[str] = []
        seen = {q.lower() for q in queries}
        for v in variants:
            if not isinstance(v, str):
                continue
            v = clean_variant(v.strip().strip('"'))
            if v and len(v) > 3 and v.lower() not in seen:
                seen.add(v.lower())
                out.append(v)
            if len(out) >= max_variants:
                break
        return out
    except Exception as e:
        logger.info("sel_LLM query variants failed (%s), requêtes d'origine", e)
        return []


GAP_QUERIES_PROMPT = (
    "You are a web research assistant. A first synthesis left missing "
    "information about a brief. Propose at most {k} targeted web search "
    "queries to fill them.\n"
    "\n"
    "Original brief:\n"
    "{brief}\n"
    "\n"
    "Missing information:\n"
    "{missing}\n"
    "\n"
    "Rules:\n"
    "\n"
    "- one query per missing item, formulated as a search engine query "
    "(2 to 8 words);\n"
    "- no complete sentence, no question, and none of the operators site:,\n"
    "- after:, before:, filetype:, inurl:;\n"
    "- keep the proper nouns, entities, and numbers from the missing item;\n"
    "- do not introduce any topic absent from the brief, and no simple "
    "copy of the missing item;\n"
    "- no duplicates.\n"
    "\n"
    'Respond ONLY in valid JSON: {{"queries": ["...", "..."]}}\n'
)


async def queries_for_gaps(
    llm2: Optional[LLMCallable],
    brief: str,
    missing: list[str],
    max_queries: int = 3,
    timeout_s: float = 15.0,
) -> list[str]:
    """sel_LLM traduit les manques d'une synthèse en requêtes web ciblées.

    C'est le second tour du profil ``long`` : les phrases de ``missing``
    décrivent ce qui a manqué, pas ce qu'il faut chercher — couper la phrase
    aux huit premiers mots produisait des requêtes comme « information
    manquante sur le » qui ne cherchaient rien. Le modèle, déjà chargé de la
    présélection d'URL, reformule ; l'appelant garde son heuristique en repli.

    Repli silencieux : liste vide (sel_LLM absent, JSON illisible, délai dépassé).
    Une requête vide, trop courte, déjà vue, ou réduite à des opérateurs non
    fiables par :func:`clean_variant` est écartée.
    """
    gaps = [m.strip() for m in missing or [] if m and m.strip()]
    if llm2 is None or max_queries <= 0 or not gaps:
        return []
    prompt = GAP_QUERIES_PROMPT.format(
        brief=brief,
        missing="\n".join(f"- {g}" for g in gaps[:5]),
        k=max_queries,
    )
    try:
        raw = await call_llm(llm2, prompt, timeout_s)
        parsed = _parse_payload(raw or "")
        if not parsed:
            return []
        out: list[str] = []
        seen: set[str] = set()
        for query in parsed.get("queries") or []:
            if not isinstance(query, str):
                continue
            cleaned = clean_variant(query.strip().strip('"'))
            if len(cleaned) > 3 and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                out.append(cleaned)
            if len(out) >= max_queries:
                break
        return out
    except Exception as e:
        logger.info("sel_LLM gap queries failed (%s), repli heuristique", e)
        return []


CHINESE_QUERY_PROMPT = (
    "You are a research assistant. A Chinese search engine (Baidu) will "
    "be queried to supplement a search performed in {language}. Write "
    "the keywords **in Chinese** (Simplified Chinese) that would find, "
    "on Baidu, the technical or scientific documents corresponding to "
    "the brief below.\n"
    "\n"
    "Brief:\n"
    "{brief}\n"
    "\n"
    "Queries already sent to Western search engines:\n"
    "{queries}\n"
    "\n"
    "Rules:\n"
    "- write only in Simplified Chinese: no Latin words, except a proper "
    "noun, an acronym, or a product name that has no equivalent (e.g., "
    "Rust, CUDA, GPT-4);\n"
    "- 2 to 6 keywords per query, formulated as a search engine query, "
    "not as a sentence or a question;\n"
    "- keep the entities, numbers, and domains from the brief; do not "
    "introduce any topic that is not present;\n"
    "- no operators (`site:`, `after:`, `filetype:`, `inurl:`, quotation "
    "marks): domain exclusions are already applied by the provider;\n"
    "- at most {k} queries, without duplicates.\n"
    "\n"
    'Respond ONLY in valid JSON: {{"queries": ["...", "..."]}}\n'
)


async def chinese_keywords(
    llm2: Optional[LLMCallable],
    brief: str,
    queries: list[str],
    max_queries: int = 3,
    language: str = "fr",
    timeout_s: float = 10.0,
) -> list[str]:
    """Mots-clés **en chinois** pour le canal Baidu (4.md §4.25).

    Les quatre outils MCP demandent à l'appelant d'ajouter lui-même un ensemble
    en chinois ; cette fonction est le **repli** quand il ne l'a pas fait alors
    que la catégorie a un intérêt chinois (``BAIDU_CATEGORIES``) : sans elle, la
    consigne oubliée rendait le canal Baidu silencieusement inutile.

    Repli silencieux : liste vide (sel_LLM absent, JSON illisible, délai dépassé,
    ou réponse sans idéogramme — un modèle qui répond en anglais ne sert à
    rien ici, et une requête latine coûterait un crédit Baidu pour du hors
    sujet).
    """
    if llm2 is None or max_queries <= 0 or not str(brief or "").strip():
        return []
    prompt = CHINESE_QUERY_PROMPT.format(
        language=language,
        brief=brief,
        queries="\n".join(f"- {q}" for q in queries[:5]) or "- (aucune)",
        k=max_queries,
    )
    try:
        raw = await call_llm(llm2, prompt, timeout_s)
        parsed = _parse_payload(raw or "")
        if not parsed:
            return []
        out: list[str] = []
        seen: set[str] = set()
        for query in parsed.get("queries") or []:
            if not isinstance(query, str):
                continue
            cleaned = clean_variant(query.strip().strip('"'))
            if not has_cjk(cleaned):
                continue
            if len(cleaned) > 1 and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
            if len(out) >= max_queries:
                break
        return out
    except Exception as e:
        logger.info("sel_LLM chinese keywords failed (%s), ensemble chinois omis", e)
        return []
