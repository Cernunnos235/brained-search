"""sel_LLM : petit modèle économique qui présélectionne les URL à scraper.

Entrée : métadonnées de recherche uniquement (titre, extrait, URL, date,
moteur) + le brief. Sortie : JSON contraint. Si sel_LLM est indisponible,
qu'il rend un JSON invalide ou dépasse son délai, un **repli par règles**
s'applique automatiquement (score BM25 titre+extrait contre le brief,
fraîcheur, diversité de domaine, domaines inclus/exclus) — ce repli sert
aussi de référence de comparaison.

Détail important : les URL rendues par sel_LLM sont des *copies* de celles du
moteur, souvent légèrement différentes (slash final, http/https, casse).
Elles sont donc normalisées puis rattachées aux résultats réels ; celles qui
ne correspondent à rien sont écartées, et la sélection est complétée par le
repli par règles quand il en reste moins que demandé.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import date
from typing import Awaitable, Callable, Optional, cast
from urllib.parse import urlsplit

from .cascade import LLM_POOL, LLMCascade, is_async_callable
from .categories import has_cjk
from .config import DEFAULT_LLM_ATTEMPT_TIMEOUT_S, LLMCallable
from .fusion import bm25_scores, freshness_bonus
from .providers.base import SearchHit, normalize_url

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
) -> Optional[str]:
    """Appelle un callable LLM avec un timeout effectif.

    ``timeout_s`` est l'**enveloppe** de l'appel ; ``attempt_timeout_s`` borne
    chaque tentative quand ``llm`` est une cascade
    (:class:`~brained_search.cascade.LLMCascade`) — laissé à ``None``, la
    cascade applique son propre plafond. Le plan de recherche passe l'enveloppe
    entière pour que chaque modèle puisse rédiger un plan complet.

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
            llm(prompt, attempt_timeout_s=attempt_timeout_s), timeout=timeout_s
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


@dataclass(frozen=True)
class SelLLMSettings:
    """Réglages d'appel de sel_LLM, indépendants du modèle choisi.

    Ils viennent d'un preset de l'onglet (fichier ``saves/sel_LLM/presets.json``)
    ou, à défaut, de la configuration — un appel MCP n'a pas de formulaire.
    Aucune valeur n'est obligatoire : tout est vide/à zéro par défaut, ce qui
    reproduit exactement le comportement sans preset.

    ``system_prompt`` est placé **devant** le prompt de présélection, qui garde
    ses instructions et son schéma JSON : un preset oriente le modèle (ton,
    critères propres à un domaine), il ne remplace pas le contrat de sortie.
    """

    #: Instructions ajoutées devant le prompt de présélection.
    system_prompt: str = ""
    #: Niveau de raisonnement demandé au fournisseur (``low``, ``high``…).
    reasoning: str = ""
    #: Plafond approximatif de tokens d'entrée du prompt de présélection.
    max_input_tokens: int = 0
    #: Plafond de tokens de sortie envoyé au fournisseur à chaque appel.
    max_output_tokens: int = 0

    def generation_kwargs(self) -> dict:
        """Paramètres de génération à passer au modèle, pour chaque appel.

        Un niveau vide ou un plafond nul n'est **pas** transmis : le modèle
        garde ses propres réglages plutôt que de recevoir une valeur inventée.
        ``reasoning_effort`` est le nom OpenAI-compatible ; un fournisseur qui
        l'ignore le laisse sans effet, un fournisseur qui le refuse fait échouer
        l'étape — la cascade essaie alors le modèle suivant.
        """
        kwargs: dict = {}
        if self.reasoning:
            kwargs["reasoning_effort"] = self.reasoning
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


LLM2_PROMPT = """You are a web source preselection assistant. You are given a brief
and a list of search results (title, snippet, URL, date, engine).
Brief:
{brief}
Current date: {today}.
Criteria in order of priority:

Primary source (research article, official documentation, code repository,
recognized organization) > specialized press > independent blog > vendor page.
Reject promotional pages: product pages, comparisons written by a
vendor, calls to sign up, affiliate. Reason: "promotional".
At most 2 URLs from the same publisher, even under different domains (.ai/.cn/.io)
— except on hosts that host independent documents: there, count
github.com per owner and arxiv.org per article.
If the brief is technical or scientific, keep at least one primary source
(arXiv, documentation, GitHub) when there is one.
Cover each language or keyword group present in the results.
Rank {k_total} URLs in descending order; the first {k} will be read,
the following serve as backup.
Add for each URL "promo": 0-3 (0 = neutral, 3 = advertisement).
Freshness is judged by comparing the date of
each result to the current date: a result from several years ago is old,
even if it remains relevant. Domains to exclude: {exclude_domains}.
Preferred domains: {include_domains}.

⚠️ NEVER select video content: exclude any video platform URL
(youtube.com, youtu.be, vimeo.com, dailymotion.com, twitch.tv, etc.),
any video file URL (.mp4, .webm, .mov, .m3u8, etc.) and any
"watch"/"video"/"/shorts/" page. These contents are not usable as
text: put them in "rejected" with the reason "video".
Results:
{hits}
For EACH retained URL, fill in:

score: rating from 0 to 10 (relevance to the brief and reliability of the domain);
page_type: official (institution, organization, publisher documentation),
press (news media), forum (discussion, user reviews),
commercial (shop, comparison site, product page) or unknown;
date: publication date YYYY-MM-DD, or null if none is given;
reason: one sentence justifying the choice.

Respond ONLY in valid JSON:
{{"selected": [{{"url": "...", "score": 8, "page_type": "official",
                "date": "2024-05-12", "reason": "..."}}],
 "rejected": [{{"url": "...", "reason": "..."}}]}}
Select at most {k} URLs, the most useful and diverse.
Copy the URL exactly as it appears above.
"""


@dataclass
class URLSelection:
    # selected : [{url, reason, score, page_type, date}] — score sur 10,
    # page_type dans PAGE_TYPES, date AAAA-MM-JJ (None si inconnus)
    selected: list[dict]
    rejected: list[dict]  # [{url, reason}]
    used_fallback: bool = False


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


def guess_page_type(url: str) -> str:
    """Type de page déduit de l'URL (repli sans LLM)."""
    low = (url or "").lower()
    host = root_domain(low)
    if any(marker in low for marker in _COMMERCIAL_MARKERS):
        return "commercial"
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


def rule_based_select(
    hits: list[SearchHit],
    brief: str,
    k: int,
    *,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    max_per_domain: int = 2,
    freshness: str | None = None,
) -> URLSelection:
    """Repli déterministe sans LLM.

    Classement = BM25(titre + extrait) contre le brief, bonus de fraîcheur si
    une date de publication est connue, puis diversité de domaine. La
    docstring annonçait la fraîcheur sans l'utiliser : c'est corrigé ici.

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
    ranked: list[tuple[float, int, SearchHit]] = []
    for rank, (hit, score) in enumerate(zip(allowed, scores)):
        value = 0.5 * (score / best if best else 0.0)
        value += 0.3 * freshness_bonus(hit.published, freshness)
        value += 0.2 * (1.0 / (1 + rank))  # rang du moteur
        ranked.append((value, rank, hit))
    ranked.sort(key=lambda item: item[0], reverse=True)

    selected: list[dict] = []
    domain_count: dict[str, int] = {}
    for value, rank, hit in ranked:
        if len(selected) >= k:
            rejected.append({"url": hit.url, "reason": "quota d'URL atteint"})
            continue
        domain = quota_group(hit.url)
        if domain_count.get(domain, 0) >= max_per_domain:
            rejected.append({"url": hit.url, "reason": "quota domaine atteint"})
            continue
        domain_count[domain] = domain_count.get(domain, 0) + 1
        selected.append(
            {
                "url": hit.url,
                "reason": (
                    f"repli règles : score {value:.2f} "
                    f"(rang moteur #{rank + 1}, domaine diversifié)"
                ),
                # mêmes métadonnées que la voie sel_LLM (note ramenée sur 10)
                "score": normalize_score(round(value * 10, 1)),
                "page_type": guess_page_type(hit.url),
                "date": normalize_date(hit.published),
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


_JSON_OBJECT = _parse_payload  # ancien nom interne, conservé


def parse_llm2_json(raw: str, k: int) -> URLSelection | None:
    """Parse tolérant de la sortie JSON de sel_LLM (fences markdown, texte autour).

    Les métadonnées demandées au modèle sont normalisées : note ramenée sur
    0-10, type de page ramené à ``PAGE_TYPES``, date ramenée à ``AAAA-MM-JJ``.
    Une valeur illisible devient ``None`` / ``unknown`` plutôt qu'une donnée
    fausse présentée comme fiable.
    """
    parsed = _parse_payload(raw)
    if parsed is None:
        return None
    selected = parsed.get("selected") or []
    rejected = parsed.get("rejected") or []
    if not isinstance(selected, list):
        return None
    sel = [
        {
            "url": str(s.get("url", "")),
            "reason": str(s.get("reason", "")),
            "score": normalize_score(s.get("score")),
            "page_type": normalize_page_type(s.get("page_type")),
            "date": normalize_date(s.get("date") or s.get("published")),
        }
        for s in selected
        if isinstance(s, dict) and s.get("url")
    ][:k]
    rej = [
        {"url": str(s.get("url", "")), "reason": str(s.get("reason", ""))}
        for s in rejected
        if isinstance(s, dict) and s.get("url")
    ]
    return URLSelection(selected=sel, rejected=rej)


def reconcile_urls(
    selected: list[dict],
    hits: list[SearchHit],
    k: int,
) -> tuple[list[dict], list[dict]]:
    """Rattache les URL rendues par sel_LLM aux résultats réels du moteur.

    Retourne (retenues, écartées). Une URL inconnue du moteur est écartée avec
    sa raison : sans ce filtre, une URL inventée serait scrapée, et une URL
    seulement normalisée serait perdue (le bug « sel_LLM vide la sélection »).

    La note, le type de page et la date rendus par sel_LLM suivent l'URL retenue ;
    la date de publication du moteur sert de repli quand le modèle n'en donne
    pas, et le type est déduit de l'URL s'il manque.
    """
    by_key: dict[str, SearchHit] = {}
    for known in hits:
        for key in _url_keys(known.url):
            by_key.setdefault(key, known)
    kept: list[dict] = []
    dropped: list[dict] = []
    seen: set[str] = set()
    for item in selected:
        hit: Optional[SearchHit] = None
        for key in _url_keys(item.get("url", "")):
            hit = by_key.get(key)
            if hit is not None:
                break
        if hit is None:
            dropped.append(
                {"url": item.get("url", ""), "reason": "URL inconnue du moteur"}
            )
            continue
        if hit.url in seen:
            continue
        seen.add(hit.url)
        kept.append(
            {
                "url": hit.url,
                "reason": item.get("reason", ""),
                "score": item.get("score"),
                "page_type": item.get("page_type") or guess_page_type(hit.url),
                "date": item.get("date") or normalize_date(hit.published),
            }
        )
        if len(kept) >= k:
            break
    return kept, dropped


def fit_hits_to_budget(
    blocks: list[str],
    render: Callable[[list[str]], str],
    max_input_tokens: int,
) -> list[str]:
    """Candidats d'un prompt de présélection, ramenés à ``max_input_tokens``.

    ``render`` produit le prompt final pour une liste de candidats : le plafond
    est mesuré sur ce prompt (gabarit, consignes et schéma JSON compris), pas
    sur la seule liste, sinon un prompt déjà long dépassait le budget annoncé.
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
    max_per_domain: int = 2,
    llm2_size: str | None = DEFAULT_LLM2_SIZE,
    system_prompt: str = "",
    max_input_tokens: int = 0,
) -> URLSelection:
    """Présélection des URL : sel_LLM si disponible et valide, sinon repli règles.

    Deux nombres sont demandés au modèle, et ils ne servent pas à la même
    chose : ``k`` URL classées (les pages lues **plus** la réserve, soit
    environ une fois et demie les pages lues) et ``read_count`` pages qui
    seront lues en premier. Les suivantes sont la réserve : quand une page est
    refusée (403, délai, page vide, habillage du site), c'est la suivante de
    la réserve qui est lue, jusqu'à épuisement du budget de l'étape.
    ``read_count`` absent vaut ``k`` (tout lire, pas de réserve).

    ``llm2_size`` choisit la taille du vivier de candidats envoyé au modèle
    (:data:`LLM2_CANDIDATE_FACTORS`) : ``little`` garde 4 × ``k`` candidats,
    ``medium`` en envoie 7 × ``k``. Le quota rendu, lui, ne change pas.

    ``system_prompt`` (preset de l'onglet) est placé devant le prompt de
    présélection, et ``max_input_tokens`` plafonne la taille du prompt final :
    les derniers candidats sont alors retirés, jamais les instructions.

    Dans les deux cas la sélection est *complétée* par le repli par règles
    quand elle ne contient pas ``k`` URL exploitables : une réponse partielle
    de sel_LLM ne doit pas faire perdre des pages pertinentes.
    """
    include_domains = include_domains or []
    exclude_domains = exclude_domains or []
    system_prompt = (system_prompt or "").strip()
    # pré-filtrage par règles commun aux deux voies
    filtered = [
        h for h in hits if _domain_allowed(h.url, include_domains, exclude_domains)
    ]
    rejected_rules = [
        {"url": h.url, "reason": "domaine exclu"} for h in hits if h not in filtered
    ]
    if not filtered:
        return URLSelection(selected=[], rejected=rejected_rules, used_fallback=True)

    def _fallback(seen: set[str], quota: int) -> URLSelection:
        remaining = [h for h in filtered if h.url not in seen]
        sel = rule_based_select(
            remaining,
            brief,
            max(0, quota),
            include_domains=include_domains,
            exclude_domains=exclude_domains,
            max_per_domain=max_per_domain,
            freshness=freshness,
        )
        return sel

    if use_llm2 and llm2 is not None:
        factor = candidate_factor(llm2_size)
        blocks = [
            f"- url: {h.url}\n  titre: {h.title}\n  extrait: {h.snippet[:300]}\n"
            f"  date: {h.published or 'inconnue'}  moteur: {h.engine}"
            for h in filtered[: k * factor]
        ]
        # ``k`` (pages lues) et ``k_total`` (URL classées) : le modèle reçoit
        # ``factor`` fois le quota comme choix (4 × pour un petit modèle, 7 ×
        # pour un modèle moyen), mais ne rend que le quota, ordonné.
        reads = int(read_count) if read_count is not None else int(k)

        def _render(blocks_: list[str]) -> str:
            """Prompt complet pour un vivier donné (mesure du budget comprise)."""
            prompt = LLM2_PROMPT.format(
                brief=brief,
                hits="\n".join(blocks_),
                k=max(1, reads),
                k_total=max(1, min(len(filtered), k)),
                today=today_iso(),
                include_domains=include_domains,
                exclude_domains=exclude_domains,
            )
            return f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        fitted = fit_hits_to_budget(blocks, _render, max_input_tokens)
        if len(fitted) < len(blocks):
            logger.info(
                "sel_LLM : vivier ramené de %d à %d candidats (plafond de %d "
                "tokens d'entrée)",
                len(blocks),
                len(fitted),
                int(max_input_tokens),
            )
        prompt = _render(fitted)
        try:
            raw = await call_llm(llm2, prompt, llm2_timeout_s)
            sel = parse_llm2_json(raw or "", k)
            if sel is not None and sel.selected:
                kept, dropped = reconcile_urls(sel.selected, filtered, k)
                sel.selected = kept
                sel.rejected.extend(dropped)
                sel.rejected.extend(rejected_rules)
                if len(kept) < k:
                    # sel_LLM n'a pas rempli le quota (URL inconnues, JSON
                    # partiel) : compléter par les règles
                    extra = _fallback({s["url"] for s in kept}, k - len(kept))
                    if extra.selected:
                        sel.selected.extend(extra.selected)
                        sel.rejected.extend(extra.rejected)
                        sel.used_fallback = True
                return sel
            logger.info("sel_LLM: sortie JSON invalide, repli par règles")
        except asyncio.TimeoutError:
            logger.info("sel_LLM: délai dépassé, repli par règles")
        except Exception as e:
            logger.info("sel_LLM: erreur (%s), repli par règles", e)
    sel = _fallback(set(), k)
    sel.rejected.extend(rejected_rules)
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
