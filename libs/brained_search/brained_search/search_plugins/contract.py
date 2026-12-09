"""Contrat des plugins de pipeline : modèles, constantes, validation, bornes.

Autonome : ce module ne dépend ni du chargement (:mod:`loader`) ni de la
découverte sur disque (:mod:`storage`). Il porte ce qu'un plugin importe pour
être valide (``PluginHit``, ``PluginOutput``, ``PluginContext``, le protocole
``SearchPlugin``), les bornes de sécurité (:func:`truncate_output`) et les
valeurs de contrat partagées (``TARGETS``, ``USES``, ``PROFILE_ALIASES``…).
"""

from __future__ import annotations

import inspect
import ipaddress
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol, runtime_checkable
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ..provider_plugins import _RESERVED_NAMES as _PROVIDER_RESERVED_NAMES

#: Version du contrat qu'un manifeste peut déclarer (``api_version``).
#: Un manifeste qui annonce une version supérieure est refusé au chargement,
#: avec un message explicite, plutôt que d'échouer plus tard à l'exécution.
API_VERSION = 1

#: Cibles du pipeline qu'un plugin peut déclarer.
Target = Literal["llm2", "scraper", "llm1", "output"]
#: Entrées du contexte qu'un plugin consomme.
Uses = Literal["brief", "keywords", "both"]

TARGETS: tuple[str, ...] = ("llm2", "scraper", "llm1", "output")
USES: tuple[str, ...] = ("brief", "keywords", "both")

#: Plafond absolu, quel que soit ce que le plugin ou sa configuration demande.
MAX_PLUGIN_RESULTS = 50
#: Nombre de résultats par défaut (même valeur que :class:`SearchPlugin`).
DEFAULT_PLUGIN_RESULTS = 10
#: Texte maximal d'un passage ou d'un document (caractères).
MAX_PASSAGE_CHARS = 20000
#: Extrait maximal d'un hit (caractères).
MAX_SNIPPET_CHARS = 4000
#: Titre maximal (caractères).
MAX_TITLE_CHARS = 300
#: Description maximale d'un plugin (manifeste) — aussi utilisée comme
#: description de l'outil MCP dynamique ``plugin_<nom>``.
MAX_DESCRIPTION_CHARS = 300
#: URL maximale conservée (caractères).
MAX_URL_CHARS = 2048
#: Longueur maximale d'un message d'erreur remonté à l'appelant.
MAX_ERROR_CHARS = 300
#: Poids par défaut d'un plugin (utilisé par la fusion côté orchestrateur).
DEFAULT_PLUGIN_WEIGHT = 0.8
#: Profil par défaut : un plugin sans déclaration sert tous les profils.
PIPELINE_PROFILES: tuple[str, ...] = ("fast", "balanced", "extended")
#: Alias acceptés pour les profils : anciens noms de profil et noms d'outils MCP.
PROFILE_ALIASES: dict[str, str] = {
    "fast": "fast",
    "balanced": "balanced",
    "extended": "extended",
    # anciens noms du troisième profil (``long`` puis ``deep``)
    "deep": "extended",
    "long": "extended",
    # noms des outils MCP correspondants
    "fast_search": "fast",
    "brained_search": "balanced",
    "deep_brained_search": "extended",
}
#: Valeur par défaut de ``local`` : un plugin est réputé distant tant qu'il
#: ne déclare pas le contraire.
DEFAULT_PLUGIN_LOCAL = False

#: Valeur par défaut de ``network`` : un test de plugin s'exécute réseau coupé
#: tant que le manifeste ne déclare pas que le plugin lit des pages. C'est une
#: **déclaration de besoin**, pas un droit : elle ne change rien au pipeline,
#: seulement l'environnement du test isolé.
DEFAULT_PLUGIN_NETWORK = False


#: Noms qu'un plugin de pipeline ne peut pas prendre : ceux déjà réservés par
#: les fournisseurs Web, plus les cibles et les étapes du pipeline (un plugin
#: nommé ``scraper`` serait confondu avec l'étape elle-même).
RESERVED_NAMES: frozenset[str] = frozenset(
    set(_PROVIDER_RESERVED_NAMES) | {"output", "llm1", "llm2", "scraper"}
)

_NAME_RE = re.compile(r"^[a-z0-9_]+$")


class PluginHit(BaseModel):
    """Un résultat brut fourni par un plugin ``llm2`` ou ``scraper``.

    Seuls les schémas ``http`` et ``https`` sont acceptés : une URL ``file:``
    ou ``ftp:`` n'est jamais une page à scraper. Les hôtes privés ou locaux ne
    sont **pas** refusés ici — un plugin local déclaré peut légitimement citer
    un service interne — mais le scraping applique ses propres gardes
    (``brained_search.scrape`` : schémas, hôtes bloqués, IP privées, DNS
    épinglé).
    """

    url: str
    title: str = ""
    snippet: str = ""

    @field_validator("url")
    @classmethod
    def _http_url_only(cls, value: str) -> str:
        """Refuse une URL vide, relative ou non HTTP(S)."""
        return validate_url(value)


def validate_url(value: object) -> str:
    """Valide une URL http(s) absolue et retourne sa forme nettoyée.

    Utilisée par :class:`PluginHit` et par les URL facultatives des passages et
    documents. Le message d'erreur est destiné au développeur du plugin.
    """
    if not isinstance(value, str):
        raise ValueError("URL absente : chaîne http(s) attendue")
    text = value.strip()
    if not text:
        raise ValueError("URL absente : chaîne http(s) attendue")
    try:
        parts = urlsplit(text)
    except ValueError as exc:  # pragma: no cover - urlsplit est très tolérant
        raise ValueError("URL illisible") from exc
    if parts.scheme.lower() not in ("http", "https"):
        raise ValueError("schéma refusé : http ou https attendu")
    if not parts.netloc or not parts.hostname:
        raise ValueError("URL sans hôte : http(s)://hôte/chemin attendu")
    return text


#: Une date de source lisible : ``YYYY-MM-DD`` (un préfixe plus long, comme un
#: horodatage ISO, est ramené à sa partie date), sinon rien.
_SOURCE_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")


def normalize_source_date(value: Any) -> Optional[str]:
    """Date de publication d'une source, normalisée ou ``None``.

    Règle du contrat : une date absente, vide ou illisible vaut ``None`` —
    elle n'est jamais corrigée ni inventée. ``"2019-07-22"`` passe tel quel,
    ``"2019-07-22T10:00:00Z"`` est ramené à ``"2019-07-22"``.
    """
    if not isinstance(value, str):
        return None
    match = _SOURCE_DATE_RE.match(value.strip())
    if not match:
        return None
    year, month, day = (int(part) for part in match.group(1).split("-"))
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


class PluginPassage(BaseModel):
    """Un passage déjà découpé, destiné à la cible ``llm1``.

    ``source`` est une URL ou un chemin lisible (fichier local indexé) ; il est
    affiché tel quel dans les références. ``url`` n'est renseignée que si la
    source est réellement consultable en ligne. ``date`` est la date de
    publication de la source quand le plugin la connaît (``YYYY-MM-DD``) :
    elle est transmise à sum_LLM comme indice de fraîcheur ; absente ou
    illisible, elle vaut ``None`` — un plugin ne l'invente jamais.
    """

    text: str
    source: str
    title: str = ""
    url: Optional[str] = None
    date: Optional[str] = None

    @field_validator("text")
    @classmethod
    def _text_required(cls, value: str) -> str:
        return _require_non_empty(value, "texte du passage")

    @field_validator("source")
    @classmethod
    def _source_required(cls, value: str) -> str:
        return _require_non_empty(value, "source du passage")

    @field_validator("url")
    @classmethod
    def _url_if_any(cls, value: Optional[str]) -> Optional[str]:
        return None if value in (None, "") else validate_url(value)

    @field_validator("date")
    @classmethod
    def _date_if_any(cls, value: Optional[str]) -> Optional[str]:
        return normalize_source_date(value)


class PluginDocument(BaseModel):
    """Le texte intégral d'une page, extrait par un plugin ``llm1``.

    Le découpage en passages et le comptage des jetons restent à
    l'orchestrateur : un plugin ne doit pas décider de la granularité finale.
    """

    text: str
    source: str
    title: str = ""
    url: Optional[str] = None

    @field_validator("text")
    @classmethod
    def _text_required(cls, value: str) -> str:
        return _require_non_empty(value, "texte du document")

    @field_validator("source")
    @classmethod
    def _source_required(cls, value: str) -> str:
        return _require_non_empty(value, "source du document")

    @field_validator("url")
    @classmethod
    def _url_if_any(cls, value: Optional[str]) -> Optional[str]:
        return None if value in (None, "") else validate_url(value)


def _require_non_empty(value: Any, label: str) -> str:
    """Chaîne non vide (les espaces seuls ne comptent pas)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} vide : texte non vide attendu")
    return value


class PluginOutput(BaseModel):
    """Ce que retourne un plugin.

    Une sortie ne mélange pas les familles : ``hits`` pour ``llm2``/``scraper``,
    ``passages``/``documents`` pour ``llm1``, ``data`` pour ``output``. Une
    sortie vide est permise : un plugin peut légitimement ne rien trouver.
    ``passages`` et ``documents`` peuvent coexister (même cible ``llm1``).
    """

    hits: list[PluginHit] = Field(default_factory=list)
    passages: list[PluginPassage] = Field(default_factory=list)
    documents: list[PluginDocument] = Field(default_factory=list)
    data: Optional[dict[str, Any]] = None

    @model_validator(mode="after")
    def _one_family(self) -> "PluginOutput":
        families: list[str] = []
        if self.hits:
            families.append("hits")
        if self.passages or self.documents:
            families.append("passages/documents")
        if self.data is not None:
            families.append("data")
        if len(families) > 1:
            raise ValueError(
                "sortie incohérente : " + " + ".join(families) + " — une "
                "sortie ne porte qu'une famille (hits pour llm2/scraper, "
                "passages/documents pour llm1, data pour output)"
            )
        return self


class PluginContext(BaseModel):
    """Contexte passé à ``SearchPlugin.search``.

    ``keyword_sets`` ne contient **que** les ensembles fournis par la requête :
    le brief n'y est jamais ajouté implicitement (un plugin qui veut les deux
    déclare ``uses = "both"``). ``timeout_s`` est le budget restant décidé par
    l'appelant : le plugin ne fixe pas lui-même la deadline.
    """

    model_config = ConfigDict(frozen=True)

    brief: str
    keyword_sets: list[list[str]]
    languages: list[str]
    user_id: Optional[str]
    timeout_s: float
    search_id: str = ""


@runtime_checkable
class SearchPlugin(Protocol):
    """Contrat structurel d'un plugin de pipeline.

    Aucune classe de base à hériter : les attributs et la coroutine ``search``
    suffisent (voir :func:`validate_plugin`).
    """

    name: str
    target: Target
    uses: Uses
    max_results: int

    async def search(self, ctx: PluginContext) -> PluginOutput:
        ...


@dataclass
class PluginServices:
    """Dépendances injectées dans les plugins.

    ``searxng`` est le fournisseur **partagé** : le réutiliser évite de créer
    un second client HTTP et un second sémaphore concurrents. ``config`` reprend
    les paramètres libres de ``config.toml`` (et les surcharges connues) ; les
    valeurs peuvent être sensibles, donc rien de ce dictionnaire n'est
    journalisé.

    ``fetch_url`` est la **seule** façon recommandée pour un plugin de lire une
    page : c'est un appelable asynchrone fourni par le runtime,
    ``await services.fetch_url(url, timeout=…)``, qui passe par le scraper du
    pipeline (:func:`brained_search.scrape.extract_page_content`) — mêmes
    garde-fous SSRF, robots.txt, plafond d'octets, délai et repli Jina. Il rend
    un dictionnaire ``{"url", "title", "text", "date", "passages"}`` borné.
    ``None`` quand aucun runtime n'est disponible (appel direct d'un plugin) :
    un plugin qui en a besoin doit alors lever une erreur courte et explicite,
    jamais ouvrir sa propre connexion réseau.

    ``parallel_search`` est l'unique autre voie réseau ouverte aux plugins :
    un appelable asynchrone
    (:func:`brained_search.parallel_service.parallel_web_search`)
    qui interroge le serveur MCP public de Parallel (``web_search`` seulement,
    sans inscription) et rend des extraits **normalisés et bornés**. L'endpoint
    est fixé côté serveur : un plugin ne choisit ni l'hôte ni l'outil. ``None``
    hors runtime : un plugin qui l'utilise lève alors une erreur courte et
    explicite.
    """

    searxng: Any = None
    config: dict[str, Any] = field(default_factory=dict)
    fetch_url: Any = None
    parallel_search: Any = None


# ---------------------------------------------------------------------------
# Validation et bornes
# ---------------------------------------------------------------------------


def validate_plugin(obj: Any) -> list[str]:
    """Valide structurellement un plugin ; retourne des erreurs lisibles.

    Ne lève pas et ne construit rien : c'est la porte d'entrée des objets
    chargés par import, dont on ne veut pas dépendre d'un héritage. Une liste
    vide signifie « conforme ».
    """
    errors: list[str] = []
    name = getattr(obj, "name", None)
    if not isinstance(name, str) or not _NAME_RE.match(name):
        errors.append("nom invalide : ^[a-z0-9_]+$ attendu")
    elif name in RESERVED_NAMES:
        errors.append(f"nom réservé : « {name} » est déjà utilisé par le pipeline")
    target = getattr(obj, "target", None)
    if target not in TARGETS:
        errors.append(
            "cible invalide : "
            + ", ".join(TARGETS)
            + " attendu (llm2, scraper, llm1, output)"
        )
    uses = getattr(obj, "uses", None)
    if uses not in USES:
        errors.append("usage invalide : brief, keywords ou both attendu")
    max_results = getattr(obj, "max_results", None)
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        errors.append("max_results doit être un entier")
    elif not 1 <= max_results <= MAX_PLUGIN_RESULTS:
        errors.append(f"max_results hors bornes : 1 à {MAX_PLUGIN_RESULTS} attendu")
    search = getattr(obj, "search", None)
    blocking = bool(getattr(obj, "blocking", False))
    if not callable(search):
        errors.append("search manquant : coroutine search(ctx) attendue")
    elif not blocking and not inspect.iscoroutinefunction(search):
        # ``blocking = True`` déclare une fonction synchrone, exécutée dans un
        # thread par le runtime (voir 4.md §4.42) : c'est le seul cas admis.
        errors.append("search doit être une coroutine (async def)")
    return errors


def validate_output_for_target(out: Any, target: str) -> list[str]:
    """Vérifie qu'une sortie correspond à la **cible** qui va la consommer.

    :class:`PluginOutput` interdit déjà de mélanger deux familles. Ici, la
    règle est plus stricte, par cible :

    - ``llm2`` et ``scraper`` : ``hits`` uniquement ;
    - ``llm1`` : ``passages`` et/ou ``documents`` ;
    - ``output`` : ``data`` uniquement (un dictionnaire).

    Une sortie vide est toujours acceptée (un plugin peut ne rien trouver).
    Retourne des erreurs lisibles, sans jamais lever. L'orchestrateur appelle
    cette fonction après :func:`truncate_output`.
    """
    if not isinstance(out, PluginOutput):
        return ["sortie invalide : PluginOutput attendu"]
    if target not in TARGETS:
        return [f"cible inconnue : {target!r} (llm2, scraper, llm1 ou output attendu)"]
    errors: list[str] = []
    has_hits = bool(out.hits)
    has_texts = bool(out.passages or out.documents)
    has_data = out.data is not None
    if target in ("llm2", "scraper"):
        if has_texts:
            errors.append(
                f"sortie pour {target} : passages/documents interdits "
                "(hits attendus)"
            )
        if has_data:
            errors.append(f"sortie pour {target} : data interdit (hits attendus)")
    elif target == "llm1":
        if has_hits:
            errors.append(
                "sortie pour llm1 : hits interdits (passages/documents attendus)"
            )
        if has_data:
            errors.append(
                "sortie pour llm1 : data interdit (passages/documents attendus)"
            )
    else:  # output
        if has_hits:
            errors.append("sortie pour output : hits interdits (data attendu)")
        if has_texts:
            errors.append(
                "sortie pour output : passages/documents interdits (data attendu)"
            )
        if out.data is not None and not isinstance(out.data, dict):
            errors.append("sortie pour output : data doit être un dictionnaire")
    return errors


def is_private_or_local_url(url: Any) -> bool:
    """Indique si une URL vise un hôte local, privé ou non résolvable publiquement.

    Aide **informative** pour l'orchestrateur et les interfaces : elle ne
    filtre rien et ne lève pas. ``True`` couvre ``localhost``, les domaines
    ``.local``/``.internal``, les hôtes sans point (``intranet``), les adresses
    IPv4/IPv6 privées, de bouclage, lien-local, réservées, multicast ou non
    spécifiées, ainsi que toute URL illisible ou non HTTP(S).

    Ce n'est **pas** un garde-fou SSRF : ``brained_search.scrape`` reste la
    barrière finale (schémas, DNS épinglé, IP rejetées) et refuse de toute
    façon une URL locale, même si un plugin la déclare ``local = true``. Le
    drapeau ``local`` du manifeste est purement déclaratif.
    """
    if not isinstance(url, str):
        return True
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return True
    if parts.scheme.lower() not in ("http", "https"):
        return True
    host = (parts.hostname or "").strip().lower().rstrip(".")
    if not host:
        return True
    if host == "localhost" or host.endswith(".localhost"):
        return True
    if host.endswith(".local") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Un nom sans point (``intranet``, ``searxng``) n'est pas public.
        return "." not in host
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _clip(value: Any, limit: int) -> str:
    """Tronque une valeur en chaîne, sans lever."""
    if value is None:
        text = ""
    elif isinstance(value, str):
        text = value
    else:
        try:
            text = str(value)
        except Exception:  # pragma: no cover - objet pathologique
            text = ""
    return text if len(text) <= limit else text[:limit]


def _clamp_results(value: Any) -> int:
    """Ramène ``max_results`` dans ``[0, MAX_PLUGIN_RESULTS]``."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = DEFAULT_PLUGIN_RESULTS
    return max(0, min(number, MAX_PLUGIN_RESULTS))


def _clamp_passage_chars(value: Any) -> int:
    """Ramène la taille d'un passage/document dans ``[1, MAX_PASSAGE_CHARS]``."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = MAX_PASSAGE_CHARS
    return max(1, min(number, MAX_PASSAGE_CHARS))


def _bounded_hit(hit: Any) -> Optional[PluginHit]:
    """Copie bornée d'un hit ; ``None`` si l'entrée est inexploitable."""
    try:
        return PluginHit(
            url=_clip(getattr(hit, "url", ""), MAX_URL_CHARS),
            title=_clip(getattr(hit, "title", ""), MAX_TITLE_CHARS),
            snippet=_clip(getattr(hit, "snippet", ""), MAX_SNIPPET_CHARS),
        )
    except (ValidationError, TypeError, AttributeError):
        return None


def _bounded_passage(passage: Any, text_limit: int) -> Optional[PluginPassage]:
    """Copie bornée d'un passage ; ``None`` si l'entrée est inexploitable."""
    try:
        return PluginPassage(
            text=_clip(getattr(passage, "text", ""), text_limit),
            source=_clip(getattr(passage, "source", ""), MAX_URL_CHARS),
            title=_clip(getattr(passage, "title", ""), MAX_TITLE_CHARS),
            url=getattr(passage, "url", None),
            date=getattr(passage, "date", None),
        )
    except (ValidationError, TypeError, AttributeError):
        return None


def _bounded_document(document: Any, text_limit: int) -> Optional[PluginDocument]:
    """Copie bornée d'un document ; ``None`` si l'entrée est inexploitable."""
    try:
        return PluginDocument(
            text=_clip(getattr(document, "text", ""), text_limit),
            source=_clip(getattr(document, "source", ""), MAX_URL_CHARS),
            title=_clip(getattr(document, "title", ""), MAX_TITLE_CHARS),
            url=getattr(document, "url", None),
        )
    except (ValidationError, TypeError, AttributeError):
        return None


def truncate_output(
    out: PluginOutput,
    max_results: int,
    max_passage_chars: int = MAX_PASSAGE_CHARS,
) -> PluginOutput:
    """Copie bornée d'une sortie de plugin.

    - ``hits``, ``passages`` et ``documents`` sont coupés à ``max_results``,
      lui-même plafonné à :data:`MAX_PLUGIN_RESULTS` ;
    - textes de passage/document : ``max_passage_chars`` (plafonné à
      :data:`MAX_PASSAGE_CHARS`) ;
    - extraits : :data:`MAX_SNIPPET_CHARS`, titres : :data:`MAX_TITLE_CHARS`,
      URL : :data:`MAX_URL_CHARS` ;
    - l'objet d'origine n'est pas modifié ;
    - ne lève pas : une entrée inexploitable est écartée, une valeur non
      convertible prend sa borne par défaut.
    """
    limit = _clamp_results(max_results)
    passage_limit = _clamp_passage_chars(max_passage_chars)
    source = out if isinstance(out, PluginOutput) else None
    if source is None:
        return PluginOutput()

    hits: list[PluginHit] = []
    for hit in list(source.hits or [])[:limit]:
        bounded_hit = _bounded_hit(hit)
        if bounded_hit is not None:
            hits.append(bounded_hit)

    passages: list[PluginPassage] = []
    for passage in list(source.passages or [])[:limit]:
        bounded_passage = _bounded_passage(passage, passage_limit)
        if bounded_passage is not None:
            passages.append(bounded_passage)

    documents: list[PluginDocument] = []
    for document in list(source.documents or [])[:limit]:
        bounded_document = _bounded_document(document, passage_limit)
        if bounded_document is not None:
            documents.append(bounded_document)

    data = source.data
    if not isinstance(data, dict):
        data = None
    else:
        data = dict(data)

    try:
        return PluginOutput(
            hits=hits, passages=passages, documents=documents, data=data
        )
    except ValidationError:  # pragma: no cover - incohérence impossible ici
        return PluginOutput(hits=hits) if hits else PluginOutput()


# ---------------------------------------------------------------------------
# Erreurs
# ---------------------------------------------------------------------------


def _exc_text(exc: BaseException) -> str:
    """Message d'erreur court (le message d'une exception de plugin est tronqué)."""
    try:
        message = str(exc)
    except Exception:  # pragma: no cover - exception pathologique
        message = ""
    text = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    return _clip(text, MAX_ERROR_CHARS)
