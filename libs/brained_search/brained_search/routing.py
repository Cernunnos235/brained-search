"""Routage des recherches Web par **langue** : quels moteurs, quel pays de SERP.

Une requête SearXNG n'accepte qu'une langue et SearXNG fait l'**union** du
paramètre ``engines`` et des moteurs de chaque catégorie demandée : envoyer
``github`` ou ``arxiv`` pour un ensemble de mots-clés français rend une page
anglaise hors sujet, et envoyer ``gmx`` (moteur allemand) pour un ensemble
anglais rend du bruit. Ce module porte donc la seule table qui dit, moteur par
moteur, quelles langues il sert réellement — et la table des langues de
l'application (pays du SERP, locale, moteurs natifs).

Trois règles, sans exception :

1. un moteur **absent** de :data:`ENGINE_LANGUAGES` sert **toutes** les langues
   (agrégateurs et API bibliographiques multilingues) ;
2. un moteur **présent** ne sert que les langues listées — ``github`` et
   ``arxiv`` servent l'anglais, ``qwant`` le français, ``gmx`` l'allemand ;
3. si le filtrage vide la liste d'une catégorie (``medical`` pour un ensemble
   français : Europe PMC et PubMed sont anglophones), la liste retombe sur les
   **moteurs généraux de la langue** (:func:`fallback_engines`), jamais sur un
   ensemble muet.

La langue demandée n'est pas normalisée en silence : ``zh-Hans``, ``fr-CA`` et
``en-GB`` gardent leur code (SearXNG et les SERP savent quoi en faire), seule la
**langue de base** sert à choisir les moteurs et le pays.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Pays du SERP par langue de base (``gl`` de Decodo/ReefAPI, ``cc`` de Bing).
#: Une langue sans région explicite reçoit ce pays ; une région explicite
#: (``fr-CA``) passe avant cette table, et une langue hors table garde le pays
#: réglé par la configuration.
LANGUAGE_COUNTRIES: dict[str, str] = {
    "en": "US",
    "fr": "FR",
    "de": "DE",
    "es": "ES",
    "it": "IT",
    "pt": "PT",
    "nl": "NL",
    "sv": "SE",
    "da": "DK",
    "fi": "FI",
    "no": "NO",
    "pl": "PL",
    "ru": "RU",
    "uk": "UA",
    "cs": "CZ",
    "ro": "RO",
    "hu": "HU",
    "el": "GR",
    "tr": "TR",
    "ar": "SA",
    "he": "IL",
    "zh": "CN",
    "ja": "JP",
    "ko": "KR",
    "vi": "VN",
    "th": "TH",
    "id": "ID",
    "hi": "IN",
}


@dataclass(frozen=True)
class Language:
    """Une langue de recherche et ce qu'elle change dans le routage.

    ``native`` sont les moteurs SearXNG **natifs** de la langue (interrogés en
    plus des agrégateurs quand une catégorie n'a aucun moteur pour elle) ;
    ``locale`` est la valeur envoyée au SERP (``hl`` de Google, ``locale`` de
    Decodo).
    """

    code: str
    label: str
    country: str
    locale: str
    native: tuple[str, ...] = field(default=())


#: Langues ayant une particularité de routage (moteur natif). Toute autre
#: langue est acceptée : elle garde son code, son pays vient de
#: LANGUAGE_COUNTRIES, et elle utilise les moteurs généraux.
#:
#: Chaque moteur natif cité ici doit exister dans le catalogue de l'instance
#: SearXNG (vérifié sur le catalogue amont : ``seznam`` y est, en
#: ``disabled: true``, donc chargé et interrogeable par son nom — comme
#: ``baidu``, ``naver``, ``qwant``, ``gmx`` et ``yandex``). ``goo`` (japonais) a
#: été retiré du catalogue SearXNG : le déclarer ferait échouer l'ensemble
#: japonais en ``strict_engines``, donc le japonais n'a plus de moteur natif et
#: suit les moteurs généraux.
LANGUAGES: tuple[Language, ...] = (
    Language("en", "English", "US", "en"),
    Language("zh", "Chinese", "CN", "zh", ("baidu",)),
    Language("fr", "French", "FR", "fr", ("qwant",)),
    Language("de", "German", "DE", "de", ("gmx",)),
    Language("ru", "Russian", "RU", "ru", ("yandex",)),
    Language("ko", "Korean", "KR", "ko", ("naver",)),
    Language("cs", "Czech", "CZ", "cs", ("seznam",)),
)

_LANGUAGES_BY_CODE: dict[str, Language] = {lang.code: lang for lang in LANGUAGES}

#: Profil anglais : la langue de référence du catalogue SearXNG (les agrégateurs
#: sont anglais par défaut). Une langue sans particularité n'y retombe plus, elle
#: reçoit un profil neutre (:func:`language_profile`).
DEFAULT_LANGUAGE = _LANGUAGES_BY_CODE["en"]

#: Moteurs qui ne servent **qu'une ou quelques** langues. Tout moteur absent
#: d'ici sert toutes les langues (règle 1 du module) : n'y ajouter qu'un moteur
#: dont la sortie est réellement dans une langue.
ENGINE_LANGUAGES: dict[str, tuple[str, ...]] = {
    # Moteurs natifs d'une langue (ajoutés par :func:`fallback_engines`).
    "qwant": ("fr",),
    "gmx": ("de",),
    "yandex": ("ru", "uk", "be"),
    "baidu": ("zh",),
    "naver": ("ko",),
    "seznam": ("cs",),
    # Index anglophones : le code est leur langue de travail, pas une option.
    "github": ("en",),
    "stackoverflow": ("en",),
    "arxiv": ("en",),
    "pubmed": ("en",),
    "europepmc": ("en",),
    "semantic scholar": ("en",),
    "dblp": ("en",),
    "reddit": ("en",),
    # HN Algolia indexe les histoires de Hacker News, en anglais ; GDELT est
    # absent de cette table : il indexe la presse de plus de 65 langues.
    "hackernews": ("en",),
    # HAL est l'archive ouverte française : ses dépôts sont en français et en
    # anglais, rarement ailleurs (4.md §4.38). Crossref n'a pas d'entrée : ses
    # métadonnées couvrent toutes les langues, et son API n'a pas de filtre de
    # langue.
    "hal": ("fr", "en"),
}

#: Agrégateurs multilingues : ils acceptent un paramètre de langue et rendent
#: réellement des pages dans cette langue. C'est la base du repli.
GENERAL_ENGINES: tuple[str, ...] = ("brave", "duckduckgo", "google", "startpage")


def base_code(code: str) -> str:
    """Langue de base d'un code BCP 47 (``fr-CA`` → ``fr``, ``zh-Hans`` → ``zh``)."""
    return str(code or "").strip().replace("_", "-").split("-")[0].lower() or "en"


def language_profile(code: str) -> Language:
    """Profil d'une langue ; une langue sans particularité reçoit un profil neutre
    (son propre code, son pays de LANGUAGE_COUNTRIES, aucun moteur natif)."""
    base = base_code(code)
    known = _LANGUAGES_BY_CODE.get(base)
    if known:
        return known
    return Language(base, base, LANGUAGE_COUNTRIES.get(base, "US"), base)


def country_of(code: str) -> str:
    """Pays du SERP d'une langue : région explicite, sinon table, sinon profil.

    ``fr-CA`` → ``CA`` (Google Canada en français), ``fr`` → ``FR``, ``da`` →
    ``DK`` (via :data:`LANGUAGE_COUNTRIES`) ; une langue absente des deux tables
    garde le pays du profil neutre, ``US``.
    """
    parts = str(code or "").strip().replace("_", "-").split("-")
    region = next(
        (part.upper() for part in parts[1:] if len(part) == 2 and part.isalpha()), ""
    )
    return region or LANGUAGE_COUNTRIES.get(
        base_code(code), language_profile(code).country
    )


def serp_scope(code: str) -> tuple[str, str]:
    """Couple ``(gl, locale)`` envoyé au SERP pour une langue (pays, langue).

    ``hl`` / ``locale`` est la **langue** (``en``, ``fr``, ``zh``), jamais
    l'identifiant régional : un ``zh-CN`` envoyé comme locale fait répondre
    Google dans une variante que le contrat de l'application ne distingue pas.
    """
    return country_of(code), base_code(code)


def languages_of(engine: str) -> tuple[str, ...] | None:
    """Langues servies par un moteur ; ``None`` = toutes."""
    return ENGINE_LANGUAGES.get(str(engine or "").strip().lower())


def serves_language(engine: str, code: str) -> bool:
    """Vrai quand le moteur rend réellement des pages dans cette langue."""
    langs = languages_of(engine)
    return True if langs is None else base_code(code) in langs


def engines_for_language(engines, code: str) -> list[str]:
    """Moteurs d'une liste qui servent la langue demandée (ordre conservé).

    Une liste vide reste vide : c'est l'appelant qui décide de retomber sur
    :func:`fallback_engines` (ou de ne pas filtrer du tout, comme une sélection
    explicite de l'utilisateur).
    """
    return [str(engine) for engine in (engines or []) if serves_language(engine, code)]


def fallback_engines(code: str) -> list[str]:
    """Moteurs généraux d'une langue, natifs d'abord.

    Utilisé quand aucune source d'une catégorie ne sert la langue (``medical``
    en français) : mieux vaut interroger les moteurs généraux de la langue que
    rendre un ensemble muet, et la trace dit lequel a répondu.
    """
    profile = language_profile(code)
    engines: list[str] = []
    for name in (*profile.native, *GENERAL_ENGINES):
        if name not in engines:
            engines.append(name)
    return engines


def languages_table() -> list[dict]:
    """Table ``langue → pays, locale, moteurs natifs`` (matériau de la doc)."""
    return [
        {
            "code": lang.code,
            "label": lang.label,
            "country": lang.country,
            "locale": lang.locale,
            "native": list(lang.native),
        }
        for lang in LANGUAGES
    ]
