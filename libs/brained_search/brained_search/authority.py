"""Registre d'autorité : sources officielles, institutionnelles et de référence.

Un domaine ``.gov`` est une source officielle aux États-Unis, mais ``.gov.be``
n'existe pas : la règle « suffixe officiel » de :mod:`llm2` ne tient que pour
quelques pays. Ce module porte donc un **registre par pays** (France, Belgique,
Suisse, Canada, Royaume-Uni, États-Unis, Allemagne, Espagne, Italie, Portugal),
plus une entrée internationale toujours appliquée (``int`` : Union européenne,
ONU, OMS, organisations intergouvernementales).

Trois niveaux (:data:`AUTHORITY_TIERS`), du plus fort au plus faible :

- ``official`` : administration, agence publique, sécurité sociale ;
- ``institutional`` : établissement public, institut, agence sanitaire ;
- ``reference`` : presse spécialisée et comparateurs de consommateurs
  reconnus — utiles, jamais officiels.

Le module est **pur et hors ligne** : aucune requête, aucun cache, aucune
dépendance. :func:`authority_tier` répond ``""`` (aucun niveau) pour un domaine
inconnu : l'absence de preuve n'est pas une preuve d'autorité. Les constantes de
bonus (:data:`RERANK_BOOST`, :data:`FUSION_BOOST`, :data:`TOP_N`) sont lues par
l'orchestrateur ; elles ne changent rien ici.

Précision avant rappel : un domaine incertain n'est **pas** dans le registre.
"""

from __future__ import annotations

from typing import Optional

#: Modes du registre (voir ``BrainedSearchConfig.authority_mode``).
AUTHORITY_MODES = ("registry", "weighted", "off")
AUTHORITY_MODE_DEFAULT = "registry"

#: Pays du registre ; ``auto`` déduit le pays de la langue de la requête.
AUTHORITY_COUNTRIES = (
    "auto",
    "fr",
    "be",
    "ch",
    "ca",
    "uk",
    "us",
    "de",
    "es",
    "it",
    "pt",
    "nl",
)
AUTHORITY_COUNTRY_DEFAULT = "auto"

#: Niveaux d'autorité, du plus fort au plus faible (ordre de résolution).
AUTHORITY_TIERS = ("official", "institutional", "reference")

#: Registre : pays → niveau → ``{"suffixes": (...), "hosts": (...)}``.
#: Un suffixe couvre le domaine et ses sous-domaines (``.gouv.fr``) ; un hôte
#: couvre l'hôte exact et ses sous-domaines (``ameli.fr``). L'entrée ``int``
#: s'applique quel que soit le pays.
REGISTRY: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {
    "int": {
        "official": {
            "suffixes": ("europa.eu", "who.int", "un.org"),
            "hosts": ("icrc.org", "wto.org"),
        },
        "institutional": {
            "suffixes": (),
            "hosts": ("oecd.org", "worldbank.org"),
        },
        "reference": {
            "suffixes": (),
            "hosts": ("cnet.com",),
        },
    },
    "fr": {
        "official": {
            "suffixes": (".gouv.fr",),
            "hosts": (
                "service-public.fr",
                "service-public.gouv.fr",
                "ameli.fr",
                "urssaf.fr",
                "sante.fr",
                "assurance-maladie.fr",
                "banque-france.fr",
                "arcep.fr",
                "cnil.fr",
                "defenseurdesdroits.fr",
                "caf.fr",
                "france-travail.fr",
                "pole-emploi.fr",
            ),
        },
        "institutional": {
            "suffixes": (),
            "hosts": (
                "has-sante.fr",
                "santepubliquefrance.fr",
                "anses.fr",
                "inserm.fr",
                "vaccination-info-service.fr",
                "inc-conso.fr",
            ),
        },
        "reference": {
            "suffixes": (),
            "hosts": (
                "quechoisir.org",
                "que-choisir.org",
                "vidal.fr",
                "60millions-mag.com",
                "lesnumeriques.com",
                "ufc-que-choisir.fr",
                "previssima.fr",
            ),
        },
    },
    "be": {
        "official": {
            "suffixes": (".fgov.be",),
            "hosts": ("belgium.be", "socialsecurity.be"),
        },
        "institutional": {"suffixes": (), "hosts": ()},
        "reference": {"suffixes": (), "hosts": ("test-achats.be",)},
    },
    "ch": {
        "official": {
            "suffixes": (".admin.ch",),
            "hosts": ("ch.ch",),
        },
        "institutional": {"suffixes": (), "hosts": ()},
        "reference": {"suffixes": (), "hosts": ()},
    },
    "ca": {
        "official": {
            "suffixes": (".gc.ca", ".gouv.qc.ca"),
            "hosts": ("canada.ca", "quebec.ca"),
        },
        "institutional": {"suffixes": (), "hosts": ()},
        "reference": {"suffixes": (), "hosts": ("opc.ca",)},
    },
    "uk": {
        "official": {
            "suffixes": (".gov.uk", ".nhs.uk"),
            "hosts": ("nhs.uk",),
        },
        "institutional": {
            "suffixes": (),
            "hosts": ("moneyhelper.org.uk",),
        },
        "reference": {"suffixes": (), "hosts": ("which.co.uk",)},
    },
    "us": {
        "official": {
            "suffixes": (".gov", ".mil"),
            "hosts": (
                "usa.gov",
                "consumerfinance.gov",
                "ftc.gov",
                "fda.gov",
                "cdc.gov",
                "medicare.gov",
                "irs.gov",
            ),
        },
        "institutional": {"suffixes": (), "hosts": ()},
        "reference": {
            "suffixes": (),
            "hosts": ("mayoclinic.org", "consumerreports.org", "health.harvard.edu"),
        },
    },
    "de": {
        "official": {
            "suffixes": (),
            "hosts": (
                "bundesregierung.de",
                "gesetze-im-internet.de",
                "zoll.de",
                "destatis.de",
                "arbeitsagentur.de",
                "bundesfinanzministerium.de",
                "rki.de",
                "bzga.de",
                "deutsche-rentenversicherung.de",
            ),
        },
        "institutional": {
            "suffixes": (),
            "hosts": ("verbraucherzentrale.de",),
        },
        "reference": {"suffixes": (), "hosts": ("stiftung-warentest.de",)},
    },
    "es": {
        "official": {
            "suffixes": (".gob.es",),
            "hosts": ("sepe.es", "seg-social.es"),
        },
        "institutional": {"suffixes": (), "hosts": ()},
        "reference": {"suffixes": (), "hosts": ("ocu.org",)},
    },
    "it": {
        "official": {
            "suffixes": (".gov.it",),
            "hosts": ("inps.it", "istat.it"),
        },
        "institutional": {"suffixes": (), "hosts": ()},
        "reference": {"suffixes": (), "hosts": ("altroconsumo.it",)},
    },
    "pt": {
        "official": {
            "suffixes": (".gov.pt",),
            "hosts": ("seg-social.pt",),
        },
        "institutional": {"suffixes": (), "hosts": ()},
        "reference": {"suffixes": (), "hosts": ()},
    },
}

#: Bonus de **reclassement** (facteur multiplicatif du score de pertinence)
#: appliqué par l'orchestrateur, par mode puis par niveau.
#: ``registry`` : les sources officielles passent devant à qualité comparable
#: sans écraser une page nettement plus pertinente ; ``weighted`` : elles
#: passent devant, quitte à écraser.
#: Mesuré avec la pénalité commerciale 0.8 : l'officiel 20.9 × 1.3 = 27.2
#: passe devant le comparateur 32.2 × 0.8 = 25.8.
RERANK_BOOST: dict[str, dict[str, float]] = {
    # ``reference`` à 1.15 : un comparateur reconnu pèse plus qu'une page commerciale.
    "registry": {"official": 1.3, "institutional": 1.08, "reference": 1.15},
    "weighted": {"official": 1.5, "institutional": 1.25, "reference": 1.1},
}

#: Bonus de **fusion** (poids des sources officielles quand elles sont
#: fusionnées) ; vide en mode ``registry`` : la fusion y reste neutre.
FUSION_BOOST: dict[str, dict[str, float]] = {
    "weighted": {"official": 1.5, "institutional": 1.2, "reference": 1.05},
}

#: Place réservée aux sources officielles dans les ``k`` premières URL
#: (mode ``weighted`` seulement) : au moins ``min_official`` pages officielles
#: quand le vivier en contient.
TOP_N: dict[str, dict[str, int]] = {
    "weighted": {"k": 10, "min_official": 2},
}

#: Régions qui changent le pays d'une langue (``fr-CA`` n'est pas la France).
_REGION_COUNTRIES = {
    "ca": "ca",
    "be": "be",
    "ch": "ch",
    "us": "us",
    "gb": "uk",
    "uk": "uk",
}

#: Langues sans région : le pays du registre correspondant.
_BASE_COUNTRIES = {
    "fr": "fr",
    "de": "de",
    "es": "es",
    "it": "it",
    "pt": "pt",
    "nl": "nl",
}

#: Pays déduits du domaine de premier niveau : à défaut de langue, le domaine
#: parle de lui-même (``ameli.fr`` est français quel que soit l'appelant).
_TLD_COUNTRIES = {
    "fr": "fr",
    "be": "be",
    "ch": "ch",
    "ca": "ca",
    "uk": "uk",
    "us": "us",
    "de": "de",
    "es": "es",
    "it": "it",
    "pt": "pt",
    "nl": "nl",
}


def normalize_authority_mode(value) -> str:
    """``registry``, ``weighted`` ou ``off`` (défaut ``registry``).

    Une valeur inconnue ne casse rien : elle retombe sur le mode par défaut,
    comme :func:`brained_search.config.normalize_quota_mode`.
    """
    text = str(value or "").strip().lower()
    return text if text in AUTHORITY_MODES else AUTHORITY_MODE_DEFAULT


def normalize_authority_country(value) -> str:
    """Pays du registre, ou ``auto`` pour le déduire de la langue."""
    text = str(value or "").strip().lower()
    return text if text in AUTHORITY_COUNTRIES else AUTHORITY_COUNTRY_DEFAULT


def country_from_lang(lang: Optional[str]) -> str:
    """Pays du registre déduit d'un code de langue, ou ``""`` (aucun pays).

    ``fr-CA`` → ``ca``, ``fr-BE`` → ``be``, ``fr-CH`` → ``ch``, ``en-GB`` →
    ``uk``, ``en-US`` → ``us``, ``de-AT`` → ``de`` ; ``en`` seul ne désigne
    aucun pays.
    """
    text = str(lang or "").strip().lower().replace("_", "-")
    if not text:
        return ""
    base, _, region = text.partition("-")
    if base in ("fr", "en") and region in _REGION_COUNTRIES:
        return _REGION_COUNTRIES[region]
    return _BASE_COUNTRIES.get(base, "")


def _host(url: str) -> str:
    """Hôte sans ``www.`` — même définition que le filtre de présélection.

    Import différé : :mod:`llm2` importe :mod:`config`, qui importe ce module.
    """
    from .llm2 import root_domain

    return root_domain(url)


def _country_from_host(host: str) -> str:
    """Pays déduit du domaine de premier niveau, ou ``""`` (voir la table)."""
    return _TLD_COUNTRIES.get(host.rsplit(".", 1)[-1], "")


def _covers(host: str, entry: str) -> bool:
    """Vrai si ``entry`` désigne ``host`` ou l'un de ses sous-domaines."""
    entry = str(entry or "").strip().lower().lstrip(".")
    if not entry:
        return False
    return host == entry or host.endswith("." + entry)


def _in_entry(host: str, entry: dict) -> bool:
    """Vrai si l'hôte tombe dans les suffixes ou les hôtes d'une entrée."""
    if any(_covers(host, suffix) for suffix in entry.get("suffixes", ())):
        return True
    return any(_covers(host, known) for known in entry.get("hosts", ()))


def authority_tier(url: str, country: str = "auto", lang: Optional[str] = None) -> str:
    """Niveau d'autorité d'une URL (``""`` si le registre ne la connaît pas).

    L'entrée internationale et celle du pays s'appliquent toutes deux ; les
    niveaux sont essayés du plus fort au plus faible. ``country="auto"``
    résout le pays par la langue (``lang``), puis par le domaine lui-même
    (``.fr``) ; sans aucun des deux, seule l'entrée internationale s'applique.
    """
    host = _host(url)
    if not host:
        return ""
    resolved = normalize_authority_country(country)
    if resolved == AUTHORITY_COUNTRY_DEFAULT:
        resolved = country_from_lang(lang) or _country_from_host(host)
    registries = [REGISTRY["int"], REGISTRY.get(resolved) or {}]
    for tier in AUTHORITY_TIERS:
        for registry in registries:
            entry = registry.get(tier)
            if entry and _in_entry(host, entry):
                return tier
    return ""
