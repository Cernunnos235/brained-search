"""Référence des réglages de la recherche, **générée depuis le code**.

Un document écrit à la main finit toujours par dériver : la liste des clés de
profil, leurs bornes et les options de requête vivent dans ``config.py`` et
``models.py``. Ce module les relit à l'exécution et les rend dans deux formes :

- :func:`render_markdown` — le tableau lisible (l'agent d'optimisation le lit
  au lieu d'une liste recopiée dans son prompt) ;
- :func:`settings_catalog` / :func:`effective_profile` — les mêmes données en
  JSON, avec la **provenance** de chaque valeur effective.

Règle absolue : aucune valeur secrète ne sort d'ici. Les clés d'API ne sont
décrites que par leur **nom**, et l'état ``configured`` (vrai/faux) est calculé
par l'appelant, jamais la valeur elle-même.

Ce module ne lit ni l'environnement ni le disque : il décrit le **vocabulaire**
des réglages. Les valeurs effectives viennent de
:class:`brained_search.config.BrainedSearchConfig` et, côté application, de
``<données>/profiles.json`` (voir ``ktem.optimizer_kit``).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Optional

from .config import PROFILE_OVERRIDE_KEYS, PROFILE_TOOLS, PROFILES, resolve_profile
from .models import SearchOptions

#: Clés de profil qui décrivent le découpage du pipeline et ne sont **pas**
#: modifiables (ni par la GUI, ni par un agent) : elles vivent dans le code.
CODE_ONLY_KEYS = ("stage_caps", "stage_share", "locks")

#: Effet d'une clé de profil sur la recherche, en une phrase.
PROFILE_KEY_EFFECTS: dict[str, str] = {
    "deadline_s": (
        "Délai global de la recherche ; toutes les étapes se partagent ce budget"
    ),
    "results_per_query": (
        "Résultats demandés à chaque fournisseur par requête : élargit le vivier "
        "soumis à la présélection"
    ),
    "max_urls": "Pages Web lues : la largeur de la recherche",
    "reserve_urls": (
        "Pages de secours tentées pour remplacer celles qui échouent (aucune "
        "garantie d'être lues)"
    ),
    "rag_top_k": "Passages récupérés par requête dans les documents internes",
    "max_passages": "Plafond de passages envoyés à sum_LLM (contexte de synthèse)",
    "max_tokens": "Budget approximatif de tokens du contexte de sum_LLM",
    "max_passages_per_url": "Profondeur lue dans une même page",
    "max_per_domain": "Passages retenus par domaine (diversité des sources)",
    "max_keyword_sets": "Ensembles de mots-clés acceptés par la recherche",
    "use_llm2": (
        "Présélection des URL par sel_LLM ; à False, le repli par règles "
        "(BM25 + fraîcheur + rang) sélectionne"
    ),
    "query_variants": (
        "Variantes de requêtes demandées à sel_LLM : rappel en plus, tokens et "
        "latence en plus"
    ),
    "second_pass": (
        "Second tour Web ciblé sur les manques de la synthèse ; la seconde "
        "synthèse remplace la première"
    ),
    "synthesize": (
        "Appel de sum_LLM ; à False (fast_search) la recherche rend les extraits "
        "bruts"
    ),
}

#: Effet des clés réservées au code.
CODE_ONLY_EFFECTS: dict[str, str] = {
    "stage_caps": (
        "Plafond en secondes de chaque étape (recherche, présélection, scraping) : "
        "empêche une étape lente de manger la deadline"
    ),
    "stage_share": (
        "Même rôle, exprimé en parts de la deadline (search 0.16, select 0.12, "
        "scrape 0.30) : garde le temps de synthèse quelle que soit la deadline"
    ),
    "locks": (
        "Options que l'outil n'expose pas (l'interface les verrouille) : "
        "query_variants/second_pass hors de leur profil"
    ),
}

#: Fournisseurs Web et de scraping connus du code.
#:
#: ``key_attr`` : attribut de :class:`BrainedSearchConfig` qui porte la clé (lu
#: seulement pour savoir s'il est vide). ``env`` : variable d'environnement qui
#: alimente cet attribut. ``cost`` : ``free``, ``quota`` ou ``paid``. ``role`` :
#: ce que le fournisseur apporte, en une phrase, tel que le routage l'utilise.
PROVIDERS: tuple[dict[str, str], ...] = (
    {
        "name": "searxng",
        "env": "SEARXNG_URL",
        "key_attr": "",
        "cost": "free",
        "role": (
            "Métarecherche auto-hébergée : socle de tous les ensembles de mots-clés"
        ),
    },
    {
        "name": "langsearch",
        "env": "LANGSEARCH_API_KEY",
        "key_attr": "langsearch_api_key",
        "cost": "quota",
        "role": "Second fournisseur généraliste, interrogé en parallèle de SearXNG",
    },
    {
        "name": "anysearch",
        "env": "ANYSEARCH_API_KEY",
        "key_attr": "anysearch_api_key",
        "cost": "quota",
        "role": "17 domaines verticaux (code, académique…) selon la catégorie",
    },
    {
        "name": "openalex",
        "env": "OPENALEX_API_KEY",
        "key_attr": "openalex_api_key",
        "cost": "free",
        "role": "Index scientifique gratuit ; clé facultative (budget propre)",
    },
    {
        "name": "semantic_scholar",
        "env": "SEMANTIC_SCHOLAR_API_KEY",
        "key_attr": "semantic_scholar_api_key",
        "cost": "free",
        "role": "Second index scientifique, anglophone ; clé facultative",
    },
    {
        "name": "hal",
        "env": "HAL_URL",
        "key_attr": "",
        "cost": "free",
        "role": "Archive ouverte francophone",
    },
    {
        "name": "arxiv",
        "env": "ARXIV_URL",
        "key_attr": "",
        "cost": "free",
        "role": "Prépublications ; l'API remplace le moteur SearXNG homonyme",
    },
    {
        "name": "crossref",
        "env": "CROSSREF_URL",
        "key_attr": "",
        "cost": "free",
        "role": "Métadonnées d'articles (DOI)",
    },
    {
        "name": "dblp",
        "env": "DBLP_URL",
        "key_attr": "",
        "cost": "free",
        "role": "Bibliographie informatique, servie seule (pas de moteur d'instance)",
    },
    {
        "name": "unpaywall",
        "env": "UNPAYWALL_EMAIL",
        "key_attr": "",
        "cost": "free",
        "role": "Accès libre aux articles (adresse de contact requise)",
    },
    {
        "name": "stackexchange",
        "env": "STACKEXCHANGE_API_KEY",
        "key_attr": "stackexchange_api_key",
        "cost": "free",
        "role": "Questions/réponses techniques",
    },
    {
        "name": "github",
        "env": "GITHUB_TOKEN",
        "key_attr": "",
        "cost": "free",
        "role": "Dépôts et documentation de code",
    },
    {
        "name": "github_code",
        "env": "GITHUB_TOKEN",
        "key_attr": "github_token",
        "cost": "free",
        "role": "Fichiers des dépôts (recherche de code) ; jeton obligatoire",
    },
    {
        "name": "hackernews",
        "env": "HACKERNEWS_URL",
        "key_attr": "",
        "cost": "free",
        "role": "Actualité technique",
    },
    {
        "name": "gdelt",
        "env": "GDELT_URL",
        "key_attr": "",
        "cost": "free",
        "role": "Actualité mondiale",
    },
    {
        "name": "decodo",
        "env": "DECODO_API_KEY",
        "key_attr": "decodo_api_key",
        "cost": "paid",
        "role": "SERP Google en-US du créneau payant (premier ensemble)",
    },
    {
        "name": "reefapi",
        "env": "REEFAPI_API_KEY",
        "key_attr": "reefapi_api_key",
        "cost": "paid",
        "role": "SERP de secours du même créneau (Bing 1 crédit, Brave 2)",
    },
    {
        "name": "keenable",
        "env": "KEENABLE_API_KEY",
        "key_attr": "keenable_api_key",
        "cost": "paid",
        "role": "Index Web du créneau à quota ; gratuit et limité par IP sans clé",
    },
    {
        "name": "brightdata",
        "env": "BRIGHTDATA_API_KEY",
        "key_attr": "brightdata_api_key",
        "cost": "paid",
        "role": "Canal chinois (Baidu) des catégories techniques ; clé et zone",
    },
    {
        "name": "serpapi",
        "env": "SERPAPI_API_KEY",
        "key_attr": "serpapi_api_key",
        "cost": "paid",
        "role": "Conservé mais hors routage (désactivé par défaut)",
    },
    {
        "name": "jina",
        "env": "JINA_API_KEY",
        "key_attr": "jina_api_key",
        "cost": "paid",
        "role": "Repli de lecture d'une page Web (un seul essai, jamais sur un refus)",
    },
)

#: Réglages d'exécution non exposés comme curseurs de profil (environnement ou
#: code), avec leur attribut de configuration et leur effet.
RUNTIME_SETTINGS: tuple[dict[str, str], ...] = (
    {
        "name": "page_timeout_s",
        "attr": "page_timeout_s",
        "env": "PAGE_TIMEOUT_S",
        "effect": "Délai par page scrapée",
    },
    {
        "name": "max_page_bytes",
        "attr": "max_page_bytes",
        "env": "MAX_PAGE_BYTES",
        "effect": "Taille maximale lue par page",
    },
    {
        "name": "passage_chars",
        "attr": "passage_chars",
        "env": "PASSAGE_CHARS",
        "effect": "Longueur cible d'un passage",
    },
    {
        "name": "scrape_concurrency",
        "attr": "scrape_concurrency",
        "env": "SCRAPE_CONCURRENCY",
        "effect": "Pages lues en parallèle",
    },
    {
        "name": "max_urls_per_domain",
        "attr": "max_urls_per_domain",
        "env": "MAX_URLS_PER_DOMAIN",
        "effect": "URL retenues par domaine (empêche un site de monopoliser)",
    },
    {
        "name": "max_passages_per_domain",
        "attr": "max_passages_per_domain",
        "env": "MAX_PASSAGES_PER_DOMAIN",
        "effect": "Passages retenus par domaine",
    },
    {
        "name": "search_cache_ttl_s",
        "attr": "search_cache_ttl_s",
        "env": "SEARCH_CACHE_TTL_S",
        "effect": "Durée du cache de recherche (réutilise des résultats identiques)",
    },
    {
        "name": "page_cache_ttl_s",
        "attr": "page_cache_ttl_s",
        "env": "PAGE_CACHE_TTL_S",
        "effect": "Durée du cache de pages",
    },
    {
        "name": "robots_cache_ttl_s",
        "attr": "robots_cache_ttl_s",
        "env": "ROBOTS_CACHE_TTL_S",
        "effect": "Durée du cache de robots.txt",
    },
)

#: Noms de champs de :class:`SearchOptions` qui portent un secret : leur valeur
#: n'est **jamais** rendue, seul leur état (configuré ou non) peut l'être.
_SECRET_MARKERS = ("api_key", "token", "secret", "password")


def is_secret_setting(name: str) -> bool:
    """Vrai pour un réglage qui porte un secret (clé, jeton, mot de passe)."""
    return any(marker in str(name).lower() for marker in _SECRET_MARKERS)


def _number(value: Any) -> str:
    """Nombre en texte lisible : ``1000000`` plutôt que ``1e+06``."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _bounds(field: Any) -> str:
    """Bornes d'un champ pydantic, en texte (``1 – 50``, ``> 0``, ``—``)."""
    low: Optional[str] = None
    high: Optional[str] = None
    for item in getattr(field, "metadata", ()) or ():
        kind = type(item).__name__
        value = getattr(item, "ge", None) or getattr(item, "gt", None)
        if kind == "Ge" and value is not None:
            low = _number(value)
        elif kind == "Gt" and value is not None:
            low = f"> {_number(value)}"
        elif kind == "Le" and value is not None:
            high = _number(value)
        elif kind == "Lt" and value is not None:
            high = f"< {_number(value)}"
    if low and high:
        return f"{low} – {high}"
    return low or high or "—"


def _kind(field: Any) -> str:
    """Type lisible d'un champ pydantic (``int``, ``bool``, ``list[str]``…)."""
    text = str(getattr(field, "annotation", "") or "").replace("typing.", "")
    if text.startswith("Optional["):
        text = text[len("Optional[") :].rstrip("]")
    if text.startswith("Literal[") or text.startswith("énum"):
        return "énum"
    return text.strip() or "—"


def _default_text(field: Any) -> str:
    """Valeur par défaut d'un champ, en texte court."""
    if getattr(field, "is_required", lambda: False)():
        return "requis"
    factory = getattr(field, "default_factory", None)
    if factory is not None:
        try:
            return _short(factory())
        except Exception:  # pragma: no cover - une fabrique ne doit pas lever
            return "—"
    return _short(getattr(field, "default", None))


def _short(value: Any, limit: int = 60) -> str:
    """Valeur en texte borné, jamais ``repr`` d'un objet opaque."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "oui" if value else "non"
    if isinstance(value, (int, float, str)):
        text = str(value)
    elif isinstance(value, (list, tuple)):
        text = ", ".join(str(item) for item in value) or "vide"
    elif isinstance(value, dict):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    else:  # pragma: no cover - objet inattendu
        text = type(value).__name__
    return text if len(text) <= limit else text[: limit - 1] + "…"


def profile_keys() -> list[str]:
    """Clés de profil définies par le code, dans l'ordre de ``PROFILES``."""
    return list(PROFILES["balanced"].keys())


def request_settings_catalog() -> list[dict[str, Any]]:
    """Chaque champ de :class:`SearchOptions`, avec type, bornes et défaut.

    Un champ secret est décrit **sans** sa valeur par défaut : seule son
    existence et son état configurable comptent pour un diagnostic.
    """
    catalog: list[dict[str, Any]] = []
    for name, field in SearchOptions.model_fields.items():
        secret = is_secret_setting(name)
        catalog.append(
            {
                "name": name,
                "kind": _kind(field),
                "bounds": _bounds(field),
                "default": "secret" if secret else _default_text(field),
                "secret": secret,
                "effect": " ".join(str(field.description or "").split()),
                "scope": "request",
            }
        )
    return catalog


def profile_settings_catalog(profile: str) -> list[dict[str, Any]]:
    """Réglages d'un profil : valeur, bornes de surcharge et modifiabilité."""
    key = resolve_profile(profile)
    entry = PROFILES.get(key) or PROFILES["balanced"]
    rows: list[dict[str, Any]] = []
    for name, value in entry.items():
        rule = PROFILE_OVERRIDE_KEYS.get(name)
        rows.append(
            {
                "name": name,
                "value": value,
                "kind": rule[0] if rule else "code",
                "bounds": (f"{_number(rule[1])} – {_number(rule[2])}" if rule else "—"),
                "editable": rule is not None,
                "effect": PROFILE_KEY_EFFECTS.get(name, ""),
                "scope": "profile",
                "profile": key,
                "tool": PROFILE_TOOLS.get(key, ""),
            }
        )
    return rows


def code_only_settings(profile: str) -> list[dict[str, Any]]:
    """Clés de profil réservées au code (budgets d'étape, verrous)."""
    key = resolve_profile(profile)
    entry = PROFILES.get(key) or PROFILES["balanced"]
    return [
        {
            "name": name,
            "value": entry.get(name),
            "editable": False,
            "effect": CODE_ONLY_EFFECTS.get(name, ""),
            "scope": "code",
            "profile": key,
        }
        for name in CODE_ONLY_KEYS
        if name in entry
    ]


def effective_profile(
    profile: str, overrides: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """Valeurs effectives d'un profil, avec la provenance de chacune.

    ``overrides`` est le contenu appliqué de ``profiles.json`` (clé de profil →
    réglages). La provenance vaut ``surcharge`` pour une valeur venue du
    fichier, ``profil`` sinon ; une clé refusée par
    :data:`~brained_search.config.PROFILE_OVERRIDE_KEYS` apparaît dans
    ``rejected`` au lieu d'être présentée comme appliquée.
    """
    key = resolve_profile(profile)
    applied = {}
    if isinstance(overrides, dict):
        candidate = overrides.get(key) or overrides.get(profile) or {}
        if isinstance(candidate, dict):
            applied = candidate
    values: dict[str, Any] = {}
    rejected: list[str] = []
    for name, row in ((item["name"], item) for item in profile_settings_catalog(key)):
        values[name] = {
            "value": row["value"],
            "source": "profil",
            "editable": row["editable"],
            "bounds": row["bounds"],
        }
        if name not in applied:
            continue
        # une valeur du fichier n'est pas forcément **appliquée** : le fichier
        # est relu au démarrage et après chaque enregistrement. Si les deux
        # diffèrent, le dire vaut mieux que présenter la valeur du code comme
        # une surcharge, ou l'inverse.
        pending = applied[name]
        if pending == row["value"]:
            values[name]["source"] = "surcharge"
        else:
            values[name]["source"] = "surcharge non appliquée"
            values[name]["pending"] = pending
    for name in applied:
        if name not in values:
            rejected.append(name)
    return {
        "profile": key,
        "tool": PROFILE_TOOLS.get(key, ""),
        "values": values,
        "code_only": {item["name"]: item["value"] for item in code_only_settings(key)},
        "rejected_overrides": rejected,
        "override_keys": sorted(PROFILE_OVERRIDE_KEYS),
        "fingerprint": profile_fingerprint(key),
    }


def profile_fingerprint(profile: str) -> str:
    """Empreinte courte des valeurs du profil (détecte « la config a changé »)."""
    key = resolve_profile(profile)
    payload = json.dumps(
        PROFILES.get(key) or {}, sort_keys=True, ensure_ascii=False, default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def settings_fingerprint() -> str:
    """Empreinte des trois profils et des bornes de surcharge.

    Elle tient dans :func:`effective_profile` : un run enregistré avec cette
    empreinte reste comparable, un run enregistré avec une autre ne l'est plus.
    """
    payload = json.dumps(
        {
            "profiles": PROFILES,
            "override_keys": PROFILE_OVERRIDE_KEYS,
            "options": [
                [item["name"], item["kind"], item["bounds"], item["default"]]
                for item in request_settings_catalog()
            ],
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def settings_catalog() -> dict[str, Any]:
    """Le vocabulaire complet des réglages, prêt à être rendu en JSON."""
    return {
        "fingerprint": settings_fingerprint(),
        "profiles": {key: profile_settings_catalog(key) for key in PROFILES},
        "code_only": {key: code_only_settings(key) for key in PROFILES},
        "request": request_settings_catalog(),
        "runtime": [dict(item) for item in RUNTIME_SETTINGS],
        "providers": [dict(item) for item in PROVIDERS],
        "profile_tools": dict(PROFILE_TOOLS),
    }


def _table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    """Tableau Markdown minimal (une ligne d'en-tête, une de séparation)."""
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def normalize_markdown(text: str) -> str:
    """Markdown comparable : tableaux réalignés, fins de ligne normalisées.

    Le fichier commité passe par prettier (qui met les colonnes des tableaux
    au même gabarit) : comparer octet par octet ferait échouer le contrôle de dérive
    dès qu'un formateur intervient, sans qu'aucune valeur n'ait changé. On
    compare donc le **contenu** des cellules, pas leur remplissage.
    """
    lines: list[str] = []
    for line in str(text or "").replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [cell.strip() for cell in stripped[1:-1].split("|")]
            # une ligne de séparation est réalignée elle aussi (`---` devient
            # `------` sous prettier) : son remplissage n'a aucun sens à garder
            cells = [
                "---" if set(cell) <= {"-", ":"} and "-" in cell
                # prettier réduit les doubles accents graves d'une cellule
                else re.sub(r"`+", "`", cell)
                for cell in cells
            ]
            lines.append("| " + " | ".join(cells) + " |")
        else:
            lines.append(line.rstrip())
    return "\n".join(lines).strip() + "\n"


def render_markdown() -> str:
    """Référence des réglages en Markdown, **générée** depuis le code.

    C'est ce texte que lisent les agents et le fichier
    ``docs/reglages-reference.md`` ; un test compare les deux pour qu'une
    modification du code ne laisse pas un document périmé.
    """
    catalog = settings_catalog()
    lines: list[str] = [
        "# Référence des réglages de la recherche",
        "",
        "> Fichier **généré** depuis le code (`brained_search.settings_reference`).",
        "> Ne pas l'éditer à la main : lancer",
        "> `python scripts/generate_settings_reference.py`.",
        "",
        f"Empreinte des réglages : `{catalog['fingerprint']}`.",
        "",
        "## Comment une valeur effective est choisie",
        "",
        "1. **option de la requête** (`SearchOptions`), si elle est fournie ;",
        "2. **profil** de l'outil (`fast_search`, `brained_search`,",
        "   `deep_brained_search`) ;",
        "3. **défaut du code**, complété par l'environnement pour les fournisseurs",
        "   et le scraping.",
        "",
        "Seules les clés listées comme modifiables ci-dessous le sont : les",
        "budgets d'étape et les verrous décrivent le pipeline et vivent dans le",
        "code. Aucune valeur secrète n'apparaît ici : une clé d'API n'est connue",
        "que par son nom de variable et son état « configuré / absent ».",
        "",
    ]
    tools = {key: tool for key, tool in PROFILE_TOOLS.items()}
    for profile in PROFILES:
        rows = [
            [
                item["name"],
                _short(item["value"]),
                item["bounds"] if item["editable"] else "code",
                item["effect"] or "—",
            ]
            for item in catalog["profiles"][profile]
        ]
        lines += [
            f"## Profil `{profile}` (outil `{tools.get(profile, '')}`)",
            "",
        ]
        lines += _table(("Réglage", "Valeur", "Bornes", "Effet"), rows)
        lines += [""]
        code_rows = [
            [item["name"], _short(item["value"]), item["effect"]]
            for item in catalog["code_only"][profile]
            if item["value"] not in ({}, None)
        ]
        if code_rows:
            lines += ["Découpage du pipeline (non modifiable) :", ""]
            lines += _table(("Réglage", "Valeur", "Effet"), code_rows)
            lines += [""]
    lines += [
        "## Options de requête (`SearchOptions`)",
        "",
        "Elles se règlent **par recherche** et restent prioritaires sur le profil.",
        "Chaque option explicite remplace la valeur du profil pour cet appel.",
        "",
    ]
    rows = [
        [
            item["name"],
            item["kind"],
            item["bounds"],
            item["default"],
            item["effect"] or "—",
        ]
        for item in catalog["request"]
        if not item["secret"]
    ]
    lines += _table(("Option", "Type", "Bornes", "Défaut", "Effet"), rows)
    lines += [""]
    secret_names = [item["name"] for item in catalog["request"] if item["secret"]]
    if secret_names:
        lines += [
            "Options secrètes (valeur jamais rendue, état seulement) : "
            + ", ".join(f"`{name}`" for name in secret_names)
            + ".",
            "",
        ]
    lines += [
        "## Fournisseurs",
        "",
        "`coût` : `free` (gratuit, sans quota à arbitrer), `quota` (gratuit mais",
        "borné) ou `paid` (facturé au crédit). L'état « configuré » se lit à",
        "l'exécution ; la clé n'est jamais recopiée.",
        "",
    ]
    rows = [
        [item["name"], f"`{item['env']}`", item["cost"], item["role"]]
        for item in catalog["providers"]
    ]
    lines += _table(("Fournisseur", "Variable", "Coût", "Rôle"), rows)
    lines += [
        "",
        "## Réglages d'exécution",
        "",
        "Scraping, plafonds par domaine et caches : lus depuis l'environnement, ils",
        "ne s'appliquent qu'à la reconstruction de l'orchestrateur.",
        "",
    ]
    rows = [
        [
            item["name"],
            f"`{item['env']}`",
            item["effect"],
        ]
        for item in catalog["runtime"]
    ]
    lines += _table(("Réglage", "Variable", "Effet"), rows)
    lines += [
        "",
        "## Ce qui n'est pas un réglage",
        "",
        "Les garde-fous du scraper ne se désactivent pas : schémas http(s)",
        "uniquement, hôtes privés et métadonnées refusés, DNS épinglé, redirections",
        "revérifiées, `robots.txt` respecté. Aucun réglage ci-dessus ne les",
        "relâche.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "CODE_ONLY_EFFECTS",
    "CODE_ONLY_KEYS",
    "PROFILE_KEY_EFFECTS",
    "PROVIDERS",
    "RUNTIME_SETTINGS",
    "code_only_settings",
    "effective_profile",
    "is_secret_setting",
    "normalize_markdown",
    "profile_fingerprint",
    "profile_keys",
    "profile_settings_catalog",
    "render_markdown",
    "request_settings_catalog",
    "settings_catalog",
    "settings_fingerprint",
]
