#!/usr/bin/env python3
"""Génère les tableaux de ``routage-langues.md`` depuis le code.

Le tableau de la documentation est **calculé** depuis ``routing.py`` et
``categories.route_category`` : il ne peut donc pas décrire un routage qui
n'existe plus. Utilisation, depuis la racine du dépôt :

    python scripts/routing_matrix.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "libs" / "brained_search"))

from brained_search.categories import (  # noqa: E402
    API_ENGINES,
    BAIDU_CATEGORIES,
    SEARCH_CATEGORIES,
    CategorySourceRegistry,
    relay_engine,
    route_category,
    without_api_engines,
)
from brained_search.routing import LANGUAGES, country_of, serves_language  # noqa: E402


def engines_table() -> str:
    """Langues en abscisse, catégories en ordonnée : moteur du 1er ensemble.

    La cellule vient de ``CategorySourceRegistry.searxng_engines`` — la fonction
    qui décide réellement —, donc ``openalex`` n'y apparaît jamais : ce nom est
    servi par l'**API** OpenAlex, plus par le moteur SearXNG (4.md §4.35, option
    B). Une catégorie scientifique affiche le moteur suivant de sa liste.
    """
    registry = CategorySourceRegistry()
    header = "| Catégorie | " + " | ".join(lang.code for lang in LANGUAGES) + " |"
    rule = "|---" * (len(LANGUAGES) + 1) + "|"
    lines = [header, rule]
    for category in SEARCH_CATEGORIES:
        cells = []
        for lang in LANGUAGES:
            route = route_category(category, lang.code)
            chosen = registry.searxng_engines(category, 0, lang.code)
            first = chosen[0] if chosen else "—"
            # flèche : le moteur ne vient pas de la liste de la catégorie
            # (repli de langue, ou liste vidée par la substitution d'OpenAlex)
            arrow = route["fallback"] or first not in without_api_engines(
                route["engines"]
            )
            cells.append(("→ " if arrow else "") + first)
        lines.append(f"| `{category}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def apis_table() -> str:
    """Langues en abscisse, API en ordonnée.

    Les six APIs bibliographiques (4.md §4.35, §4.36, §4.38) sont **calculées**
    depuis ``routing.serves_language`` : une API dont l'index est anglophone
    (``semantic scholar``, ``arxiv``, ``dblp``) n'est interrogée que pour un
    ensemble anglais, ``hal`` pour le français et l'anglais, ``openalex`` et
    ``crossref`` pour toutes les langues. Le relais SearXNG est nommé quand il
    existe (``searxng:arxiv``), absent sinon.
    """
    codes = [lang.code for lang in LANGUAGES]
    rows = [
        ("pays du SERP (`gl`)", [f"`{country_of(code)}`" for code in codes]),
        ("langue du SERP (`hl`)", [f"`{code}`" for code in codes]),
        (
            "SERP à quota",
            [
                "Baidu" if "zh" == code else "Google"
                for code in codes
            ],
        ),
        ("LangSearch", ["—" if code == "zh" else "oui" for code in codes]),
    ]
    for name in API_ENGINES:
        relay = relay_engine(name)
        cells = []
        for code in codes:
            if not serves_language(name, code):
                cells.append("—")
            elif relay:
                cells.append(f"oui (`searxng:{relay}`)")
            else:
                cells.append("oui")
        rows.append((f"`{name}`", cells))
    header = "| API | " + " | ".join(codes) + " |"
    rule = "|---" * (len(codes) + 1) + "|"
    lines = [header, rule]
    for name, cells in rows:
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def baidu_table() -> str:
    """Les catégories qui ouvrent le canal chinois."""
    return "\n".join(f"- `{category}`" for category in BAIDU_CATEGORIES)


if __name__ == "__main__":
    print("### moteurs SearXNG du premier ensemble\n")
    print(engines_table())
    print("\n### API par langue\n")
    print(apis_table())
    print("\n### catégories du canal chinois\n")
    print(baidu_table())
