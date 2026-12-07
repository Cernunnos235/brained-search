"""Génère les tableaux de Tableaux.md depuis le code (routing.py, categories.py)."""

import sys

sys.path.insert(0, "/home/pierre/brained-search/libs/brained_search")

from brained_search import categories as C  # noqa: E402
from brained_search import routing as R  # noqa: E402

LANGS = ["en", "zh", "fr", "de", "ru", "ko", "cs"]
LABELS = {lang.code: lang.label for lang in R.LANGUAGES}
COUNTRIES = {lang.code: lang.country for lang in R.LANGUAGES}


def cell(category: str, lang: str) -> str:
    sources = C.DEFAULT_CATEGORY_SOURCES[category]
    route = C.route_category(category, lang)
    engines = route["engines"]
    fallback = route["fallback"]
    filtered = C.without_api_engines(engines)
    if not filtered:
        filtered = R.fallback_engines(lang)
        fallback = True
    apis = [
        name
        for name in C.API_ENGINES
        if name in sources and R.serves_language(name, lang)
    ]
    parts = []
    names = list(filtered)
    prefix = "→ " if fallback else ""
    rendered = [f"**{names[0]}**"] + names[1:] if names else []
    parts.append(prefix + " · ".join(rendered))
    if apis:
        parts.append("API : " + ", ".join(apis))
    if route["baidu"]:
        parts.append("ⓑ")
    return " — ".join(parts)


# ---- Tableau principal : catégories (lignes) × langues (colonnes)
header = (
    "| Catégorie | "
    + " | ".join(f"{LABELS[l]} `{l}`" for l in LANGS)
    + " |"
)
sep = "|---|" + "---|" * len(LANGS)
lines = [header, sep]
for cat in C.SEARCH_CATEGORIES:
    row = [f"`{cat}`"]
    for lang in LANGS:
        row.append(cell(cat, lang))
    lines.append("| " + " | ".join(row) + " |")
print("### MATRICE")
print("\n".join(lines))
print()

# ---- Tableau langues : gl / hl / moteurs natifs / SERP
print("### LANGUES")
print(
    "| Langue | Code | Pays SERP (`gl`) | Langue SERP (`hl`/`locale`) |"
    " Moteurs natifs | SERP à quota (1ᵉʳ ensemble) |"
)
print("|---|---|---|---|---|---|")
for lang in R.LANGUAGES:
    native = ", ".join(f"`{n}`" for n in lang.native) or "—"
    serp = (
        "`brightdata` → Baidu (catégories ⓑ)"
        if lang.code == "zh"
        else "`decodo` → Google"
    )
    print(
        f"| {lang.label} | `{lang.code}` | `{lang.country}` | `{lang.locale}` |"
        f" {native} | {serp} |"
    )
print()

# ---- API × langue (même calcul que scripts/routing_matrix.py)
print("### APIS")
print("| API | " + " | ".join(LABELS[l] for l in LANGS) + " |")
print("|---|" + "---|" * len(LANGS))
rows = []
rows.append(
    "| pays du SERP (`gl`) | "
    + " | ".join(f"`{COUNTRIES[l]}`" for l in LANGS)
    + " |"
)
rows.append(
    "| langue du SERP (`hl`) | " + " | ".join(f"`{l}`" for l in LANGS) + " |"
)
serp = ["Baidu" if l == "zh" else "Google" for l in LANGS]
rows.append("| SERP à quota | " + " | ".join(serp) + " |")
rows.append(
    "| LangSearch | " + " | ".join("—" if l == "zh" else "oui" for l in LANGS) + " |"
)
for name in C.API_ENGINES:
    vals = []
    for lang in LANGS:
        if R.serves_language(name, lang):
            relay = C.relay_engine(name)
            suffix = f" (`searxng:{relay}`)" if relay else ""
            vals.append("oui" + suffix)
        else:
            vals.append("—")
    rows.append(f"| `{name}` | " + " | ".join(vals) + " |")
print("\n".join(rows))
print()

# ---- AnySearch : tag par catégorie
print("### ANYSEARCH")
print("| Catégorie | Tag AnySearch | Paramètres imposés |")
print("|---|---|---|")
for cat in C.SEARCH_CATEGORIES:
    tag = C.ANYSEARCH_CATEGORY_TAGS.get(cat, "")
    params = C.ANYSEARCH_CATEGORY_PARAMS.get(cat, {})
    p = (
        ", ".join(f"`{k}` = requête" if not v.strip() else f"`{k}`=`{v}`"
                   for k, v in params.items())
        or "—"
    )
    tag_cell = f"`{tag}`" if tag else "— (index général)"
    print(f"| `{cat}` | {tag_cell} | {p} |")
