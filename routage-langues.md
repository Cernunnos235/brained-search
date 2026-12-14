# routage-langues.md — quel moteur, pour quelle langue et quelle catégorie

Complément de [`1.md`](1.md) §4.3 et §4.34 et de
[`fournisseurs-web.md`](fournisseurs-web.md) : à lire quand une recherche rend
des pages dans la mauvaise langue, ou quand on ajoute un moteur ou une langue.

**La règle en une phrase.** Une requête SearXNG n'accepte qu'**une** langue, et
SearXNG fait l'**union** du paramètre `engines` et des moteurs de chaque
catégorie demandée : envoyer `github` ou `arxiv` pour un ensemble de mots-clés
français rend une page anglaise hors sujet, `gmx` ne rend rien en anglais. Le
moteur est donc choisi **par couple (catégorie, langue)**, et le pays du SERP
suit la langue de l'ensemble.

Ce fichier est du **code exécutable** d'un côté (`libs/brained_search/brained_search/routing.py`
pour les langues, `categories.route_category` pour le couple), de la
documentation de l'autre : les tableaux ci-dessous sont **calculés** par
`python scripts/routing_matrix.py`. Un tableau faux serait un tableau regénéré.

---

## 1. Les langues décrites : seulement celles qui ont une particularité

On ne décrit **que** les langues qui apportent quelque chose au routage, c'est-à-dire
celles qui ont un **moteur natif**. Toutes les autres langues sont acceptées :
elles gardent leur code, leur pays vient de `LANGUAGE_COUNTRIES` (28 entrées :
`da` → `DK`, `sv` → `SE`, `uk` → `UA`…), et elles utilisent les moteurs
généraux. Une langue absente des deux tables (`bn`, `fa`, `ur`, `sw`…) obtient
un profil **neutre** — son propre code et sa propre locale, pays `US` par
défaut — au lieu d'être traitée comme l'anglais : c'est là que le SERP pose sa
requête, et le code de langue envoyé reste le sien.

Ajouter une langue = **une ligne** dans `LANGUAGE_COUNTRIES` (pays) et, si elle a
un moteur dédié, dans `LANGUAGES` + `ENGINE_LANGUAGES`.

| #   | Langue  | Code | Pays du SERP | Moteurs natifs de la langue                          |
| --- | ------- | ---- | ------------ | ---------------------------------------------------- |
| 1   | English | `en` | `US`         | _(agrégateurs seuls : c'est la langue de référence)_ |
| 2   | Chinese | `zh` | `CN`         | `baidu`                                              |
| 3   | French  | `fr` | `FR`         | `qwant`                                              |
| 4   | German  | `de` | `DE`         | `gmx`                                                |
| 5   | Russian | `ru` | `RU`         | `yandex` (sert aussi `uk`, `be`)                     |
| 6   | Korean  | `ko` | `KR`         | `naver`                                              |
| 7   | Czech   | `cs` | `CZ`         | `seznam`                                             |

Sept langues suffisent donc à décrire les moteurs non anglophones du catalogue
SearXNG. **Chaque moteur cité a été vérifié dans le catalogue amont** :
`seznam`, `baidu`, `naver`, `qwant`, `gmx` et `yandex` y figurent en
`disabled: true`, c'est-à-dire **chargés** et interrogeables par leur nom (comme
`github` ou `arxiv`), et non en `inactive: true` (qui les empêcherait de se
charger — c'est le cas de `startpage`, réactivée à la main dans
`searxng/settings.yml`). **`goo`, le moteur japonais, n'existe plus** dans le
catalogue : le déclarer envoyait `engines=goo` et faisait échouer l'ensemble
japonais (« None of the engines configured for this category is loaded by
SearXNG »). Le japonais n'a donc plus de moteur natif et suit les moteurs
généraux — c'est le seul retrait de cette liste.

L'ordre est celui de la population et du volume de Web indexé : c'est aussi
celui des colonnes des tableaux. La **langue de base** (`fr-CA` → `fr`) choisit
les moteurs et le pays ; le code complet reste envoyé tel quel à SearXNG et aux
SERP (`zh-Hans`), et une région explicite l'emporte sur la table des pays
(`fr-CA` → `CA`).

**Trois règles, sans exception** (`routing.py`) :

1. un moteur **absent** de `ENGINE_LANGUAGES` sert **toutes** les langues —
   agrégateurs (`brave`, `duckduckgo`, `google`, `startpage`, `wikipedia`,
   `wikidata`, `mastodon`, `lemmy`) et API bibliographiques multilingues
   (`crossref`, `openalex`, `google scholar`) ;
2. un moteur **présent** ne sert que les langues listées : `github`,
   `stackoverflow`, `arxiv`, `pubmed`, `europepmc`, `semantic scholar` et
   `reddit` servent **l'anglais** ; `qwant` le français, `gmx` l'allemand,
   `yandex` le russe (et l'ukrainien), `baidu` le chinois, `naver` le coréen,
   `seznam` le tchèque — le japonais n'a pas de moteur natif (`goo` a quitté le
   catalogue SearXNG) ;
3. si le filtrage **vide** la liste d'une catégorie, elle retombe sur les
   **moteurs généraux de la langue** (natifs d'abord, puis les agrégateurs) au
   lieu de rendre un ensemble muet. C'est le `→` des tableaux.

---

## 2. Catégories × langues : le moteur SearXNG du premier ensemble

Chaque ligne est une catégorie applicative (`Resources → Categories`), chaque
colonne une langue ; la cellule donne le moteur interrogé par le **premier**
ensemble de mots-clés. `→` signale un **repli** : aucun moteur de la catégorie
ne sert cette langue, les moteurs généraux de la langue prennent le relais.

Les ensembles suivants prennent le moteur suivant de la liste **filtrée**
(bouclage s'il y a plus d'ensembles que de moteurs), et non plus le moteur
suivant de la liste brute : un ensemble français de la catégorie `it`
n'interroge que `wikipedia`, pas `github`.

`openalex` ni `semantic scholar` n'apparaissent dans aucune cellule : ces deux
noms sont servis par leurs **API** (4.md §4.35 et §4.36), plus par un moteur
SearXNG. Les
catégories scientifiques affichent donc le moteur suivant de leur liste
(`academic` → `google scholar`), et une catégorie dont la liste ne contient plus
que des sources servies par une API pour cette langue (`ai` et `physics` en
anglais : `arxiv`, `semantic scholar`, `openalex`, `crossref` ; `chimie` en
français) retombe sur les moteurs généraux de la langue, comme la règle 3 — les
index scientifiques, eux, sont bien interrogés.
Si l'API échoue ou ne rend rien, l'instance SearXNG reprend la main sur le seul
moteur de ce nom (option C, trace `searxng:<moteur>`) ; `hal` et `dblp` n'ayant
pas de moteur d'instance, leur échec est nommé tel quel, sans relais.

<!-- table:engines -->
<!-- prettier-ignore -->
| Catégorie | en | zh | fr | de | ru | ko | cs |
|---|---|---|---|---|---|---|---|
| `general` | brave | brave | brave | brave | brave | brave | brave |
| `news` | brave.news | brave.news | brave.news | brave.news | brave.news | brave.news | brave.news |
| `it` | wikipedia | baidu | wikipedia | wikipedia | wikipedia | wikipedia | wikipedia |
| `legal` | google scholar | google scholar | google scholar | google scholar | google scholar | google scholar | google scholar |
| `cybersecurity` | → brave | → baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `medical` | europepmc | → baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `academic` | google scholar | baidu | google scholar | google scholar | google scholar | google scholar | google scholar |
| `ai` | → brave | baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `astronomy` | → brave | baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `chemistry` | pubmed | baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `coding` | → brave | baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `finance` | google news | google news | google news | google news | google news | google news | google news |
| `economy` | google scholar | google scholar | google scholar | google scholar | google scholar | google scholar | google scholar |
| `geopolitics` | brave.news | brave.news | brave.news | brave.news | brave.news | brave.news | brave.news |
| `history` | wikipedia | wikipedia | wikipedia | wikipedia | wikipedia | wikipedia | wikipedia |
| `mythology` | wikipedia | wikipedia | wikipedia | wikipedia | wikipedia | wikipedia | wikipedia |
| `physics` | → brave | baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `psychology` | pubmed | → baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `mathematics` | → brave | baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `science_other` | → brave | baidu | → qwant | → gmx | → yandex | → naver | → seznam |
| `social_media` | reddit | mastodon | mastodon | mastodon | mastodon | mastodon | mastodon |

<!-- /table:engines -->

Trois conséquences à connaître :

- **`medical`, `coding` et `cybersecurity` n'ont que des moteurs anglophones**
  (Europe PMC, PubMed / Stack Overflow, GitHub, arXiv) : en français elles
  tombent sur le repli. C'est le bon compromis — un ensemble français sur Europe
  PMC rend des titres anglais que la synthèse ne peut pas citer en français —
  mais cela veut dire qu'une recherche médicale francophone s'appuie sur le Web
  général plus que sur les bases biomédicales ;
- **`legal`** ne cite que des sources multilingues (`openalex`, `crossref`,
  `hal`, `google scholar`, `wikipedia`) : il garde le même premier moteur dans
  toutes les langues, et trois de ses sources lui sont servies par une API
  (`openalex`, `crossref`, `hal`) ;
- **`social_media`** en chinois passe par `mastodon` : ni `reddit` ni `lemmy`
  ne servent le chinois, et Baidu n'indexe pas ces réseaux.

---

## 3. Les API, par langue

Les fournisseurs payants suivent la langue de l'**ensemble**, pas un réglage
global : le SERP reçoit `gl` (pays) et `hl` / `locale` (langue) déduits du code
de l'ensemble (`providers/decodo.py`, `routing.serp_scope`). Une région
explicite l'emporte (`fr-CA` → `CA`), une langue inconnue garde le pays réglé
par la configuration.

Les six APIs bibliographiques suivent la même règle, par leur **index** :
`semantic scholar`, `arxiv` et `dblp` sont anglophones (comme les moteurs
qu'ils remplacent), `hal` couvre le français et l'anglais, `openalex` et
`crossref` toutes les langues. Aucune ne consomme de quota.

<!-- table:apis -->
<!-- prettier-ignore -->
| API | en | zh | fr | de | ru | ko | cs |
|---|---|---|---|---|---|---|---|
| pays du SERP (`gl`) | `US` | `CN` | `FR` | `DE` | `RU` | `KR` | `CZ` |
| langue du SERP (`hl`) | `en` | `zh` | `fr` | `de` | `ru` | `ko` | `cs` |
| SERP à quota | Google | Baidu | Google | Google | Google | Google | Google |
| LangSearch | oui | — | oui | oui | oui | oui | oui |
| `openalex` | oui (`searxng:openalex`) | oui (`searxng:openalex`) | oui (`searxng:openalex`) | oui (`searxng:openalex`) | oui (`searxng:openalex`) | oui (`searxng:openalex`) | oui (`searxng:openalex`) |
| `semantic scholar` | oui (`searxng:semantic scholar`) | — | — | — | — | — | — |
| `arxiv` | oui (`searxng:arxiv`) | — | — | — | — | — | — |
| `crossref` | oui (`searxng:crossref`) | oui (`searxng:crossref`) | oui (`searxng:crossref`) | oui (`searxng:crossref`) | oui (`searxng:crossref`) | oui (`searxng:crossref`) | oui (`searxng:crossref`) |
| `hal` | oui | — | oui | — | — | — | — |
| `dblp` | oui | — | — | — | — | — | — |
| `stackoverflow` | oui (`searxng:stackoverflow`) | — | — | — | — | — | — |
| `github` | oui (`searxng:github`) | — | — | — | — | — | — |
| `github_code` | oui | oui | oui | oui | oui | oui | oui |
| `hackernews` | oui | — | — | — | — | — | — |
| `gdelt` | oui | oui | oui | oui | oui | oui | oui |

<!-- /table:apis -->

**Quatre décisions de routage** (`categories.route_category`) :

1. **un ensemble, un quota** — le SERP Google (Decodo, ReefAPI en relais) sert
   les ensembles latins ; un ensemble **chinois** d'une catégorie technique ou
   scientifique part chez **Baidu** (Bright Data) et c'est alors son **seul**
   appel payant (`routage` de `fournisseurs-web.md` §4.27) ;
2. **le canal chinois ne sert pas les autres catégories** : un ensemble chinois
   en `news` ou `economy` retourne sur les moteurs habituels — Baidu y rend
   surtout de la reprise d'agence ;
3. **LangSearch ne double jamais Baidu** sur le même ensemble : il n'a pas de
   champ de langue, il sert les ensembles suivants et le premier quand aucun
   fournisseur à quota n'est ouvert ;
4. **le mode d'usage ne change pas la langue** : `light` ouvre le quota sur tous
   les ensembles, `frequent` sur le premier et seulement s'il est très pertinent
   (`1.md` §4.24) — la langue, elle, ne dépend que de l'ensemble.

Catégories qui ouvrent le canal chinois (`BAIDU_CATEGORIES`) :

<!-- table:baidu -->
<!-- prettier-ignore -->
- `it`
- `academic`
- `ai`
- `astronomy`
- `chemistry`
- `coding`
- `physics`
- `mathematics`
- `science_other`
<!-- /table:baidu -->

---

## 4. Où le routage s'applique

| Couche                                              | Ce qu'elle reçoit                                           | Effet                                                                                           |
| --------------------------------------------------- | ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `providers/searxng.py` (`search`)                   | la liste `engines` et **chaque** langue qu'elle interroge   | un jeu de moteurs **par langue** dans une même recherche, et une clé de cache qui les distingue |
| `categories.CategorySourceRegistry.searxng_engines` | catégorie, index de l'ensemble, langue                      | moteur _N_ de la liste **filtrée**, repli si elle est vide                                      |
| `categories.route_category`                         | catégorie, langue                                           | moteurs, canal chinois, SERP, LangSearch — la décision que lit aussi cette page                 |
| `orchestrator._run_grouped_web`                     | `WebQuery` (mots-clés, langue, catégorie)                   | une requête SearXNG par ensemble, avec son moteur et sa langue                                  |
| `orchestrator._run_web` (l'onglet)                  | `options.lang`                                              | une requête SearXNG par langue, moteurs filtrés dans le fournisseur                             |
| second tour (`_second_pass_plan`)                   | ensembles écrits par sum_LLM, langue et catégorie comprises | voie **groupée**, donc le même routage que le premier tour                                      |

Le **repli** de la règle 3 est visible dans la trace : la ligne
`web: … ; search engines engines=qwant …` nomme le moteur réellement
interrogé, et `trace.providers` nomme les API qui ont répondu.

---

## 5. Ce qui n'est pas fait, et pourquoi

- **Pas de moteur « natif » inventé** : seuls les moteurs que le catalogue
  SearXNG contient sont déclarés natifs (`qwant`, `gmx`, `yandex`, `baidu`,
  `naver`, `seznam`) — `goo` est tombé pour cette raison. L'espagnol, l'italien,
  le portugais, le polonais, l'arabe, l'hindi ou le japonais n'en ont pas : ils
  reposent sur `brave`, `duckduckgo`, `google` et `startpage`, qui acceptent
  tous un paramètre de langue ;
- **aucune liste de langues à tenir** : il n'y a pas de « langues supportées »
  à énumérer, seulement des exceptions à décrire. Une langue nouvelle n'a rien
  à déclarer pour fonctionner (son code et sa locale passent tels quels) ; elle
  gagne un pays de SERP en une ligne de `LANGUAGE_COUNTRIES`, et un moteur dédié
  en une ligne de `ENGINE_LANGUAGES` + `LANGUAGES` ;
- **au-delà de trois langues par recherche** (`MAX_LANGUAGES`), le coût (une
  requête × moteurs par langue) dépasse le gain : la sélection est tronquée et
  l'utilisateur prévenu ;
- **le filtre ne s'applique jamais à une sélection explicite** : un `github`
  demandé à la main part même pour un ensemble français. C'est l'arbitrage
  « l'appelant sait ce qu'il veut » : le filtre protège les **défauts**, il ne
  censure pas un choix.

Régénérer les tableaux après avoir touché `routing.py` ou `categories.py` :

```bash
python scripts/routing_matrix.py        # moteurs, API, catégories chinoises
```

Retour : [`1.md`](1.md) · [`fournisseurs-web.md`](fournisseurs-web.md) ·
[`mcp.md`](mcp.md) · [`diagnostics.md`](diagnostics.md)
