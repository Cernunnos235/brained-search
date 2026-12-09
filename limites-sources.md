# limites-sources.md — plafonds, défauts et verbes HTTP, source par source

Complément de [`routage-langues.md`](routage-langues.md) (quel moteur pour
quelle langue) et de [`fournisseurs-web.md`](fournisseurs-web.md) (quel
fournisseur pour quel créneau) : ce fichier répond à deux questions, pour
chaque source — **combien** de résultats on peut lui demander, et **avec quels
paramètres par défaut**.

Les valeurs sont celles du code (`providers/*.py`, `config.PROFILES`) : un
plafond affiché ici est celui qui est réellement appliqué, pas une
recommandation.

---

## 1. GET ou POST : le verbe de l'appel

C'est le **verbe HTTP**, et il n'est pas décoratif : il dit où passent les
paramètres.

| Verbe  | Où passent les paramètres              | Ce que ça implique ici                                                                                                                                                                                                                                     |
| ------ | -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET`  | dans l'URL, après `?` (`?q=…&rows=10`) | appel **idempotent** et **cachable** : la même URL rend la même chose. Toutes les APIs bibliographiques, GDELT, HN Algolia, Stack Exchange, GitHub et SearXNG s'appellent ainsi. Le corps de la réponse est le seul résultat.                              |
| `POST` | dans le **corps** JSON de la requête   | appel qui « soumet » une recherche à un service facturé : Decodo, Bright Data, ReefAPI, Keenable, LangSearch, AnySearch. La clé part dans un en-tête (`Authorization: Bearer …`, `x-api-key`, `X-API-Key`) et le corps porte `query`, `gl`, `hl`, `count`… |

Conséquence pratique : une réponse `GET` se rejoue à l'identique depuis un
navigateur ou `curl` en recopiant l'URL ; une réponse `POST` demande de
reconstruire le corps JSON et l'en-tête d'authentification.

---

## 2. Fournisseurs Web et SERP : volume, défaut, plafond

`défaut` = ce qui part quand l'appelant ne précise rien ; `plafond API` = le
maximum que le service accepte (au-delà : `400`) ; `plafond app` = la borne
appliquée par le code avant l'envoi (`results_count()` ramène dans
`1…max_results_cap`, ou un `min()` explicite).

| Source                             | Verbe                                                         | Paramètre de volume                              | Défaut                                                                             | Plafond API                                         | Plafond app                                                             | Coût / quota             |
| ---------------------------------- | ------------------------------------------------------------- | ------------------------------------------------ | ---------------------------------------------------------------------------------- | --------------------------------------------------- | ----------------------------------------------------------------------- | ------------------------ |
| **SearXNG** (tous les moteurs)     | `GET <instance>/search`                                       | _(aucun)_ — une page, tous les moteurs à la fois | 20 (`search(..., max_results=20)`)                                                 | la page 1 de chaque moteur (~10–20 selon le moteur) | `results_per_query` (24 / 24 / 30) ; 3 langues au plus, donc 3 requêtes | gratuit, instance locale |
| **Decodo** (Google)                | `POST https://data.decodo.com/v1/search`                      | _(aucun)_ — `page` seulement                     | 10                                                                                 | 1 page (~10 organiques)                             | `results_per_query`, troncature sur le nombre de hits                   | 1 crédit par page        |
| **Bright Data** (Baidu, canal `ⓑ`) | `POST https://api.brightdata.com/request` (zone)              | `num` **déprécié** — non envoyé                  | 10                                                                                 | 1 page (~10 organiques)                             | `results_per_query`                                                     | 1 requête facturée       |
| **ReefAPI** (`bing`)               | `POST https://api.reefapi.com/bing/v1/search`                 | `count`                                          | 10                                                                                 | **1–50**                                            | `results_per_query`                                                     | 1 crédit                 |
| **ReefAPI** (`brave`)              | `POST https://api.reefapi.com/brave/v1/search`                | _(aucun)_ — ni `count` ni `page` envoyés         | 1 page                                                                             | 1 page                                              | —                                                                       | 2 crédits                |
| **Keenable**                       | `POST https://api.keenable.ai/v1/search` (`/public` sans clé) | `max_results`                                    | 10                                                                                 | 50 (`MAX_RESULTS_CAP`)                              | `results_per_query`, ramené à 50                                        | gratuit (IP) ou crédits  |
| **SerpAPI** _(hors routage)_       | `GET https://serpapi.com/search`                              | `rn` (+ `pn`, `gpc`)                             | 10                                                                                 | **1–50**                                            | ramené dans 1–50, puis non routé                                        | 1 crédit                 |
| **LangSearch**                     | `POST https://api.langsearch.com/v1/web-search`               | `count`                                          | **15** (`LANGSEARCH_COUNT`) sur la voie groupée ; `results_per_query` sur l'onglet | 50                                                  | `langsearch_count` s'il est réglé, sinon les défauts ci-contre          | gratuit, sans quota      |
| **AnySearch**                      | `POST https://api.anysearch.com/v1/search`                    | `max_results`                                    | 10 (`DEFAULT_RESULTS`)                                                             | **10**                                              | `results_per_query`, ramené à 10                                        | 1 000 recherches/jour    |

Notes :

- **SearXNG n'a pas de `count`** : il rend la page 1 de l'instance, tous
  moteurs confondus. Le code parse `payload[: max_results * 3]` puis s'arrête
  dès `len(hits) >= max_results` — le plafond réel est donc
  `results_per_query`, jamais plus. Aucun `pageno` n'est envoyé : pas de page 2.
- **Decodo et Bright Data ne prennent pas de nombre de résultats** : une page
  de SERP, facturée une fois. Demander 24 résultats ne fait pas 3 pages
  facturées, seulement 24 hits au maximum dans la page rendue.
- **LangSearch** reçoit `count=15` par le routage (`dispatch`, voie groupée) ;
  sur l'onglet il reçoit `results_per_query`, et `langsearch_count` (variable
  `LANGSEARCH_COUNT`) remplace les deux s'il est réglé (`0` = aucun réglage).
  L'API borne à 50, donc `results_per_query` à 100 y est ramené à 50.
- **AnySearch** est borné à 10 par l'API : `ANYSEARCH_MAX_RESULTS` au-delà de
  10 est ramené à 10, et `0` suit `results_per_query`.
- **Le plan de la catégorie `general`** (`categories.GENERAL_SLOTS`) fixe ses
  propres plafonds, indépendamment de `results_per_query` : SearXNG et le SERP
  à quota 15 (ensemble 1), AnySearch 12 (ensemble 2) puis 17 (ensemble 3 de
  `deep`), Keenable 17, LangSearch 10 pour le dernier ensemble. `BRAINED_LLM2_SIZE=medium`
  les relève de moitié (23, 18, 26, 15) — sauf AnySearch, ramené à 10 par l'API.
  Hors de ce plan, les fournisseurs reçoivent `results_per_query` du profil
  (24 / 24 / 30) et LangSearch `count=15`.

---

## 3. APIs gratuites : volume, défaut, plafond

Toutes en `GET`, sans clé obligatoire (OpenAlex et Stack Exchange acceptent une
clé pour relever leur limite ; Semantic Scholar aussi).

| API                | Endpoint                   | Paramètre de volume | Défaut | Plafond (constante) | Demandé par l'app   | Langue                            | Fraîcheur                       |
| ------------------ | -------------------------- | ------------------- | ------ | ------------------- | ------------------- | --------------------------------- | ------------------------------- |
| `openalex`         | `GET /works`               | `per-page`          | 10     | **200**             | `results_per_query` | `filter=language:<code>`          | `filter=from_publication_date:` |
| `crossref`         | `GET /works`               | `rows`              | 10     | **100**             | `results_per_query` | non (index multilingue)           | `filter=from-pub-date:`         |
| `hal`              | `GET` Solr                 | `rows`              | 10     | **100**             | `results_per_query` | `fq=language_s:<code>`            | `fq=producedDateY_i:[…]`        |
| `arxiv`            | `GET` Atom                 | `max_results`       | 10     | **100**             | `results_per_query` | non (index anglophone)            | `sortBy=submittedDate`          |
| `semantic scholar` | `GET /paper/search`        | `limit`             | 10     | **100**             | `results_per_query` | non (index anglophone)            | `publicationDateOrYear`         |
| `dblp`             | `GET /search/publ/api`     | `h`                 | 10     | **100**             | `results_per_query` | non (index anglophone)            | **non** (aucun filtre de date)  |
| `gdelt`            | `GET /api/v2/doc/doc`      | `maxrecords`        | 10     | **250**             | `results_per_query` | non (65 langues)                  | `timespan`                      |
| `hackernews`       | `GET` Algolia              | `hitsPerPage`       | 10     | **100**             | `results_per_query` | non (index anglophone)            | `numericFilters=created_at_i>…` |
| `stackoverflow`    | `GET /2.3/search/advanced` | `pagesize`          | 10     | **100**             | `results_per_query` | non (le `site` décide)            | **non** (pas de filtre de date) |
| `github`           | `GET /search/repositories` | `per_page`          | 10     | **100**             | `results_per_query` | non (qualificatif, pas paramètre) | `pushed:>=…` dans `q`           |

Toutes reçoivent `results_per_query` (24 / 24 / 30 selon le profil, borné à
1–100 par les réglages) ; c'est la constante de la colonne précédente qui
tranche quand elle est plus basse. Trois limites qui ne sont pas des volumes
mais qui comptent :

- **GDELT** impose **5 s minimum entre deux appels** (`DEFAULT_MIN_INTERVAL_S`) ;
  l'appel suivant attend son tour au lieu de recevoir un `429` ;
- **Semantic Scholar** répond `429` presque en continu sans clé : cooldown de
  **900 s** après un refus, puis relais sur le moteur SearXNG homonyme ;
- **Stack Exchange** a la même veille (**900 s**) quand l'API annonce sa limite.

---

## 4. Plafonds applicatifs : combien d'URL et de passages on garde

Le nombre de résultats demandés n'est pas le nombre d'URL lues : la
présélection, le scraping et la fusion ont leurs propres plafonds, fixés par le
**profil** (`config.PROFILES`).

| Réglage                                                 | `fast` | `balanced` | `extended` | Bornes du réglage |
| ------------------------------------------------------- | ------ | ---------- | ---------- | ----------------- |
| `results_per_query` (par source, par ensemble)          | 24     | 24         | 30         | 1–100             |
| `max_urls` (pages lues, citables)                       | 8      | 8          | 10         | 1–50              |
| `reserve_urls` (pages en réserve si une lecture échoue) | 4      | 4          | 6          | 0–20              |
| `rag_top_k` (passages de l'index interne)               | 15     | 15         | 27         | 1–100             |
| `max_passages` (passages envoyés à sum_LLM)             | 26     | 40         | 70         | 1–200             |
| `max_passages_per_url`                                  | 4      | 6          | 7          | 1–20              |
| `max_tokens` (contexte de la synthèse)                  | 42 000 | 60 000     | 120 000    | 1 000–1 000 000   |
| `max_keyword_sets`                                      | 3      | 3          | 5          | 1–10              |
| `deadline_s`                                            | 29     | 75         | 135        | 5–600             |

Plafonds globaux ou par domaine, réglés hors profil :

| Limite                             | Valeur par défaut           | Variable                                                   |
| ---------------------------------- | --------------------------- | ---------------------------------------------------------- |
| URL retenues par domaine           | **2**                       | `MAX_URLS_PER_DOMAIN`                                      |
| Passages par URL                   | **7** (profil : 4/6/7)      | `MAX_PASSAGES_PER_URL`                                     |
| Passages par domaine               | **10**                      | `MAX_PASSAGES_PER_DOMAIN`                                  |
| Langues de recherche par requête   | **3** (`MAX_LANGUAGES`)     | — (constante)                                              |
| Ensembles de mots-clés par requête | **10** (`MAX_KEYWORD_SETS`) | — (constante)                                              |
| Mots-clés par ensemble             | **8**                       | — (schéma `WebQuery`)                                      |
| Longueur d'un extrait conservé     | **1 000 caractères**        | — (constante) ; 300 pour l'extrait de repli de Bright Data |

---

## 5. Ce que ces plafonds ne font pas

- **Ils ne rationnent pas les appels** : il n'y a plus de compteur local
  (`1.md` §4.24) ; un fournisseur configuré est appelé dès que son créneau
  s'ouvre, un cache hit n'émet aucun appel, et une panne est relayée sur
  l'API suivante du même créneau (`fournisseurs-web.md` §4.23).
- **Ils ne tronquent pas une sélection explicite** : un moteur demandé à la
  main part même s'il ne sert pas la langue (le filtre protège les défauts).
- **Ils ne changent pas le routage** : la catégorie et la langue décident de
  la source (`routage-langues.md`), le profil décide seulement du volume.

Retour : [`1.md`](1.md) · [`routage-langues.md`](routage-langues.md) ·
[`fournisseurs-web.md`](fournisseurs-web.md) · [`mcp.md`](mcp.md) ·
[`diagnostics.md`](diagnostics.md)
