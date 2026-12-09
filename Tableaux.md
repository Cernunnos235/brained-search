# Tableaux.md — moteurs et API par langue et par catégorie, plafonds et paramètres

La vue d'ensemble en un seul fichier : **quel moteur ou quelle API sert chaque
couple (catégorie, langue)**, avec **quels paramètres**, et **quelles limites**
combien de résultats chaque source accepte, combien de pages l'application
garde. Complément de [`routage-langues.md`](routage-langues.md) (le raisonnement
du routage), [`limites-sources.md`](limites-sources.md) (le détail des plafonds)
et [`fournisseurs-web.md`](fournisseurs-web.md) (l'historique des créneaux) :
ces tableaux sont **calculés depuis le code** (`routing.py`, `categories.py`,
`providers/*.py`, `config.PROFILES`) par `python scripts/gen_tableaux.py` — un
tableau faux serait un tableau regénéré.

---

## 1. Comment lire le grand tableau

Chaque ensemble de mots-clés interroge **quatre couches en parallèle**, et la
cellule du tableau en montre trois :

| Couche                                         | Quel ensemble                               | Paramètres                                                                                                                                                                                                    |
| ---------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **SearXNG** (instance locale)                  | **tous**                                    | `q`, `language=<code de la colonne>`, `engines=<un moteur de la cellule>`, `time_range`, `safesearch` — un moteur par ensemble, en tournant dans l'ordre de la cellule                                        |
| **SERP à quota**                               | le **1ᵉʳ** ensemble (tous en usage `light`) | Decodo → Google : `query`, `gl`/`locale` de la colonne (§3), `page=1` ; relais ReefAPI → Keenable sur panne. Cellule marquée **ⓑ** : l'ensemble **chinois** part chez Bright Data → Baidu à la place (§ 4.27) |
| **LangSearch**                                 | les ensembles **2 et suivants**             | `query`, `count=15` (voie groupée), `freshness` — pas de champ de langue ; jamais sur le même ensemble que Baidu                                                                                              |
| **APIs bibliographiques / code / presse** (§4) | **tous** les ensembles de la catégorie      | gratuites, sans quota, en parallèle — une par ensemble, avec le paramètre de volume du §7                                                                                                                     |

Notation d'une cellule :

- `**gras**` : le moteur SearXNG du **premier** ensemble ; les suivants (séparés
  par `·`) prennent le relais ensemble par ensemble, en bouclant ;
- `— API : …` : les sources servies par une **API** (pas par l'instance SearXNG) ;
- `→` : **repli** — aucun moteur de la catégorie ne sert cette langue, les
  moteurs généraux de la langue prennent le relais (natif en tête, puis
  `brave · duckduckgo · google · startpage`) ;
- `ⓑ` : canal chinois — l'ensemble de mots-clés chinois de cette catégorie est
  servi par **Bright Data → Baidu** (son seul appel payant) au lieu de
  Decodo → Google ; sans relais possible.

Toute autre langue (`es`, `it`, `ja`, `pt`, `pl`, `hi`…) est acceptée : profil
neutre (son code, son pays de `LANGUAGE_COUNTRIES`), moteurs généraux — elle
n'a de colonne ici que si elle apporte un moteur natif.

**Exception : la catégorie `general` des outils MCP.** Les trois outils Web
(`fast_search`, `brained_search`, `deep_brained_search`) y remplacent ce
partage par un plan fixe, une source par ensemble
(`categories.GENERAL_SLOTS`, [`fournisseurs-web.md`](fournisseurs-web.md) §4.40) :

| Ensemble   | Sources                                                                | `little` | `medium` (× 1,5) |
| ---------- | ---------------------------------------------------------------------- | -------- | ---------------- |
| 1          | SearXNG `brave` + `duckduckgo`, puis le SERP à quota (Decodo → Google) | 15 + 15  | 23 + 23          |
| 2          | AnySearch                                                              | 12       | 18               |
| 3 (`deep`) | Keenable, AnySearch                                                    | 17 + 17  | 26 + 26          |
| dernier    | Baidu si l'ensemble est chinois, sinon LangSearch                      | 12 / 10  | 18 / 15          |

Aucun autre fournisseur n'intervient sur ces ensembles : pas de LangSearch sur
le premier, pas de SearXNG sur les suivants. Un fournisseur non configuré
disparaît, `quota_mode=frequent` retire les appels facturés (SERP, Baidu), et
SearXNG reprend ses moteurs généraux si un ensemble se retrouve sans personne.

<!-- prettier-ignore -->
## 2. Le grand tableau : catégories (lignes) × langues (colonnes)

| Catégorie       | English `en`                                                                                         | Chinese `zh`                                                                     | French `fr`                                                                      | German `de`                                                                    | Russian `ru`                                                                      | Korean `ko`                                                                      | Czech `cs`                                                                        |
| --------------- | ---------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `general`       | **brave** · duckduckgo · google · startpage                                                          | **brave** · duckduckgo · google · startpage                                      | **brave** · duckduckgo · google · startpage                                      | **brave** · duckduckgo · google · startpage                                    | **brave** · duckduckgo · google · startpage                                       | **brave** · duckduckgo · google · startpage                                      | **brave** · duckduckgo · google · startpage                                       |
| `news`          | **brave.news** · duckduckgo news · google news — API : gdelt                                         | **brave.news** · duckduckgo news · google news — API : gdelt                     | **brave.news** · duckduckgo news · google news — API : gdelt                     | **brave.news** · duckduckgo news · google news — API : gdelt                   | **brave.news** · duckduckgo news · google news — API : gdelt                      | **brave.news** · duckduckgo news · google news — API : gdelt                     | **brave.news** · duckduckgo news · google news — API : gdelt                      |
| `it`            | **wikipedia** — API : dblp, stackoverflow, github                                                    | **baidu** · wikipedia — ⓑ                                                        | **wikipedia**                                                                    | **wikipedia**                                                                  | **wikipedia**                                                                     | **wikipedia**                                                                    | **wikipedia**                                                                     |
| `legal`         | **google scholar** · wikipedia — API : openalex, crossref, hal                                       | **google scholar** · wikipedia — API : openalex, crossref                        | **google scholar** · wikipedia — API : openalex, crossref, hal                   | **google scholar** · wikipedia — API : openalex, crossref                      | **google scholar** · wikipedia — API : openalex, crossref                         | **google scholar** · wikipedia — API : openalex, crossref                        | **google scholar** · wikipedia — API : openalex, crossref                         |
| `cybersecurity` | → **brave** · duckduckgo · google · startpage — API : openalex, arxiv, stackoverflow, github         | → **baidu** · brave · duckduckgo · google · startpage — API : openalex           | → **qwant** · brave · duckduckgo · google · startpage — API : openalex           | → **gmx** · brave · duckduckgo · google · startpage — API : openalex           | → **yandex** · brave · duckduckgo · google · startpage — API : openalex           | → **naver** · brave · duckduckgo · google · startpage — API : openalex           | → **seznam** · brave · duckduckgo · google · startpage — API : openalex           |
| `medical`       | **europepmc** · pubmed                                                                               | → **baidu** · brave · duckduckgo · google · startpage                            | → **qwant** · brave · duckduckgo · google · startpage                            | → **gmx** · brave · duckduckgo · google · startpage                            | → **yandex** · brave · duckduckgo · google · startpage                            | → **naver** · brave · duckduckgo · google · startpage                            | → **seznam** · brave · duckduckgo · google · startpage                            |
| `academic`      | **google scholar** — API : openalex, semantic scholar, crossref, hal, dblp                           | **baidu** · google scholar — API : openalex, crossref — ⓑ                        | **google scholar** — API : openalex, crossref, hal                               | **google scholar** — API : openalex, crossref                                  | **google scholar** — API : openalex, crossref                                     | **google scholar** — API : openalex, crossref                                    | **google scholar** — API : openalex, crossref                                     |
| `ai`            | → **brave** · duckduckgo · google · startpage — API : openalex, semantic scholar, arxiv              | **baidu** — API : openalex — ⓑ                                                   | → **qwant** · brave · duckduckgo · google · startpage — API : openalex           | → **gmx** · brave · duckduckgo · google · startpage — API : openalex           | → **yandex** · brave · duckduckgo · google · startpage — API : openalex           | → **naver** · brave · duckduckgo · google · startpage — API : openalex           | → **seznam** · brave · duckduckgo · google · startpage — API : openalex           |
| `astronomy`     | → **brave** · duckduckgo · google · startpage — API : openalex, arxiv, crossref                      | **baidu** — API : openalex, crossref — ⓑ                                         | → **qwant** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **gmx** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **yandex** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **naver** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **seznam** · brave · duckduckgo · google · startpage — API : openalex, crossref |
| `chemistry`     | **pubmed** — API : openalex, crossref                                                                | **baidu** — API : openalex, crossref — ⓑ                                         | → **qwant** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **gmx** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **yandex** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **naver** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **seznam** · brave · duckduckgo · google · startpage — API : openalex, crossref |
| `coding`        | → **brave** · duckduckgo · google · startpage — API : arxiv, dblp, stackoverflow, github, hackernews | **baidu** — ⓑ                                                                    | → **qwant** · brave · duckduckgo · google · startpage                            | → **gmx** · brave · duckduckgo · google · startpage                            | → **yandex** · brave · duckduckgo · google · startpage                            | → **naver** · brave · duckduckgo · google · startpage                            | → **seznam** · brave · duckduckgo · google · startpage                            |
| `finance`       | **google news** · brave.news · duckduckgo news · wikipedia                                           | **google news** · brave.news · duckduckgo news · wikipedia                       | **google news** · brave.news · duckduckgo news · wikipedia                       | **google news** · brave.news · duckduckgo news · wikipedia                     | **google news** · brave.news · duckduckgo news · wikipedia                        | **google news** · brave.news · duckduckgo news · wikipedia                       | **google news** · brave.news · duckduckgo news · wikipedia                        |
| `economy`       | **google scholar** — API : openalex, crossref, hal                                                   | **google scholar** — API : openalex, crossref                                    | **google scholar** — API : openalex, crossref, hal                               | **google scholar** — API : openalex, crossref                                  | **google scholar** — API : openalex, crossref                                     | **google scholar** — API : openalex, crossref                                    | **google scholar** — API : openalex, crossref                                     |
| `geopolitics`   | **brave.news** · google news · wikipedia — API : gdelt                                               | **brave.news** · google news · wikipedia — API : gdelt                           | **brave.news** · google news · wikipedia — API : gdelt                           | **brave.news** · google news · wikipedia — API : gdelt                         | **brave.news** · google news · wikipedia — API : gdelt                            | **brave.news** · google news · wikipedia — API : gdelt                           | **brave.news** · google news · wikipedia — API : gdelt                            |
| `history`       | **wikipedia** · wikidata — API : openalex, crossref, hal                                             | **wikipedia** · wikidata — API : openalex, crossref                              | **wikipedia** · wikidata — API : openalex, crossref, hal                         | **wikipedia** · wikidata — API : openalex, crossref                            | **wikipedia** · wikidata — API : openalex, crossref                               | **wikipedia** · wikidata — API : openalex, crossref                              | **wikipedia** · wikidata — API : openalex, crossref                               |
| `mythology`     | **wikipedia** · wikidata                                                                             | **wikipedia** · wikidata                                                         | **wikipedia** · wikidata                                                         | **wikipedia** · wikidata                                                       | **wikipedia** · wikidata                                                          | **wikipedia** · wikidata                                                         | **wikipedia** · wikidata                                                          |
| `physics`       | → **brave** · duckduckgo · google · startpage — API : openalex, arxiv, crossref                      | **baidu** — API : openalex, crossref — ⓑ                                         | → **qwant** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **gmx** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **yandex** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **naver** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **seznam** · brave · duckduckgo · google · startpage — API : openalex, crossref |
| `psychology`    | **pubmed** — API : openalex, crossref                                                                | → **baidu** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **qwant** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **gmx** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **yandex** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **naver** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **seznam** · brave · duckduckgo · google · startpage — API : openalex, crossref |
| `mathematics`   | → **brave** · duckduckgo · google · startpage — API : openalex, arxiv, crossref                      | **baidu** — API : openalex, crossref — ⓑ                                         | → **qwant** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **gmx** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **yandex** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **naver** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **seznam** · brave · duckduckgo · google · startpage — API : openalex, crossref |
| `science_other` | → **brave** · duckduckgo · google · startpage — API : openalex, semantic scholar, crossref           | **baidu** — API : openalex, crossref — ⓑ                                         | → **qwant** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **gmx** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **yandex** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **naver** · brave · duckduckgo · google · startpage — API : openalex, crossref | → **seznam** · brave · duckduckgo · google · startpage — API : openalex, crossref |
| `social_media`  | **reddit** · mastodon · lemmy                                                                        | **mastodon** · lemmy                                                             | **mastodon** · lemmy                                                             | **mastodon** · lemmy                                                           | **mastodon** · lemmy                                                              | **mastodon** · lemmy                                                             | **mastodon** · lemmy                                                              |

À lire avec trois conséquences assumées : `medical`, `coding` et `cybersecurity`
n'ont que des moteurs **anglophones** (hors repli) ; `legal` garde le même
premier moteur partout (sources multilingues) ; `social_media` en chinois passe
par `mastodon` (ni `reddit` ni `lemmy` ne servent le chinois, et Baidu
n'indexe pas ces réseaux).

<!-- prettier-ignore -->
## 3. Par langue : pays du SERP, locale, moteurs natifs

| Langue  | Code | Pays SERP (`gl`) | Langue SERP (`hl`/`locale`) | Moteurs natifs | SERP à quota (1ᵉʳ ensemble)         |
| ------- | ---- | ---------------- | --------------------------- | -------------- | ----------------------------------- |
| English | `en` | `US`             | `en`                        | —              | `decodo` → Google                   |
| Chinese | `zh` | `CN`             | `zh`                        | `baidu`        | `brightdata` → Baidu (catégories ⓑ) |
| French  | `fr` | `FR`             | `fr`                        | `qwant`        | `decodo` → Google                   |
| German  | `de` | `DE`             | `de`                        | `gmx`          | `decodo` → Google                   |
| Russian | `ru` | `RU`             | `ru`                        | `yandex`       | `decodo` → Google                   |
| Korean  | `ko` | `KR`             | `ko`                        | `naver`        | `decodo` → Google                   |
| Czech   | `cs` | `CZ`             | `cs`                        | `seznam`       | `decodo` → Google                   |

- Le SERP reçoit `gl`/`hl` **déduits du code de l'ensemble** : une région
  explicite l'emporte (`fr-CA` → `gl=CA`, `hl=fr`), le code complet reste
  envoyé tel quel à SearXNG et aux SERP (`zh-Hans`) ;
- au plus **3 langues** par recherche (`MAX_LANGUAGES`) : au-delà, la sélection
  est tronquée et l'utilisateur prévenu ;
- le japonais n'a plus de moteur natif (`goo` a quitté le catalogue SearXNG).

<!-- prettier-ignore -->
## 4. Les API par langue

Une API n'est interrogée que pour une langue que son index sert
(`routing.ENGINE_LANGUAGES`) ; entre parenthèses, le relais de l'instance SearXNG
si l'API échoue ou ne rend rien. Aucune ne consomme de quota.

| API                   | English                          | Chinese                  | French                   | German                   | Russian                  | Korean                   | Czech                    |
| --------------------- | -------------------------------- | ------------------------ | ------------------------ | ------------------------ | ------------------------ | ------------------------ | ------------------------ |
| pays du SERP (`gl`)   | `US`                             | `CN`                     | `FR`                     | `DE`                     | `RU`                     | `KR`                     | `CZ`                     |
| langue du SERP (`hl`) | `en`                             | `zh`                     | `fr`                     | `de`                     | `ru`                     | `ko`                     | `cs`                     |
| SERP à quota          | Google                           | Baidu                    | Google                   | Google                   | Google                   | Google                   | Google                   |
| LangSearch            | oui                              | —                        | oui                      | oui                      | oui                      | oui                      | oui                      |
| `openalex`            | oui (`searxng:openalex`)         | oui (`searxng:openalex`) | oui (`searxng:openalex`) | oui (`searxng:openalex`) | oui (`searxng:openalex`) | oui (`searxng:openalex`) | oui (`searxng:openalex`) |
| `semantic scholar`    | oui (`searxng:semantic scholar`) | —                        | —                        | —                        | —                        | —                        | —                        |
| `arxiv`               | oui (`searxng:arxiv`)            | —                        | —                        | —                        | —                        | —                        | —                        |
| `crossref`            | oui (`searxng:crossref`)         | oui (`searxng:crossref`) | oui (`searxng:crossref`) | oui (`searxng:crossref`) | oui (`searxng:crossref`) | oui (`searxng:crossref`) | oui (`searxng:crossref`) |
| `hal`                 | oui                              | —                        | oui                      | —                        | —                        | —                        | —                        |
| `dblp`                | oui                              | —                        | —                        | —                        | —                        | —                        | —                        |
| `stackoverflow`       | oui (`searxng:stackoverflow`)    | —                        | —                        | —                        | —                        | —                        | —                        |
| `github`              | oui (`searxng:github`)           | —                        | —                        | —                        | —                        | —                        | —                        |
| `hackernews`          | oui                              | —                        | —                        | —                        | —                        | —                        | —                        |
| `gdelt`               | oui                              | oui                      | oui                      | oui                      | oui                      | oui                      | oui                      |

Trois veilles qui ne sont pas des langues : **Semantic Scholar** répond `429`
presque en continu sans clé (cooldown 900 s, puis relais SearXNG), **Stack
Exchange** a la même veille quand l'API annonce sa limite, et **GDELT** impose
5 s minimum entre deux appels.

## 5. AnySearch : le tag par catégorie (toutes langues)

AnySearch reçoit **tous** les ensembles, avec `max_results` (§7) et le `tag`
vertical de sa catégorie — une valeur vide demande l'index général.

| Catégorie       | Tag AnySearch                | Paramètres imposés |
| --------------- | ---------------------------- | ------------------ |
| `general`       | — (index général)            | —                  |
| `news`          | — (index général)            | —                  |
| `it`            | `code.qa`                    | —                  |
| `legal`         | `legal.legislation`          | —                  |
| `cybersecurity` | `cybersecurity.threat_intel` | `target` = requête |
| `medical`       | `health.trial`               | —                  |
| `academic`      | `academic.paper`             | —                  |
| `ai`            | `academic.paper`             | —                  |
| `astronomy`     | `academic.paper`             | —                  |
| `chemistry`     | `academic.paper`             | —                  |
| `coding`        | `code.snippet`               | —                  |
| `finance`       | `finance.news`               | `type`=`general`   |
| `economy`       | — (index général)            | —                  |
| `geopolitics`   | — (index général)            | —                  |
| `history`       | — (index général)            | —                  |
| `mythology`     | — (index général)            | —                  |
| `physics`       | `academic.paper`             | —                  |
| `psychology`    | `academic.paper`             | —                  |
| `mathematics`   | `academic.paper`             | —                  |
| `science_other` | `academic.paper`             | —                  |
| `social_media`  | `social_media.social_media`  | —                  |

`BRAINED_ANYSEARCH_<CATÉGORIE>_TAG` remplace n'importe quelle ligne ; une
capacité qui refuse la valeur est rejouée sur l'index général.

<!-- prettier-ignore -->
## 6. Les paramètres envoyés, source par source

`GET` : paramètres dans l'URL (idempotent, rejouable depuis un navigateur).
`POST` : paramètres dans le corps JSON, clé dans un en-tête (`Authorization: Bearer …`, `x-api-key`, `X-API-Key`, `X-Keenable-Title`). Les filtres de
domaines de l'appelant (`include_domains` / `exclude_domains`) partent partout
en **opérateurs** `site:` / `-site:` ajoutés à la requête — sauf chez SearXNG,
qui ne les reçoit pas (la présélection d'URL s'en charge).

### 6.1 Fournisseurs Web et SERP

| Source                     | Verbe  | Endpoint                                         | Paramètres envoyés                                                                                                                   | Contrat particulier                                                                                                                                               |
| -------------------------- | ------ | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **SearXNG**                | `GET`  | `<instance>/search`                              | `q`, `format=json`, `language=<code>`, `engines=<un moteur>`, `time_range` (`day/week/month/year`), `safesearch`, `disabled_engines` | pas de `pageno` (page 1 seulement), pas de champ de volume ; 1 langue par requête                                                                                 |
| **Decodo** (Google)        | `POST` | `data.decodo.com/v1/search`                      | `query`, `gl`, `locale`, `page=1`, `uule` (si réglé) — Bearer                                                                        | `gl`/`locale` suivent la langue de l'ensemble (`fr` → `FR`/`fr`, `fr-CA` → `CA`/`fr`), défauts `US`/`en` ; `geo` jamais envoyé ; `original_link` préféré à `link` |
| **Bright Data** (Baidu, ⓑ) | `POST` | `api.brightdata.com/request`                     | `zone`, `url` = Baidu (`wd=` requête + `-site:` liste noire), `format=raw`                                                           | HTML parsé maison : l'URL réelle est l'attribut `mu` ; liste noire à deux étages (requête + parsing) ; délai 20 s (~850 Ko/page)                                  |
| **ReefAPI** (bing)         | `POST` | `api.reefapi.com/bing/v1/search`                 | `q`, `count`, `hl`, `gl`, `freshness` (`day/week/month`), `safe` — `x-api-key`                                                       | relais de Decodo sur panne ; un paramètre inconnu → `INVALID_PARAM`                                                                                               |
| **ReefAPI** (brave)        | `POST` | `api.reefapi.com/brave/v1/search`                | `q`, `country`, `freshness` (jusqu'à `year`), `safesearch`                                                                           | pas de `count` (une page) ; 2 crédits par recherche                                                                                                               |
| **Keenable**               | `POST` | `api.keenable.ai/v1/search` (`/public` sans clé) | `query`, `mode=realtime`, `max_results`, `exclude_domains`, `published_after`                                                        | dernier recours du créneau ; sans clé : en-tête `X-Keenable-Title`                                                                                                |
| **LangSearch**             | `POST` | `api.langsearch.com/v1/web-search`               | `query`, `count`, `freshness`, `includeDomains`/`excludeDomains`, `contents` (texte non demandé sur la voie groupée)                 | pas de champ de langue (spec officielle) ; ensembles 2+ et dernier recours                                                                                        |
| **AnySearch**              | `POST` | `api.anysearch.com/v1/search`                    | `query`, `max_results`, `tag` (§5), `params` (`target`, `type`…), `language`/`zone` (si renseignés)                                  | `max_results` borné 1–10 ; tous les ensembles ; 1 000 recherches/jour                                                                                             |
| **SerpApi** (hors routage) | `GET`  | `serpapi.com/search`                             | `engine=baidu`, `q`, `ct=2`, `rn`, `pn=1`, `gpc` (fenêtre de dates), clé en paramètre                                                | conservé, désactivé : rien ne l'appelle                                                                                                                           |

### 6.2 APIs gratuites (toutes sans quota)

| API                | Endpoint                   | Paramètres envoyés                                                                                                           | Langue                  | Fraîcheur                |
| ------------------ | -------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ----------------------- | ------------------------ |
| `openalex`         | `GET /works`               | `search`, `per-page`, `select`, `filter` (`from_publication_date:`, `language:<code>`), `mailto`/`api_key` (si fournis)      | `filter=language:`      | `from_publication_date:` |
| `crossref`         | `GET /works`               | `query`, `rows`, `filter=from-pub-date:`, `mailto`                                                                           | non (index multilingue) | `from-pub-date:`         |
| `hal`              | `GET` (Solr)               | `q`, `rows`, `fq` (`language_s:<code>`, `producedDateY_i:[…]`), `sort=producedDateY_i desc`                                  | `fq=language_s:`        | `producedDateY_i`        |
| `arxiv`            | `GET` (Atom)               | `search_query`, `start=0`, `max_results`, `sortBy` (`submittedDate` si fraîcheur, sinon `relevance`), `sortOrder=descending` | non (anglophone)        | `sortBy=submittedDate`   |
| `semantic scholar` | `GET /paper/search`        | `query`, `limit`, `publicationDateOrYear`                                                                                    | non (anglophone)        | `publicationDateOrYear`  |
| `dblp`             | `GET /search/publ/api`     | `q`, `h`, `format`                                                                                                           | non (anglophone)        | **aucun**                |
| `gdelt`            | `GET /api/v2/doc/doc`      | `query`, `mode=artlist`, `format=json`, `maxrecords`, `sort` (`hybridrel`, `datedesc` si `timespan`), `timespan`             | non (65+ langues)       | `timespan`               |
| `hackernews`       | `GET` (Algolia)            | `query`, `tags=story`, `hitsPerPage`, `numericFilters=created_at_i>…`                                                        | non (anglophone)        | `numericFilters`         |
| `stackoverflow`    | `GET /2.3/search/advanced` | `order=desc`, `sort=relevance`, `q`, `site`, `pagesize`, `key` (si fournie)                                                  | non (le `site` décide)  | **aucun**                |
| `github`           | `GET /search/repositories` | `q` (`pushed:>=…` pour la fraîcheur), `per_page`                                                                             | non (anglophone)        | `pushed:>=…` dans `q`    |

<!-- prettier-ignore -->
## 7. Limites de volume : défaut, plafond API, plafond applicatif

`défaut demandé` = ce que l'application envoie quand l'appelant ne précise rien
(le **profil** le fixe : 24 / 24 / 30 selon `fast` / `balanced` / `extended`) ;
`plafond API` = le maximum que le service accepte (au-delà : `400`) ;
`plafond app` = la borne appliquée par le code avant l'envoi.

### 7.1 Fournisseurs Web et SERP

| Source                     | Paramètre de volume                | Défaut demandé                                                                                     | Plafond API                      | Plafond app                                                    | Coût / quota                  |
| -------------------------- | ---------------------------------- | -------------------------------------------------------------------------------------------------- | -------------------------------- | -------------------------------------------------------------- | ----------------------------- |
| **SearXNG**                | _(aucun)_ — une page, tous moteurs | `results_per_query` (24 / 24 / 30)                                                                 | page 1 de chaque moteur (~10–20) | `results_per_query`, parse arrêté dès `max_results` hits       | gratuit, instance locale      |
| **Decodo** (Google)        | _(aucun)_ — `page` seulement       | 10                                                                                                 | 1 page (~10 organiques)          | `results_per_query` (troncature des hits)                      | 1 crédit/page                 |
| **Bright Data** (Baidu)    | `num` **déprécié** — non envoyé    | ~10 (`mu` parsés)                                                                                  | 1 page                           | `results_per_query`                                            | 1 requête facturée            |
| **ReefAPI** (bing)         | `count`                            | 10                                                                                                 | **1–50**                         | `results_per_query`                                            | 1 crédit                      |
| **ReefAPI** (brave)        | _(aucun)_                          | 1 page                                                                                             | 1 page                           | —                                                              | 2 crédits                     |
| **Keenable**               | `max_results`                      | 10                                                                                                 | **50**                           | `results_per_query`, ramené à 50                               | gratuit (sans clé) ou crédits |
| **LangSearch**             | `count`                            | **15** (voie groupée) ; `results_per_query` (onglet) ; `LANGSEARCH_COUNT` l'emporte s'il est réglé | **50**                           | `langsearch_count` sinon les défauts ci-contre                 | gratuit                       |
| **AnySearch**              | `max_results`                      | 10                                                                                                 | **10**                           | `results_per_query` ramené à 10 (`0` suit `results_per_query`) | 1 000 recherches/jour         |
| **SerpApi** (hors routage) | `rn` (+ `pn`, `gpc`)               | 10                                                                                                 | **1–50**                         | ramené dans 1–50                                               | 1 crédit                      |

### 7.2 APIs gratuites

| API                | Paramètre de volume | Défaut demandé      | Plafond | Fraîcheur                         |
| ------------------ | ------------------- | ------------------- | ------- | --------------------------------- |
| `openalex`         | `per-page`          | `results_per_query` | **200** | `from_publication_date:`          |
| `crossref`         | `rows`              | `results_per_query` | **100** | `from-pub-date:`                  |
| `hal`              | `rows`              | `results_per_query` | **100** | `producedDateY_i`                 |
| `arxiv`            | `max_results`       | `results_per_query` | **100** | `sortBy=submittedDate`            |
| `semantic scholar` | `limit`             | `results_per_query` | **100** | `publicationDateOrYear`           |
| `dblp`             | `h`                 | `results_per_query` | **100** | **aucun**                         |
| `gdelt`            | `maxrecords`        | `results_per_query` | **250** | `timespan` (5 s min entre appels) |
| `hackernews`       | `hitsPerPage`       | `results_per_query` | **100** | `numericFilters`                  |
| `stackoverflow`    | `pagesize`          | `results_per_query` | **100** | **aucun**                         |
| `github`           | `per_page`          | `results_per_query` | **100** | `pushed:>=…`                      |

`results_per_query` vaut **24** (`fast`), **24** (`balanced`), **30**
(`extended`), borné 1–100 par les réglages ; la constante de la colonne
« plafond » tranche quand elle est plus basse.

<!-- prettier-ignore -->
## 8. Plafonds applicatifs : URL et passages retenus

Le nombre demandé n'est pas le nombre lu : la présélection, le scraping et la
fusion ont leurs propres plafonds, fixés par le **profil** (`config.PROFILES`).

| Réglage                                        | `fast` (`fast_search`) | `balanced` (`brained_search`) | `extended` (`deep_brained_search`) | Bornes                         |
| ---------------------------------------------- | ---------------------- | ----------------------------- | ---------------------------------- | ------------------------------ |
| `results_per_query` (par source, par ensemble) | 24                     | 24                            | 30                                 | 1–100                          |
| `max_urls` (pages lues, citables)              | 8                      | 8                             | 10                                 | 1–50                           |
| `reserve_urls` (réserve si une lecture échoue) | 4                      | 4                             | 6                                  | 0–20                           |
| `rag_top_k` (passages de l'index interne)      | 15                     | 15                            | 27                                 | 1–100                          |
| `max_passages` (envoyés à sum_LLM)             | 26                     | 40                            | 70                                 | 1–200                          |
| `max_passages_per_url`                         | 4                      | 6                             | 7                                  | 1–20                           |
| `max_tokens` (contexte de la synthèse)         | 42 000                 | 60 000                        | 120 000                            | 1 000–1 000 000                |
| `max_keyword_sets`                             | 3                      | 3                             | 5                                  | 1–10                           |
| variantes sel_LLM (`query_variants`)           | 0                      | 0                             | 3                                  | verrouillé à 0 hors `extended` |
| second tour ciblé                              | non                    | non                           | oui                                | verrouillé dans `extended`     |
| synthèse sum_LLM                               | non (extraits classés) | oui                           | oui                                | —                              |
| `deadline_s`                                   | 29                     | 75                            | 135                                | 5–600                          |
| quotas d'étape (`search`/`select`/`scrape`)    | 9,5 / 5,5 / 13 s       | parts 16 / 10 / 30 %          | parts 16 / 10 / 30 %               | —                              |

Plafonds globaux, réglés hors profil :

| Limite                                            | Valeur par défaut          | Variable                          |
| ------------------------------------------------- | -------------------------- | --------------------------------- |
| URL retenues par domaine                          | **2**                      | `MAX_URLS_PER_DOMAIN`             |
| Passages par URL                                  | **7** (profil : 4 / 6 / 7) | `MAX_PASSAGES_PER_URL`            |
| Passages par domaine                              | **10**                     | `MAX_PASSAGES_PER_DOMAIN`         |
| Langues de recherche par requête                  | **3**                      | — (`MAX_LANGUAGES`)               |
| Ensembles de mots-clés par requête                | **10**                     | — (`MAX_KEYWORD_SETS`)            |
| Mots-clés par ensemble                            | **8**                      | — (schéma `WebQuery`)             |
| Longueur d'un extrait conservé                    | **1 000 caractères**       | — (300 pour le repli Bright Data) |
| Caractères gardés par page lue (MCP `get_source`) | **8 000** (min 200)        | `max_chars_per_url`               |

Le réglage d'usage (`BRAINED_QUOTA_MODE`) ne change pas les limites : `light`
(défaut) ouvre le SERP à quota sur **tous** les ensembles, `frequent` sur le
premier et seulement s'il est très pertinent. La langue, elle, ne dépend que de
l'ensemble.

---

Régénérer les tableaux §2, §3, §4 et §5 après avoir touché `routing.py` ou
`categories.py` :

```bash
python scripts/gen_tableaux.py
```

Retour : [`routage-langues.md`](routage-langues.md) ·
[`limites-sources.md`](limites-sources.md) ·
[`fournisseurs-web.md`](fournisseurs-web.md) · [`mcp.md`](mcp.md)
