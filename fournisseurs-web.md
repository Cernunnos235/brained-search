# fournisseurs-web.md — les fournisseurs Web et le routage des créneaux

Complément de [`1.md`](1.md) §4.3 : à lire quand on touche à un fournisseur, à
une clé, à un quota ou au routage. Les numéros de section sont ceux de `1.md`.

**Routage actuel en un tableau** (§4.27) :

| Ensemble de mots-clés                                      | Créneau payant                     | Secours                           |
| ---------------------------------------------------------- | ---------------------------------- | --------------------------------- |
| 1er ensemble (langue de la requête)                        | **Decodo** `gl=US`, `locale=en`    | ReefAPI (relais sur panne)        |
| ensemble **chinois** d'une catégorie de `BAIDU_CATEGORIES` | **Bright Data** → Baidu            | aucun (pas d'autre index chinois) |
| 2ᵉ ensemble et suivants                                    | LangSearch (pas de quota)          | —                                 |
| SerpApi (moteur `baidu`)                                   | **aucun** : conservé, hors routage | —                                 |

SearXNG sert **tous** les ensembles. Le réglage d'usage (`BRAINED_QUOTA_MODE`,
`light` par défaut) et le rôle du cache sont décrits dans [`1.md`](1.md) §4.24.

Attention à l'ordre de lecture : §4.19 et §4.25 décrivent l'état d'**avant** la
§4.27 (Bright Data interrogeait Google, SerpApi servait le canal chinois). Elles
sont conservées pour le raisonnement et les mesures ; c'est la §4.27 qui décrit
le routage réel.

| §     | Sujet                                                                 |
| ----- | --------------------------------------------------------------------- |
| §4.19 | le SERP payant de Bright Data, premier ensemble                       |
| §4.22 | ReefAPI, second SERP payant du même créneau                           |
| §4.23 | un créneau payant muet : relais sur panne, dernier recours LangSearch |
| §4.25 | le canal chinois (Baidu) et son filtrage agressif                     |
| §4.27 | routage actuel : Bright Data sur Baidu, Decodo sur le SERP Google     |

Retour : [`1.md`](1.md) · [`mcp.md`](mcp.md) ·
[`diagnostics.md`](diagnostics.md) · [`publication.md`](publication.md)

---

## 4.19 Le SERP payant de Bright Data : premier ensemble de mots-clés

`providers/brightdata.py` ajoute un troisième fournisseur Web, à côté de
SearXNG et LangSearch — exactement ce que `6.md` §7 esquissait.

**Répartition des ensembles, sans doublon facturé.** `CategorySourceRegistry.dispatch`
place désormais le SERP sur le **premier** ensemble de mots-clés et LangSearch
sur le **deuxième et les suivants** (`categories.py`), au lieu d'interroger
LangSearch sur _tous_ les ensembles `general`/`news` : les deux API avec quotas gratuits
ne paient plus la même requête. LangSearch n'est **pas** un secours : il a son
propre ensemble. Conséquences assumées : une recherche à un seul ensemble
appelle le SERP (et pas LangSearch) ; sans clé ni zone Bright Data, le premier
ensemble reste sur SearXNG seul. Les **variantes** sel_LLM ne sont jamais
facturées : elles restent chez SearXNG et LangSearch (`_targets(index)` dans
`orchestrator._run_web`, `index == 0` pour la première requête). Depuis les
§4.22-4.23, deux nuances : ReefAPI peut prendre le créneau laissé par Bright
Data, et une **panne** du fournisseur du créneau est relayée sur l'API suivante
(§4.23) — LangSearch ne servant alors qu'en dernier recours, quand plus rien
n'a rendu d'URL.

**La requête est celle du SERP, pas un agrégat.** `build_url` met `q` en
**premier** paramètre (exigence de l'API : rien avant `q=`), puis :

| Contrat Brained Search                                  | Paramètre SERP                                                                      |
| ------------------------------------------------------- | ----------------------------------------------------------------------------------- | --- | --- | --- |
| `language` de l'ensemble                                | `hl` (`fr-CA` → `hl=fr`)                                                            |
| région de la langue ou `BRAINED_BRIGHTDATA_COUNTRY`     | `gl` (`fr-CA` → `gl=ca`)                                                            |
| `BRAINED_BRIGHTDATA_LOCATION`                           | `uule` (ville, « Paris,IDF,France »)                                                |
| `freshness` (`day/week/month/year`)                     | `tbs=qdr:d                                                                          | w   | m   | y`  |
| catégorie `news` (et images/videos/shopping si un jour) | `tbm=nws`                                                                           |
| `include_domains` / `exclude_domains`                   | `site:` / `-site:` ajoutés à `q`                                                    |
| `max_results`                                           | une seule page (~10 organiques) : `num` est déprécié et chaque page serait facturée |

Les autres moteurs ouverts dans la zone restent utilisables
(`BRAINED_BRIGHTDATA_ENGINE=bing|duckduckgo|yandex`) : Yandex prend `text=` et
`lr` (localisation, cf. `docs.brightdata.com/products/serp-api/query-parameters/yandex#localization`),
Bing et DuckDuckGo prennent `cc`/`setlang`. Le parsing retient les seuls
résultats `type = organic` (ni annonces ni panneaux), avec `position` /
`global_rank` conservés comme signal de classement, et déduplique par URL
normalisée.

**~~Le compteur décide, le fournisseur exécute~~ (retiré, §4.24).** Ce
paragraphe décrivait le rationnement par `web_utility()` / `ApiBudget` / le
rattrapage d'un refus à l'utilité 3 puis 2. Le compteur n'existe plus
(§4.17) : le fournisseur du créneau est appelé **dès qu'il est configuré**, un
cache hit n'émet aucun appel, et une **panne** est relayée sur l'API à quota
suivante du même créneau (l'appel échoué n'est décompté par personne).

**Branchement.** Plus aucun compteur à brancher (15ᵉ passe, §4.24) : ni le
pont ktem ni le serveur MCP autonome n'injectent quoi que ce soit, et il n'y a
plus de variable de budget à régler.
L'onglet « Unified search » gagne un bloc **Bright Data** (activer, clé API
masquée, zone, délai) : les champs vides gardent les valeurs de
l'environnement, et un avertissement dit quand la clé ou la zone manque.

Vérification exécutée : `libs/brained_search/tests/test_brightdata.py`
(**13 tests** après la 15ᵉ passe : transport HTTP simulé, cache, parsing et
routage ; les tests de compteur et d'utilité sont partis avec lui)
— `q` en premier puis `hl`/`gl`/`uule`/`tbs`/`tbm`, `text`+`lr` pour Yandex,
parsing organique sans annonce ni doublon, une place réservée par appel réel et
aucune sur un cache hit, place rendue sur échec, refus **avant** tout appel
HTTP, clé/zone manquantes nommées, règles d'utilité, puis le routage :
premier ensemble au SERP (utilité 1), deuxième à LangSearch (toujours, sans
être un secours), catégorie verticale facturée à l'utilité 3, refus rattrapé à
l'utilité 3 quand SearXNG est vide et **rapporté** quand SearXNG a répondu.
`test_web_categories.py` couvre les 17 catégories (ordre exact, libellés, et
`[searxng, brightdata]` puis `[searxng, langsearch]` pour **toutes**), et
`test_langsearch.py` vérifie que LangSearch reçoit bien le deuxième ensemble.

---

## 4.22 ReefAPI : un second SERP payant, sur le même créneau que Bright Data

Demande : « une recherche ReefAPI de la même façon que Bright Data ». ReefAPI
(https://reefapi.com/docs) expose **866 API** derrière une seule clé
(`x-api-key`) et une enveloppe unique
`{ok, data, meta, error}` ; les deux moteurs utiles ici sont
`POST /bing/v1/search` (**1 crédit**, `count` 1–50, `gl`/`hl`/`safe`/`freshness`
day/week/month) et `POST /brave/v1/search` (**2 crédits**, `country`,
`safesearch`, `freshness` jusqu'à `year`, pagination `page` mais **pas** de
`count`). Codes d'erreur stables : `AUTH_FAILED` 401, `QUOTA_EXCEEDED` 402,
`NOT_FOUND` 404, `RATE_LIMITED` 429, `TARGET_BLOCKED` 502,
`UPSTREAM_TIMEOUT` 504, `INVALID_PARAM` 400 — un appel échoué n'est pas
facturé.

Ce qui a été ajouté, calqué sur Bright Data :

- **`providers/reefapi.py`** — `ReefApiProvider` : `build_payload` n'envoie à
  chaque moteur que **ses** paramètres (l'API répond `INVALID_PARAM` à un nom
  inconnu), `_fetch` traduit l'enveloppe (`NOT_FOUND` → liste vide, pas une
  panne ; `RATE_LIMITED`/`TARGET_BLOCKED`/`UPSTREAM_TIMEOUT`/`INTERNAL` rejoués
  avec backoff, les autres levés avec `error.message`), `parse_hits` lit
  `data.results` (Bing) **et** `data.organic_results` (Brave), déduplique et
  écarte les URL sans hôte. Même compteur que Bright Data :
  `try_reserve(utility)` avant l'appel, `refund()` si l'appel échoue, cache TTL
  par corps de requête (négatif 300 s), `BudgetRefused` quand le mois est en
  avance.
- **Un seul créneau payant** (`orchestrator.paid_web_provider`) : le premier
  ensemble de mots-clés interroge **Bright Data s'il a clé et zone**, sinon
  **ReefAPI** s'il a une clé, sinon SearXNG seul — les deux API ne facturent
  donc jamais la même requête. `dispatch(group, index, paid=…)` reçoit le nom
  retenu (`categories.py`), la trace et les erreurs le nomment correctement
  (`[reefapi]`), et l'utilité tient compte du pays réglé du fournisseur retenu.
- **Configuration** : `BRAINED_REEFAPI_ENABLED` / `_API_KEY` / `_URL` /
  `_ENGINE` (bing par défaut ou brave) / `_TIMEOUT_S` / `_MAX_RETRIES` /
  `_COUNTRY` ; ~~`BRAINED_REEFAPI_MONTHLY_BUDGET`~~ et sa ligne `reefapi` dans
  `api_usage` ont disparu avec le compteur (15ᵉ passe, §4.24) — le quota est
  celui du compte (1 000 crédits sur l'offre gratuite, 1 par recherche Bing,
  2 par Brave). `.env` renomme `REEF_API=` en `BRAINED_REEFAPI_API_KEY=`
  (comme pour Bright Data, le nom brut n'était pas lu).
- **Surfaces** : onglet « ReefAPI search API (quota) » (case, clé,
  moteur, délai ; avertissement si la clé manque), `searxng_settings` gagne
  `reefapi` (état, moteur, `configured`) via `_paid_status`,
  et les 4 outils de recherche gagnent `reefapi_enabled` (le test qui vérifie
  que tout paramètre documenté est accepté les a d'ailleurs attrapés).

Mesures réelles (clé de `.env`) :

| Vérification                                                                                      | Résultat                                                                                                                                                              |
| ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ReefApiProvider.search` « postgres replication slots » (bing, `freshness=month`, `safesearch=1`) | **10 résultats en 4,1 s**, payload `{q, count=10, hl=en, freshness=month, safe=moderate}`                                                                             |
| Appel d'outil MCP `fast_search`, **un** ensemble                                                  | `providers ['searxng', 'reefapi']`, **7 URL / 22 passages**, compteur `('reefapi', '2026-12', 1)`                                                                     |
| Appel d'outil MCP, **deux** ensembles                                                             | `providers ['searxng', 'reefapi', 'langsearch']`, 7 URL / 17 passages                                                                                                 |
| `trace.providers`                                                                                 | ne liste plus que les fournisseurs **réellement** appelés (correction du défaut signalé en §4.21 : un ensemble ne montre plus `langsearch` s'il ne l'a pas interrogé) |

Suites relancées : **389 tests** `libs/brained_search/tests` (373 avant, +16
dans `test_reefapi.py` : contrat des deux moteurs, enveloppe, `NOT_FOUND`,
compteur, refus avant tout appel HTTP, priorité Bright Data → ReefAPI) et
**164 tests** `libs/ktem` collectés, **163 passés** (même échec antérieur
`test_optimizer_prompt_…` ; la fixture `_run_args` de
`ktem_tests/test_brained_search_plan.py` reçoit les quatre paramètres ReefAPI).
**Rien n'est actif tant que l'application n'est pas redémarrée** ; modifications
**non commitées**.

---

## 4.23 Un créneau payant muet : zone Bright Data refusée, ReefAPI jamais essayé

Symptôme rapporté : l'outil MCP « ne marche pas ». Le client collait une
recherche réelle (`search_id` `9605d929251c`, « durée de vie d'un corbeau ») :
**« No passages retained »**, 0 URL, `trace.providers = ['searxng', 'brightdata']`, étage web bouclé en **0,66 s** — un vide, sans
seconde chance.

Mesuré, en rejouant la même recherche hors de l'application
(`SEARXNG_URL=http://127.0.0.1:8888`, profil `fast_search`, un ensemble de
mots-clés, via une sonde jetable supprimée depuis) :

1. **Bright Data est « configuré » mais refuse tous les appels.** `.env` porte
   `BRAINED_BRIGHTDATA_ZONE=serp_api1`, une zone qui n'existe pas sur le compte
   (`GET /status` → `zone_not_found`, §4.21) : chaque appel rend **`HTTP 401: Customer not found` en 0,45 s**. Comme `paid_web_provider` juge la
   configuration sur la seule **présence** d'une clé et d'une zone, ce 401 ne
   change rien : Bright Data garde le créneau du premier ensemble.
2. **ReefAPI n'est donc jamais appelé**, alors que sa clé est valide et qu'il
   rend 10 résultats en ~4 s (§4.22). Une panne de la première API payante
   suffisait à perdre la seconde.
3. **LangSearch n'était pas un secours** (`lang_used = False` avec un seul
   ensemble servi par une API payante, §4.22) : il ne restait que SearXNG, dont
   le pool est cassé sur ce créneau — `brave` « too many requests »,
   `duckduckgo` et `gmx` CAPTCHA, `google` « access denied », `startpage`
   « parsing error ». Reproduction exacte du symptôme : **0 URL, 0 passage**,
   seul un `partial_error` nommant Bright Data.

Correctifs de cette passe (`orchestrator.py`) :

- **`paid_web_providers(opts)`** rend la **chaîne** des API payantes du créneau
  (`[('brightdata', …), ('reefapi', …)]`, filtrée par la configuration) ;
  `paid_web_provider` reste l'entrée `[0]`, donc le contrat public ne bouge pas.
- **Relais sur panne** (`_relay_paid_call`) : quand le fournisseur du créneau
  **échoue** (zone absente, clé révoquée, 5xx), la requête est rejouée à
  l'identique sur l'API suivante. Un appel échoué n'est facturé par aucune des
  deux API (Bright Data refuse avant traitement, ReefAPI rembourse) : le relais
  ne coûte donc rien. ~~Un **refus du compteur** n'est pas une panne et garde
  son rattrapage d'utilité (`serp_retry_utility`)~~ : le compteur et ce
  rattrapage ont été retirés à la 15ᵉ passe (§4.24).
- **Traçabilité** : `trace.providers` gagne l'API qui a **réellement** répondu,
  la ligne de requête nomme cette API (`paid=` corrigé, pas de « brightdata »
  menteur), et le `partial_error` dit la panne **et** son relais
  (`Bright Data HTTP 401: Customer not found ; relais reefapi`).
- **LangSearch en dernier recours** (`_langsearch_last_resort`), dans les deux
  voies web : quand **aucun** fournisseur n'a rendu d'URL (SearXNG muet _et_
  API payantes en panne), LangSearch répond pour le premier ensemble, et la
  trace note `web last resort: … [langsearch]`. Il garde son rôle normal
  (son propre ensemble de mots-clés) : ce n'est pas un secours d'une API
  payante qui aurait répondu.

Mesures après correctif (mêmes conditions, appels réels) :

| Vérification                                              | Résultat                                                                                                                                                                                                     |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Recherche « corbeau durée de vie captivité », un ensemble | **7 URL / 25 passages en 13,4 s** (au lieu de 0/0), `providers ['searxng', 'brightdata', 'reefapi']`, erreur nommée `… 401: Customer not found ; relais reefapi`                                             |
| Deuxième passe du même jour                               | Bright Data coupé par le quota de l'étape (10,5 s) : le relais n'a pas eu le temps d'aboutir, mais le **dernier recours LangSearch** a rendu 7 URL / 11 passages — plus de vide muet dans aucun des deux cas |
| `trace.providers` / ligne de requête                      | nomment l'API qui a répondu (`… searxng engines=brave; reefapi]`)                                                                                                                                            |

Suites relancées : **395 tests** `libs/brained_search/tests` (389 avant, +6
dans `test_reefapi.py` : relais sur panne, panne sans relais, LangSearch en
dernier recours, dernier recours **non** déclenché quand SearXNG répond, API
saine jamais relayée, relais de la voie sans groupes) et **164 tests** `libs/ktem`
collectés, **163 passés** (même échec antérieur `test_optimizer_prompt_…`).
**Rien n'est actif tant que l'application n'est pas redémarrée** (instance en
cours : PID 31175, lancée à 02:04). La zone
Bright Data de `.env` reste invalide : le relais la rend inoffensive, mais
chaque recherche paie un crédit ReefAPI et perd le temps du 401 — commenter
`BRAINED_BRIGHTDATA_ZONE` rend ReefAPI fournisseur du créneau dès le premier
appel.

**Sauvegarde locale (2026-12-02)** : commit **`d232fa4`** sur `master`
(2 fichiers, +382 / −33 : `orchestrator.py` et `test_reefapi.py`), puis
**`d664d9e`** pour ce `4.md`. **Publication GitHub : préparée, push refusé.**
La branche locale `publication-github` a été reconstruite sur l'arbre de
`master` **moins `docs/images/` (24 images) et moins `AGENTS.md`** (jeton en
clair, §8.7) — **468 fichiers**, vérifiés sans occurrence de jeton — et elle
**avance rapidement** sur le commit publié `12d3aae` (pas de `--force`
nécessaire). Le push `git push github publication-github:main` a été **rejeté
par GitHub** : `remote: Invalid username or token. Password authentication is not supported for Git operations` → le jeton d'`AGENTS.md` est **révoqué ou
expiré** (ce que §8.7 recommandait), aucun autre identifiant n'existe sur la
machine (`credential.helper` vide, pas de `~/.git-credentials`, pas de clé SSH,
pas de `gh`). **Rien n'a donc été publié : `main` reste à `12d3aae`.** Il faut
un jeton neuf (fine-grained, `Contents: read/write` sur ce dépôt) ou
`gh auth login` pour terminer la publication. Restent **hors** de toute
sauvegarde les six répertoires `<MagicMock name='create' …>/` de la racine
(déchets de test), `github-token/` et `pannes.md` (non suivis, §8.7).

---

## 4.25 Le canal chinois : Baidu par SerpApi, pour un seul ensemble de mots-clés

**Remplacé sur un point : le titulaire du canal.** Le canal, les catégories, le
filtrage et l'ensemble chinois décrits ici sont toujours en place, mais **c'est
Bright Data qui interroge Baidu** depuis la 17ᵉ passe ; SerpApi est conservé
**hors routage** (§4.27). Ce qui suit reste vrai du comportement (un seul appel
payant par ensemble, filtrage agressif, repli sel_LLM), et faux du fournisseur.

**Demande.** « Lorsqu'on recherche dans les catégories IT, Academic, AI,
Astronomy, Chemistry, Coding, Physics, Mathematics, Science, une recherche sur
Baidu doit se faire ; il faut dire à chaque outil exposé au MCP de formuler un
ensemble de mots-clés en chinois en plus des autres ; il faut filtrer les
résultats pour éliminer la pollution, être agressif : 开发者搜索
(kaifa.baidu.com), -csdn, site:zhihu.com, site:juejin.cn, uBlacklist. »

**Pourquoi SerpApi et non Scrappa.** La piste initiale (Scrappa,
`/api/baidu/search`) a été écartée après lecture de la documentation : Scrappa
n'expose **pas** de recherche web Baidu. Son endpoint « search » rend la
verticale **actualités** mobile (`pd=realtime`), et son endpoint « developer
search » rend **kaifa.baidu.com** — c'est-à-dire exactement la pollution que la
demande veut éliminer. SerpApi (https://serpapi.com/baidu-search-api) expose le
moteur `baidu` complet : `organic_results[]` avec `title`, `link`, `snippet`,
`ct` (chinois simplifié), `rn`, `pn` et `gpc` (fenêtre de dates).

**Ce qui est ajouté.**

| Couche                    | Ajout                                                                                                                                                                                                                                                                                                         |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `providers/serpapi.py`    | `SerpApiBaiduProvider` : `GET https://serpapi.com/search` (`engine=baidu`, clé en paramètre — jamais journalisée, tout message d'erreur en est expurgé), `ct=2`, `rn` plafonné à 50, `pn` sur la première page (chaque page est facturée), `gpc` pour la fraîcheur, cache TTL par paramètres (négatif 300 s)  |
| `providers/blocklist.py`  | `DomainBlocklist` : **une** liste, **deux** filtres — `query_suffix()` pour les opérateurs `-site:` de la requête, `blocks()` pour le rejet après parsing ; lecture d'un fichier **uBlacklist** (`site:`, `*.`, `*://*.domaine/*`, commentaires, chemins ignorés) ; `is_redirect()` pour `www.baidu.com/link` |
| `categories.py`           | `BAIDU_CATEGORIES` (les neuf catégories), `has_cjk`, `is_chinese_language`, `is_chinese_group` (langue **ou** idéogrammes : un appelant qui écrit une requête chinoise sans changer `language` est rattrapé), `is_baidu_group` (catégorie **et** ensemble chinois)                                            |
| `orchestrator.py`         | `serpapi_provider()`, `SERPAPI_PROVIDER`, `_baidu()` (aucun relais : relayer vers Bright Data consommerait un autre compte pour un index qui n'indexe pas le chinois), `_with_chinese_group()` (§ ci-dessous)                                                                                                 |
| `llm2.py`                 | `chinese_keywords()` : mots-clés chinois à partir du brief, rejet de toute réponse sans idéogramme (une requête latine coûterait un crédit pour du hors sujet)                                                                                                                                                |
| `config.py` / `models.py` | `SERPAPI_ENABLED`, `SERPAPI_API_KEY` (lue aussi sans préfixe), `_URL`, `_ENGINE`, `_CT`, `_TIMEOUT_S` (15 s), `_MAX_RETRIES`, `BAIDU_BLOCK_DOMAINS`, `UBLACKLIST_FILES` ; options `serpapi_enabled` / `_api_key` / `_engine` / `_timeout_s`                                                                   |
| `mcp_server.py`           | consigne « ADD ONE GROUP IN CHINESE » dans les **trois** outils de recherche (et l'outil de lecture `searxng_settings` : `serpapi` + `category_hint`), paramètre `serpapi_enabled`, `ADVANCED_PARAMETER_DOCS`                                                                                                 |

**Le routage : un seul quota par ensemble.** SerpApi ne partage pas le créneau
de Bright Data/ReefAPI, il a le sien — mais un ensemble ne consomme jamais deux
quotas :

| Ensemble                                                              | Fournisseurs                                                                                                            |
| --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| ensemble **chinois** d'une des neuf catégories (le premier seulement) | SearXNG (langue `zh`) + **SerpApi/Baidu** + LangSearch si l'ensemble n'est pas le premier                               |
| ensemble **latin** de ces mêmes catégories                            | comme avant : SearXNG, puis Bright Data/ReefAPI sur le premier ensemble (ou tous, en usage `light`), LangSearch ensuite |
| ensemble **chinois** d'une autre catégorie (`news`, `economy`…)       | comme avant : **aucun crédit Baidu**                                                                                    |
| un seul appel Baidu par recherche                                     | deux ensembles chinois n'en paient qu'un (le premier)                                                                   |

Dans le chemin sans groupes (l'onglet, qui envoie `keyword_sets`), il n'y a pas
de catégorie applicative : le seul signal est la **langue demandée** (`zh` dans
`options.lang`), et Baidu est alors sollicité une fois, sur la première requête.

**L'ensemble chinois : consigne d'abord, sel_LLM ensuite.** Les quatre outils MCP
demandent à l'appelant d'ajouter le groupe (`language: "zh-Hans"`, catégorie du
groupe technique). `_with_chinese_group()` est le **repli** : si une catégorie de
`BAIDU_CATEGORIES` est demandée sans aucun ensemble chinois, sel_LLM écrit une
requête chinoise courte (2 à 3 requêtes, rejet de toute réponse sans idéogramme)
qui devient un ensemble supplémentaire — donc servie par Baidu. Deux limites
assumées :

- **jamais pour `fast_search`** : 29 s de deadline, quotas d'étape de 10,5 /
  7,5 / 10 s et aucune synthèse ; un appel sel_LLM de plus le ralentirait pour un
  ensemble qu'il n'aurait pas le temps d'exploiter. La consigne reste dans sa
  description : le groupe doit être dans l'appel ;
- **un seul ensemble ajouté** : le premier suffit à ouvrir l'index chinois, et
  chaque ensemble servi par Baidu est facturé.

**Le filtrage, agressif et à deux étages.** Une seule liste
(`BRAINED_BAIDU_BLOCK_DOMAINS`, étendue par `BRAINED_UBLACKLIST_FILES`) alimente
les opérateurs `-site:` de la requête **et** le rejet après parsing — un moteur
ne respecte pas toujours ses propres opérateurs, 开发者搜索 réapparaît sinon à
chaque appel. Liste de départ, mesurée sur des requêtes techniques réelles :

| Domaine                                                  | Pourquoi                                                                                       |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `kaifa.baidu.com`                                        | 开发者搜索 : agrégateur, rend une page de résultats au lieu du document                        |
| `csdn.net`                                               | ferme de contenu qui recopie la documentation officielle                                       |
| `zhihu.com`                                              | réponses recopiées, souvent sans source                                                        |
| `juejin.cn`                                              | billets recyclés, très bien référencés sur Baidu                                               |
| `baijiahao.baidu.com`, `mbd.baidu.com`, `word.baidu.com` | les propres fermes de Baidu (百家号, fil mobile, « notes ») : première source de bruit mesurée |
| `book118.com`                                            | banque de PDF/DOCX payants, remonte sur toutes les requêtes                                    |
| `51cto.com`                                              | même ferme de recopie que CSDN (mesuré : billet SEO recopié d'un outil de traduction)          |

Plus les **redirections** `www.baidu.com/link?url=…` (page cible inconnue avant
le rebond) et les URL sans hôte. Une liste vide désactive le filtrage ; un motif
impossible à lire (masquage `##`, expression régulière) est signalé une fois et
ignoré.

**Mesures réelles (clé `SERPAPI_API_KEY` de `.env`).**

| Vérification                                                             | Résultat                                                                                                                                                                                                             |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SerpApiBaiduProvider.search("量子计算 退相干")`, liste noire par défaut | 10 hits en **2,1 s** ; après extension de la liste : **6 hits en 5,1 s** (百家号, `word.baidu.com`, `book118` écartés)                                                                                               |
| idem sur « 机器学习 入门 教程 »                                          | **5 hits en 8,4 s**, 11 résultats écartés (CSDN, 51CTO, 百家号, `book118`, GitHub de spam)                                                                                                                           |
| latence                                                                  | 2 à 9,5 s selon la requête (SerpApi interroge Baidu en direct) ; un dépassement de 12 s a été observé, d'où `SERPAPI_TIMEOUT_S=15`                                                                                   |
| `brained_search` (catégorie `physics`, **un seul** groupe anglais)       | **41,2 s**, `providers ['searxng', 'serpapi', 'langsearch']`, sel_LLM a écrit trois requêtes chinoises (`超导量子比特 退相干机制`…), **11 résultats pollués écartés**, 6 passages, synthèse produite                 |
| `fast_search` (groupes `en` + `zh-Hans`, catégorie `coding`)             | **13,7 s**, `providers ['searxng', 'serpapi']`, sources chinoises retenues (`osgeo.cn`, `segmentfault`, `cnblogs`), aucun `partial_error` côté SerpApi                                                               |
| `fast_search` rejoué (autre requête)                                     | **14,3 s**, `['searxng', 'serpapi']`, ligne de trace du groupe chinois finissant par `; langsearch; serpapi` — le canal est nommé, et les pages retenues sont chinoises (`cloud.tencent.com`, `cnblogs`, `jb51.net`) |

**Ce qui n'est pas fait, et pourquoi.**

- **Pas de bloc « SerpApi » dans l'onglet « Unified search »** (contrairement à
  LangSearch, Bright Data et ReefAPI) : la clé, le moteur et la liste noire se
  règlent par l'environnement. C'est le seul endroit où les quatre surfaces ne
  sont pas symétriques ; la demande ne portait pas sur l'interface.
- **Pas de nouvelle catégorie applicative** : les neuf catégories existantes
  suffisent, `is_baidu_group` les reconnaît par leur identifiant.
- **Rien n'est actif tant que l'application n'est pas redémarrée** : l'instance
  en cours (Gradio 7861, MCP 8765) tourne le code d'avant cette passe. Les
  modifications ne sont **pas commitées**.

Deux garde-fous ajoutés après la première mesure :

- **une variante sel_LLM ne paie jamais le canal chinois** : une variante arrive
  avec `group_index` 0, elle aurait donc multiplié les crédits Baidu par le
  nombre de variantes (jusqu'à 4 appels en profil `deep`) — `_one(..., variant=True)`
  l'écarte du canal ;
- **la ligne de trace nomme le fournisseur qui a répondu** : elle annonçait
  `langsearch` (et `brightdata`, quand le créneau était fermé) pour un ensemble
  servi par Baidu. `CategorySourceRegistry.trace(extra=...)` reçoit désormais
  `serpapi`, et `paid=""` pour cet ensemble.

Vérification exécutée : `libs/brained_search/tests/test_serpapi.py`
(**29 tests**) — contrat de la requête (`ct`, `rn` plafonné, `pn`, `gpc` de
7 jours, `site:`/`-site:`), parsing (liste noire, redirection Baidu, doublon,
`dropped` compté), liste noire (formats uBlacklist, fichier qui étend les
défauts, suffixe non bloqué, opérateur non dupliqué), appels (cache hit sans
second HTTP, clé absente du message d'erreur, 500 rejoué puis nommé, délai
nommé, clé manquante), routage (l'ensemble chinois va à Baidu et le latin au
SERP, catégorie hors liste = zéro crédit, Baidu non configuré = zéro crédit,
panne nommée sans relais, deux ensembles chinois = un seul appel, variante
sel_LLM jamais facturée, ligne de trace nommant `serpapi`, chemin `keyword_sets` en
`zh` = un appel, en `en` = aucun) et repli sel_LLM (groupe ajouté avec `zh-Hans`,
`fast_search` jamais ralenti, réponse latine écartée, groupe déjà présent = aucun
appel sel_LLM, catégorie non concernée = aucun appel sel_LLM).

**Sauvegarde locale (2026-12-03)** : commit **`b983bd6`** sur `master`
(**24 fichiers**, +3017 / −1627). Il emporte **deux** passes : la 15ᵉ
(suppression du compteur d'API, restée non commitée) et la 16ᵉ (le canal
chinois), puis un commit séparé pour ce `4.md`. Les six répertoires
`<MagicMock name='create' …>/` de la racine (déchets de test), `github-token/`
et `pannes.md` restent **hors** du commit, comme aux passes précédentes.
**Aucun push** : la publication GitHub reste bloquée par le jeton révoqué
(§8.7), et la branche `publication-github` n'a pas été retouchée.

---

## 4.27 Routage actuel : Bright Data sur Baidu, Decodo sur le SERP Google

**Demande.** « Bright Data pour chercher sur Baidu à la place de SerpApi mais
conserve SerpApi car il servira pour autre chose. Et à la place de Bright Data
tu peux mettre Decodo pour chercher sur Google américain en anglais. »

Le routage ne change donc pas de **forme** — un ensemble de mots-clés, un appel
payant, un seul fournisseur par créneau — seulement de **titulaires** :

| Ensemble de mots-clés                                      | Créneau payant                     | Secours                           |
| ---------------------------------------------------------- | ---------------------------------- | --------------------------------- |
| 1er ensemble (langue de la requête)                        | **Decodo** `gl=US`, `locale=en`    | ReefAPI (relais sur panne)        |
| ensemble **chinois** d'une catégorie de `BAIDU_CATEGORIES` | **Bright Data** → Baidu            | aucun (pas d'autre index chinois) |
| 2ᵉ ensemble et suivants                                    | LangSearch (pas de quota)          | —                                 |
| SerpApi (moteur `baidu`)                                   | **aucun** : conservé, hors routage | —                                 |

**Ce qui change, par couche.**

| Fichier                                         | Changement                                                                                                                                                                                                                                                                                                                                                                                                       |
| ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `providers/brightdata.py`                       | **réécrit** : `POST /request` avec `{"zone", "url": baidu_url(query), "format": "raw"}` ; parseur maison du HTML Baidu (`div.result` / `div.c-container`, `h3` = titre, attribut **`mu`** = URL réelle, extrait `*abstract*` sinon texte du bloc) ; tout le code Google/Bing/Yandex (`hl`, `gl`, `uule`, `tbs`, `tbm`, `parsed_light`) est supprimé, pas laissé en place                                         |
| `providers/decodo.py`                           | **nouveau** : `POST https://data.decodo.com/v1/search`, `Authorization: Bearer`, corps `{query, gl, locale, page}` ; `original_link` prioritaire sur `link`, rebonds `google.com/goto`/`/url` rejetés ; `status: faulted` → `RuntimeError` ; cache TTL                                                                                                                                                           |
| `providers/base.py`                             | `primary_language()` et `country_of()` (ex-`brightdata`) déménagent ici : ReefAPI et Decodo en dépendent                                                                                                                                                                                                                                                                                                         |
| `config.py`                                     | `decodo_enabled` / `_api_key` (`DECODO_API_KEY` **ou** `DECODO`) / `_url` / `_gl` / `_locale` / `_uule` / `_timeout_s` / `_max_retries` ; `brightdata_engine` / `_country` / `_location` / `_data_format` **supprimés** ; `brightdata_timeout_s` 8 → **20 s** ; `serpapi_enabled` par défaut **False** ; `DECODO` et `DECODO_API_KEY` dans `_SHARED_ENV_NAMES`                                                   |
| `categories.py`                                 | `BAIDU_CATEGORIES`, `has_cjk`, `is_chinese_language`, `is_chinese_group`, `is_baidu_group` ; `dispatch()` et `trace()` rendent `paid="decodo"` par défaut                                                                                                                                                                                                                                                        |
| `orchestrator.py`                               | `PAID_PROVIDER_NAMES = ("decodo", "reefapi")`, `BAIDU_PROVIDER = "brightdata"` (ex-`SERPAPI_PROVIDER`), `decodo_provider()` (nouveau), `brightdata_provider()` = canal Baidu (liste noire, zone), chaîne du créneau `[decodo, reefapi]` ; `serpapi_provider()` subsiste mais **n'est plus appelé** ; `located` vient de `decodo_uule`                                                                            |
| `mcp_server.py`                                 | `decodo_enabled` dans les trois outils de recherche et dans `_request_options` ; `_decodo_status` (nouveau), `_brightdata_status` (canal chinois), `_serpapi_status` (« hors routage ») ; `searxng_settings` expose `decodo`, `reefapi`, `brightdata`, `serpapi` ; docstrings « ADD ONE GROUP IN CHINESE » réécrites en « the Bright Data SERP API answers it from Baidu »                                       |
| `pages/brained_search.py` (onglet)              | **accordéon « Decodo search API (quota) »** ajouté (activation, clé masquée, délai) et câblé jusqu'à `SearchOptions` ; l'accordéon Bright Data devient « Bright Data SERP API (quota) — Baidu » (canal chinois, ce que le filtre écarte, ~850 Ko) ; ReefAPI est présenté comme le **relais** de Decodo ; les avertissements de clé manquante suivent (Decodo → premier ensemble, Bright Data → ensemble chinois) |
| `config.py` (`DEFAULT_BLOCKED_DOMAINS`)         | `recommend_list.baidu.com` et `top.baidu.com` ajoutés : mesurés en tête de SERP réel, ce sont les créneaux de recommandation et de tendances de Baidu, jamais une source                                                                                                                                                                                                                                         |
| `tests/`                                        | `test_brightdata.py` **réécrit** (27 tests : payload Baidu, `mu`, pollution dont les deux créneaux internes, erreurs, cache, routage), `test_decodo.py` **nouveau** (11 tests), `test_serpapi.py` réduit au fournisseur + `SerpApiIsNotWiredTests` (17), `test_reefapi.py` / `test_quota_mode.py` / `test_web_categories.py` basculés de `brightdata` à `decodo`                                                 |
| `.env.example`, `libs/brained_search/README.md` | sections Bright Data/Decodo/SerpApi réécrites, `BRAINED_BRIGHTDATA_ENGINE`/`_COUNTRY`/`_LOCATION`/`_DATA_FORMAT` retirés, `DECODO`/`DECODO_API_KEY` documentés, `BRAINED_SERPAPI_ENABLED=false`                                                                                                                                                                                                                  |

**Pourquoi un parseur maison plutôt que du JSON.** La zone SERP de Bright Data
rend du HTML pour Baidu et n'expose pas de JSON parsé pour ce moteur. Le contrat
est stable et documenté par Bright Data : l'URL réelle d'un résultat est dans
l'attribut **`mu`**, le `href` étant une redirection `www.baidu.com/link?url=…`.
Le parseur retient 12 blocs `mu` sur une page réelle et écarte les blocs sans
`mu` (publicités, « 相关搜索 »).

**Deux corrections mesurées, pas décoratives.**

1. **Le délai.** Une page Baidu pèse ~850 Ko : 4 à 5 s en régime normal. Le
   premier e2e de cette passe a rendu
   `Bright Data : pas de réponse en 8 s (ReadTimeout)` — l'ancien délai de 8 s
   venait du SERP JSON de Bright Data, où il était généreux. Passé à 20 s, le
   même e2e ne rend plus aucune erreur partielle.
2. **Deux créneaux internes de Baidu.** Sur la requête réelle `RAG 检索增强生成`,
   les deux premiers résultats étaient `28616.recommend_list.baidu.com` et
   `top.baidu.com/board` : des panneaux de recommandation et de tendances, pas
   des documents. Ils rejoignent la liste noire (le site est rejeté après
   parsing _et_ exclu par `-site:` dans la requête).

**Mesures réelles (clés de `.env`, 2026-12-04).**

| Vérification                                                                  | Résultat                                                                                                                                                                         |
| ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Bright Data seul, `RAG 检索增强生成`                                          | 12 blocs `mu`, **10 résultats retenus**, 1 écarté, 909 230 octets, ~5 s                                                                                                          |
| Bright Data seul, `向量数据库 评测` / `quantum error correction 纠错`         | 4 résultats / 8 écartés en 4,4 s ; 7 résultats / 5 écartés en 3,9 s                                                                                                              |
| Decodo seul, `vector database benchmark 2025`                                 | **7 résultats**, `gl=US`, `locale=en`, `original_link` utilisé (aucun rebond `google.com/goto`)                                                                                  |
| e2e `brained_search` (1 ensemble `en` + 1 ensemble `zh-Hans`, catégorie `it`) | `providers ['searxng', 'decodo', 'brightdata']`, **8 passages** (aws/ibm/nvidia/wikipedia + `baike.baidu.com` et `learn.microsoft.com/zh-cn`), **aucune erreur partielle**       |
| `searxng_settings` (MCP, appel réel)                                          | `decodo` configuré (`gl=US`, `locale=en`, relais `reefapi`), `brightdata` configuré (`zone serp_api1`, moteur `baidu`, 9 catégories), `serpapi` `enabled=false` « hors routage » |

**Décisions assumées.**

- **Decodo figé en `US`/`en`** : c'est le SERP américain en anglais demandé. Une
  recherche localisée passe par `uule`, jamais par `geo` — Decodo substitue
  `geo` à `gl` quand les deux sont envoyés, donc `gl` reste seul.
- **ReefAPI reste relais** du créneau Decodo : une panne du fournisseur du
  créneau ne doit pas rendre l'ensemble muet (§4.23). Le relais ne s'arme
  qu'après l'échec de Decodo, donc jamais deux quotas sur la même requête.
- **SerpApi conservé, désactivé, hors routage** : ni relais, ni repli, ni
  branchement « dernier recours ». `serpapi_enabled` reste accepté pour qu'un
  appelant existant ne casse pas, mais l'activer ne change rien.
- **Pas de repli chinois** : si Bright Data échoue, l'ensemble chinois rend zéro
  résultat et l'erreur est nommée ; il n'existe pas d'autre index chinois dans
  l'application, et relayer vers un SERP occidental coûterait un crédit pour du
  hors sujet.

**Limites de la vérification.** SearXNG ne tourne pas sur cette machine
(`localhost:8080` → `000`), donc les deux e2e ci-dessus l'ont remplacé par un
fournisseur muet et ont simulé le scraping : le routage, les appels payants
réels et la sélection des URL sont vérifiés, **pas** le scraping des pages
chinoises. L'onglet, lui, a été construit pour de vrai (`gr.Blocks()` →
`on_building_ui()`), avec ses trois contrôles Decodo ; l'enregistrement des
événements n'a pas pu l'être (il lui faut l'application complète), donc
l'alignement liste d'entrées / signature du handler est vérifié par
`test_brained_search_plan.py`, dont le jeu d'arguments a été complété.
`libs/ktem` conserve son échec antérieur
(`test_optimizer_prompt_comes_from_the_repository`, sans rapport avec cette
passe).

**Suites.** **432 tests** `libs/brained_search` (419 avant : +11 `test_decodo.py`,
`test_brightdata.py` réécrit à 27, `test_serpapi.py` réduit à 17),
**151/152** `libs/ktem`.

---

## 4.40 Le plan de la catégorie `general` : un fournisseur par ensemble

**Demande.** « Pour `little_LLM` et avec les 3 outils (fast_search,
brained_search, deep_brained_search) dans la catégorie `general` : le 1er
ensemble cherche sur Brave **et** DuckDuckGo avec SearXNG (15 URL) et sur
Decodo (Google, 15 URL) ; le deuxième sur AnySearch (12) ; le troisième de
`deep` sur Keenable (17) et AnySearch (17) ; le dernier (3ᵉ pour fast et
balanced, 4ᵉ pour deep) c'est Baidu si c'est en chinois, sinon LangSearch
(10). Pour `medium`, multiplie les plafonds par 1,5 environ. »

**La table, une ligne par ensemble** (`categories.GENERAL_SLOTS`). Chaque
ensemble n'interroge **que** ses fournisseurs : le plan remplace, pour cette
catégorie, le partage des créneaux à quota de `dispatch`.

| Ensemble | Fournisseurs (little)                                                             | `medium` (× 1,5) |
| -------- | --------------------------------------------------------------------------------- | ---------------- |
| 1        | SearXNG (`brave` + `duckduckgo`, 1 requête) 15, SERP à quota (Decodo → Google) 15 | 23 et 23         |
| 2        | AnySearch 12                                                                      | 18               |
| 3 (deep) | Keenable 17, AnySearch 17                                                         | 26 et 26         |
| dernier  | **Baidu** 12 si l'ensemble est chinois, sinon **LangSearch** 10                   | 18 / 15          |

**Les règles, sans heuristique.**

- le dernier ensemble reçoit sa source **par sa position**, pas par sa
  catégorie : c'est ce que les descriptions d'outils demandent au modèle
  (groupe chinois **en dernier**) ;
- un fournisseur **non configuré** (pas de clé, interrupteur fermé) disparaît
  de son ensemble, qui garde les autres ;
- `paid_web=false` et `quota_mode=frequent` retirent les appels **facturés**
  (SERP à quota, Baidu) : le dernier ensemble chinois repasse à LangSearch, les
  autres restent sur AnySearch, Keenable (voie publique) et l'instance ;
- une **variante** de requête n'ouvre jamais Baidu (§4.25) ;
- s'il ne reste rien, **SearXNG** reprend ses moteurs généraux : un ensemble
  muet n'apprend rien ;
- la panne du SERP reste relayée (ReefAPI, §4.23) ; la ligne de trace nomme le
  relais et le plafond de chaque appel (`searxng(15) engines=brave,duckduckgo; decodo(15)`).

**Deux limites assumées.**

- **AnySearch plafonne à 10 résultats par appel** (au-delà : `400`). Ses
  plafonds 12 / 17 / 18 / 26 sont donc ramenés à 10 par l'API : pour cette
  source, `medium` n'ajoute rien. Augmenter le nombre d'URL demandées
  demanderait plusieurs appels, donc plusieurs crédits de la même capacité —
  non retenu.
- **`deep_brained_search` passe à 4 ensembles** (au lieu de 5) : le plan a
  quatre positions, et `config.PROFILES["extended"]["max_keyword_sets"]` comme
  le schéma MCP suivent.

Les autres catégories gardent le routage par liste de sources
(`CategorySourceRegistry.dispatch`) : un moteur SearXNG par ensemble, SERP sur
le premier, LangSearch sur les suivants.
