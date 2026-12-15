# brained_search — recherche unifiée RAG + Web

Moteur de recherche qui croise les documents internes indexés par Kotaemon
(RAG hybride BM25 + vectoriel) et le Web (SearXNG), puis produit une synthèse
**sourcée** : chaque affirmation est rattachée à des passages, les citations
sont vérifiées dans la source, et ce qui n'est pas établi est déclaré manquant.

```
brief + mots-clés ──┬─► RAG (1 requête / ensemble de mots-clés) ────────────┐
                    └─► SearXNG ∥ Decodo (1er ensemble, Google US/anglais)  │
                        ∥ LangSearch (2e ensemble et suivants)              │
                        ∥ Bright Data ∥ Baidu (ensemble chinois) ───────────┤
                                                                             ▼
                          union des résultats → présélection sel_LLM (un seul appel)
                          → fusion RRF → reranking (optionnel) → plafonds
                          (passages, tokens, par URL, par domaine) → sum_LLM
                          (JSON structuré)
                                                                             ▼
                     vérification des citations → SearchResult (claims, passages,
                     contradictions, missing, erreurs partielles, trace)
```

Les fournisseurs **payants** se partagent les ensembles de mots-clés pour ne
jamais facturer deux fois la même requête : le premier part à l'API SERP de
Decodo (Google américain en anglais), le deuxième et les suivants à LangSearch
(qui n'est donc **pas** un secours), et l'ensemble **chinois** d'une catégorie
technique ou scientifique à Bright Data, qui interroge Baidu. SearXNG est
interrogé pour tous. Sans `LANGSEARCH_API_KEY`, les ensembles suivants restent
sur SearXNG ; sans clé Decodo, le créneau retombe sur ReefAPI ; sans clé ni zone
Bright Data, l'ensemble chinois n'est pas payé. Un fournisseur en échec
n'annule pas les résultats des autres.

## Deux principes de configuration

1. **Le profil fournit les valeurs par défaut, et fixe ce que l'outil MCP
   équivalent n'expose pas.** `SearchOptions` porte les limites ; une valeur
   explicite (curseur de l'interface, appel MCP) l'emporte _toujours_, y compris
   pour **augmenter** une limite au-delà du profil (`max_urls` accepte 1 à 50).
   Un champ laissé à `None` prend la valeur du profil. Les options listées dans
   `PROFILES[...]["locks"]` sont en revanche verrouillées par l'interface (le
   contrôle est désactivé) ; le moteur ne les impose pas, pour laisser la main
   aux paramètres exposés par le MCP.
2. **Un seul endroit pour les réglages d'exécution** : `BrainedSearchConfig`,
   alimenté par l'environnement. La GUI, le serveur MCP hébergé par l'app et le
   serveur MCP autonome lisent donc les mêmes valeurs.

### Profils (`config.PROFILES`)

Chaque profil porte le nom et les valeurs de l'outil de recherche correspondant
(`PROFILE_TOOLS`) ; l'onglet « Unified search » les utilise sous ce nom
(`SearchRequest.profile = "fast_search"` ou `"fast"`), et les agents du chat les
atteignent par les outils MCP correspondants (`fast_search`,
`brained_search`, `deep_brained_search`).

| Profil (outil)        | URL max | passages | tokens | délai | variantes  | second tour | synthèse sum_LLM | mots-clés |
| --------------------- | ------- | -------- | ------ | ----- | ---------- | ----------- | ---------------- | --------- |
| `fast_search`         | 4       | 28       | 45 k   | 27 s  | figées à 0 | non         | non (extraits)   | 2         |
| `brained_search`      | 8       | 40       | 60 k   | 75 s  | figées à 0 | libre       | oui              | 3         |
| `deep_brained_search` | 15      | 80       | 120 k  | 135 s | 3          | forcé       | oui              | 5         |

Un profil sans synthèse (`synthesize: False`, c'est-à-dire `fast_search`) fait
basculer `research()` sur `research_raw()` : sum_LLM n'est jamais appelé.

`fast_search` plafonne en plus **chaque étape** (`PROFILES["fast"]["stage_caps"]` :
recherche Web 8,5 s, présélection sel_LLM 6 s, scraping 12,5 s). Sans ces quotas, une
seule étape lente (instance SearXNG à ses 25 s de délai avec deux reprises, une
page qui ne répond pas) consommait la deadline entière : les étapes suivantes ne
recevaient plus rien et l'appel rendait **zéro** passage à l'échéance, juste
quand un client à 30 s de timeout coupe. Les trois quotas font exactement les
27 s de la deadline (la lecture prend le reste), ce qui laisse 3 s de marge sous
la coupure du client (sérialisation, transport). Le
travail déjà fait est conservé : une branche ou une page coupée ne jette plus ce
que l'autre a déjà rendu.

## Ce que l'interface expose désormais

Tous ces réglages sont pilotables sans redéploiement (accordéons « Limites &
budget », « Web sources & scraping », « SearXNG engines », « LangSearch »,
« Answer quality ») :

résultats par requête · variantes de requêtes · top-k RAG · second tour
(`second_pass`) · délai par page · taille max de page · taille des passages ·
repli Jina (on/off) et clé · respect de robots.txt · présélection sel_LLM ·
ignorer les caches · URL max par domaine · passages max par URL · moteurs,
catégories et `safesearch` SearXNG · délais sum_LLM/sel_LLM · activation du
reranking (désactivé par défaut : tri par fusion RRF puis BM25) et choix du
reranker · vérification lexicale/sémantique des citations et mode strict
(désactivés par défaut) · LangSearch (activation, clé API, nombre de résultats,
fraîcheur, mode texte et délai).

Autres apports de l'interface : curseur `max_urls` jusqu'à 50, libellés de
fraîcheur et langues en liste fermée, rafraîchissement des collections sans
redémarrage, tableau des **URL écartées avec leur motif**, liens cliquables par
source, étapes de la recherche en clair, export Markdown et JSON.

### Plan de recherche (`planner.py`, interface seulement)

Plus besoin d'écrire ses ensembles de mots-clés : à partir du **seul brief**,
un appel sel_LLM (`plan_research`) produit 2 à 4 requêtes, les **langues** de
recherche, la **fraîcheur** et la **catégorie SearXNG** (`general`, `news`,
`science`, `it`). Le parseur applique les bornes du contrat (4 requêtes,
8 termes, 3 langues) et tolère les sorties approximatives des petits modèles
(fences Markdown, requêtes en chaîne à virgules, noms de langues, alias de
fraîcheur) ; une réponse inexploitable rend `(None, raison)` — la raison est
affichée dans l'interface (délai, modèle absent, réponse inexploitable) — et
la saisie manuelle des mots-clés reste la seule source des requêtes.

Le plan a son **propre budget**, `BRAINED_PLAN_TIMEOUT_S` (45 s par défaut),
et non `BRAINED_LLM2_TIMEOUT_S` (15 s) : un petit modèle met couramment plus de
15 s à rédiger un plan complet, et le plan s'exécute avant la deadline de la
recherche. Le plan n'est pas découpé en tentatives de 15 s : chaque modèle de la
cascade garde le budget entier du plan.

### Cascade sum_LLM/sel_LLM (`cascade.py`)

Les modèles d'un rôle forment une **cascade** : primaire, replis demandés par la
requête, puis chaîne OpenRouter du rôle. Deux règles, avec un seul réglage
(`BRAINED_LLM_ATTEMPT_TIMEOUT_S`, 15 s) :

- **une tentative est plafonnée** : un modèle lent ou saturé cède la place au
  suivant au lieu de consommer le budget de toute la chaîne (à 30 s par modèle,
  trois tentatives coûtaient plus que les 60 s de la synthèse) ;
- **l'enveloppe d'un appel gagne un pas par repli disponible** : sum_LLM part de
  `BRAINED_LLM1_TIMEOUT_S` (60 s), sel_LLM de `BRAINED_LLM2_TIMEOUT_S` (15 s), et
  chaque repli ajoute 15 s — plafonné au temps restant de la recherche. Sans
  cela, les 60 s de sum_LLM étaient mangées par la seule première tentative et le
  repli n'avait plus le temps de répondre. La présélection ne tente **qu'un**
  modèle (`max_attempts=1`, `llm2.select_urls`) : son enveloppe ne s'allonge
  donc pas, et un délai, un 429, une erreur ou une réponse vide rend la main
  aux règles sans second appel.

C'est l'orchestrateur qui calcule l'enveloppe (`_llm_budget`) : la cascade lui
annonce son nombre de tentatives (`attempts`), le pont ktem et le serveur MCP
autonome construisent la même classe.

Le plan ne remplit que les champs laissés vides — toute valeur saisie l'emporte,
`general` et `Any date` comptant comme des champs vides — et les quatre champs
de l'onglet sont mis à jour au lancement pour montrer ce qui est réellement
cherché. Le module n'est appelé que par l'onglet **Unified search** : le serveur
MCP (port 8765) reçoit toujours des mots-clés explicites de ses clients.

## Comportements corrigés

- **Expressions de plusieurs mots** : les mots-clés d'un ensemble se séparent
  par des virgules ; une expression (`RAG hybride`) reste un seul terme et est
  citée pour SearXNG.
- **Sélection sel_LLM** : les URL rendues par le modèle sont normalisées (slash
  final, `http`/`https`, `www.`) puis rattachées aux résultats réels ; une
  sélection partielle ou vide est complétée par le repli par règles, qui ne
  peut donc plus faire tomber la recherche à zéro page.
- **Classement** : fusion RRF des classements par requête (une URL trouvée par
  plusieurs requêtes ou moteurs remonte) au lieu d'un empilement bout à bout
  qui donnait toute la place à la première requête.
- **Fraîcheur** : le repli par règles utilise la date de publication et le
  brief (BM25 titre + extrait).
- **Contexte** : plafonds de passages par URL et par domaine, déduplication
  exacte **et** approximative (MinHash des shingles de 3 mots) des pages
  copiées ; le reranking, quand il est activé, porte sur le brief **et** les
  mots-clés.
- **Moteurs en échec** : la suspension s'appuie sur `unresponsive_engines`
  renvoyé par SearXNG (captcha, délai, blocage). Un moteur simplement muet sur
  un sujet pointu (Wikipedia sur une niche) n'est plus suspendu.
- **Cache** : TTL borné par la fraîcheur demandée (`day` → 15 min), clé
  indépendante de la liste des moteurs suspendus (le cache était sinon
  inutilisable), cache négatif court pour les requêtes sans résultat.
- **Délais LLM** : sum_LLM/sel_LLM/le juge de citations reçoivent le temps restant de
  la deadline globale, plafonné par leur délai configuré.
- **Délais par étape** : le profil `fast` plafonne recherche Web, présélection
  et scraping (`stage_caps`), et le scraping rend les pages déjà lues quand son
  quota expire ; sur le chemin brut la lecture s'arrête 1 s avant l'échéance
  (`SCRAPE_RETURN_MARGIN_S`), sinon une branche encore en vol était annulée avec
  ses pages. Une étape lente ne peut plus produire un appel vide à l'échéance.
- **Calcul hors boucle** : l'extraction Trafilatura et le découpage en passages
  tournent dans un pool dédié (`scrape._CPU_POOL`) au lieu de bloquer la boucle ;
  les pages d'un même scraping se téléchargent donc réellement en parallèle
  (bénéfice pour les trois profils, résultat identique).
- **Concurrence** : les requêtes SearXNG sont bornées par un sémaphore global
  (en plus des 5 URL scrapées en parallèle).
- **Repli par règles et domaines** : les quotas comptent le domaine sans
  `www.`, comme le filtre d'inclusion/exclusion.
- **Passages par recherche** : `search_id` indexe les passages
  (`passages_for`), donc `get_source` ne sert plus les passages d'une autre
  recherche quand une instance est partagée entre utilisateurs.
- **Second tour** (`deep` ou option `second_pass`) : relance une recherche Web
  ciblée sur les informations manquantes, si le délai le permet. Il relit ses
  propres réglages (avec `query_variants = 0`) : les variantes de requêtes
  restent une dépense du premier tour.

## Robustesse réseau et sécurité

- **HTTP/HTTPS uniquement**, refus des IP privées, loopback, link-local,
  réservées et de l'endpoint de métadonnées cloud, **re-vérifié à chaque
  redirection**.
- **DNS rebinding** : le nom est résolu une seule fois, les IP obtenues sont
  validées, puis la connexion est **épinglée** sur une IP validée (le nom n'est
  jamais re-résolu au moment du connect). Une résolution par hôte et par
  fenêtre de 60 s, partagée entre `assert_public_host` et `resolve_public_ips`.
- **Résolution bornée** : `getaddrinfo` n'a pas de timeout ; il tourne dans un
  pool dédié avec une échéance explicite (`BRAINED_DNS_TIMEOUT_S`, 5 s). Un
  résolveur lent lève une erreur au lieu de dépasser le délai HTTP.
- **Plusieurs IP** : les IP validées sont essayées l'une après l'autre (IPv4
  d'abord) ; une IPv6 injoignable ne fait plus échouer la page.
- **Pools de connexions bornés** : un pool httpcore par (boucle, IP), en LRU
  (`BRAINED_HTTP_POOLS`, 16) et fermés explicitement (`close_pools`).
- **Lecture en flux** : `max_page_bytes` est appliqué **pendant** la lecture
  (le corps n'est jamais téléchargé entièrement en mémoire).
- **robots.txt** respecté par défaut, cache par origine ; le repli Jina Reader
  est désactivable (il envoie l'URL à un tiers). La cascade couvre la page
  trop courte, l'erreur HTTP (4xx/5xx), le délai de lecture et le contenu
  binaire (PDF), mais jamais un refus des gardes (SSRF, robots.txt).
- **URL de réserve** : la présélection vise `max_urls + 3` et les pages en
  échec sont remplacées, plutôt que de rendre la moitié des pages demandées.
- **Métadonnées de sélection** : la note (0-10), le type de page (official,
  press, forum, commercial, unknown) et la date rendus par sel_LLM accompagnent
  le passage dans le prompt de sum_LLM.
- Le contenu Web est traité comme une donnée non fiable (balises dans le
  prompt de sum_LLM).

## Fournisseurs et plugins : deux mécanismes distincts

|              | **fournisseur de recherche**                                    | **plugin de pipeline**                                                                     |
| ------------ | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| module       | `provider_plugins.py` (entry points `brained_search.providers`) | `search_plugins/` (dossier versionné)                                                      |
| rend         | des résultats web, comme SearXNG ou LangSearch                  | une étape : `hits` (`llm2`, `scraper`), `passages`/`documents` (`llm1`), `data` (`output`) |
| installé par | `pip install` d'un paquet                                       | copie / import ZIP / création sous la racine des plugins                                   |
| activé par   | son nom dans la liste d'une catégorie                           | `enabled = true` **et** présence dans l'allowlist                                          |
| cycle de vie | paquet, monté à la recherche                                    | dossier + snapshots `versions/vNNNN`                                                       |

Les deux ne se remplacent pas et ne sont pas fusionnés : un fournisseur répond
à la place de SearXNG, un plugin **ajoute une étape** au pipeline.

## Plugins de pipeline

Un plugin de pipeline est une **étape optionnelle** ajoutée à une cible du
pipeline. Il ne remplace aucun fournisseur Web : il s'ajoute à SearXNG, aux
SERPs et à LangSearch. Un plugin est du **code Python de confiance**, exécuté
sans bac à sable ; n'installez que du code que vous avez lu.

**Contrat structurel** (aucune classe de base à hériter) : `name`, `target`,
`uses`, `max_results`, `async search(ctx) -> PluginOutput`. Le contexte
(`PluginContext`) porte `brief`, `keyword_sets`, `languages`, `user_id`,
`timeout_s` et `search_id`. Une sortie ne mélange pas les familles.

| Cible     | Sortie attendue              | Usage                                                                         |
| --------- | ---------------------------- | ----------------------------------------------------------------------------- |
| `llm2`    | `hits`                       | URL candidates ajoutées à la présélection / au plan                           |
| `scraper` | `hits`                       | pages à lire directement (quota 5 par recherche)                              |
| `llm1`    | `passages` et/ou `documents` | texte déjà extrait (`kind="plugin"`, ids `x…`)                                |
| `output`  | `data` (dict)                | résultat **direct** : bloc à part dans l'onglet, et outil MCP `plugin_<name>` |

**Arborescence** (noms imposés) :

```
saves/plugins/<name>/manifest.json    # name, target, uses, max_results,
                                       # entry_point, active_version, version,
                                       # profiles, local, description
                       plugin.py       # entry_point = plugin:Plugin
                       config.toml     # enabled, max_results, timeout_s, weight,
                                       # profiles, local, paramètres libres
                       README.md       # facultatif
                       versions/vNNNN/ # instantané figé (create_snapshot)
```

`config.toml` surcharge le manifeste et les attributs de classe ; les clés
inconnues sont transmises au plugin dans `services.config` (jamais
journalisées). `profiles` est une liste blanche (`fast`, `balanced`,
`extended` ; alias `deep`/`long` et noms d'outils MCP). `local` est
**déclaratif** et n'affaiblit jamais l'anti-SSRF du scraping. Les sorties sont
tronquées à `max_results` (1–50), et un plugin en échec est signalé dans
`partial_errors` sous `plugin:<nom>` sans interrompre la recherche. Les
`data` d'un plugin `output` sont plafonnées à 100 000 caractères de JSON.

**Installer, puis activer** — trois gestes distincts, jamais confondus :

1. **installer** : copier le dossier sous `<root>/<name>`, ou importer une
   archive ZIP, ou créer un squelette, ou créer un plugin **depuis une URL**
   (`Resources → Plugins`) ; un plugin installé n'est **jamais** exécuté ;
2. **`enabled = true`** dans `config.toml` (bouton « Activer sur disque
   uniquement ») ;
3. **autoriser** : entrée ajoutée à la liste d'autorisation ordonnée,
   persistée dans `<racine de l'appli>/saves/pipeline_plugins.json`
   (`search_plugins/settings.py`). Ce fichier est la **source de vérité** :
   l'application et le serveur MCP autonome le lisent tous les deux
   (`BRAINED_PIPELINE_PLUGINS` / `BRAINED_PIPELINE_PLUGINS_DIR` ne sont que des
   surcharges de déploiement, prioritaires même vides).

Le bouton « Activer » de `Resources → Plugins` fait 2 **et** 3 après la case de
confiance ; il redémarre aussi l'endpoint MCP hébergé pour que `tools/list`
reflète les outils des plugins (le serveur autonome, autre processus, applique
le fichier à son démarrage : relancez-le). Un plugin n'est exécuté que s'il est
installé, `enabled` **et** dans l'allowlist.

```bash
export BRAINED_PIPELINE_PLUGINS=demo_echo               # liste ordonnée
export BRAINED_PIPELINE_PLUGINS_DIR=./saves/plugins     # défaut
# et enabled = true dans saves/plugins/demo_echo/config.toml
```

**Plugin créé depuis une URL.** Deux modes, décidés par l'adresse, sans aucun
appel réseau à la création :

- **page fixe** (URL sans `{query}`) : le plugin relit cette page à chaque
  appel et rend ses extraits les plus proches de la requête ;
- **modèle de recherche** (URL avec `{query}`) : `{query}` devient la requête
  encodée, puis la page atteinte est lue et classée de la même façon.

Le score par passage est le nombre de mots de la requête présents **comme
mots** (pas par sous-chaîne) ; tri décroissant, stable à score égal. Le résultat
est **la page consultée, pas une SERP analysée**. L'URL est validée (http(s),
≤ 2 048 caractères, sans identifiants `user:pass@`, `{query}` interdit dans
l'hôte) ; un paramètre dont le nom évoque un secret masque la query string dans
la description de l'outil MCP.

**Lecture de page : `services.fetch_url`.** Un plugin ne doit pas ouvrir sa
propre connexion : il reçoit `fetch_url`, qui lit une page par le scraper du
pipeline — schémas http(s), hôtes publics (anti-SSRF, DNS épinglé), `robots.txt`
(cache partagé), plafond d'octets, délai (défaut 10 s, plafond 60 s), repli
Jina configuré. Une page interdite par `robots.txt` est refusée **sans** repli
Jina. Retour borné : texte ≤ 20 000 caractères, ≤ 20 passages.

**Sortie directe et outils MCP.** Un plugin de cible `output` produit un
résultat autonome :

- dans l'onglet « Recherche unifiée », il apparaît dans son propre bloc
  (`SearchResult.plugin_results`), jamais mélangé à `answer` ;
- sur le serveur MCP, il devient l'outil **`plugin_<name>`** (entrée `query`
  requise, `keyword_sets` et `lang` facultatifs), qui exécute le plugin **une
  fois** et rend `{ok, plugin, target, output, errors, duration_ms}`. Aucune
  recherche Web n'est lancée. Bornes : 30 s et 2 appels simultanés.
- `run_direct_plugin(racine, nom, requête)` est l'alias public du même appel,
  utilisé par le bouton « Interroger le plugin » de l'onglet.

Le listing des outils ne charge aucun code (manifestes seulement) ; l'appel
importe le plugin, revérifie l'allowlist et exige la cible `output`. La liste
est figée à la construction du serveur MCP : activer un plugin ou changer
l'allowlist exige un redémarrage de l'endpoint hébergé (ou du serveur
autonome). La sélection d'outils (`mcp_tools.json`, sinon `BRAINED_MCP_TOOLS`)
s'applique aussi aux `plugin_<name>` : une sélection explicite ne les expose
que s'ils y figurent.

Un exemple complet, **désactivé par défaut**, se trouve dans
`examples/brained_plugins/demo_echo/` (à copier sous `saves/plugins/`) : il
montre la cible `output` sans réseau ni secret. Le contrat détaillé (API,
archives, empreinte, limites) est dans [`plugins-api.md`](../../plugins-api.md).

## Variables d'environnement

Préfixe **`BRAINED_`**. L'ancien préfixe `BRAINDED_` (faute de frappe
historique) reste lu, avec un avertissement dans les journaux.

| Variable                                          | Défaut                                     | Rôle                                                                                                                                                                   |
| ------------------------------------------------- | ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SEARXNG_URL`                                     | `http://searxng:8080`                      | instance SearXNG                                                                                                                                                       |
| `SEARXNG_TIMEOUT_S`                               | `25`                                       | délai HTTP SearXNG                                                                                                                                                     |
| `BRAINED_SEARXNG_MAX_RETRIES`                     | `2`                                        | tentatives (429/5xx/timeout)                                                                                                                                           |
| `BRAINED_SEARXNG_MAX_CONCURRENCY`                 | `4`                                        | requêtes SearXNG simultanées                                                                                                                                           |
| `BRAINED_SEARXNG_ENGINE_COOLDOWN_S`               | `3600`                                     | durée de suspension d'un moteur                                                                                                                                        |
| `BRAINED_SEARXNG_ENGINES`                         | `brave,duckduckgo,google,startpage`        | moteurs interrogés quand la requête n'en nomme aucun (tout moteur de l'instance reste joignable)                                                                       |
| `BRAINED_SEARXNG_CATEGORIES`                      | `general`                                  | catégories (`general,news,science`)                                                                                                                                    |
| `BRAINED_SEARXNG_SAFESEARCH`                      | `0`                                        | `0` / `1` / `2`                                                                                                                                                        |
| `LANGSEARCH_API_KEY`                              | –                                          | clé de l'API LangSearch (deuxième ensemble de mots-clés ; vide = ignoré)                                                                                               |
| `BRAINED_LANGSEARCH_ENABLED`                      | `true`                                     | interroge LangSearch pour le 2e ensemble et les suivants                                                                                                               |
| `BRAINED_LANGSEARCH_COUNT`                        | `0`                                        | résultats par requête LangSearch (`count` 1–50 ; `0` = `results_per_query`)                                                                                            |
| `BRAINED_LANGSEARCH_TIMEOUT_S`                    | `10`                                       | délai de l'appel LangSearch                                                                                                                                            |
| `BRAINED_LANGSEARCH_MAX_RETRIES`                  | `1`                                        | tentatives (429/5xx uniquement)                                                                                                                                        |
| `BRAINED_LANGSEARCH_URL`                          | `https://api.langsearch.com/v1/web-search` | adresse de l'API                                                                                                                                                       |
| `BRAINED_LANGSEARCH_FRESHNESS`                    | –                                          | préréglage `noLimit`/`oneDay`/`oneWeek`/`oneMonth`/`oneYear` (vide = fraîcheur de la requête)                                                                          |
| `BRAINED_LANGSEARCH_TEXT_MAX_CHARS`               | `0`                                        | `0` = extraits ; `> 0` = texte des pages (`contents.text`)                                                                                                             |
| `BRAINED_QUOTA_MODE`                              | `light`                                    | usage des fournisseurs à quota : `light` les sollicite sur toutes les recherches, `frequent` seulement quand ils sont très pertinents (au plus un appel par recherche) |
| `BRAINED_DECODO_ENABLED`                          | `true`                                     | interroge Decodo pour le premier ensemble de mots-clés                                                                                                                 |
| `DECODO` / `DECODO_API_KEY`                       | –                                          | clé Decodo (vide = créneau laissé à ReefAPI)                                                                                                                           |
| `BRAINED_DECODO_URL`                              | `https://data.decodo.com/v1/search`        | adresse de l'API                                                                                                                                                       |
| `BRAINED_DECODO_GL` / `_LOCALE`                   | `US` / `en`                                | pays et langue du SERP (figés)                                                                                                                                         |
| `BRAINED_DECODO_UULE`                             | –                                          | localisation précise (`uule`), vide = `gl` seul                                                                                                                        |
| `BRAINED_DECODO_TIMEOUT_S` / `_MAX_RETRIES`       | `10` / `1`                                 | délai d'un appel, reprises (429/5xx)                                                                                                                                   |
| `BRAINED_BRIGHTDATA_API_KEY`                      | –                                          | clé de l'API SERP de Bright Data (vide = canal chinois non payé)                                                                                                       |
| `BRAINED_BRIGHTDATA_ZONE`                         | –                                          | zone SERP ouverte dans la console Bright Data                                                                                                                          |
| `BRAINED_BRIGHTDATA_ENABLED`                      | `true`                                     | interroge Baidu pour l'ensemble chinois                                                                                                                                |
| `BRAINED_BRIGHTDATA_TIMEOUT_S` / `_MAX_RETRIES`   | `20` / `1`                                 | délai d'un appel (page HTML ~850 Ko), reprises (429/5xx)                                                                                                               |
| `BRAINED_PAGE_TIMEOUT_S`                          | `10`                                       | délai par page                                                                                                                                                         |
| `BRAINED_MAX_PAGE_BYTES`                          | `2000000`                                  | taille lue par page (en flux)                                                                                                                                          |
| `BRAINED_PASSAGE_CHARS`                           | `1200`                                     | longueur cible d'un passage                                                                                                                                            |
| `BRAINED_SCRAPE_CONCURRENCY`                      | `7`                                        | pages scrapées en parallèle                                                                                                                                            |
| `BRAINED_MAX_URLS_PER_DOMAIN`                     | `2`                                        | URL retenues par domaine                                                                                                                                               |
| `BRAINED_MAX_PASSAGES_PER_URL`                    | `7`                                        | passages retenus par URL                                                                                                                                               |
| `BRAINED_MAX_PASSAGES_PER_DOMAIN`                 | `10`                                       | passages retenus par domaine                                                                                                                                           |
| `BRAINED_JINA_FALLBACK`                           | `true`                                     | repli Jina Reader                                                                                                                                                      |
| `JINA_API_KEY`                                    | vide                                       | clé Jina Reader                                                                                                                                                        |
| `BRAINED_LLM1_TIMEOUT_S`                          | `60`                                       | plafond sum_LLM                                                                                                                                                        |
| `BRAINED_LLM2_TIMEOUT_S`                          | `15`                                       | plafond sel_LLM                                                                                                                                                        |
| `BRAINED_LLM_ATTEMPT_TIMEOUT_S`                   | `15`                                       | plafond d'une tentative de la cascade (un modèle) et pas d'allongement de l'enveloppe par repli                                                                        |
| `BRAINED_VERIFIER_TIMEOUT_S`                      | `20`                                       | plafond du juge de citations                                                                                                                                           |
| `BRAINED_CACHE_URL`                               | vide                                       | `redis://valkey:6379/1` (vide = mémoire)                                                                                                                               |
| `BRAINED_SEARCH_CACHE_TTL_S`                      | `86400`                                    | TTL des recherches                                                                                                                                                     |
| `BRAINED_PAGE_CACHE_TTL_S`                        | `3600`                                     | TTL des pages                                                                                                                                                          |
| `BRAINED_ROBOTS_CACHE_TTL_S`                      | `21600`                                    | TTL des robots.txt                                                                                                                                                     |
| `BRAINED_CACHE_MAX_BYTES`                         | `67108864` (64 Mio)                        | plafond du cache mémoire, par instance (éviction LRU)                                                                                                                  |
| `BRAINED_DNS_TIMEOUT_S`                           | `5`                                        | échéance de résolution DNS                                                                                                                                             |
| `BRAINED_HTTP_POOLS`                              | `16`                                       | pools httpcore gardés (LRU)                                                                                                                                            |
| `BRAINED_USER_AGENT`                              | `brained-search/0.1 …`                     | user-agent identifiable                                                                                                                                                |
| `BRAINED_LLM1_NAME` / `BRAINED_LLM2_NAME`         | premier du pool                            | modèles ktem                                                                                                                                                           |
| `BRAINED_VERIFIER_NAME` / `BRAINED_RERANKER_NAME` | défaut du pool                             | juge / reranker                                                                                                                                                        |
| `BRAINED_MCP_TOKEN`                               | vide                                       | bearer token de l'endpoint MCP                                                                                                                                         |
| `BRAINED_MCP_USER`                                | `default`                                  | utilisateur dont les droits s'appliquent                                                                                                                               |
| `BRAINED_MCP_HOST` / `BRAINED_MCP_PORT`           | `127.0.0.1` / `8765`                       | écoute MCP                                                                                                                                                             |
| `BRAINED_MCP_ENABLED`                             | `1`                                        | `false` désactive l'endpoint                                                                                                                                           |
| `BRAINED_RAG_DOCS_DIR`                            | vide                                       | RAG local du serveur MCP autonome                                                                                                                                      |
| `WEB_SEARCH_MAX_RESULTS`                          | `10`                                       | résultats de `@WebSearch` dans le chat                                                                                                                                 |
| `WEB_SEARCH_LANG`                                 | `en`                                       | langues de `@WebSearch` dans le chat                                                                                                                                   |
| `BRAINED_LLM1_BASE_URL` / `_API_KEY` / `_MODEL`   | vide                                       | sum_LLM OpenAI-compatible (MCP autonome)                                                                                                                               |
| `BRAINED_LLM2_BASE_URL` / `_API_KEY` / `_MODEL`   | vide                                       | idem sel_LLM                                                                                                                                                           |

## Chat : `@WebSearch`

Le retriever `@WebSearch` du chat
(`kotaemon/indices/retrievers/searxng_web_search.py`) n'appelle plus SearXNG en
direct : il utilise le même fournisseur que la recherche unifiée, donc les
mêmes retries, le même cache, la même sélection de moteurs et la suspension
automatique des moteurs signalés en échec.

## Serveur MCP

- `brained_search` : brief, mots-clés, sources, profil, `max_urls`, fraîcheur,
  langues, `deadline_s`, `output`, filtres de domaines, moteurs et catégories →
  résultat structuré et cité (synthèse sum*LLM). Les **paramètres avancés**
  (`max_passages`, `max_tokens`, `results_per_query`, `query_variants`,
  `rag_top_k`, `second_pass`, `page_timeout_s`, `max_page_bytes`,
  `use_jina_fallback`, `max_urls_per_domain`, `max_passages_per_url`,
  `max_passages_per_domain`, `respect_robots`, `use_llm2`, `use_cache`,
  `safesearch`, `use_reranker`, `reranker_name`, `llm1_name`, `llm2_name`,
  `verify_citations`, `semantic_verify`, `strict_citations`, `langsearch*\*`) restent acceptés, mais leur description n'est plus dans le schéma de l'outil : chaque description part à chaque `tools/list`, elles sont donc servies à la demande par `searxng_settings` (`advanced_parameters`).
- `fast_search` : même récupération que `brained_search` (SearXNG, scraping,
  RAG, fusion) mais **sans synthèse sum_LLM** — `answer` est la liste brute des
  résultats retenus (id, titre, source, extrait) et `passages` les extraits
  complets ; profil `fast` par défaut. Les passages restent consultables par
  `get_source` via le `search_id` renvoyé.
- `rag_search`, `list_collections` : dès qu'un backend RAG est branché.
- `searxng_settings()` : réglages des outils de recherche — catégories proposées
  par l'instance SearXNG (les valeurs acceptées par
  `brained_search.categories`), moteurs que l'instance sait interroger (les
  valeurs acceptées par `brained_search.engines`, en liste complète et
  regroupées par catégorie SearXNG) et description des paramètres avancés de
  `brained_search` / `fast_search`.
- `get_source(id, search_id=None)` : passage complet, rattaché à sa recherche.
  Avec un `search_id`, la recherche est **strictement** celle-là : un identifiant
  inconnu renvoie `{"error": "unknown search_id: …"}` au lieu de retomber sur
  les passages d'une autre recherche.
- `scrape_urls(urls, ...)` : lecture des pages **données** (1 à 10 URL), sans
  recherche ni synthèse. Scraper local (Trafilatura) d'abord, **un** essai chez
  Jina Reader quand la lecture locale échoue ou rend trop peu ; refus SSRF,
  `robots.txt`, cache de pages et délai commun comme la recherche. Rend les
  pages dans l'ordre demandé (`url`, `title`, `date`, `chars`, `text`) et les
  échecs nommés à part (`errors`).
- `plugin_<name>` : un outil **par plugin de pipeline de cible `output`**
  installé, `enabled` et autorisé. Le listing ne charge aucun code ; l'appel
  exécute le plugin une fois (`query`, `keyword_sets` et `lang` facultatifs) et
  rend `{ok, plugin, target, output, errors, duration_ms}` — aucune recherche
  Web, bornes 30 s / 2 appels simultanés. La liste est figée à la construction
  du serveur : activer un plugin exige un redémarrage ; la sélection
  `mcp_tools.json` (sinon `BRAINED_MCP_TOOLS`) s'applique aussi à ces noms.

## SearXNG

Les **catégories** se sélectionnent dans l'interface (liste à choix multiple,
valeurs lues sur l'instance via `/config`, bouton « Charger les catégories de
l'instance SearXNG ») et par l'option `categories` de l'outil MCP `brained_search` ;
`searxng_settings()` donne la liste exacte, vide signifiant « catégories par
défaut du service ». Une catégorie peut contenir une espace (`social media`) ;
la saisie tolère `news,science` dans une seule valeur, la casse et les doublons.

Les **moteurs** se choisissent de la même façon (zone de texte de l'interface,
option `engines` des outils MCP, `searxng_settings()` pour la liste exacte).
`searxng/settings.yml` charge tout le catalogue SearXNG : les quatre moteurs par
défaut (brave, duckduckgo, google, startpage) sont ceux interrogés quand la
requête n'en nomme aucun, tous les autres (bing, mojeek, wikipedia, arxiv,
stackoverflow, github…) partent dès qu'ils sont nommés ou via leur catégorie.
Un nom absent de l'instance est écarté, et un moteur que SearXNG signale en
échec est suspendu automatiquement. Le cache SearXNG utilise la clé `valkey:`
attendue par les images récentes (repli documenté `redis:` pour une image
antérieure).

## LangSearch

Deuxième fournisseur Web (`providers/langsearch.py`), l'API
`POST https://api.langsearch.com/v1/web-search` (Bearer). Il sert le
**deuxième** ensemble de mots-clés et les suivants : ses résultats s'ajoutent à
ceux de SearXNG pour ces ensembles, puis sel_LLM les présélectionne en un seul
appel. La clé se crée sur <https://langsearch.com/dashboard> (champ de
l'interface ou `LANGSEARCH_API_KEY`) ; elle n'est jamais journalisée, ni un
argument d'outil MCP. Sans clé, LangSearch est ignoré et SearXNG reste seul.

Ses réglages propres : `count` (nombre de résultats par requête, ramené à
1–50 car l'API répond 400 au-delà), `freshness` (traduite depuis `day`/`week`/
`month`/`year`, ou préréglage explicite), `includeDomains`/`excludeDomains`
(ceux de l'interface), `contents.text`/`maxCharacters` (mode texte, tronqué à
1 000 caractères avant sel_LLM). Langues, moteurs, catégories et `safesearch` ne
lui sont pas applicables : ils restent pilotés par SearXNG. Les erreurs sont
classées : 400/401/403 non rejoués, 429/5xx rejoués avec backoff.

## Decodo (SERP Google)

`providers/decodo.py` interroge l'API search de Decodo
(`POST https://data.decodo.com/v1/search`, `Authorization: Bearer`, corps
`{query, gl, locale, page}`) et rend le SERP **Google américain en anglais** du
créneau payant : `gl=US` et `locale=en` sont figés (`BRAINED_DECODO_GL` /
`_LOCALE`), une localisation précise passant par `uule`, jamais par `geo` —
Decodo substitue `geo` à `gl` quand les deux sont envoyés. La liste `organic[]`
donne `rank`, `title`, `link`, `original_link` et `description` ; `original_link`
prime, et les rebonds `google.com/goto?url=…` ou `google.com/url?…` sont
rejetés (ce ne sont pas des sources citables).

ReefAPI prend le **relais** quand Decodo échoue : une panne du fournisseur du
créneau ne doit pas rendre l'ensemble muet. Les deux ne consomment jamais leur
quota sur la même requête.

## Bright Data — Baidu (canal chinois)

`providers/brightdata.py` interroge l'API SERP
(`POST https://api.brightdata.com/request`, corps `{zone, url, format: "raw"}`)
et ne sert plus que **Baidu** : c'est le canal de l'ensemble de mots-clés en
chinois. L'API rend le **HTML brut** de la page de résultats (le JSON parsé
n'existe pas pour ce moteur), et le fournisseur le parse lui-même : un résultat
organique est un `div.result` / `div.c-container`, le titre vient de son `h3`,
et **l'URL réelle est l'attribut `mu`** du bloc — le `href` du lien est une
redirection `www.baidu.com/link?url=…`, inutilisable comme source. L'extrait
vient d'un descendant de classe `*abstract*`, sinon du texte du bloc moins le
titre.

Une page Baidu fait ~850 Ko : comptez 4 à 5 s en régime normal, d'où un délai
par défaut de 20 s (`BRAINED_BRIGHTDATA_TIMEOUT_S`) — les 8 s de l'ancien SERP
JSON faisaient perdre l'ensemble chinois sur un `ReadTimeout`.

Chaque appel consomme le **quota du compte** (l'offre gratuite du compte, de
l'ordre de 5 000 recherches par mois chez Bright Data, 1 000 crédits chez
ReefAPI). Aucun compteur local ne le suit ni ne le plafonne ; un cache hit
n'émet aucun appel et un échec n'est décompté par personne (la requête est
rejouée à l'identique sur l'API à quota suivante du même créneau).

Seul réglage : `BRAINED_QUOTA_MODE` (ou l'option `quota_mode` d'une requête) —
`light` (défaut) sollicite le fournisseur à quota sur **toutes** les recherches,
tous les ensembles de mots-clés compris ; `frequent` seulement quand il apporte
ce que le reste n'apporte pas (vue verticale, localisation demandée, SearXNG
muet ou rendant moins de cinq URL uniques), et **au plus un appel par
recherche**. LangSearch n'a pas de quota : il n'est pas concerné.

## SerpApi, moteur `baidu` (conservé, hors routage)

`providers/serpapi.py` interroge `GET https://serpapi.com/search` avec
`engine=baidu` (`SERPAPI_API_KEY`, en paramètre de requête — la clé n'est jamais
journalisée ni recopiée dans un message d'erreur). Il est **conservé mais hors
routage** depuis 4.md §4.26 : c'est Bright Data qui interroge Baidu, et aucun
canal n'appelle SerpApi. Le module, ses réglages (`BRAINED_SERPAPI_*`) et le
paramètre `serpapi_enabled` restent en place pour un autre usage ; l'activer ne
change rien au routage (`BRAINED_SERPAPI_ENABLED=false` par défaut).

L'ensemble chinois a son propre créneau : il ne part ni chez Decodo/ReefAPI ni
chez LangSearch (un seul appel payant par ensemble). Un ensemble chinois d'une
autre catégorie, ou un ensemble latin, ne paie rien.

Les quatre outils MCP demandent à l'appelant d'ajouter ce groupe au contrat
`keyword_sets` ; quand il manque alors qu'une catégorie concernée est demandée,
sel_LLM écrit une requête chinoise courte (jamais pour `fast_search`, qui n'a pas
le temps).

Le filtrage de pollution utilise **une seule liste** pour ses deux usages
(`providers/blocklist.py`, `BRAINED_BAIDU_BLOCK_DOMAINS` + fichiers
`BRAINED_UBLACKLIST_FILES` au format uBlacklist) : les opérateurs `-site:` sont
ajoutés à la requête **et** les résultats sont rejetés après parsing (开发者搜索
`kaifa.baidu.com`, CSDN, Zhihu, Juejin, 百家号, `mbd.baidu.com`,
`word.baidu.com`, les créneaux de recommandation et de tendances de Baidu
`recommend_list.baidu.com` et `top.baidu.com`, `book118.com`, `51cto.com`),
comme les redirections `www.baidu.com/link`. Liste vide = aucun filtrage.

## Tests

```bash
cd libs/brained_search
python -m unittest discover -s tests      # ou pytest
```

Les tests couvrent notamment : priorités des options sur le profil, parseur
JSON de sel_LLM et rattachement des URL, plan de recherche du brief (bornes,
formes tolérées, repli silencieux, absence de plan côté MCP), fusion RRF,
déduplication approximative, plafonds par URL/domaine, cache (fraîcheur, clé,
cache négatif), suspension des moteurs, gardes SSRF, DNS borné, repli multi-IP,
clé de cache des pages et surface MCP (ces derniers nécessitent l'extra `mcp`).
