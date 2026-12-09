# Référence des réglages de la recherche

> Fichier **généré** depuis le code (`brained_search.settings_reference`).
> Ne pas l'éditer à la main : lancer
> `python scripts/generate_settings_reference.py`.

Empreinte des réglages : `b32ecba9d447`.

## Comment une valeur effective est choisie

1. **option de la requête** (`SearchOptions`), si elle est fournie ;
2. **profil** de l'outil (`fast_search`, `brained_search`,
   `deep_brained_search`) ;
3. **défaut du code**, complété par l'environnement pour les fournisseurs
   et le scraping.

Seules les clés listées comme modifiables ci-dessous le sont : les
budgets d'étape et les verrous décrivent le pipeline et vivent dans le
code. Aucune valeur secrète n'apparaît ici : une clé d'API n'est connue
que par son nom de variable et son état « configuré / absent ».

## Profil `fast` (outil `fast_search`)

| Réglage              | Valeur                                         | Bornes         | Effet                                                                                                 |
| -------------------- | ---------------------------------------------- | -------------- | ----------------------------------------------------------------------------------------------------- |
| results_per_query    | 24                                             | 1 – 100        | Résultats demandés à chaque fournisseur par requête : élargit le vivier soumis à la présélection      |
| max_urls             | 8                                              | 1 – 50         | Pages Web lues : la largeur de la recherche                                                           |
| reserve_urls         | 4                                              | 0 – 20         | Pages de secours tentées pour remplacer celles qui échouent (aucune garantie d'être lues)             |
| rag_top_k            | 15                                             | 1 – 100        | Passages récupérés par requête dans les documents internes                                            |
| max_passages         | 26                                             | 1 – 200        | Plafond de passages envoyés à sum_LLM (contexte de synthèse)                                          |
| max_tokens           | 42000                                          | 1000 – 1000000 | Budget approximatif de tokens du contexte de sum_LLM                                                  |
| deadline_s           | 29.0                                           | 5 – 600        | Délai global de la recherche ; toutes les étapes se partagent ce budget                               |
| max_passages_per_url | 4                                              | 1 – 20         | Profondeur lue dans une même page                                                                     |
| use_llm2             | oui                                            | 0 – 1          | Présélection des URL par sel_LLM ; à False, le repli par règles (BM25 + fraîcheur + rang) sélectionne |
| query_variants       | 0                                              | 0 – 5          | Variantes de requêtes demandées à sel_LLM : rappel en plus, tokens et latence en plus                 |
| second_pass          | non                                            | 0 – 1          | Second tour Web ciblé sur les manques de la synthèse ; la seconde synthèse remplace la première       |
| synthesize           | non                                            | 0 – 1          | Appel de sum_LLM ; à False (fast_search) la recherche rend les extraits bruts                         |
| max_keyword_sets     | 3                                              | 1 – 10         | Ensembles de mots-clés acceptés par la recherche                                                      |
| stage_caps           | {"scrape": 13.0, "search": 9.5, "select": 5.5} | code           | —                                                                                                     |
| locks                | {"query_variants": 0, "second_pass": false}    | code           | —                                                                                                     |

Découpage du pipeline (non modifiable) :

| Réglage    | Valeur                                         | Effet                                                                                                                   |
| ---------- | ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| stage_caps | {"scrape": 13.0, "search": 9.5, "select": 5.5} | Plafond en secondes de chaque étape (recherche, présélection, scraping) : empêche une étape lente de manger la deadline |
| locks      | {"query_variants": 0, "second_pass": false}    | Options que l'outil n'expose pas (l'interface les verrouille) : query_variants/second_pass hors de leur profil          |

## Profil `balanced` (outil `brained_search`)

| Réglage              | Valeur                                         | Bornes         | Effet                                                                                                 |
| -------------------- | ---------------------------------------------- | -------------- | ----------------------------------------------------------------------------------------------------- |
| results_per_query    | 24                                             | 1 – 100        | Résultats demandés à chaque fournisseur par requête : élargit le vivier soumis à la présélection      |
| max_urls             | 8                                              | 1 – 50         | Pages Web lues : la largeur de la recherche                                                           |
| reserve_urls         | 4                                              | 0 – 20         | Pages de secours tentées pour remplacer celles qui échouent (aucune garantie d'être lues)             |
| rag_top_k            | 15                                             | 1 – 100        | Passages récupérés par requête dans les documents internes                                            |
| max_passages         | 32                                             | 1 – 200        | Plafond de passages envoyés à sum_LLM (contexte de synthèse)                                          |
| max_tokens           | 60000                                          | 1000 – 1000000 | Budget approximatif de tokens du contexte de sum_LLM                                                  |
| deadline_s           | 87.0                                           | 5 – 600        | Délai global de la recherche ; toutes les étapes se partagent ce budget                               |
| max_passages_per_url | 6                                              | 1 – 20         | Profondeur lue dans une même page                                                                     |
| use_llm2             | oui                                            | 0 – 1          | Présélection des URL par sel_LLM ; à False, le repli par règles (BM25 + fraîcheur + rang) sélectionne |
| query_variants       | 0                                              | 0 – 5          | Variantes de requêtes demandées à sel_LLM : rappel en plus, tokens et latence en plus                 |
| second_pass          | non                                            | 0 – 1          | Second tour Web ciblé sur les manques de la synthèse ; la seconde synthèse remplace la première       |
| synthesize           | oui                                            | 0 – 1          | Appel de sum_LLM ; à False (fast_search) la recherche rend les extraits bruts                         |
| max_keyword_sets     | 3                                              | 1 – 10         | Ensembles de mots-clés acceptés par la recherche                                                      |
| stage_caps           | {}                                             | code           | —                                                                                                     |
| stage_share          | {"scrape": 0.3, "search": 0.16, "select": 0.1} | code           | —                                                                                                     |
| locks                | {"query_variants": 0}                          | code           | —                                                                                                     |

Découpage du pipeline (non modifiable) :

| Réglage     | Valeur                                         | Effet                                                                                                                                       |
| ----------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| stage_share | {"scrape": 0.3, "search": 0.16, "select": 0.1} | Même rôle, exprimé en parts de la deadline (search 0.16, select 0.10, scrape 0.30) : garde le temps de synthèse quelle que soit la deadline |
| locks       | {"query_variants": 0}                          | Options que l'outil n'expose pas (l'interface les verrouille) : query_variants/second_pass hors de leur profil                              |

## Profil `extended` (outil `deep_brained_search`)

| Réglage              | Valeur                                         | Bornes         | Effet                                                                                                 |
| -------------------- | ---------------------------------------------- | -------------- | ----------------------------------------------------------------------------------------------------- |
| results_per_query    | 30                                             | 1 – 100        | Résultats demandés à chaque fournisseur par requête : élargit le vivier soumis à la présélection      |
| max_urls             | 10                                             | 1 – 50         | Pages Web lues : la largeur de la recherche                                                           |
| reserve_urls         | 6                                              | 0 – 20         | Pages de secours tentées pour remplacer celles qui échouent (aucune garantie d'être lues)             |
| rag_top_k            | 27                                             | 1 – 100        | Passages récupérés par requête dans les documents internes                                            |
| max_passages         | 60                                             | 1 – 200        | Plafond de passages envoyés à sum_LLM (contexte de synthèse)                                          |
| max_tokens           | 120000                                         | 1000 – 1000000 | Budget approximatif de tokens du contexte de sum_LLM                                                  |
| deadline_s           | 159.0                                          | 5 – 600        | Délai global de la recherche ; toutes les étapes se partagent ce budget                               |
| max_passages_per_url | 7                                              | 1 – 20         | Profondeur lue dans une même page                                                                     |
| use_llm2             | oui                                            | 0 – 1          | Présélection des URL par sel_LLM ; à False, le repli par règles (BM25 + fraîcheur + rang) sélectionne |
| query_variants       | 3                                              | 0 – 5          | Variantes de requêtes demandées à sel_LLM : rappel en plus, tokens et latence en plus                 |
| second_pass          | oui                                            | 0 – 1          | Second tour Web ciblé sur les manques de la synthèse ; la seconde synthèse remplace la première       |
| synthesize           | oui                                            | 0 – 1          | Appel de sum_LLM ; à False (fast_search) la recherche rend les extraits bruts                         |
| max_keyword_sets     | 4                                              | 1 – 10         | Ensembles de mots-clés acceptés par la recherche                                                      |
| stage_caps           | {}                                             | code           | —                                                                                                     |
| stage_share          | {"scrape": 0.3, "search": 0.16, "select": 0.1} | code           | —                                                                                                     |
| locks                | {"second_pass": true}                          | code           | —                                                                                                     |

Découpage du pipeline (non modifiable) :

| Réglage     | Valeur                                         | Effet                                                                                                                                       |
| ----------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| stage_share | {"scrape": 0.3, "search": 0.16, "select": 0.1} | Même rôle, exprimé en parts de la deadline (search 0.16, select 0.10, scrape 0.30) : garde le temps de synthèse quelle que soit la deadline |
| locks       | {"second_pass": true}                          | Options que l'outil n'expose pas (l'interface les verrouille) : query_variants/second_pass hors de leur profil                              |

## Options de requête (`SearchOptions`)

Elles se règlent **par recherche** et restent prioritaires sur le profil.
Chaque option explicite remplace la valeur du profil pour cet appel.

| Option                    | Type           | Bornes | Défaut    | Effet                                                                                                                                                                                                                                                               |
| ------------------------- | -------------- | ------ | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| freshness                 | énum           | —      | —         | —                                                                                                                                                                                                                                                                   |
| lang                      | list[str]      | —      | en        | Langues de recherche (défaut : en), au plus 3 : une requête SearXNG est émise par langue                                                                                                                                                                            |
| max_urls                  | int            | 1      | —         | Nombre de pages Web attendues (défaut : profil) ; quelques URL de réserve sont tentées en plus pour remplacer celles qui échouent                                                                                                                                   |
| max_passages              | int            | 1      | —         | Plafond de passages envoyés à sum_LLM                                                                                                                                                                                                                               |
| deadline_s                | float          | > 0    | —         | Délai global max                                                                                                                                                                                                                                                    |
| results_per_query         | int            | 1      | —         | Résultats demandés par requête SearXNG                                                                                                                                                                                                                              |
| query_variants            | int            | —      | —         | Nombre de variantes de requêtes générées par sel_LLM                                                                                                                                                                                                                |
| rag_top_k                 | int            | 1      | —         | Passages récupérés par requête RAG                                                                                                                                                                                                                                  |
| second_pass               | bool           | —      | —         | Second tour Web ciblé sur les manques (profil long)                                                                                                                                                                                                                 |
| page_timeout_s            | float          | > 0    | —         | Délai par page scrapée                                                                                                                                                                                                                                              |
| max_page_bytes            | int            | 10000  | —         | Taille max lue par page (octets)                                                                                                                                                                                                                                    |
| passage_chars             | int            | 200    | —         | Longueur cible d'un passage                                                                                                                                                                                                                                         |
| use_jina_fallback         | bool           | —      | —         | Repli Jina Reader quand l'extraction locale d'une page échoue (envoie l'URL à un tiers : à désactiver pour la confidentialité) ; il ne s'applique qu'aux **pages Web**, jamais aux documents internes, qui ne passent pas par le scraping                           |
| max_urls_per_domain       | int            | 1      | —         | URL max retenues par domaine                                                                                                                                                                                                                                        |
| max_passages_per_url      | int            | 1      | —         | Passages max issus d'une même URL                                                                                                                                                                                                                                   |
| max_passages_per_domain   | int            | 1      | —         | Passages max issus d'un même domaine                                                                                                                                                                                                                                |
| llm1_timeout_s            | float          | > 0    | —         | —                                                                                                                                                                                                                                                                   |
| llm2_timeout_s            | float          | > 0    | —         | —                                                                                                                                                                                                                                                                   |
| engines                   | list[str       | —      | —         | Moteurs SearXNG à interroger (None = réglage du service)                                                                                                                                                                                                            |
| categories                | list[str]      | —      | vide      | Catégories SearXNG (general, news, science, it, files…). Vide = catégories par défaut du service ; la liste réelle est fournie par ``SearXNGProvider.fetch_categories()``.                                                                                          |
| safesearch                | énum           | —      | —         | —                                                                                                                                                                                                                                                                   |
| langsearch_enabled        | bool           | —      | —         | Interroge l'API LangSearch en parallèle de SearXNG (None = réglage de l'environnement, BRAINED_LANGSEARCH_ENABLED). Sans clé API, cette recherche est ignorée.                                                                                                      |
| langsearch_count          | int            | 1      | —         | Résultats demandés par requête LangSearch (1–50, ``count`` de l'API ; défaut : results_per_query)                                                                                                                                                                   |
| langsearch_freshness      | énum           | —      | —         | Fraîcheur LangSearch (préréglage de l'API) ; None = celle de la requête (Recency)                                                                                                                                                                                   |
| langsearch_text_max_chars | int            | —      | —         | 0 = extraits de l'API ; > 0 = texte des pages (``contents.text.maxCharacters``), tronqué avant sel_LLM                                                                                                                                                              |
| langsearch_timeout_s      | float          | > 0    | —         | Délai de l'appel LangSearch (défaut : BRAINED_LANGSEARCH_TIMEOUT_S, 10 s)                                                                                                                                                                                           |
| anysearch_enabled         | bool           | —      | —         | Interroge l'API AnySearch pour chaque ensemble de mots-clés (None = réglage de l'environnement, BRAINED_ANYSEARCH_ENABLED). Sans clé, il est ignoré.                                                                                                                |
| anysearch_tag             | str            | —      | —         | Domaine AnySearch imposé pour cette recherche, sous la forme d'un tag ``domaine.sous_domaine`` (``code.qa``, ``academic.paper``…). None = celui de la catégorie de recherche (``categories.ANYSEARCH_CATEGORY_TAGS``) ; ``general`` = recherche générale, sans tag. |
| anysearch_params          | dict           | —      | —         | Paramètres obligatoires du tag AnySearch de cette recherche (``{"target": "198.51.100.7"}`` pour ``cybersecurity.threat_intel``). None = ceux de la catégorie, remplis par les mots-clés (``categories.ANYSEARCH_CATEGORY_PARAMS``).                                |
| anysearch_timeout_s       | float          | > 0    | —         | Délai de l'appel AnySearch (défaut : BRAINED_ANYSEARCH_TIMEOUT_S, 10 s)                                                                                                                                                                                             |
| quota_mode                | str            | —      | —         | Usage des fournisseurs à quota : 'light' (défaut, sollicités sur toutes les recherches) ou 'frequent' (seulement quand ils sont très pertinents). None = réglage de l'environnement, BRAINED_QUOTA_MODE.                                                            |
| paid_web                  | bool           | —      | —         | Autorise les fournisseurs Web à quota (Decodo, ReefAPI, brightdata/Baidu) pendant cette recherche : False = SearXNG et LangSearch seuls. None = selon le réglage d'usage (BRAINED_QUOTA_MODE). Le second tour du mode 'frequent' le met à False.                    |
| brightdata_enabled        | bool           | —      | —         | Interroge le SERP Baidu de Bright Data pour l'ensemble de mots-clés en chinois d'une catégorie technique ou scientifique (None = réglage de l'environnement, BRAINED_BRIGHTDATA_ENABLED). Sans clé ni zone, cette recherche est ignorée.                            |
| brightdata_zone           | str            | —      | —         | Zone SERP ouverte dans la console Bright Data (elle ouvre le moteur Baidu ; défaut : BRAINED_BRIGHTDATA_ZONE)                                                                                                                                                       |
| brightdata_timeout_s      | float          | > 0    | —         | Délai de l'appel SERP (défaut : BRAINED_BRIGHTDATA_TIMEOUT_S, 8 s)                                                                                                                                                                                                  |
| reefapi_enabled           | bool           | —      | —         | Interroge ReefAPI pour le premier ensemble de mots-clés quand Bright Data n'est pas configuré (None = réglage de l'environnement, BRAINED_REEFAPI_ENABLED). Sans clé, cette recherche est ignorée.                                                                  |
| reefapi_engine            | str            | —      | —         | Moteur ReefAPI : bing (défaut, 1 crédit) ou brave (2 crédits) ; None = BRAINED_REEFAPI_ENGINE                                                                                                                                                                       |
| reefapi_timeout_s         | float          | > 0    | —         | Délai de l'appel ReefAPI (défaut : BRAINED_REEFAPI_TIMEOUT_S, 8 s)                                                                                                                                                                                                  |
| decodo_enabled            | bool           | —      | —         | Interroge le SERP Google (américain, anglais) de Decodo pour le premier ensemble de mots-clés (None = réglage de l'environnement, BRAINED_DECODO_ENABLED). Sans clé API, cette recherche est ignorée.                                                               |
| decodo_timeout_s          | float          | > 0    | —         | Délai de l'appel Decodo (défaut : BRAINED_DECODO_TIMEOUT_S, 10 s)                                                                                                                                                                                                   |
| keenable_enabled          | bool           | —      | —         | Interroge l'index Web de Keenable sur le créneau à quota (None = réglage de l'environnement, BRAINED_KEENABLE_ENABLED). Sans clé API, l'appel reste gratuit (limité par adresse IP).                                                                                |
| keenable_timeout_s        | float          | > 0    | —         | Délai de l'appel Keenable (défaut : BRAINED_KEENABLE_TIMEOUT_S, 10 s)                                                                                                                                                                                               |
| serpapi_enabled           | bool           | —      | —         | Interroge SerpApi (désactivé par défaut depuis 4.md §4.26 : il est conservé pour un autre usage, plus aucun canal ne le sollicite). None = réglage de l'environnement, BRAINED_SERPAPI_ENABLED.                                                                     |
| serpapi_engine            | str            | —      | —         | Moteur SerpApi : baidu (défaut, canal chinois) ; None = BRAINED_SERPAPI_ENGINE                                                                                                                                                                                      |
| serpapi_timeout_s         | float          | > 0    | —         | Délai de l'appel SerpApi (défaut : BRAINED_SERPAPI_TIMEOUT_S, 15 s)                                                                                                                                                                                                 |
| include_domains           | list[str]      | —      | vide      | —                                                                                                                                                                                                                                                                   |
| exclude_domains           | list[str]      | —      | vide      | —                                                                                                                                                                                                                                                                   |
| output                    | énum           | —      | synthesis | —                                                                                                                                                                                                                                                                   |
| verify_citations          | <class 'bool'> | —      | oui       | Vérifie lexicalement chaque affirmation dans les passages cités (gratuit, sans LLM)                                                                                                                                                                                 |
| semantic_verify           | <class 'bool'> | —      | non       | Vérification sémantique par LLM juge (claim_verifier) des affirmations que le test lexical ne confirme pas — rattrape les paraphrases correctes que le mode strict aurait écartées (désactivé par défaut)                                                           |
| strict_citations          | <class 'bool'> | —      | non       | En mode strict, une affirmation sans passage vérifié est déplacée dans 'missing' (désactivé par défaut)                                                                                                                                                             |
| respect_robots            | <class 'bool'> | —      | oui       | —                                                                                                                                                                                                                                                                   |
| use_llm2                  | <class 'bool'> | —      | oui       | Active la présélection d'URL par sel_LLM                                                                                                                                                                                                                            |
| llm2_size                 | énum           | —      | —         | Taille du modèle de présélection : ``little`` (défaut) envoie 4 × k candidats, ``medium`` 7 × k, où k = pages lues + réserve, et relève de moitié les plafonds par fournisseur du plan de la catégorie ``general`` (le nombre d'URL lues ne change pas)             |
| llm2_system_prompt        | str            | —      | —         | Instructions placées devant le prompt de présélection de sel_LLM (None : celles de la configuration). Elles ne remplacent pas le prompt : le modèle doit toujours rendre le JSON attendu                                                                            |
| llm2_reasoning            | str            | —      | —         | Niveau de raisonnement demandé à sel_LLM (``low``, ``medium``, ``high``…), transmis tel quel au fournisseur ; None ou vide : aucun réglage de raisonnement n'est envoyé                                                                                             |
| use_cache                 | <class 'bool'> | —      | oui       | Réutilise les caches de recherche et de pages                                                                                                                                                                                                                       |
| use_reranker              | <class 'bool'> | —      | non       | Active le reranking cross-encoder (désactivé par défaut : les passages restent triés par fusion RRF puis score BM25)                                                                                                                                                |
| reranker_name             | str            | —      | —         | Reranker à utiliser quand ``use_reranker`` est vrai (None = reranker par défaut de la configuration)                                                                                                                                                                |

Options secrètes (valeur jamais rendue, état seulement) : `max_tokens`, `jina_api_key`, `langsearch_api_key`, `anysearch_api_key`, `brightdata_api_key`, `reefapi_api_key`, `decodo_api_key`, `keenable_api_key`, `serpapi_api_key`, `llm2_max_input_tokens`, `llm2_max_output_tokens`.

## Fournisseurs

`coût` : `free` (gratuit, sans quota à arbitrer), `quota` (gratuit mais
borné) ou `paid` (facturé au crédit). L'état « configuré » se lit à
l'exécution ; la clé n'est jamais recopiée.

| Fournisseur      | Variable                   | Coût  | Rôle                                                                   |
| ---------------- | -------------------------- | ----- | ---------------------------------------------------------------------- |
| searxng          | `SEARXNG_URL`              | free  | Métarecherche auto-hébergée : socle de tous les ensembles de mots-clés |
| langsearch       | `LANGSEARCH_API_KEY`       | quota | Second fournisseur généraliste, interrogé en parallèle de SearXNG      |
| anysearch        | `ANYSEARCH_API_KEY`        | quota | 17 domaines verticaux (code, académique…) selon la catégorie           |
| openalex         | `OPENALEX_API_KEY`         | free  | Index scientifique gratuit ; clé facultative (budget propre)           |
| semantic_scholar | `SEMANTIC_SCHOLAR_API_KEY` | free  | Second index scientifique, anglophone ; clé facultative                |
| hal              | `HAL_URL`                  | free  | Archive ouverte francophone                                            |
| arxiv            | `ARXIV_URL`                | free  | Prépublications ; l'API remplace le moteur SearXNG homonyme            |
| crossref         | `CROSSREF_URL`             | free  | Métadonnées d'articles (DOI)                                           |
| dblp             | `DBLP_URL`                 | free  | Bibliographie informatique, servie seule (pas de moteur d'instance)    |
| unpaywall        | `UNPAYWALL_EMAIL`          | free  | Accès libre aux articles (adresse de contact requise)                  |
| stackexchange    | `STACKEXCHANGE_API_KEY`    | free  | Questions/réponses techniques                                          |
| github           | `GITHUB_TOKEN`             | free  | Dépôts et documentation de code                                        |
| hackernews       | `HACKERNEWS_URL`           | free  | Actualité technique                                                    |
| gdelt            | `GDELT_URL`                | free  | Actualité mondiale                                                     |
| decodo           | `DECODO_API_KEY`           | paid  | SERP Google en-US du créneau payant (premier ensemble)                 |
| reefapi          | `REEFAPI_API_KEY`          | paid  | SERP de secours du même créneau (Bing 1 crédit, Brave 2)               |
| keenable         | `KEENABLE_API_KEY`         | paid  | Index Web du créneau à quota ; gratuit et limité par IP sans clé       |
| brightdata       | `BRIGHTDATA_API_KEY`       | paid  | Canal chinois (Baidu) des catégories techniques ; clé et zone          |
| serpapi          | `SERPAPI_API_KEY`          | paid  | Conservé mais hors routage (désactivé par défaut)                      |
| jina             | `JINA_API_KEY`             | paid  | Repli de lecture d'une page Web (un seul essai, jamais sur un refus)   |

## Réglages d'exécution

Scraping, plafonds par domaine et caches : lus depuis l'environnement, ils
ne s'appliquent qu'à la reconstruction de l'orchestrateur.

| Réglage                 | Variable                  | Effet                                                            |
| ----------------------- | ------------------------- | ---------------------------------------------------------------- |
| page_timeout_s          | `PAGE_TIMEOUT_S`          | Délai par page scrapée                                           |
| max_page_bytes          | `MAX_PAGE_BYTES`          | Taille maximale lue par page                                     |
| passage_chars           | `PASSAGE_CHARS`           | Longueur cible d'un passage                                      |
| scrape_concurrency      | `SCRAPE_CONCURRENCY`      | Pages lues en parallèle                                          |
| max_urls_per_domain     | `MAX_URLS_PER_DOMAIN`     | URL retenues par domaine (empêche un site de monopoliser)        |
| max_passages_per_domain | `MAX_PASSAGES_PER_DOMAIN` | Passages retenus par domaine                                     |
| search_cache_ttl_s      | `SEARCH_CACHE_TTL_S`      | Durée du cache de recherche (réutilise des résultats identiques) |
| page_cache_ttl_s        | `PAGE_CACHE_TTL_S`        | Durée du cache de pages                                          |
| robots_cache_ttl_s      | `ROBOTS_CACHE_TTL_S`      | Durée du cache de robots.txt                                     |

## Ce qui n'est pas un réglage

Les garde-fous du scraper ne se désactivent pas : schémas http(s)
uniquement, hôtes privés et métadonnées refusés, DNS épinglé, redirections
revérifiées, `robots.txt` respecté. Aucun réglage ci-dessus ne les
relâche.
