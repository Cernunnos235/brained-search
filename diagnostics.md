# diagnostics.md — enquêtes, causes, correctifs, points ouverts

Complément de [`1.md`](1.md). À lire **seulement** quand on touche à la zone
concernée : chaque section raconte un défaut mesuré, sa cause, son correctif et
la vérification exécutée. Rien ici n'est nécessaire pour comprendre le
fonctionnement courant — c'est la mémoire technique du dépôt, pas sa
documentation d'usage. Les numéros de section sont ceux de `1.md`.

| §     | Sujet                                                       | État                 |
| ----- | ----------------------------------------------------------- | -------------------- |
| §4.9  | l'étiquette fournisseur ne franchit jamais une requête HTTP | règle en vigueur     |
| §4.10 | audit des cinq défauts de la recherche Web                  | corrigés             |
| §4.13 | pourquoi `fast_search` dépassait 30 s                       | corrigé, une réserve |
| §4.15 | les moteurs en échec sont nommés dans la réponse            | corrigé              |
| §4.16 | un hit déjà reçu survit à la coupure de l'étape             | corrigé, une limite  |
| §4.17 | le compteur d'API facturées, et pourquoi il a disparu       | retiré               |
| §8.1  | les neuf défauts corrigés de la liste d'améliorations       | corrigés             |

Retour : [`1.md`](1.md) · [`fournisseurs-web.md`](fournisseurs-web.md) ·
[`mcp.md`](mcp.md) · [`publication.md`](publication.md)

---

## 4.9 L'étiquette fournisseur : un nom d'affichage, jamais un nom de modèle

Les menus de l'interface affichent chaque entrée du pool sous un nom préfixé de
2–3 lettres identifiant le fournisseur (`or-` OpenRouter, `lgw-` LLM Gateway,
`oc-` Ollama Cloud, `oai-` OpenAI…). Ce préfixe est une **étiquette
d'affichage** construite par `flowsettings._p()` — mais il est stocké _dans la
clé_ du pool, d'où deux confusions possibles :

| Nom                              | Rôle                          | Qui le consomme             |
| -------------------------------- | ----------------------------- | --------------------------- |
| `or-particle-ai/particle-1:free` | clé du pool + libellé de menu | `llms.get(name)`, menus GUI |
| `particle-ai/particle-1:free`    | **nom réel du modèle**        | l'API du fournisseur        |

La règle appliquée depuis la correction : **l'étiquette ne franchit jamais une
requête HTTP**. Elle est retirée au dernier moment par
`provider_labels.strip_provider_prefix()` (idempotent, ne touche pas un modèle
dont le nom commence réellement par « or », ex. `orion-14b`). Preuve mesurée
que la distinction est réelle : `baidu/ernie-5.5-flash-preview:free` → **200**,
`or-baidu/ernie-5.5-flash-preview:free` → **400 « is not a valid model ID »**.

Trois points d'entrée sont couverts : le corps HTTP du serveur MCP autonome
(`_openai_compatible_llm`), les replis `BRAINED_LLM1_FALLBACKS`/`_LLM2_*`
(`_fallback_specs`, qui accepte `fournisseur/modèle` et normalise `lgw` →
`llmgateway`), et la résolution de nom côté pont ktem (`_resolve_pool_llm`), qui
trouve désormais l'entrée `or-…` quand un client demande le modèle nu `baidu/…`.

Corollaire côté comportement : la chaîne OpenRouter du rôle est maintenant
**toujours** ajoutée en dernier recours de `_llm_callable` (les doublons de
modèle étant écartés), conformément à ce que sa docstring annonçait déjà. Avant,
elle n'était utilisée que si le pool ne résolvait _rien_ : un slug mort présent
dans le pool (`particle-ai/particle-1:free`) suffisait à rendre la synthèse vide
alors que des modèles valides étaient configurés.

---

## 4.10 Audit des cinq défauts signalés (lecture seule, 2026-12-01)

Cinq défauts avaient été signalés sur la recherche Web. Tous sont **déjà
corrigés** dans l'arbre de travail ; cette passe n'a modifié aucun fichier de
code, seulement relu et exécuté les tests correspondants.

| #   | Défaut signalé                                                                                                    | État        | Où c'est traité                                                                                                                                                                                                                                                                                                                                                                                      |
| --- | ----------------------------------------------------------------------------------------------------------------- | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | sel_LLM peut faire tomber le Web à zéro page (`valid_urls` vidait la sélection ; URL normalisées perdues)         | **corrigé** | `llm2.py:308-318` (`_url_keys` : deux clés, URL normalisée + forme schéma/`www`/slash libres), `llm2.py:443-491` (`reconcile_urls` : une URL seulement normalisée n'est plus perdue, une URL inconnue est écartée avec sa raison), `llm2.py:555-566` (complément par `rule_based_select` quand il reste moins de `k` URL exploitables, `used_fallback=True`)                                         |
| 2   | La première requête prenait presque toute la place (`all_hits` bout à bout)                                       | **corrigé** | `orchestrator.py:670-695` (`_run_web`) et `:543-560` (`_run_grouped_web`) : fusion **RRF pondérée** des classements par requête (`fusion.py:24-54`, poids 1,0 requête demandée / 0,7 variante, `VARIANT_WEIGHT` `orchestrator.py:78`) avant dédup d'URL ; une URL trouvée par plusieurs requêtes ou moteurs cumule donc les contributions                                                            |
| 3   | Les expressions de plusieurs mots étaient cassées (découpage sur les espaces, dépassement de `MAX_TERMS_PER_SET`) | **corrigé** | `pages/brained_search.py:119-143` (`_split_expressions` : virgules seules, expressions entre guillemets respectées), `:145-169` (`parse_keyword_sets` : au-delà de 8 termes, **troncature + avertissement**, plus d'échec de validation)                                                                                                                                                             |
| 4   | Les variantes sel_LLM utilisaient `after:`/`before:`/`filetype:`/`inurl:`                                         | **corrigé** | `llm2.py:578-596` (prompt : synonymes, traductions FR/EN, au plus un `site:`), `llm2.py:597-610` (`_UNSUPPORTED_OPERATORS` + `clean_variant` : opérateurs retirés à la sortie du modèle, variante réduite à rien = écartée) ; fraîcheur transmise par `time_range` (`providers/searxng.py:463-464`) ; même consigne dans `planner.py:121-122` et pour les requêtes de comblement (`llm2.py:661-667`) |
| 5   | Cache : TTL insensible à la fraîcheur, moteurs suspendus dans la clé, réponses vides jamais mises en cache        | **corrigé** | `providers/searxng.py:43-48` + `:330-334` (`_cache_ttl` borné par `_FRESHNESS_TTL_S` : jour 900 s, semaine 1 h, mois 3 h, année 6 h), `:472-481` (l'état des moteurs suspendus n'est **plus** dans la clé), `:50-53` et `:536-543` (cache négatif court, 300 s, sur réponse vide), `cache.py:178-192` (`TTLCache.set` accepte un TTL par entrée)                                                     |

Précision sur le point 3 : le découpage ne casse plus les expressions, mais
`SearchRequest.queries()` (`models.py:329-340`) ne les met **plus** entre
guillemets d'office — décision documentée dans sa docstring (les guillemets
imposent une correspondance exacte chez la plupart des moteurs et restreignaient
trop les résultats). Seuls les guillemets saisis par l'appelant sont transmis.
La docstring de `parse_keyword_sets` (« elle sera citée pour SearXNG ») est donc
en retard d'une décision sur ce point, sans effet sur le comportement.

Vérification exécutée : `libs/brained_search/tests/test_pipeline.py` filtré sur
les tests de ces comportements → **10 passed** (`test_rrf_rewards_urls_found_by_several_queries`,
`test_rrf_weights_favour_primary_queries`, `test_llm2_urls_are_reconciled_not_dropped`,
`test_unknown_urls_are_replaced_by_rule_based_fallback`,
`test_rule_based_fallback_carries_the_same_metadata`,
`test_clean_variant_removes_unsupported_operators`,
`test_expand_queries_cleans_variants`,
`test_variant_prompt_forbids_unsupported_operators`,
`test_freshness_bounds_cache_ttl`, `test_cache_is_reused_when_engine_state_changes`,
`test_empty_results_are_cached_briefly`). Reste ouvert : **aucun test** ne couvre
`parse_keyword_sets`/`_split_expressions` (point 3), qui ne sont vérifiés que par
lecture.

---

## 4.13 Pourquoi `fast_search` dépassait 30 s, et ce qui le borne désormais

Le profil `fast` annonçait 25 s, mais l'appelant observait **33 à 43 s**. Trois
causes distinctes, mesurées en processus (fournisseur et scraping simulés,
deadline 25 s) :

1. **La fin de `asyncio.run()` attendait des threads de résolution DNS.**
   `scrape.py` résolvait les hôtes par `asyncio.to_thread(resolve_public_ips, …)`,
   donc dans le pool **par défaut** de la boucle. `asyncio.run()` appelle
   `loop.shutdown_default_executor()`, qui **joint** ces threads : une résolution
   encore en vol à l'échéance ajoutait son délai _après_ la deadline. Une
   recherche déclenche 8 à 15 résolutions (une par page et par redirection, plus
   robots.txt) sur un `_DNS_POOL` de 4 fils, chacune bornée à
   `BRAINED_DNS_TIMEOUT_S` (5 s) : de quoi dépasser 18 s de plus.
   **Mesure** : `await orch.research_raw(...)` rendait la main à **25,02 s**, mais
   `asyncio.run(...)` à **43,05 s**. Le correctif est un pool dédié
   (`scrape._RESOLVE_POOL`, 8 fils) dont la fermeture de la boucle ne dépend
   pas : même scénario, `asyncio.run` à **0,05 s**.
2. **Aucune étape n'avait de quota.** Chaque étape recevait « le temps restant » :
   la première lente le prenait en entier. Or `SearXNG` est configuré à 25 s de
   délai **avec deux reprises** (`SEARXNG_TIMEOUT_S`, `SEARXNG_MAX_RETRIES`) :
   une instance chargée consommait la deadline à elle seule, la présélection sel_LLM
   puis le scraping recevaient le plancher de 1 s, et la recherche rendait
   **zéro passage** avec `deadline globale dépassée` — juste au moment où le
   client coupait. `PROFILES["fast"]` porte maintenant
   `stage_caps = {"search": 10.5, "select": 7.5, "scrape": 10}` (28 s à elles
   trois, 1 s laissée à la fusion et au reranking), appliqué par
   `orchestrator._stage_budget` ; `balanced`/`deep` gardent le comportement
   historique (`{}`) et leurs 75/135 s.
3. **L'échéance jetait le travail déjà fait.** `_retrieve` faisait
   `wait_for(gather(rag, web))` : à l'expiration, `gather` est annulé et **les
   deux** branches perdaient leur résultat, y compris le RAG déjà prêt. Il passe
   à `asyncio.wait` : la branche terminée est conservée, la branche coupée est
   annulée et nommée (`étape interrompue à l'échéance (29 s)`). De même,
   `scrape_urls` accepte `budget_s` et rend les pages déjà lues, et la vague de
   réserve partage le quota du scraping (elle en reprenait un entier, soit deux
   fois l'étape).
4. **Le calcul bloquait la boucle (les trois profils).** L'extraction du texte
   (Trafilatura : lxml + regex, 10 à 40 ms par page) et le découpage en passages
   tournaient **dans la coroutine** : pendant ce temps la boucle ne faisait rien,
   donc les autres pages du même scraping n'avançaient plus — ni téléchargement
   ni lecture — et le scraping devenait séquentiel sans que rien ne le signale.
   Ils passent dans un pool dédié (`scrape._CPU_POOL`, 2 fils, comme
   `_RESOLVE_POOL` : `asyncio.run` n'attend que le pool par défaut). Mêmes pages,
   même extraction : **aucune contrepartie de qualité**. C'est le seul changement
   appliqué à `brained_search`/`deep_brained_search`, qui gardent leurs 75/135 s
   et aucun quota d'étape — on n'y est pas pressé. Mesuré sur 4 pages dont
   l'extraction prend 0,3 s : **1,21 s → 0,61 s**.

**Ce qui reste (constaté le 2026-12-02, `fast_search` en production).** Les
quatre causes ci-dessus sont bien corrigées : sur 3 recherches réelles, l'outil
rend en 16,1 s / 16,5 s / 16,1 s (deadline 29 s), avec 21 et 19 passages, et un
cas d'échec explicite — `deadline_s=12` → `étape interrompue à l'échéance (12 s)`, 0 passage, réponse honnête. Une réserve subsiste sur la **granularité**
de la coupure : quand l'étape `search` est coupée à son quota, les hits déjà
reçus par la tâche sont abandonnés (`orchestrator._retrieve` rend `[]` pour la
branche `web`), donc la présélection et le scraping ne reçoivent rien et la
réponse sort **sans aucun passage** alors que des URL existaient. C'est le même
défaut que la cause 3, mais au niveau de l'étape au lieu de l'échéance : il est
**corrigé en 8ᵉ passe** (§4.16) : le fournisseur publie son tampon
`last_partial_hits` au fil de l'eau, l'orchestrateur récupère ces hits au
moment d'annuler la tâche, et ils partent en présélection avec une priorité
basse.

**Deadline de `fast_search` : 29 s et non 30.** Les plateformes clientes coupent
à 30 s ; 29 s laissent une seconde pour la sérialisation des passages et le
transport, sans quoi la réponse — même complète — arrive après la coupure. Le
même chiffre sert de budget par défaut à l'outil MCP
(`DEFAULT_MCP_DEADLINE_S`, `BRAINED_MCP_DEADLINE_S`), et c'est la valeur du
curseur de l'onglet « Unified search » quand le profil `fast_search` est choisi.

| Étape                                          | Avant (`fast`, deadline 25 s)                       | Après (`fast`, deadline 29 s)                       |
| ---------------------------------------------- | --------------------------------------------------- | --------------------------------------------------- |
| recherche Web (une requête, tous fournisseurs) | temps restant                                       | **10,5 s**                                          |
| présélection sel_LLM                           | `LLM2_TIMEOUT_S` + 45 s par repli, borné au restant | **7,5 s**                                           |
| scraping (une vague + réserve)                 | `PAGE_TIMEOUT_S` × 2 vagues                         | **10 s** partagés                                   |
| RAG (en parallèle du Web)                      | temps restant                                       | temps restant (conservé si le Web est coupé)        |
| toute étape coupée                             | tout perdu                                          | ce qui est terminé est rendu, l'erreur dit pourquoi |

Mesures après correctif, sur l'**appel MCP complet** (`mcp_local.call_tool` :
`asyncio.run`, serveur FastMCP, orchestrateur, sérialisation) :

| Scénario simulé                                                                 | Durée de l'appel                        |
| ------------------------------------------------------------------------------- | --------------------------------------- |
| nominal (recherche 2 s, pages 1 s)                                              | **3,0 s**                               |
| pages à 14 s (au-delà du quota de 10 s)                                         | **12,0 s** (0 passage, erreurs nommées) |
| recherche à 20 s (au-delà du quota de 10,5 s)                                   | **10,5 s** (erreur nommée)              |
| pages 3 s + résolution DNS de 30 s encore en vol                                | **5,0 s**                               |
| les trois étapes à leur quota (recherche 10 s, présélection muette, pages 20 s) | **27,6 s** (0 passage, erreurs nommées) |

Vérification exécutée : `libs/brained_search/tests/test_fast_budget.py`
(9 tests) — quotas déclarés et tenus dans la deadline, `_stage_budget` qui prend
le plus petit du quota et du restant, recherche lente coupée avec son motif,
branche RAG conservée quand la branche Web est coupée, `scrape_urls(budget_s=…)`
qui rend la page lue et nomme l'échéance, `asyncio.run()` qui ne patiente plus
sur une résolution en vol (< 1 s là où l'ancien mécanisme prenait 3 s pour 3 s de
thread simulé), et quatre pages dont les extractions ne se sérialisent plus
(< 0,95 s là où le calcul dans la boucle prenait 1,21 s).

Ce qui reste ouvert : le budget du **RAG** n'est pas plafonné (une branche
documentaire bloquée peut encore occuper la deadline, mais son résultat est
désormais conservé et le Web n'est plus perdu) ; et la latence vue par
l'utilisateur d'un chatbot **inclut les tours de modèle autour de l'outil**
(planification de l'appel, rédaction finale), que l'orchestrateur ne mesure pas.

---

## 4.15 Les moteurs en échec sont nommés dans la réponse

SearXNG signale lui-même les moteurs qu'il n'a pas pu interroger
(`unresponsive_engines`) : `Suspended: access denied` (HTTP 403),
`Suspended: too many requests`, `CAPTCHA`, délai dépassé… Le fournisseur lisait
déjà ce signal, **mais seulement pour suspendre le moteur** via
`disabled_engines`. L'appelant, lui, ne voyait rien.

Conséquence mesurée le 2026-12-02 : `fast_search` en catégorie `arxiv`
rendait en **0,4 s**, `passages: []`, `urls_selected: []` et
`partial_errors: []`. Le diagnostic réel était côté instance : le moteur était
suspendu après un `HTTP error 403 (suspended_time=180)`. Rien dans la réponse
ne distinguait « aucun résultat sur ce sujet » de « moteur indisponible ».

Chaîne de la correction (le contrat `SearchProvider.search() -> list[SearchHit]`
ne change pas) :

| Couche                 | Ajout                                                                                                                                                                                           |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `providers/base.py`    | `EngineReport` (`requested`, `failed` = couples **(moteur, raison)**, `all_failed`, `describe()`, `as_dicts()`)                                                                                 |
| `providers/searxng.py` | `_unresponsive()` conserve désormais la **raison** ; `last_engine_report` publié après chaque recherche (réinitialisé avant l'appel et sur un résultat servi par le cache)                      |
| `models.py`            | `Trace.engines_failed` : `[{"engine", "reason", "query"}]`                                                                                                                                      |
| `orchestrator.py`      | `_report_failed_engines()` verse les échecs dans la trace ; si **tous** les moteurs demandés ont échoué **et** qu'aucun hit n'est revenu, une `PartialError(stage="web_search")` nomme la cause |

Vérifié en conditions réelles (instance `127.0.0.1:8888`) :

```
arxiv      -> 0 hit | failed=[('arxiv', 'Suspended: access denied')]        | all_failed=True
brave      -> 0 hit | failed=[('brave', 'Suspended: too many requests')]    | all_failed=True
duckduckgo -> 0 hit | failed=[('duckduckgo', 'CAPTCHA')]                    | all_failed=True
```

et de bout en bout, la réponse porte maintenant :

```
engines_failed: [{"engine": "arxiv", "reason": "Suspended: access denied",
                  "query": "code generation benchmark evaluation"}]
partial_errors: ["web_search: aucun résultat : tous les moteurs demandés sont
                  signalés en échec par l'instance (moteur(s) en échec :
                  arxiv (Suspended: access denied))"]
```

Trois précautions prises :

- **Pas de faux positif** : si la sélection d'engines est laissée à SearXNG
  (liste `requested` vide), `all_failed` reste faux — on ne peut pas conclure
  « tout a échoué » sur une sélection inconnue.
- **Pas de fuite entre requêtes** : le rapport est réinitialisé avant chaque
  appel, et une réponse servie par le cache n'en publie aucun (les moteurs
  n'ont pas été interrogés). Sans cela, un échec ancien s'affichait sur une
  requête saine — c'est exactement ce que montrait un premier essai.
- **Aucune erreur** ajoutée quand des hits sont revenus : le moteur en échec est
  inscrit dans la trace, mais la recherche n'est pas déclarée en échec.

Tests : `libs/brained_search/tests/test_engine_report.py` (**15 tests**) —
parsing des raisons, `all_failed` (sélection vide, partielle, complète),
rapport du fournisseur, absence de rapport périmé sur cache, versement dans
`Trace` et dans `PartialError`, sérialisation. Le test existant
`test_unresponsive_engines_are_suspended` est passé au format (moteur, raison).

---

## 4.16 Option A : un hit déjà reçu survit à la coupure de l'étape

Jusqu'ici, quand le quota de l'étape `search` expirait, `asyncio.wait` annulait
les tâches en cours et **jetait leurs hits** : la présélection puis le scraping
recevaient une liste vide et la réponse sortait sans aucun passage, alors que
des URL existaient (observé sur `fast_search`, `deadline_s=12` → 0 passage,
pour seul motif « étape interrompue »).

**Principe retenu : un travail déjà payé ne se jette pas.** Le contrat
`SearchProvider.search() -> list[SearchHit]` reste inchangé (option A) ; le
partiel voyage à côté, comme `EngineReport` en §4.15.

| Couche                 | Ajout                                                                                                                                                                                                     |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `providers/searxng.py` | `_partial_hits` : tampon publié **au fil de l'eau** (une entrée par langue dès qu'elle répond) ; `last_partial_hits` en lecture ; `_collect_hits()` factorisé (déduplication, URL inutilisables écartées) |
| `orchestrator.py`      | `_partial_hits_of(provider)` lit le tampon ; aux coupures, les hits récupérés reçoivent `partial=True` ; `PartialSearchTimeout(TimeoutError)` transporte `hits` sur le chemin `wait_for`                  |
| `orchestrator.py`      | fusion RRF : un hit partiel **ne peut pas déloger** un hit d'une recherche menée à son terme (`PARTIAL_HIT_WEIGHT = 0.3`, classement séparé)                                                              |
| `PartialError`         | le motif dit combien de résultats survivent : « recherche interrompue après 10,5 s **(5 résultat(s) conservé(s))** »                                                                                      |

Deux points d'implémentation qui comptent :

- **`asyncio.wait` avec `FIRST_COMPLETED`** plutôt qu'un `gather` global : le
  tampon est rafraîchi à chaque réponse de langue, donc une annulation ne perd
  que ce qui n'était pas encore arrivé. Le tampon est remis à zéro au début de
  chaque recherche **et** sur une réponse servie par le cache (sinon un hit
  d'une requête précédente s'attachait à une requête qui n'a rien demandé —
  défaut vu par les tests).
- **Les deux chemins de fusion** (`web_queries` groupés, `keyword_sets`) et les
  **trois points de coupure** (`_one`, son `CancelledError`, le `wait_for` de
  `_search`) appliquent la même règle.

Vérifié de bout en bout (fournisseur simulé rendant 5 hits puis se bloquant,
quota de 0,3 s) :

```
avant  : 0 URL envoyée au scraping, 0 passage, motif nu
après  : 2 URL envoyées au scraping, motif
         « recherche interrompue après 0,5 s (5 résultat(s) conservé(s)) »
```

Le plafond de 2 URL vient de `max_urls` du profil `fast`, pas de la coupure :
les hits récupérés passent bien par la présélection.

Limite assumée : les hits d'un appel **HTTP non terminé** restent perdus — le
tampon ne contient que les réponses déjà arrivées. Sur une instance SearXNG
lente, cela couvre les cas où une langue a répondu avant l'autre.

Tests : `libs/brained_search/tests/test_partial_hits.py` (**9 tests**) et
`test_fast_budget.py::PartialSearchHitsTests` (2 tests) — tampon alimenté puis
survivant à la coupure, remise à zéro entre deux recherches et sur un hit de
cache, URL inutilisables écartées, transport par `PartialSearchTimeout`,
classement d'un hit partiel derrière un hit complet.

---

## 4.17 ~~Le compteur d'API facturées~~ — retiré

Cette section décrivait un **compteur mensuel local** (`brained_search/budget.py`,
`ApiBudget` : table `api_usage(provider, month, used)`, réservation atomique
avant l'appel, `refund()` sur échec, plafond lissé par `budget × fraction du mois + marge` selon un score d'utilité 1/2/3).

**Il n'existe plus** (voir §4.24) : module supprimé, et avec lui
`config.budget_factory` / `config.budget_for`, `BRAINED_<FOURNISSEUR>_MONTHLY_BUDGET`
et `BRAINED_BUDGET_DB`, `providers.brightdata.web_utility` et `BudgetRefused`,
`orchestrator.serp_utility` / `serp_retry_utility`, le rattrapage de refus des
deux voies web, le bloc « compteur » de l'onglet, son bouton « Refresh counter »
et `brained_search_bridge.get_api_budget` / `api_budget_status` /
`api_usage_db_path`. Les fichiers de tests `test_budget.py` (13 tests) et
`ktem_tests/test_brained_search_budget.py` (12 tests) sont supprimés avec lui.

Le raisonnement qui avait produit ce compteur (un plafond mensuel, un lissage
par utilité, un remboursement sur échec) est conservé ici comme trace : il a
été remplacé par un **réglage d'usage à deux valeurs**, sans aucun compteur —
voir §4.24.

**Ce qui décide désormais du nombre d'appels** : `config.quota_mode`
(`BRAINED_QUOTA_MODE`, `light` par défaut) ou l'option `quota_mode` d'une
requête. `light` sollicite le fournisseur à quota sur **tous** les ensembles de
mots-clés, `frequent` seulement sur le premier et seulement s'il est très
pertinent — vue verticale, localisation, ou SearXNG muet/faible — donc **au plus
un appel à quota par recherche**. `orchestrator.quota_mode`, `quota_is_relevant`
et `quota_opens_after_gap` portent ces trois règles, et
`QUOTA_WEAK_SEARXNG_URLS = 5` le seuil de « faible ».

---

## 4.29 Un modèle du pool qui ne rend jamais la main (Gemini, 2026-12-04)

**Symptôme rapporté.** « Le chemin pool (`LCGeminiChat`) ne rend pas la main
pour sum_LLM. » Mesuré dans le même temps par un `brained_search` balanced : le
plafond d'étape `stage_share` faisait bien son travail (étape `web` **56,8 s →
30,7 s**) mais la synthèse restait **vide** (`synthesis: deadline dépassée`)
après les 75 s entières — soit 44 s perdus entre la fin du Web et l'échéance.

**Ce qui se passait, dans l'ordre.**

1. **Le modèle est en quota épuisé** : l'API Google répond `429 ResourceExhausted`
   — « Generate content requests per day limit exceeded on Free Tier », 20
   requêtes/jour sur `gemini-3.8-flash`, « retry in 23h33m ». En REST nu, ce 429
   revient en **2,5 s**.
2. **`LCGeminiChat` ne passait aucun `timeout` ni `max_retries`** à
   `ChatGoogleGenerativeAI`, dont les défauts sont `timeout=None` et
   **`max_retries=6`** (boucle de retry du client gRPC, backoff exponentiel
   jusqu'à 60 s). Mesuré : l'appel est **bloqué > 40 s** sans timeout, et
   **encore bloqué > 40 s avec `timeout=20` seul** — parce que `timeout` borne
   _chaque tentative HTTP_, jamais la boucle de reprises. Avec
   `max_retries=0` : la main est rendue en **6,2 s**. La pile d'appels au moment
   du blocage (faulthandler) le confirme : `google.api_core.retry.retry_unary. retry_target` → `grpc._channel._blocking`.
3. **La cascade ne peut pas tuer un thread.** `LLMCascade` borne chaque
   tentative par `asyncio.wait_for` (`cascade.py:122`), mais un modèle
   **synchrone** du pool tourne dans `LLM_POOL` via `run_in_executor` : à
   l'expiration, la tentative est _abandonnée_, le thread **continue**. À 4
   threads dans le pool, quelques recherches suffisent à le saturer.

**Correctif** (`libs/kotaemon/kotaemon/llms/chats/langchain_based.py`) : un
helper `_attempt_timeout_s()` lit `LLM_ATTEMPT_TIMEOUT_S` (45 s, même valeur
que la cascade — **sans importer** `brained_search`, kotaemon devant rester
indépendant de lui) et chaque wrapper du pool passe deux bornes à son client :
un **délai par tentative** et **zéro reprise interne** (la cascade retente
déjà, avec un _autre modèle_, ce qui vaut mieux que retenter le même).

| Wrapper           | Champ de délai lu par le client                                                                            | Reprises internes             |
| ----------------- | ---------------------------------------------------------------------------------------------------------- | ----------------------------- |
| `LCGeminiChat`    | `timeout`                                                                                                  | `max_retries` (défaut 6 → 0)  |
| `LCAnthropicChat` | **`default_request_timeout`** — pas `timeout`, qui partirait dans `**params` et serait ignoré              | `max_retries` (défaut 2 → 0)  |
| `LCCohereChat`    | `timeout_seconds`                                                                                          | aucune (le client n'en a pas) |
| `LCOllamaChat`    | **aucun** : `ChatOllama` n'expose pas de délai, un serveur local bloqué ne peut pas être borné côté client | aucune                        |

Un réglage explicite (`timeout=…`, `max_retries=…`) reste honoré.

**Mesures après correctif.** Le wrapper Gemini construit comme le fait le spec
du pool rend la main en **2,5 s** sur le quota épuisé ; la cascade du pont ktem
bascule sur le repli OpenRouter et **répond en 2,3 s** (246 caractères) au lieu
de bloquer. Suites : **436** `libs/brained_search`, **151/152** `libs/ktem`
(échec antérieur), **113 passés / 5 échecs antérieurs** `libs/kotaemon` (les 5
sont `TestMilvusVectorStore`, sans serveur Milvus — même résultat sur le
fichier d'origine, vérifié par `git stash`).

**Deux réserves honnêtes.**

- **Le correctif borne, il ne guérit pas.** Un modèle du pool qui bloque
  _malgré_ son délai client (Ollama) reste uninterruptible : la cascade
  abandonne mais le thread survit. La vraie parade serait de rendre l'appel
  du pool **annulable** (un client async par modèle, comme
  `is_async_callable` le prévoit déjà) — c'est une évolution, pas un correctif.
- **Gemini en tête de sum_LLM est fragile en tier gratuit** : 20 requêtes/jour
  sur `gemini-3.8-flash`, donc le quota tombe après quelques recherches et
  chaque recherche paie alors 2,5 s de 429 avant de basculer. Les modèles
  OpenRouter restent la chaîne de fond ; Gemini est un accélérateur quand il
  est disponible, pas une dépendance.

**Rien n'est actif tant que l'application n'est pas redémarrée.**

---

## 8.1 Défauts corrigés de la liste d'améliorations (preuves)

Les entrées ci-dessous figuraient dans la liste §8.1 de `1.md` ; elles sont
corrigées, et leurs preuves sont conservées ici. Les entrées **ouvertes**
(2, 6, 7, 9, 11) restent dans `1.md` §8.1.

| #   | Problème                                                                                                                                                                                                                                | Preuve                                                                                                                                                                                                                                                                                                     | Correctif                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | ~~Le second passage du profil `deep` fabrique ses mots-clés en coupant les phrases de `missing` aux 8 premiers mots~~ **corrigé**                                                                                                       | `orchestrator.py:_followup_sets`                                                                                                                                                                                                                                                                           | `llm2.queries_for_gaps()` demande 2 à 3 requêtes ciblées à sel_LLM (déjà résolu pour la présélection), chacune devenant un ensemble d'un terme ; repli sur l'heuristique des 8 premiers mots (`_heuristic_followup_sets`) si sel_LLM est absent, rend un JSON inexploitable ou dépasse son délai. Tests : `test_second_pass_asks_llm2_for_targeted_queries`, `test_gap_queries_are_cleaned_deduped_and_bounded`                                                                                                                                                                                          |
| 3   | **Le serveur MCP n'avait aucun repli sum_LLM** : `llm1_fallbacks` n'était jamais rempli et restait `[]`                                                                                                                                 | `mcp_server.py:404-415` vs `pages/brained_search.py:1275` ; les 7 recherches `general` avaient `answer=""` et `partial_errors[].stage="synthesis"` en 404                                                                                                                                                  | ~~corrigé~~ : les outils exposent `llm1_fallbacks`/`llm2_fallbacks` (objets ou `fournisseur/modèle`), `_research` les transmet, et le serveur autonome lit `BRAINED_LLM1_FALLBACKS`/`_LLM2_FALLBACKS` via `_with_fallbacks` (cascade primaire → replis). Tests : `test_brained_search_forwards_llm_fallbacks`, `WithFallbacksTests`                                                                                                                                                                                                                                                                      |
| 4   | **L'étiquette fournisseur fuit dans le nom du modèle** : `or-baidu/…` partait en HTTP                                                                                                                                                   | `curl` OpenRouter : `baidu/ernie-5.5-flash-preview:free` → 200, `or-baidu/…` → **400 « is not a valid model ID »**                                                                                                                                                                                         | ~~corrigé~~ : module `provider_labels.py`, nettoyage dans `_openai_compatible_llm`, `_fallback_specs` et `_resolve_pool_llm` (nom nu résolu vers l'entrée `or-…`) ; `.env.example` documente les noms réels. Tests : `libs/brained_search/tests/test_provider_labels.py` (17 tests)                                                                                                                                                                                                                                                                                                                      |
| 5   | **Un slug mort dans le pool bloquait la synthèse sans repli**                                                                                                                                                                           | `particle-ai/particle-1:free` → 404 ; `_llm_callable` n'ajoutait la chaîne OpenRouter que si le pool ne résolvait rien                                                                                                                                                                                     | ~~corrigé~~ : la chaîne du rôle est toujours ajoutée en dernier recours (doublons écartés), **et le défaut sum_LLM passe à `baidu/ernie-5.5-flash-preview:free`** (vérifié 200). Test : `test_llm_callable_resolves_a_bare_model_name_to_its_pool_entry`                                                                                                                                                                                                                                                                                                                                                 |
| 8   | **`searxng_settings` exposait une clé `categories` ambiguë** (33 catégories SearXNG) là où `category` n'en accepte que 5                                                                                                                | `categories.py:20` ; erreur de validation `input_value='q&a'`                                                                                                                                                                                                                                              | ~~corrigé~~ : `search_categories` (valeurs admises), `search_category_engines` (moteurs par catégorie, `it` apparaît vide tant que `CATEGORY_IT_ENGINES` n'est pas réglé), `searxng_categories` (vocabulaire distinct) et `category_hint`. Tests : `test_searxng_settings_separates_the_two_category_vocabularies`                                                                                                                                                                                                                                                                                       |
| 10  | **La cascade sum_LLM épuisait la deadline de synthèse** : trois modèles à 30 s (clients HTTP) pour un budget de 60 s, et 15 s pour _tout_ appel sel_LLM, donc le premier modèle lent consommait le budget et le repli n'avait plus rien | symptôme mesuré : `synthèse sum_LLM en échec:` vide (dépassement), aucun modèle n'ayant répondu                                                                                                                                                                                                            | ~~corrigé~~ : `brained_search/cascade.py` (`LLMCascade`) plafonne **une tentative** à `BRAINED_LLM_ATTEMPT_TIMEOUT_S` (15 s à l'origine, **45 s** depuis §4.12) et annonce son nombre de tentatives ; `orchestrator._llm_budget` allonge l'enveloppe d'un pas par repli (`min(base + 45 × (modèles − 1), temps restant)`). Tests : `libs/brained_search/tests/test_cascade.py` (14 tests, §4.12)                                                                                                                                                                                                         |
| 12  | **Le plafond de 15 s par tentative était mal calibré** : il éliminait le modèle de synthèse avant sa réponse                                                                                                                            | mesuré le 2026-12-02 sur un prompt réaliste (20 passages, 18,7 k car.) : `baidu/ernie-5.5-flash-preview:free` **30,6 s**, `mistralai/mistral-small-3.2-24b-instruct` **10,2 s**, `tencent/hy4-flash` **> 70 s** (jamais) ; symptôme : `délai de synthèse dépassé (58,4 s pour 3 modèle(s))`, `answer` vide | ~~corrigé~~ : `DEFAULT_LLM_ATTEMPT_TIMEOUT_S` **15 → 45 s**, délai client du sum_LLM du pool aligné sur le même réglage (`flowsettings.py`, import de la constante ajouté — sans quoi `NameError` au démarrage), `tencent/hy4-flash` remplacé par **`nvidia/nemotron-3.5-super-vl:free` (repli 1, 15,7 s mesurées)**, `mistralai/mistral-small-3.2-24b-instruct` passant en repli 2 (10,2 s) ; chaîne finale : `baidu/… → nvidia/nemotron-3.5-super-vl:free → mistralai/mistral-small-3.2-24b-instruct`. Vérifié de bout en bout : **2774 car., 12 affirmations, 1 contradiction, 0 erreur de synthèse** |
| 13  | **`fast_search` dépassait les 30 s d'un client** (33–43 s observés)                                                                                                                                                                     | `asyncio.run()` rendait la main à **43,05 s** pour une deadline de 25 s : il joint les threads du pool par défaut, où `scrape.py` lançait ses résolutions DNS ; aucune étape n'avait de quota, donc SearXNG (25 s + 2 reprises) mangeait la deadline et la recherche rendait **0** passage                 | ~~corrigé~~ : `scrape._RESOLVE_POOL` dédié, `PROFILES["fast"]["stage_caps"]` (10,5 / 7,5 / 10 s) et deadline **25 → 29 s**, appliqués par `orchestrator._stage_budget`, `_retrieve` en `asyncio.wait` (branche terminée conservée), `scrape_urls(budget_s=…)` qui rend les pages déjà lues, réserve partageant le quota ; `scrape._CPU_POOL` sort l'extraction Trafilatura de la boucle (les trois profils, même résultat). Mesures après : 3,0 s nominal, 10–12 s en scénario dégradé, pire cas = deadline. Tests : `libs/brained_search/tests/test_fast_budget.py` (9 tests, §4.13)                    |
| 14  | **Les outils de lecture étaient classés « écriture/suppression »** par les clients MCP                                                                                                                                                  | `tools/list` partait avec `"annotations": null` pour les 7 outils ; la spec donne `readOnlyHint: false` et `destructiveHint: true` par défaut (`mcp/types.py`, `ToolAnnotations`), donc `get_source` était indiscernable d'un outil destructif                                                             | ~~corrigé~~ : `_maybe_tool(tool_name, annotations=…)` et un `ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)` porté par `list_collections`, `searxng_settings`, `get_source` ; les outils de recherche restent sans annotation (l'auto-approbation est une politique de client). Tests : `test_read_only_tools_declare_read_only_annotations`, `test_search_tools_do_not_claim_to_be_read_only` (§4.14)                                                                                                                                              |
