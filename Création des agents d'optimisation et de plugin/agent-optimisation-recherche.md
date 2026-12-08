# Agent d'optimisation de la recherche — ce que le code permet, et les choix qui comptent

Document de conception pour l'agent d'optimisation (id `agent_optimisation`, en
cours de création). Il décrit : ce que le pipeline expose déjà comme **leviers**
et comme **mesures**, ce qui manque pour qu'il puisse « tout voir », puis les
**choix d'optimisation** les plus importants pour améliorer la recherche Web, avec
pour chacun le compromis et la mesure qui le tranche.

Ancres : `libs/brained_search/brained_search/` (`o.` = `orchestrator.py`,
`cfg.` = `config.py`, `m.` = `models.py`, `sc.` = `scrape.py`, `llm1/llm2` =
`llm1.py`/`llm2.py`, `pr.` = `plugin_runtime.py`), `libs/ktem/ktem/`
(`pages/brained_search.py`, `brained_search_bridge.py`).

## 0. État actuel de l'agent

| Élément         | Réalité                                                                                                                                                                                                                                                      |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Classe          | `AgentOptimisationPipeline` (`brained_agents.py:1168`), rôle LLM `optimization`, prompt `optimization-agent-system-prompt.md` (75 lignes)                                                                                                                    |
| Outils          | surface MCP du déploiement (`rag_search`, `list_collections`, `get_source`, `fast_search`, `brained_search`, `deep_brained_search`, `settings`, `scrape_urls`) + 5 outils locaux de runs (`save_run`, `list_runs`, `load_run`, `compare_runs`, `delete_run`) |
| Sauvegardes     | `saves/optimization/` (JSON par run, secrets masqués à l'écriture)                                                                                                                                                                                           |
| Limite actuelle | le prompt dit explicitement : « You cannot run commands, edit files or **read the live configuration** from this chat ». L'agent est aujourd'hui **conseiller** : il propose, l'utilisateur applique dans la GUI                                             |

Conséquence : la première tâche de l'agent n'est pas d'optimiser, c'est de
**lire l'état réel** et de **mesurer**. Tant que ce n'est pas fait, il ne peut que
réciter la documentation.

## 1. Mission et boucle attendues

> Optimiser les réglages **pour l'usage réel d'un utilisateur donné**, en
> mesurant chaque changement sur ses propres requêtes, avec retour arrière.

1. **Cadrer** : quel usage (veille fraîche, recherche académique, RAG privé,
   code, veille concurrentielle), quelles contraintes (latence, coût, vie privée,
   quotas), quel profil d'outil est utilisé (`fast_search`, `brained_search`,
   `deep_brained_search`).
2. **Mesurer l'état** : exécuter un jeu de requêtes témoins, collecter trace,
   erreurs partielles, vérification des citations, latences, volumes.
3. **Diagnostiquer l'étape fautive** : peu d'URL ? URL choisies puis non
   scrapées ? Contexte trop mince ? Synthèse non structurée ? Affirmations non
   vérifiées ?
4. **Changer une seule variable**, dans le chemin validé (voir §7), avec une
   sauvegarde de run **avant**.
5. **Re-mesurer**, comparer (`compare_runs`), conclure avec le chiffre, ou
   revenir en arrière.

Règle non négociable, déjà écrite dans le prompt : jamais de réglage inventé,
jamais de gain annoncé sans mesure sur les cas de l'utilisateur, jamais de secret
recopié.

## 2. Le pipeline tel qu'il tourne (ce qu'il faut comprendre avant de toucher)

Une recherche = `research` (o.3794) : profil → valeurs effectives → `_retrieve`
(RAG + Web + plugins en parallèle) → fusion/rerank → `_synthesize` → second tour.

**Profils** (`cfg.192-253`) : `fast` 29 s / `brained` 75 s / `deep` 135 s.

| clé                                             | fast                                                     | brained                                   | deep          |
| ----------------------------------------------- | -------------------------------------------------------- | ----------------------------------------- | ------------- |
| `deadline_s`                                    | 29                                                       | 75                                        | 135           |
| `max_urls` (+ `reserve_urls`)                   | 8 (+4)                                                   | 8 (+4)                                    | 10 (+6)       |
| `results_per_query`                             | 24                                                       | 24                                        | 30            |
| `rag_top_k`                                     | 15                                                       | 15                                        | 27            |
| `max_passages`                                  | 26                                                       | 32                                        | 60            |
| `max_tokens` (contexte sum_LLM)                 | 42 000                                                   | 60 000                                    | 120 000       |
| `max_passages_per_url`                          | 4                                                        | 6                                         | 7             |
| `query_variants` / `second_pass` / `synthesize` | 0 / non / non                                            | 0 / non / oui                             | 3 / oui / oui |
| `max_keyword_sets`                              | 3                                                        | 3                                         | 4             |
| Budgets d'étape                                 | plafonds `search 9.5 s`, `select 5.5 s`, `scrape 13.0 s` | parts `0.16 / 0.10 / 0.30` de la deadline | idem          |

Les valeurs effectives se résolvent **option de requête > profil > défaut**
(`o.279`, `_pick` o.272). `stage_caps`/`stage_share`/`locks` vivent **dans le
code** : les écrire dans `profiles.json` n'a aucun effet (seules 13 clés de
`PROFILE_OVERRIDE_KEYS` `cfg.303-321` sont lues).

### Ce qui entre et sort de chaque étage

**1. Fournisseurs (SearXNG + API).** Entrée : une requête, un ensemble de mots-clés,
des paramètres (`engines`, `categories`, `safesearch=0`, langue, `time_range`).
Sortie normalisée `SearchHit` (`providers/base.py:71`) : `title`, `url`, `snippet`,
`engine`, `published`, `query`, `domain` (URL normalisée : tracking retiré,
fragment et slash final retirés). Plus un état moteurs `EngineReport`
(`requested`, `failed`) qui alimente `trace.engines_failed`. Quotas : SearXNG 8,5 s
/ 1 reprise / 4 requêtes simultanées / moteur fautif au repos 1 h ; LangSearch
`count` 1-50 ; AnySearch 1-10 ; Decodo 10 s (1 crédit) ; ReefAPI 8 s (Bing 1
crédit, Brave 2) ; Keenable ≤ 50 (`Retry-After` ≤ 5 s) ; Bright Data 20 s (canal
chinois, clé **et** zone) ; SerpApi désactivé par défaut et hors routage.

**2. sel_LLM — présélection des URL** (`llm2.select_urls` llm2:688, appelé
`o.3027`). Entrée : `brief`, date du jour, **vivier = k × facteur** candidats
(facteur 4 en `little`, 7 en `medium`, `llm2.py:87`), chaque candidat rendu en
`url / titre / extrait[:300] / date / moteur` ; troncature budgétaire sur le prompt
rendu (`max_input_tokens`, 1 token ≈ 4 caractères). Sortie **JSON** :
`selected[{url, score 0-10, page_type ∈ {official,press,forum,commercial,unknown}, date, reason}]` + `rejected[{url, reason}]`, réconciliée aux hits réels
(`reconcile_urls` llm2:608). Repli sans LLM (`rule_based_select` llm2:483) :
`0,5 × BM25 + 0,3 × fraîcheur + 0,2 × rang moteur`, quota 2 URL/domaine. Pendant
cet appel, **3 pages sont déjà scrapées en spéculatif** (`SPECULATIVE_URLS`
o.2907) — la latence de sélection est en partie masquée.

**3. Scraper** (`_scrape_web_hits` o.2938). Entrée : `max_urls` sélectionnées +
`reserve_urls` de secours + URL de plugins `scraper` (quota 5). Réglages :
`page_timeout_s=10`, `max_page_bytes=2 Mo`, `passage_chars=1200`,
`scrape_concurrency=7`, `respect_robots=True`, UA dédié, cache page 1 h. Garde-fous
non négociables : schémas http(s), hôtes publics (IP privées/loopback/métadonnées
refusées), DNS épinglé après validation, 5 redirections re-vérifiées, `robots.txt`
(6 h de cache, _fail-open_), un **seul** essai tiers (repli Jina), jamais sur un
refus SSRF/robots. Sortie : passages `web` (numérotés `w1…`), chacun avec
`metadata.selection = {score, page_type, date, reason, used_fallback}`, ou une
erreur par URL (`trace.pages_failed`). Boucle de réserve : tant que
`pages lues < max_urls` et qu'il reste ≥ 1 s de budget scrape, les URL de réserve
sont tentées.

**4. sum_LLM — synthèse** (`llm1.synthesize` llm1:226, appelé `o.3328`). Entrée :
passages triés (reranker si activé, sinon BM25), plafonnés par URL/domaine
(`cap_per_source`, défauts 7 et 10), puis `max_passages` et `max_tokens`
(`cap_passages` s'arrête au premier passage qui dépasse) ; chaque passage est
rendu en `<web_source id url title date type selection_score>` ou `<rag_source>`.
Sortie **JSON** : `answer`, `claims[{text,type,confidence,evidence[]}]`,
`contradictions[]`, `missing[]`, `sufficient`, `next_sets`. Puis vérification
lexicale (`citations.py`) : chaque segment probant doit être étayé par une source
citée (seuil 0,6 ; 0,85 pour une citation directe, nombres et négations
obligatoires) ; repli sémantique LLM optionnel (20 s, 3 passages max) ; mode
strict = les affirmations non vérifiées sont retirées de la réponse.

**5. Second tour** (`deep` seulement, o.3846). Déclenché si `sufficient: false` et
qu'il reste > 10 s : jusqu'à 4 ensembles de mots-clés (2 en `quota_mode=light`
selon la variante), nouvelle passe Web, re-fusion, **re-synthèse** qui remplace la
première.

## 3. Ce que l'agent peut déjà observer

`SearchResult` (m.699-727) : `search_id`, `answer`, `claims`, `passages`,
`contradictions`, `missing`, `partial_errors`, `plugin_results`, `trace`,
`request` (écho des réglages effectifs).

`Trace` (m.667-696) — champs exacts : `queries`, `providers`, `urls_selected`,
`urls_reserve`, `urls_rejected`, `pages_failed`, `engines_failed`, `duration_s`,
`tokens`, `stages`. Réellement remplis : `stages ∈ {rag, web, rerank, web_second_pass}` ; `tokens ∈ {llm1_input_chars, llm1_input_tokens_est (=chars//4), llm1_output_chars, strict_answer{claims_dropped,claims_kept}, coverage{sufficient, next_sets}, second_pass{origin,mode,sets,paid_web}, llm1_configured}`.

Signaux de qualité déjà présents : `Claim.verification ∈ {verified, unverified, uncheckable, not_checked}`, `Passage.verified`, `PartialError.stage ∈ {rag, web_search, url_select, scrape, synthesis, rerank, retrieval, plugin:<nom>}`.

L'outil MCP `settings` (mcp_server:1355) donne le vocabulaire vivant : catégories
applicatives, `searxng_categories`, moteurs réellement disponibles, moteurs par
catégorie, `quota_mode`, et l'état `configured: bool` (jamais la clé) de Decodo,
ReefAPI, Keenable, Bright Data, AnySearch, SerpApi, plus 13 paramètres avancés.

## 4. Ce qui manque pour qu'il « voie tout » (à ajouter, dans cet ordre)

1. **Lire la configuration effective.** Aucun outil MCP ne l'expose : `settings`
   ne rend que les paramètres d'outil, et le code dit explicitement que
   `max_passages`, `results_per_query`, `rag_top_k`, scraping, caches, `robots`,
   reranker, `safesearch`, modèles, vérification de citations **n'y sont plus**.
   Il faut un outil de lecture (valeurs effectives + **provenance** : profil,
   requête, env, fichier), sans aucune valeur secrète.
2. **Écrire dans le chemin validé.** Les mêmes réglages doivent être modifiables
   par l'agent via les fonctions qui valident déjà (`save_profile_settings`,
   `apply_profile_overrides`, `set_plugin_config`), avec refus explicite des clés
   verrouillées ou hors bornes, et sans passage par un fichier à la main.
3. **Voir ce qui entre et sort de sel_LLM.** Aujourd'hui : ni le prompt envoyé, ni
   le nombre de candidats retenus, ni les scores, ni `used_fallback` n'apparaissent
   dans la trace ; le score n'est visible que pour les pages **effectivement
   scrapées** (`passage.metadata.selection`). Manquent : vivier/facteur, taille du
   prompt, `used_fallback`, distribution des scores, URL sélectionnées non lues.
4. **Voir le détail des fournisseurs.** Manquent : URL et hit-count par
   fournisseur et par moteur, latence par appel, bascule de relais payant, raison
   d'un `engines_failed`, et **tout compteur d'usage** (Decodo, ReefAPI, Keenable,
   Bright Data, AnySearch facturent sans compteur local). Sans cela, impossible
   d'arbitrer coût contre rappel.
5. **Voir le scrapage page par page.** `pages_failed` existe ; manquent : pages
   tentées, taux de succès, raison normalisée (robots / SSRF / 4xx / timeout /
   page vide / habillage détecté), part du repli Jina, octets lus, nombre de
   passages produits par page, et le budget consommé par étape (`select` et
   `scrape` ne sont pas chronométrés séparément dans `trace.stages`).
6. **Voir ce qui entre et sort de sum_LLM.** Déjà : `llm1_input_chars`,
   `llm1_input_tokens_est`, `llm1_output_chars`, `coverage`, mode strict. Manquent :
   passages réellement envoyés vs disponibles (troncature silencieuse de
   `cap_passages`), ids cités dans la réponse, affirmations totales et leur
   répartition (`verified/unverified/uncheckable` hors strict), verdicts du juge
   sémantique, `missing`/`contradictions` agrégés, latence et modèle réellement
   retenu par la cascade.
7. **Un historique.** Les traces ne sont pas persistées : l'orchestrateur garde
   32 recherches en mémoire (`_searches`, o.448) pour les passages, et la GUI
   affiche la trace en JSON. Pour mesurer des distributions, il faut soit
   enregistrer chaque run (`save_run`), soit persister les traces (fichier borné,
   avec rotation).
8. **Un banc d'essai.** Aucun jeu de requêtes témoins n'existe dans le dépôt : la
   qualité ne se compare pas d'une session à l'autre. C'est le prérequis du
   reste (§5, choix 1).

## 5. Les choix les plus importants

Classés par effet attendu sur la qualité de la recherche Web. Pour chacun : ce que
le code permet, le compromis, et **la mesure qui décide**.

### Choix 1 — Se doter d'un banc d'essai et de métriques avant tout réglage ★★★

Aujourd'hui, un gain ne se prouve pas : pas de corpus, pas de métrique agrégée.
Minimum viable : 15-30 briefs issus de l'usage réel, 3 répétitions, et les
métriques calculables **dès maintenant** (`urls_selected` retenus/lus, taux de
`pages_failed`, part des affirmations `verified`, `missing`, latence totale et par
étape, `llm1_input_tokens_est`, coût fournisseur quand il existera). Sans banc,
tout le reste est de l'intuition — et l'agent n'a pas le droit d'annoncer un gain.

Mesure qui tranche : la variance entre deux exécutions identiques, avant de croire
à un écart entre deux réglages.

### Choix 2 — Répartition du temps entre chercher, sélectionner, scraper ★★★

Le temps est la ressource la plus contraignante (`deadline_s`, `stage_caps`/
`stage_share`). Les défauts donnent 16 % à la recherche, 10 % à la sélection, 30 %
au scrape, le reste à la synthèse et aux marges. Arbitrage réel : **plus de
sélection** = URL mieux choisies mais moins de pages lues ; **plus de scrape** =
plus de matière mais des pages parfois hors sujet ; **plus de recherche** = plus
de candidats à départager.

Mesure : pages lues par seconde utile, part des passages cités dans les
affirmations vérifiées, et `missing` vide ou non. Risque : dépasser la deadline
transforme une réponse en `partial_errors` — le gain apparent devient une régression
visible.

### Choix 3 — Investir dans la sélection (sel_LLM) plutôt que dans le volume ★★★

Leviers : `llm2_size` (`little` 4× / `medium` 7× candidats), les presets
`saves/sel_LLM/presets.json` (prompt système, `reasoning`, `max_input_tokens`,
`max_output_tokens`), la taille de l'extrait (300 caractères codés en dur), et le
modèle `llm2`. Un petit modèle avec un vivier large et un extrait riche bat
souvent un gros modèle nourri de 4 candidats tronqués — mais chaque élargissement
coûte des tokens d'entrée et du temps d'étape (`select` = 10 % de la deadline).

Mesure : **précision de la présélection** = part des URL scrapées qui finissent
dans les `evidence` des affirmations vérifiées ; nombre d'URL sélectionnées mais
non lues ; part des replis (`used_fallback`).

### Choix 4 — Largeur (nombre d'URL) contre profondeur (passages par page) ★★

`max_urls` 8/8/10, `max_passages_per_url` 4/6/7, `max_urls_per_domain=2`,
`max_passages_per_domain=10`, `passage_chars=1200`. Pour une question factuelle,
la largeur paie ; pour une question technique ou documentaire, la profondeur sur
peu de pages paie. Les plafonds par domaine sont ce qui empêche un site de
monopoliser le contexte.

Mesure : affirmations vérifiées par 1 000 tokens de contexte, et nombre de
domaines distincts cités.

### Choix 5 — Assembler le contexte de sum_LLM ★★

Trois décisions emboîtées : **reranker** (`use_reranker=False` par défaut, donc
BM25) ; **plafonds** par URL/domaine ; **budget** `max_tokens` avec une estimation
`chars//4` qui **s'arrête au premier passage trop gros** (perte de la fin de la
liste, silencieuse). Activer un cross-encoder améliore l'ordre au prix d'un modèle
local à charger ; augmenter `max_tokens` ne sert à rien si le modèle ne lit pas
plus loin, et les profils vont déjà de 42 k à 120 k.

Mesure : part des passages envoyés qui sont cités, `llm1_input_tokens_est` réel vs
budget, et affirmations non vérifiées imputables à un contexte trop mince
(`missing` explicite).

### Choix 6 — Politique de vérification ★★

`verify_citations=True`, `semantic_verify=False`, `strict_citations=False`. Le mode
strict rend la réponse **honnête** (chaque affirmation restante est étayée) mais
peut la vider ; le juge sémantique rattrape les paraphrases que la vérification
lexicale refuse, au prix d'un appel LLM par affirmation non vérifiée (20 s de
budget). C'est le levier qui change le plus la **confiance** dans la réponse, pas
son rappel.

Mesure : `strict_answer.claims_kept / claims_dropped`, part des `unverified`
rattrapés par le juge, et plaintes d'utilisateur sur des affirmations fausses.

### Choix 7 — Mix de fournisseurs et stratégie de quota ★★

`quota_mode ∈ {light, frequent}` décide si les sources à quota (SERP, LangSearch,
AnySearch, Decodo/Keenable/ReefAPI, Bright Data) sont sollicitées sur **tous** les
ensembles ou seulement sur les plus pertinents (plus un déclenchement de secours si
SearXNG rend < 5 URL). Chaîne payante Decodo → ReefAPI → Keenable, canal chinois
Baidu avec blocklist, LangSearch en dernier recours. Chaque bascule augmente le
rappel **et** le coût, sans compteur local pour le prouver.

Mesure : URL utiles par fournisseur (celles qui finissent citées), part des
recherches où le quota a été le seul recours, coût par recherche utile. À n'activer
qu'après le point 4 du §4 (compteurs), sinon l'agent optimise à l'aveugle sur de
l'argent.

### Choix 8 — Boucle de couverture et second tour ★

Réservé à `deep` : `sufficient: false` déclenche jusqu'à 4 ensembles (2 en quota
`light`), une nouvelle passe Web et une **re-synthèse qui remplace la première**
(la trace du premier tour est écrasée). Le gain vient du cas « réponse incomplète
mais honnête » ; le coût est la latence et la perte de comparabilité.

Mesure : affirmations vérifiées gagnées au second tour ÷ latence ajoutée ; et la
part des cas où `sufficient: false` était justifié (aujourd'hui `gaps` n'est même
pas journalisé).

## 6. Ce que je ne recommanderais pas

- **Tout régler à la fois** : sans variable isolée, aucun effet n'est attribuable.
- **Monter `max_tokens` ou `max_passages` par défaut** : coût de contexte sans
  garantie de citation, et troncature silencieuse déjà présente.
- **Activer `strict_citations` globalement** : utile pour un usage de veille
  sensible, destructeur pour une recherche exploratoire.
- **Activer les fournisseurs payants sans compteur** : coût non mesurable, donc
  non optimisable.
- **Écrire les réglages en éditant les fichiers à la main** (dont
  `stage_caps`/`stage_share`, ignorés dans `profiles.json`) : le chemin validé
  existe, il refuse proprement ce qui est hors bornes.
- **Changer les réglages globaux pour un besoin ponctuel** : préférer un profil ou
  une option de requête, qui ne dégrade pas les autres usages.

## 7. Accès : ce que l'agent peut et ne peut pas faire

Peut : lire les réglages effectifs et leur provenance ; exécuter des recherches
témoins ; lire traces, erreurs partielles et vérifications ; écrire un run ;
**proposer** puis appliquer, via les fonctions validées, un changement de profil
(13 clés), de preset sel_LLM, de réglages de plugin, de `quota_mode`, de moteurs.

Ne peut pas, et ne doit pas pouvoir : lire une clé API ou un secret (seulement
`configured: bool`) ; écrire hors des bornes (`engine_name`, 1-50 URL, deadlines
5-600 s) ; forcer une clé verrouillée (`query_variants` hors `deep`, `second_pass`
en `fast`) ; modifier `stage_caps`/`stage_share`/`locks` (code seulement) ;
appliquer un réglage sans sauvegarde de run préalable ; installer un modèle ou un
paquet ; ignorer `robots.txt` ou les garde-fous SSRF du scraper, qui ne sont pas
des réglages.

Deux pièges à connaître : le serveur MCP **autonome** fige sa configuration au
démarrage (relance nécessaire), alors que l'orchestrateur hébergé relit plugins et
profils à chaud (`clear_orchestrators`) ; et `saves/tool_settings.json` est un
**export** — les profils effectifs se lisent dans `<KH_APP_DATA_DIR>/profiles.json`
et le code.

## 8. Critère de réussite de l'agent

Un utilisateur décrit son usage ; l'agent mesure, propose **un** changement chiffré,
l'applique par le chemin validé, re-mesure sur les mêmes requêtes, et rend un
verdict honnête — gain, régression ou « pas concluant » — avec un run sauvegardé
permettant de revenir en arrière. Aucun réglage modifié sans qu'un chiffre ne
l'accompagne, et aucune réponse présentée comme meilleure sans comparaison sur ses
propres cas.
