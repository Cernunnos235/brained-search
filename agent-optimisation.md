# L'agent d'optimisation de Brained Search : état, possibilités, avis sur un agent évolutif

**2026-12-12**, branche `feat/providers-ui`, tête `85280a9`.

Ce rapport est écrit pour un **agent de raisonnement** dont le but est de faire de
l'agent d'optimisation un agent qui **optimise vraiment à partir de données
pertinentes**, et non un agent qui essaie des valeurs au hasard. Il décrit ce qui
existe, ce qui manque pour que la boucle soit causale, les modifications à faible
rayon d'action, puis un avis sur sa transformation en agent **évolutif**.

**Vérifié** : lecture du code à toutes les références citées
(`ktem/optimizer_kit.py` 1551 l., `optimization-agent-system-prompt.md` 254 l.,
`brained_search/benchmark.py`, `trace_journal.py`, `feedback.py`,
`settings_reference.py`, `config.py`, `ktem/reasoning/brained_agents.py`,
`ktem/pages/brained_search.py`, `ktem/brained_search_bridge.py`) et exécution de
`test_optimizer_config_writes.py` + `test_brained_agents.py` : **35 tests
passés** (5,6 s) ; `libs/brained_search/tests` : **1247 passés**.

**Non vérifié** : aucun cycle d'optimisation réel exécuté (pas de banc lancé
contre une instance vivante, pas de conversation avec l'agent) ; les
comportements de l'agent sont établis par lecture du prompt, des outils et des
garde-fous, pas par observation. Les coûts sont en **appels**, jamais en crédits.

---

## 1. Ce qu'est l'agent aujourd'hui

### 1.1 Place dans l'application

C'est le **quatrième agent du chat** (`agent_optimisation`,
`ktem/reasoning/brained_agents.py`), avec son propre rôle de modèle
(`optimization`, colonne `LLMTable.default_optimization`, résolution
« rôle → défaut du chat → au hasard »). Son prompt système vient du **fichier**
`optimization-agent-system-prompt.md` (lu dans le dépôt, avec un prompt de repli
compilé), et il reçoit :

```
prompt système (fichier) + langue de réponse
18 outils locaux  = 13 (ktem/optimizer_kit.py) + 5 (runs sauvegardés)
+ les outils MCP de l'endpoint hébergé (12 : brained_search, deep_brained_search,
  fast_search, rag_search, list_collections, settings, get_source, scrape_urls,
  list_repo_files, memory_recall, memory_save_fact, memory_forget)
```

Deux propriétés voulues et à préserver : les outils d'écriture sont
**locaux** (jamais exposés sur l'endpoint MCP, donc la surface publique ne
change pas), et l'agent travaille **dans les conditions d'un client MCP
externe** pour la recherche (mêmes outils, mêmes réponses, rien de pré-injecté).

Limite structurelle : `MAX_TOOL_STEPS = 6` tours d'outils par message, **pour
tous les agents, sans exception** (`brained_agents.py:73, 751`). Au-delà :
« ❌ Tool budget exhausted after 6 round(s) ». Un cycle d'optimisation complet
demande au moins 7 appels (§ 1.2) : il ne tient pas dans un tour.

### 1.2 La boucle imposée (et c'est une bonne boucle)

```
effective_config()            lire l'état réel + provenance + bornes + fournisseurs
search_metrics()              ligne de base (médiane/p90, dispersion)
   ↓ hypothèse, un seul levier principal
propose_config_change()       diff chiffré, bornes, warnings, change_id — n'écrit rien
apply_config_change()         sauvegarde versionnée → écrit par le chemin validé → RELIT
   ↓
run_benchmark(label=baseline) puis run_benchmark(label=après), mêmes cas
compare_benchmarks()          verdict gain / régression / NON CONCLUANT (MAD)
   ↓ si régression
rollback_config_change(version)
```

Ce que la boucle garantit déjà, et qui est rare :

| Garde-fou | Mécanisme | Où |
| :-- | :-- | :-- |
| Seules les clés prévues | `PROFILE_OVERRIDE_KEYS` (13 clés typées et bornées) ; clé inconnue ou code-only refusée | `optimizer_kit._validate` |
| Pas de réglage du pipeline | `CODE_ONLY_KEYS = ("stage_caps", "stage_share", "locks")` refusés avec explication | `settings_reference.py:34` |
| Proposition ≠ écriture | `change_id = sha256(profil + diff + empreinte config)[:12]` | `propose_config_change` |
| Écriture périmée refusée | `change_id` recalculé à l'application ; s'il ne correspond plus, refus explicite | `apply_config_change` |
| Traçabilité | sauvegarde `vNNNN.json` **avant** écriture (config d'avant incluse), relecture après, `CONFIG_HISTORY_MAX = 40` | `_write_history`, `saves/optimization/config_history/` |
| Coût | hausse de `COST_KEYS` (`results_per_query`, `max_keyword_sets`, `query_variants`, `max_urls`, `reserve_urls`) + fournisseur facturé configuré ⇒ `accept_cost_increase: true` obligatoire | `apply_config_change` |
| Retour arrière | `rollback_config_change` réapplique les valeurs d'avant par le chemin validé ; **refusé** si le fichier de réglages a bougé depuis (interface ou autre agent), sauf `force` | `rollback_config_change` |
| Banc borné | ≤ 20 cas, ≤ 3 répétitions, ≤ 600 s, **et** ≤ 1000 appels fournisseurs (défaut 5 cas / 2 reps / 120 s / 200 appels) ; exécution partielle enregistrée + reprise `start_index` | `run_benchmark` |
| Verdict honnête | « non concluant » si l'écart ne dépasse pas `max(min_delta, 2 × MAD)` ; une seule régression interdit un gain global | `benchmark.compare` |

### 1.3 Ses leviers réels

Treize scalaires **par profil**, bornés (`config.PROFILE_OVERRIDE_KEYS`) — et
les valeurs courantes, qui sont le point de départ de toute optimisation :

| Levier | Bornes | fast | balanced | extended | Rôle |
| :-- | :-- | --: | --: | --: | :-- |
| `deadline_s` | 5–600 | 29 | 87 | 159 | budget global |
| `results_per_query` | 1–100 | 24 | 24 | 30 | candidats par requête |
| `max_urls` | 1–50 | 8 | 8 | 10 | pages lues |
| `reserve_urls` | 0–20 | 2 | 4 | 6 | pages de remplacement |
| `rag_top_k` | 1–100 | 15 | 15 | 27 | documents internes |
| `max_passages` | 1–200 | 26 | 32 | 60 | passages soumis à sum_LLM |
| `max_tokens` | 1 000–1 000 000 | 42 000 | 60 000 | 120 000 | contexte de synthèse |
| `max_passages_per_url` | 1–20 | 4 | 6 | 7 | plafond par page |
| `max_keyword_sets` | 1–10 | 3 | 3 | 4 | ensembles acceptés |
| `query_variants` | 0–5 | 0 (verrouillé) | 0 (verrouillé) | 3 | variantes sel_LLM |
| `use_llm2` | bool | True | True | True | présélection par modèle |
| `second_pass` | bool | False (verrouillé) | False | True (verrouillé) | second tour |
| `synthesize` | bool | False | True | True | appelle sum_LLM |

`locks` : `fast` verrouille `query_variants` et `second_pass`, `balanced`
`query_variants`, `extended` `second_pass`. Les `locks` ne sont pas appliqués par
le moteur : ils **désactivent un curseur** dans l'onglet « Unified search ».
Nuance à connaître : `apply_profile_overrides` accepte une clé verrouillée et
**supprime le verrou** au passage (`config.py:402-407`) — l'agent peut donc
déverrouiller `query_variants` sur `balanced` ou `second_pass` sur `fast`, et le
curseur de l'onglet redevient libre sans que personne l'ait demandé. C'est le
seul effet de bord du chemin d'écriture sur l'interface.

**Hors de sa portée, volontairement** : `stage_caps`/`stage_share`/`locks`
(code) ; `.env` et variables d'environnement (lues au démarrage) ; activation
d'un fournisseur payant (geste de l'interface) ; clés API (jamais rendues) ;
catégories → moteurs (`category_engines.json`, édité dans Resources) ; modèles
du pool (Resources → LLMs) ; plugins ; garde-fous (robots.txt, SSRF) ;
`quota_mode` (option d'environnement/requête).

Nuance qui compte : l'agent appelle les **outils MCP** en client, donc il peut
passer des options de requête (`max_urls`, `query_variants`, `quota_mode`,
`include_domains`…) à un appel de recherche **sans** les appliquer aux profils.
Le banc, lui, n'exécute que des **profils** (§ 4, D9).

### 1.4 Ses données

| Source | Contenu | Limites |
| :-- | :-- | :-- |
| `saves/optimization/search_traces.jsonl` | 400 lignes de **compteurs** : profil, empreinte, durées (+ `stages`), fournisseurs et appels par fournisseur, `counts` (URL retenues/réserve/rejetées, pages en échec, moteurs en échec, passages, manquants, contradictions), `claims` (verified/unverified/uncheckable/not_checked), `selection` (route, `used_fallback`, timeout), `rejected_reasons`, `errors`, `second_pass`, `first_pass`, `tokens` (`llm1_input_tokens_est`, `coverage`, `strict_answer`…) | **aucun brief, extrait ni réponse** ; **aucune trace de `Trace.memory`** ; pas de vérité terrain sur la pertinence |
| `saves/optimization/search_feedback.jsonl` | 👍/👎 par `search_id`, commentaire (≤ 400 car.), 1000 avis | écrit **uniquement** par le bouton de l'onglet ; ni profil ni sources ouvertes en pratique (§ 4, D12) |
| `saves/optimization/benchmark_cases.json` | **16 cas livrés**, 12 catégories (`it`, `actualite`, `juridique`, `academique`, `interne` (RAG), `mixte`, `ambigu`, `multilingue`, `factuel`, `analyse`, `procedural`, `veille`) ; extensible par `add_benchmark_case` | le brief d'un cas vient de l'humain : le journal n'en contient aucun |
| `saves/optimization/benchmarks/*.json` | chaque exécution : métriques par cas × répétition, résumé, empreintes, coût | pas de vérité terrain, seulement des proxys |
| `saves/optimization/config_history/vNNNN.json` | **chaque** proposition appliquée : diff, raison, config d'avant complète, relecture, empreintes | 40 versions ; pas de lien avec un banc |
| `saves/optimization/<run>.json` | runs nommés par l'agent (`save_run`) | écrits **à la main** par le modèle, donc facultatifs et hétérogènes |
| `settings_reference` | la référence **générée depuis le code** (profils, options, fournisseurs, exécution) | remplace toute liste recitée : c'est un bon réflexe du prompt |

Métriques comparables du banc (`benchmark.METRICS`, avec leur `MIN_DELTA`) :
`duration_s` ↓ (2 s), `pages_failed` ↓ (0,5), `urls_selected` ↑ (1), `passages`
↑ (2), `claims_verified_ratio` ↑ (0,05), `llm1_input_tokens_est` ↓ (1 000),
`provider_calls` ↓ (1).

---

## 2. Ce que l'agent sait faire aujourd'hui

| # | Capacité | Réalité |
| :-- | :-- | :-- |
| 1 | Lire l'état **effectif** avec provenance (`profil` / `surcharge` / `surcharge non appliquée` + `pending`), bornes, éditabilité, clés code-only | `effective_config()` — solide |
| 2 | Lire la référence générée depuis le code | `settings_reference(section)` |
| 3 | Lire les dernières recherches et les agrégats (médiane, p90, taux d'échec de page, part d'affirmations vérifiées, appels par fournisseur, routes de sélection, raisons de rejet, second tour) | `recent_searches`, `search_metrics` |
| 4 | Voir l'état des fournisseurs sans jamais voir une clé (`configured` / `available`) | `_provider_states` |
| 5 | Proposer un diff chiffré avec avertissements (multi-leviers, coût, deadline raccourcie, contexte élargi sans citations) | `propose_config_change` |
| 6 | Appliquer **un** changement par le chemin validé, avec sauvegarde et relecture | `apply_config_change` |
| 7 | Revenir en arrière, en refusant d'écraser le travail de quelqu'un d'autre | `rollback_config_change` |
| 8 | Gérer un jeu de cas de référence (livrés + réels) | `benchmark_cases`, `add_benchmark_case` |
| 9 | Exécuter un banc borné (temps **et** appels), reprenable | `run_benchmark`, `start_index` |
| 10 | Comparer deux bancs et rendre **gain / régression / non concluant** avec dispersion | `compare_benchmarks` |
| 11 | Lire le signal humain (nombre d'avis, part de 👍, ids mal notés) | `search_metrics().feedback` |
| 12 | Sauver, lister, charger, comparer, supprimer (réversible) des runs | `save_run` … `delete_run` |
| 13 | Faire de la recherche réelle avec la même surface qu'un client MCP externe | toolbox MCP |
| 14 | Dire où un changement prend effet (immédiat vs relance du serveur autonome) | `effective_config().deployment` |
| 15 | Terminer par un contrat de réponse en 5 points (observé, exécuté, preuves, non vérifié, geste humain) | prompt § Contrat de réponse |

C'est déjà un agent **honnête**. Ce qui lui manque n'est pas la prudence : c'est
la **matière première pour choisir où frapper et quelle valeur essayer**.

---

## 3. Ce qui le fait « essayer au hasard » — diagnostic

Les onze points ci-dessous sont ordonnés par effet sur la qualité de ses
décisions. Les trois premiers expliquent à eux seuls l'essentiel du hasard.

**D1 — La seule métrique de qualité est un proxy faible.**
`claims_verified_ratio` mesure la **cohérence avec les sources**, pas l'utilité :
une réponse parfaitement sourcée peut être hors sujet (c'est écrit noir sur blanc
dans `feedback.py`). `passages` ↑ et `urls_selected` ↑ sont des **moyens**, pas
des fins : les augmenter peut dégrader la synthèse en noyant sum_LLM. Résultat :
l'agent optimise des variables corrélées, et son verdict « gain » porte souvent
sur la métrique la plus facile (durée, pages en échec), pas sur la réponse.

**D2 — Aucune attribution : le journal décrit, il ne diagnostique pas.**
`stages` donne `search / select / scrape / synthesis` en secondes ;
`selection.route` dit si la présélection a été faite par le modèle ou par les
règles ; `counts.pages_failed`, `engines_failed`, `rejected_reasons`,
`errors[].stage` nomment les pannes. **Aucun outil ne relie ces chiffres à un
levier.** L'agent doit donc deviner, et le prompt lui donne une table de
correspondance en prose (« peu de candidats → fournisseurs… ») sans seuils, sans
comparaison à une référence, sans contre-indication. C'est là que naît le
hasard : deux agents lisant la même trace peuvent proposer `max_urls` et
`results_per_query`.

**D3 — Aucune mémoire des expériences.**
`config_history/` contient **chaque** application avec son diff, sa raison, la
relecture et les empreintes — mais rien ne relie une application à un **résultat
de banc**. `benchmarks/*.json` contient chaque exécution avec ses empreintes —
mais rien ne la relie à un changement. `compare_benchmarks` produit un verdict
qui **n'est jamais enregistré** ailleurs que dans la réponse du modèle et, au
mieux, dans un `save_run` manuel. Conséquence directe : le même essai peut être
refait indéfiniment, et la valeur choisie (10 ? 12 ? 20 ?) ne s'appuie sur aucun
antécédent.

**D4 — Aucune puissance annoncée.** `benchmark.compare` calcule l'écart et la
dispersion, mais l'agent ne sait **pas avant** de lancer un banc s'il pourra
conclure. Avec 5 cas × 2 répétitions et un MAD de 1,1 passage, l'effet détectable
est ≈ 2,2 passages : proposer `max_urls 8 → 9` ne peut structurellement pas être
concluant. Le prompt dit « non concluant est une réponse valable », ce qui sauve
l'honnêteté mais pas l'efficacité : l'agent consomme des bancs pour rien.

**D5 — Pas de stratification.** `compare` agrège par métrique sur les cas
partagés (médiane des deltas par cas). Une hausse sur `it` et une baisse sur
`actualite` s'annulent ou produisent « régression » globale, sans dire **où**.
Pour un levier comme `max_urls` ou `use_llm2`, c'est exactement l'information
qui manque pour décider.

**D6 — Le budget d'outils (6 tours) ne contient pas le cycle.** Le cycle nominal
en demande 7 à 9. L'agent est donc conduit à abréger : sauter la ligne de base,
comparer de mémoire, ou appliquer sans banc. C'est un biais **structurel** vers
le hasard, et il est invisible dans le prompt.

**D7 — Le banc ne se nourrit pas de l'usage réel.**
a) Le journal n'a pas de brief (choix de confidentialité, bon) et le feedback
non plus : l'agent voit `bad_search_ids` mais **ne peut pas** transformer un 👎
en cas de banc, alors que le prompt le lui recommande. Il faut que l'humain
colle la question.
b) `feedback.record` est appelé depuis l'interface **sans** `profile` ni
`opened_sources` : `summary()['by_profile']` renvoie toujours `{"inconnu": …}` et
`with_opened_sources` vaut 0. Le prompt affirme pourtant à l'agent qu'il lit
« avis par profil ».

**D8 — Le banc ne mesure pas la mémoire.** `METRICS` n'a aucune entrée pour
`Trace.memory` (rappel, pages servies, impasses évitées), et le journal
`build_record` **n'enregistre pas** `trace.memory` du tout. Depuis que la mémoire
est une branche du pipeline, un levier mémoire (poids de fusion, budget de
rappel) est invisible à l'agent — et une régression mémoire est indistinguable
du bruit des moteurs.

**D9 — Les options de requête (~40) ne sont pas testables.** `benchmark._request`
construit `SearchOptions(lang=["fr","en"])` et un profil : ni `quota_mode`, ni
`use_reranker`, ni `strict_citations`, ni `time_range`, ni `include_domains`.
Or l'agent les utilise en client MCP, donc il peut « optimiser » en conversation
ce qu'il ne peut pas mesurer.

**D10 — Le coût n'est pas prévisible.** Le seul coût bornable est un nombre
d'appels ; l'agent ne sait pas, avant de lancer, combien d'appels et de secondes
coûtera un cas (l'historique le permettrait : `provider_calls` et `duration_s`
par profil sont dans le journal et dans les bancs).

**D11 — Trois descriptions périmées, qui induisent en erreur l'humain *et*
l'agent.** `AgentOptimisationPipeline.get_info()` annonce « It changes no
setting » alors que l'agent applique des réglages ; la docstring de
`optimizer_local_tools()` dit « les huit outils » pour **13** ; le prompt de
repli compilé (`_FALLBACK_SYSTEM_PROMPT`) est l'ancien prompt (« you cannot …
read the live configuration ») — il n'est utilisé que si le fichier manque, mais
il décrirait un agent amputé.

**D12 — Deux boucles de mesure qui ne se parlent presque pas.** Les bancs ne
portent pas l'avis humain ; les avis ne portent ni profil ni sources ; le
journal ne porte ni avis ni mémoire ; `feedback.join()` existe et **n'est appelé
par aucun outil**. `search_metrics` juxtapose deux blocs au lieu de les croiser.

---

## 4. Possibilités à faible rayon d'action

Quatre paliers, du moins risqué au plus structurant. Aucun ne change la surface
MCP publique, ni un contrat de `SearchResult`, ni un réglage par défaut : tout
est local à l'agent et à ses journaux.

### Palier A — Rendre le signal vrai (aucun effet sur la recherche)

| Action | Fichier | Risque | Effet |
| :-- | :-- | :-- | :-- |
| Enregistrer `profile` (et, si un jour l'UI les expose, `opened_sources`) dans `record_search_feedback` | `pages/brained_search.py` (`_record_feedback`), `optimizer_kit.record_search_feedback` | **nul** | `by_profile` devient vrai ; le prompt cesse de promettre un chiffre inexistant |
| Exposer `feedback.join(journal, avis)` dans `search_metrics` : « les recherches 👍 ont coûté X appels / Y s, les 👎 … » | `optimizer_kit.search_metrics` | nul | première mesure **de pertinence croisée avec le coût** |
| Ajouter `memory` au journal (`build_record`) et 2 métriques au banc (`memory_recall_ms`, `urls_from_memory`) | `trace_journal.build_record`, `benchmark.METRICS`/`_metrics` | faible (champs additifs ; les anciens bancs restent lisibles) | la branche mémoire devient optimisable et surveillable |
| Corriger les trois descriptions (D11) et la docstring « huit outils » | `brained_agents.py:1287-1301`, `optimizer_kit.py:1140` | nul | l'humain ne lit plus le contraire du comportement |
| Verdict **par catégorie** : `compare` rend, en plus du verdict global, `per_category` (même règle `max(min_delta, 2×MAD)`) | `benchmark.compare` | faible, purement additif | « gain sur it, régression sur actualité » devient dicible |
| Bouton « ajouter cette recherche au banc » à côté du 👎 (l'humain est le seul à connaître le brief) | `pages/brained_search.py` | faible | le banc se remplit de cas **réels** sans violer la règle « pas de brief dans le journal » |

### Palier B — Remplacer l'intuition par un diagnostic déterministe

C'est **la** modification qui transforme la qualité des décisions pour un coût
très faible : une **fonction pure** sur les traces, sans modèle, sans écriture.

```python
# brained_search/diagnose.py (nouveau, ~200 lignes, testable seul)
def diagnose(records, baseline=None) -> dict:
    """Classe les causes probables d'un symptôme, avec la preuve chiffrée."""
```

Règles (chacune : condition mesurée → cause → leviers **soutenus** → leviers
**contre-indiqués**), dérivées du pipeline réel :

| Symptôme mesuré (journal) | Cause la plus probable | Leviers soutenus | Contre-indiqués |
| :-- | :-- | :-- | :-- |
| `stages.search` ≈ `deadline × stage_share.search` **et** `engines_failed` > 0 | moteurs/quotas, pas le profil | langue, catégorie, fournisseur de secours, `quota_mode` | `max_urls`, `max_passages` |
| `selection.route == "rules"` ou `used_fallback` souvent (et `timeout_s` atteint) | présélection : sel_LLM muet ou en retard (modèle, preset, JSON) | modèle/preset de sel_LLM (Resources), `results_per_query` (moins de candidats ⇒ moins de jetons) | `max_urls`, `deadline_s` seule |
| `pages_failed / (pages_failed + urls_selected) > 0,3` | scraping (délais, 403, paywall) | `reserve_urls` (remplacement), concurrence de scraping (réglage d'exécution) | `max_urls` (plus de pages ⇒ plus d'échecs) |
| `rejected_reasons` dominé par le quota de sélection | trop peu de candidats retenus | `results_per_query` ↑, `max_urls` ↑ (dans la limite de la deadline) | `max_passages` |
| `passages` élevé **et** `claims_verified_ratio` bas | contexte noyé / passages trop longs pour la vérification | `max_passages` ↓, `max_passages_per_url` ↓, `max_tokens` ↓ | `max_passages` ↑ |
| `claims.total == 0` **et** `answer` vide (via `errors[stage=synthesis]`) | synthèse coupée ou modèle muet | `deadline_s` ↑, `max_tokens` ↓ (moins d'entrée), modèle de synthèse | `max_urls` ↑ |
| `deadline` proche **et** `partial_errors` non vide | budget partagé trop serré | `deadline_s` ↑, `max_urls` ↓, `reserve_urls` ↓ | `second_pass` on |
| `second_pass` exécuté **et** `first_pass.claims_verified` ≈ final | second tour inutile | `second_pass` off, `query_variants` ↓ | `deadline_s` ↑ |
| `duration_s` p90 ≫ médiane | queue de latence (fournisseur lent, retries) | `deadline_s`, fournisseur, `results_per_query` | moyenne comme seule statistique |
| `memory.recall_ms` ≈ budget **et** `hits` bas | rappel muet (D6 du rapport mémoire) | budget de rappel, embedder | interpréter « mémoire vide » |

Trois propriétés à respecter : **une preuve chiffrée par cause** (la valeur
mesurée, la référence, le seuil), **une contre-indication explicite** (c'est ce
qui empêche le tâtonnement), et **aucune proposition de valeur** (le diagnostic
dit *quel* levier et *dans quel sens* ; le choix du pas vient du palier C).

Deux ajouts qui vont avec, dans le même palier :

- **Puissance avant l'essai** : `required_repetitions(expected_delta, mad)` et le
  calcul du **MDE** (`2 × MAD`) exposés à l'agent ; refus explicite du genre
  « ce banc ne peut pas détecter un effet de 1 passage, prends 3 répétitions ou
  12 cas ». Coût : zéro écriture, un champ dans `search_metrics`.
- **Prévision de coût** : à partir de l'historique, `estimated(profile, cases,
  reps)` → appels fournisseurs et secondes attendues, comparé au plafond. Évite
  le banc interrompu (`stopped_reason: duration`) qui coûte sans conclure.

### Palier C — Donner une mémoire causale à l'agent

| Action | Support | Risque |
| :-- | :-- | :-- |
| **Registre d'effets** `saves/optimization/effects.jsonl`, écrit **automatiquement** par `apply_config_change` (ouverture) et par `compare_benchmarks` (fermeture) : `{effect_id, profile, diff, cases, reps, fingerprints avant/après, per_metric{delta, noise, verdict}, per_category, verdict, cost, human_feedback}` | `optimizer_kit` | faible : un fichier de plus, aucune écriture de réglage |
| Outil `past_experiments(profile?, setting?, category?)` : « `max_urls` sur `balanced` a été essayé 3 fois : 8→10 non concluant, 8→12 régression (durée), 8→16 régression » | idem | faible — supprime le re-test et informe **la valeur** |
| Effet **agrégé** par levier : verdict majoritaire, delta médian, nombre d'essais, dernière empreinte | idem | faible |
| **Store d'effets comme entrée du diagnostic** : `diagnose()` ordonne les leviers par (cause soutenue) × (effet historique ≤ bruit) → l'expérience suivante est la plus informative, pas la plus intuitive | `diagnose` | faible |
| **Un outil composite** `experiment(profile, changes, cases, reps, dry_run)` qui enchaîne propose → apply → banc avant → banc après → compare → **rollback automatique sur régression** et écrit l'effet | nouveau, 1 outil local | **moyen** : c'est une écriture réelle ; la garder explicite (`dry_run=true` par défaut, ou confirmation), réutiliser les garde-fous existants (`change_id`, sauvegarde, refus si coût) |
| Relever `MAX_TOOL_STEPS` **pour cet agent** (attribut de classe, ex. `tool_budget = 14`) ou exposer le cycle en un seul outil | `brained_agents.py` | faible, local, mais doit rester borné (coût des tours) |
| `compare_benchmarks` enregistre son verdict **dans** le registre d'effets et refuse un `before`/`after` d'empreintes différentes (déjà refusé pour les cas, pas pour les empreintes) | `optimizer_kit.compare_benchmarks` | faible |

### Palier D — Faire évoluer l'agent lui-même (hors ligne)

Son **prompt système** est un fichier du dépôt ; ses **outils** sont du code. Les
faire évoluer en production serait un piège (aucun diff, aucune revue, dérive
silencieuse). En revanche, la boucle hors ligne existe déjà presque entièrement :
banc + `compare` + runs + empreintes. Il ne manque qu'un **jeu d'évaluation
couvrant les cas mémoire/optimisation** et une règle de PR humaine.

| Action | Risque |
| :-- | :-- |
| Jeu d'évaluation « optimisation » : 8 à 12 scénarios (symptôme → levier attendu → verdict attendu) exécutés hors ligne | nul (fichier de test) |
| Générer des variantes du prompt de l'agent, les évaluer sur ce jeu, ne garder que celles qui passent, **diff + revue humaine** | nul en prod — c'est de la CI |
| Jamais de mutation du prompt en cours de conversation (le prompt est `@cache`) ni de commit automatique | garde-fou à écrire |

---

## 5. Transformer l'agent en agent d'optimisation évolutif — avis

### 5.1 Trois sens au mot « évolutif », à ne pas confondre

| Niveau | Ce qui évolue | État actuel | Difficulté |
| :-- | :-- | :-- | :-- |
| **1. Paramètres** | les 13 scalaires × 3 profils | boucle complète, mais aveugle (D1–D6) | faible — c'est du palier A/B |
| **2. Stratégie** | *comment* il choisit le levier, le pas, le nombre de répétitions, quand arrêter | inexistant : ni diagnostic, ni mémoire d'effets, ni puissance | moyen — palier B/C, c'est le vrai gain |
| **3. Artefact** | son prompt, ses descriptions d'outils, ses règles de diagnostic | figé dans le dépôt, jamais mesuré | moyen, mais **hors ligne seulement** |

« Agent d'optimisation évolutif » veut dire, dans ce code : **niveau 2**, avec
une trace auditable et une porte de mesure. Le niveau 3 est un bonus de CI, pas
une propriété de production.

### 5.2 Les quatre pièces qui manquent

1. **Un diagnostic déterministe** (attribution symptôme → cause → leviers, avec
   contre-indications et seuils). Sans lui, la « stratégie » reste un prompt.
2. **Un registre d'effets causal** : chaque expérience (changement × cas ×
   verdict × dispersion × coût × avis humain) écrit automatiquement, requêtable.
   C'est ce qui transforme « essayer une valeur » en « choisir la valeur que
   l'historique soutient ».
3. **Une politique d'expérience** : un levier à la fois, cas identiques, ordre
   des répétitions alterné (le drift des moteurs frappe les deux bras), MDE
   annoncé avant l'essai, arrêt après deux « non concluant » sur le même levier
   (changer de cas ou de répétitions, pas de valeur), et **jamais** deux leviers
   quand un seul suffit à expliquer le symptôme.
4. **Un garde-fou d'écriture** : aujourd'hui `change_id` + sauvegarde +
   relecture + refus de coût. Il manque **le lien entre le changement et sa
   mesure** : un changement appliqué sans banc associé devrait être signalé
   comme « non mesuré » dans `list_config_backups` — sinon la dette
   d'optimisation s'accumule en silence.

### 5.3 Architecture proposée (contenue, sans toucher au pipeline)

```
saves/optimization/
├─ search_traces.jsonl          (existant)
├─ search_feedback.jsonl        (existant, + champ profile)
├─ benchmark_cases.json         (existant, + cas réels promus depuis l'UI)
├─ benchmarks/<id>.json         (existant)
├─ config_history/vNNNN.json    (existant, + effect_id)
└─ effects.jsonl                (NOUVEAU : le registre causal)

brained_search/
├─ diagnose.py                  (NOUVEAU : fonction pure, 0 dépendance)
└─ benchmark.py                 (verdict par catégorie, métriques mémoire,
                                 required_repetitions/MDE)

ktem/optimizer_kit.py           (past_experiments, experiment, effets liés)
```

Format d'un effet (append-only, jamais réécrit) :

```json
{"effect_id":"e0042","at":"…","profile":"balanced",
 "change":{"max_urls":{"before":8,"after":10}},
 "cause_claimed":"selection_quota","cause_supported":"true",
 "cases":["it-doc","news-politique","…"],"repetitions":3,
 "fingerprints":{"before":"…","after":"…"},
 "per_metric":{"passages":{"delta":0.4,"noise":1.1,"verdict":"non concluant"},
               "duration_s":{"delta":11.2,"noise":2.0,"verdict":"regression"}},
 "per_category":{"it":"gain","actualite":"regression"},
 "verdict":"regression","cost":{"provider_calls":186,"credits":"inconnu"},
 "feedback":{"good":3,"bad":1},"rolled_back":"v0031"}
```

Ce fichier est le **seul** mécanisme qui manque pour que l'agent arrête de
tâtonner : il rend la question « quelle valeur essayer ? » répondable par des
chiffres de **son** déploiement, pas par une intuition.

### 5.4 Les pièges (chacun a déjà mordu quelqu'un)

1. **Laisser l'agent juger sans mesure.** Le résultat le plus net de la
   littérature (RBC, `Mémoire évolutive 1.md` § B) est que le jugement d'un agent
   sur sa propre mémoire fait *moins bien que pas de mémoire* (53,8 contre 54,1)
   quand un A/B randomisé fait 66,9. Ici, l'équivalent du « jugement » est
   exactement ce que le prompt interdit déjà : conclure sans
   `compare_benchmarks`. Ne jamais relâcher cette règle ; le registre d'effets
   doit exiger un banc pour écrire un verdict.
2. **Sur-apprendre à 16 cas.** Un jeu livré de 16 cas, 12 catégories, 1 à 2 cas
   par catégorie : on peut y « gagner » et dégrader l'usage réel. Règles :
   promouvoir les cas réels (bouton au 👎), ne jamais conclure sur une catégorie
   à un seul cas, et refuser une optimisation si `cases < 8`.
3. **Attribuer au levier le drift des moteurs.** SearXNG rend des résultats
   variables ; le MAD le dit, mais un bras avant/après séquentiel subit aussi la
   dérive horaire (429, CAPTCHA). Alterner l'ordre des répétitions entre les deux
   bras coûte peu et supprime l'essentiel du biais.
4. **Optimiser la métrique facile.** `duration_s` et `provider_calls` bougent
   toujours ; `claims_verified_ratio` bouge peu. Une hiérarchie explicite
   (« une régression de qualité interdit d'annoncer un gain de latence ») existe
   déjà dans `compare` (une régression ⇒ verdict global régression) — la
   conserver et l'étendre à la pertinence (avis 👍/👎).
5. **Multi-leviers.** `propose_config_change` avertit mais n'interdit pas. Pour
   un agent évolutif, l'interdiction vaut mieux : **un** levier par effet
   enregistré (sinon l'attribution est perdue, et c'est précisément le défaut
   ACE relevé dans le dossier : un Curator qui n'implémente que `ADD`).
6. **Écrire dans la configuration pour « tester ».** Un changement appliqué est
   un état réel que l'utilisateur subit. Tout essai non mesuré doit être
   rollback-é ou marqué comme dette ; un `dry_run` par défaut sur un futur outil
   `experiment` est la bonne manière.
7. **Faire muter le prompt en production.** Le prompt est un `@cache` lu au
   démarrage ; le modifier à chaud n'a aucun diff, aucune revue, et rend le
   dépôt indébogable. Évolution = CI + PR humaine.
8. **Confondre appels et crédits.** Les compteurs ne comptent que des appels : un
   « coût » en euros serait une invention. Le prompt l'écrit déjà
   (`credits: inconnu`) — à maintenir partout.

### 5.5 Ordre de construction

| Étape | Contenu | Critère de sortie |
| :-- | :-- | :-- |
| **A1** | Palier A : `profile` dans le feedback, `feedback.join` dans `search_metrics`, `memory` au journal + 2 métriques de banc, verdict par catégorie, descriptions corrigées | `search_metrics` rend un croisement avis × coût non vide ; `compare` rend `per_category` |
| **A2** | Bouton « promouvoir cette recherche dans le banc » (UI) | ≥ 5 cas réels ajoutés sans que l'agent ait besoin d'un brief |
| **B1** | `diagnose.py` (fonction pure) + outil `diagnose(limit)` ; MDE et `required_repetitions` exposés ; prévision de coût | sur 20 traces réelles, le diagnostic cite ≥ 80 % des causes que l'humain reconnaît, avec la preuve chiffrée |
| **C1** | `effects.jsonl` écrit par `apply_config_change` + `compare_benchmarks`, `past_experiments`, effet → prochaine expérience | deux expériences consécutives ne testent jamais la même valeur deux fois |
| **C2** | `experiment(dry_run)` composite + budget d'outils de cet agent relevé | un cycle complet tient dans **un** message ; régression ⇒ rollback automatique et effet marqué |
| **D1** | Jeu d'évaluation « optimisation » (scénarios) + variantes de prompt jugées hors ligne, PR humaine | un prompt candidat ne remplace l'actuel que s'il gagne sur ce jeu, diff relu |

### 5.6 Mon avis, en clair

L'agent d'optimisation est la partie la mieux **cadrée** du produit : bornes,
proposition chiffrée, `change_id`, sauvegarde, relecture, refus de coût,
rollback qui refuse d'écraser autrui, banc borné et verdict qui ose dire « non
concluant ». Ce cadre est meilleur que celui de la plupart des « auto-tuners »
que j'ai lus. Son problème n'est **pas** la sécurité, c'est **l'information** :

- il ne sait pas **où** frapper (aucune attribution : D2) ;
- il ne sait pas **quelle valeur** essayer (aucune mémoire d'effets : D3) ;
- il ne sait pas **s'il peut conclure** (aucune puissance : D4) ;
- et il n'a pas le **budget d'outils** pour faire le cycle proprement (D6).

Verdict sur la transformation en agent évolutif : **oui, mais dans l'ordre**, et
surtout **niveau 2 avant niveau 3**. Un agent qui apprend à choisir ses
expériences (diagnostic + registre d'effets + puissance) vaudra beaucoup plus
qu'un agent dont on fait évoluer le prompt : le premier rend l'optimisation
**causale**, le second rend seulement son texte un peu meilleur.

Le vrai levier sous-estimé n'est pas l'IA, c'est **le lien manquant entre un
changement et sa mesure**. Aujourd'hui ce lien est un fichier JSON de verdict
affiché dans une conversation ; il devrait être une ligne de plus dans un
registre requêtable. C'est un travail d'une centaine de lignes pour un gain de
qualité de décision supérieur à tout ce qu'un modèle plus fort apporterait.

Enfin, une réserve de produit : `1.md` demande la simplicité pour des
particuliers. Un agent d'optimisation évolutif ne doit **pas** devenir un
tableau de bord de plus : les nouveaux mécanismes restent internes (journaux,
une fonction pure, deux outils), l'humain garde **deux gestes** — activer et
valider un retour arrière — et l'agent garde **une** obligation : ne jamais
annoncer un gain sans `compare_benchmarks`.

---

## 6. Points d'entrée pour coder

| Sujet | Fichier | Repère |
| :-- | :-- | :-- |
| Prompt système de l'agent (254 l.) | `optimization-agent-system-prompt.md` | à modifier avec le registre d'effets et le diagnostic |
| Prompt de repli (obsolète) | `ktem/reasoning/brained_agents.py:87` | `_FALLBACK_SYSTEM_PROMPT` |
| Outils locaux de l'agent | `ktem/optimizer_kit.py` | `optimizer_local_tools` (13 spec., ≈1140-1500) |
| Lecture de l'état | `optimizer_kit.effective_config`, `reference` | ≈259, ≈310 |
| Mesure | `recent_searches`, `search_metrics` | ≈1330, ≈840 |
| Écriture contrôlée | `propose_config_change`, `apply_config_change`, `rollback_config_change`, `list_config_backups` | ≈492, ≈599, ≈738, ≈716 |
| Banc | `benchmark_cases`, `add_benchmark_case`, `run_benchmark`, `list_benchmarks`, `compare_benchmarks` | ≈873-1130 |
| Runs sauvegardés | `_runs_local_tools` (`brained_agents.py:1077`) | 5 outils |
| Budget d'outils | `brained_agents.py:73` (`MAX_TOOL_STEPS`) | pas de surcharge par agent |
| Journaux | `brained_search/trace_journal.py`, `feedback.py` | `build_record` (≈91), `summary` (≈151), `join` (≈191) |
| Banc (moteur) | `brained_search/benchmark.py` | `METRICS`/`MIN_DELTA` (≈185), `run` (≈370), `summarize` (≈492), `compare` (≈554) |
| Leviers et bornes | `brained_search/config.py` | `PROFILES` (≈225), `PROFILE_OVERRIDE_KEYS` (≈337) |
| Référence générée | `brained_search/settings_reference.py` | `CODE_ONLY_KEYS` (≈34), `effective_profile` (≈452), `settings_fingerprint` (≈513) |
| Avis 👍/👎 (interface) | `ktem/pages/brained_search.py` | `_record_feedback` (≈2894) |
| Tests | `ktem_tests/test_optimizer_config_writes.py` (9), `test_brained_agents.py` (26), `brained_search/tests/test_benchmark*.py` | 35 passés (5,6 s) |

```bash
THEFLOW_SETTINGS_MODULE=flowsettings .venv/bin/python -m pytest libs/ktem/ktem_tests -q
THEFLOW_SETTINGS_MODULE=flowsettings .venv/bin/python -m pytest libs/brained_search/tests -q   # 1247
```

---

## 7. Ce qui reste à vérifier avant de conclure

- Aucun cycle d'optimisation n'a été exécuté de bout en bout : le nombre réel de
  tours consommés (D6) est estimé par lecture du cycle nominal, pas mesuré.
- `benchmark.run` appelle `research_sync`, donc **une boucle asyncio par cas** :
  le coût de ce choix sur un banc de 10 cas n'a pas été mesuré.
- La valeur de `claims_verified_ratio` comme proxy de qualité n'a jamais été
  confrontée aux avis 👍/👎 (`feedback.join` existe, n'est pas exploité).
- Le diagnostic proposé (§ 4, palier B) est dérivé du pipeline réel mais n'a pas
  été validé sur des traces réelles : c'est la première chose à éprouver avec
  vingt lignes de journal et un œil humain.
