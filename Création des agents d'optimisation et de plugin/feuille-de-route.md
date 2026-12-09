# Feuille de route — agents d'optimisation et de plugins

Suivi de l'application des conseils de `agent 1 propositions.md` et
`agent 2 réponse.md`. Ce fichier est mis à jour à chaque lot de travail : il dit
ce qui est **fait et vérifié**, ce qui **reste**, et ce qui attend une décision.

Dernière mise à jour : lot 6 (voir §1.12) — brouillons avec une suite, agent
plugins économe en tours, tests de plugin isolés, coûts et rétention bornés.

## Reprise rapide (pour une nouvelle session)

- Branche `feat/plugin-creation-kit`, **rien n'est poussé**. Commits locaux :
  `9104cba` (état réel, journal, autorisation de test), `83157d7` (écriture
  contrôlée), `b7736e5` (banc d'essai), `799c00b` (signal 👍/👎), `4fc3a46`
  (validation statique, trace par racine), et le lot 6 (§1.12).
- Vérifier avant de toucher quoi que ce soit :
  `.venv/bin/python -m pytest libs/brained_search/tests libs/ktem/ktem_tests -q`
  (attendu : 1528 passed) et `.venv/bin/pre-commit run --files <modifiés>`.
- Contrainte de fond : application **pour particuliers**. Un ajout doit se
  justifier par son utilité concrète ; pas d'isolation par conteneur, pas de
  moteur de workflow.
- Prochaine étape : une première paire de bancs sur tes propres requêtes (les
  chiffres, pas la mécanique), puis 2.10 si un client externe doit voir
  `effective_config`.
- Fichiers à ouvrir d'abord : ce document (§1 et §2), puis
  `libs/ktem/ktem/optimizer_kit.py` (outils de l'agent d'optimisation),
  `libs/brained_search/brained_search/trace_journal.py` et `benchmark.py`,
  `libs/brained_search/brained_search/search_plugins/sandbox.py` (isolation des
  tests) et `libs/ktem/ktem/plugin_agent_kit.py` (kit de l'agent plugins).

## 0. Convention de statut

| Statut      | Sens                                           |
| ----------- | ---------------------------------------------- |
| ✅ fait     | codé, testé, vérifié par une commande citée    |
| 🔄 en cours | commencé, non vérifié                          |
| ⬜ à faire  | décidé, pas commencé                           |
| ❓ décision | dépend d'un choix de l'utilisateur             |
| ✋ proposé  | recommandé, mais hors périmètre pour l'instant |

---

## 1. Lots terminés

Ordre suivi : celui d'`agent 2 réponse.md` (« 1 à 3, puis 7 et 8 — sans mesure
l'agent d'optimisation travaille à l'aveugle —, puis la sécurité des plugins »).

### 1.1 Référence des réglages générée depuis le code ✅

_Conseil : agent 2 §2 (le document écrit à la main dérive), agent 1 §1 (lecture
typée et filtrée)._

- `libs/brained_search/brained_search/settings_reference.py` : catalogue des
  réglages lu dans `PROFILES`, `PROFILE_OVERRIDE_KEYS` et `SearchOptions`
  (nom, type, bornes, défaut, effet, coût, fournisseur, variable
  d'environnement), rendu Markdown, provenance par profil, empreintes
  (`settings_fingerprint`, `profile_fingerprint`).
- `docs/reglages-reference.md` : fichier **généré**
  (`python scripts/generate_settings_reference.py`, `--check` pour la CI).
- Test de dérive : `libs/brained_search/tests/test_settings_reference.py`
  échoue si le fichier commité ne correspond plus au code, si une clé de profil
  n'a pas d'effet documenté, si un champ de `SearchOptions` n'est pas décrit, ou
  si une valeur secrète était rendue.
- Les clés réservées au code (`stage_caps`, `stage_share`, `locks`) sont
  **nommées et marquées non modifiables** au lieu d'être absentes — agent 2 §5.

### 1.2 Configuration effective lisible par l'agent ✅

_Conseil : agent 1 §1, agent 2 §4._

- `libs/ktem/ktem/optimizer_kit.py` → `effective_config()` : pour chaque profil,
  valeur effective + **provenance** (`profil` / `surcharge` de `profiles.json`),
  bornes, modifiabilité ; `code_only` ; options de requête ; réglages
  d'exécution ; **état de chaque fournisseur** `configured` / `available` ;
  `quota_mode` ; chemin du journal ; empreintes `settings_fingerprint` et
  `config_fingerprint` (cette dernière existait déjà dans le pont).
- **Aucune clé n'est rendue** : un test vérifie qu'une variable d'environnement
  secrète positionnée n'apparaît nulle part dans la sortie.
- Outil `settings_reference(section)` : la même référence, filtrée.
- Branchés dans `AgentOptimisationPipeline._local_tools`
  (`libs/ktem/ktem/reasoning/brained_agents.py`), donc **locaux** : la surface
  publique de l'endpoint MCP est inchangée.

### 1.3 Journal des recherches (la mesure qui manquait) ✅

_Conseil : agent 2 §7 (trace perdue), agent 1 §5–§6._

- `libs/brained_search/brained_search/trace_journal.py` : une ligne compacte par
  recherche, fichier JSONL **borné** (400 lignes, rotation), écriture tolérante
  aux pannes (une recherche n'échoue jamais parce que son journal est
  illisible), lecture `records()` / `summary()` (min, médiane, p90, max).
- Contenu : profil, empreinte de config, `quota_mode`, langues, catégories,
  durée totale et **par étape**, fournisseurs, **appels par fournisseur**,
  compteurs (requêtes, URL retenues / rejetées / de réserve, pages en échec,
  moteurs en échec, passages, manques), répartition des affirmations
  (`verified` / `unverified` / `uncheckable` / `not_checked`), erreurs partielles
  bornées, `second_pass`.
- **Aucun contenu** : ni brief, ni extrait, ni réponse, ni affirmation.
- **Les deux tours sont séparés** (`first_pass` / `second_pass`) : la seconde
  synthèse écrasait la trace du premier tour, donc on ne pouvait pas savoir si
  le second tour avait apporté quelque chose — agent 1 §6.
- Branché dans `orchestrator.research` **et** `research_raw`, activé par
  `brained_search_bridge.build_orchestrator` sur
  `saves/optimization/search_traces.jsonl`.
- Tests : `libs/brained_search/tests/test_trace_journal.py` (écriture réelle par
  une recherche, absence de contenu, bornage, ligne corrompue) et
  `ktem_tests/test_brained_agents.py` (les outils de l'agent lisent le journal).

### 1.4 Compteurs d'appels par fournisseur ✅

_Conseil : agent 2 §8 (aucun compteur local pour les fournisseurs facturés),
agent 1 §4._

- `libs/brained_search/brained_search/usage.py` : compteurs en mémoire par
  fournisseur (appels, échecs, durée cumulée), `snapshot()` / `delta()`.
- Posés **une seule fois** dans `SearchProvider.__init_subclass__`
  (`providers/base.py`) : toute sous-classe qui définit `search` est comptée,
  y compris un fournisseur de plugin — aucun site d'appel à instrumenter, donc
  aucun oubli possible.
- Le journal porte l'écart avant/après **de la recherche** (pas le cumul du
  processus).
- Limite assumée : compteurs du processus, remis à zéro au redémarrage ; ils
  n'attribuent pas encore un **coût** (crédits) mais un **nombre d'appels**.

### 1.5 Agent d'optimisation : prompt et outils de mesure ✅

_Conseil : agent 1 §2–§3, §10 ; agent 2 §14 (contrat de réponse)._

- `optimization-agent-system-prompt.md` réécrit : l'ancienne phrase « you cannot
  read the live configuration » était devenue fausse. Le prompt impose
  désormais : lire `effective_config` avant de conseiller, lire la référence
  générée plutôt que citer une liste, établir la ligne de base avec
  `search_metrics` **sans rien changer**, relier symptôme et levier, un seul
  levier par expérience, conclure **gain / régression / non concluant**,
  comparer uniquement des empreintes identiques, écrire « coût inconnu » sans
  compteur, et terminer par le **contrat de réponse** en cinq points
  (observé / exécuté ou modifié / preuves / non vérifié / action humaine).
- Nouveaux outils : `recent_searches(limit)`, `search_metrics(limit)`.

### 1.6 Agent plugins : autorisation de test hors conversation ✅

_Conseil : agent 2 §17 et §16 (priorité sécurité), agent 1 §1 du volet plugins
(« `confirmed=True` ne prouve rien »). C'était la priorité absolue des deux
documents._

- `libs/ktem/ktem/utils/plugins.py` : `issue_test_authorization()` et
  `consume_test_authorization()`. Le jeton est tiré par `secrets.token_hex(16)`,
  **lié à la racine résolue, au nom, à l'empreinte des fichiers effectivement
  chargés et aux paramètres exacts du test** (brief, ensembles, langues),
  **usage unique**, **expire en 15 minutes**, et il est **révoqué si les
  fichiers changent** (empreinte différente).
- `libs/ktem/ktem/plugin_agent_kit.py` : `test_plugin` exige `authorization`
  (chaîne) au lieu de `confirmed` (booléen) — un booléen écrit par le modèle ne
  prouve rien. Le message de refus dit quoi faire.
- `libs/ktem/ktem/pages/resources/__init__.py` : bouton **« Autoriser un test
  par l'agent »** dans _Valider et tester_, qui affiche le jeton à coller dans
  la conversation (avec l'état du test et l'expiration).
- `plugin-agent-system-prompt.md` : la boucle de travail décrit le geste
  (paramètres exacts → jeton → `test_plugin`), distingue validation / test
  réussi / test échoué / `stale`, et ajoute le contrat de réponse en cinq points.
- Tests : `ktem_tests/test_plugin_test_authorization.py` (jeton inconnu,
  fabriqué, paramètres différents, fichiers modifiés, expiré, réutilisé, refus
  du kit, test réussi avec un vrai jeton) et
  `ktem_tests/test_resources_plugins_zone.py` (seule l'interface délivre le
  jeton).

### 1.7 Cycle d'écriture contrôlée des réglages (lot 2, option C) ✅

_Décision : « écriture autonome » — l'agent applique lui-même un changement de
profil, sans jeton par modification, mais chaque garde-fou de la feuille de
route est conservé._

- `libs/ktem/ktem/optimizer_kit.py` : `propose_config_change` (diff chiffré,
  bornes, avertissements, `change_id` lié à l'empreinte de configuration,
  **aucune écriture**), `apply_config_change` (application par
  `bridge.save_profile_settings`, donc bornes et types revalidés par
  `config.apply_profile_overrides`), `list_config_backups`,
  `rollback_config_change`.
- **Garde-fous** : seules les clés de `PROFILE_OVERRIDE_KEYS` passent
  (`stage_caps`/`stage_share`/`locks` refusés) ; booléen strict (`"false"` n'est
  plus vrai) ; `change_id` périmé refusé (quelqu'un a changé les réglages
  entre-temps) ; hausse d'appels fournisseurs refusée quand un fournisseur
  facturé est configuré, sauf `accept_cost_increase` explicite ; sauvegarde
  versionnée dans `saves/optimization/config_history/` **avant** écriture ;
  relecture de la valeur obtenue (`reread.matched`) ; retour arrière refusé si
  le fichier de réglages a changé depuis la dernière action connue (`force`
  seulement sur demande explicite de l'utilisateur).
- Ce qui **reste** hors de son pouvoir, volontairement : activer un fournisseur
  payant, écrire `.env`, modifier un plugin, toucher `stage_caps`/`locks`.
- `effective_config` distingue désormais une surcharge **appliquée**
  (`source: surcharge`) d'une valeur écrite dans le fichier mais pas encore
  relue (`source: surcharge non appliquée`, avec `pending`) : l'agent ne peut
  plus présenter une valeur en attente comme effective.
- Prompt : section « Changer un réglage (écriture contrôlée) » — `save_run`
  avant, un levier par application, `reread` lu, verdict, `rollback` en cas de
  régression.
- Tests : `libs/ktem/ktem_tests/test_optimizer_config_writes.py` (bornes,
  verrous, booléen, application relue, sauvegarde, `change_id` périmé, coût,
  rollback, refus d'écraser une modification concurrente).

### 1.9 Banc d'essai de la recherche (lot 3, item 2.2) ✅

_Conseil : agent 1 §3 (banc avant tout réglage), agent 2 §11–§12 (jeu de
requêtes par catégorie, un changement à la fois, plusieurs passages, seuil fixé
à l'avance)._

- `libs/brained_search/brained_search/benchmark.py` : 16 cas livrés (it,
  actualité, juridique, académique, documents internes, mixte, ambigu,
  multilingue, factuel, analyse), complétés par
  `saves/optimization/benchmark_cases.json` ; un cas du fichier **remplace**
  celui du jeu livré de même identifiant, il ne le supprime pas.
- `run()` : cas × répétitions sur l'orchestrateur **réel**, budget de temps
  vérifié **entre** les recherches, exécution partielle enregistrée et
  **reprenable** (`start_index`) ; un cas en erreur n'arrête pas le banc ;
  compteurs de fournisseurs relevés autour de chaque cas (coût attribuable).
- `summarize()` / `compare()` : médiane, p90 et dispersion (MAD) ; une métrique
  ne conclut que si l'écart dépasse son **minimum utile** (2 s, 1 URL, 0,05 de
  taux vérifié…) **et** deux fois la dispersion observée ; une seule régression
  interdit un gain global ; deux bancs aux cas différents sont déclarés non
  comparables ; « **non concluant** » est un verdict de première classe.
- Outils de l'agent : `benchmark_cases`, `add_benchmark_case`, `run_benchmark`
  (≤ 20 cas, ≤ 3 répétitions, ≤ 600 s), `list_benchmarks`, `compare_benchmarks`.
  Le banc a besoin de l'application : elle est posée au moment où l'agent
  construit ses outils (`optimizer_kit.use_app`).
- Prompt : section « Banc d'essai (la preuve, pas la proxy) » — mêmes cas avant
  et après, au moins deux répétitions, jamais de « c'est meilleur » sans
  `compare_benchmarks`.
- Tests : `libs/brained_search/tests/test_benchmark.py` (unicité des cas,
  fichier utilisateur, exécution bornée et reprise, cas en erreur, agrégats,
  gain, non concluant, régression, refus de comparaison, bornes des outils).

### 1.10 Signal de l'utilisateur 👍/👎 (lot 4, item 2.3) ✅

_Conseil : agent 2 §10 (le taux de citations vérifiées ne mesure pas la
pertinence ; il faut un signal utilisateur), agent 1 §4._

- `libs/brained_search/brained_search/feedback.py` : journal borné
  `saves/optimization/search_feedback.jsonl`, une entrée par avis
  (`search_id`, `verdict`, sources ouvertes, commentaire court, profil),
  rotation, lecture tolérante aux lignes corrompues, `summary()` (compteurs,
  taux, par profil, `bad_search_ids`) et `join()` qui rapproche les avis des
  recherches journalisées par `search_id`.
- **Geste humain** : deux boutons « 👍 Utile » / « 👎 Pas utile » sous la
  réponse de l'onglet « Unified search », plus un commentaire facultatif. Le
  `search_id` de la dernière recherche est porté par un `gr.State` (19e
  sortie de « Run search »), donc l'avis se rattache sans recopie. **Aucun outil
  de l'agent n'écrit un avis** — même raison qui interdit `confirmed=True` pour
  un test de plugin : un modèle ne s'attribue pas un 👍.
- `optimizer_kit.search_metrics()` porte désormais un bloc `feedback` (avis,
  part de 👍, par profil, recherches mal notées) : l'agent lit le signal sans
  pouvoir le produire.
- Prompt : section « Signal de l'utilisateur (👍/👎) » — une recherche mal notée
  est le meilleur candidat au banc, un 👍 n'est pas une preuve de gain, et une
  baisse du taux de 👍 est une régression même si la latence s'améliore.
- Tests : `libs/brained_search/tests/test_feedback.py` (rattachement, refus,
  rotation, agrégats, jointure) et
  `ktem_tests/test_brained_search_feedback.py` (boutons de l'onglet,
  rattachement au `search_id`, métriques, absence d'outil d'écriture).

### 1.11 Validation statique et trace de test par racine (lot 5, items 2.4 et 2.5) ✅

_Conseil : agent 1 §3 et agent 2 §19 (renforcer la validation **sans** prétendre
prouver un import), agent 1 §6 / agent 2 §6 (trace par racine)._

- `validate_plugin` fait trois contrôles de plus, par AST et sans jamais
  importer : `search` présent dans la classe et **`async def`**, appels
  interdits (`eval`, `exec`, `compile`, `__import__`, `open`, `os.system`,
  `os.popen`, `subprocess.*`) refusés avec le numéro de ligne, et un simple
  **avertissement** quand aucune `PluginOutput` n'est construite.
- Ce qui n'est **pas** vérifié, volontairement : la disponibilité d'un import
  et le comportement. Un test le fixe explicitement — un plugin qui importe une
  librairie absente valide quand même, et c'est le test qui tranche (limite
  relevée par l'agent 2 contre la proposition de l'agent 1).
- Trace de test : `plugin_test_record(name, root)` et `plugin_test_state`
  comparent la **racine** enregistrée. Deux racines contenant un plugin de même
  nom ne se présentent plus mutuellement comme « testé » : la seconde affiche
  `never`. La trace reste indexée par nom (fichier lisible, appels existants
  inchangés), la vérification se fait à la lecture.
- Prompt de l'agent plugins mis à jour (ce que `validate_plugin` couvre, et ce
  qu'il ne prouve pas).

### 1.12 Lot 6 — brouillons avec une suite, agent économe, tests isolés, coûts bornés (items 2.6 à 2.9) ✅

_Conseils : agent 1 §7 (brouillons orphelins, séparation des dossiers), agent 1
§2 (économie des tours), agent 2 §16 / agent 1 §P2 (isolation des tests),
agent 1 §P1 sécurité (plafonds de coût, `delete_run`, hébergé vs autonome)._

**2.6 Brouillons — décision : les garder et leur donner une suite.**

- Un brouillon s'écrit désormais dans `saves/plugin_drafts/<nom>.json`, **hors**
  de la racine des plugins (`saves/plugins/<nom>/`) : un fichier de brouillon ne
  cohabite plus avec les dossiers qui pilotent l'application. Les brouillons
  écrits par une version précédente restent listés (`legacy: true`) et lisibles ;
  l'enregistrement du même nom passe au nouveau dossier.
- Chemin contrôlé **brouillon → création désactivée → validation** :
  `install_plugin_draft(name, root)` charge la définition, la réinstalle par
  `create_url_plugin` (mêmes validations d'URL, de nom et de manifeste),
  refuse d'écraser un dossier existant, et rend la validation statique avec
  l'état du test. Bouton **« Installer ce brouillon (désactivé) »** dans
  _Créer un plugin depuis une URL_ ; le brouillon n'est ni consommé ni supprimé.
- Côté agent : **aucun outil de brouillon ajouté**, volontairement. Son parcours
  est créer → valider → tester ; un brouillon est un geste d'interface, et la
  création par l'agent est déjà désactivée + validée en un appel.
- Tests : `ktem_tests/test_plugin_drafts.py` (séparation des dossiers, relecture
  d'un ancien brouillon, installation désactivée, refus d'écraser, brouillon
  sans URL, bouton de l'onglet).

**2.7 Économie des tours de l'agent plugins (budget inchangé).**

- `create_plugin` et `create_url_plugin` rendent maintenant le **squelette
  utile** : les quatre fichiers créés (bornés) et la validation statique. Le
  modèle n'a plus besoin de `plugin_template` puis `read_plugin_file` puis
  `validate_plugin` pour voir son point de départ.
- `read_plugin_file` accepte `filenames` : une seule lecture pour corriger
  (`plugin.py` + `manifest.json`), donc un tour au lieu de deux.
- `test_plugin` fait la **validation implicite** avant de consommer le jeton :
  validation en échec ⇒ aucun code exécuté, jeton **non consommé** (il reste
  valable pour les mêmes fichiers et paramètres).
- Prompt : phrase de plan court avant la première écriture, `list_plugins` une
  seule fois, pas de `validate_plugin` de confort entre l'écriture et le test,
  parcours nominal annoncé en six tours.
- `MAX_TOOL_STEPS` reste **6**, et un test le fige : il ne bougera qu'après une
  mesure du nombre réel d'allers-retours (le parcours ci-dessus tient dans le
  budget).
- Tests : `ktem_tests/test_plugin_test_authorization.py` (squelette rendu avec
  sa validation, lecture groupée, refus par validation sans consommer le jeton)
  et `ktem_tests/test_brained_agents.py` (prompt et budget).

**2.8 Isolation des tests de plugin — décision : sous-processus, pas de conteneur.**

- `libs/brained_search/brained_search/search_plugins/sandbox.py` : l'essai
  tourne dans un **sous-processus** (`sys.executable -I`), avec une requête JSON
  sur l'entrée standard et un rapport JSON en sortie (borné à 200 000 octets).
  L'enfant rend **le même rapport** que le chemin en processus, plus un bloc
  `sandbox` (isolé, réseau, processus tué, code de sortie).
- **Environnement vidé** : `PATH`, locale, `TMPDIR`/`HOME` (un dossier jetable)
  et rien d'autre — ni clé, ni `.env`, ni `BRAINED_*`.
- **Réseau coupé** sauf déclaration : le manifeste porte un champ `network`
  (défaut `false`). Les gabarits `fetch` et les plugins créés depuis une URL
  déclarent `network: true` (ils lisent des pages par `services.fetch_url`).
  Réseau autorisé ou non, `os.system`, `os.popen`, `os.exec*` et
  `subprocess.Popen` sont refusés dans l'enfant.
- **Délai réel** : au-delà du délai du plugin (+ 3 s de marge de démarrage) le
  processus est **tué** (`killed: true`). Un plugin bloqué à l'import est tué ;
  un `search` qui bloque laisse son fil derrière lui, mais dans un processus qui
  sort — donc plus jamais dans celui de l'application.
- **Sorties bornées** : rapport tronqué côté enfant, lecture plafonnée côté
  parent ; un JSON illisible devient un échec nommé, pas une exception.
- Le test de l'interface et celui de l'agent passent **toujours** par le bac à
  sable (`isolate=True` dans `ktem.utils.plugins.test_plugin`), même quand
  l'application fournit des services : le bac à sable reconstruit les services
  par défaut (`fetch_url` gardé, sans clé). Le pipeline, lui, garde le chemin en
  processus et son rapport le dit (`sandbox.isolated: false`).
- `validate_plugin` avertit désormais quand `plugin.py` importe un module réseau
  sans que le manifeste déclare `network`, et quand la clé `network` est absente
  (un ancien plugin de page doit l'ajouter pour être testable réseau ouvert).
- Tests : `brained_search/tests/test_plugin_sandbox.py` (pid différent donc
  processus séparé, environnement sans secret, `HOME` jetable, réseau coupé puis
  autorisé, blocage tué au délai, processus interdit, rapport borné, lecture du
  champ `network`, gabarits et plugin URL, chemin en processus annoncé) et
  `ktem_tests/test_resources_plugins_zone.py` (l'onglet isole toujours).

**2.9 Rétention, coût et hôtes.**

- **Plafond de coût explicite** : `benchmark.run(..., max_provider_calls)` compte
  les appels aux fournisseurs après chaque cas et **s'arrête** au plafond
  (`stopped_reason: "provider_calls"`, exécution partielle reprenable). L'outil
  `run_benchmark` expose `max_provider_calls` (1 à 1000, défaut 200) et rend un
  bloc `cost` : appels comptés, plafond appliqué, `credits: "inconnu"` — les
  compteurs comptent des appels, pas des crédits.
- **Confirmation avant `delete_run`** : la signature devient
  `delete_run(name, confirm_name)` ; sans le nom **répété**, rien n'est
  supprimé. Le fichier est **déplacé** dans `saves/optimization/deleted/` (le
  résultat donne le chemin et la façon de le restaurer) : la suppression est
  réversible, et c'est dit au modèle.
- **Hébergé vs autonome** : `effective_config().deployment` nomme les deux
  hôtes, ce qui prend effet **sans redémarrage** (profils et surcharges,
  catégories, fichiers d'un plugin de pipeline) et ce qui exige une **relance**
  (variables d'environnement et `.env`, liste des outils MCP et outils
  `plugin_<nom>`, serveur autonome), avec les fichiers partagés. Le prompt en
  fait une section : un changement n'est jamais présenté comme actif pour un
  client MCP externe sans ce redémarrage.
- Tests : `brained_search/tests/test_benchmark.py` (arrêt au plafond,
  `summarize` qui porte la raison, absence de plafond) et
  `ktem_tests/test_brained_agents.py` (bloc `deployment`, suppression refusée
  sans nom répété puis réversible, prompt qui nomme les trois règles).

### 1.8 Changements de comportement à connaître

- **Rupture** : `test_plugin` n'accepte plus `confirmed`. Un client qui
  l'envoyait reçoit un refus explicite (`authorization` requis). Les tests
  existants ont été mis à jour.
- `pyproject.toml` : `formule` et `relie` ajoutés à `ignore-words-list` de
  codespell (mots français des prompts, pas des fautes anglaises).
- Nouveau journal sur disque : `saves/optimization/search_traces.jsonl`
  (créé à la première recherche).

Lot 6 (§1.12) :

- **Brouillons déplacés** : `saves/plugin_drafts/<nom>.json` (au lieu de
  `saves/plugins/<nom>.json`). Les anciens fichiers restent lus et listés
  (`legacy: true`) ; l'enregistrement d'un nom déjà pris passe au nouveau
  dossier.
- **Rupture** : `delete_run` exige `confirm_name` (le nom répété) et **déplace**
  le run dans `saves/optimization/deleted/` au lieu de l'effacer.
- **Rupture** : un essai de plugin s'exécute dans un sous-processus isolé par
  défaut (`loader.test_plugin`). Un appelant qui passe un objet `plugin` ou des
  `services` garde le chemin en processus, et `isolate=False` le force.
  Conséquence pratique : les services de l'application ne traversent pas la
  frontière du processus (le bac à sable reconstruit `fetch_url`, sans clé), et
  les tests qui simulent un service doivent demander `isolate=False`.
- **Nouveau champ de manifeste** `network` (défaut `false`) : sans lui, le test
  s'exécute réseau coupé. Les plugins créés avant ce lot n'ont pas la clé — un
  plugin de page doit ajouter `"network": true` pour être testable réseau
  ouvert ; `validate_plugin` le signale.
- `MAX_TOOL_STEPS` ne change pas (6) : l'économie de tours passe par les outils,
  pas par le budget.
- Un essai de plugin coûte désormais le démarrage d'un interpréteur (quelques
  dixièmes de seconde) : la suite de tests de l'onglet passe de ~4 s à ~18 s.

---

## 2. Lot 6 — reste à faire, dans l'ordre conseillé

| #    | Élément                                                                                                                                                                                                                                                        | Source                      | Statut |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- | ------ |
| 2.1  | **Cycle d'application sûr des réglages** — _fait au lot 2, option « écriture autonome »_ : diff chiffré → application validée → sauvegarde versionnée → relecture → rollback, `change_id` périmé refusé, hausse de coût soumise à accord explicite (voir §1.7) | agent 2 §13, agent 1 §9     | ✅     |
| 2.2  | **Banc d'essai de requêtes** — _fait au lot 3_ : 16 cas livrés complétés par les tiens, exécution bornée et reprenable, agrégats médiane/p90/MAD, verdict gain / régression / **non concluant** (voir §1.9)                                                    | agent 1 §3, agent 2 §11–§12 | ✅     |
| 2.3  | **Signal utilisateur** — _fait au lot 4_ : boutons 👍/👎 dans l'onglet, journal borné, jointure par `search_id`, bloc `feedback` dans `search_metrics`, aucun outil d'écriture pour l'agent (voir §1.10)                                                       | agent 2 §10, agent 1 §4     | ✅     |
| 2.4  | **Validation statique renforcée** — _fait au lot 5_ : `search` asynchrone, appels interdits refusés, doute si aucune `PluginOutput` ; les imports ne sont pas jugés (le test tranche) (voir §1.11)                                                             | agent 1 §3, agent 2 §19     | ✅     |
| 2.5  | **Trace de test par racine** — _fait au lot 5_ : `plugin_test_record(name, root)` compare la racine ; deux racines de même nom ne partagent plus un verdict (voir §1.11)                                                                                       | agent 1 §6, agent 2 §6      | ✅     |
| 2.6  | **Brouillons orphelins** — _fait au lot 6, décision « garder + chemin contrôlé »_ : `saves/plugin_drafts/`, `install_plugin_draft` (désactivé puis validé), bouton d'onglet, anciens brouillons lisibles (voir §1.12)                                             | agent 1 §7                  | ✅     |
| 2.7  | **Économie de tours de l'agent plugins** — _fait au lot 6_ : squelette et validation rendus par `create_plugin`, validation implicite avant test, `read_plugin_file(filenames)`, plan court ; `MAX_TOOL_STEPS` inchangé et figé (voir §1.12)                         | agent 1 §2                  | ✅     |
| 2.8  | **Isolation de l'exécution des tests** — _fait au lot 6, sous-processus (pas de conteneur)_ : environnement vidé, réseau coupé sauf `network: true`, processus enfant interdit, délai qui tue, sorties bornées (voir §1.12)                                          | agent 2 §16, agent 1 §P2    | ✅     |
| 2.9  | **Rétention/confidentialité** — _fait au lot 6_ : plafond `max_provider_calls` + bloc `cost` (`credits: inconnu`), `delete_run` confirmé et réversible, bloc `deployment` hébergé/autonome (voir §1.12)                                                              | agent 1 §P1 sécurité        | ✅     |
| 2.10 | **`effective_config` sur l'endpoint MCP** (visible d'un client externe, pas seulement de l'agent du chat)                                                                                                                                                      | agent 2 §4                  | ✋     |

---

## 3. Décisions qui t'attendent

1. ~~L'agent d'optimisation en lecture seule ou cycle d'écriture ?~~ **Tranché :
   écriture autonome** (lot 2, §1.7). L'agent applique lui-même un changement de
   profil, avec diff, sauvegarde, relecture et rollback ; activer un fournisseur
   payant, `.env` et les plugins restent des gestes de l'utilisateur. La
   contrepartie assumée : sans banc d'essai (2.2), il optimise sur des proxys
   (latence, échecs, appels fournisseurs, taux d'affirmations vérifiées), pas sur
   la pertinence — d'où 2.2 en tête du lot suivant.
2. **Jeton de test collé dans la conversation** (implémenté) ou **bouton
   « Autoriser et tester »** qui exécute le test dans l'interface et ne transmet
   que le verdict ? Le second est plus court pour l'utilisateur, le premier
   laisse l'agent itérer avec un jeton à la fois. Les deux respectent
   l'invariant « le modèle ne fabrique pas l'accord ».
3. **Journal** : 400 lignes, sans brief ni extrait. Cette rétention suffit-elle,
   ou faut-il un export par run ?
4. ~~Isolation des tests de plugin (2.8) : maintenant, ou plus tard ?~~
   **Tranché : maintenant**, en sous-processus (lot 6, §1.12) — pas de conteneur,
   conformément à la contrainte « application pour particuliers ». Ce qui reste
   ouvert : **le réseau est coupé par défaut**, et un plugin de page créé avant
   ce lot doit déclarer `network: true` pour être testable réseau ouvert. Faut-il
   un bouton « autoriser le réseau pour ce test » dans l'interface plutôt que la
   clé du manifeste ?
5. **Plafond d'appels du banc** : 200 par défaut, 1000 au maximum. Ce chiffre
   est arbitraire — il borne ce qui est mesurable (des appels), pas une facture.
   Le relève-t-on quand un fournisseur facturé est configuré, ou reste-t-il fixe
   avec un message explicite quand il coupe l'exécution ?
6. **Suppression d'un run** : `confirm_name` protège d'une suppression décidée
   en passant, et le fichier va dans `deleted/`. Faut-il un outil de restauration
   dans l'agent, ou un simple bouton dans l'interface (aujourd'hui : déplacer le
   fichier à la main, comme le dit le message) ?

---

## 4. Vérifier soi-même

```bash
# depuis la racine du dépôt
.venv/bin/python -m pytest libs/brained_search/tests -q      # 1125 tests
.venv/bin/python -m pytest libs/ktem/ktem_tests -q           # 403 tests
.venv/bin/python -m pytest libs/brained_search/tests/test_benchmark.py -q  # 15 tests
.venv/bin/python -m pytest libs/brained_search/tests/test_plugin_sandbox.py -q  # 12 tests
.venv/bin/python -m pytest libs/ktem/ktem_tests/test_plugin_drafts.py -q   # 17 tests
.venv/bin/python scripts/generate_settings_reference.py --check
.venv/bin/pre-commit run --files <fichiers modifiés>
```

Les deux suites ensemble : `pytest libs/brained_search/tests libs/ktem/ktem_tests -q`
→ 1528 tests au vert après le lot 6.

Ce qui est **vérifié** par ces commandes : référence des réglages synchrone avec
le code, absence de secret dans la configuration effective et le journal,
écriture réelle du journal par une recherche (compteurs de fournisseurs
compris, deux tours séparés), bornage et robustesse du journal, autorisation de
test (inconnue, fabriquée, expirée, réutilisée, paramètres différents, fichiers
modifiés), refus du kit sans jeton, interface qui délivre le jeton, et cycle
d'écriture (clés verrouillées et hors bornes refusées, `change_id` périmé,
accord de coût, valeur relue, sauvegarde, rollback, refus d'écraser une
modification concurrente), et banc d'essai (cas uniques, fichier utilisateur,
exécution bornée et reprise, agrégats, gain / non concluant / régression, refus
de comparer deux jeux de cas différents), et signal utilisateur (rattachement
par `search_id`, refus d'un avis non rattachable, rotation, agrégats, jointure,
boutons de l'onglet, absence d'outil d'écriture côté agent).

Ce que le lot 6 ajoute à cette liste : isolation réelle de l'exécution des tests
de plugin (processus séparé, environnement vidé, réseau coupé sauf déclaration,
processus tué au délai), refus du test quand la validation statique échoue sans
consommer le jeton, squelette et validation rendus par la création, brouillon
installable en plugin désactivé, arrêt d'un banc au plafond d'appels, et
suppression d'un run confirmée et réversible.

Ce qui **n'est pas** vérifié ici : **aucun banc n'a encore été exécuté sur un
déploiement réel** — la mécanique (cas, bornes, agrégats, verdict) est testée,
les chiffres restent à produire par toi ; le coût en crédits des fournisseurs
facturés (les compteurs comptent les appels, pas des crédits, et le plafond borne
des appels) ; l'isolation n'empêche pas un plugin malveillant d'écrire dans le
dossier temporaire du bac à sable ni de consommer du CPU dans son propre
processus (il n'a ni réseau, ni secret, ni processus enfant). Autrement dit : un
réglage appliqué est prouvé **appliqué**, pas encore **meilleur** — il manque une
première paire de bancs sur tes propres requêtes.
