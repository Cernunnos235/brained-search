# 13 — Avancement de l'implémentation « mémoire » (V1)

**Date : 2026-12-10.** Codage de la feuille de route `12.md` (11c corrigée).
Branche `feat/providers-ui`. Sauvegardes préalables : commit `98d195c`
(« chore: sauvegarde avant la fonctionnalité Mémoire ») + zip
`/home/pierre/brained-search4-backup-20261210-1149.zip` (48 Mo).

## 1. État : les 6 étapes sont codées, tests verts

| Étape (12.md) | État | Où |
| :-- | :-- | :-- |
| 1. Contrat figé + config | **fait** | `memory_freshness.py`, `config.py`, `pyproject.toml` (numpy explicite), `.env.example` |
| 2. Socle SQLite (FTS5 + vecteurs optionnels) | **fait** | `memory_store.py` |
| 3. Worker threadé d'écriture + admission | **fait** | `memory_writer.py` |
| 4. Court-circuit scraping + branche mémoire dans `_retrieve()` | **fait** | `orchestrator.py` |
| 5. 3 outils MCP | **fait** | `mcp_server.py` (`memory_recall`, `memory_save_fact`, `memory_forget`) |
| 6. Mémoire personnelle + panneau UI | **fait** | `memory_store.py` (faits), `ktem/pages/memory_settings.py`, onglet « Memory settings » |

**Vérification exécutée** : `libs/brained_search/tests/test_memory.py` —
**37 tests passés** ; suite complète `libs/brained_search/tests` :
**1189 passés, 0 échec** (60,8 s). Les deux seuls tests cassés par
l'ajout (ensembles d'outils MCP exacts dans `test_mcp_server.py`) ont été
mis à jour pour inclure les 3 outils mémoire.

## 2. Ce qui a été construit

### Noyau `brained_search` (autonome, testable sans ktem)

- **`memory_freshness.py`** — 5 classes fixes (périssable/conjoncture/
  technique/général/stable) mappées depuis les 21 catégories de
  `categories.py` (garde-fou à l'import) ; dates ISO strictes
  (`parse_iso_date` : date, datetime, année — texte libre → `None`,
  jamais deviné) ; `validity_window()` : ancrage `published_at` sinon
  `fetched_at`, TTL par classe/kind, **archive permanente** seulement
  pour général/stable + date explicite ≥ 1 an (jamais périssable/
  conjoncture/technique) ; `recency_weight` 0,1–0,2 = départage seulement.
- **`memory_store.py`** — un moteur, deux bases : `web_memory.db` et
  `personal_memory.db` (jamais ouverte si `PERSONAL_MEMORY_ENABLED=false`).
  SQLite WAL, FTS5 BM25 (`mem_id UNINDEXED`), vecteurs **optionnels** en
  blob float32 (numpy), `meta` : `schema_version`, `embed_model`,
  `embed_dim`, `vector_version` (cache RAM des vecteurs versionné — deux
  processus peuvent partager la base). Ids déterministes
  `sha256(catégorie\x00kind\x00url_canonique\x00texte_normalisé)[:24]` →
  réécriture idempotente. `urls_seen` (succès + impasses, un échec isolé
  n'est pas une impasse), purge des fenêtres expirées, plafond ~1 Go
  (expirés puis moins utilisés), faits personnels (supersession par
  fermeture de fenêtre, revue, oubli).
- **`memory_writer.py`** — worker `threading.Thread` démon +
  `queue.Queue(maxsize=256)` (drop si pleine, jamais bloquant —
  traverse les trois contextes d'exécution : boucle asyncio,
  `research_sync` Gradio, `mcp_local`). Règles d'admission : chemin avec
  synthèse → passages **cités** + entrée `synthesis` ; chemin brut
  (`fast_search`) → **top-5** final (`cited_count=0`) ; toujours
  `url_seen` (retenues + échecs). **Anti-boucle** : un passage servi par
  la mémoire (`metadata["memory"]`) n'est jamais réécrit ; RAG exclu.
  Facade `SearchMemory` (rappel fail-open, court-circuit, écriture,
  stats). `env_embedder()` pour le serveur autonome (`BRAINED_EMBED_*`).

### Intégration pipeline (`orchestrator.py`)

- Branche `web_memory` dans `_retrieve()` : rappel sur le brief (tronqué
  600 car, budget `MEMORY_RECALL_BUDGET_MS` 200 ms, fail-open) **en
  parallèle** du RAG et du Web ; souvenirs → passages `kind="web"` avec
  `metadata["memory"]`, poids de fusion réduit (`MEMORY_FUSION_WEIGHT`
  0,7) appliqué dans `_fuse_and_rerank`.
- `_scrape_web_hits()` : **zéro requête réseau pour une URL connue
  valide** (`_memory_known_pages` sert le texte déjà payé, spéculatif
  compris) ; impasses répétées (`≥2` échecs en 7 j) écartées avant la
  sélection ; `trace.memory` = compteurs (recall_ms, hits,
  urls_from_memory, impasses_skipped, wrote) — l'instrumentation en mode
  ombre demandée par Pierre.
- Écriture après réponse : `research()` → cités + synthèse ;
  `research_raw()` → top-5. Les deux alimentent `urls_seen`.

### Contrats modifiés (à savoir)

- `Trace.memory: dict` (models.py) — visible dans l'onglet
  (« Memory » dans les détails de recherche).
- `llm1.py` : passages `metadata["memory"]` balisés
  `<memory_source url=… fetched_at=… published_at=… untrusted="true">`
  (anti-injection différée, date de collecte affichée) + consigne du
  prompt sum_LLM.
- `ALL_TOOLS` MCP : + `memory_recall` (lecture seule, annotations
  read-only), `memory_save_fact` / `memory_forget` (sans annotation
  read-only) ; refus explicite et propre quand la mémoire personnelle
  est désactivée ; `settings` rend un bloc `memory` (état + stats).
- Interface passages : label « Web (memory) » pour les sources connues.

### Pont ktem + UI

- `brained_search_bridge.py` : `memory_dir` = `ktem_app_data/memory`
  (un sous-dossier **par utilisateur**), embedder = **le défaut du pool
  d'embeddings de l'app** (ONNX local 640d) — jamais un second modèle.
- `pages/memory_settings.py` + onglet **Settings → Memory settings** :
  interrupteurs (recherche ON par défaut, personnelle **OFF**), état des
  deux mémoires, revue des faits (lire/retenir/oublier/vider), oubli de
  la mémoire de recherche. Sémantique « vaut pour la session » des clés
  API (env + `clear_orchestrators()`). Aucune base n'est lue avant un
  clic de l'utilisateur identifié (construction au démarrage du serveur).

## 3. Réglages (tous documentés dans `.env.example`)

`WEB_MEMORY_ENABLED=true` · `PERSONAL_MEMORY_ENABLED=false` ·
`MEMORY_DIR` (vide = désactivée hors app ktem) · `MEMORY_USER` ·
`MEMORY_MAX_DB_BYTES` (1 Go) · `MEMORY_QUEUE_SIZE` (256) ·
`MEMORY_RECALL_K` (5) · `MEMORY_RECALL_BUDGET_MS` (200) ·
`MEMORY_RECALL_BRIEF_CHARS` (600) · `MEMORY_RAW_TOP_N` (5) ·
`MEMORY_FUSION_WEIGHT` (0,7) · `MEMORY_URL_FAIL_SKIP_COUNT` (2) ·
`MEMORY_URL_FAIL_WINDOW_S` (7 j) · `MEMORY_PURGE_INTERVAL_S` (24 h) ·
`BRAINED_EMBED_*` (serveur autonome).

## 4. Décisions prises pendant le codage (à relire)

1. **Pas de nouveau `Passage.kind`** : les souvenirs restent
   `kind="web"` + marqueur `metadata["memory"]` — moins de contrat
   cassé (`get_source`, agents, UI continuent de fonctionner), le
   marqueur porte les trois contrats (balisage sum_LLM, poids de fusion,
   anti-boucle).
2. **La « soupape » de l'amendement 11c n'est pas codée** : le rappel
   reste un scan global FTS5+RAM ; le déclencheur reste la mesure (p95
   > 50 ms sur le magasin entier, embedding du brief compris). À
   mesurer en utilisation réelle avant d'optimiser.
3. **L'archive permanente** = `valid_until = NULL` ; la purge ne la
   touche pas, le plafond disque oui (moins utilisées d'abord).
4. **Impasses** : 1 échec = panne passagère (l'URL est retentée) ;
   ≥ 2 échecs dans les 7 jours = impasse écartée de la sélection.
5. **`memory_forget` MCP** ne touche que les faits personnels : vider
   la mémoire de recherche reste un geste humain (interface).

## 5. Reste à faire (dans l'ordre)

1. **Appliquer/redémarrer** : `pkill -f "python3 app.py"` puis
   `./install.sh` puis `brained` — **non fait** (demande d'arrêt).
   `numpy` est une nouvelle dépendance explicite : `install.sh` doit la
   poser.
2. **Commettre** le travail (aucun commit depuis `98d195c` : 15 fichiers
   modifiés/créés non suivis).
3. **`4.md`** : à mettre à jour (sections mémoire : socle, worker,
  lecture, MCP, UI — l'obligation AGENTS.md reste ouverte).
4. **V1.1** (repoussé, pas supprimé) : étape « réglage par l'agent »
   (les 4 leviers + `CODE_ONLY_KEYS` — les règles de sûreté existantes
   de l'optimizer restent), liste des URL connues donnée à sel_LLM,
   soupape de performance sur mesure, extraction en tâche de fond des
   faits (confiance basse + promotion).
5. **Mesures en utilisation** : part d'URL déjà connues, scrapes
   évités, p95 du rappel, taux de mémoire périmée injectée (le seul
   chiffre qui déclencherait un retour arrière).

## 6. Tests (repères)

- Nouveau : `tests/test_memory.py` (37) — classes/fenêtres/dates,
  archive permanente, rappel lexical sans embedder, filtre de validité,
  idempotence des ids, impasses, purge, faits (supersession, revue),
  règles d'admission (cités / top-5 / anti-boucle / RAG exclu), worker
  (non-blocage, drop), court-circuit **zéro réseau** (spy sur
  `scrape_urls`), poids de fusion, balisage `<memory_source>`, outils
  MCP (liste, refus sans consentement, cycle).
- Suite `brained_search` complète : **1189/1189**.
- `ktem` (`ktem_tests`) et `kotaemon` : **non relancés** cette session
  (ktem touché : bridge, settings.py, memory_settings.py,
  brained_search.py — à relancer avant de considérer la V1 close).
