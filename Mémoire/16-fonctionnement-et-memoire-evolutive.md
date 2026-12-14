# 16 — Brained Search et sa mémoire : état vérifié, possibilités, avis sur la mémoire évolutive

**2026-12-12**, branche `feat/providers-ui`, tête `85280a9`. Ce document est écrit
pour un **agent de raisonnement** qui devra transformer la mémoire actuelle
(mémoire « froide » : un magasin de ce qui a déjà été payé) en **mémoire
évolutive** (une mémoire qui change ses propres artefacts par deltas mesurés).

Ce qui a été **vérifié** pour l'écrire : lecture du code aux endroits cités
(`memory_freshness.py`, `memory_store.py`, `memory_writer.py`,
`orchestrator.py`, `mcp_server.py`, `config.py`, `models.py`,
`ktem/pages/memory_settings.py`, `ktem/brained_search_bridge.py`,
`ktem/pages/resources/__init__.py`, `ktem/mcp/server.py`, `optimizer_kit.py`,
`benchmark.py`, `feedback.py`, `trace_journal.py`) et exécution des suites :
**1247 tests passés** dans `libs/brained_search/tests` (68,4 s), dont **37**
dans `tests/test_memory.py` (1,43 s). Les **défauts** du § 5 sont établis par
lecture du code, non reproduits par un test.

Ce qui n'est **pas** vérifié : aucune recherche réelle avec une mémoire
remplie ; `ktem_tests` et `kotaemon/tests` non relancés cette session ; aucune
mesure de latence de rappel sur une base peuplée. Les chiffres de latence cités
(121 ms à 20 000 entrées, 453 ms à 100 000) viennent de `12.md` et n'ont pas été
re-mesurés.

Ce document remplace, pour la technique, `12.md` (feuille de route historique)
et `13-avancement.md` (journal de chantier) : les deux restent utiles comme
histoire des décisions, pas comme description du code.

---

## 1. Brained Search en synthèse (le reste de l'application)

### 1.1 Trois paquets, deux surfaces, trois appelants

| Paquet | Rôle | Règle |
| :-- | :-- | :-- |
| `libs/kotaemon` | moteur RAG générique (loaders, LLM, embeddings, Chroma) | ne connaît rien de l'appli |
| `libs/ktem` | l'application : UI Gradio, SQLite applicative, pools de modèles, agents du chat | injecte le concret dans `brained_search` |
| `libs/brained_search` | la recherche unifiée, **autonome** (utilisable sans ktem, testable seule) | n'importe **jamais** ktem |

```
app.py → ktem.main.App().make()        UI Gradio : Chat, Unified search, Files, Resources, Settings
       └→ start_mcp_server()           facultatif (BRAINED_MCP_TOKEN), port 8765

3 appelants d'une même recherche :
  onglet « Unified search » ─┐
  serveur MCP (HTTP/stdio) ──┼→ brained_search_bridge.get_orchestrator(app, user_id)
  agents du chat ────────────┘        └→ UnifiedSearchOrchestrator.research(SearchRequest) → SearchResult
      (via brained_search.mcp_local, en processus, mêmes outils que l'endpoint)
```

Le pont `ktem/brained_search_bridge.py` est le **seul** point de rencontre : il
injecte les modèles du pool (`llm1`/`llm2` + résolveur), le vérificateur
d'affirmations, le `SearXNGProvider`, le backend RAG (avec les droits
`private`), le reranker, les catégories de l'UI, **et la mémoire**
(`memory_dir`, `memory_embedder`, § 3.8). Les orchestrateurs sont mis en cache
par `user_id` (TTL 10 min) ; `clear_orchestrators()` vide ce cache — c'est ce
qui fait qu'un réglage appliqué dans l'UI prend effet sans redémarrage.

### 1.2 Une recherche, étape par étape

`SearchRequest` = un `brief` (≥ 10 caractères) + 1 à 10 ensembles de mots-clés
(+ `web_queries: WebQuery` côté MCP : langue, catégorie, fraîcheur) + ~40
options toutes à `None` par défaut (une option absente est comblée par le
profil, une valeur explicite l'emporte — `effective_settings()`).

```
research(request)
├─ _retrieve()      RAG ∥ Web ∥ plugins ∥ MÉMOIRE  (asyncio.wait, borné par remaining())
│    ├─ _run_rag()            1 requête/ensemble + 1 sur le brief, pool de threads, RRF
│    ├─ _run_web() / _run_grouped_web()   SearXNG + fournisseurs payants par créneau,
│    │                                   variantes sel_LLM lancées *pendant* la recherche,
│    │                                   RRF pondéré (1.0 demandée / 0.7 variante)
│    ├─ _scrape_web_hits()    présélection sel_LLM → scraping (3 URL spéculatives parties
│    │                        pendant l'appel sel_LLM) → +URL de réserve sur échec
│    └─ _memory_recall()      souvenirs → passages kind="web" marqués metadata["memory"]
├─ _fuse_and_rerank()  dédup exacte + MinHash → reranker ou BM25 → plafonds par URL/domaine
│                      → max_passages/max_tokens ; les passages mémoire sont pondérés 0.7
├─ _synthesize()       sum_LLM en JSON contraint → Claim / Contradiction / missing,
│                      puis vérification **lexicale** des citations (verify_quote)
├─ second tour         (profil extended seulement) sum_LLM juge la couverture et écrit
│                      lui-même les ensembles suivants ; repli sur `missing` via sel_LLM
└─ _memory_after()     écriture mémoire, APRÈS la réponse, dans un thread dédié
```

Cinq propriétés à **préserver** dans toute modification (elles sont le vrai
contrat du dépôt) :

1. **une deadline unique** (29 / 75 / 135 s selon le profil) ; chaque étape ne
   reçoit que `remaining()`, plafonné par les parts ou enveloppes du profil, et
   un dépassement rend un **résultat partiel** nommé (`PartialError`), jamais
   une exception nue ;
2. **dégradation gracieuse** : chaque étage peut échouer et le dit (`Trace`) ;
3. **contenu web = donnée non fiable** : encadré `<web_source …>`, consigne
   d'ignorer les instructions cachées ; la mémoire hérite de ce contrat avec
   `<memory_source … untrusted="true">` ;
4. **vérification des citations** lexicale et bornée (couverture ≥ seuil +
   garde d'ordre `SequenceMatcher`), `strict_citations` réécrivant la réponse à
   partir des seules affirmations vérifiées ;
5. **garde-fous de scraping** (refus SSRF, épinglage DNS, robots.txt, plafond
   d'octets, repli Jina borné aux pages web).

### 1.3 Profils et budgets

| Profil | Nom d'outil MCP | Deadline | Synthèse | Étapes |
| :-- | :-- | --: | :-- | :-- |
| `fast` | `fast_search` | 29 s | **non** (`research_raw`, aucune `sum_LLM`) | budgets en secondes |
| `balanced` | `brained_search` | 75 s | oui | 16 / 10 / 30 % de la deadline |
| `extended` | `deep_brained_search` | 135 s | oui + second tour | parts du profil |

Toute la politique de modèles passe par `cascade.py` (`LLMCascade`) : une
**tentative plafonnée** (`BRAINED_LLM_ATTEMPT_TIMEOUT_S`, 45 s) dans une
**enveloppe** qui s'allonge par repli disponible, et un échec explicite nommant
les modèles essayés. La mémoire n'introduit **aucun modèle** (§ 3, confirmé par
`15-modeles.md`).

### 1.4 Deux choses que tout agent doit savoir avant de toucher au reste

**Le banc d'essai existe déjà** — c'est l'atout décisif pour une mémoire
évolutive :

- `trace_journal.py` : un JSONL borné (400 enregistrements) de **compteurs** par
  recherche (durées, étapes, fournisseurs, jetons, `memory`, empreinte de
  configuration) — jamais un brief ni un extrait ;
- `feedback.py` : le jugement **humain** (`good`/`bad` + commentaire + sources
  ouvertes), indexé par `search_id`, joint aux traces par
  `feedback.join()` ; le module interdit explicitement qu'un modèle s'attribue
  un 👍 ;
- `benchmark.py` : cas de référence par catégorie, exécution bornée,
  `summarize()` et surtout `compare()` qui rend un verdict **gain / régression /
  non concluant** : « non concluant » quand l'écart ne dépasse pas la
  dispersion mesurée (MAD). C'est exactement la « porte de validation » que
  réclame le dossier `Mémoire évolutive 1.md` ;
- `ktem/optimizer_kit.py` : `propose_config_change` → `apply_config_change` →
  `rollback_config_change`, bornes min/max par clé (`PROFILE_OVERRIDE_KEYS`),
  refus des clés inconnues et des clés **code-only** (`CODE_ONLY_KEYS =
  ("stage_caps", "stage_share", "locks")`), historique et sauvegardes.

**Le MCP expose 12 outils** (`mcp_server.ALL_TOOLS`) : `brained_search`,
`deep_brained_search`, `fast_search`, `rag_search`, `list_collections`,
`settings`, `get_source`, `scrape_urls`, `list_repo_files`, `memory_recall`,
`memory_save_fact`, `memory_forget`. La sélection exposée suit
`Resources → Outils MCP` (sinon `BRAINED_MCP_TOOLS`, sinon tous sauf
`rag_search`) — et **cette liste est un piège pour la mémoire** (§ 5, défaut 3).

---

## 2. La mémoire en détail

### 2.1 Deux bases, trois granularités

Un seul moteur (`MemoryStore`), deux **fichiers** :

| Base | Contenu | Ouverture |
| :-- | :-- | :-- |
| `web_memory.db` | mémoire de **recherche** : extraits scrapés (`kind="passage"`), synthèses (`kind="synthesis"`), registre d'URL (`urls_seen`) | `WEB_MEMORY_ENABLED=true` **et** `MEMORY_DIR` non vide |
| `personal_memory.db` | mémoire **personnelle** : faits explicites (`facts` + `facts_fts`) | `PERSONAL_MEMORY_ENABLED=true` **seulement** ; sinon le fichier n'est ni lu ni créé |

Chemin : `<ktem_app_data>/memory/<user>/web_memory.db` (`store_path_for`) — un
sous-dossier par utilisateur, donc supprimer un utilisateur emporte son magasin
et deux utilisateurs ne partagent jamais leurs souvenirs.

La mémoire de recherche mémorise **trois choses qui se repaient
différemment** : la synthèse (la plus chère à refaire), l'extrait cité (le texte
déjà scrapé), et l'URL déjà vue (le réseau, pas seulement un appel de modèle).

### 2.2 Fraîcheur : une fenêtre, pas un TTL

`memory_freshness.py` — 5 classes fixes, **dérivées** des 21 catégories
applicatives (`CATEGORY_CLASSES`, avec un `assert` à l'import : ajouter une
catégorie sans classe fait échouer le module, pas une recherche) :

| Classe | Catégories | Extrait | Synthèse |
| :-- | :-- | --: | --: |
| `perishable` | `news`, `social_media` | 24 h | 72 h |
| `conjuncture` | `finance`, `economy`, `geopolitics` | 7 j | 30 j |
| `technical` | `it`, `coding`, `ai`, `cybersecurity` | 30 j | 90 j |
| `general` | tout le reste | 14 j | 60 j |
| `stable` | droit, médical, académique, sciences, histoire… | 180 j | 365 j |

Règles (`validity_window`) :

- **ancrage** sur `published_at` quand il est *fiable*, sinon sur `fetched_at` ;
  `parse_iso_date` n'accepte que `YYYY-MM-DD`, un datetime ISO ou une année
  seule (1990–2100) — « il y a 3 jours », « © 2021 » ou une chaîne libre
  valent **`None`**, jamais une date devinée ;
- **archive permanente** (`valid_until = NULL`) : uniquement classes `general`
  ou `stable` **et** date de publication explicite **et** ≥ 365 jours. Jamais
  pour `perishable` / `conjuncture` / `technical` : une doc Python de 2023 n'est
  pas éternellement vraie, elle est datée de 2023 ;
- **récence** (`recency_weight`, 0,1–0,2) ne sert qu'à **départager** à score
  égal dans le rappel — ce n'est pas une politique de fraîcheur.

### 2.3 Le socle SQLite

`memory_store.py`, `SCHEMA_VERSION = 1`, WAL, une connexion par thread
(`threading.local`), `busy_timeout=10 s`, `synchronous=NORMAL`.

```sql
passages(id PK, kind, category, url, url_canon, title, text, quote,
         published_at, fetched_at, valid_from, valid_until,
         hit_count, cited_count, embedding BLOB, created_at, updated_at)
passages_fts(text, title, url, mem_id UNINDEXED)      -- FTS5, BM25
urls_seen(url_canon PK, url, status, fail_count, last_seen_at, last_ok_at, note)
meta(key PK, value)   -- schema_version, embed_model, embed_dim, vector_version
facts(id PK, subject, relation, value, provenance, confidence,
      valid_from, valid_until, replaces, source, created_at, updated_at)
facts_fts(subject, relation, value, mem_id UNINDEXED)
```

Cinq décisions qui structurent tout le reste :

1. **identifiant déterministe** — `entry_id = sha256(catégorie \x00 kind \x00
   url_canonique \x00 texte_normalisé)[:24]`. Réécrire le même contenu
   **rafraîchit** l'entrée (`ON CONFLICT DO UPDATE`, fenêtre recalculée,
   compteurs conservés) au lieu de la dupliquer. Aucune sonde de dédup
   vectorielle, aucun appel de modèle à l'écriture : coût marginal nul,
   idempotence gratuite.
2. **vecteurs optionnels** — blob `float32` normalisé, `numpy` est une
   dépendance explicite mais **facultative à l'exécution**. Sans embedder, sans
   `numpy`, hors-ligne, ou avec un modèle différent de celui figé dans `meta` :
   la jambe vectorielle est **ignorée** (aucun score mélangé), la recherche
   reste 100 % lexicale. Le modèle et sa dimension sont figés à la première
   écriture ; un embedder différent ne vectorise pas les nouvelles écritures et
   n'utilise pas les anciennes.
3. **cache RAM des vecteurs versionné** — `_vector_matrix` charge tous les
   blobs en mémoire une fois, puis vérifie `meta.vector_version` (~0,1 ms) à
   chaque rappel ; `vector_version` est incrémenté à chaque écriture, purge ou
   vidage. Deux processus peuvent donc partager le fichier (app + serveur MCP
   autonome) sans se lire de travers.
4. **plafond disque** — `MEMORY_MAX_DB_BYTES` (1 Go) : `_enforce_cap` supprime
   d'abord les fenêtres expirées, puis (par lots de 500) les entrées les moins
   utilisées `ORDER BY (hit_count + cited_count) ASC, fetched_at ASC`.
   L'archive permanente résiste à la purge, **pas** au plafond.
5. **purge** — `purge_expired()` supprime physiquement les fenêtres closes ; la
   fenêtre filtre déjà le rappel, la purge ne fait que libérer du disque.
   Appelée par le worker au plus une fois par jour, ou par le bouton de l'UI.

### 2.4 Écriture : un worker threadé, deux règles d'admission

`memory_writer.py`. Le pipeline remet un `WriteJob` dans une
`queue.Queue(maxsize=256)` et **n'attend rien** (`submit` → `put_nowait`, file
pleine = travail jeté et compté). Le consommateur est un **thread démon**, pas
une tâche asyncio — parce que trois chemins d'exécution ne partagent pas de
boucle : la boucle du serveur, `research_sync` (Gradio, `asyncio.run` par
appel), et `mcp_local` (qui exécute la coroutine dans un thread). Une
`asyncio.Queue` perdrait des écritures à chaque fermeture de boucle.

Un worker **par chemin de magasin** (`get_writer`, registre `_WRITERS` sous
verrou) : sinon chaque reconstruction d'orchestrateur (TTL 10 min) laisserait
un thread de plus.

Admission (`build_search_job`) — seul ce qui a été payé entre :

| Chemin | Ce qui est écrit |
| :-- | :-- |
| avec synthèse (`brained_search`, `deep_brained_search`) | passages **cités** par une affirmation + une entrée `synthesis` (réponse + affirmations vérifiées + URL) |
| brut (`fast_search` / `research_raw`) | le **top-5** final des passages web (`cited_count = 0`), sinon un utilisateur qui n'utilise que `fast_search` ne remplit jamais sa mémoire |
| toujours | `urls_seen` : URL retenues (`ok`) **et** impasses (`failed`, compteur d'échecs) |

N'entrent jamais : les extraits de résultats de moteur, les pages en échec, les
documents internes (le RAG a son index — décision assumée), et **ce que la
mémoire a servi** (`metadata["memory"]` → anti-boucle : un rappel ne se réécrit
pas à chaque recherche).

Échec d'écriture : journalisé, compté, **une** reprise à 100 ms, puis abandonné.
« La mémoire est une optimisation, pas une contrainte. »

### 2.5 Lecture : un rappel hybride, borné, fail-open

`_memory_recall` (orchestrateur) → `SearchMemory.recall` →
`MemoryStore.recall(query, k=5, embedder, embed_model)`.

```
recall(query)
├─ filtre GLOBAL de validité : valid_until IS NULL OR valid_until > now
│  (jamais par catégorie : une erreur de routage ne doit pas masquer un souvenir)
├─ _lexical_hits   FTS5 MATCH (termes quotés, ≤ 24 termes, OR) → bm25 LIMIT 60
├─ _vector_hits    cosinus sur la matrice en cache RAM (cache invalidé par version),
│                  filtre kind + validité, ≤ 60 plus proches
├─ _merge_hits     RRF (k=60) des deux jambes + bonus de récence 0,1–0,2
└─ UPDATE passages SET hit_count = hit_count + 1  pour les k retenus
```

Côté orchestrateur : budget `MEMORY_RECALL_BUDGET_MS` (200 ms) **plafonné par le
temps restant**, lancé en `asyncio.create_task` **en parallèle** du RAG et du
Web, exécuté via `_run_bounded` (abandon de la tâche au lieu d'attendre un
thread), et **fail-open** : toute exception ou tout dépassement rend une liste
vide, sans casser la recherche.

Les souvenirs deviennent des `Passage(id="m1"…)` de `kind="web"` avec
`metadata["memory"] = {hit_id, url, fetched_at, published_at, score}` — **aucun
`Passage.kind` nouveau**, donc `get_source`, l'affichage, les agents et les
exports continuent de fonctionner. Ce marqueur porte trois contrats :

1. **poids de fusion 0,7** (`MEMORY_FUSION_WEIGHT`, appliqué dans
   `_fuse_and_rerank`) : la mémoire comble les trous, elle ne domine jamais un
   web qui répond ;
2. **balisage** `<memory_source id url published_at fetched_at untrusted="true">`
   dans le prompt sum_LLM + consigne « page déjà lue, donnée non fiable » ;
3. **exclusion d'écriture** (anti-boucle).

### 2.6 Court-circuit de scraping et impasses

`_scrape_web_hits` :

- **impasses d'abord** — `recent_url_failures(window=7 j, min_count=2)` : une
  URL en échec **répété** est retirée des candidats avant la sélection
  (`trace.memory["impasses_skipped"]`). Un échec isolé reste une panne
  passagère et sera retenté.
- **pages connues** — `_memory_known_pages(urls)` →
  `MemoryStore.passages_for_urls` : pour chaque URL canonique, le **passage
  valide le plus récent** (`kind='passage'`, `ORDER BY fetched_at DESC LIMIT 1`)
  est rendu au format de `scrape_urls` (`url/text/title/date` +
  `memory_hit_id`/`memory_fetched_at`), et **compte comme page lue** — aucune
  requête réseau pendant sa fenêtre de validité
  (`trace.memory["urls_from_memory"]`). Le court-circuit couvre les URL
  spéculatives (parties avant sel_LLM), les URL retenues et la réserve.

### 2.7 Mémoire personnelle

`facts` : `subject` / `relation` / `value` + `provenance` (`user`/`agent`),
`confidence`, `source`, fenêtre `valid_from`/`valid_until`, `replaces`.

- **écriture explicite uniquement** (`memory_save_fact`, ou l'UI) : aucun fait
  n'est extrait en silence d'une conversation — c'est le consent gate ;
- **supersession par fermeture de fenêtre** : `replaces=<id>` pose
  `valid_until = now` sur l'ancien fait ; « vrai en mars » reste interrogeable,
  la correction n'écrase pas l'histoire ;
- **rappel textuel** (`recall_facts`) : FTS5 puis repli `LIKE` sur les 3
  premiers tokens (un identifiant n'est pas toujours un mot FTS). Jamais de
  vecteurs : un particulier a quelques dizaines de faits, et les questions
  personnelles portent sur des noms ;
- **jamais envoyés au web** : les faits n'entrent ni dans les requêtes
  envoyées aux moteurs, ni dans les embeddings, ni dans `web_memory.db`.

### 2.8 Surface MCP, interface, réglages

Trois outils (`mcp_server.py`, `_maybe_tool`) :

| Outil | Rôle | Annotations |
| :-- | :-- | :-- |
| `memory_recall(query, k)` | lit `web` (mémoire de recherche) **et** `personal` (si activée) | read-only |
| `memory_save_fact(subject, value, relation, provenance, source, replaces)` | écrit un fait explicite | écriture |
| `memory_forget(fact_id, all)` | supprime/oublie des **faits personnels** seulement | écriture |

La mémoire de recherche, elle, ne s'oublie **que** depuis l'interface humaine :
un client MCP ne peut pas vider le travail payé. `settings()` rend un bloc
`memory` : `web_memory`, `web_memory_stats`, `personal_memory`, et un `hint`
(« la mémoire web est automatique, n'appelez `memory_recall` que pour une
recherche explicite hors recherche »).

Interface : onglet **Settings → Memory settings** (`ktem/pages/memory_settings.py`) —
deux interrupteurs (session, avec `clear_orchestrators()`), état des deux
mémoires (compteurs, taille, embedder, mode lexical ou hybride), table des faits,
ajout d'un fait, oubli d'un fait, vidage des deux mémoires. Aucune base n'est lue
avant un clic de l'utilisateur identifié.

L'onglet de recherche affiche la mémoire dans les détails de la trace
(`recall: N hit(s) in X ms`, pages servies par la mémoire, impasses évitées,
écriture) et étiquette « Web (memory) » les passages concernés.

Réglages (13 variables, `.env.example` § mémoire ; toutes préfixées `BRAINED_`,
préfixe omis ici) : `WEB_MEMORY_ENABLED=true` · `PERSONAL_MEMORY_ENABLED=false`
· `MEMORY_DIR` (vide = désactivée hors app) · `MEMORY_MAX_DB_BYTES` (1 Go) ·
`MEMORY_QUEUE_SIZE` (256) · `MEMORY_RECALL_K` (5) · `MEMORY_RECALL_BUDGET_MS`
(200) · `MEMORY_RECALL_BRIEF_CHARS` (600) · `MEMORY_RAW_TOP_N` (5) ·
`MEMORY_FUSION_WEIGHT` (0,7) · `MEMORY_URL_FAIL_SKIP_COUNT` (2) ·
`MEMORY_URL_FAIL_WINDOW_S` (604800) · `MEMORY_PURGE_INTERVAL_S` (86400), plus
`BRAINED_EMBED_*` (serveur autonome). **Non documentés dans `.env.example`** :
`BRAINED_MEMORY_USER` et `BRAINED_MEMORY_EMBED_MODEL` (ils ne vivent que dans
`config.py`).

---

## 3. Ce que la mémoire sait faire aujourd'hui

| # | Capacité | Où |
| :-- | :-- | :-- |
| 1 | Mémoriser un travail payé à **trois granularités** (synthèse, extrait, URL) | `build_search_job` |
| 2 | Ne jamais ralentir une recherche par son écriture (file 256, drop, thread démon) | `MemoryWriter.submit` |
| 3 | Fonctionner **sans embedder** (100 % FTS5/BM25) et devenir hybride dès qu'un embedder est disponible | `_embed_rows`, `_vector_hits` |
| 4 | Un **seul** embedder, celui du RAG de l'utilisateur (`BRAINED_EMBED_*` en autonome) | `brained_search_bridge._memory_embedder` |
| 5 | Datation : fenêtre de validité par classe métier, ancrée publication sinon collecte, archive permanente réservée `general`/`stable` | `validity_window` |
| 6 | Rappel **hybride** FTS5 + cosinus, fusion RRF, départage de récence | `recall`, `_merge_hits` |
| 7 | Rappel **borné** (200 ms) et **fail-open**, en parallèle du RAG et du Web | `_memory_recall` |
| 8 | Injecter les souvenirs comme une **4ᵉ branche** de fusion à poids réduit | `_fuse_and_rerank` |
| 9 | Baliser les souvenirs comme **non fiables** et afficher leur date de collecte au modèle | `llm1.py` |
| 10 | **Zéro requête réseau** pour une URL connue encore valide (scrape économisé) | `_memory_known_pages` |
| 11 | **Écarter les impasses** (≥ 2 échecs en 7 j) avant la sélection | `recent_url_failures` |
| 12 | Idempotence par identifiant de contenu (réécriture = rafraîchissement) | `entry_id` |
| 13 | Anti-boucle (un souvenir n'est jamais réécrit) et exclusion du RAG | `_memorable` |
| 14 | Hygiène disque : purge quotidienne des fenêtres closes + plafond 1 Go (expirés puis moins utilisés) | `purge_expired`, `_enforce_cap` |
| 15 | Deux mémoires **séparées**, personnelle **OFF** par défaut, base jamais ouverte sans consentement, faits jamais envoyés au web | `config.py`, `_personal_store` |
| 16 | Faits avec supersession (fermeture de fenêtre), provenance, confiance, revue et oubli | `save_fact`, `list_facts` |
| 17 | Trois outils MCP sobres + bloc `memory` dans `settings` | `mcp_server.py` |
| 18 | Panneau de réglages et de revue, état, vidage des deux mémoires | `memory_settings.py` |
| 19 | Observabilité dans la trace (`recall_ms`, `hits`, `urls_from_memory`, `impasses_skipped`, `wrote`) | `Trace.memory` |
| 20 | Magasin **par utilisateur**, sous le volume Docker existant | `store_path_for`, `docker-compose.yml` |

---

## 4. Ce que la mémoire ne fait pas (et ce qui la rend aveugle)

### 4.1 Défauts établis par lecture (à corriger avant toute évolution)

| # | Défaut | Effet | Gravité |
| :-- | :-- | :-- | :-- |
| 1 | `cited_count` ne s'incrémente **jamais** : `build_search_job` remet à `bump_cited` des identifiants de passage de la réponse (`w1`, `m1`…) alors que le magasin écrit des identifiants de 24 hex (`memory_writer.py:328-340`, `memory_store.py:755`) | le seul signal d'utilité est mort ; l'éviction classe sur `hit_count` seul, donc « rappelé » et « utile » pèsent pareil | **grave** |
| 2 | L'oubli d'un fait depuis l'onglet est impossible : la table affiche `fact["id"][:12]`, `forget_fact` exige l'identifiant complet (`memory_settings.py:161,189`, `memory_store.py:1054`) | la revue humaine — raison d'être du panneau — ne peut pas supprimer un fait ; seul le vidage total marche | **grave** |
| 3 | « Apply » de `Resources → Outils MCP` **retire les trois outils mémoire** : `MCP_TOOL_LABELS` ne les liste pas (`resources/__init__.py:43-66`), et l'enregistrement n'écrit que les outils cochés de cette liste | l'endpoint et les agents du chat perdent la mémoire personnelle en silence, au premier clic | **grave** |
| 4 | Message trompeur : `memory_save_fact` refuse avec le même texte que la mémoire soit désactivée ou que `MEMORY_DIR` manque | l'utilisateur cherche le mauvais interrupteur | moyen |
| 5 | Aucun rattrapage de vectorisation : une entrée écrite sans embedder reste lexicale **à vie**, alors qu'un commentaire de `_embed_rows` annonce le contraire | une mémoire remplie hors ligne ne s'améliore jamais | moyen |
| 6 | Le rappel **se tait sans le dire** : le budget de 200 ms enveloppe les deux jambes ; si l'embedder est lent, tout est jeté — partie textuelle comprise — et la trace ne porte aucune marque d'abandon | le pire défaut possible selon `12.md` : une mémoire muette qu'on croit vide | **grave** |
| 7 | Le rappel n'interroge que le `brief` (600 caractères) : ni mots-clés ni langue ; FTS5 ne racinise pas, et un brief anglais retrouve mal des pages françaises | rappel faible exactement dans le mode qui marche toujours (sans embedder) | moyen |
| 8 | Le court-circuit sert **un extrait** comme s'il était la page, ignore `time_range`, et une page `general`/`stable` à vieille date peut être permanente | une page longue réduite à un extrait appauvrit la synthèse ; servir 2021 quand on demande la semaine dernière est un défaut de pertinence, pas une économie | moyen |
| 9 | Les **synthèses se réécrivent** : le texte change, donc l'identifiant change, donc chaque recherche lente ajoute une entrée ; les 5 places du rappel ne sont pas réparties entre synthèses et extraits | la base grossit en doublons de synthèses, et la synthèse — l'entrée la plus lourde — peut remonter sans avoir été confrontée à une source | moyen |
| 10 | Pas de compteur d'**utilité réelle** : la trace compte les rappels, pas la part de souvenirs qui survivent à la fusion ni leur position | impossible de décider du poids 0,7, de `k`, ou de l'intérêt du court-circuit | **grave** (décision) |
| 11 | `SCHEMA_VERSION` recrée la base **à vide** en cas de version différente (`_migrate`) | toute évolution du schéma détruit la mémoire de l'utilisateur — inacceptable dès que la mémoire devient un actif | **grave** pour la suite |

### 4.2 Capacités de l'application restées hors de la mémoire

| Point d'accroche | État | Ce qui manque |
| :-- | :-- | :-- |
| `deep_brained_search`, **second tour** | non branché : le second tour appelle `_run_web`/`_run_grouped_web` directement, pas `_retrieve` | la mémoire n'est pas réinterrogée sur les manques du second tour (là où elle serait le plus utile : combler un trou sans scraper) |
| `scrape_urls` (MCP) | non branché | l'outil par lequel une chatbox lit les pages qu'elle a déjà ne consulte **ni** ne nourrit la mémoire : travail payé perdu |
| Présélection `sel_LLM` | non branchée | la liste des URL déjà connues ne lui est pas donnée (repoussé en V1.1) : le coût de sélection n'est pas économisé |
| Filtre de période (`time_range`) | ignoré par le rappel et le court-circuit | une recherche « cette semaine » peut être servie par une archive permanente |
| Profils | aucun réglage mémoire rattaché | cohérent avec le parti pris de `12.md` (réglages côté humain), mais `WEB_MEMORY_ENABLED` par profil serait peu coûteux |
| Export | absent | la `Synthèse` promettait l'exportabilité des deux mémoires ; c'était la contrepartie du stockage local |
| Correction d'un fait | absente de l'onglet | on sait ajouter, oublier, vider ; pas corriger (il faut `replaces` via MCP) |
| Serveur MCP autonome | conditionnel | mémoire éteinte sans `BRAINED_MEMORY_DIR`, alors que `settings` affirme qu'elle est automatique |

---

## 5. Possibilités à faible rayon d'action

Classement par **risque croissant**, avec ce que chaque palier touche. Règle
générale : rien de ce qui suit ne change un contrat public (`SearchResult`,
`Passage`, `ALL_TOOLS`), et tout ce qui touche au rappel reste **fail-open**.

### Palier 0 — Rendre la mémoire observable (aucun effet sur les réponses)

| Action | Fichiers | Risque |
| :-- | :-- | :-- |
| Corriger `cited_count` : faire remettre à `bump_cited` le `metadata["memory"]["hit_id"]` du passage cité (et non l'id de réponse) | `memory_writer.build_search_job` | nul — purement un compteur |
| Ajouter à `Trace.memory` : `memory_used`, `memory_ranked` (part de souvenirs survivant à `_fuse_and_rerank`), `best_rank`, `recall_timeout: true/false` | `orchestrator._retrieve`, `_fuse_and_rerank`, `models.Trace` (dict libre) | nul |
| Rendre le silence visible : si le budget expire, conserver la jambe lexicale déjà calculée et l'inscrire dans la trace (`recall_legs: {"lexical": n, "vector": "timeout"}`) | `memory_store.recall`, `SearchMemory.recall` | faible — un chemin d'échec mieux décrit |
| Documenter `MEMORY_USER` et `MEMORY_EMBED_MODEL`, ou les supprimer | `config.py`, `.env.example` | nul |

Sans ce palier, **rien d'autre n'est décidable** : c'est la conclusion du
`14-avis` et le point 4 de `Mémoire évolutive 1.md` (RBC : un agent qui juge sa
propre mémoire fait *moins bien* que pas de mémoire).

### Palier 1 — Brancher ce qui est déjà payé (gain immédiat, risque faible)

| Action | Fichiers | Notes |
| :-- | :-- | :-- |
| Rappel mémoire dans le **second tour** de `deep_brained_search` | `orchestrator.research` (bloc second tour) | le second tour ne passe pas par `_retrieve` ; un appel `_memory_recall` sur les `missing` fusionné aux passages du second tour suffit. Attention : le second tour **réécrit** `trace.tokens`, il faut fusionner avant la 2ᵉ synthèse |
| Ajouter les 3 outils mémoire à `MCP_TOOL_LABELS` | `ktem/pages/resources/__init__.py` | corrige le défaut 3 ; test à ajouter (`Apply` ne doit rien retirer) |
| Filtre de période dans le rappel et le court-circuit : si `time_range != "any"`, exiger `fetched_at >= now - range` (et non plus la seule validité) | `memory_store.recall`, `passages_for_urls`, `orchestrator._scrape_web_hits` | c'est l'accord n° 9 de la `Synthèse`, jamais appliqué ; deux paramètres suffisent |
| Page entière si elle est connue : servir `text` complet (déjà stocké jusqu'à 20 000 caractères) plutôt que `quote`, ou trancher explicitement l'inverse | `passages_for_urls`, `_memory_known_pages` | décision produit, pas de perf |
| `scrape_urls` branché sur le magasin (écrit le top des pages lues, sert les pages valides) | `mcp_server.scrape_urls`, `MemoryStore` | moyen : le serveur autonome doit avoir un magasin ; garder le `fail-open` |
| Liste des URL connues fournie à `sel_LLM` (déjà prévu en V1.1) | `orchestrator._scrape_web_hits`, `llm2.py` | gain de sélection ; à faire après le palier 0 pour mesurer |
| `memory_files` à `sel_LLM` | même endroit | même remarque |

### Palier 2 — Améliorer la mémoire sans changer son architecture

| Action | Effet | Risque |
| :-- | :-- | :-- |
| Requête de rappel = brief + **mots-clés du premier ensemble** (brief seul pour la jambe vectorielle) | comble le trou anglais→français du mode lexical | faible, paramètre `MEMORY_RECALL_BRIEF_CHARS` → `MEMORY_RECALL_QUERY_SET` |
| FTS5 avec préfixes (`"crypt"*`) ou colonne normalisée sans accents | rappel tolérant aux pluriels/conjugaisons | faible, schéma inchangé si l'on normalise à l'écriture |
| Réserver une place sur `k` aux synthèses (`MEMORY_RECALL_SYNTHESIS_SLOTS`) | rappel plus « réponse » et moins « extraits » | faible |
| **Rattrapage de vectorisation** : tâche de fond du worker qui embarque les entrées `embedding IS NULL` quand un embedder apparaît (au plus N par passe) | la mémoire s'améliore sans être vidée | faible — c'est le commentaire de `_embed_rows` rendu vrai |
| Éviction pilotée par `cited_count` **une fois réparé** | garde ce qui sert, jette ce qui remonte sans être cité | faible |
| Export JSON des deux bases (`memory/<user>/export-<date>.json`) | contrepartie de la promesse locale, et outil de **diff** pour la suite | nul |
| Correction d'un fait dans l'onglet (remplir `replaces` depuis la ligne sélectionnée) | la revue devient complète | faible |
| Répartition `kind` au rappel (`MEMORY_RECALL_KINDS`) et plafond par URL après fusion | désinstitutionnalise les doublons d'une même page (la fusion déduplique par **texte**, pas par URL) | faible |

### Palier 3 — Ce qui ouvre déjà sur une mémoire évolutive (voir § 6)

- **Prolongation de fenêtre pilotée par l'usage** : une entrée citée `n` fois
  (≥ 3, sur des briefs différents) voit sa classe passer de `general` à
  `stable`, ou sa fenêtre prolongée d'un facteur 2 (une seule fois, plafonnée).
  C'est de l'évolution *déterministe et mesurable* : pas de modèle, pas de
  prompt, réversible.
- **Consolidation** : quand deux extraits d'une même `url_canon` coexistent,
  ne garder que le plus long (ou le plus cité) après `n` écritures.
- **Items adressables** (le vrai socle de la mémoire évolutive) : une table
  `items(id, kind, scope, text, helpful, harmful, status, provenance,
  valid_until)` avec deltas typés et un écrivain unique — § 6.4.

Ce qui n'est **pas** dans cette liste, volontairement : un réglage de la mémoire
par l'agent (`12.md`, correction 1 — refusée), la mémoire comme source de
vérité des réglages, et toute modification de prompt en production.

---

## 6. Transformer la mémoire en mémoire évolutive : avis

### 6.1 Ce que « évolutive » veut dire dans ce code

La V1 **accumule** des constats sur le monde (pages, réponses). Une mémoire
évolutive doit en plus :

1. **changer ses propres artefacts** — pas seulement ajouter des faits, mais
   réviser ce qu'elle croit savoir *faire* : quelles leçons de recherche
   garder, quel extrait préférer, quel prompt de sélection améliorer ;
2. **écrire par deltas typés** sur des items identifiés, jamais par réécriture
   globale (le *context collapse* que `Mémoire évolutive 1.md` décrit) ;
3. **passer une porte de validation** : un item ne reste que si son effet est
   mesuré supérieur au bruit ;
4. **être auditable et réversible** : un diff, un rollback, une trace.

La V1 ne fait aucun des quatre : elle ajoute, ne révise jamais, ne mesure pas,
n'a pas d'items. Elle a en revanche **trois des briques** : un écrivain unique
(`MemoryWriter`), des fenêtres de validité (un TTL de leçon, gratuitement), et
un magasin par utilisateur transactionnel.

### 6.2 Ce que le dépôt fournit déjà (et qu'il ne faut pas réécrire)

| Brique nécessaire | Ce qui existe | Ce qu'il faut ajouter |
| :-- | :-- | :-- |
| Mesure d'effet | `benchmark.run/summarize/compare` (verdict gain/régression/**non concluant** par MAD) | des cas de banc portant sur des briefs **mémoire** (`benchmark_cases.json`) |
| Signal humain | `feedback.record/summary/join` (👍/👎 + sources ouvertes, par `search_id`) | un join « ce souvenir a-t-il aidé » (id de souvenir dans `sources`) |
| Traces comparables | `trace_journal` + `config_fingerprint` | un champ « version du playbook » dans l'empreinte |
| Écriture hors chemin critique | `MemoryWriter` (thread, file bornée, reprise unique) | un second type de job (`items` au lieu de `passages`) |
| Révocation | `optimizer_kit.rollback_config_change` + sauvegardes/historique | l'appliquer aux items, pas seulement aux profils |
| Un seul écrivain | la règle est déjà tenue pour les passages | la tenir pour les items |
| Audit humain | `saves/optimization/` + `git diff` | un fichier versionné pour le playbook |

C'est le point le plus important de cet avis : **le dépôt est déjà outillé pour
une mémoire qui évolue honnêtement**. Ce qui manque n'est pas de
l'infrastructure de mesure, c'est un **format d'artefact évolutif** et une
**boucle fermée** entre le banc, l'écrivain et l'injection.

### 6.3 Ce que je refuserais de faire (et pourquoi)

1. **Laisser un modèle décider seul de ce qu'il garde.** Mesuré par RBC
   (arXiv 2610.18427) : le jugement de l'agent fait **moins bien que pas de
   mémoire du tout** (53,8 contre 54,1), quand un A/B randomisé par bloc fait
   66,9. Un compteur `helpful/harmful` auto-incrémenté est exactement la
   politique perdante.
2. **Réécrire le prompt système en production.** `LLM1_PROMPT`, `LLM2_PROMPT`,
   `PLAN_PROMPT` sont du **code** (`llm1.py`, `llm2.py`, `planner.py`). Les
   faire muter en ligne, hors banc, sans diff, casserait les garanties de
   `1.md` (simplicité, comportement prévisible) et rendrait le dépôt
   indébogable. Si prompts il faut faire évoluer, c'est **hors ligne** (GEPA),
   avec le banc existant, un diff et une validation humaine.
3. **Faire grossir la mémoire sans plafond.** Le `chars_limit` de MemGPT et les
   quotas de Letta ne sont pas décoratifs — ici, le plafond 1 Go existe, mais
   **aucun plafond de qualité** : rien ne force la compression. Une mémoire qui
   croît devient du bruit qui remonte à poids 0,7 dans chaque réponse.
4. **Inclure le playbook dans les requêtes envoyées au web** ou dans les
   embeddings partagés : fuite de vie privée, exactement ce que le consent gate
   de la V1 évite.
5. **Changer `SCHEMA_VERSION` pour faire évoluer la mémoire** : la migration
   actuelle **recrée la base à vide**. Une mémoire qui s'oublie à chaque
   évolution n'est pas une mémoire. Toute évolution de schéma doit être une
   migration additive (`ALTER TABLE` idempotent, précédent :
   `ktem/utils/pool_columns.py`), pas un `DROP`.
6. **Ajouter des réglages visibles.** `1.md` demande la simplicité ; la mémoire
   en a déjà 13. Une mémoire évolutive doit avoir **un** interrupteur et des
   constantes commentées, pas un tableau de bord.

### 6.4 Architecture proposée pour une V2 « évolutive »

Un **troisième magasin**, à côté des deux existants, et non un nouveau rôle
donné au magasin de passages :

```
memory/<user>/web_memory.db        (inchangé : ce qui a été payé)
memory/<user>/personal_memory.db   (inchangé : faits explicites)
memory/<user>/playbook.db          (NOUVEAU : items évolutifs)
saves/optimization/playbook/<user>.md|.jsonl  (NOUVEAU : miroir texte versionné)
```

```sql
items(id TEXT PK,            -- id stable et lisible, ex. str-00012
      section TEXT,          -- ex. 'selection', 'recall', 'freshness'
      text TEXT,             -- la leçon, une phrase
      status TEXT,           -- 'candidate' | 'active' | 'retired'
      helpful INTEGER, harmful INTEGER,
      provenance TEXT,       -- 'human' | 'reflector' | 'benchmark'
      version INTEGER, valid_until TEXT, created_at, updated_at)
item_events(id PK, item_id, op, payload, at, run_id)   -- journal des deltas
```

Boucle à quatre rôles **séparés**, comme ACE :

1. **Proposer** — un `Generator` (le `sel_LLM` du profil `extended`, ou le
   `sum_LLM` d'une recherche) écrit des **candidats** après une recherche
   *ratée* (affirmations `< seuil`, durée de synthèse dépassée, `missing` non
   comblé). Il ne touche jamais `items`.
2. **Juger** — un `Reflector` (banc + `feedback` humain) note les candidats :
   `helpful`/`harmful` sont **calculés**, jamais déclarés par le modèle.
3. **Écrire** — un **seul** écrivain (`MemoryWriter`, un job `items`) applique
   des **deltas typés** `ADD | UPDATE | TAG | REMOVE`, avec l'invariant vérifié
   en code (pas seulement demandé au prompt) : toute opération inconnue est
   rejetée, tout delta porte un `item_id` existant (pour UPDATE/REMOVE).
4. **Mesurer** — une variante « A/B par bloc » à la RBC : les items d'une
   `section` sont activés/désactivés **par tirage aléatoire**, et
   `benchmark.compare` entre les deux bras donne un écart et un bruit. Un bloc
   ne devient `active` que si le gain dépasse la dispersion ; sinon il est
   `retired` (jamais supprimé : l'historique est la mémoire de la mémoire).

**Point d'injection** — le seul endroit où une leçon peut agir sans casser le
pipeline : le **prompt de sélection et de planification**, en **préfixe court et
plafonné** (`sel_LLM`, `planner`), et la **description des outils MCP** pour le
volet agent. Concrètement : un bloc de quelques lignes, plafonné en caractères
(sinon pas de compression, donc pas de qualité), balisé comme interne, et
**jamais** ajouté aux requêtes de recherche web. Le rappel de passages, lui, n'a
pas besoin des leçons : sa qualité se règle par les compteurs du palier 0.

**Auditabilité** — le playbook est écrit deux fois : en base (pour l'usage) et
en fichier **texte** (`playbook/<user>.md`, items triés, ids stables) sous
`saves/`, donc `git diff`-able. L'injection en production n'applique qu'un
`active` validé ; une proposition se valide par un geste humain (le même que
`apply_config_change`), pas par le modèle.

### 6.5 Ordre de construction

| Étape | Contenu | Critère de sortie |
| :-- | :-- | :-- |
| **A** | Palier 0 : `cited_count` réparé, compteurs d'utilité dans `Trace.memory`, silence du rappel visible, migration de schéma **additive** | une recherche réelle remplit la trace ; `benchmark.compare` distingue mémoire active/inactive sur 3 briefs |
| **B** | Palier 1 : second tour, `time_range`, outils mémoire dans `MCP_TOOL_LABELS`, page entière ou extrait (tranché) | zéro réseau pour une URL connue **et** réponse sourcée quand le web tombe, les deux mesurés séparément |
| **C** | `playbook.db` + écrivain unique + deltas typés + miroir texte, **injection désactivée** | ajouter/retirer un item ne change **aucune** réponse (`diff` de banc = 0) |
| **D** | Injection plafonnée dans `sel_LLM`/`planner`, un seul bloc par `section` | injection active, banc « non concluant » accepté comme résultat (on ne prétend pas gagner) |
| **E** | A/B randomisé par bloc (RBC) + promotion `active`/`retired` | un bloc promu avec `gain` > bruit sur ≥ 3 répétitions ; un bloc retiré documenté |
| **F** | Génération des candidats (Reflexion : notes après échec, avec preuve littérale) | chaque candidat porte une citation exacte de la trace qui le justifie ; aucun candidat sans preuve |
| **G** | Optimisation hors ligne des prompts (`GEPA`-like) sur le banc, PR humaine | 100 % des tests verts + diff relu ; jamais de commit automatique |

Les étapes A et B rapportent plus, par ligne de code, que C→G : c'est l'avis
honnête. Une mémoire évolutive sur un signal d'utilité cassé (défaut 1) et un
rappel qui se tait (défaut 6) mesurerait du bruit.

### 6.6 Critères d'acceptation (à opposer à toute « amélioration »)

1. **Aucune régression du pipeline** : 1247 tests `brained_search` verts, plus
   `ktem_tests` (à relancer avant de conclure — la mémoire touche le pont,
   `settings.py`, `memory_settings.py`, l'onglet).
2. **Le rappel ne dépasse jamais son budget** et, s'il est coupé, ça se lit
   dans la trace.
3. **Aucune écriture bloquante** : le p95 ajouté au chemin critique par
   l'écriture reste < 2 ms (file + thread), même quand la base grossit.
4. **Le p95 du rappel** reste < 50 ms sur une base de 20 000 entrées,
   embedding du brief compris ; au-delà, la soupape (fichier plat ou index
   dédié) se code — déclenchée par la mesure, pas par un compte rond.
5. **Isolation** : mémoire personnelle OFF ⇒ aucun descripteur ouvert sur
   `personal_memory.db` ; aucun fait personnel dans une requête sortante ;
   un passage servi par la mémoire porte sa date de collecte partout
   (`get_source`, onglet, prompt).
6. **Anti-empoisonnement** : un contenu hostile mémorisé ne doit pas devenir
   une instruction — test dédié, toujours absent aujourd'hui.
7. **Réversibilité** : tout item du playbook se retire en un delta, tout
   changement de schéma se rejoue à l'envers, et `git diff` montre le playbook.

### 6.7 Mon avis, en clair

La V1 est mieux construite que les documents ne le disent : deux mémoires
séparées, un écrivain unique, des fenêtres de validité, un embedder unique,
zéro appel de modèle à l'écriture, un magasin par utilisateur. **Elle n'a
jamais servi une seule recherche** : c'est son problème, pas son architecture.

Sur la transformation en mémoire évolutive : elle est **possible et bien
outillée** (banc + feedback + rollback existent), mais elle est **prématurée
tant que trois choses ne sont pas faites** : réparer le signal d'utilité,
empêcher la migration destructrice, et rendre le silence du rappel visible. Ces
trois chantiers sont petits, ils ne touchent aucun contrat, et sans eux toute
« évolution » sera jugée à l'aveugle.

Ensuite, je placerais l'effort dans cet ordre d'espérance de gain :
`cited_count` + compteurs → second tour et `time_range` → URL connues pour
`sel_LLM` et `scrape_urls` → playbook **mesuré** (C→E) → génération de
candidats (F) → prompts hors ligne (G). Et une règle de conduite : **aucune
leçon ne s'active sans un chiffre qui la soutient**, parce que le seul résultat
sans ambiguïté de la littérature (RBC) dit que laisser l'agent juger sa propre
mémoire dégrade le résultat.

---

## 7. Points d'entrée pour l'agent qui codera

| Sujet | Fichier | Repère |
| :-- | :-- | :-- |
| Classes de fraîcheur, dates, fenêtres | `memory_freshness.py` | `CLASS_WINDOWS`, `parse_iso_date`, `validity_window` |
| Schéma, ids, FTS5, vecteurs, cache, plafond, purge | `memory_store.py` | `_migrate`, `entry_id`, `write_entries`, `recall`, `_merge_hits`, `passages_for_urls`, `bump_cited`, `_enforce_cap` |
| Worker, admission, anti-boucle, façade | `memory_writer.py` | `MemoryWriter`, `get_writer`, `build_search_job`, `SearchMemory` |
| Branche mémoire, court-circuit, poids 0,7 | `orchestrator.py` | `self.memory` (≈540), `_memory_known_pages` (≈3344), `_scrape_web_hits` (≈3411-3640), `_fuse_and_rerank` (≈3831), `_memory_recall` (≈4027), `_memory_passages` (≈4065), `_memory_after` (≈4113), `_retrieve` (≈4198-4360), `research_raw`/`research` (≈4450/4749) |
| Outils MCP mémoire, `settings().memory` | `mcp_server.py` | `ALL_TOOLS` (≈246), `_memory_status` (≈726), outils (≈1747-1900) |
| Balisage `<memory_source>` | `llm1.py` | ≈200-217 |
| Réglages | `config.py` | ≈1280-1360 |
| Trace | `models.py` | `Trace.memory` (≈729) |
| Pont (dossier, embedder, par utilisateur) | `ktem/brained_search_bridge.py` | `memory_dir` (≈708), `_memory_embedder` (≈718), injection (≈798-801) |
| Panneau | `ktem/pages/memory_settings.py` | `build_memory_settings_section` |
| Sélection d'outils MCP (défaut 3) | `ktem/pages/resources/__init__.py` | `MCP_TOOL_LABELS` (≈43-66) |
| Mesure | `benchmark.py`, `feedback.py`, `trace_journal.py` | `compare`, `join`, `build_record` |
| Réglages par l'agent (modèle de porte) | `ktem/optimizer_kit.py` | `propose_config_change`, `apply_config_change`, `rollback_config_change` |
| Tests | `libs/brained_search/tests/test_memory.py` | 10 classes, 37 tests (fraîcheur, dates, fenêtres, magasin, faits, admission, worker, façade, orchestrateur, outils MCP) |

Lancement des suites (obligatoire, `THEFLOW_SETTINGS_MODULE` sinon la collecte
échoue sur `KH_DATABASE`) :

```bash
THEFLOW_SETTINGS_MODULE=flowsettings .venv/bin/python -m pytest libs/brained_search/tests -q   # 1247
THEFLOW_SETTINGS_MODULE=flowsettings .venv/bin/python -m pytest libs/ktem/ktem_tests -q
```
