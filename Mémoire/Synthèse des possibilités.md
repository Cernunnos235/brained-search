# Synthèse finale du dossier Mémoire — projet « mémoire » de Brained Search

**Date : 2026-12-10.** Ce fichier synthétise l'intégralité du dossier `Mémoire/`
en un seul référentiel : ce qui est utile est conservé, les **accords** entre les
documents sont relevés (§6), et les **avis contraires** sont relevés avec leur
résolution (§7). Branche `feat/providers-ui`.

## 0. Sources et statut

| Fichier du dossier | Contenu | Statut |
| :-- | :-- | :-- |
| `Mémoire synthèse complète.md` | Synthèse vérifiée de 5 documents antérieurs (01, vrac, 02, 03, première synthèse) : faits XERJ/Kotaemon/pipeline ligne à ligne, décision XERJ sidecar, boucle mémoire, architectures notées | Référence factuelle + décision initiale |
| `Modification mempalace et XERJ.md` | Réponse d'agent comparant MemPalace et XERJ (moteur + `/_facts`), verdict, plan P0–P3, **suivie de la réponse de l'utilisateur (Pierre)** qui tranche plusieurs débats et de la réponse finale de l'agent (« deux mémoires, un seul socle ») | Référence comparative + **décision finale retenue** |
| `Nouveau document` | Vide | Ignoré |

**Statut code : rien n'existe.** `grep -ri "xerj\|memory_mode\|memory_recall"` sur
`libs/` ne rend rien ; aucun service XERJ dans `docker-compose.yml`. Tout ce qui
suit décrit un travail **non commencé**.

---

## 1. Le problème (accord général)

Brained Search (fork de Kotaemon) est déjà un pipeline de curation : catégorie
connue, `sel_LLM` trie les URL, le scraping nettoie, `sum_LLM` condense en
affirmations sourcées. Tout ce travail est **payé à chaque recherche puis jeté**.
Objectif : **mémoriser ce qui est déjà payé** pour ne pas le repayer — meilleures
sélections d'URL, contexte enrichi, scrapes et appels API évités.

Deux mémoires visées (demande de l'utilisateur) :
1. une **mémoire de recherche** qui complète la recherche web et le RAG ;
2. une **mémoire d'agent/p personnelle** (infos personnelles), **désactivable**,
   exposée différemment selon les clients MCP.

## 2. Ce qui est écarté (accord général)

| Écarté | Pourquoi |
| :-- | :-- |
| **Mem0, Hindsight, Supermemory** | Refond un appel LLM à l'ingestion sur des données déjà filtrées/condensées/dates par le pipeline : doublon + coût (+ licence Supermemory Lite) |
| **MemPalace comme bibliothèque** | Pas de connecteur web, pas de rerank/MMR/hybrid livrés ; backends, WAL, 47 outils = redondants avec un moteur de recherche. Seul le *concept* de couches L0–L3 à budget borné est cité comme idée, **non retenu** dans la décision finale |
| **Architecture D** (XERJ comme backend ES de Kotaemon) | Kotaemon ES = BM25 pur (`custom_bm25` stocké non appliqué) ; `VectorRetrieval.hybrid` = union sans fusion par rang → double stockage sans gain sémantique. Notée 4/10 |
| **`/_facts` (XERJ Query-1)** | Modèle fermé (poids en binaire, handler `/_facts` dans `xerj-serve` privé, contrat alphabète/stack non public) : non remplaçable, licence du bundle non spécifiée, benchmarks auto-déclarés, gros ensembles de faits s'écroulent. **Option C retenue** : réimplémenter la couche *claims* soi-même sur `/_memory` (ou le socle local) — le contrôle `quote == text[start:end]` à l'ingestion fait 90 % de la valeur |
| **Rerank XERJ** | Envoie jusqu'à 30 documents à un juge externe (casse le 100 % local) ; leur cross-encoder local n'a pas battu l'hybride RRF (0,7186 vs 0,7021, IC chevauchant) |
| **`--insecure`** | Jamais : quiconque atteint le port est superutilisateur (incident #2114 documenté) |
| **Seuil de score pour décider** | Le score hybride XERJ est un rang RRF : aucun seuil n'est interprétable (ni court-circuit, ni abstention, ni jugement de fraîcheur) |

## 3. Faits vérifiés qui commandent le design

### 3.1 XERJ — surface `/_memory` (vérifié dans le dépôt `xerj-org/xerj` @ `6dc137b`, tag `v1.0.0-rc.105`)

- Endpoints : `POST /_memory/{ns}` (store), `POST /_memory/{ns}/_recall`, `GET/DELETE /_memory/{ns}[/{id}]`, `POST /_graph/{brain}/link` (option).
- `hybrid: true` + `vector` manuel → **400** (idem `semantic: true`) ; on fournit ses vecteurs ou on passe par `--embed-mode proxy`.
- `recency_weight` mesure `stored_at` (date d'**écriture**), pas la publication → départage faible uniquement (0,1–0,2) ; les hits ne renvoient pas `stored_at` → l'âge voyage dans `metadata` (epoch ms).
- `valid_to` = **fenêtre `[valid_from, valid_to)` filtrée par `as_of`**, pas un TTL : rien n'est supprimé du disque ; purge par `_delete_by_query` (plafond vérifié **10 000 docs/appel** → boucler par pages).
- `text` → `semantic_text` avec **384 dim en dur** ; `dedup` désactivé par défaut, sonde kNN k=1 **sans filtre** (piège : une synthèse quasi identique à un chunk est refusée silencieusement) → **ids sha256 déterministes + `dedup: false`** ; re-stocker le même `id` remplace et rafraîchit (idempotence gratuite) ; retirer un fait = réécrire son id avec `valid_to = now` (supersession).
- `filter` = clause ES en contexte filtre, propagée aux deux jambes de l'hybride ; `metadata.url.keyword` n'existe pas (pas de multi-fields) → `metadata.url_keys = sha256(url)[:16]` (un seul token, filtrable en `terms`).
- **Aucune ACL par namespace** (clé API globale) → XERJ reste en réseau privé avec auth activée.
- Modes d'embeddings : `lexical` (défaut, hashing 384), `neural`, `proxy`, `onnx-experimental`, `auto` ; `--embed-mode` ne réindexe pas l'existant → choisir l'embedder **avant la première écriture**. Projet pré-1.0 : migration de format (v4) sans retour depuis rc.101.

### 3.2 Le pipeline local (re-vérifié le 2026-12-10)

- **21 catégories** applicatives (`_CATEGORY_NAMES`, `categories.py:30-51`) — correction tranchée : `1.md` §4.18 en annonce 20 (sa table omet `finance`), l'ancien Mémoire 02 disait « 22 » ; le code dit **21**.
- Catégorie/langue/fraîcheur portées **par ensemble de mots-clés** (`WebQuery`, `categories.py:587-595`).
- Points d'accroche : `_retrieve()` (`orchestrator.py:3518`, RAG ∥ Web), `research()` (`:3859`) et `research_raw()` (`:3716`, profil `fast` = `synthesize: False`, `config.py:209`), `_synthesize()` (`:3350`).
- Unités déjà payées : `Passage{id, kind, text, quote, source, url, title, date, score, verified}` (`models.py:620-657`) ; `quote` = extrait exact retenu pour citation ; `date` alimenté par le scraping (`scrape.py:973`).
- Caches déjà indexés par TTL : `_page_caches: dict[int, TTLCache]` (`scrape.py:701-710`), `PAGE_CACHE_TTL_S = 3600`, `SEARCH_CACHE_TTL_S = 86 400` (`config.py:1176,1179`) → un TTL par classe de fraîcheur ne demande **aucune nouvelle structure**.
- Embedder de l'app : ONNX en process, multilingue, **640 dim** (`flowsettings.py:168,407`) ; Ollama optionnel (768).

---

## 4. La décision retenue : « deux mémoires, un seul socle »

> **Socle unique** : un magasin durable par utilisateur, **un seul modèle
> d'embedding — celui que l'utilisateur a déjà choisi pour son RAG, jamais un
> second** — une seule passe de recherche hybride. **Deux mémoires** séparées :
> la mémoire de recherche (par catégorie applicative) et la mémoire personnelle
> (magasin de faits), avec leurs propres namespaces, règles d'écriture et
> surfaces d'accès. Séparer évite qu'un extrait web douteux contamine une
> identité.

### 4.1 Mémoire de recherche — trois granularités

| Granularité | Contenu | Rôle |
| :-- | :-- | :-- |
| `synthesis` | synthèse + affirmations vérifiées + `urls[]` | un nouveau brief ressemble rarement à une ancienne synthèse |
| `passage` | `Passage.quote` (extrait exact) + url, titre, `published_at` | un nouveau brief ressemble souvent à un ancien extrait |
| `url_seen` | URL canonique + empreinte + date/statut du dernier accès | **évite de repayer sélection + scraping** — « c'est celui qui rapporte le plus » |

### 4.2 Mémoire personnelle — magasin de faits

Un fait = affirmation + sujet + relation + **valeur typée** + provenance
(utilisateur / agent / page) + confiance + fenêtre de validité + id de ce qu'il
remplace. Deux alimentations : écritures explicites « retiens que… » (confiance
haute, par l'agent du chat ou l'utilisateur) et extraction en tâche de fond sur
l'historique de conversation (confiance basse, promotion stricte après
répétition). Un fait contredit **ferme** l'ancien, ne l'écrase pas. Surface de
revue obligatoire (lire, corriger, supprimer) — une mémoire personnelle non
inspectable est un défaut. Rappel = hybride sens + jambe lexicale exacte (les
questions personnelles portent sur des noms/identifiants où le vecteur seul est
mauvais), injecté en bloc borné, toujours comme donnée, jamais comme instruction.

### 4.3 Socle technique : interface + deux implémentations

- **Locale (défaut)** : dossier de l'utilisateur, base embarquée, index lexical
  intégré, vecteurs comparés exhaustivement — tient sans index à entretenir
  jusqu'à quelques centaines de milliers d'entrées, ~10 ms.
- **Distante (optionnelle)** : XERJ en **second backend, pas défaut** — l'absence
  d'ACL par namespace et le mapping d'embedding figé (384) sont incompatibles
  avec la couche personnelle.
- **La couche de faits reste à nous quel que soit le moteur** (révisions,
  conflits, fenêtres).

---

## 5. La boucle mémoire opérationnelle

### 5.1 Écriture — « drop, pas de blocage »

Après la réponse, `asyncio.create_task` → **file bornée (256 entrées, drop si
pleine)** → un seul worker, POST avec **1 retry**, timeout 2 s, échecs journalisés.

| Chemin | Ce qui est écrit |
| :-- | :-- |
| lent (`research`) | 1 entrée `kind=synthesis` (synthèse + claims vérifiées + urls) |
| rapide (`research_raw` / `fast_search`) | ≤ 5 entrées `kind=passage` (les meilleurs `Passage.quote`) |
| toujours | 1 entrée `kind=url_seen` par URL effectivement scrapée **et** retenue |

**N'entre jamais** : extraits de résultats de moteur, pages en échec ou rejetées
par la sélection, et ce que la mémoire elle-même a fourni (anti-boucle : un
rappel ne doit pas se réécrire à chaque recherche).

Identifiants **déterministes** : `sha256(catégorie \x00 kind \x00 url_canonique \x00
texte_normalisé)` tronqué — réécriture idempotente, aucune couche de dédup
vectorielle.

### 5.2 Fraîcheur — fenêtre, pas TTL

Validité = fenêtre calculée à l'écriture, ancrée sur `published_at` quand connu
(`Passage.date`), sinon `fetched_at`, et plafonnée. **Rien n'est écrit sans
`valid_to`** ; rien n'est réécrit sans fermer l'ancienne fenêtre (supersession,
pour que « vrai en mars » reste interrogeable).

| Classe | Catégories | page/passage | synthèse | recency_weight | court-circuit |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Périssable | `news`, `social_media` | +24 h | +72 h | 0,2 | jamais |
| Conjoncture | `finance`, `economy`, `geopolitics` | +7 j | +30 j | 0,15 | non |
| Technique | `it`, `coding`, `ai`, `cybersecurity` | +30 j | +90 j | 0,15 | seulement si version/date en mémoire |
| Général | `general` | +14 j | +60 j | 0,1 | non |
| Stable | `academic`, `medical`, `legal`, `astronomy`, `chemistry`, `physics`, `mathematics`, `psychology`, `history`, `mythology`, `science_other` | +180 j | +365 j | 0,1 | oui si ≥2 hits et `time_range == "any"` |

- `time_range != "any"` ⇒ aucun court-circuit et mémoire plus vieille que la
  fenêtre **exclue** (comparaison sur `published_at`, pas `stored_at`).
- **Récence ≠ fraîcheur** : `recency_weight` ne sert que de départage à faible
  poids (0,1–0,2).
- **Purge** : passe quotidienne qui supprime physiquement les fenêtres expirées
  (`_delete_by_query` `range valid_to < now`, boucler par pages de 10 000) ; un
  bouton « oublier la catégorie » ; la suppression d'un utilisateur emporte son
  magasin.

### 5.3 Lecture — trois moments, pas un panneau séparé

1. **Avant la récupération** : un rappel court sur le brief (tronqué ~600 car),
   une fois par catégorie distincte du lot, budget ~**200 ms**, **fail-open**
   (timeout/5xx = mémoire vide, jamais d'exception). Il alimente : la liste des
   URL déjà connues donnée à `sel_LLM` (elle cesse de re-sélectionner ce qu'on a
   déjà lu), le plan de recherche (réduire les ensembles de mots-clés), et la
   réserve de scraping (ne pas re-télécharger une page connue et valide).
2. **Pendant la fusion** : les extraits rappelés entrent comme **troisième
   branche du classement par rang (RRF)**, avec un poids délibérément inférieur
   à une source fraîche — la mémoire ne peut ni être noyée ni dominer, et comble
   les trous quand le scraping s'écroule. Chaque extrait garde son URL et sa
   citation exacte : la vérification lexicale des citations continue de
   fonctionner contre le texte stocké, et l'UI peut dire « source connue, non
   re-fetchée ».
3. **À la synthèse** : bloc borné (≤5 hits, ≤400 car chacun), balisé, daté,
   marqué « peut être périmé, non citable » — **jamais transformé en `Passage`**.

Sécurité : la mémoire contient du texte web → balisage identique à
`<web_source>`, traitée comme source externe, **jamais** dans la vérification
des citations. Filtre au rappel : `terms metadata.kind: [synthesis, passage]`
(notes d'agent exclues du rappel pipeline).

### 5.4 Surface MCP et clients

Un serveur MCP ne pousse pas dans le prompt du client : matrice honnête de
compatibilité — outils spontanés → mémoire complète (rappel, note, oubli) ;
outils sur demande explicite → consigne d'initialisation ; ressources/prompts
seulement → fiches consultables à la main ; ni outils ni ressources → **aucune
mémoire personnelle, et l'application doit le dire** (pas de silence). Trois
modes d'exposition, état de compatibilité **visible par client**, jetons
restreints par client (lecture seule possible). Désactivation **par cran**, deux
mémoires indépendantes : éteindre retire les outils et exclut le namespace des
prompts ; rien n'est supprimé, tout reste exportable/effaçable ; aucune
contamination croisée (donnée personnelle jamais dans la mémoire de recherche et
inversement).

---

## 6. Accords entre les documents (convergence)

1. **Problème** : pipeline qui paye puis jette ; mémoriser ce qui est déjà payé.
2. **Écarter** Mem0/Hindsight/Supermemory et MemPalace comme bibliothèque ;
   verbatim sans résumé à l'ingestion de la mémoire de recherche.
3. **XERJ `/_memory`** est le socle de stockage/recherche (sidecar selon la
   synthèse complète ; backend distant optionnel selon la réponse finale) ;
   **`/_facts` jamais** (option C : couche claims réimplémentée par nous).
4. **Fenêtre `valid_from`/`valid_to` + `as_of`**, pas un TTL ; `valid_to`
   obligatoire ; supersession par fermeture de l'ancienne fenêtre ; purge
   physique périodique (plafond 10 000/appel, boucler).
5. **Ids sha256 déterministes + `dedup: false`** ; réécriture du même id =
   mise à jour idempotente.
6. **5 classes de fraîcheur identiques** (périssable / conjoncture / technique /
   général / stable) avec les mêmes catégories et les mêmes ordres de grandeur
   de fenêtres ; fraîcheur ancrée sur `published_at` sinon `fetched_at` (epoch ms
   en metadata, `stored_at` n'étant pas renvoyé) ; `recency_weight` = départage
   faible 0,1–0,2, jamais politique de fraîcheur.
7. **Écriture asynchrone identique** : file bornée (256), un worker, 1 retry,
   timeout 2 s, drop plutôt que blocage, après la réponse ; profil rapide →
   ≤5 meilleurs `Passage.quote`.
8. **Rappel unique avant les fournisseurs** : requête = brief tronqué ~600 car,
   k=5, budget ~200 ms (150 ms proposé puis écarté), fail-open, filtre
   `metadata.kind` pour exclure les notes.
9. **Court-circuit** par règles déterministes uniquement (classe stable,
   `time_range == "any"`, ≥2 hits, `valid_to` futurs) — jamais sur
   actualité/finance/réseaux sociaux ; en mode agent c'est l'agent qui décide.
10. **Anti-empoisonnement** : contenu web balisé comme non fiable à l'écriture,
    jamais dans la vérification des citations, jamais de note non sourcée dans le
    rappel pipeline.
11. **XERJ sans ACL par namespace** → réseau privé + clé API, auth activée,
    jamais `--insecure`.
12. **MCP ne pousse pas dans le prompt** → outils + consigne d'initialisation,
    compatibilité visible par client.
13. **Deux mémoires séparées** (recherche / personnelle), désactivation par
    cran, aucune donnée supprimée à la désactivation, pas de contamination
    croisée.
14. **Kotaemon ES = BM25 pur** → architecture D écartée.
15. **TTL par classe de fraîcheur** est réaliste tel quel : `_page_caches` est
    déjà indexé par TTL.
16. **Statut** : rien n'existe dans le code (grep vide), travail non commencé.

## 7. Avis contraires relevés, et leur résolution

| # | Sujet | Avis A (`Mémoire synthèse complète.md`) | Avis B (`Modification mempalace et XERJ.md`) | Résolution |
| :-- | :-- | :-- | :-- | :-- |
| 1 | **Socle par défaut** | XERJ en sidecar dans le compose, épinglé `v1.0.0-rc.105`, `--embed-mode proxy` | Socle **local par défaut** (dossier utilisateur, index lexical intégré) ; XERJ second backend, jamais défaut, à cause de l'absence d'ACL par namespace et du mapping 384 figé | **B (réponse finale à Pierre)** : local par défaut, XERJ optionnel |
| 2 | **Modèle d'embedding** | Modèle **384 dédié** multilingue derrière le proxy (`paraphrase-multilingual-MiniLM-L12-v2`) | **Un seul embedder** : celui déjà choisi par l'utilisateur pour son RAG (ONNX 640 dim), jamais un second — sinon scores incomparables et double coût | **B** |
| 3 | **Dédup** | sha256 déterministe + `dedup: false` ; la sonde kNN k=1 sans filtre est un piège | sha256 + **near-dup vectorielle** en plus | **A** : pas de near-dup vectorielle |
| 4 | **Seuil de score** | Aucun seuil interprétable (rang RRF) : ni court-circuit ni abstention par score | Abstention si le meilleur score est sous un seuil | **A** (et B final rejoint A : règles déterministes) |
| 5 | **`recency_weight`** | 0,1–0,2, départage faible ; mesure `stored_at` donc pas la fraîcheur (02 bat 03 qui proposait 0,8) | 1ʳᵉ partie : `recency_weight` comme signal de fraîcheur avec demi-vie par type ; réponse finale : rejoint A | **A** : 0,1–0,2, fraîcheur via `valid_to` |
| 6 | **LLM à l'ingestion** | Zéro appel LLM à l'écriture pour la mémoire de recherche | Claimifier **LLM batch hors ligne** pour la couche faits (option C) | Compromis retenu (B final) : zéro LLM pour la mémoire de recherche (verbatim) ; LLM batch toléré **uniquement** pour les faits personnels, à confiance basse |
| 7 | **Mémoire et fusion** | Consommation par prompts uniquement (liste d'URL connues → `sel_LLM` ; bloc confiné → `sum_LLM`) | Extraits mémoire = **3ᵉ branche du RRF** à poids inférieur, en plus des injections prompt | **B final** : branche de fusion + injections prompt |
| 8 | **Surface MCP** | `MEMORY_MODE = off\|search\|agent`, 2 outils (`memory_recall`, `memory_note`) en mode agent | ~6 outils + matrice de compatibilité à 4 lignes + 3 modes d'exposition + état visible par client | **B final**, avec la désactivation par cran de A |
| 9 | **Rerank** | Ne jamais activer le rerank XERJ (juge externe, 30 docs) | Leur cross-encoder local n'a pas battu l'hybride ; B final : reranker **tête du lot seulement**, en passe de qualité | Pas de rerank au démarrage ; tête du lot en passe de qualité |
| 10 | **Méthode : mesurer d'abord ou construire** | 6 tests de 5–30 min avant de coder ; instrumentation en mode ombre | Plan P0–P3 avec évaluation 100–200 questions et critères d'arrêt (gain < 5 pts nDCG@10 → stop). **Pierre tranche** : « tester mon utilisation ne dira rien sur l'utilisation des autres » | **Pierre** : construction directe + instrumentation en mode ombre (taux de rappel non vide, p95 du rappel, part d'URL déjà connues, scrapes évités, mémoire périmée injectée, taux de réponse mémoire erronée = seul chiffre déclenchant un retour arrière) |
| 11 | **Organisation des espaces** | Un namespace `/_memory/{catégorie}` par catégorie, notes `kind=note` exclues du rappel | `web-{domaine}` / `identity-{agent}` | **B final** : recherche par catégorie applicative (3 granularités) + magasin de faits séparé — cohérent avec la séparation web/perso de A |
| 12 | **Couches L0–L3 de MemPalace** | Non mentionnées | « Garder le concept des 4 couches + budget de réveil » (idée centrale) | **Non retenu** dans la réponse finale (remplacé par les 3 granularités) |
| 13 | **Nombre de catégories** | 21 (code) contre « 22 » (02) et 20 (1.md) | — | **21**, correction tranchée |
| 14 | **Budget de rappel** | 200 ms (01 proposait 150 ms) | « budget serré » sans chiffre | **200 ms** |

## 8. Ordre de construction retenu

1. **Socle + écriture recherche** d'abord (fenêtres, ids déterministes, shard
   par utilisateur, oubli) — la mémoire écrit sans parler, on vérifie qu'elle
   ne se duplique pas.
2. **Lecture** : branche de fusion avec son poids, liste d'URL connues, filtre
   de fraîcheur, champ de trace disant ce que la mémoire a apporté,
   court-circuit réservé aux classes stables.
3. **Mémoire personnelle** : modèle de faits, outils, revue, suppression, les
   trois expositions MCP, cloisonnement des jetons, extraction de fond.
4. **Passe de qualité** (là où « bonne » se gagne) : choix et vérification
   multilingue du modèle d'embedding, poids de fusion par catégorie, reranker
   tête de lot seulement, seuils de quasi-doublon, **tests d'empoisonnement**
   (une page hostile entrée en mémoire reste hostile pour toutes les recherches
   suivantes — seul risque justifiant un test dédié).

Non négociables : version XERJ épinglée et contrat testé au démarrage
(`GET /v1/embedding/identity` doit répondre `proxy` + modèle — refus de démarrer
plutôt que dégradation silencieuse en `lexical`) ; embedder choisi avant la
première écriture ; `valid_to` obligatoire ; ne jamais passer de `vector`
manuels avec `hybrid: true`, ni activer `dedup`, ni seuiller un score.

## 9. Tests et limites ouvertes

| # | Test (5–30 min) | Débloque |
| :-- | :-- | :-- |
| 1 | XERJ + embedder 384 + `proxy` : store puis `_recall hybrid` | la voie principale sans pré-création d'index |
| 2 | Filtre `terms` sur `metadata.kind` / `metadata.url_keys` | exclusion des notes et liste d'URL côté serveur |
| 3 | `_delete_by_query` avec `range valid_to` | la purge et son plafond 10 000 |
| 4 | Latence `_recall` (embedder local vs API distante) | le budget 200 ms |
| 5 | `len(embedding) == 384` sur l'endpoint choisi | wrapper ou non |
| 6 | Nom des champs du corps d'écriture (`text` vs `content`) | ne pas coder 200 lignes avant ce test de 30 s |

**Limites assumées** : aucun binaire XERJ lancé (tout vient de la lecture du
code) ; les chiffres de simplicité sont des jugements, pas des mesures ; les
gains (appels API, scrapes évités) sont des attentes à valider par
l'instrumentation ; chiffres XERJ (BEIR, 220 ms, 42 $/M questions) et MemPalace
(96,6 % R@5 LongMemEval) **auto-déclarés, non reproduits** ; `layers.py` de
MemPalace non lu.

## 10. Sources

- `Mémoire/Mémoire synthèse complète.md` (2026-12-10) et
  `Mémoire/Modification mempalace et XERJ.md` (2026-12-10), dossier `Mémoire/`.
- Code local vérifié : `categories.py:30-51,587-595` · `models.py:620-657` ·
  `orchestrator.py:3350,3518,3716,3859` · `config.py:209,1176,1179` ·
  `scrape.py:701-710,973` · `flowsettings.py:168,407` · `docker-compose.yml` ·
  `kotaemon/storages/docstores/elasticsearch.py` ·
  `kotaemon/indices/vectorindex.py:167-220`.
- XERJ : dépôt `xerj-org/xerj` @ `6dc137b`, tag `v1.0.0-rc.105` (`memory_api.rs`,
  `config.rs`, `ES_COMPATIBILITY.md`, `XERJ_QUERY_1.md`, `MODEL_BUNDLE.md`,
  `SECOND_BRAIN.md`).
