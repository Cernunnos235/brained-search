<div align="center">

# brained_search

**Recherche unifiée documents + web, avec des réponses sourcées.**

Une application de recherche et de questions/réponses auto-hébergée : elle croise
les documents que vous avez indexés avec les résultats du web, puis rédige une
réponse dont chaque affirmation est rattachée à un passage vérifié — et qui
déclare explicitement ce qu'elle n'a pas pu établir.

[English](README.md) | **Français**

![Aperçu](docs/images/preview.png)

</div>

---

## Sommaire

- [Ce qu'est cette application](#ce-quest-cette-application)
- [Déroulement d'une recherche](#déroulement-dune-recherche)
- [Fonctionnalités](#fonctionnalités)
- [Prérequis](#prérequis)
- [Installation](#installation)
  - [Option A — Docker (recommandé)](#option-a--docker-recommandé)
  - [Option B — En local, sans Docker (Linux)](#option-b--en-local-sans-docker-linux)
  - [Premier lancement](#premier-lancement)
- [Configuration](#configuration)
  - [1. `.env` — clés d'API et réglages d'exécution](#1-env--clés-dapi-et-réglages-dexécution)
  - [2. `flowsettings.py` — pools de modèles et stockage](#2-flowsettingspy--pools-de-modèles-et-stockage)
  - [3. `searxng/settings.yml` — moteur de recherche web](#3-searxngsettingsyml--moteur-de-recherche-web)
  - [4. Dans l'interface](#4-dans-linterface)
- [Utiliser l'application](#utiliser-lapplication)
- [Exposer la recherche à des agents (MCP)](#exposer-la-recherche-à-des-agents-mcp)
- [Modes de service](#modes-de-service)
- [Développement](#développement)
- [Dépannage](#dépannage)
- [Licence et crédits](#licence-et-crédits)

---

## Ce qu'est cette application

`brained_search` est une application construite sur
[Kotaemon](https://github.com/Cinnamon/kotaemon). Elle conserve tout ce que
Kotaemon apporte — indexation de documents, récupération hybride, interface
Gradio, gestion des utilisateurs, registres de LLM/embeddings/rerankers, serveur
MCP — et y ajoute un **moteur de recherche unifié** qui interroge en même temps
l'index RAG interne et le web, fusionne les résultats et produit une synthèse
citée.

Un seul logiciel, trois surfaces :

| Surface                     | Ce qu'elle est                                                                                                                                                                                                      |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Interface Gradio**        | Chat sur vos documents, collections documentaires, onglet **Unified search** (RAG + Web), Resources et Settings.                                                                                                    |
| **Endpoint MCP**            | Le même moteur exposé comme outils (`brained_search`, `deep_brained_search`, `fast_search`, `rag_search`, `list_collections`, `settings`, `get_source`) à tout client MCP, en streamable HTTP avec un bearer token. |
| **Moteur de recherche web** | Une instance SearXNG (non modifiée, AGPL-3.0), appelée en HTTP, avec son cache dans Valkey.                                                                                                                         |

L'interface et l'endpoint MCP tournent dans le **même processus** (`app.py`) :
ils partagent donc les index chargés, les droits utilisateur et les modèles.
L'endpoint MCP vit dans le conteneur de l'application : c'est le seul endroit où
ces éléments sont disponibles.

## Déroulement d'une recherche

```
brief + ensembles de mots-clés ─┬─► RAG    (1 requête / ensemble, BM25 + vectoriel) ─┐
                                └─► SearXNG (requêtes + variantes sel_LLM) ──────────────┤
                                                                                      ▼
                       fusion RRF → reranking → plafonds (passages, tokens,
                       par URL, par domaine) → sum_LLM (JSON structuré)
                                                                                      ▼
                       vérification des citations → SearchResult
                       (affirmations, passages, contradictions, manquants,
                        erreurs partielles, trace)
```

- **Brief** : description libre obligatoire de ce que vous cherchez, pourquoi, et
  sous quelles contraintes.
- **Ensembles de mots-clés** : une ligne par requête, termes séparés par des
  virgules ; une expression de plusieurs mots reste un seul terme, sans
  guillemets ajoutés (seuls ceux que vous saisissez sont transmis).
- **Plan de recherche (interface seulement)** : sel_LLM déduit du seul brief 2 à 4
  requêtes, les langues de recherche, la fraîcheur et la catégorie SearXNG
  (`general`, `news`, `science`, `it`) ; il ne remplit que les champs laissés
  vides. Les clients MCP envoient toujours leurs propres mots-clés : aucun plan
  n'y est généré.
- **Profils** : ce sont les trois outils de recherche — l'onglet « Unified
  search » et les agents du chat tournent sur les mêmes réglages que
  `fast_search`, `brained_search` et `deep_brained_search`. Le profil
  pré-remplit les limites (une valeur explicite dans l'interface l'emporte
  toujours, y compris pour _augmenter_ une limite) et fixe ce que l'outil
  équivalent n'expose pas : aucune variante de requête hors
  `deep_brained_search`, pas de synthèse sum_LLM pour `fast_search` (extraits
  classés seulement), second tour systématique pour `deep_brained_search`, et
  3 / 3 / 5 ensembles de mots-clés au plus.

| Profil (outil)        | URL max | Passages | Tokens | Délai | Variantes  | Second tour | Synthèse sum_LLM | Ensembles de mots-clés |
| --------------------- | ------- | -------- | ------ | ----- | ---------- | ----------- | ---------------- | ---------------------- |
| `fast_search`         | 4       | 28       | 45 k   | 27 s  | figées à 0 | décoché     | non (extraits)   | 3                      |
| `brained_search`      | 8       | 40       | 60 k   | 87 s  | figées à 0 | libre       | oui              | 3                      |
| `deep_brained_search` | 15      | 80       | 120 k  | 159 s | 3          | forcé       | oui              | 5                      |

Les trois profils plafonnent les passages par URL à 7 (résultats par requête et
top-k RAG : 25 et 15 pour `fast_search`, 20 et 15 pour `brained_search`, 30 et
25 pour `deep_brained_search`). Le serveur MCP continue d'envoyer ses propres
valeurs explicitement et peut toujours surcharger les paramètres qu'il expose :
les trois chemins partagent les mêmes valeurs par défaut sans que l'interface
change le comportement du MCP.

`fast_search` plafonne en plus **chaque étape** (`PROFILES["fast"]["stage_caps"]` :
recherche Web 8,5 s, présélection sel_LLM 6 s, scraping 12,5 s). Sans ces quotas, une
seule étape lente (instance SearXNG à ses 25 s de délai avec reprises, page qui
ne répond pas) consommait la deadline de 27 s : les étapes suivantes ne
recevaient plus rien et l'appel rendait **zéro** passage à l'échéance, juste
quand un client à 30 s de timeout coupe. Les trois quotas font exactement ces
27 s (la lecture prend le reste), ce qui laisse 3 s de marge sous la coupure du
client (sérialisation, transport). Le
travail déjà fait est conservé : une branche ou une page coupée ne jette plus ce
que l'autre a rendu.

## Fonctionnalités

**Recherche**

- RAG hybride (plein texte + vectoriel) sur vos collections, avec les droits
  utilisateur appliqués dans le retriever.
- Résultats web via SearXNG : plusieurs moteurs, suspension automatique d'un
  moteur signalé en échec par SearXNG, tentatives, cache partagé, filtres de
  fraîcheur et de langues.
- Second fournisseur web optionnel (API LangSearch) interrogé **en parallèle**
  de SearXNG : ses résultats s'ajoutent aux siens, et l'ensemble part en un
  seul appel de présélection à sel_LLM. Nécessite une `LANGSEARCH_API_KEY` (champ
  de l'interface ou `.env`) ; un fournisseur en échec n'annule pas l'autre.
- Plan de recherche automatique (interface) : un appel sel_LLM transforme le brief
  en 2 à 4 requêtes, avec les langues, la fraîcheur et la catégorie SearXNG —
  plus besoin d'écrire les ensembles de mots-clés à la main. Jamais utilisé par
  l'endpoint MCP.
- sel_LLM présélectionne les URL à scraper (petit modèle économique) ; fusion RRF →
  reranking (désactivé par défaut, activable) → plafonds stricts de passages,
  tokens, URL et domaines.
- Réponses sourcées : chaque affirmation porte ses preuves et un niveau de
  confiance ; les citations peuvent être vérifiées (lexical et LLM juge, trois
  options décochées par défaut), les affirmations contredites ou non étayées
  sont signalées, les informations manquantes sont listées.
- Chaque URL écartée est affichée avec son motif ; la trace complète et les
  erreurs partielles sont disponibles, avec export Markdown/JSON.
- Second tour optionnel ciblé sur les informations encore manquantes.
- Délais par requête : sum_LLM, sel_LLM et le juge de citations reçoivent le temps
  restant, plafonné par leur propre délai.
- Délais par étape : le profil `fast` plafonne recherche Web, présélection et
  scraping (`stage_caps`), et le scraping rend les pages déjà lues quand son
  quota expire ; sur le chemin brut la lecture s'arrête en plus 1 s avant
  l'échéance (`SCRAPE_RETURN_MARGIN_S`), donc ses pages sont **rendues** au lieu
  d'être annulées avec leur branche — une étape lente ne produit plus un appel
  vide à l'échéance.
- Calcul hors boucle : l'extraction Trafilatura et le découpage en passages
  tournent dans un pool dédié (`scrape._CPU_POOL`) au lieu de bloquer la boucle,
  donc les pages d'un même scraping se téléchargent réellement en parallèle
  (les trois profils, résultat identique).

**Documents et chat**

- Connexion multi-utilisateurs, collections privées et publiques, dépôt et
  indexation de documents, analyse multi-format.
- Chat avec citations et visionneuse PDF intégrée ; `@WebSearch` dans le chat
  passe par le même fournisseur SearXNG que la recherche unifiée (mêmes
  tentatives, cache, sélection et suspension de moteurs).
- Trois agents sélectionnables dans l'onglet CHAT (« Reasoning method »), tous
  trois **clients MCP** : chacun reçoit exactement la surface d'outils de
  l'endpoint MCP — mêmes noms, descriptions, schémas d'arguments et erreurs,
  même sélection d'outils (Resources → Outils MCP, sinon `BRAINED_MCP_TOOLS`) —
  et aucun autre contexte n'est injecté. Un agent **rapide** (`fast_search`), un
  agent de **recherche profonde** (`deep_brained_search` : affirmations
  vérifiées, contradictions, informations manquantes, trace) et un agent
  d'**optimisation** (prompt tiré de `optimization-agent-system-prompt.md`,
  répondant uniquement par les outils MCP, donc testé dans les conditions d'un
  chatbot externe branché en MCP). Le modèle doit savoir appeler des outils :
  sinon l'agent produit une erreur explicite, jamais un repli interne muet.
- Registres de LLMs, embeddings et rerankers, modifiables depuis l'interface.

**Sécurité et robustesse**

- Scraping sortant limité à HTTP/HTTPS, adresses privées, loopback, link-local
  et de métadonnées cloud refusées **à chaque redirection**.
- Protection contre le DNS rebinding : le nom est résolu une seule fois, les IP
  sont validées, puis la connexion est épinglée sur une IP validée.
- Téléchargements bornés : lecture en flux respectant la taille max pendant la
  lecture, `robots.txt` respecté par défaut, repli Jina Reader désactivable
  (il couvre les pages courtes, les erreurs HTTP, les délais de lecture et les
  contenus binaires, jamais un refus de nos gardes comme SSRF ou robots.txt),
  contenu web traité comme une donnée non fiable dans les prompts LLM.
- MCP en HTTP toujours derrière un bearer token ; l'endpoint ne démarre pas sans.

## Prérequis

|                 |                                                                                                                                                                                                                   |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python          | ≥ 3.10 (l'image Docker utilise 3.11)                                                                                                                                                                              |
| Docker          | optionnel, pour l'installation recommandée                                                                                                                                                                        |
| Paquets système | `poppler-utils`, `libmagic1` (PDF et détection de type) ; formats bureautiques, transcription audio, extraction figures/tableaux et LightRAG nécessitent les options de construction plus lourdes (voir plus bas) |
| Réseau          | HTTPS sortant pour les API de modèles, les moteurs web, et `install.sh`                                                                                                                                           |
| Accès modèles   | au moins une clé de fournisseur LLM (OpenAI, OpenRouter, DeepSeek, Z.AI, Kimi, Mistral, Anthropic, Google, Azure, LLM Gateway, Ollama Cloud… ou un Ollama local)                                                  |

## Installation

### Option A — Docker (recommandé)

La pile Compose lance trois services : `kotaemon` (interface + endpoint MCP),
`searxng` (recherche web) et `valkey` (cache).

```bash
# 1. Génère la clé secrète SearXNG et le token du serveur MCP
./scripts/init_stack.sh

# 2. Construit et démarre
docker compose up --build
```

Ouvrez ensuite **http://localhost:7861**.

`scripts/init_stack.sh` :

- remplace `CHANGE_ME_INIT_STACK` dans `searxng/settings.yml` par une clé
  aléatoire (la pile refuse de démarrer avec la valeur d'exemple) ;
- crée `.env` avec un `BRAINED_MCP_TOKEN` généré et `KOTAEMON_PORT` ;
- valide `docker-compose.yml` et vérifie la connectivité entre services si la
  pile tourne déjà.

Commandes utiles :

```bash
docker compose logs -f kotaemon      # journaux de l'application
docker compose down                  # arrêt (les données restent dans le volume)
docker compose up -d                 # relance après modification du .env
```

Points à connaître :

- **Seul le port de l'interface est publié.** SearXNG (8080), Valkey (6379) et
  l'endpoint MCP (8765) restent sur le réseau interne Compose. Pour joindre
  l'endpoint MCP depuis l'hôte, publiez explicitement `127.0.0.1:8765:8765`.
- **Les données vivent dans le volume `kotaemon_app_data`**
  (`/app/ktem_app_data`) : base SQLite, docstore, vectorstore, modèles
  téléchargés, `gradio_tmp`. Supprimer le volume supprime vos collections.
- **La construction par défaut est volontairement allégée** : PDF/HTML/XLSX et
  recherche web. Pour retrouver les capacités complètes de Kotaemon :

  ```bash
  INSTALL_OFFICE=true INSTALL_AUDIO=true INSTALL_DOCLING=true INSTALL_LIGHTRAG=true \
    docker compose build
  ```

  (`INSTALL_OFFICE` = `.doc/.docx/.xls/.pptx`, `INSTALL_AUDIO` = transcription,
  `INSTALL_DOCLING` = extraction figures/tableaux, `INSTALL_LIGHTRAG` = index
  LightRAG). Les étages `paddle` et `ollama` de l'image existent mais ne sont pas
  utilisés par cette pile.

- **Le port 7861** permet de faire tourner en même temps l'image Kotaemon
  d'origine (7860). Changez-le avec `KOTAEMON_PORT` dans `.env`.
- Dans le conteneur, l'URL du moteur web est fixée par Compose
  (`SEARXNG_URL=http://searxng:8080`) ; le lanceur `brained` n'est pas utilisé.

### Option B — En local, sans Docker (Linux)

`install.sh` installe l'application sans Docker, sans torch et sans roues CUDA
(~2 Go évités), et installe un SearXNG embarqué dans son propre venv.

```bash
# depuis une copie du dépôt
./install.sh

# ou à distance
BRAINED_REPO_URL=<git-url-de-ce-dépôt> bash install.sh
```

Ce que fait le script :

1. installe [`uv`](https://astral.sh/uv) si absent ;
2. crée le venv de l'application avec `uv sync`, en excluant `torch`,
   `torchvision`, `triton` et les roues `nvidia-*` — les embeddings passent par
   une API ou par ONNX/fastembed en local ;
3. télécharge l'archive source de SearXNG dans
   `~/.local/share/brained-search/searxng` avec `curl` et `tar` (sans `git`),
   **à un commit figé** — `2026.11.6-ac11e14c5`, la même version que l'image
   épinglée dans `docker-compose.yml`, jamais `master` ; une archive laissée par
   une installation antérieure non épinglée est remplacée. Il installe ensuite
   ses dépendances dans un venv séparé et écrit une configuration locale
   (`127.0.0.1:8888`, clé secrète régénérée) ;
4. installe le lanceur `brained` dans `~/.local/bin` ;
5. installe au mieux `poppler-utils` et `libmagic1` via `apt` si disponible.

Ensuite :

```bash
export PATH="$HOME/.local/bin:$PATH"
brained
```

`brained` démarre le SearXNG embarqué (sauf si `SEARXNG_URL` est déjà défini),
attend son `/healthz`, exporte `SEARXNG_URL`, lance `app.py` et arrête SearXNG à
la sortie. Si SearXNG ne démarre pas, la branche web est désactivée et la
branche RAG continue de fonctionner.

Chemins et ports modifiables avant de lancer `install.sh` :
`BRAINED_DATA_DIR` (défaut `~/.local/share/brained-search`),
`BRAINED_BIN_DIR` (défaut `~/.local/bin`),
`BRAINED_SEARXNG_PORT` (défaut `8888`),
`BRAINED_SEARXNG_PYTHON` (défaut `3.12` : version du venv SearXNG, qui exige
Python ≥ 3.11, contrairement aux 3.10 figés pour l'application).

### Premier lancement

1. Au premier démarrage, un **assistant de première configuration** demande un
   fournisseur et des modèles. Vous pouvez l'éviter en configurant `.env` avant.
2. Avec la gestion des utilisateurs activée (par défaut), un onglet
   **Welcome / connexion** apparaît. L'administrateur initial est `admin` /
   `admin` — changez-le avec `KH_FEATURE_USER_MANAGEMENT_ADMIN` et
   `KH_FEATURE_USER_MANAGEMENT_PASSWORD`, ou mettez
   `KH_FEATURE_USER_MANAGEMENT=false` pour un usage mono-utilisateur.
3. Sans clé d'API, le modèle d'embeddings ONNX local (Harrier OSS v1 270M,
   multilingue) est téléchargé à la première indexation (~345 Mo pour la
   variante int8 par défaut ; seule la variante nommée par
   `LOCAL_EMBEDDINGS_ONNX_FILE` est téléchargée — fp16 553 Mo, q4f16 172 Mo).
   Une clé LLM
   reste nécessaire pour la synthèse.

## Configuration

Quatre endroits, du plus fréquemment modifié au moins fréquemment :

| Où                     | Ce que l'on y configure                                                                                             |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `.env`                 | clés d'API, réglages de recherche, endpoint MCP, ports, mode de service et authentification                         |
| `flowsettings.py`      | pools de modèles (LLMs, embeddings, rerankers), stockages, index, pipelines de raisonnement, répertoires de données |
| `searxng/settings.yml` | moteurs, catégories, format JSON, cache, délais du moteur de recherche web                                          |
| Interface              | options par recherche, réglages par collection, et sélection des outils MCP                                         |

### 1. `.env` — clés d'API et réglages d'exécution

```bash
cp .env.example .env
```

`.env` est lu par `python-decouple` depuis la racine du dépôt. Il est listé dans
`.dockerignore` : il n'est jamais copié dans l'image, le conteneur reçoit sa
configuration par Compose.

> **Note Docker** — Compose ne transmet que les variables listées dans le bloc
> `environment:` de `docker-compose.yml`. Les variables ci-dessous le sont déjà ;
> pour toute autre variable, ajoutez-la aussi à ce bloc. Sans Docker, toutes les
> variables du `.env` sont lues directement.

#### Fournisseurs de modèles

| Variable                                                                                                                                    | Défaut                                                                                                              | Rôle                                                                                                                                                       |
| ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `OPENAI_API_KEY`, `OPENAI_API_BASE`, `OPENAI_CHAT_MODEL`, `OPENAI_EMBEDDINGS_MODEL`                                                         | – / `https://api.openai.com/v1`                                                                                     | LLM + embeddings OpenAI (jamais par défaut)                                                                                                                |
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_CHAT_DEPLOYMENT`, `AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT`, `OPENAI_API_VERSION` | –                                                                                                                   | Azure OpenAI                                                                                                                                               |
| `OPENROUTER_API_KEY`, `OPENROUTER_API_BASE`, `OPENROUTER_FLASH_MODEL`, `OPENROUTER_EMBEDDINGS_MODEL`, `OPENROUTER_RERANK_MODEL`             | – / `baidu/ernie-5.5-flash-preview:free`, `nvidia/nemotron-3.5-embed-1b:free`, `nvidia/nemotron-3.5-rerank-8b:free` | Seule source des modèles par défaut : ERNIE 5.5 Flash (Baidu) pour le LLM (donc « LLM for relevant scoring »), Nemotron pour les embeddings et le reranker |
| `DEEPSEEK_API_KEY`, `DEEPSEEK_API_BASE`, `DEEPSEEK_CHAT_MODEL`, `DEEPSEEK_REASONER_MODEL`                                                   | – / `deepseek-chat`, `deepseek-reasoner`                                                                            | DeepSeek (aussi très bien comme sel_LLM économique)                                                                                                        |
| `ZAI_API_KEY`, `ZAI_API_BASE`, `ZAI_CHAT_MODEL`                                                                                             | – / `glm-4.6`                                                                                                       | Z.ai (Zhipu GLM)                                                                                                                                           |
| `MOONSHOT_API_KEY`, `MOONSHOT_API_BASE`, `KIMI_CHAT_MODEL`                                                                                  | – / `kimi-k2-0905-preview`                                                                                          | Kimi (Moonshot)                                                                                                                                            |
| `LLMGATEWAY_API_KEY`, `LLMGATEWAY_API_BASE`, `LLMGATEWAY_CHAT_MODEL`, `LLMGATEWAY_EMBEDDINGS_MODEL`                                         | – / `https://api.llmgateway.io/v1`, `deepseek-v4.1-flash`, `text-embedding-3-small`                                 | LLM Gateway (agrégateur OpenAI-compatible, 250+ modèles, embeddings inclus)                                                                                |
| `MISTRAL_API_KEY`, `ANTHROPIC_API_KEY`                                                                                                      | –                                                                                                                   | Mistral, Anthropic                                                                                                                                         |
| `GOOGLE_API_KEY`, `GOOGLE_CHAT_MODEL`, `GOOGLE_EMBEDDINGS_MODEL`                                                                            | – / `gemini-3.8-flash`, `gemini-embedding-001`                                                                      | Google AI (jamais par défaut)                                                                                                                              |
| `OLLAMA_API_KEY`, `OLLAMA_API_BASE`, `OLLAMA_CHAT_MODEL`                                                                                    | – / `https://ollama.com/v1`, `gpt-oss:20b`                                                                          | Ollama Cloud (modèles hébergés Ollama, sans Ollama local)                                                                                                  |
| `LOCAL_MODEL`, `LOCAL_MODEL_EMBEDDINGS`, `KH_OLLAMA_URL`                                                                                    | `qwen4:8b`, `nomic-embed-text`, `http://localhost:11434/v1/`                                                        | Modèles Ollama locaux                                                                                                                                      |
| `LOCAL_EMBEDDINGS_MODEL`, `LOCAL_EMBEDDINGS_ONNX_FILE`                                                                                      | `onnx-community/harrier-oss-v1-270m-ONNX`, `onnx/model_quantized.onnx`                                                     | Embeddings ONNX locaux (sans torch ni GPU)                                                                                                          |
| `FAST_EMBED_MODEL`                                                                                                                          | `BAAI/bge-base-en-v1.5`                                                                                             | Modèle fastembed alternatif                                                                                                                                |
| `JINA_API_KEY`                                                                                                                              | –                                                                                                                   | Repli Jina Reader quand l'extraction locale échoue                                                                                                         |

Un modèle n'est enregistré dans le pool que si sa clé est présente : un
fournisseur non configuré n'encombre pas l'interface, et les valeurs d'exemple
(`your-key`, `<YOUR_OPENAI_KEY>`) sont traitées comme absentes. Chaque entrée
du pool porte le nom précis du modèle (ex. `baidu/ernie-5.5-flash-preview:free`,
`nvidia/nemotron-3.5-rerank-8b:free`, `onnx-community/harrier-oss-v1-270m-ONNX`) :
c'est ce nom qui s'affiche dans tous les menus et qu'attendent
`BRAINED_LLM1_NAME`, `BRAINED_LLM2_NAME`, `BRAINED_RERANKER_NAME` et
`BRAINED_VERIFIER_NAME`. Les installations créées avant cette convention sont
migrées automatiquement au démarrage (entrée renommée, drapeau « default »
conservé) et les anciens noms restent acceptés dans les réglages existants.

#### Recherche unifiée (préfixe `BRAINED_`)

| Variable                                                                                         | Défaut                                                          | Rôle                                                                                                                                                                                                                                                                                                                      |
| ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SEARXNG_URL`                                                                                    | `http://searxng:8080` (Docker)                                  | Instance SearXNG ; non défini en local = instance embarquée                                                                                                                                                                                                                                                               |
| `SEARXNG_TIMEOUT_S`                                                                              | `25`                                                            | Délai HTTP SearXNG                                                                                                                                                                                                                                                                                                        |
| `BRAINED_MCP_TOKEN`                                                                              | vide                                                            | Bearer token de l'endpoint MCP ; vide = endpoint désactivé                                                                                                                                                                                                                                                                |
| `BRAINED_MCP_USER`                                                                               | `default`                                                       | Utilisateur dont les droits de lecture s'appliquent au MCP                                                                                                                                                                                                                                                                |
| `BRAINED_MCP_HOST`, `BRAINED_MCP_PORT`                                                           | `127.0.0.1`, `8765`                                             | Écoute MCP (`0.0.0.0:8765` sous Compose)                                                                                                                                                                                                                                                                                  |
| `BRAINED_MCP_ENABLED`                                                                            | actif                                                           | `false` désactive l'endpoint même avec un token                                                                                                                                                                                                                                                                           |
| `BRAINED_MCP_TOOLS`                                                                              | tous sauf `rag_search`                                          | Sous-liste séparée par des virgules parmi `brained_search,deep_brained_search,fast_search,rag_search,list_collections,settings,get_source`                                                                                                                                                                                |
| `BRAINED_MCP_DEADLINE_S`                                                                         | `29`                                                            | Budget par défaut de `fast_search` ; à garder sous le timeout du client (30 s chez mammouth.ai), sinon l'appel est coupé au lieu de rendre des résultats partiels                                                                                                                                                         |
| `BRAINED_MCP_OAUTH_CLIENT_ID`, `BRAINED_MCP_OAUTH_CLIENT_SECRET`                                 | vide                                                            | Client OAuth2 pré-enregistré pour le mini serveur d'autorisation de l'endpoint (plateformes type Mammouth.ai, « Manual connection ») ; vide = OAuth inactif                                                                                                                                                               |
| `BRAINED_MCP_OAUTH_DCR`                                                                          | `false`                                                         | `true` active l'enregistrement dynamique ouvert (« Automatic connection »)                                                                                                                                                                                                                                                |
| `BRAINED_MCP_PUBLIC_URL`                                                                         | déduit de l'en-tête Host                                        | URL publique (`https://…`) servant d'issuer OAuth ; à renseigner derrière un tunnel TLS / proxy                                                                                                                                                                                                                           |
| `BRAINED_MCP_OAUTH_TOKEN_TTL_S`                                                                  | `3600`                                                          | Durée de validité des access tokens (JWT) émis                                                                                                                                                                                                                                                                            |
| `BRAINED_MCP_TAILSCALE_SERVE`                                                                    | inactif                                                         | `true` publie l'endpoint MCP sur le tailnet avec `tailscale serve` (HTTPS géré par Tailscale, aucun port entrant) ; voir _Publier sur un tailnet Tailscale_                                                                                                                                                               |
| `BRAINED_MCP_TAILSCALE_HTTPS_PORT`, `BRAINED_MCP_TAILSCALE_BIN`                                  | `443`, `tailscale`                                              | Port HTTPS du tailnet (l'URL porte le port s'il diffère de 443) / commande à lancer (`sudo tailscale` si le démon demande des droits)                                                                                                                                                                                     |
| `BRAINED_MCP_TAILSCALE_FUNNEL`                                                                   | `false`                                                         | `true` remplace `serve` par `tailscale funnel` : même URL, joignable depuis Internet (connecteurs hébergés type mammouth.ai, chat.mistral.ai) — le nœud doit avoir l'attribut `funnel` dans les ACL du tailnet                                                                                                            |
| `BRAINED_LLM1_NAME`, `BRAINED_LLM2_NAME`                                                         | `baidu/ernie-5.5-flash-preview:free` / `liquid/lfm-3-1.7b:free` | Modèles ktem (nom précis du modèle, tel qu'affiché dans l'interface) pour la synthèse / la présélection d'URL (sum_LLM se replie sur `nvidia/nemotron-3.5-super-vl:free` puis `mistralai/mistral-small-3.2-24b-instruct`, sel_LLM sur `inclusionai/ling-3.1-flash` puis `~z-ai/glm-flash-latest`, tous via OpenRouter)    |
| `BRAINED_VERIFIER_NAME`, `BRAINED_RERANKER_NAME`                                                 | défauts du pool                                                 | Juge de citations / reranker (nom précis du modèle, tel qu'affiché dans l'interface)                                                                                                                                                                                                                                      |
| `BRAINED_LLM1_TIMEOUT_S`, `BRAINED_LLM2_TIMEOUT_S`, `BRAINED_VERIFIER_TIMEOUT_S`                 | `60`, `15`, `20`                                                | Délais LLM (plafonnés au temps restant de la requête)                                                                                                                                                                                                                                                                     |
| `BRAINED_LLM_ATTEMPT_TIMEOUT_S`                                                                  | `15`                                                            | Plafond d'**une tentative** de la cascade sum_LLM/sel_LLM (un modèle), et pas dont l'enveloppe d'un appel s'allonge par repli disponible : un modèle lent ne consomme plus le budget des suivants. À relever si une synthèse demande plus de 15 s sur le premier modèle                                                   |
| `BRAINED_LLM2_SIZE`                                                                              | `little`                                                        | Taille du modèle de présélection : `medium` élargit le vivier de candidats de sel_LLM et relève de moitié les plafonds par fournisseur du plan de la catégorie `general` (Brave+DuckDuckGo et Decodo 15 → 23, AnySearch 12 → 18, Keenable 17 → 26, LangSearch 10 → 15)                                                    |
| `BRAINED_LLM2_SYSTEM_PROMPT`, `BRAINED_LLM2_REASONING`                                           | vides                                                           | Défauts d'un **preset de sel_LLM** quand l'appel n'en apporte pas (serveur MCP) : instructions ajoutées devant le prompt de présélection, et niveau de raisonnement transmis au fournisseur (`low`, `medium`, `high`… ; vide = rien n'est envoyé). Dans l'interface, ces valeurs viennent de `saves/sel_LLM/presets.json` |
| `BRAINED_LLM2_MAX_INPUT_TOKENS`, `BRAINED_LLM2_MAX_OUTPUT_TOKENS`                                | `0`                                                             | Plafonds de tokens de sel_LLM (0 = aucun plafond) : le prompt de présélection est ramené au plafond d'entrée en retirant les derniers candidats, et le plafond de sortie est envoyé au fournisseur à chaque appel                                                                                                         |
| `BRAINED_PLAN_TIMEOUT_S`                                                                         | `45`                                                            | Budget du plan de recherche de l'interface (un appel sel*LLM fait \_avant* la recherche) : budget propre, distinct de `BRAINED_LLM2_TIMEOUT_S` que le modèle dépasse souvent en rédigeant un plan complet                                                                                                                 |
| `BRAINED_CACHE_URL`                                                                              | vide (mémoire du processus)                                     | `redis://valkey:6379/1` sous Docker                                                                                                                                                                                                                                                                                       |
| `BRAINED_SEARCH_CACHE_TTL_S`, `BRAINED_PAGE_CACHE_TTL_S`, `BRAINED_ROBOTS_CACHE_TTL_S`           | `86400`, `3600`, `21600`                                        | Durées de cache                                                                                                                                                                                                                                                                                                           |
| `BRAINED_CACHE_MAX_BYTES`                                                                        | `67108864` (64 Mio)                                             | Plafond du cache mémoire, par instance (éviction LRU)                                                                                                                                                                                                                                                                     |
| `BRAINED_PAGE_TIMEOUT_S`, `BRAINED_MAX_PAGE_BYTES`, `BRAINED_PASSAGE_CHARS`                      | `10`, `2000000`, `1200`                                         | Limites de scraping                                                                                                                                                                                                                                                                                                       |
| `BRAINED_SCRAPE_CONCURRENCY`, `BRAINED_SEARXNG_MAX_CONCURRENCY`                                  | `7`, `4`                                                        | Pages scrapées / requêtes SearXNG en parallèle                                                                                                                                                                                                                                                                            |
| `BRAINED_MAX_URLS_PER_DOMAIN`, `BRAINED_MAX_PASSAGES_PER_URL`, `BRAINED_MAX_PASSAGES_PER_DOMAIN` | `2`, `7`, `10`                                                  | Plafonds de contexte                                                                                                                                                                                                                                                                                                      |
| `BRAINED_JINA_FALLBACK`                                                                          | `true`                                                          | Envoie l'URL à un tiers (Jina) quand l'extraction locale échoue                                                                                                                                                                                                                                                           |
| `BRAINED_SEARXNG_ENGINES`, `BRAINED_SEARXNG_CATEGORIES`, `BRAINED_SEARXNG_SAFESEARCH`            | `brave,duckduckgo,google,startpage` / `general` / `0`           | Moteurs interrogés quand la requête n'en nomme aucun, catégories ajoutées à la demande, filtrage adulte envoyé à chaque requête                                                                                                                                                                                           |
| `BRAINED_SEARXNG_MAX_RETRIES`, `BRAINED_SEARXNG_ENGINE_COOLDOWN_S`                               | `2`, `3600`                                                     | Tentatives, durée de suspension d'un moteur en échec                                                                                                                                                                                                                                                                      |
| `LANGSEARCH_API_KEY`                                                                             | –                                                               | Clé de l'API LangSearch ([tableau de bord](https://langsearch.com/dashboard)) : second fournisseur web interrogé **en parallèle** de SearXNG, ses résultats s'ajoutent aux siens avant la présélection sel_LLM ; vide = seconde recherche ignorée                                                                         |
| `BRAINED_LANGSEARCH_ENABLED`, `BRAINED_LANGSEARCH_COUNT`                                         | `true`, `0`                                                     | Interroger LangSearch / résultats par requête LangSearch (`count` de l'API, 1–50 ; `0` = `results_per_query`)                                                                                                                                                                                                             |
| `BRAINED_LANGSEARCH_TIMEOUT_S`, `BRAINED_LANGSEARCH_MAX_RETRIES`                                 | `10`, `1`                                                       | Délai et tentatives LangSearch (429/5xx seulement : un 400/401 n'est jamais rejoué)                                                                                                                                                                                                                                       |
| `BRAINED_LANGSEARCH_FRESHNESS`, `BRAINED_LANGSEARCH_TEXT_MAX_CHARS`                              | vide, `0`                                                       | Préréglage de fraîcheur de l'API (`noLimit`, `oneDay`, `oneWeek`, `oneMonth`, `oneYear` ; vide = la fraîcheur de la requête) / `0` = extraits, `> 0` = texte des pages (`contents.text`, tronqué avant sel_LLM)                                                                                                           |
| `BRAINED_DNS_TIMEOUT_S`, `BRAINED_HTTP_POOLS`, `BRAINED_USER_AGENT`                              | `5`, `16`, `brained-search/0.1 …`                               | Garde-fous réseau                                                                                                                                                                                                                                                                                                         |
| `WEB_SEARCH_MAX_RESULTS`, `WEB_SEARCH_LANG`                                                      | `10`, `en`                                                      | `@WebSearch` dans le chat                                                                                                                                                                                                                                                                                                 |

Les options `research.*` de l'outil MCP acceptent les mêmes réglages par appel :
un agent peut donc augmenter une limite sans redéploiement (y compris
`langsearch_enabled`, `langsearch_count`, `langsearch_freshness` et
`langsearch_text_max_chars` ; la clé LangSearch reste dans l'environnement et
n'est jamais un argument d'outil).

Le préfixe correct est `BRAINED_` ; la faute de frappe historique `BRAINDED_`
reste lue (avec un avertissement dans les journaux). Sous Compose, seul le
préfixe correct est interpolé.

#### Mode de service, authentification, ports

| Variable                                                                                                | Défaut                         | Rôle                                                                                                                     |
| ------------------------------------------------------------------------------------------------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| `KOTAEMON_PORT`                                                                                         | `7861`                         | Port de l'interface, hôte et conteneur (7860 reste libre pour l'image Kotaemon d'origine)                                |
| `KH_APP_NAME`                                                                                           | `Brained Search`               | Nom affiché dans l'interface : onglet du navigateur, accueils de connexion et de première configuration, libellé du chat |
| `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT`, `GRADIO_TEMP_DIR`                                           | `0.0.0.0` sous Compose, `7861` | Surcharges Gradio de bas niveau                                                                                          |
| `KH_GRADIO_SHARE`                                                                                       | `false`                        | Lien de partage public Gradio                                                                                            |
| `KH_SSO_ENABLED`                                                                                        | `false`                        | Interface servie derrière un SSO (FastAPI + gradiologin)                                                                 |
| `KH_DEMO_MODE`                                                                                          | `false`                        | Interface servie derrière un login Google de démonstration (FastAPI + authlib)                                           |
| `AUTHENTICATION_METHOD`                                                                                 | `GOOGLE`                       | Avec `KH_SSO_ENABLED` : `KEYCLOAK` ou `GOOGLE`                                                                           |
| `KEYCLOAK_SERVER_URL`, `KEYCLOAK_REALM`, `KEYCLOAK_CLIENT_ID`, `KEYCLOAK_CLIENT_SECRET`                 | –                              | Keycloak OpenID Connect                                                                                                  |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `SECRET_KEY`                                                | –                              | Google OIDC / secret de session                                                                                          |
| `KH_FEATURE_USER_MANAGEMENT`, `KH_FEATURE_USER_MANAGEMENT_ADMIN`, `KH_FEATURE_USER_MANAGEMENT_PASSWORD` | `true`, `admin`, `admin`       | Gestion des utilisateurs intégrée                                                                                        |
| `KH_ENABLE_FIRST_SETUP`, `KH_FIRST_SETUP`                                                               | `true`, `false`                | Assistant de première configuration                                                                                      |

### 2. `flowsettings.py` — pools de modèles et stockage

Tout ce que l'application connaît des modèles et du stockage est déclaré ici :
`KH_LLMS`, `KH_EMBEDDINGS`, `KH_RERANKINGS`, `KH_INDICES`, `KH_REASONINGS`,
`KH_DOCSTORE` (LanceDB), `KH_VECTORSTORE` (Chroma), `KH_DATABASE` (SQLite) et les
répertoires de données sous `ktem_app_data/`.

Règles de sélection par défaut :

- **LLM** : `baidu/ernie-5.5-flash-preview:free` via OpenRouter dès que
  `OPENROUTER_API_KEY` est fournie — c'est aussi la valeur de « LLM for
  relevant scoring » dans les réglages de collection. Ollama si `LOCAL_MODEL`
  est défini. OpenAI et Google ne sont **jamais** retenus par défaut, même avec
  une clé valide (ils restent sélectionnables dans _Resources → LLMs_).
- **Embeddings** : Nemotron (`nvidia/nemotron-3.5-embed-1b:free`) via OpenRouter
  si la clé est fournie, sinon le modèle ONNX local Harrier
  (`onnx-community/harrier-oss-v1-270m-ONNX`).
- **Reranker** : Nemotron (`nvidia/nemotron-3.5-rerank-8b:free`) via OpenRouter
  si sa clé est fournie, sinon aucun.

Tout ce qui est déclaré ici peut être modifié dans l'interface, sans éditer le
fichier : **Resources** (LLMs, Embeddings, Rerankings, Index Collections) et
**Settings**. Les valeurs sont persistées dans le répertoire de données de
l'application.

### 3. `searxng/settings.yml` — moteur de recherche web

Configuration livrée : sortie JSON activée (indispensable à l'API), pas de rate
limiter (usage interne), proxy d'images actif, `max_request_timeout: 20`, et
Valkey comme cache partagé.

- `use_default_settings: true` charge **tout** le catalogue SearXNG (`brave`,
  `duckduckgo`, `google`, `startpage`, `bing`, `mojeek`, `wikipedia`, `arxiv`,
  `stackoverflow`, `github`…) : un moteur ou une catégorie nommé dans la requête
  fonctionne. `brave` et `google` (livrés désactivés) et `startpage` (livré
  inactif) sont explicitement activés.
- Les moteurs interrogés par défaut ne sont **pas** un réglage d'instance :
  l'application envoie `brave,duckduckgo,google,startpage` quand la requête n'en
  nomme aucun (`BRAINED_SEARXNG_ENGINES`). Ne restreignez pas le catalogue dans
  ce fichier (`keep_only`) : les autres moteurs deviendraient inutilisables.
- Un moteur qui bloque les instances automatisées (`startpage` et son captcha
  Anubis, par exemple) est suspendu automatiquement quand SearXNG le signale en
  échec, puis réhabilité.
- Le cache utilise la clé `valkey:` attendue par les images récentes ; sur une
  image antérieure, renommez-la en `redis:`.
- Ne publiez jamais ce service avec la clé d'exemple : `init_stack.sh` remplace
  `CHANGE_ME_INIT_STACK`, et le healthcheck Compose refuse de démarrer tant que
  la valeur est présente.

### 4. Dans l'interface

Onglet **Unified search** — tout est réglable par recherche, sans
redéploiement (voir [GUIDE-GUI.md](GUIDE-GUI.md) pour l'effet de chaque
réglage) :

- brief, ensembles de mots-clés, sources (RAG et/ou web), collections, sum_LLM et
  sel_LLM, et leurs replis (2 par rôle : fournisseur + nom exact du modèle) ;
- _preset de sel_LLM_ : le menu ne choisit qu'un nom ; tout le reste se règle
  dans `saves/sel_LLM/presets.json` (fichier réglé à la main, jamais réécrit
  par l'application ; « Reload presets » le relit sans redémarrer). Un preset
  porte la **taille** de sel_LLM (**little** : 4 × k URL candidates dans le
  prompt de présélection, plafonds du plan `general` inchangés ; **medium** :
  7 × k, plafonds relevés de moitié — k étant les URL scrapées plus la
  réserve), le **prompt système** ajouté devant le prompt de présélection, le
  **niveau de raisonnement** transmis au fournisseur (`low`, `medium`, `high`…,
  vide = rien n'est envoyé) et les **plafonds de tokens** d'entrée (les derniers
  candidats sont retirés du prompt) et de sortie. Le choix little/medium n'est
  plus dans l'interface : il fait doublon avec le preset ;
- _plan de recherche_ : avec « Plan the search from the brief (sel_LLM) » coché
  (le défaut), sel_LLM écrit 2 à 4 requêtes, les langues de recherche, la fraîcheur
  et la catégorie SearXNG à partir du brief, en ne remplissant que les champs
  laissés vides ; « Preview the plan » les écrit dans les champs sans lancer de
  recherche. Réglage d'**interface seulement** : les appels MCP apportent
  toujours leurs propres ensembles de mots-clés ;
- _Limits & budget_ : URL max (1–50), passages, budget tokens, délai global,
  résultats par requête, variantes de requêtes, top-k RAG, second tour ;
- _Web sources & scraping_ : actualité, langues, domaines à privilégier ou
  exclure, URL par domaine, passages par URL, délai par page, taille max lue,
  robots.txt, présélection sel_LLM, ignorer les caches, repli Jina et sa clé ;
- _SearXNG engines_ : moteurs, catégories (chargeables depuis l'instance),
  filtrage adulte, délais sum_LLM/sel_LLM ;
- _Answer quality_ : format de sortie, activation du reranking (désactivé par
  défaut) et reranker utilisé, vérification des citations, juge LLM et mode
  strict (les trois décochés par défaut).

Les résultats affichent la réponse, un tableau d'affirmations avec confiance et
liens de preuve, les sources consultées, les passages retenus, les URL écartées
avec leur motif, les contradictions, les informations manquantes, la trace, et
des exports Markdown/JSON.

**Resources** — Index Collections (créer des collections, déposer et indexer des
fichiers), LLMs, Embeddings, Rerankings (avec `Set default` pour changer de
modèle), MCP Servers (serveurs MCP sortants utilisables par le chat), **MCP tools** (cases à cocher qui sélectionnent les outils exposés par
l'endpoint intégré ; l'application du choix le relance à chaud).

Deux mécanismes d'extension, distincts et non interchangeables :

- **fournisseurs de recherche** (onglet _Categories_) : paquets Python
  installés qui déclarent une entrée dans le groupe d'entry points
  `brained_search.providers`. Ils répondent des résultats web, comme SearXNG, et
  se désactivent en retirant leur nom de la catégorie ;
- **plugins de pipeline** (onglet _Plugins_, onglet _Unified search_) : dossiers
  versionnés (`plugin.py`, `manifest.json`, `config.toml`, snapshots
  `versions/vNNNN`) qui exécutent **une étape** de la recherche (`llm2`,
  `scraper`, `llm1`, `output`). Ils s'activent par `enabled = true` **et** par
  présence dans la liste d'autorisation ordonnée, persistée dans
  `saves/pipeline_plugins.json` (racine de l'appli) — le même fichier que lit le serveur
  MCP autonome (`BRAINED_PIPELINE_PLUGINS` n'est qu'une surcharge de
  déploiement). Contrat complet : [plugins-api.md](plugins-api.md).

**Settings** — pipeline de raisonnement (QA simple, décomposition de question,
ReAct, ReWOO), langue, longueur de contexte maximale.

## Utiliser l'application

1. **Indexer des documents** — _Resources → Index Collections → Add_ pour créer
   une collection, puis déposez des fichiers (`.pdf`, `.html`, `.mhtml`, `.xlsx`
   d'origine ; davantage de formats avec les options Docker plus lourdes ou
   Unstructured).
2. **Interroger le chat** — l'onglet _Chat_ répond à partir des collections
   choisies, avec citations et visionneuse PDF. `@WebSearch` y ajoute des
   résultats web via SearXNG.
3. **Lancer une recherche unifiée** — onglet _Unified search_ : rédigez un
   brief, ajoutez des ensembles de mots-clés, choisissez un profil, cliquez sur
   _Lancer la recherche_. Lisez la synthèse, puis auditez-la via le tableau
   d'affirmations et les passages.
4. **Automatiser** — appelez le même moteur par l'endpoint MCP (ci-dessous).

## Exposer la recherche à des agents (MCP)

L'application héberge un endpoint MCP (streamable HTTP, port 8765 par défaut,
chemin `/mcp` — le chemin par défaut du SDK MCP —, authentification par bearer
token).

```bash
# dans .env
BRAINED_MCP_TOKEN=<un secret long et aléatoire>
BRAINED_MCP_USER=default
```

| Outil              | Usage                                                                                                                                                                                                                                                                 |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `brained_search`   | brief + ensembles de mots-clés + sources + profil + toutes les options de l'interface → résultat structuré et cité                                                                                                                                                    |
| `fast_search`      | même récupération que `brained_search`, mais **sans synthèse sum_LLM** (profil `fast` par défaut) : les résultats bruts triés sont renvoyés tels quels comme réponse                                                                                                  |
| `rag_search`       | documents internes uniquement                                                                                                                                                                                                                                         |
| `list_collections` | collections accessibles                                                                                                                                                                                                                                               |
| `settings`         | catégories acceptées par `brained_search.categories`, moteurs chargés par l'instance (liste complète et regroupement par catégorie SearXNG), plus la description de chaque paramètre avancé des outils de recherche (hors de leur schéma, pour économiser des jetons) |
| `get_source`       | texte complet d'un passage (`id`, plus `search_id`)                                                                                                                                                                                                                   |

Exemple d'enregistrement côté client :

```json
{
  "mcpServers": {
    "brained-search": {
      "type": "http",
      "url": "http://localhost:8765/mcp",
      "headers": { "Authorization": "Bearer <BRAINED_MCP_TOKEN>" }
    }
  }
}
```

À savoir :

- L'endpoint ne démarre pas sans `BRAINED_MCP_TOKEN` ; dans ce cas l'application
  continue de fonctionner normalement.
- **Un endpoint = un utilisateur.** Les outils appliquent les droits de lecture
  de `BRAINED_MCP_USER` : ne partagez jamais un endpoint entre plusieurs
  personnes.
- Le port n'est pas publié par Compose ; publiez `127.0.0.1:8765:8765` seulement
  si vous avez besoin d'y accéder depuis l'hôte.
- Outils exposés, par ordre de priorité : la sélection cochée dans
  _Resources → MCP tools_ (persistée dans `ktem_app_data/mcp_tools.json`), puis
  `BRAINED_MCP_TOOLS`, puis tous les outils **sauf `rag_search`**, qui reste
  décoché tant que personne ne l'active (la recherche documentaire sur les
  index internes est opt-in).
- Un serveur autonome existe aussi hors application
  (`python -m brained_search.mcp_server`, stdio ou HTTP). Il n'a pas accès aux
  index Kotaemon : son RAG vient d'un répertoire de documents
  (`BRAINED_RAG_DOCS_DIR`, sous-dossiers = collections) ou il est web-only.
  sum_LLM/sel_LLM sont alors joints via `BRAINED_LLM1_BASE_URL` / `_API_KEY` /
  `_MODEL` (idem `sel_LLM`) ; sans eux, `brained_search` répond sans synthèse.
- **Brancher une plateforme distante (ex. Mammouth.ai « Custom MCP »)** : la
  plateforme doit joindre une **URL publique en HTTPS** (localhost et IPs
  privées refusées ; placez un tunnel TLS ou un proxy inverse devant le port
  8765). Deux modes d'auth fonctionnent :
  - _clé API_ : collez `BRAINED_MCP_TOKEN` — la plateforme l'envoie en
    `Authorization: Bearer <clé>` à chaque appel, ce que l'endpoint accepte déjà ;
  - _client ID + secret_ (OAuth) : renseignez `BRAINED_MCP_OAUTH_CLIENT_ID` /
    `BRAINED_MCP_OAUTH_CLIENT_SECRET` (enregistrement manuel) ou
    `BRAINED_MCP_OAUTH_DCR=true` (enregistrement dynamique) et
    `BRAINED_MCP_PUBLIC_URL` (URL publique HTTPS). L'endpoint sert alors les
    métadonnées OAuth2 (`/.well-known/oauth-authorization-server`,
    `/.well-known/oauth-protected-resource`), `/oauth/register`,
    `/oauth/authorize` (code + PKCE) et `/oauth/token`
    (`authorization_code` + `client_credentials`), avec des JWT signés par une
    clé dérivée du token maître ; le bearer statique et ces JWT sont tous deux
    acceptés sur `/mcp`.

### Publier sur un tailnet Tailscale

L'endpoint continue d'écouter sur `127.0.0.1` : Tailscale le publie en HTTPS sur
le nom MagicDNS de la machine. Rien ne répond sur l'IP publique, aucun port
entrant n'est ouvert, et seuls les nœuds du tailnet joignent le service.

```bash
# dans .env
BRAINED_MCP_TAILSCALE_SERVE=true
```

Dès que le port MCP répond, l'app lance d'elle-même :

```bash
tailscale serve --bg --https=443 http://127.0.0.1:8765
```

Les clients du tailnet utilisent alors `https://<machine>.<tailnet>.ts.net/mcp`,
avec un certificat géré par Tailscale (le HTTPS MagicDNS doit être activé pour
le tailnet dans la console d'administration). L'URL tailnet sert aussi d'issuer
OAuth quand `BRAINED_MCP_PUBLIC_URL` est vide, et _Resources → MCP tools_
affiche l'adresse locale et l'adresse tailnet.

Un connecteur OAuth (« custom connector ») a besoin du mini serveur
d'autorisation : `BRAINED_MCP_OAUTH_DCR=true` (ou un client pré-enregistré via
`BRAINED_MCP_OAUTH_CLIENT_ID`/`_SECRET`). Le 401 de `/mcp` annonce alors
`WWW-Authenticate: Bearer resource_metadata="…/.well-known/oauth-protected-resource"`,
et cette URL répond aussi suffixée du chemin de la ressource
(`…/.well-known/oauth-protected-resource/mcp`, RFC 9728). Les clients natifs qui
reviennent sur `http://127.0.0.1:<port>/…` sont acceptés (RFC 8252). Un `serve`
_tailnet only_ n'est joignable que depuis un nœud du tailnet : Claude Desktop
ou Claude Code sur une machine du tailnet fonctionnent, tandis que les
connecteurs hébergés (mammouth.ai, chat.mistral.ai, claude.ai, chatgpt.com)
exigent `BRAINED_MCP_TAILSCALE_FUNNEL=true` — l'app lance alors `tailscale funnel`, même URL mais publique, le nœud devant avoir l'attribut `funnel` dans
les ACL. Le jeton et l'OAuth restent la seule barrière.

- `--bg` rend la configuration persistante : elle survit à l'arrêt de l'app.
  La retirer avec `tailscale serve --https=443 off` (ce port seul) ou
  `tailscale serve reset` (toute la configuration serve de la machine).
- `BRAINED_MCP_TAILSCALE_BIN="sudo tailscale"` si l'utilisateur de l'app ne peut
  pas piloter `tailscaled` ; `BRAINED_MCP_TAILSCALE_HTTPS_PORT=8443` change le
  port HTTPS (l'URL porte alors `:8443`).
- Docker : `tailscale serve` doit être lancé depuis l'hôte (le conteneur n'a pas
  de `tailscaled`) ; publiez `127.0.0.1:8765:8765` et laissez l'hôte le proxifier.
- Si `tailscale serve` échoue, la raison est journalisée et affichée dans
  l'interface : le plus souvent le HTTPS n'est pas activé pour le tailnet, ou
  l'utilisateur n'a pas les droits sur le démon.

## Modes de service

`app.py` est le point d'entrée unique ; le mode est choisi par la configuration.

| Mode            | Déclencheur           | Comportement                                                                                                                              |
| --------------- | --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Simple (défaut) | –                     | L'application Gradio écoute directement sur `GRADIO_SERVER_PORT` (7861)                                                                   |
| SSO             | `KH_SSO_ENABLED=true` | FastAPI + `gradiologin`, interface montée sur `/app` ; Keycloak ou Google selon `AUTHENTICATION_METHOD`                                   |
| Démo            | `KH_DEMO_MODE=true`   | FastAPI + login Google `authlib` sur `/login`, interface sur `/app`, racine fichiers `/app`, gestion utilisateurs et LightRAG désactivées |

Dans tous les modes, le serveur MCP est démarré dès que `BRAINED_MCP_TOKEN` est
défini.

## Développement

```bash
uv sync                              # workspace + groupe dev
.venv/bin/python app.py              # interface + endpoint MCP
scripts/run_local.sh                 # idem, avec le SearXNG embarqué (sans Docker)
```

Pour un démarrage automatique (service utilisateur, relance après plantage) :
```bash
mkdir -p ~/.config/systemd/user && cp deploy/brained-search.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now brained-search.service
journalctl --user -u brained-search -f   # suivre les journaux
```

Tests :

```bash
cd libs/brained_search && python -m unittest discover -s tests
cd libs/kotaemon && uv run pytest    # tests des libs, comme la CI
```

`libs/brained_search/tests` couvre notamment la priorité des options sur les
profils, le parseur JSON de sel_LLM et le rattachement des URL, la fusion RRF, la
déduplication approximative, les plafonds par URL et par domaine, le cache, la
suspension des moteurs, les gardes SSRF, le DNS borné, le repli multi-IP et la
surface MCP (ces derniers nécessitent l'extra `mcp`).

Style : `pre-commit run --all-files` (black, isort, flake8, codespell). Les
commits suivent les Conventional Commits (`.commitlintrc`).

Organisation du dépôt :

```
app.py                    point d'entrée unique (interface + endpoint MCP)
flowsettings.py           pools de modèles, stockages, index, réglages
docker-compose.yml        pile kotaemon + searxng + valkey
Dockerfile                étages deps / lite / full (+ paddle, ollama)
install.sh                installation sans Docker (uv, SearXNG, `brained`)
scripts/                  init_stack.sh, run_local.sh, installateurs historiques
searxng/settings.yml      configuration du moteur de recherche web
libs/kotaemon/            cœur Kotaemon (index, retrievers, stockages, MCP)
libs/ktem/                couche application (pages UI, pont serveur MCP)
libs/brained_search/      moteur de recherche unifié RAG + web
```

## Dépannage

| Symptôme                                              | Cause probable et correction                                                                                                                                                              |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Interface démarrée, aucun résultat web                | SearXNG injoignable. Vérifiez `docker compose ps`, puis `docker compose exec searxng wget -qO- 'http://localhost:8080/search?q=test&format=json'`. `search.formats` doit contenir `json`. |
| La pile refuse de démarrer                            | `searxng/settings.yml` contient encore `CHANGE_ME_INIT_STACK` (healthcheck) et/ou `.env` n'a pas de `BRAINED_MCP_TOKEN`. Lancez `scripts/init_stack.sh`.                                  |
| Le client MCP reçoit 401                              | `Authorization: Bearer …` absent ou incorrect, ou `BRAINED_MCP_TOKEN` vide donc endpoint jamais démarré (voir `docker compose logs kotaemon`).                                            |
| Le client MCP reçoit 404                              | Mauvais chemin : c'est `/mcp`, sur le port 8765, pas le port de l'interface.                                                                                                              |
| « aucun LLM disponible » / synthèse vide              | Aucune clé de fournisseur. Définissez-en une dans `.env`, puis `docker compose up -d` (ou relancez `brained`).                                                                            |
| Une collection a disparu après une reconstruction     | Le volume a été supprimé. Les données sont dans `kotaemon_app_data`.                                                                                                                      |
| Les documents bureautiques sont refusés               | Construction allégée avec `INSTALL_OFFICE=false`. Reconstruisez avec `INSTALL_OFFICE=true docker compose build`.                                                                          |
| Première indexation très lente                        | Le modèle d'embeddings ONNX local se télécharge (~345 Mo en int8) — ou configurez une clé d'API d'embeddings, ou `LOCAL_EMBEDDINGS_ONNX_FILE=onnx/model_q4f16.onnx` (172 Mo).             |
| Un site précis n'est jamais scrapé                    | Regardez _URL écartées (motif)_ : `robots.txt`, adresse privée, délai dépassé, ou quota de domaine.                                                                                       |
| Le scraping est bloqué derrière un proxy d'entreprise | Configurez les proxies dans `searxng/settings.yml` (`outgoing.proxies`) et/ou mettez `BRAINED_JINA_FALLBACK=false` pour un usage strictement interne.                                     |

## Licence et crédits

Apache License 2.0 — voir [LICENSE.txt](LICENSE.txt). Construit sur
[Kotaemon](https://github.com/Cinnamon/kotaemon) de Cinnamon AI. Le moteur de
recherche web est [SearXNG](https://github.com/searxng/searxng), utilisé non
modifié en HTTP, sous AGPL-3.0 ; le cache est [Valkey](https://valkey.io/).

[English](README.md)
