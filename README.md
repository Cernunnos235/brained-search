<div align="center">

# brained_search

**Unified document + web research with sourced answers.**

A self-hosted search and QA application: it crosses the documents you have
indexed with live web results, then writes an answer in which every statement
is attached to a verified passage — and which explicitly declares what it could
not establish.

**English** | [Français](README.fr.md)

![Preview](docs/images/preview.png)

</div>

---

## Table of contents

- [What this application is](#what-this-application-is)
- [How a search runs](#how-a-search-runs)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
  - [Option A — Docker (recommended)](#option-a--docker-recommended)
  - [Option B — Local, without Docker (Linux)](#option-b--local-without-docker-linux)
  - [First launch](#first-launch)
- [Configuration](#configuration)
  - [1. `.env` — API keys and runtime settings](#1-env--api-keys-and-runtime-settings)
  - [2. `flowsettings.py` — model pools and storage](#2-flowsettingspy--model-pools-and-storage)
  - [3. `searxng/settings.yml` — web search engine](#3-searxngsettingsyml--web-search-engine)
  - [4. In the GUI](#4-in-the-gui)
- [Using the application](#using-the-application)
- [Exposing the search to AI agents (MCP)](#exposing-the-search-to-ai-agents-mcp)
- [Pipeline plugins](#pipeline-plugins)
- [Service modes](#service-modes)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [License and credits](#license-and-credits)

---

## What this application is

`brained_search` is an application built on
[Kotaemon](https://github.com/Cinnamon/kotaemon). It keeps everything Kotaemon
provides — document indexing, hybrid retrieval, a Gradio UI, user management,
LLM/embedding/reranker registries, an MCP server — and adds a **unified search
engine** that queries the internal RAG index and the web at the same time,
fuses the results, and produces a cited synthesis.

One program, three surfaces:

| Surface               | What it is                                                                                                                                                                                                                |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Gradio GUI**        | Chat on your documents, document collections, the **Unified search** tab (RAG + Web), Resources and Settings.                                                                                                             |
| **MCP endpoint**      | The same search engine exposed as tools (`brained_search`, `deep_brained_search`, `fast_search`, `rag_search`, `list_collections`, `settings`, `get_source`) to any MCP client, over streamable HTTP with a bearer token. |
| **Web search engine** | A SearXNG instance (unmodified, AGPL-3.0), called over HTTP, with its own cache in Valkey.                                                                                                                                |

Both the GUI and the MCP endpoint run in the **same process** (`app.py`), so
they share the loaded indices, user rights and models. The MCP endpoint lives
inside the application container: it is the only place where those are
available.

> Every control of the interface is described in [GUIDE-GUI.md](GUIDE-GUI.md)
> (in French): what each setting of the **Unified search** tab, the chat agents,
> Resources and Settings changes, with its range and default.

## How a search runs

```
brief + keyword sets ──┬─► RAG   (1 query per keyword set, hybrid BM25 + vector) ──┐
                       └─► SearXNG (queries + sel_LLM query variants) ─────────────────┤
                                                                                     ▼
                       RRF fusion → reranking → caps (passages, tokens,
                       per URL, per domain) → sum_LLM (structured JSON)
                                                                                     ▼
                       citation verification → SearchResult
                       (claims, passages, contradictions, missing, partial errors, trace)
```

- **Brief**: a required free-text description of what you are looking for, why,
  and under which constraints.
- **Keyword sets**: one line per query, comma-separated terms; a multi-word
  expression stays a single term, without added quotes (only the quotes you
  type are sent).
- **Research plan (GUI only)**: sel_LLM derives 2 to 4 queries, the search
  languages, the recency and the SearXNG category (`general`, `news`, `science`,
  `it`) from the brief alone; it only fills the fields left empty. MCP callers
  always send their own keyword sets, so no plan is generated on that path.
- **Profiles** are the three search tools: the Unified-search tab and the chat
  agents run on the same settings as `fast_search`, `brained_search` and
  `deep_brained_search`. The profile pre-fills the limits (an explicit UI value
  still wins, including to _raise_ a limit) and fixes what the matching tool
  does not expose: no query variants outside `deep_brained_search`, no sum_LLM
  synthesis for `fast_search` (ranked extracts only), the targeted second pass
  for `deep_brained_search`, and 3 / 3 / 5 keyword sets at most.

| Profile (tool)        | Max URLs | Passages | Tokens | Deadline | Query variants | Second pass | sum_LLM synthesis | Keyword sets |
| --------------------- | -------- | -------- | ------ | -------- | -------------- | ----------- | ----------------- | ------------ |
| `fast_search`         | 4        | 28       | 45 k   | 27 s     | locked 0       | locked off  | no (extracts)     | 3            |
| `brained_search`      | 8        | 40       | 60 k   | 87 s     | locked 0       | optional    | yes               | 3            |
| `deep_brained_search` | 15       | 80       | 120 k  | 159 s    | 3              | locked on   | yes               | 5            |

All three profiles cap passages per URL at 7 (per-profile results per query and
RAG top-k: 25 and 15 for `fast_search`, 20 and 15 for `brained_search`, 30 and
25 for `deep_brained_search`). The MCP server keeps passing its own values
explicitly and can still override any parameter it exposes, so the three paths
share the same defaults without the GUI silently changing MCP behaviour.

`fast_search` also caps each stage (`PROFILES["fast"]["stage_caps"]`: Web search
8.5 s, sel_LLM preselection 6 s, scraping 12.5 s). A single slow stage (a SearXNG
instance at its 25 s timeout with retries, one unresponsive page) used to eat
the whole 27 s deadline, so the next stages received nothing and the call came
back empty at the deadline — right when a client with a 30 s timeout cuts the
call. The three quotas make exactly those 27 s — the reading stage takes what is
left — which leaves 3 s of margin under a 30 s client cut for serialisation and
transport. Completed work is kept: a cut branch (or a cut page) no longer
throws away what the other branch returned.

## Features

**Research**

- Hybrid RAG (full-text + vector) over your own collections, with user rights
  applied inside the retriever.
- Web results through SearXNG: multiple engines, per-engine suspension when
  SearXNG reports a failure, retries, shared cache, freshness and language
  filters.
- Optional second Web provider (LangSearch API) queried **in parallel** with
  SearXNG: its results are added to SearXNG's, and both sets go to the sel_LLM
  preselection in one call. Needs a `LANGSEARCH_API_KEY` (GUI field or `.env`);
  a failing provider never cancels the other one.
- Auto research plan (GUI): one sel_LLM call turns the brief into 2 to 4 queries,
  the search languages, the recency and the SearXNG category, so the keyword
  sets no longer have to be written by hand. Never used by the MCP endpoint.
- sel_LLM preselects the URLs to scrape (small, cheap model); RRF fusion ->
  reranking (off by default, can be enabled) -> strict passage/token/URL/domain
  caps.
- Sourced answers: each claim carries its evidence and a confidence level;
  citations can be verified (lexical and LLM judge, all three options unchecked
  by default), contradicted or unsupported claims are reported, missing
  information is listed.
- Every rejected URL is shown with its reason; full trace and partial errors are
  available, plus Markdown/JSON export.
- Optional second pass focused on the information still missing.
- Request-scoped deadlines: sum_LLM, sel_LLM and the citation judge each get the
  remaining time, capped by their own timeout.
- Per-stage deadlines: the `fast` profile caps Web search, preselection and
  scraping (`stage_caps`), and the scraper returns the pages it already read
  when its quota expires; on the raw path the reading wave also ends 1 s before
  the deadline (`SCRAPE_RETURN_MARGIN_S`), so its pages are **returned** instead
  of being cancelled with their branch — a slow stage no longer yields an empty
  call at the deadline.
- Off-loop parsing: Trafilatura extraction and passage splitting run in a
  dedicated pool (`scrape._CPU_POOL`) instead of blocking the event loop, so the
  pages of one scrape really download in parallel (all three profiles, same
  results).

**Documents and chat**

- Multi-user login, private and public collections, document upload and
  indexing, multi-format parsing.
- Chat with citations and an in-browser PDF viewer; `@WebSearch` in the chat
  goes through the same SearXNG provider as the unified search (same retries,
  cache, engine selection and suspension).
- Three selectable chat agents, chosen in the Chat tab ("Reasoning method"), all
  three acting as **MCP clients**: each one receives exactly the tool surface of
  the MCP endpoint — same names, descriptions, argument schemas and errors, same
  tool selection (Resources → MCP tools, otherwise `BRAINED_MCP_TOOLS`) — and no
  other context is injected. A **fast** agent (`fast_search`), a **deep
  research** agent (`deep_brained_search`: verified claims, contradictions,
  missing information and trace) and an **optimization** agent (prompt from
  `optimization-agent-system-prompt.md`, answering only through the MCP tools,
  so its optimizations are exercised in the same conditions as an external MCP
  chatbot). The model must support tool calling: a model that does not produces
  an explicit error instead of a silent internal fallback.
- Registries for LLMs, embeddings and rerankers, editable from the GUI.

**Security and robustness**

- Outbound scraping restricted to HTTP/HTTPS, private/loopback/link-local and
  cloud-metadata addresses refused **on every redirect**.
- DNS rebinding protection: the host is resolved once, the IPs are validated,
  then the connection is pinned to a validated IP.
- Speculative downloads bounded: streamed reads honour the max page size during
  the read, `robots.txt` respected by default, Jina Reader fallback can be
  disabled (it covers short pages, HTTP errors, read timeouts and binary
  content, but never a policy refusal such as SSRF or robots.txt), web content
  treated as untrusted input in LLM prompts.
- MCP over HTTP always requires a bearer token; it does not start without one.

## Requirements

|                 |                                                                                                                                                                         |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python          | ≥ 3.10 (Docker image uses 3.11)                                                                                                                                         |
| Docker          | optional, for the recommended installation                                                                                                                              |
| System packages | `poppler-utils`, `libmagic1` (PDF/type detection); office formats, audio transcription, figure/table extraction and LightRAG need the heavier build options (see below) |
| Network         | outbound HTTPS for the model APIs, the web search engines, and `install.sh`                                                                                             |
| Model access    | at least one LLM provider key (OpenAI, OpenRouter, DeepSeek, Z.AI, Kimi, Mistral, Anthropic, Google, Azure, LLM Gateway, Ollama Cloud… or a local Ollama)               |

## Installation

### Option A — Docker (recommended)

The Compose stack runs three services: `kotaemon` (GUI + MCP endpoint),
`searxng` (web search) and `valkey` (cache).

```bash
# 1. Generate the SearXNG secret key and the MCP bearer token
./scripts/init_stack.sh

# 2. Build and start
docker compose up --build
```

Then open **http://localhost:7861**.

`scripts/init_stack.sh`:

- replaces `CHANGE_ME_INIT_STACK` in `searxng/settings.yml` with a random key
  (the stack refuses to start with the placeholder value);
- creates `.env` with a generated `BRAINED_MCP_TOKEN` and `KOTAEMON_PORT`;
- validates `docker-compose.yml` and checks inter-service connectivity if the
  stack is already running.

Useful commands:

```bash
docker compose logs -f kotaemon      # application logs
docker compose down                  # stop (data is kept in the volume)
docker compose up -d                 # restart after an .env change
```

Things worth knowing:

- **Only the GUI port is published.** SearXNG (8080), Valkey (6379) and the MCP
  endpoint (8765) stay on the internal Compose network. To reach the MCP endpoint
  from the host, publish `127.0.0.1:8765:8765` deliberately.
- **Data lives in the `kotaemon_app_data` volume** (`/app/ktem_app_data`):
  SQLite database, docstore, vectorstore, downloaded models, `gradio_tmp`.
  Removing the volume deletes your collections.
- **The default build is deliberately slim**: PDF/HTML/XLSX parsing and web
  research. To restore Kotaemon's full capabilities, build with:

  ```bash
  INSTALL_OFFICE=true INSTALL_AUDIO=true INSTALL_DOCLING=true INSTALL_LIGHTRAG=true \
    docker compose build
  ```

  (`INSTALL_OFFICE` = `.doc/.docx/.xls/.pptx`, `INSTALL_AUDIO` = transcription,
  `INSTALL_DOCLING` = figure/table extraction, `INSTALL_LIGHTRAG` = LightRAG
  index). The `paddle` and `ollama` image stages exist but are not used by this
  stack.

- **Port 7861** is used so the original Kotaemon image (7860) can run at the
  same time. Change it with `KOTAEMON_PORT` in `.env`.
- In the container, the web search URL is fixed by Compose
  (`SEARXNG_URL=http://searxng:8080`); the bundled `brained` launcher is not used.

### Option B — Local, without Docker (Linux)

`install.sh` sets up the application without Docker, without torch and without
CUDA wheels (~2 GB saved), and installs an embedded SearXNG in its own venv.

```bash
# from a copy of the repository
./install.sh

# or over the network
BRAINED_REPO_URL=<git-url-of-this-repo> bash install.sh
```

What it does:

1. installs [`uv`](https://astral.sh/uv) if missing;
2. creates the application venv with `uv sync`, excluding `torch`,
   `torchvision`, `triton` and the `nvidia-*` wheels — embeddings run through an
   API or through ONNX/fastembed locally;
3. downloads the SearXNG source archive into
   `~/.local/share/brained-search/searxng` with `curl` and `tar` (no `git`
   needed) at a **pinned commit** — `2026.11.6-ac11e14c5`, the same version as
   the image pinned in `docker-compose.yml`, never `master`; an archive left by
   an older unpinned install is replaced. It then installs the dependencies in a
   separate venv and writes a local configuration (`127.0.0.1:8888`, freshly
   generated secret key);
4. installs the `brained` launcher into `~/.local/bin`;
5. best-effort installs `poppler-utils` and `libmagic1` via `apt` if available.

Then:

```bash
export PATH="$HOME/.local/bin:$PATH"
brained
```

`brained` starts the embedded SearXNG (unless `SEARXNG_URL` is already set),
waits for its `/healthz`, exports `SEARXNG_URL`, runs `app.py`, and stops
SearXNG on exit. If SearXNG cannot start, the web branch is disabled and the
RAG branch keeps working.

Paths and ports you can override before running `install.sh`:
`BRAINED_DATA_DIR` (default `~/.local/share/brained-search`),
`BRAINED_BIN_DIR` (default `~/.local/bin`),
`BRAINED_SEARXNG_PORT` (default `8888`),
`BRAINED_SEARXNG_PYTHON` (default `3.12`: the SearXNG venv version, which needs
Python ≥ 3.11, unlike the 3.10 pinned for the application).

### First launch

1. On the first run, a **first-setup wizard** asks for a model provider and
   models. You can skip it by configuring `.env` beforehand.
2. With user management enabled (the default), a **Welcome / login** tab
   appears. The initial administrator is `admin` / `admin` — change it with
   `KH_FEATURE_USER_MANAGEMENT_ADMIN` and
   `KH_FEATURE_USER_MANAGEMENT_PASSWORD`, or set
   `KH_FEATURE_USER_MANAGEMENT=false` for single-user use.
3. If no API key is configured, the local ONNX embedding model
   (Harrier OSS v1 270M, multilingual) is downloaded on first indexing
   (~345 MB for the default int8 variant; only the variant named by
   `LOCAL_EMBEDDINGS_ONNX_FILE` is downloaded — fp16 553 MB, q4f16 172 MB).
   An LLM key is still needed for synthesis.

## Configuration

Four places, in decreasing order of how often you touch them:

| Where                  | What it configures                                                                                  |
| ---------------------- | --------------------------------------------------------------------------------------------------- |
| `.env`                 | API keys, search tuning, MCP endpoint, ports, service mode and authentication                       |
| `flowsettings.py`      | model pools (LLMs, embeddings, rerankers), storages, indices, reasoning pipelines, data directories |
| `searxng/settings.yml` | engines, categories, JSON format, cache, timeouts of the web search engine                          |
| GUI                    | per-search options, per-collection settings, and the MCP tool selection                             |

### 1. `.env` — API keys and runtime settings

```bash
cp .env.example .env
```

`.env` is read by `python-decouple` from the repository root. It is listed in
`.dockerignore`: it is never copied into the image, the container receives its
configuration through Compose.

> **Docker note** — Compose only forwards the variables listed in the
> `environment:` block of `docker-compose.yml`. The variables below are already
> forwarded; for any other variable, add it to that block as well. Without
> Docker, every variable in `.env` is read directly.

#### Model providers

| Variable                                                                                                                                    | Default                                                                                                             | Role                                                                                                                                            |
| ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `OPENAI_API_KEY`, `OPENAI_API_BASE`, `OPENAI_CHAT_MODEL`, `OPENAI_EMBEDDINGS_MODEL`                                                         | – / `https://api.openai.com/v1`                                                                                     | OpenAI LLM + embeddings (never selected by default)                                                                                             |
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_CHAT_DEPLOYMENT`, `AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT`, `OPENAI_API_VERSION` | –                                                                                                                   | Azure OpenAI                                                                                                                                    |
| `OPENROUTER_API_KEY`, `OPENROUTER_API_BASE`, `OPENROUTER_FLASH_MODEL`, `OPENROUTER_EMBEDDINGS_MODEL`, `OPENROUTER_RERANK_MODEL`             | – / `baidu/ernie-5.5-flash-preview:free`, `nvidia/nemotron-3.5-embed-1b:free`, `nvidia/nemotron-3.5-rerank-8b:free` | The only source of default models: ERNIE 5.5 Flash (Baidu) for the LLM (hence "LLM for relevant scoring"), Nemotron for embeddings and reranker |
| `DEEPSEEK_API_KEY`, `DEEPSEEK_API_BASE`, `DEEPSEEK_CHAT_MODEL`, `DEEPSEEK_REASONER_MODEL`                                                   | – / `deepseek-chat`, `deepseek-reasoner`                                                                            | DeepSeek (also fine as the cheap sel_LLM)                                                                                                       |
| `ZAI_API_KEY`, `ZAI_API_BASE`, `ZAI_CHAT_MODEL`                                                                                             | – / `glm-4.6`                                                                                                       | Z.ai (Zhipu GLM)                                                                                                                                |
| `MOONSHOT_API_KEY`, `MOONSHOT_API_BASE`, `KIMI_CHAT_MODEL`                                                                                  | – / `kimi-k2-0905-preview`                                                                                          | Kimi (Moonshot)                                                                                                                                 |
| `LLMGATEWAY_API_KEY`, `LLMGATEWAY_API_BASE`, `LLMGATEWAY_CHAT_MODEL`, `LLMGATEWAY_EMBEDDINGS_MODEL`                                         | – / `https://api.llmgateway.io/v1`, `deepseek-v4.1-flash`, `text-embedding-3-small`                                 | LLM Gateway (OpenAI-compatible aggregator, 250+ models, embeddings included)                                                                    |
| `MISTRAL_API_KEY`, `ANTHROPIC_API_KEY`                                                                                                      | –                                                                                                                   | Mistral, Anthropic                                                                                                                              |
| `GOOGLE_API_KEY`, `GOOGLE_CHAT_MODEL`, `GOOGLE_EMBEDDINGS_MODEL`                                                                            | – / `gemini-3.8-flash`, `gemini-embedding-001`                                                                      | Google AI (never selected by default)                                                                                                           |
| `OLLAMA_API_KEY`, `OLLAMA_API_BASE`, `OLLAMA_CHAT_MODEL`                                                                                    | – / `https://ollama.com/v1`, `gpt-oss:20b`                                                                          | Ollama Cloud (hosted Ollama models, no local Ollama needed)                                                                                     |
| `LOCAL_MODEL`, `LOCAL_MODEL_EMBEDDINGS`, `KH_OLLAMA_URL`                                                                                    | `qwen4:8b`, `nomic-embed-text`, `http://localhost:11434/v1/`                                                        | Local Ollama models                                                                                                                             |
| `LOCAL_EMBEDDINGS_MODEL`, `LOCAL_EMBEDDINGS_ONNX_FILE`                                                                                      | `onnx-community/harrier-oss-v1-270m-ONNX`, `onnx/model_quantized.onnx`                                                     | Local ONNX embeddings (no torch, no GPU)                                                                                                 |
| `FAST_EMBED_MODEL`                                                                                                                          | `BAAI/bge-base-en-v1.5`                                                                                             | Alternative fastembed model                                                                                                                     |
| `JINA_API_KEY`                                                                                                                              | –                                                                                                                   | Jina Reader fallback when local extraction fails                                                                                                |

Models are only registered in the pool when their key is present, so an
unconfigured provider does not clutter the UI; placeholder values (`your-key`,
`<YOUR_OPENAI_KEY>`) count as absent. Each pool entry is named after its
precise model name (e.g. `baidu/ernie-5.5-flash-preview:free`,
`nvidia/nemotron-3.5-rerank-8b:free`, `onnx-community/harrier-oss-v1-270m-ONNX`):
that is the name shown in every menu and expected by `BRAINED_LLM1_NAME`,
`BRAINED_LLM2_NAME`, `BRAINED_RERANKER_NAME` and `BRAINED_VERIFIER_NAME`.
Installations created before this convention are migrated automatically at
startup (entry renamed, default flag preserved), and the old names remain
accepted in existing settings.

#### Unified search (`BRAINED_` prefix)

| Variable                                                                                         | Default                                                         | Role                                                                                                                                                                                                                                                                                               |
| ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SEARXNG_URL`                                                                                    | `http://searxng:8080` (Docker)                                  | SearXNG instance; unset locally = embedded instance                                                                                                                                                                                                                                                |
| `SEARXNG_TIMEOUT_S`                                                                              | `25`                                                            | SearXNG HTTP timeout                                                                                                                                                                                                                                                                               |
| `BRAINED_MCP_TOKEN`                                                                              | empty                                                           | Bearer token of the MCP endpoint; empty = endpoint disabled                                                                                                                                                                                                                                        |
| `BRAINED_MCP_USER`                                                                               | `default`                                                       | User whose read rights apply to MCP calls                                                                                                                                                                                                                                                          |
| `BRAINED_MCP_HOST`, `BRAINED_MCP_PORT`                                                           | `127.0.0.1`, `8765`                                             | MCP listen address (`0.0.0.0:8765` in Compose)                                                                                                                                                                                                                                                     |
| `BRAINED_MCP_ENABLED`                                                                            | enabled                                                         | `false` disables the endpoint even with a token                                                                                                                                                                                                                                                    |
| `BRAINED_MCP_TOOLS`                                                                              | all but `rag_search`                                            | Comma-separated subset of `brained_search,deep_brained_search,fast_search,rag_search,list_collections,settings,get_source`                                                                                                                                                                         |
| `BRAINED_MCP_DEADLINE_S`                                                                         | `29`                                                            | Default budget of `fast_search`; keep it under the client timeout (30 s on mammouth.ai), otherwise the call is cut instead of returning partial results                                                                                                                                            |
| `BRAINED_MCP_OAUTH_CLIENT_ID`, `BRAINED_MCP_OAUTH_CLIENT_SECRET`                                 | empty                                                           | Pre-registered OAuth2 client for the endpoint's mini authorization server (platforms like Mammouth.ai, "Manual connection"); empty = OAuth off                                                                                                                                                     |
| `BRAINED_MCP_OAUTH_DCR`                                                                          | `false`                                                         | `true` enables open dynamic client registration ("Automatic connection")                                                                                                                                                                                                                           |
| `BRAINED_MCP_PUBLIC_URL`                                                                         | derived from Host header                                        | Public base URL (`https://…`) used as OAuth issuer; required when exposing the endpoint behind a TLS tunnel/proxy                                                                                                                                                                                  |
| `BRAINED_MCP_OAUTH_TOKEN_TTL_S`                                                                  | `3600`                                                          | Lifetime of OAuth access tokens (JWT)                                                                                                                                                                                                                                                              |
| `BRAINED_MCP_TAILSCALE_SERVE`                                                                    | off                                                             | `true` publishes the MCP endpoint on the tailnet with `tailscale serve` (HTTPS handled by Tailscale, no inbound port); see _Publishing on a Tailscale tailnet_                                                                                                                                     |
| `BRAINED_MCP_TAILSCALE_HTTPS_PORT`, `BRAINED_MCP_TAILSCALE_BIN`                                  | `443`, `tailscale`                                              | tailnet HTTPS port (the URL carries the port when it is not 443) / command to run (`sudo tailscale` when the daemon needs privileges)                                                                                                                                                              |
| `BRAINED_MCP_TAILSCALE_FUNNEL`                                                                   | `false`                                                         | `true` swaps `serve` for `tailscale funnel`: same URL, reachable from the Internet (hosted connectors such as mammouth.ai or chat.mistral.ai) — the node needs the `funnel` attribute in the tailnet ACLs                                                                                          |
| `BRAINED_LLM1_NAME`, `BRAINED_LLM2_NAME`                                                         | `baidu/ernie-5.5-flash-preview:free` / `liquid/lfm-3-1.7b:free` | ktem models (precise model name, as shown in the GUI) used for synthesis / URL preselection (sum_LLM falls back to `nvidia/nemotron-3.5-super-vl:free` then `mistralai/mistral-small-3.2-24b-instruct`, sel_LLM to `inclusionai/ling-3.1-flash` then `~z-ai/glm-flash-latest`, all via OpenRouter) |
| `BRAINED_VERIFIER_NAME`, `BRAINED_RERANKER_NAME`                                                 | pool defaults                                                   | citation judge / reranker (precise model name, as shown in the GUI)                                                                                                                                                                                                                                |
| `BRAINED_LLM1_TIMEOUT_S`, `BRAINED_LLM2_TIMEOUT_S`, `BRAINED_VERIFIER_TIMEOUT_S`                 | `60`, `15`, `20`                                                | LLM timeouts (capped by the remaining request deadline)                                                                                                                                                                                                                                            |
| `BRAINED_LLM_ATTEMPT_TIMEOUT_S`                                                                  | `15`                                                            | Ceiling of **one attempt** of the sum_LLM/sel_LLM cascade (one model), and the step by which a call's envelope grows per available fallback: a slow model no longer consumes the budget of the next ones. Raise it if a synthesis needs more than 15 s on the first model                          |
| `BRAINED_LLM2_SIZE`                                                                              | `little`                                                        | Preselection model size: `medium` widens the sel_LLM candidate pool and raises every per-provider cap of the `general` plan by half (Brave+DuckDuckGo and Decodo 15 → 23, AnySearch 12 → 18, Keenable 17 → 26, LangSearch 10 → 15)                                                                 |
| `BRAINED_LLM2_SYSTEM_PROMPT`, `BRAINED_LLM2_REASONING`                                           | empty                                                           | Defaults of a **sel_LLM preset** when the call brings none (MCP server): instructions prepended to the preselection prompt, and the reasoning level sent to the provider (`low`, `medium`, `high`…; empty = nothing sent). In the GUI these come from `saves/sel_LLM/presets.json`                 |
| `BRAINED_LLM2_MAX_INPUT_TOKENS`, `BRAINED_LLM2_MAX_OUTPUT_TOKENS`                                | `0`                                                             | sel_LLM token caps (0 = no cap): the preselection prompt is brought down to the input cap by dropping the last candidates, and the output cap is sent to the provider with every call                                                                                                              |
| `BRAINED_PLAN_TIMEOUT_S`                                                                         | `45`                                                            | Budget of the GUI research plan (one sel*LLM call made \_before* the search): its own deadline, not `BRAINED_LLM2_TIMEOUT_S`, which the model often exceeds while writing a full plan                                                                                                              |
| `BRAINED_CACHE_URL`                                                                              | empty (in-process memory)                                       | `redis://valkey:6379/1` in Docker                                                                                                                                                                                                                                                                  |
| `BRAINED_SEARCH_CACHE_TTL_S`, `BRAINED_PAGE_CACHE_TTL_S`, `BRAINED_ROBOTS_CACHE_TTL_S`           | `86400`, `3600`, `21600`                                        | Cache lifetimes                                                                                                                                                                                                                                                                                    |
| `BRAINED_CACHE_MAX_BYTES`                                                                        | `67108864` (64 MiB)                                             | In-memory cache ceiling per instance (LRU eviction)                                                                                                                                                                                                                                                |
| `BRAINED_PAGE_TIMEOUT_S`, `BRAINED_MAX_PAGE_BYTES`, `BRAINED_PASSAGE_CHARS`                      | `10`, `2000000`, `1200`                                         | Scraping limits                                                                                                                                                                                                                                                                                    |
| `BRAINED_SCRAPE_CONCURRENCY`, `BRAINED_SEARXNG_MAX_CONCURRENCY`                                  | `8`, `4`                                                        | Parallel scraping / parallel SearXNG queries                                                                                                                                                                                                                                                       |
| `BRAINED_MAX_URLS_PER_DOMAIN`, `BRAINED_MAX_PASSAGES_PER_URL`, `BRAINED_MAX_PASSAGES_PER_DOMAIN` | `2`, `7`, `10`                                                  | Context caps                                                                                                                                                                                                                                                                                       |
| `BRAINED_JINA_FALLBACK`                                                                          | `true`                                                          | Send the URL to a third party (Jina) when local extraction fails                                                                                                                                                                                                                                   |
| `BRAINED_SEARXNG_ENGINES`, `BRAINED_SEARXNG_CATEGORIES`, `BRAINED_SEARXNG_SAFESEARCH`            | `brave,duckduckgo,google,startpage` / `general` / `0`           | Engines queried when the request names none, categories added on demand, adult filter sent with every query                                                                                                                                                                                        |
| `BRAINED_SEARXNG_MAX_RETRIES`, `BRAINED_SEARXNG_ENGINE_COOLDOWN_S`                               | `2`, `3600`                                                     | Retries, suspension time of a failing engine                                                                                                                                                                                                                                                       |
| `LANGSEARCH_API_KEY`                                                                             | –                                                               | LangSearch API key ([dashboard](https://langsearch.com/dashboard)): second Web provider queried **in parallel** with SearXNG, its results are added to SearXNG's before the sel_LLM preselection; empty = second search skipped                                                                    |
| `BRAINED_LANGSEARCH_ENABLED`, `BRAINED_LANGSEARCH_COUNT`                                         | `true`, `0`                                                     | Query LangSearch / results per LangSearch query (API `count`, 1–50; `0` = `results_per_query`)                                                                                                                                                                                                     |
| `BRAINED_LANGSEARCH_TIMEOUT_S`, `BRAINED_LANGSEARCH_MAX_RETRIES`                                 | `10`, `1`                                                       | LangSearch timeout, retries (429/5xx only: a 400/401 is never replayed)                                                                                                                                                                                                                            |
| `BRAINED_LANGSEARCH_FRESHNESS`, `BRAINED_LANGSEARCH_TEXT_MAX_CHARS`                              | empty, `0`                                                      | API freshness preset (`noLimit`, `oneDay`, `oneWeek`, `oneMonth`, `oneYear`; empty = the request recency) / `0` = snippets, `> 0` = page text (`contents.text`, truncated before sel_LLM)                                                                                                          |
| `BRAINED_DNS_TIMEOUT_S`, `BRAINED_HTTP_POOLS`, `BRAINED_USER_AGENT`                              | `5`, `16`, `brained-search/0.1 …`                               | Network guards                                                                                                                                                                                                                                                                                     |
| `WEB_SEARCH_MAX_RESULTS`, `WEB_SEARCH_LANG`                                                      | `10`, `en`                                                      | `@WebSearch` in the chat                                                                                                                                                                                                                                                                           |

`research.*` options of the MCP tool accept the same knobs per call, which lets
an agent raise a limit without redeploying (`langsearch_enabled`,
`langsearch_count`, `langsearch_freshness`, `langsearch_text_max_chars` too; the
LangSearch key itself stays in the environment and is never a tool argument).

The `BRAINED_` prefix is the correct one; the historical typo `BRAINDED_` is
still read (with a warning in the logs). In Compose, only the correct prefix is
interpolated.

#### Service mode, authentication, ports

| Variable                                                                                                | Default                      | Role                                                                               |
| ------------------------------------------------------------------------------------------------------- | ---------------------------- | ---------------------------------------------------------------------------------- |
| `KOTAEMON_PORT`                                                                                         | `7861`                       | GUI port, host and container (7860 is left for the original Kotaemon image)        |
| `KH_APP_NAME`                                                                                           | `Brained Search`             | Name displayed in the GUI: browser tab, login and first-setup headings, chat label |
| `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT`, `GRADIO_TEMP_DIR`                                           | `0.0.0.0` in Compose, `7861` | Low-level Gradio overrides                                                         |
| `KH_GRADIO_SHARE`                                                                                       | `false`                      | Public Gradio share link                                                           |
| `KH_SSO_ENABLED`                                                                                        | `false`                      | Serve the GUI behind SSO (FastAPI + gradiologin)                                   |
| `KH_DEMO_MODE`                                                                                          | `false`                      | Serve the GUI behind a Google demo login (FastAPI + authlib)                       |
| `AUTHENTICATION_METHOD`                                                                                 | `GOOGLE`                     | With `KH_SSO_ENABLED`: `KEYCLOAK` or `GOOGLE`                                      |
| `KEYCLOAK_SERVER_URL`, `KEYCLOAK_REALM`, `KEYCLOAK_CLIENT_ID`, `KEYCLOAK_CLIENT_SECRET`                 | –                            | Keycloak OpenID Connect                                                            |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `SECRET_KEY`                                                | –                            | Google OIDC / session secret                                                       |
| `KH_FEATURE_USER_MANAGEMENT`, `KH_FEATURE_USER_MANAGEMENT_ADMIN`, `KH_FEATURE_USER_MANAGEMENT_PASSWORD` | `true`, `admin`, `admin`     | Built-in user management                                                           |
| `KH_ENABLE_FIRST_SETUP`, `KH_FIRST_SETUP`                                                               | `true`, `false`              | First-setup wizard                                                                 |

### 2. `flowsettings.py` — model pools and storage

Everything the application knows about models and storage is declared here:
`KH_LLMS`, `KH_EMBEDDINGS`, `KH_RERANKINGS`, `KH_INDICES`, `KH_REASONINGS`,
`KH_DOCSTORE` (LanceDB), `KH_VECTORSTORE` (Chroma), `KH_DATABASE` (SQLite) and
the data directories under `ktem_app_data/`.

Default selection rules:

- **LLM**: `baidu/ernie-5.5-flash-preview:free` on OpenRouter as soon as
  `OPENROUTER_API_KEY` is set — this is also the value of "LLM for relevant
  scoring" in collection settings. Ollama when `LOCAL_MODEL` is set. OpenAI and
  Google are **never** selected by default, even with a valid key (they remain
  selectable in _Resources → LLMs_).
- **Embeddings**: Nemotron (`nvidia/nemotron-3.5-embed-1b:free`) on OpenRouter
  when the key is set, otherwise the local ONNX Harrier model
  (`onnx-community/harrier-oss-v1-270m-ONNX`).
- **Reranker**: Nemotron (`nvidia/nemotron-3.5-rerank-8b:free`) via OpenRouter
  when its key is set, otherwise none.

Anything set here can be overridden interactively in **Resources** (LLMs,
Embeddings, Rerankings, Index Collections) and **Settings**, without editing the
file. Values are persisted in the application data directory.

### 3. `searxng/settings.yml` — web search engine

Shipped configuration: JSON output enabled (required by the API), no rate
limiter (internal use), image proxy on, `max_request_timeout: 20`, and Valkey as
shared cache.

- `use_default_settings: true` loads the **whole** SearXNG catalogue (`brave`,
  `duckduckgo`, `google`, `startpage`, `bing`, `mojeek`, `wikipedia`, `arxiv`,
  `stackoverflow`, `github`…): any engine or category named in the request works.
  `brave` and `google` (shipped disabled) and `startpage` (shipped inactive) are
  explicitly enabled.
- The engines queried by default are **not** an instance setting: the
  application sends `brave,duckduckgo,google,startpage` when the request names
  none (`BRAINED_SEARXNG_ENGINES`). Do not restrict the catalogue in this file
  (`keep_only`): the other engines would become unusable.
- An engine that captchas automated instances (`startpage` and its Anubis
  challenge, for instance) is suspended automatically when SearXNG reports it as
  unresponsive, then rehabilitated.
- The Valkey cache uses the `valkey:` key expected by recent images; on an older
  image, rename it to `redis:`.
- Never expose this service publicly with the example secret; `init_stack.sh`
  replaces `CHANGE_ME_INIT_STACK`, and the Compose healthcheck refuses to start
  while it is still present.

### 4. In the GUI

**Unified search** tab — everything is adjustable per search, no redeploy
(see [GUIDE-GUI.md](GUIDE-GUI.md) for what each control changes):

- brief, keyword sets, sources (RAG and/or web), collections, sum_LLM and sel_LLM,
  and their fallbacks (2 per role: provider + exact model name);
- _sel_LLM preset_: the menu only picks a name; everything else is set in
  `saves/sel_LLM/presets.json` (a hand-edited file the application never
  rewrites; "Reload presets" re-reads it without restarting). A preset carries
  the **size** of sel_LLM (**little**: 4 × k candidate URLs in the preselection
  prompt, unchanged `general`-plan caps; **medium**: 7 × k, caps raised by half
  — k being the scraped URLs plus the reserve), the **system prompt** prepended
  to the preselection prompt, the **reasoning level** sent to the provider
  (`low`, `medium`, `high`…, empty = nothing sent) and the **token caps** for
  input (the last candidates are dropped from the prompt) and output. The
  little/medium choice is no longer in the GUI: it duplicated the preset;
- _research plan_: with "Plan the search from the brief (sel_LLM)" checked (the
  default), sel_LLM writes 2 to 4 queries, the search languages, the recency and
  the SearXNG category from the brief, filling only the fields you left empty;
  "Preview the plan" writes it into the fields without searching. This is a GUI
  setting only: MCP calls always bring their own keyword sets;
- _Limits & budget_: max URLs (1–50), passages, token budget, deadline,
  results per query, query variants, RAG top-k, second pass;
- _Web sources & scraping_: recency, languages, included/excluded domains,
  URL per domain, passages per URL, page timeout, max page size, robots.txt,
  sel_LLM preselection, ignore caches, Jina fallback and key;
- _SearXNG engines_: engines, categories (loadable from the instance), adult
  filtering, sum_LLM/sel_LLM timeouts;
- _Answer quality_: output format, reranking toggle (off by default) with the
  reranker it uses, citation verification, LLM judge and strict mode (the three
  unchecked by default).

Results show the answer, a claims table with confidence and evidence links, the
sources consulted, the retained passages, the discarded URLs with their reason,
contradictions, missing information, the trace, and Markdown/JSON exports.

**Resources** — Index Collections (create collections, upload and index files),
LLMs, Embeddings, Rerankings (and `Set default` to switch models), MCP Servers
(outbound MCP servers usable by the chat), **MCP tools** (checkboxes selecting
the tools exposed by the built-in endpoint; applying restarts it without
restarting the app).

**Settings** — reasoning pipeline (simple QA, question decomposition, ReAct,
ReWOO), language, max context length.

## Using the application

1. **Index documents** — _Resources → Index Collections → Add_ a collection,
   then upload files (`.pdf`, `.html`, `.mhtml`, `.xlsx` out of the box; more
   formats with the heavier Docker build options or Unstructured).
2. **Ask the chat** — the _Chat_ tab answers from the selected collections, with
   citations and a PDF viewer. `@WebSearch` adds live web results through
   SearXNG.
3. **Run a unified search** — _Unified search_: write a brief, add keyword
   sets, pick a profile, press _Lancer la recherche_. Read the synthesis, then
   audit it through the claims table and the passages.
4. **Automate** — call the same engine through the MCP endpoint (below).

## Exposing the search to AI agents (MCP)

The application hosts an MCP endpoint (streamable HTTP, default port 8765,
path `/mcp`, the MCP SDK default path, bearer authentication).

```bash
# in .env
BRAINED_MCP_TOKEN=<a long random secret>
BRAINED_MCP_USER=default
```

| Tool               | Usage                                                                                                                                                                                                                                       |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `brained_search`   | brief + keyword sets + sources + profile + every UI option → structured, cited result                                                                                                                                                       |
| `fast_search`      | same retrieval as `brained_search`, but **no sum_LLM synthesis** (default profile `fast`): the ranked raw results are returned directly as the answer                                                                                       |
| `rag_search`       | internal documents only                                                                                                                                                                                                                     |
| `list_collections` | accessible collections                                                                                                                                                                                                                      |
| `settings`         | categories accepted by `brained_search.categories`, the engines the instance loads (all of them, and grouped by SearXNG category), plus a description of every advanced parameter of the search tools (not in their schema, to save tokens) |
| `get_source`       | full text of one passage (`id`, plus `search_id`)                                                                                                                                                                                           |

Client-side registration example:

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

Notes:

- The endpoint does not start without `BRAINED_MCP_TOKEN`, and the application
  keeps working normally in that case.
- **One endpoint = one user.** Tools apply the read rights of
  `BRAINED_MCP_USER`; never share a single endpoint between people.
- The port is not published by Compose; publish `127.0.0.1:8765:8765` only if
  you need host access.
- Which tools are exposed, by priority: the selection ticked in
  _Resources → MCP tools_ (persisted in `ktem_app_data/mcp_tools.json`), then
  `BRAINED_MCP_TOOLS`, then all tools **except `rag_search`**, which stays
  unticked until someone enables it (document search over the internal
  indices is opt-in).
- A standalone server also exists for use outside the app
  (`python -m brained_search.mcp_server`, stdio or HTTP). It has no access to the
  Kotaemon indices: its RAG comes from a documents directory
  (`BRAINED_RAG_DOCS_DIR`, subfolders = collections) or it is web-only. sum_LLM/sel_LLM
  are then reached through `BRAINED_LLM1_BASE_URL` / `_API_KEY` / `_MODEL` (same
  for `sel_LLM`); without them, `brained_search` answers without synthesis.
- **Connecting a remote platform (e.g. Mammouth.ai "Custom MCP")**: the platform
  must reach a **public HTTPS URL** (localhost/private IPs are refused; put a TLS
  tunnel or reverse proxy in front of port 8765). Two auth modes work:
  - _API key_: paste `BRAINED_MCP_TOKEN` — the platform sends it as
    `Authorization: Bearer <key>` on every call, which the endpoint already
    accepts;
  - _client ID + secret_ (OAuth): set `BRAINED_MCP_OAUTH_CLIENT_ID` /
    `BRAINED_MCP_OAUTH_CLIENT_SECRET` (manual registration) or
    `BRAINED_MCP_OAUTH_DCR=true` (dynamic registration) and
    `BRAINED_MCP_PUBLIC_URL` to the public HTTPS base URL. The endpoint then
    serves the OAuth2 metadata (`/.well-known/oauth-authorization-server`,
    `/.well-known/oauth-protected-resource`), `/oauth/register`,
    `/oauth/authorize` (code + PKCE) and `/oauth/token`
    (`authorization_code` + `client_credentials`), issuing JWTs signed with a
    key derived from the master token; both the static bearer and these JWTs
    are accepted on `/mcp`.

### Publishing on a Tailscale tailnet

The endpoint keeps listening on `127.0.0.1`: Tailscale publishes it over HTTPS
on the machine's MagicDNS name, so nothing answers on the public interface and
no inbound port is opened — only nodes of the tailnet reach the service.

```bash
# in .env
BRAINED_MCP_TAILSCALE_SERVE=true
```

Once the MCP port answers, the app runs by itself:

```bash
tailscale serve --bg --https=443 http://127.0.0.1:8765
```

Tailnet clients then use `https://<machine>.<tailnet>.ts.net/mcp`, with a
certificate managed by Tailscale (HTTPS certificates must be enabled for the
tailnet in the admin console). The tailnet URL also becomes the OAuth issuer
when `BRAINED_MCP_PUBLIC_URL` is empty, and _Resources → MCP tools_ shows both
the local and the tailnet address.

An OAuth connector ("custom connector") needs the bundled authorization server:
`BRAINED_MCP_OAUTH_DCR=true` (or a pre-registered client via
`BRAINED_MCP_OAUTH_CLIENT_ID`/`_SECRET`). The `/mcp` 401 then advertises
`WWW-Authenticate: Bearer resource_metadata="…/.well-known/oauth-protected-resource"`,
and that URL also answers with the resource path appended
(`…/.well-known/oauth-protected-resource/mcp`, RFC 9728). Native clients coming
back on `http://127.0.0.1:<port>/…` are accepted (RFC 8252). A _tailnet only_
`serve` is reachable from tailnet nodes only: Claude Desktop or Claude Code on a
tailnet machine work, whereas hosted connectors (mammouth.ai, chat.mistral.ai,
claude.ai, chatgpt.com) need `BRAINED_MCP_TAILSCALE_FUNNEL=true` — the app then
runs `tailscale funnel`, same URL but public, the node requiring the `funnel`
attribute in the tailnet ACLs. The token and OAuth remain the only barrier.

- `--bg` makes the configuration persistent: it outlives the app. Remove it with
  `tailscale serve --https=443 off` (that port only) or
  `tailscale serve reset` (every serve entry of the machine).
- `BRAINED_MCP_TAILSCALE_BIN="sudo tailscale"` when the app's user cannot drive
  `tailscaled` directly; `BRAINED_MCP_TAILSCALE_HTTPS_PORT=8443` moves the HTTPS
  port (the URL then carries `:8443`).
- Docker: `tailscale serve` must run from the host (the container has no
  `tailscaled`); publish `127.0.0.1:8765:8765` and proxy that port.
- If `tailscale serve` fails, the reason is logged, and shown in the GUI status
  line: most often HTTPS certificates are not enabled for the tailnet, or the
  user lacks rights on the daemon.

## Pipeline plugins

Two different extension mechanisms live in this repository, with different
lifecycles — neither replaces the other:

|                        | **search provider**                                                              | **pipeline plugin**                                                                               |
| ---------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| what it is             | a `pip install`ed package declaring an entry point in `brained_search.providers` | a versioned folder (`plugin.py`, `manifest.json`, `config.toml`) under the plugins root           |
| what it returns        | Web results, like SearXNG or LangSearch                                          | one pipeline step: `hits` (`llm2`, `scraper`), `passages`/`documents` (`llm1`), `data` (`output`) |
| where you configure it | `Resources → Categories` (per application category)                              | `Resources → Plugins` (install, activate, allow)                                                  |
| disable it by          | removing the name from the category                                              | `enabled = false` and/or removing it from the allowlist                                           |

**Pipeline plugins** add optional **steps** to the search pipeline. They run as
**trusted Python code**: there is no sandbox and no signature — only enable code
you have read.

A plugin lives in the plugins folder (`BRAINED_PIPELINE_PLUGINS_DIR`, default
`saves/plugins` at the root of the app): `manifest.json`, `plugin.py`, `config.toml`, optional
`README.md` and `versions/vNNNN` snapshots. Three states are kept separate:

1. **installed** — the folder exists (copy, ZIP import, skeleton, or created
   from a URL); an installed plugin never runs;
2. **active** — `enabled = true` in its `config.toml`;
3. **allowed** — listed in the ordered allowlist, persisted in
   `saves/pipeline_plugins.json` (root of the app): the app **and** the standalone MCP
   server read that file, and `BRAINED_PIPELINE_PLUGINS` is only a deployment
   override (a variable set in the environment, even empty, wins).

`Resources → Plugins` shows the overview and does the gestures: **Activate**
(writes `enabled` **and** adds to the allowlist after a trust checkbox),
_Enable on disk only_, _Remove from the list_, configuration, file editing with
confirmation, a test that runs the plugin once **without activating it**,
snapshots/versions/restore, ZIP import/export (secrets stripped from
`config.toml`), and an optional link to a plugin download page (a clickable
link only, never embedded or fetched content).

**Create from a URL**: a fixed page (no `{query}`) is re-read on each call; a
search template (`{query}` in the URL) substitutes the encoded query first. The
plugin reads pages through the pipeline scraper (`services.fetch_url`: SSRF
guard, `robots.txt`, byte limit, timeout, Jina fallback) and returns the **page
consulted, not a parsed SERP**, with passages scored by word overlap.

An `output` plugin produces a direct result: its own block next to the answer
in _Unified search_, and an MCP tool **`plugin_<name>`** (`query` required,
`keyword_sets`/`lang` optional) that runs it once and returns
`{ok, plugin, target, output, errors, duration_ms}` — no Web search, bounded to
30 s and 2 concurrent calls. `run_direct_plugin()` is the same call from Python,
used by the _Interroger un plugin directement_ accordion. The tool list is frozen when the MCP server
is built: activating a plugin, changing the allowlist or the MCP selection
(`mcp_tools.json`) requires restarting the hosted endpoint (the Activate button
does it) or the standalone server — which reads `pipeline_plugins.json` at
startup, so the same allowlist applies to both.

Contract, management API, archive security and limits:
[`plugins-api.md`](plugins-api.md). A ready-to-copy example, disabled by
default: [`examples/brained_plugins/demo_echo/`](examples/brained_plugins/demo_echo/README.md).

## Service modes

`app.py` is the single entry point; the mode is chosen by configuration.

| Mode             | Trigger               | Behaviour                                                                                                            |
| ---------------- | --------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Simple (default) | –                     | The Gradio app listens directly on `GRADIO_SERVER_PORT` (7861)                                                       |
| SSO              | `KH_SSO_ENABLED=true` | FastAPI + `gradiologin`, GUI mounted at `/app`; Keycloak or Google per `AUTHENTICATION_METHOD`                       |
| Demo             | `KH_DEMO_MODE=true`   | FastAPI + `authlib` Google login at `/login`, GUI at `/app`, file root `/app`, user management and LightRAG disabled |

In every mode the MCP server is started when `BRAINED_MCP_TOKEN` is set.

## Development

```bash
uv sync                              # workspace + dev group
.venv/bin/python app.py              # GUI + MCP endpoint
scripts/run_local.sh                 # same, with the embedded SearXNG (no Docker)
```

Tests:

```bash
cd libs/brained_search && python -m unittest discover -s tests
cd libs/kotaemon && uv run pytest    # library tests, as CI runs them
```

Inside `libs/brained_search/tests` you will find coverage of option precedence
over profiles, the sel_LLM JSON parser and URL re-attachment, RRF fusion,
approximate deduplication, per-URL/per-domain caps, cache behaviour, engine
suspension, SSRF guards, bounded DNS, multi-IP fallback and the MCP surface
(the latter requires the `mcp` extra).

Code style: `pre-commit run --all-files` (black, isort, flake8, codespell).
Commits follow Conventional Commits (`.commitlintrc`).

Repository layout:

```
app.py                    single entry point (GUI + MCP endpoint)
flowsettings.py           model pools, storages, indices, settings
docker-compose.yml        kotaemon + searxng + valkey stack
Dockerfile                deps / lite / full(+paddle, ollama) stages
install.sh                no-Docker installer (uv, SearXNG, `brained`)
scripts/                  init_stack.sh, run_local.sh, legacy installers
searxng/settings.yml      web search engine configuration
libs/kotaemon/            Kotaemon core (indices, retrievers, storages, MCP)
libs/ktem/                application layer (UI pages, MCP server bridge)
libs/brained_search/      unified RAG + web research engine
```

## Troubleshooting

| Symptom                                   | Likely cause and fix                                                                                                                                                                  |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GUI up, web results empty                 | SearXNG unreachable. Check `docker compose ps`, then `docker compose exec searxng wget -qO- 'http://localhost:8080/search?q=test&format=json'`. `search.formats` must include `json`. |
| Stack refuses to start                    | `searxng/settings.yml` still contains `CHANGE_ME_INIT_STACK` (healthcheck) and/or `.env` has no `BRAINED_MCP_TOKEN`. Run `scripts/init_stack.sh`.                                     |
| MCP client gets 401                       | Missing or wrong `Authorization: Bearer …`, or `BRAINED_MCP_TOKEN` is empty so the endpoint never started (see `docker compose logs kotaemon`).                                       |
| MCP client gets 404                       | Wrong path: it is `/mcp`, on port 8765, not the GUI port.                                                                                                                             |
| "no LLM available" / empty synthesis      | No provider key. Set one in `.env`, then `docker compose up -d` (or restart `brained`).                                                                                               |
| A collection lost after a rebuild         | The volume was removed. Data lives in `kotaemon_app_data`.                                                                                                                            |
| Office documents rejected                 | Slim build with `INSTALL_OFFICE=false`. Rebuild with `INSTALL_OFFICE=true docker compose build`.                                                                                      |
| First indexing very slow                  | The local ONNX embedding model is downloading (~345 MB int8) — or set an API embedding key, or `LOCAL_EMBEDDINGS_ONNX_FILE=onnx/model_q4f16.onnx` (172 MB).                           |
| A specific site is never scraped          | Check _URL écartées (motif)_: `robots.txt`, private address, timeout, or a domain cap.                                                                                                |
| Scraping blocked behind a corporate proxy | Configure proxies in `searxng/settings.yml` (`outgoing.proxies`) and/or set `BRAINED_JINA_FALLBACK=false` for a strictly internal setup.                                              |

## License and credits

Apache License 2.0 — see [LICENSE.txt](LICENSE.txt). Built on
[Kotaemon](https://github.com/Cinnamon/kotaemon) by Cinnamon AI. The web search
engine is [SearXNG](https://github.com/searxng/searxng), used unmodified over
HTTP, under AGPL-3.0; the cache is [Valkey](https://valkey.io/).

[Français](README.fr.md)
