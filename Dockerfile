# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# Image de la pile Kotaemon + recherche unifiée (brained_search).
#
# Cibles :
#   base   : système d'exécution minimal + uv
#   deps   : compilateurs + résolution uv (étage jetable, absent des images)
#   lite   : exécution seule (sans OCR, office, lecteurs optionnels)
#   full   : lite + OCR/office/torch CPU/lecteurs optionnels  ← utilisée par compose
#   paddle : full + paddlepaddle-gpu (hôte GPU uniquement : roues CUDA)
#   ollama : full + Ollama et un modèle d'embeddings
#
# Ce qui n'est plus téléchargé par rapport à la version précédente :
#   - les roues CUDA (`nvidia-*-cu12`, `triton` : ~3,5 Go) : `uv sync` les
#     installait parce que sentence-transformers tire torch depuis PyPI.
#     torch/torchvision viennent de l'index CPU de PyTorch ;
#   - le groupe `dev` du projet (black, flake8, ipython, pytest, sphinx… ; les
#     extras `dev` de kotaemon[all] restent tirés par le verrou) : inutile à
#     l'exécution ;
#   - la chaîne de compilation (gcc, g++, git, unzip, libpoppler-dev,
#     libmagic-dev) : elle reste cantonnée à l'étage `deps` ;
#   - les caches apt et uv sont montés **et réutilisés** : plus de
#     `--no-cache`/`--no-cache-dir`, qui désactivaient ces caches (le montage
#     de cache uv ne servait donc à rien) ;
#   - plus de `--mount=type=ssh` : aucune dépendance git+ssh n'est nécessaire,
#     et ce montage fait échouer la construction sans agent SSH transmis.
#
# Options de construction (valeurs par défaut = image complète, comme avant).
# docker-compose.yml les passe à false par défaut (pile PDF + web) :
#   INSTALL_OFFICE=false    pas de LibreOffice (~700 Mo) : .doc/.docx/.xls
#   INSTALL_AUDIO=false     pas de ffmpeg (~80 Mo) : transcription audio
#   INSTALL_DOCLING=false   pas de docling ni torchvision (~600 Mo)
#   INSTALL_LIGHTRAG=false  pas de LightRAG (index de graphe)
# ---------------------------------------------------------------------------

ARG PYTHON_VERSION=3.11

# --------------------------------------------------------------- système
FROM python:${PYTHON_VERSION}-slim AS base

ARG TARGETPLATFORM
ARG TARGETARCH

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=UTF-8 \
    TARGETARCH=${TARGETARCH} \
    PDFJS_PREBUILT_DIR=/app/libs/ktem/ktem/assets/prebuilt/pdfjs-dist

WORKDIR /app

# Paquets utiles à l'exécution seulement (poppler pour les PDF, libmagic pour
# la détection de type). Les caches apt sont montés : les .deb déjà
# téléchargés sont réutilisés d'une construction à l'autre.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        poppler-utils \
        libmagic1 \
        curl \
        ca-certificates

# uv sert aussi aux étages suivants ; le cache pip évite de le retélécharger.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install "uv>=0.5"

# --------------------------------------------------------- compilation
FROM base AS deps

# Outils nécessaires pour *construire* les roues (llama-cpp-python, magic…) :
# ils ne sont pas copiés dans les images finales. `cargo` (Rust, ~250 Mo) est
# volontairement absent : aucune dépendance du verrou n'en a besoin ; l'ajouter
# ici si une future dépendance Rust sans roue manylinux apparaît.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        git \
        unzip \
        libpoppler-dev \
        libmagic-dev

# PDF.js : téléchargé une fois ici, puis copié dans l'image finale.
COPY scripts/download_pdfjs.sh /app/scripts/download_pdfjs.sh
RUN chmod +x /app/scripts/download_pdfjs.sh && \
    bash scripts/download_pdfjs.sh "$PDFJS_PREBUILT_DIR"

# Le code est copié avant `uv sync` (les paquets du workspace sont installés en
# mode éditable : ils ont besoin de leurs sources). Les téléchargements, eux,
# sont mutualisés par le cache uv monté ci-dessous.
COPY . /app
COPY .env.example /app/.env

# `.python-version` épingle 3.10 (poste de développement) : uv téléchargerait
# alors son propre interpréteur dans /root/.local/share/uv/python, hors du
# répertoire /app copié vers les étages suivants. Le venv de l'image
# deviendrait inutilisable (« No virtual environment … found »). On impose donc
# le Python fourni par l'image ; le verrou reste valable (requires-python
# « >=3.10 », résolution universelle).
ENV UV_PYTHON=/usr/local/bin/python3.11 \
    UV_PYTHON_PREFERENCE=only-system
RUN rm -f /app/.python-version

# Résolution du verrou sans groupe `dev` et sans pile GPU :
#  - torch/torchvision : remplacés juste après par les roues CPU ;
#  - triton et nvidia-* : dépendances du torch CUDA, jamais utilisées ici.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups \
        --no-install-package torch \
        --no-install-package torchvision \
        --no-install-package triton \
        --no-install-package nvidia-cublas-cu12 \
        --no-install-package nvidia-cuda-cupti-cu12 \
        --no-install-package nvidia-cuda-nvrtc-cu12 \
        --no-install-package nvidia-cuda-runtime-cu12 \
        --no-install-package nvidia-cudnn-cu12 \
        --no-install-package nvidia-cufft-cu12 \
        --no-install-package nvidia-cufile-cu12 \
        --no-install-package nvidia-curand-cu12 \
        --no-install-package nvidia-cusolver-cu12 \
        --no-install-package nvidia-cusparse-cu12 \
        --no-install-package nvidia-cusparselt-cu12 \
        --no-install-package nvidia-nccl-cu12 \
        --no-install-package nvidia-nvjitlink-cu12 \
        --no-install-package nvidia-nvtx-cu12

# Torch CPU (sentence-transformers en dépend). Versions alignées sur uv.lock :
# les changer ici sans changer le verrou peut créer un conflit. La version est
# demandée avec le suffixe local `+cpu` : PyPI n'expose pas ces roues, donc le
# résolveur ne peut pas retomber sur le torch CUDA (et ses ~3,5 Go de nvidia-*).
# `unsafe-best-match` est nécessaire car uv, par défaut, ne regarde que le
# premier index qui publie un paquet : PyPI ne connaît pas `2.8.0+cpu`.
ARG TORCH_VERSION=2.8.0
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python .venv "torch==${TORCH_VERSION}+cpu" \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        --index-strategy unsafe-best-match

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python .venv \
        "pdfservices-sdk@git+https://github.com/niallcm/pdfservices-python-sdk.git@bump-and-unfreeze-requirements"

# ------------------------------------------------------------ exécution
FROM base AS lite

ARG TARGETARCH

# Le code, le venv et PDF.js viennent de l'étage de compilation : les
# compilateurs restent derrière.
COPY --from=deps /app /app

# GraphRAG (paquet amd64 uniquement) : présent aussi dans `lite`, comme avant.
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$TARGETARCH" = "amd64" ]; then \
        uv pip install --python .venv "graphrag<=0.3.6" future; \
    fi

ENTRYPOINT ["sh", "/app/launch.sh"]

# --------------------------------------------------------------- complet
FROM lite AS full

ARG TARGETARCH
ARG INSTALL_OFFICE=true
ARG INSTALL_AUDIO=true
ARG INSTALL_DOCLING=true
ARG INSTALL_LIGHTRAG=true
ARG TORCHVISION_VERSION=0.23.0

# OCR, plus office/audio/lecteurs optionnels selon les options de construction.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-jpn \
        libsm6 \
        libxext6 && \
    if [ "$INSTALL_OFFICE" = "true" ]; then \
        apt-get install -y --no-install-recommends libreoffice; \
    else \
        echo "LibreOffice ignoré (INSTALL_OFFICE=$INSTALL_OFFICE) : pas de conversion .doc/.docx/.xls"; \
    fi && \
    if [ "$INSTALL_AUDIO" = "true" ]; then \
        apt-get install -y --no-install-recommends ffmpeg; \
    else \
        echo "ffmpeg ignoré (INSTALL_AUDIO=$INSTALL_AUDIO) : pas de transcription audio"; \
    fi

# Unstructured (PDF, images, HTML…) et les extras « adv » de kotaemon.
# torch est déjà là en version CPU : uv ne le remplace pas par la roue CUDA.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python .venv "libs/kotaemon[adv]" "unstructured[all-docs]"

# Données NLTK attendues par LlamaIndex.
RUN /app/.venv/bin/python -c "from llama_index.core.readers.base import BaseReader"

# Lecteur optionnel docling (extraction figures/tableaux). torchvision est
# installé depuis l'index CPU : la roue PyPI est liée à CUDA et casse à
# l'import avec un torch CPU.
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_DOCLING" = "true" ]; then \
        uv pip install --python .venv "torchvision==${TORCHVISION_VERSION}+cpu" \
            --index-url https://download.pytorch.org/whl/cpu \
            --extra-index-url https://pypi.org/simple \
            --index-strategy unsafe-best-match && \
        uv pip install --python .venv "libs/kotaemon[docling]"; \
    else \
        echo "docling ignoré (INSTALL_DOCLING=$INSTALL_DOCLING)"; \
    fi

# RAG optionnel LightRAG (index de graphe). USE_LIGHTRAG conditionne aussi son
# apparition dans l'interface : les deux doivent rester cohérents.
ENV USE_LIGHTRAG=${INSTALL_LIGHTRAG}
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_LIGHTRAG" = "true" ]; then \
        uv pip install --python .venv "libs/kotaemon[lightrag]"; \
    else \
        echo "LightRAG ignoré (INSTALL_LIGHTRAG=$INSTALL_LIGHTRAG)"; \
    fi

ENTRYPOINT ["sh", "/app/launch.sh"]

# ------------------------------------------------------ PaddleOCR (GPU)
FROM full AS paddle

# ATTENTION : cette cible télécharge bien des roues CUDA (~2 Go) et ne sert
# qu'aux hôtes GPU. `docker compose` n'utilise pas cette cible.
ARG CUDA_VERSION=130

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python .venv "paddlepaddle-gpu==3.3.0" \
        -i "https://www.paddlepaddle.org.cn/packages/stable/cu${CUDA_VERSION}/" && \
    uv pip install --python .venv "libs/kotaemon[paddleocr]"

ENTRYPOINT ["sh", "/app/launch.sh"]

# --------------------------------------------------------- Ollama inclus
FROM full AS ollama

# Ollama + un modèle d'embeddings (~275 Mo) : utile seulement pour cette cible.
RUN curl -fsSL https://ollama.com/install.sh | sh
RUN nohup bash -c "ollama serve &" && sleep 4 && ollama pull nomic-embed-text

ENTRYPOINT ["sh", "/app/launch.sh"]
