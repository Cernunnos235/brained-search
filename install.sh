#!/bin/bash
# ---------------------------------------------------------------------------
# Installation sans Docker (Linux) de brained_search : application unifiée
# RAG + recherche web (Kotaemon GUI + serveur MCP + SearXNG embarqué).
#
#   curl -fsL <dépôt>/install.sh | bash
#   (ou, depuis une copie du dépôt : ./install.sh)
#
# Ce que fait ce script :
#   1. installe uv si absent (un seul binaire ~25 Mo, gère aussi Python) ;
#   2. crée le venv de l'application avec uv, SANS torch ni les roues CUDA
#      (~2 Go évités) : les embeddings passent par l'API (OpenRouter) ou par
#      fastembed/ONNX en local ;
#   3. installe SearXNG dans un venv séparé (moteur de recherche web,
#      AGPL-3.0, non modifié) avec une configuration locale minimale ;
#   4. installe la commande « brained » dans ~/.local/bin.
#
# Paquets système utiles (petits, best-effort) : poppler-utils, libmagic1.
#
# Au premier lancement, « brained » télécharge le modèle d'embeddings local
# (~345 Mo pour la variante int8 par défaut ; ~172 Mo avec
# LOCAL_EMBEDDINGS_ONNX_FILE=onnx/model_q4f16.onnx)
# si aucune clé d'API n'est configurée.
# ---------------------------------------------------------------------------

set -euo pipefail

# URL du dépôt git (pour l'installation à distance « curl ... | bash »).
# Laissé vide par défaut : dans ce cas le script doit être lancé depuis une
# copie du dépôt (./install.sh).
BRAINED_REPO_URL="${BRAINED_REPO_URL:-}"

DATA_DIR="${BRAINED_DATA_DIR:-$HOME/.local/share/brained-search}"
BIN_DIR="${BRAINED_BIN_DIR:-$HOME/.local/bin}"
SEARXNG_DIR="$DATA_DIR/searxng"
SEARXNG_VENV="$DATA_DIR/searxng-venv"
SEARXNG_SETTINGS="$DATA_DIR/searxng-settings.yml"
SEARXNG_PORT="${BRAINED_SEARXNG_PORT:-8888}"

# Version figée de SearXNG embarqué : le commit ci-dessous est exactement celui
# de l'image épinglée dans docker-compose.yml (docker tag 2026.11.6-ac11e14c5).
# SearXNG ne publie pas de tags git : une version est une date + SHA de commit.
# Télécharger `master` rendrait l'installation sans Docker non reproductible et
# ferait diverger les deux chemins (moteurs, variables SEARXNG_*, format JSON).
# Montée de version : changer ces trois valeurs ET le tag d'image du compose,
# après avoir vérifié le démarrage et `search?format=json`.
SEARXNG_VERSION_DATE="2026.11.6"
SEARXNG_COMMIT_SHORT="ac11e14c5"
SEARXNG_COMMIT="ac11e14c5edf995d4d2f066bfb885a614f52a978"
SEARXNG_DOCKER_TAG="$SEARXNG_VERSION_DATE-$SEARXNG_COMMIT_SHORT"
SEARXNG_STAMP="$DATA_DIR/searxng-version"

say() { printf '\033[1;34m[brained]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[brained]\033[0m %s\n' "$*" >&2; exit 1; }

# Télécharge une archive tar.gz (GitHub) et l'extrait dans $2. Seuls curl et tar
# sont nécessaires : git n'est pas requis pour installer l'application.
download_tarball() {
    local url="$1" dest="$2" tmp
    tmp="$(mktemp -d "$DATA_DIR/.download.XXXXXX")" || return 1
    if ! curl -fsSL "$url" | tar -xz -C "$tmp" --strip-components=1; then
        rm -rf "$tmp"
        return 1
    fi
    mv "$tmp" "$dest"
}

command -v curl >/dev/null || die "curl est requis (apt install curl)."
command -v tar >/dev/null || die "tar est requis (apt install tar)."

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"

# exécution depuis un tube (curl | bash) : pas de copie locale du dépôt.
if [ ! -f "$APP_DIR/pyproject.toml" ]; then
    if [ -z "$BRAINED_REPO_URL" ]; then
        die "Ce script doit être lancé depuis une copie du dépôt (./install.sh),
ou avec l'URL du dépôt :  BRAINED_REPO_URL=<git-url> bash install.sh"
    fi
    # ici l'URL fournie est une URL git : git est indispensable.
    command -v git >/dev/null || die "git est requis pour cloner $BRAINED_REPO_URL (apt install git)."
    say "Clonage du dépôt..."
    git clone --depth 1 "$BRAINED_REPO_URL" "$DATA_DIR/app"
    APP_DIR="$DATA_DIR/app"
fi

# ------------------------------------------------------------- 1. uv
if ! command -v uv >/dev/null; then
    say "Installation de uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null || die "uv introuvable après installation."
fi

# ------------------------------------------- 2. venv applicatif (slim)
# torch / torchvision / triton / nvidia-* exclus, comme dans le Dockerfile :
# la GUI, le RAG (chromadb, llama-index), le serveur MCP et fastembed
# fonctionnent sans. sentence-transformers est installé mais inutilisé sans
# torch : le défaut local est fastembed.
say "Installation des dépendances Python (sans torch/CUDA, ~250 Mo)..."
(
    cd "$APP_DIR"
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
)

# ----------------------------------------------- 3. SearXNG embarqué
mkdir -p "$DATA_DIR"
# Installation antérieure ayant pris `master` (pas de marqueur, ou marqueur
# d'un autre commit) : l'archive est remplacée par le commit figé, sinon les
# deux chemins d'installation ne tournent pas sur le même SearXNG.
if [ -d "$SEARXNG_DIR" ] && [ "$(cat "$SEARXNG_STAMP" 2>/dev/null)" != "$SEARXNG_COMMIT" ]; then
    say "SearXNG embarqué non figé : remplacement par $SEARXNG_DOCKER_TAG..."
    rm -rf "$SEARXNG_DIR"
fi
if [ ! -d "$SEARXNG_DIR" ]; then
    say "Téléchargement de SearXNG $SEARXNG_DOCKER_TAG (une seule fois)..."
    download_tarball \
        "https://codeload.github.com/searxng/searxng/tar.gz/$SEARXNG_COMMIT" \
        "$SEARXNG_DIR" \
        || die "Téléchargement de SearXNG impossible : vérifiez l'accès réseau à GitHub."
    [ -f "$SEARXNG_DIR/searx/webapp.py" ] \
        || die "Archive SearXNG incomplète dans $SEARXNG_DIR."
else
    say "SearXNG $SEARXNG_DOCKER_TAG déjà présent, archive réutilisée."
fi
printf '%s\n' "$SEARXNG_COMMIT" > "$SEARXNG_STAMP"

# SearXNG déduit sa version en appelant git à l'import ; sans dépôt git (et sans
# git installé) `import searx.webapp` échoue. Le projet prévoit pour cela un
# marqueur d'archive (searx/version.py « freeze »), écrit ici avec la version
# figée : /config et les logs annoncent « 2026.11.6+ac11e14c5 » au lieu de
# « 0.0.0-archive », ce qui rend la version déployée vérifiable à distance.
cat > "$SEARXNG_DIR/searx/version_frozen.py" <<VERSION_FROZEN
# SPDX-License-Identifier: AGPL-3.0-or-later
# pylint: disable=missing-module-docstring
# this file is generated automatically by searx/version.py

VERSION_STRING = "$SEARXNG_VERSION_DATE+$SEARXNG_COMMIT_SHORT"
VERSION_TAG = "$SEARXNG_VERSION_DATE+$SEARXNG_COMMIT_SHORT"
DOCKER_TAG = "$SEARXNG_DOCKER_TAG"
GIT_URL = "https://github.com/searxng/searxng"
GIT_BRANCH = "master"
VERSION_FROZEN

# Python du venv SearXNG : le code importe `tomllib` (Python >= 3.11), alors que
# `.python-version` du dépôt fige 3.10 pour l'application. La version est donc
# demandée explicitement, et un venv trop ancien (installation précédente) est
# recréé.
SEARXNG_PYTHON="${BRAINED_SEARXNG_PYTHON:-3.12}"
NEED_SEARXNG_VENV=1
if [ -x "$SEARXNG_VENV/bin/python" ]; then
    if "$SEARXNG_VENV/bin/python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
        NEED_SEARXNG_VENV=0
    else
        say "Venv SearXNG en Python < 3.11 : recréé."
        rm -rf "$SEARXNG_VENV"
    fi
fi
if [ "$NEED_SEARXNG_VENV" = 1 ]; then
    say "Création du venv SearXNG (Python $SEARXNG_PYTHON)..."
    uv venv --python "$SEARXNG_PYTHON" "$SEARXNG_VENV" >/dev/null \
        || die "Création du venv SearXNG impossible (Python $SEARXNG_PYTHON)."
fi
say "Dépendances SearXNG (venv séparé, ~40 paquets légers)..."
uv pip install --python "$SEARXNG_VENV/bin/python" \
    -r "$SEARXNG_DIR/requirements.txt" \
    || die "Installation des dépendances SearXNG impossible."

# Configuration locale : écoute 127.0.0.1 uniquement, port dédié, clé secrète
# régénérée à chaque installation (jamais la clé publique d'exemple). Le cache
# Valkey du settings.yml de Compose est retiré : aucun service Valkey en local
# (le limiter, seul utilisateur du cache, est désactivé) et un bloc `valkey:`
# sans `url` rend le fichier invalide.
say "Configuration SearXNG (127.0.0.1:$SEARXNG_PORT)..."
SECRET="$(openssl rand -hex 32 2>/dev/null || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
sed -e "s/^  port: .*/  port: $SEARXNG_PORT/" \
    -e '/^# Cache partagé avec SearXNG/,/^  url: valkey:/d' \
    -e 's/^  bind_address: .*/  bind_address: "127.0.0.1"/' \
    -e "s|^  secret_key: .*|  secret_key: \"$SECRET\"|" \
    "$APP_DIR/searxng/settings.yml" > "$SEARXNG_SETTINGS"

# ------------------------------------------------- 4. commande brained
say "Installation de la commande « brained » dans $BIN_DIR..."
mkdir -p "$BIN_DIR"
{
    echo '#!/bin/bash'
    echo "APP_DIR=\"$APP_DIR\""
    echo "DATA_DIR=\"$DATA_DIR\""
    echo "SEARXNG_PORT=\"$SEARXNG_PORT\""
    sed -n '/^set -u$/,$p' "$APP_DIR/scripts/run_local.sh" \
        | sed 's|^APP_DIR=.*||; s|^DATA_DIR=.*||; s|^SEARXNG_PORT=.*||'
} > "$BIN_DIR/brained"
chmod +x "$BIN_DIR/brained"

# ------------------------------------------------- paquets système utiles
if command -v apt-get >/dev/null; then
    if ! dpkg -s poppler-utils libmagic1 >/dev/null 2>&1; then
        say "Installation de poppler-utils et libmagic1 (lecture PDF)..."
        sudo apt-get install -y poppler-utils libmagic1 2>/dev/null \
            || say "Paquets système optionnels non installés (sudo ?) : lecture de certains PDF dégradée."
    fi
fi

say "Installation terminée."
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
    say "Ajoutez $BIN_DIR à votre PATH :  export PATH=\"$BIN_DIR:\$PATH\""
fi
say "Lancez : brained"
say "Clés API optionnelles (LLM + embeddings) : copiez .env.example vers .env"
