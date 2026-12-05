#!/usr/bin/env bash
# Premier lancement de la pile Kotaemon + recherche unifiée (brained_search).
# - génère la clé secrète de SearXNG si absente
# - génère BRAINED_MCP_TOKEN si absent (auth du serveur MCP en HTTP)
# - vérifie la connectivité entre les services
set -euo pipefail
cd "$(dirname "$0")/.."

# Port de la GUI : KOTAEMON_PORT du .env, sinon 7861 (le 7860 est laissé à
# l'image Kotaemon d'origine, pour pouvoir faire tourner les deux).
KOTAEMON_PORT=$(sed -n 's/^KOTAEMON_PORT=\([0-9]*\).*/\1/p' .env 2>/dev/null | tail -n 1)
KOTAEMON_PORT=${KOTAEMON_PORT:-7861}
GUI_URL="http://localhost:${KOTAEMON_PORT}"

echo "== Initialisation de la pile brained_search =="

# 1. clé secrète SearXNG
if grep -q "CHANGE_ME_INIT_STACK" searxng/settings.yml; then
  SECRET=$(python3 -c "import secrets; print(secrets.token_hex(32))")
  sed -i "s/CHANGE_ME_INIT_STACK/$SECRET/" searxng/settings.yml
  echo "Clé secrète SearXNG générée."
fi
# Échec dur si la clé par défaut est encore là (la pile ne doit pas démarrer
# avec une clé publique/connue — le healthcheck compose échouerait aussi).
if grep -q "CHANGE_ME_INIT_STACK" searxng/settings.yml; then
  echo "ERREUR : la clé secrète SearXNG est encore la valeur par défaut" >&2
  echo "(CHANGE_ME_INIT_STACK). Remplacez-la dans searxng/settings.yml." >&2
  exit 1
fi

# 2. token MCP + .env
if [ ! -f .env ]; then
  MCP_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
  cat > .env <<EOF
BRAINED_MCP_TOKEN=$MCP_TOKEN
# port de la GUI (hôte et conteneur). 7861 par défaut : le 7860 reste libre
# pour l'image Kotaemon d'origine.
KOTAEMON_PORT=$KOTAEMON_PORT
# JINA_API_KEY=...
# BRAINED_LLM2_NAME=...          (petit modèle économique pour la présélection)
# BRAINED_CACHE_URL=redis://valkey:6379/1
# DEEPSEEK_API_KEY=sk-...         (LLM DeepSeek : deepseek-chat / deepseek-reasoner)
# DEEPSEEK_CHAT_MODEL=deepseek-chat
# OPENROUTER_API_KEY=...          (repli LLM1/LLM2 en modèles gratuits OpenRouter)
# OPENROUTER_CHAT_MODEL=particle-ai/particle-1:free
# LLMGATEWAY_API_KEY=...          (LLM Gateway : deepseek-v4.1-flash par défaut)
# OLLAMA_API_KEY=...              (Ollama Cloud : gpt-oss:20b par défaut)
# modèle de LLM pour le serveur MCP lancé hors app (python -m
# brained_search.mcp_server) : endpoint OpenAI-compatible pour LLM1/LLM2
# BRAINED_LLM1_BASE_URL=https://api.openai.com/v1
# BRAINED_LLM1_API_KEY=...
# BRAINED_LLM1_MODEL=gpt-4o-mini
# BRAINED_LLM2_BASE_URL=...
# BRAINED_LLM2_API_KEY=...
# BRAINED_LLM2_MODEL=...
EOF
  echo "Fichier .env créé avec BRAINED_MCP_TOKEN généré (à garder secret)."
else
  echo ".env existe déjà."
fi

# 3. vérifications (si la pile tourne)
# SearXNG n'est pas publié sur l'hôte (expose interne) : le test doit
# s'exécuter DANS le conteneur, pas depuis l'hôte.
if command -v docker >/dev/null 2>&1 && [ -n "$(docker compose ps -q searxng 2>/dev/null)" ]; then
  echo "-- Attente de SearXNG..."
  SEARXNG_OK=0
  for i in $(seq 1 30); do
    if docker compose exec -T searxng wget -qO /dev/null "http://localhost:8080/search?q=test&format=json" 2>/dev/null; then
      echo "SearXNG OK (JSON actif)."
      SEARXNG_OK=1
      break
    fi
    sleep 2
  done
  if [ "$SEARXNG_OK" -ne 1 ]; then
    echo "ATTENTION : SearXNG ne répond pas au format JSON (vérifiez search.formats dans searxng/settings.yml)."
  fi
  if curl -sf "$GUI_URL" >/dev/null 2>&1; then
    echo "Kotaemon GUI OK sur $GUI_URL"
  fi
else
  echo "Pile non lancée : les vérifications réseau seront faites au premier 'docker compose up'."
fi

# 4. validation de la configuration compose avant lancement (si docker dispo)
if command -v docker >/dev/null 2>&1; then
  if docker compose config --quiet 2>/dev/null; then
    echo "docker-compose.yml valide."
  else
    echo "ERREUR : docker-compose.yml invalide (docker compose config)." >&2
    docker compose config 2>&1 | head -20 >&2 || true
    exit 1
  fi
  if [ -f .env ] && ! grep -q "^BRAINED_MCP_TOKEN=" .env; then
    echo "ATTENTION : BRAINED_MCP_TOKEN absent de .env — l'endpoint MCP de" >&2
    echo "kotaemon ne démarrera pas (la GUI reste disponible)." >&2
  fi
fi

echo "== Lancement : docker compose up --build =="
echo "   GUI : $GUI_URL (onglet 'Recherche unifiée')"
echo "   MCP : port interne 8765 de 'kotaemon' (streamable-http, bearer token"
echo "         dans .env) — non publié sur l'hôte par défaut."
