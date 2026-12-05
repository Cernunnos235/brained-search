#!/bin/bash
# Lanceur local (sans Docker) de l'application unifiée brained_search.
#
# Installe une copie adaptée de ce script dans ~/.local/bin/brained
# (voir install.sh) avec APP_DIR figé ; ce fichier sert de référence et
# peut aussi être appelé directement depuis le dépôt :
#   scripts/run_local.sh
#
# Comportement :
#   - si SEARXNG_URL est déjà défini (instance externe), il est utilisé tel
#     quel et le SearXNG embarqué n'est pas démarré ;
#   - sinon, démarre le SearXNG embarqué (installé par install.sh dans
#     ~/.local/share/brained-search) sur 127.0.0.1:8888, attend son /healthz,
#     puis exporte SEARXNG_URL pour l'application ;
#   - lance app.py (GUI + serveur MCP dans le même processus) et arrête
#     SearXNG à la sortie.

set -u

# Répertoire du dépôt : celui du script, remonté d'un cran.
# (lanceur installé : valeur figée par install.sh)
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# .env : réglages d'exécution (clés d'API, BRAINED_MCP_TOKEN, mode de service…).
# Le code les lit avec os.environ / os.getenv, donc sans cette exportation le
# .env resterait sans effet en local — et l'endpoint MCP ne démarrerait jamais,
# puisqu'il exige BRAINED_MCP_TOKEN dans l'environnement.
if [ -f "$APP_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$APP_DIR/.env"
    set +a
fi
DATA_DIR="${BRAINED_DATA_DIR:-$HOME/.local/share/brained-search}"
SEARXNG_DIR="$DATA_DIR/searxng"
SEARXNG_VENV="$DATA_DIR/searxng-venv"
SEARXNG_SETTINGS="$DATA_DIR/searxng-settings.yml"
SEARXNG_PORT="${BRAINED_SEARXNG_PORT:-8888}"

SEARXNG_PID=""

cleanup() {
    if [ -n "$SEARXNG_PID" ]; then
        kill "$SEARXNG_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

start_embedded_searxng() {
    # déjà lancé (autre instance, redémarrage) ?
    if curl -sf "http://127.0.0.1:$SEARXNG_PORT/healthz" >/dev/null 2>&1; then
        return 0
    fi
    if [ ! -f "$SEARXNG_SETTINGS" ] || [ ! -x "$SEARXNG_VENV/bin/python" ]; then
        echo "SearXNG embarqué non installé (lancez ./install.sh) ;" \
             "recherche web désactivée, le RAG continue de fonctionner."
        return 1
    fi
    echo "Démarrage de SearXNG embarqué (127.0.0.1:$SEARXNG_PORT)..."
    (
        cd "$SEARXNG_DIR" || exit 1
        SEARXNG_SETTINGS_PATH="$SEARXNG_SETTINGS" \
            "$SEARXNG_VENV/bin/python" -m searx.webapp >>"$DATA_DIR/searxng.log" 2>&1
    ) &
    SEARXNG_PID=$!
    # attend /healthz (30 s max)
    for _ in $(seq 1 30); do
        if curl -sf "http://127.0.0.1:$SEARXNG_PORT/healthz" >/dev/null 2>&1; then
            return 0
        fi
        if ! kill -0 "$SEARXNG_PID" 2>/dev/null; then
            echo "SearXNG s'est arrêté prématurément ; voir $DATA_DIR/searxng.log"
            SEARXNG_PID=""
            return 1
        fi
        sleep 1
    done
    echo "SearXNG ne répond pas sur /healthz après 30 s ; voir $DATA_DIR/searxng.log"
    SEARXNG_PID=""
    return 1
}

if [ -z "${SEARXNG_URL:-}" ]; then
    if start_embedded_searxng; then
        export SEARXNG_URL="http://127.0.0.1:$SEARXNG_PORT"
    fi
else
    echo "SEARXNG_URL défini ($SEARXNG_URL) : SearXNG embarqué non démarré."
fi

cd "$APP_DIR" || exit 1
uv run --no-sync python app.py
exit $?
