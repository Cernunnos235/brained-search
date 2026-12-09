"""Catalogue des fournisseurs d'inférence (chat) et surcharges locales.

Une seule description des fournisseurs que l'application sait interroger :
libellé, base URL par défaut, **nom** de la variable d'environnement qui porte
la clé, modèles connus. Trois consommateurs, aucun doublon : la page Réglages
(section « Fournisseurs »), les replis du serveur MCP autonome
(:mod:`.mcp_server`) et, à terme, le montage des clients ktem.

Trois couches, dans cet ordre de précédence
-------------------------------------------
1. le catalogue ci-dessous — défaut du code ;
2. ``providers.json``, sous le dossier de données de l'application : surcharges
   de l'utilisateur (URL de base, complément de modèles, fournisseurs ajoutés) ;
3. l'environnement — surcharge de déploiement : ``<ID>_API_BASE`` remplace
   l'URL, la variable ``api_key_env`` ne remplace pas la clé mais donne son
   **état** (« configuré » / « pas de clé »).

La fusion est **profonde par fournisseur** : une clé absente du fichier garde
la valeur du catalogue, une valeur ``null`` aussi (elle vaut « pas de
surcharge ») ; une liste ``models`` complète le catalogue modèle par modèle au
lieu de l'écraser.

Aucune clé d'API n'entre ni ne sort d'ici
-----------------------------------------
Une clé se lit **uniquement** dans l'environnement du processus, par le nom de
sa variable. Aucun fichier de réglages n'en contient : :func:`save_overrides`
retire les champs qui ressemblent à un secret (:data:`SECRET_KEYS`), et
:func:`load_providers` ne renvoie **pas** de clé — seulement ``configured``.
:func:`test_connection` ne journalise que le fournisseur et le code HTTP.

Ce module ne lève jamais à la lecture : un ``providers.json`` absent, illisible
ou de mauvaise forme est signalé dans les logs et le catalogue s'applique seul,
pour qu'une installation neuve démarre sans aucune clé.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import httpx

logger = logging.getLogger(__name__)

#: Dossier de données par défaut quand ``KH_APP_DATA_DIR`` n'est pas posée
#: (le défaut de ``flowsettings``, à côté du fichier de réglages).
DEFAULT_APP_DATA_DIR = "ktem_app_data"

#: Fichier des surcharges, sous le dossier de données de l'application.
PROVIDERS_FILE_NAME = "providers.json"

#: Chemin **du fichier** (surcharge de déploiement), sur le modèle de
#: ``BRAINED_PIPELINE_PLUGINS_CONFIG``.
PROVIDERS_CONFIG_ENV = "BRAINED_PROVIDERS_CONFIG"

#: Délai d'un « test de connexion » lancé depuis l'interface (secondes).
CONNECTION_TEST_TIMEOUT_S = 10.0

#: Champs qui porteraient un secret : retirés à l'écriture **et** à la lecture,
#: pour qu'un fichier édité à la main ne fasse jamais remonter une clé.
SECRET_KEYS = frozenset(
    {"api_key", "apikey", "key", "token", "secret", "password", "bearer"}
)

#: Fournisseurs acceptés en repli de LLM (``BRAINED_LLM1_FALLBACKS``, menu des
#: replis de l'interface) : ceux que l'application construisait déjà, tous
#: OpenAI-compatibles. La liste reste **fermée** — un repli qui se mettrait à
#: partir vers un fournisseur jamais utilisé jusqu'ici changerait la facture
#: d'un déploiement existant ; l'ouvrir est un choix explicite.
FALLBACK_PROVIDERS = ("openrouter", "llmgateway", "ollama", "openai")

#: Identifiant de fournisseur : il finit dans un nom de variable
#: d'environnement (``<ID>_API_BASE``), donc minuscules, chiffres, ``-``, ``_``.
_PROVIDER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

#: Nom de variable d'environnement d'une clé (``OPENROUTER_API_KEY``).
_ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _model(
    model_id: str,
    context_window: Optional[int] = None,
    vision: Optional[bool] = None,
) -> dict[str, Any]:
    """Une ligne de la liste ``models`` d'un fournisseur.

    ``context_window`` et ``vision`` restent ``None`` quand la valeur n'est pas
    connue : l'écran affiche « — » plutôt qu'un chiffre inventé, et
    ``providers.json`` peut les compléter sans redémarrage du code.
    """
    return {"id": model_id, "context_window": context_window, "vision": vision}


#: Catalogue : les fournisseurs connus du code. Les URL de base et les modèles
#: sont ceux de ``flowsettings.py`` (ses ``config("…_API_BASE", default=…)`` et
#: ses ``*_CHAT_MODEL``) : les deux décrivent les mêmes endpoints, et la variable
#: d'environnement reste autoritaire.
PROVIDERS: dict[str, dict[str, Any]] = {
    "openai": {
        "label": "OpenAI",
        "api": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "default_chat_model_env": None,
        "models": [_model("gpt-luna")],
    },
    "anthropic": {
        "label": "Anthropic",
        "api": "anthropic",
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "default_chat_model_env": None,
        "models": [
            _model("claude-sonnet-5.5"),
            _model("claude-haiku-5.5"),
        ],
    },
    "google": {
        "label": "Google",
        "api": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GOOGLE_API_KEY",
        "default_chat_model_env": None,
        "models": [
            _model("gemini-3.8-flash"),
            _model("gemini-3.5-flash-lite"),
            _model("gemini-4-neon"),
        ],
    },
    "mistral": {
        "label": "Mistral",
        "api": "openai",
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "default_chat_model_env": None,
        "models": [
            _model("mistral-small-latest"),
            _model("deepseek-v4-1-flash-1017"),
            _model("zai-glm-5-4"),
        ],
    },
    "deepseek": {
        "label": "DeepSeek",
        "api": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
        "default_chat_model_env": None,
        "models": [
            _model("deepseek-chat"),
            _model("deepseek-reasoner"),
        ],
    },
    "zai": {
        "label": "Z.AI",
        "api": "openai",
        "base_url": "https://api.z.ai/api/paas/v4",
        "api_key_env": "ZAI_API_KEY",
        "default_chat_model_env": None,
        "models": [_model("glm-5.4")],
    },
    "moonshot": {
        "label": "Moonshot AI",
        "api": "openai",
        "base_url": "https://api.moonshot.ai/v1",
        "api_key_env": "MOONSHOT_API_KEY",
        "default_chat_model_env": None,
        "models": [_model("kimi-k3.1-pro")],
    },
    "llmgateway": {
        "label": "LLMGateway",
        "api": "openai",
        "base_url": "https://api.llmgateway.io/v1",
        "api_key_env": "LLMGATEWAY_API_KEY",
        "default_chat_model_env": None,
        "models": [
            _model("deepseek-v4.1-flash"),
            _model("kimi-k3.1-pro"),
            _model("glm-5.3-flash"),
        ],
    },
    "ollama": {
        "label": "Ollama",
        "api": "openai",
        "base_url": "https://ollama.com/v1",
        "api_key_env": "OLLAMA_API_KEY",
        "default_chat_model_env": None,
        "models": [
            _model("gpt-oss:20b"),
            _model("glm-5.3-flash"),
            _model("deepseek-v4.1-flash:cloud"),
            _model("ergo:cloud"),
            _model("glm-5.4:cloud"),
            _model("mimo-v2.6-flash:cloud"),
        ],
    },
    "openrouter": {
        "label": "OpenRouter",
        "api": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_chat_model_env": None,
        "models": [
            _model("baidu/ernie-5.5-flash-preview:free"),
            _model("liquid/lfm-3-1.7b:free"),
            _model("nvidia/nemotron-3.5-super-vl:free"),
            _model("nvidia/nemotron-3.5-lightning:free"),
            _model("meta/muse-ember-1.1:free"),
        ],
    },
}


# ---------------------------------------------------------------------------
# Chemins et fichier de surcharges
# ---------------------------------------------------------------------------


def app_data_dir() -> Path:
    """Dossier de données de l'application : ``KH_APP_DATA_DIR``, sinon
    ``<répertoire courant>/ktem_app_data`` (le défaut de ``flowsettings``)."""
    raw = str(os.environ.get("KH_APP_DATA_DIR") or DEFAULT_APP_DATA_DIR).strip()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = path.cwd() / path
    return path


def providers_path(app_data: Optional[str | Path] = None) -> Path:
    """Chemin du fichier de surcharges (``providers.json`` par défaut)."""
    override = os.environ.get(PROVIDERS_CONFIG_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    base = Path(app_data) if app_data else app_data_dir()
    return base / PROVIDERS_FILE_NAME


def _clean_entry(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Surcharge utilisable : sans secret, sans ``None``, clés normalisées."""
    entry: dict[str, Any] = {}
    for key, value in raw.items():
        name = str(key).strip()
        if not name or name.lower().replace("-", "_") in SECRET_KEYS:
            continue
        if value is None:
            continue
        entry[name] = value
    return entry


def _as_model(item: Any) -> Optional[dict[str, Any]]:
    """Un modèle de ``providers.json`` : chaîne ou objet -> objet normalisé."""
    if isinstance(item, str):
        return _model(item.strip()) if item.strip() else None
    if not isinstance(item, Mapping):
        return None
    model_id = str(item.get("id") or item.get("model") or "").strip()
    if not model_id:
        return None
    context = item.get("context_window")
    try:
        context = int(context) if context not in (None, "") else None
    except (TypeError, ValueError):
        context = None
    vision = item.get("vision")
    vision = bool(vision) if isinstance(vision, (bool, int)) else None
    return _model(model_id, context, vision)


def _models_list(value: Any) -> list[dict[str, Any]]:
    """Liste de modèles tolérante : toute entrée invalide est ignorée."""
    if isinstance(value, str):
        items: Iterable[Any] = value.split(",")
    elif isinstance(value, Iterable):
        items = value
    else:
        return []
    models = [model for model in (_as_model(item) for item in items) if model]
    return models


def _merge_models(base: Any, override: Any) -> list[dict[str, Any]]:
    """Fusion modèle par modèle : ``override`` complète ``base``, ne l'écrase pas.

    Un identifiant déjà présent garde ses valeurs connues et prend celles que
    la surcharge précise (une fenêtre de contexte inconnue n'efface pas celle
    du catalogue) ; un identifiant nouveau est ajouté.
    """
    merged = _models_list(base)
    index = {model["id"]: model for model in merged}
    for model in _models_list(override):
        known = index.get(model["id"])
        if known is None:
            merged.append(model)
            index[model["id"]] = model
            continue
        for field in ("context_window", "vision"):
            if model[field] is not None:
                known[field] = model[field]
    return merged


def load_overrides(path: Optional[str | Path] = None) -> dict[str, dict[str, Any]]:
    """Lit ``providers.json`` ; ne lève jamais.

    Le fichier accepte ``{"providers": {...}}`` ou directement la table des
    fournisseurs. Un fichier absent rend ``{}`` sans bruit (installation
    neuve) ; un JSON invalide, une forme inattendue ou une entrée qui n'est
    pas un objet sont signalés dans les logs puis ignorés.
    """
    file_path = Path(path) if path is not None else providers_path()
    try:
        raw = file_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        logger.warning(
            "surcharges de fournisseurs illisibles (%s) : %s", file_path, exc
        )
        return {}
    try:
        data = json.loads(raw)
    except ValueError as exc:
        logger.warning(
            "providers.json invalide (%s), catalogue par défaut : %s", file_path, exc
        )
        return {}
    if not isinstance(data, Mapping):
        logger.warning("providers.json : objet JSON attendu, catalogue par défaut")
        return {}
    providers = data.get("providers", data)
    if not isinstance(providers, Mapping):
        logger.warning(
            "providers.json : « providers » doit être un objet, catalogue par défaut"
        )
        return {}
    overrides: dict[str, dict[str, Any]] = {}
    for provider_id, entry in providers.items():
        if not isinstance(entry, Mapping):
            logger.warning(
                "providers.json : entrée « %s » ignorée (objet attendu)", provider_id
            )
            continue
        cleaned = _clean_entry(entry)
        if cleaned:
            overrides[str(provider_id)] = cleaned
    return overrides


def save_overrides(
    overrides: Mapping[str, Mapping[str, Any]], path: Optional[str | Path] = None
) -> Path:
    """Écrit les surcharges **sans aucun secret**, de façon atomique.

    Fichier temporaire dans le même dossier puis ``os.replace`` : un lecteur ne
    voit jamais un JSON partiel. Les champs de :data:`SECRET_KEYS` sont retirés,
    si bien qu'un appel erroné ne peut pas persister une clé d'API.
    """
    file_path = Path(path) if path is not None else providers_path()
    payload: dict[str, Any] = {"providers": {}}
    for provider_id, entry in overrides.items():
        cleaned = _clean_entry(entry)
        if cleaned:
            payload["providers"][str(provider_id)] = cleaned
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    handle_fd, temporary = tempfile.mkstemp(
        dir=str(file_path.parent), prefix=".providers-", suffix=".json"
    )
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, file_path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return file_path


# ---------------------------------------------------------------------------
# Fusion catalogue <- surcharges <- environnement
# ---------------------------------------------------------------------------


def _merge_entry(entry: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    """Fusion profonde d'une entrée : ``override`` gagne, ``None`` n'écrase rien."""
    merged = dict(entry)
    for key, value in override.items():
        if value is None:
            continue
        if key == "models":
            merged["models"] = _merge_models(entry.get("models") or [], value)
        else:
            merged[key] = value
    return merged


def _resolve_entry(
    provider_id: str,
    entry: Mapping[str, Any],
    environ: Mapping[str, str],
    *,
    base_url_from_user: bool = False,
) -> dict[str, Any]:
    """Applique la couche environnement et calcule l'état de la clé."""
    resolved = dict(entry)
    resolved["models"] = _models_list(entry.get("models") or [])
    base_env = f"{provider_id.upper()}_API_BASE"
    source = "user" if base_url_from_user else "catalog"
    env_base = str(environ.get(base_env) or "").strip()
    if env_base:
        resolved["base_url"] = env_base
        source = "env"
    api_key_env = str(entry.get("api_key_env") or "").strip()
    resolved["base_url"] = str(resolved.get("base_url") or "").strip()
    resolved["api_key_env"] = api_key_env
    resolved["base_url_env"] = base_env
    resolved["base_url_source"] = source
    resolved["configured"] = bool(api_key_env and environ.get(api_key_env))
    return resolved


def load_providers(
    *,
    overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
    environ: Optional[Mapping[str, str]] = None,
    path: Optional[str | Path] = None,
) -> dict[str, dict[str, Any]]:
    """Catalogue complet résolu : ``{identifiant: entrée}``, sans aucune clé.

    Chaque entrée porte ``label``, ``api``, ``base_url``, ``api_key_env``,
    ``models``, ``configured``, ``base_url_env`` et ``base_url_source``
    (``catalog`` / ``user`` / ``env``). ``overrides`` et ``environ`` remplacent
    le disque et l'environnement du processus — c'est ce que les tests
    utilisent.
    """
    env = os.environ if environ is None else environ
    user = load_overrides(path) if overrides is None else dict(overrides)
    provider_ids = list(PROVIDERS)
    provider_ids += [pid for pid in user if pid not in PROVIDERS]
    resolved: dict[str, dict[str, Any]] = {}
    for provider_id in provider_ids:
        entry = PROVIDERS.get(provider_id) or {
            "label": provider_id,
            "api": "openai",
            "base_url": "",
            "api_key_env": "",
            "default_chat_model_env": None,
            "models": [],
        }
        merged = _merge_entry(entry, user.get(provider_id) or {})
        resolved[provider_id] = _resolve_entry(
            provider_id,
            merged,
            env,
            base_url_from_user=bool((user.get(provider_id) or {}).get("base_url")),
        )
    return resolved


def provider_api_key(provider: str, environ: Optional[Mapping[str, str]] = None) -> str:
    """Clé d'un fournisseur, lue dans l'environnement seulement (jamais un fichier)."""
    env = os.environ if environ is None else environ
    entry = load_providers(environ=env).get((provider or "").strip().lower())
    if entry is None:
        return ""
    key_var = str(entry.get("api_key_env") or "")
    return str(env.get(key_var) or "") if key_var else ""


def resolve_provider_config(
    provider: str, environ: Optional[Mapping[str, str]] = None
) -> Optional[dict[str, Any]]:
    """Entrée résolue d'un fournisseur, **avec** sa clé lue dans l'environnement.

    Sert aux appelants qui construisent un client (replis du serveur MCP) ; pour
    un affichage, préférer :func:`load_providers`, qui ne transporte aucune clé.
    """
    env = os.environ if environ is None else environ
    provider_id = (provider or "").strip().lower()
    entry = load_providers(environ=env).get(provider_id)
    if entry is None:
        return None
    entry = dict(entry)
    key_var = str(entry.get("api_key_env") or "")
    entry["api_key"] = str(env.get(key_var) or "") if key_var else ""
    return entry


def is_configured(provider: str, environ: Optional[Mapping[str, str]] = None) -> bool:
    """Vrai si la variable de clé du fournisseur est présente et non vide."""
    env = os.environ if environ is None else environ
    entry = load_providers(environ=env).get((provider or "").strip().lower())
    return bool(entry and entry.get("configured"))


def parse_model_ref(
    ref: str, providers: Optional[Iterable[str]] = None
) -> tuple[Optional[str], str]:
    """Découpe « fournisseur/modèle » sur le **premier** ``/``.

    ``openrouter/anthropic/claude-x`` donne ``("openrouter", "anthropic/claude-x")``.
    Le préfixe n'est retenu que s'il désigne un fournisseur connu (catalogue,
    ou ``providers`` fourni) : sinon le retour est ``(None, ref)`` et l'appelant
    traite la chaîne comme un simple nom de modèle, au lieu d'échouer.
    """
    text = str(ref or "").strip()
    provider, separator, model = text.partition("/")
    if not separator:
        return None, text
    known = PROVIDERS if providers is None else providers
    candidate = provider.strip().lower()
    if candidate not in known:
        return None, text
    return candidate, model


# ---------------------------------------------------------------------------
# Écriture des surcharges (interface)
# ---------------------------------------------------------------------------


def _check_provider_id(provider_id: str) -> str:
    """Identifiant de fournisseur normalisé, ou ``ValueError``."""
    candidate = str(provider_id or "").strip().lower()
    if not _PROVIDER_ID_RE.match(candidate):
        raise ValueError(
            "identifiant invalide : minuscules, chiffres, « - » et « _ » "
            "(il devient le préfixe d'un nom de variable d'environnement)"
        )
    return candidate


def _check_env_name(name: str) -> str:
    """Nom de variable d'environnement d'une clé, ou ``ValueError``."""
    candidate = str(name or "").strip()
    if not _ENV_NAME_RE.match(candidate):
        raise ValueError(
            "nom de variable invalide : majuscules, chiffres et « _ » "
            "(exemple : MY_PROXY_API_KEY)"
        )
    return candidate


def update_provider(
    provider_id: str,
    updates: Mapping[str, Any],
    path: Optional[str | Path] = None,
) -> dict[str, dict[str, Any]]:
    """Enregistre des surcharges pour un fournisseur (jamais de secret)."""
    target = _check_provider_id(provider_id)
    if "api_key_env" in updates and updates["api_key_env"]:
        updates = dict(updates)
        updates["api_key_env"] = _check_env_name(str(updates["api_key_env"]))
    overrides = load_overrides(path)
    entry = dict(overrides.get(target) or {})
    for key, value in _clean_entry(updates).items():
        if key == "models":
            value = _models_list(value)
        entry[key] = value
    if entry:
        overrides[target] = entry
    save_overrides(overrides, path)
    return overrides


def reset_provider(
    provider_id: str, path: Optional[str | Path] = None
) -> dict[str, dict[str, Any]]:
    """Retire toutes les surcharges d'un fournisseur : retour au catalogue."""
    target = _check_provider_id(provider_id)
    overrides = load_overrides(path)
    overrides.pop(target, None)
    save_overrides(overrides, path)
    return overrides


def add_provider(
    provider_id: str,
    *,
    label: str,
    base_url: str,
    api_key_env: str,
    models: Any = (),
    path: Optional[str | Path] = None,
) -> dict[str, dict[str, Any]]:
    """Ajoute un fournisseur compatible OpenAI, persisté sans clé.

    Le fichier ne garde que le **nom** de la variable qui porte la clé
    (``api_key_env``) : la valeur reste dans l'environnement du déploiement.
    """
    target = _check_provider_id(provider_id)
    if target in PROVIDERS:
        raise ValueError(f"« {target} » est déjà un fournisseur du catalogue")
    address = str(base_url or "").strip()
    if not address.startswith(("http://", "https://")):
        raise ValueError("URL de base attendue : http(s)://hôte/chemin")
    return update_provider(
        target,
        {
            "label": str(label or "").strip() or target,
            "api": "openai",
            "base_url": address,
            "api_key_env": _check_env_name(api_key_env),
            "models": _models_list(models),
        },
        path,
    )


# ---------------------------------------------------------------------------
# Test de connexion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConnectionTest:
    """Résultat d'un « test de connexion » — ne contient aucun secret."""

    ok: bool
    retryable: bool
    message: str
    status: Optional[int] = None
    models: Optional[int] = None


def _auth_headers(entry: Mapping[str, Any], api_key: str) -> dict[str, str]:
    """En-tête d'authentification du fournisseur (jamais journalisé)."""
    if str(entry.get("api") or "openai") == "anthropic":
        return {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    return {"Authorization": f"Bearer {api_key}"}


def _count_models(response: httpx.Response) -> Optional[int]:
    """Nombre de modèles annoncés par ``GET /models``, si la réponse en donne."""
    try:
        payload = response.json()
    except ValueError:
        return None
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if isinstance(data, list):
        return len(data)
    return None


def test_connection(
    provider: str,
    *,
    timeout_s: float = CONNECTION_TEST_TIMEOUT_S,
    environ: Optional[Mapping[str, str]] = None,
) -> ConnectionTest:
    """Interroge ``GET {base_url}/models`` avec la clé de l'environnement.

    La redirection est **refusée** (``follow_redirects=False``) pour que
    l'en-tête d'authentification ne parte jamais vers un autre hôte. Le message
    rendu classe l'erreur pour l'utilisateur : clé refusée (401/403, non
    réessayable), quota ou serveur (429/5xx, délai dépassé : réessayable). Ni
    la clé ni les en-têtes n'y apparaissent, et le journal ne retient que le
    fournisseur et le code HTTP.
    """
    env = os.environ if environ is None else environ
    provider_id = (provider or "").strip().lower()
    entry = load_providers(environ=env).get(provider_id)
    if entry is None:
        return ConnectionTest(
            False, False, f"fournisseur inconnu : {provider_id or '—'}"
        )
    key_var = str(entry.get("api_key_env") or "")
    api_key = str(env.get(key_var) or "") if key_var else ""
    if not api_key:
        missing = key_var or "aucune variable de clé déclarée"
        return ConnectionTest(False, False, f"pas de clé : {missing} absente")
    base_url = str(entry.get("base_url") or "").rstrip("/")
    if not base_url:
        return ConnectionTest(False, False, "URL de base vide")
    url = f"{base_url}/models"
    try:
        with httpx.Client(timeout=timeout_s, follow_redirects=False) as client:
            response = client.get(url, headers=_auth_headers(entry, api_key))
    except httpx.TimeoutException:
        logger.info("test de connexion %s : délai dépassé", provider_id)
        return ConnectionTest(
            False, True, f"délai dépassé après {timeout_s:g} s : réessayable"
        )
    except httpx.HTTPError as exc:
        logger.info("test de connexion %s : %s", provider_id, type(exc).__name__)
        return ConnectionTest(
            False, True, f"hôte injoignable ({type(exc).__name__}) : réessayable"
        )
    status = response.status_code
    count = _count_models(response)
    logger.info("test de connexion %s : HTTP %s", provider_id, status)
    if status == 200:
        announce = f", {count} modèle(s) annoncé(s)" if count is not None else ""
        return ConnectionTest(True, False, f"HTTP 200{announce}", status, count)
    if status in (401, 403):
        return ConnectionTest(
            False, False, f"clé refusée (HTTP {status}) : vérifier {key_var}", status
        )
    if status == 429:
        return ConnectionTest(
            False, True, "quota ou limite atteinte (HTTP 429) : réessayable", status
        )
    if status >= 500:
        return ConnectionTest(
            False, True, f"erreur du fournisseur (HTTP {status}) : réessayable", status
        )
    return ConnectionTest(False, False, f"réponse inattendue (HTTP {status})", status)
