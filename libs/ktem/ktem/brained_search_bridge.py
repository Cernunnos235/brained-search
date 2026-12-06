"""Bridge ktem -> brained_search.

Construit un :class:`UnifiedSearchOrchestrator` branché sur les vrais
composants de l'app Kotaemon :
- sum_LLM = synthèse (défaut particle-ai/particle-1:free, replis OpenRouter
  flowsettings.KH_LLM1_OPENROUTER_CHAIN) ; sel_LLM = petit modèle économique
  (défaut liquid/lfm-3-1.7b:free, replis KH_LLM2_OPENROUTER_CHAIN) ;
  BRAINED_LLM1_NAME / BRAINED_LLM2_NAME pour surcharger ;
- RAG = index fichiers de ktem, avec **droits utilisateur appliqués dans le
  retriever** (source privée filtrée par propriétaire) — jamais dans la
  couche MCP ;
- reranker commun = reranker par défaut de ktem ;
- SearXNG via SEARXNG_URL, Jina Reader via JINA_API_KEY ;
- compteur des API facturées (SERP Bright Data) : ce pont en injecte le chemin
  SQLite, qui vit dans ``ktem_app_data/`` — brained_search ne connaît pas ktem.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from brained_search import BrainedSearchConfig, UnifiedSearchOrchestrator
from brained_search.cascade import DEFAULT_LLM_ATTEMPT_TIMEOUT_S, LLMCascade
from brained_search.config import _env_float, _env_str, resolve_profile
from brained_search.fusion import rrf
from brained_search.providers.searxng import SearXNGProvider
from brained_search.provider_labels import strip_provider_prefix
from brained_search.rag import RAGHit
from theflow.settings import settings as flowsettings

logger = logging.getLogger(__name__)

# Réglages attendus par ktem.index.file.pipelines.DocumentRetrievalPipeline.
# get_retriever_pipelines ne transmet que les clés préfixées
# ``index.options.{index_id}.`` : sans ces valeurs, get_pipeline lève un
# KeyError et la branche RAG reste vide.
RETRIEVAL_SETTINGS_DEFAULTS = {
    "num_retrieval": 10,
    "retrieval_mode": "hybrid",
    "prioritize_table": False,
    "mmr": False,
    "use_reranking": True,
    "use_llm_reranking": False,
    "reranking_llm": "",
}


def build_retrieval_settings(
    index_id,
    pipeline_cls=None,
    *,
    top_k: Optional[int] = None,
    mode: Optional[str] = None,
) -> dict:
    """Réglages de retrieval préfixés pour ``get_retriever_pipelines``.

    Part des valeurs par défaut déclarées par le pipeline lui-même
    (``get_user_settings``), puis applique ``top_k`` et ``mode`` demandés.
    """
    values = dict(RETRIEVAL_SETTINGS_DEFAULTS)
    if pipeline_cls is not None:
        try:
            declared = pipeline_cls.get_user_settings()
            for key, item in declared.items():
                if isinstance(item, dict) and "value" in item:
                    values[key] = item["value"]
        except Exception as e:  # pipeline sans get_user_settings exploitable
            logger.debug("get_user_settings indisponible (%s), valeurs par défaut", e)
    if top_k:
        values["num_retrieval"] = int(top_k)
    if mode in ("hybrid", "vector", "text"):
        values["retrieval_mode"] = mode
    prefix = f"index.options.{index_id}."
    return {f"{prefix}{k}": v for k, v in values.items()}


# Repli ultime via OpenRouter quand ni le nom demandé ni le LLM par défaut du
# pool ktem n'est disponible : chaîne de modèles essayés dans l'ordre. sum_LLM et
# sel_LLM ont chacun leur défaut et leurs deux replis
# (flowsettings.KH_LLM1_OPENROUTER_CHAIN / KH_LLM2_OPENROUTER_CHAIN).
FALLBACK_MODELS = {
    "llm1": list(getattr(flowsettings, "KH_LLM1_OPENROUTER_CHAIN", [])),
    "llm2": list(getattr(flowsettings, "KH_LLM2_OPENROUTER_CHAIN", [])),
}

# Fournisseurs proposés pour les replis dans la GUI : tous exposent un endpoint
# OpenAI-compatible, seuls l'URL de base et la clé API changent.
FALLBACK_PROVIDERS = ("openrouter", "llmgateway", "ollama", "openai")


def _cascade(chain: list[tuple[str, object]]):
    """Cascade des modèles de ``chain``, essayés dans l'ordre, ou None.

    Chaque tentative est plafonnée par ``BRAINED_LLM_ATTEMPT_TIMEOUT_S`` (15 s) :
    un modèle lent ne consomme pas la part des suivants. L'enveloppe de l'appel,
    elle, s'allonge d'un pas par repli disponible — c'est l'orchestrateur qui la
    calcule (``_llm_budget``), la cascade lui annonçant son nombre de tentatives.
    """
    if not chain:
        return None

    def _step(llm):
        def _call(prompt: str) -> str:
            return llm(prompt).text

        return _call

    return LLMCascade([(label, _step(llm)) for label, llm in chain])


def _provider_client(provider: str, model: str):
    """Client OpenAI-compatible pour un repli (fournisseur, modèle), ou None.

    ``openrouter``, ``llmgateway``, ``ollama`` et ``openai`` sont tous
    OpenAI-compatibles : seuls l'URL de base et la clé changent. Ollama passe
    par Ollama Cloud dès qu'une clé est fournie, sinon par l'Ollama local.
    """
    provider = (provider or "").strip().lower()
    model = (model or "").strip()
    if not model:
        return None
    if provider == "openrouter":
        base_url = os.getenv("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1")
        api_key = os.getenv("OPENROUTER_API_KEY", "")
    elif provider == "llmgateway":
        base_url = os.getenv("LLMGATEWAY_API_BASE", "https://api.llmgateway.io/v1")
        api_key = os.getenv("LLMGATEWAY_API_KEY", "")
    elif provider == "ollama":
        api_key = os.getenv("OLLAMA_API_KEY", "")
        if api_key:
            base_url = os.getenv("OLLAMA_API_BASE", "https://ollama.com/v1")
        else:
            base_url = os.getenv("KH_OLLAMA_URL", "http://localhost:11434/v1")
            api_key = "ollama"
    elif provider == "openai":
        base_url = os.getenv("OPENAI_API_BASE", "") or "https://api.openai.com/v1"
        api_key = os.getenv("OPENAI_API_KEY", "")
    else:
        logger.warning("fournisseur de repli inconnu : %s", provider)
        return None
    if not api_key:
        logger.warning("repli %s/%s ignoré : clé API absente", provider, model)
        return None
    try:
        from kotaemon.llms import ChatOpenAI

        # le délai client suit le plafond d'une tentative : le socket coupe en
        # même temps que la cascade, donc aucun thread ne survit à un repli
        return ChatOpenAI(
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout=_env_float("LLM_ATTEMPT_TIMEOUT_S", DEFAULT_LLM_ATTEMPT_TIMEOUT_S),
        )
    except Exception as e:
        logger.warning("repli %s/%s indisponible (%s)", provider, model, e)
        return None


def _openrouter_fallback(role: str):
    """Callable sur les modèles OpenRouter par défaut du rôle (dernier recours)."""
    return _cascade(
        [
            (f"openrouter/{model}", client)
            for model in FALLBACK_MODELS.get(role) or FALLBACK_MODELS["llm1"]
            if (client := _provider_client("openrouter", model)) is not None
        ]
    )


def _resolve_pool_llm(name: Optional[str]):
    """Entrée du pool pour un nom de modèle, préfixé ou nu.

    L'interface affiche « or-baidu/… » (étiquette fournisseur + modèle), mais un
    client MCP peut demander le modèle par son nom réel « baidu/… ». Les deux
    désignent la même entrée : à défaut de clé exacte, on retrouve l'entrée dont
    le ``model`` du spec correspond. Sans cela, un nom nu était « introuvable »
    et la requête retombait silencieusement sur le modèle par défaut.
    """
    from ktem.llms.manager import llms

    if not name:
        return None
    direct = llms.get(name)
    if direct is not None:
        return direct
    wanted = name.strip()
    for entry_name, llm in (llms.options() or {}).items():
        if str(getattr(llm, "model", "") or "").strip() == wanted:
            logger.info("modèle « %s » résolu vers l'entrée de pool « %s »", name, entry_name)
            return llm
        if strip_provider_prefix(entry_name) == wanted:
            logger.info("modèle « %s » résolu vers l'entrée de pool « %s »", name, entry_name)
            return llm
    return None


def _llm_callable(name: Optional[str] = None, role: str = "llm1", fallbacks=None):
    """Wrappe un LLM ktem en **cascade asynchrone** ``prompt: str -> str``.

    Le retour est une :class:`~brained_search.cascade.LLMCascade` : elle essaie
    ses modèles dans l'ordre, borne chaque tentative et annonce son nombre de
    tentatives à l'orchestrateur (qui en déduit l'enveloppe de l'appel).

    Chaîne essayée dans l'ordre : nom demandé (pool ktem) -> LLM par défaut du
    pool -> replis de la requête (fournisseur + modèle choisis dans la GUI) ->
    chaîne OpenRouter du rôle. Chaque étape est journalisée.

    La chaîne OpenRouter du rôle est **toujours** ajoutée en dernier recours,
    même quand un modèle du pool a été trouvé : un modèle retiré chez son
    fournisseur (404 « model unavailable ») ou saturé (429) reste dans le pool,
    et sans ce dernier étage la synthèse rendait une réponse vide alors que des
    modèles valides étaient configurés. Les doublons de modèle sont écartés.
    """
    from ktem.llms.manager import llms

    chain: list[tuple[str, object]] = []
    seen_models: set[str] = set()

    def _add(label: str, llm) -> None:
        model = str(getattr(llm, "model", "") or "")
        if model and model in seen_models:
            return
        if model:
            seen_models.add(model)
        chain.append((label, llm))

    if name:
        llm = _resolve_pool_llm(name)
        if llm is not None:
            _add(name, llm)
        else:
            logger.warning("LLM '%s' introuvable dans le pool", name)
    if not chain:
        try:
            llm = llms.get_default()
        except Exception as e:
            logger.warning("LLM par défaut indisponible (%s)", e)
            llm = None
        if llm is not None:
            _add("défaut du pool", llm)

    for spec in fallbacks or []:
        if isinstance(spec, dict):
            provider = str(spec.get("provider", ""))
            model = str(spec.get("model", ""))
        else:
            provider = str(getattr(spec, "provider", ""))
            model = str(getattr(spec, "model", ""))
        client = _provider_client(provider, model)
        if client is not None:
            _add(f"{provider}/{model}", client)

    # dernier étage, même quand un modèle du pool a répondu à la résolution :
    # un slug retiré chez son fournisseur reste dans le pool et échoue à
    # l'appel (404/429), sans quoi la synthèse revient vide
    for label, client in (
        (f"openrouter/{model}", _provider_client("openrouter", model))
        for model in FALLBACK_MODELS.get(role) or FALLBACK_MODELS["llm1"]
    ):
        if client is not None:
            _add(label, client)

    if not chain:
        return None

    if len(chain) > 1:
        logger.info(
            "chaîne %s : %s", role, " -> ".join(label for label, _ in chain)
        )
    return _cascade(chain)


class KtemRAGBackend:
    """Backend RAG s'appuyant sur les index fichiers de ktem.

    Les droits sont appliqués ici (pas dans MCP) : pour un index privé, seules
    les sources du propriétaire sont interrogeables.
    """

    # TTL du cache des source_ids (une recherche émet jusqu'à 11 requêtes,
    # chacune ne doit pas re-interroger la base pour les mêmes ids)
    SOURCE_IDS_TTL_S = 30.0

    def __init__(self, app, user_id):
        self.app = app
        self.user_id = user_id
        self._source_ids_cache: dict[str, tuple[float, list[str]]] = {}

    def _indexes(self, collections: Optional[list[str]]):
        indices = list(self.app.index_manager.indices)
        if collections:
            wanted = {str(c) for c in collections}
            indices = [i for i in indices if str(i.id) in wanted or i.name in wanted]
        return indices

    def list_collections(self) -> list[dict]:
        out = []
        for index in self.app.index_manager.indices:
            out.append({"id": str(index.id), "name": index.name})
        return out

    def _source_ids(self, index) -> list[str]:
        from sqlalchemy import select
        from sqlalchemy.orm import Session

        from ktem.db.engine import engine

        key = str(index.id)
        now = time.monotonic()
        cached = self._source_ids_cache.get(key)
        if cached and now - cached[0] < self.SOURCE_IDS_TTL_S:
            return cached[1]
        Source = index._resources["Source"]
        with Session(engine) as session:
            stmt = select(Source.id)
            if getattr(index, "config", {}).get("private", False):
                # droits : index privé -> uniquement les sources de l'utilisateur
                stmt = stmt.where(Source.user == str(self.user_id))
            ids = [r[0] for r in session.execute(stmt)]
        self._source_ids_cache[key] = (now, ids)
        return ids

    def _pipeline_cls(self, index):
        classes = getattr(index, "_retriever_pipeline_cls", None) or []
        return classes[0] if classes else None

    def search(
        self,
        query: str,
        *,
        collections: Optional[list[str]] = None,
        top_k: int = 15,
        mode: str = "hybrid",
    ) -> list[RAGHit]:
        # un classement par index : les scores ne sont pas comparables entre
        # index, on fusionne les rangs (RRF) au lieu d'un tri global par score
        ranked_lists: list[list[RAGHit]] = []
        first_error: Optional[Exception] = None
        for index in self._indexes(collections):
            source_ids = self._source_ids(index)
            if not source_ids:
                continue
            try:
                # réglages complets : top_k et mode doivent atteindre le
                # pipeline, sinon get_pipeline lève KeyError (branche vide)
                settings = build_retrieval_settings(
                    index.id, self._pipeline_cls(index), top_k=top_k, mode=mode
                )
                pipelines = index.get_retriever_pipelines(settings, self.user_id)
                if not pipelines:
                    continue
                retriever = pipelines[0]
                docs = retriever.run(query, doc_ids=source_ids)
            except Exception as e:
                logger.warning("RAG index %s failed: %s", index.id, e)
                first_error = first_error or e
                continue
            hits: list[RAGHit] = []
            for d in docs:
                meta = dict(d.metadata or {})
                hits.append(
                    RAGHit(
                        text=d.text or "",
                        doc_id=getattr(d, "doc_id", "") or "",
                        file_name=meta.get("file_name", "") or meta.get("filename", ""),
                        page_label=meta.get("page_label"),
                        score=getattr(d, "score", 0.0) or 0.0,
                        metadata=meta,
                    )
                )
            if hits:
                ranked_lists.append(hits)
        if not ranked_lists and first_error is not None:
            # aucun index exploitable : remonter la cause (erreur partielle
            # visible côté résultat) au lieu d'un silence
            raise first_error
        fused = rrf(
            ranked_lists, k=60, id_of=lambda h: (h.doc_id, h.text[:80])
        )
        return [hit for hit, _score in fused][: top_k * 2]


def _make_reranker(name: Optional[str] = None):
    """Reranker commun (cross-encoder ktem) : (query, passages) -> passages triés.

    ``name`` vient de la requête (choix dans l'interface) ; vide = reranker
    nommé par BRAINED_RERANKER_NAME, sinon reranker par défaut du pool.
    """
    from ktem.rerankings.manager import reranking_models_manager

    try:
        selected = (name or "").strip() or _env_str("RERANKER_NAME")
        reranker = reranking_models_manager.get(selected, None) or reranking_models_manager[
            reranking_models_manager.get_default_name()
        ]
    except Exception as e:
        logger.warning("reranker indisponible: %s", e)
        return None

    from kotaemon.base import Document

    def _rerank(query: str, passages: list):
        docs = [
            Document(text=p.text, metadata={"__pid__": p.id}) for p in passages
        ]
        try:
            ranked = reranker.run(docs, query)
        except Exception as e:
            logger.warning("rerank failed: %s", e)
            return passages
        score_by_id = {}
        for d in ranked:
            pid = (d.metadata or {}).get("__pid__")
            score_by_id[pid] = getattr(d, "score", 0.0) or 0.0
        out = sorted(
            passages, key=lambda p: score_by_id.get(p.id, 0.0), reverse=True
        )
        for p in out:
            p.rerank_score = score_by_id.get(p.id, p.rerank_score)
        return out

    return _rerank


def _make_verifier():
    """LLM juge (NLI) pour la vérification sémantique des affirmations.

    Contrat : ``prompt -> réponse brute``. L'orchestrateur construit le prompt
    (affirmation + passage) et interprète le verdict ; la cascade ktem, elle,
    est asynchrone. L'ancienne version prenait ``(affirmation, passage)`` et
    appelait la cascade sans l'attendre : chaque vérification levait
    ``TypeError`` et le juge ne servait jamais. Utilise un petit modèle
    (``BRAINED_VERIFIER_NAME``, sinon le défaut du pool).
    """
    llm = _llm_callable(_env_str("VERIFIER_NAME") or None, "llm2")
    if llm is None:
        return None

    async def _verify(prompt: str) -> str:
        return await llm(prompt)

    return _verify


def _category_settings_path():
    from pathlib import Path

    app_data = getattr(flowsettings, "KH_APP_DATA_DIR", "ktem_app_data")
    return Path(app_data) / "category_engines.json"


def load_category_settings() -> dict:
    """Read administrator-owned category routing, with safe default fallbacks."""
    from brained_search.categories import (
        SEARCH_CATEGORIES,
        default_category_sources,
        parse_engine_list,
    )

    settings = {
        "engines": default_category_sources(),
        "providers": {category: [] for category in SEARCH_CATEGORIES},
    }
    path = _category_settings_path()
    if not path.is_file():
        return settings
    try:
        data = __import__("json").loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("The category configuration must be a JSON object")
        for key in ("engines", "providers"):
            raw = data.get(key) or {}
            if not isinstance(raw, dict):
                continue
            for category in SEARCH_CATEGORIES:
                values = parse_engine_list(raw.get(category))
                if values:
                    settings[key][category] = values
    except Exception as exc:
        logger.warning("Cannot read category settings from %s: %s", path, exc)
    return settings


def load_category_engines() -> dict[str, list[str]]:
    return load_category_settings()["engines"]


def save_category_settings(engines: dict, providers: dict) -> None:
    """Persist validated lists and invalidate cached user orchestrators."""
    import json

    from brained_search.categories import SEARCH_CATEGORIES, parse_engine_list

    clean_engines = {
        category: parse_engine_list(engines.get(category))
        for category in SEARCH_CATEGORIES
    }
    if any(not values for values in clean_engines.values()):
        raise ValueError("Every search category requires at least one engine")
    clean_providers = {
        category: parse_engine_list(providers.get(category))
        for category in SEARCH_CATEGORIES
    }
    path = _category_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {"engines": clean_engines, "providers": clean_providers},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)
    # Vidé après l'écriture : les orchestrateurs déjà construits gardent leurs
    # réglages, les suivants (GUI comme MCP) relisent le fichier. Les mettre à
    # jour sur place est inutile puisque le cache est vidé juste après.
    _orchestrators.clear()


def _profile_settings_path():
    from pathlib import Path

    app_data = getattr(flowsettings, "KH_APP_DATA_DIR", "ktem_app_data")
    return Path(app_data) / "profiles.json"


#: Les outils de recherche dont les réglages se règlent dans la GUI : le
#: fichier parle **noms d'outils** (le vocabulaire de l'interface), pas de
#: clés de profils (« balanced », « extended ») — la traduction se fait par
#: ``resolve_profile`` / ``PROFILE_TOOLS``.
EDITABLE_TOOLS = ("fast_search", "brained_search", "deep_brained_search")


def _tool_of(name) -> Optional[str]:
    """Nom d'outil d'un profil (nom d'outil, clé courte ou alias), sinon None."""
    from brained_search.config import PROFILE_TOOLS

    key = resolve_profile(str(name or ""))
    return PROFILE_TOOLS.get(key)


def load_profile_settings() -> dict:
    """Réglages des outils persistés (``profiles.json``), avec repli vide.

    ``{"default": "brained_search" | … | None, "profiles": {outil:
    {réglage: valeur}}}`` : les clés du fichier sont des **noms d'outils**
    (les anciennes clés de profils restent traduites). ``None`` (ou fichier
    absent) = valeurs du code et ``brained_search`` présélectionné. Un
    fichier illisible est ignoré avec un message de journal : les recherches
    repartent des valeurs du code.
    """
    import json

    settings: dict = {"default": None, "profiles": {}}
    path = _profile_settings_path()
    if not path.is_file():
        return settings
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("The tool configuration must be a JSON object")
        default = _tool_of(data.get("default"))
        if default:
            settings["default"] = default
        profiles = data.get("profiles")
        if isinstance(profiles, dict):
            for name, values in profiles.items():
                tool = _tool_of(name)
                if tool and isinstance(values, dict):
                    settings["profiles"][tool] = {
                        str(key): value for key, value in values.items()
                    }
    except Exception as exc:
        logger.warning("Cannot read tool settings from %s: %s", path, exc)
    return settings


def apply_saved_profiles() -> list:
    """Applique ``profiles.json`` par-dessus ``PROFILES`` (idempotent).

    Appelé au démarrage de l'onglet « Unified search » et après chaque
    enregistrement depuis la GUI : les orchestrateurs lisent les profils à
    chaque recherche, le cache vidé par :func:`save_profile_settings` couvre
    ceux qui capturent des valeurs à la construction.
    """
    from brained_search.config import apply_profile_overrides

    rejected = apply_profile_overrides(load_profile_settings()["profiles"])
    for item in rejected:
        logger.warning("Profile override ignored: %s", item)
    return rejected


def save_profile_settings(default, profiles: dict):
    """Fusionne, persiste, applique, et vide le cache d'orchestrateurs.

    ``profiles`` lie un **nom d'outil** (ou une clé de profil traduite) aux
    réglages à changer : les réglages des autres outils déjà enregistrés
    sont conservés, et ceux de l'outil donné remplacent les leurs. ``default``
    est un nom d'outil à présélectionner, ou ``None`` (le défaut enregistré
    ne change pas).

    Retourne ``(chemin du fichier écrit, réglages refusés)`` : les réglages
    refusés (clé non modifiable, valeur hors bornes) ne sont ni écrits ni
    appliqués — l'appelant les affiche.
    """
    import json

    from brained_search.config import apply_profile_overrides

    current = load_profile_settings()
    clean_profiles = {tool: dict(values) for tool, values in current["profiles"].items()}
    for name, values in (profiles or {}).items():
        tool = _tool_of(name)
        if tool and isinstance(values, dict):
            merged = dict(clean_profiles.get(tool, {}))
            merged.update({str(key): value for key, value in values.items()})
            clean_profiles[tool] = merged
    clean_default = current["default"]
    if default is not None:
        clean_default = _tool_of(default) or clean_default
    rejected = apply_profile_overrides(clean_profiles)
    path = _profile_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {"default": clean_default, "profiles": clean_profiles},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)
    # Même règle que les catégories : les orchestrateurs suivants relisent
    # les profils appliqués (les valeurs vivent dans config.PROFILES).
    _orchestrators.clear()
    return path, rejected


def default_profile_tool() -> str:
    """Outil par défaut (présélection du radio de l'onglet « Unified search »)."""
    return load_profile_settings()["default"] or "brained_search"


def build_orchestrator(app, user_id) -> UnifiedSearchOrchestrator:
    """Construit l'orchestrateur pour un utilisateur donné de l'app ktem.

    Les réglages (SearXNG, Jina, scraping, délais, cache, moteurs) viennent de
    l'environnement via :class:`BrainedSearchConfig` : un seul endroit à
    documenter, et les mêmes valeurs pour la GUI et le serveur MCP.
    """
    # le fournisseur reprend la configuration du service (URL, délais,
    # moteurs, catégories, safesearch) : sans cela, l'interface ne pouvait pas
    # piloter les moteurs interrogés
    provider_config = BrainedSearchConfig()
    provider = SearXNGProvider(
        provider_config.searxng_url,
        provider_config.searxng_timeout_s,
        cache_ttl_s=provider_config.search_cache_ttl_s,
        max_retries=provider_config.searxng_max_retries,
        engine_cooldown_s=provider_config.searxng_engine_cooldown_s,
        max_concurrency=provider_config.searxng_max_concurrency,
        engines=provider_config.searxng_engines,
        categories=provider_config.searxng_categories,
        safesearch=provider_config.searxng_safesearch,
    )
    category_settings = load_category_settings()
    config = BrainedSearchConfig(
        category_engines=category_settings["engines"],
        category_providers=category_settings["providers"],
        searxng_url=provider_config.searxng_url,
        searxng_timeout_s=provider_config.searxng_timeout_s,
        llm1=_llm_callable(
            _env_str("LLM1_NAME", getattr(flowsettings, "KH_LLM1_DEFAULT", ""))
            or None,
            "llm1",
        ),
        llm2=_llm_callable(
            _env_str("LLM2_NAME", getattr(flowsettings, "KH_LLM2_DEFAULT", ""))
            or None,
            "llm2",
        ),
        llm_resolver=_llm_callable,
        claim_verifier=_make_verifier(),
        search_provider=provider,
        rag_backend=KtemRAGBackend(app, user_id),
        reranker=_make_reranker(),
        reranker_resolver=_make_reranker,
    )
    return UnifiedSearchOrchestrator(config)


# Cache d'orchestrateurs par utilisateur : la reconstruction (reranker, LLM,
# backend) à chaque clic de la GUI est coûteuse.
_ORCHESTRATOR_TTL_S = 600.0
_orchestrators: dict = {}  # user_id -> (expires_at_monotonic, orchestrator)


def get_orchestrator(app, user_id) -> UnifiedSearchOrchestrator:
    """Orchestrateur de l'utilisateur, mis en cache (TTL 10 min)."""
    now = time.monotonic()
    entry = _orchestrators.get(user_id)
    if entry and now < entry[0]:
        return entry[1]
    orchestrator = build_orchestrator(app, user_id)
    _orchestrators[user_id] = (now + _ORCHESTRATOR_TTL_S, orchestrator)
    return orchestrator
