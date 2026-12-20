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

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

from brained_search import BrainedSearchConfig, UnifiedSearchOrchestrator
from brained_search.cascade import DEFAULT_LLM_ATTEMPT_TIMEOUT_S, LLMCascade
from brained_search.config import PROFILES, _env_float, _env_str, resolve_profile
from brained_search.fusion import rrf
from brained_search.llm_providers import FALLBACK_PROVIDERS  # noqa: F401 - réexport
from brained_search.provider_labels import strip_provider_prefix
from brained_search.providers.searxng import SearXNGProvider
from brained_search.rag import RAGHit
from brained_search.search_plugins import (
    ALLOWLIST_ENV,
    ROOT_ENV,
    SETTINGS_FILE_NAME,
    apply_settings_to_environment,
    default_plugin_specs,
    describe_plugins,
    environment_source,
    load_settings,
    parse_plugin_specs,
    plugins_root,
    save_settings,
    set_environment_value,
    set_plugin_config,
    set_plugin_enabled,
    settings_path,
    validate_plugin_specs,
)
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
# OpenAI-compatible, seuls l'URL de base et la clé API changent. La liste vit
# dans le catalogue (``brained_search.llm_providers``, réexporté ici) : le
# serveur MCP autonome et l'interface acceptent donc les mêmes.


def _cascade(
    chain: list[tuple[str, object]],
    generation: Optional[dict] = None,
    selection_temperature: Optional[float] = None,
):
    """Cascade des modèles de ``chain``, essayés dans l'ordre, ou None.

    Chaque tentative est plafonnée par ``BRAINED_LLM_ATTEMPT_TIMEOUT_S`` (15 s) :
    un modèle lent ne consomme pas la part des suivants. L'enveloppe de l'appel,
    elle, s'allonge d'un pas par repli disponible — c'est l'orchestrateur qui la
    calcule (``_llm_budget``), la cascade lui annonçant son nombre de tentatives.

    ``generation`` (preset de sel_LLM : niveau de raisonnement, plafond de
    sortie) est passé **à chaque** modèle de la chaîne : un repli doit recevoir
    les mêmes réglages que le modèle demandé, sinon le repli répondait avec
    d'autres paramètres que ceux du preset. Il voyage sur la cascade
    (``LLMCascade.generation``) et un appel peut le remplacer ponctuellement
    (``**overrides`` : la présélection retire le plafond de sortie du preset
    pour son seul appel, sans changer le plan de recherche ni les variantes).

    Une valeur ``None`` dans les overrides **écarte la clé** : le client ktem
    filtre les ``None`` de ses propres attributs puis applique les kwargs tels
    quels (``prepare_params``), donc c'est ici que « pas de plafond » devient
    « pas de clé envoyée ».

    ``system`` (override) devient un vrai **message système** : la présélection
    envoie sa consigne à part du message utilisateur. Un fournisseur qui
    n'accepte que du texte (modèles locaux) reçoit la même consigne collée
    devant le prompt — un seul repli, journalisé.
    """
    if not chain:
        return None

    def _step(llm):
        def _call(prompt: str, **overrides) -> str:
            params = {
                key: value for key, value in overrides.items() if value is not None
            }
            # ``openai.Completions.create`` n'accepte que des paramètres typés
            # (``temperature``, ``max_tokens``, ``reasoning_effort``…) : la
            # syntaxe OpenRouter ``reasoning`` passe par ``extra_body``, que le
            # client fusionne dans le corps JSON. ``reasoning_effort``, lui, est
            # typé et part directement.
            reasoning = params.pop("reasoning", None)
            if reasoning is not None:
                extra = dict(params.get("extra_body") or {})
                extra["reasoning"] = reasoning
                params["extra_body"] = extra
            system = str(params.pop("system", "") or "").strip()
            if not system:
                return llm(prompt, **params).text
            from kotaemon.base import HumanMessage, SystemMessage

            messages = [SystemMessage(content=system), HumanMessage(content=prompt)]
            try:
                return llm(messages, **params).text
            except TypeError as e:  # fournisseur texte seulement
                logger.info(
                    "modèle sans message système (%s), consigne collée au prompt", e
                )
                # même raison pour ``extra_body`` : un modèle local ne connaît
                # ni le client OpenAI ni la syntaxe OpenRouter
                params.pop("extra_body", None)
                return llm(f"{system}\n\n{prompt}", **params).text

        return _call

    return LLMCascade(
        [(label, _step(llm)) for label, llm in chain],
        generation=dict(generation or {}),
        selection_temperature=selection_temperature,
    )


def _provider_client(provider: str, model: str):
    """Client OpenAI-compatible pour un repli (fournisseur, modèle), ou None.

    Le fournisseur est résolu par le **catalogue** (``brained_search.
    llm_providers`` : catalogue du code, ``providers.json``, puis variables
    d'environnement — lues avec ``os.environ`` **et** ``.env`` via
    ``ktem.utils.provider_env``). Tout fournisseur du catalogue dont l'API est
    OpenAI-compatible convient : seuls l'URL de base et la clé changent.

    Deux cas n'ont pas d'équivalent au catalogue : Ollama **local** sans clé
    (``KH_OLLAMA_URL``, clé factice ``ollama``) et un fournisseur inconnu
    (avertissement, ``None``). Une API non OpenAI-compatible — Anthropic par
    exemple — est refusée : un client ``ChatOpenAI`` n'y parlerait pas le bon
    protocole.
    """
    provider = (provider or "").strip().lower()
    model = (model or "").strip()
    if not model:
        return None
    from ktem.utils.provider_env import provider_catalog, provider_environment

    env = provider_environment()
    entry = provider_catalog(env).get(provider)
    if entry is None:
        logger.warning("fournisseur de repli inconnu : %s", provider)
        return None
    if str(entry.get("api") or "") != "openai":
        logger.warning(
            "repli %s/%s ignoré : API « %s » non OpenAI-compatible",
            provider,
            model,
            entry.get("api"),
        )
        return None
    base_url = str(entry.get("base_url") or "").strip()
    key_var = str(entry.get("api_key_env") or "")
    api_key = str(env.get(key_var) or "") if key_var else ""
    if provider == "ollama" and not api_key:
        # Ollama local : pas de clé, une URL locale (surchargeable)
        base_url = str(env.get("KH_OLLAMA_URL") or "http://localhost:11434/v1")
        api_key = "ollama"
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
            logger.info(
                "modèle « %s » résolu vers l'entrée de pool « %s »", name, entry_name
            )
            return llm
        if strip_provider_prefix(entry_name) == wanted:
            logger.info(
                "modèle « %s » résolu vers l'entrée de pool « %s »", name, entry_name
            )
            return llm
    return None


def _llm_callable(
    name: Optional[str] = None,
    role: str = "llm1",
    fallbacks=None,
    sel=None,
):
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

    ``sel`` porte les réglages d'appel du preset sel_LLM (niveau de
    raisonnement, plafond de tokens de sortie) : ils sont passés à chaque appel,
    donc aussi aux replis. Vides, rien n'est ajouté à l'appel du modèle.
    """
    from ktem.llms.manager import llms

    generation = sel.generation_kwargs() if sel is not None else None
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
        logger.info("chaîne %s : %s", role, " -> ".join(label for label, _ in chain))
    elif generation:
        logger.info("chaîne %s : %s %s", role, chain[0][0], generation)
    return _cascade(
        chain,
        generation,
        selection_temperature=getattr(sel, "temperature", None) if sel else None,
    )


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
        from ktem.db.engine import engine
        from sqlalchemy import select
        from sqlalchemy.orm import Session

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
        fused = rrf(ranked_lists, k=60, id_of=lambda h: (h.doc_id, h.text[:80]))
        return [hit for hit, _score in fused][: top_k * 2]


def _make_reranker(name: Optional[str] = None):
    """Reranker commun (cross-encoder ktem) : (query, passages) -> passages triés.

    ``name`` vient de la requête (choix dans l'interface) ; vide = reranker
    nommé par BRAINED_RERANKER_NAME, sinon reranker par défaut du pool.
    """
    from ktem.rerankings.manager import reranking_models_manager

    try:
        selected = (name or "").strip() or _env_str("RERANKER_NAME")
        reranker = (
            reranking_models_manager.get(selected, None)
            or reranking_models_manager[reranking_models_manager.get_default_name()]
        )
    except Exception as e:
        logger.warning("reranker indisponible: %s", e)
        return None

    from kotaemon.base import Document

    def _rerank(query: str, passages: list):
        docs = [Document(text=p.text, metadata={"__pid__": p.id}) for p in passages]
        try:
            ranked = reranker.run(docs, query)
        except Exception as e:
            logger.warning("rerank failed: %s", e)
            return passages
        score_by_id = {}
        for d in ranked:
            pid = (d.metadata or {}).get("__pid__")
            score_by_id[pid] = getattr(d, "score", 0.0) or 0.0
        out = sorted(passages, key=lambda p: score_by_id.get(p.id, 0.0), reverse=True)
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
    clear_orchestrators()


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


def profile_settings_path():
    """Chemin du fichier de réglages des outils (``<données>/profiles.json``)."""
    return _profile_settings_path()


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
    clean_profiles = {
        tool: dict(values) for tool, values in current["profiles"].items()
    }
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
    clear_orchestrators()
    return path, rejected


def default_profile_tool() -> str:
    """Outil par défaut (présélection du radio de l'onglet « Unified search »)."""
    return load_profile_settings()["default"] or "brained_search"


def trace_journal_path() -> Path:
    """Journal des recherches : ``saves/optimization/search_traces.jsonl``.

    Il vit à côté des runs d'optimisation, pour qu'un run et les recherches de
    sa période se lisent au même endroit. Il ne contient que des compteurs :
    jamais un brief, un extrait de page ni une réponse.
    """
    from . import saves

    return saves.kind_dir("optimization") / "search_traces.jsonl"


def memory_dir() -> Path:
    """Dossier des deux bases mémoire : ``<app_data>/memory``.

    Un sous-dossier par utilisateur (``memory/<user>/web_memory.db``) : la
    suppression d'un utilisateur emporte son magasin, et deux utilisateurs
    ne partagent jamais leurs souvenirs.
    """
    return _app_data_dir() / "memory"


def _memory_embedder():
    """L'embedder de la mémoire : **celui du RAG de l'utilisateur**, jamais
    un second (Synthèse §4, décision finale) — sinon les vecteurs de la
    mémoire et ceux du RAG ne sont pas comparables et le coût double.

    Rend ``(callable, nom)`` depuis le pool d'embeddings de l'app, ou
    ``(None, "")`` : la mémoire retombe alors sur ``BRAINED_EMBED_*``
    (serveur autonome) ou reste 100 % lexicale.
    """
    try:
        from ktem.embeddings.manager import embedding_models_manager

        model = embedding_models_manager.get_default()
        name = embedding_models_manager.get_default_name()
        if model is None or not name:
            return None, ""

        def _embed(texts: list) -> list:
            out = model.invoke([str(t) for t in texts])
            return [list(item.embedding or []) for item in out]

        return _embed, str(name)
    except Exception as exc:  # noqa: BLE001 - la mémoire reste lexicale
        logger.info("embedder de la mémoire indisponible: %s", exc)
        return None, ""


def sel_llm_preset() -> object:
    """Preset de sel_LLM en vigueur (celui du fichier), ou ``None``.

    Lu à chaque construction d'orchestrateur : c'est le seul endroit où ces
    réglages se règlent, l'onglet n'en choisit qu'un.
    """
    try:
        from ktem.sel_llm_presets import get_preset, load_presets

        presets, default_name, problems = load_presets()
        if problems:
            logger.warning("presets de sel_LLM : %s", "; ".join(problems))
        return get_preset(presets, default_name)
    except Exception as exc:  # un preset illisible ne casse pas la recherche
        logger.warning("preset de sel_LLM indisponible (%s) : défauts du modèle", exc)
        return None


def sel_llm_settings():
    """Réglages d'appel du preset en vigueur, ou ``None`` (rien n'est envoyé)."""
    try:
        from ktem.sel_llm_presets import settings_of

        preset = sel_llm_preset()
        return settings_of(preset) if preset is not None else None
    except Exception as exc:  # noqa: BLE001 - défauts du modèle
        logger.warning("réglages du preset de sel_LLM indisponibles (%s)", exc)
        return None


def sel_llm_preset_settings() -> dict:
    """Réglages d'appel de sel_LLM : le **preset par défaut** du fichier.

    ``saves/sel_LLM/presets.json`` est le seul endroit où ces réglages se
    règlent — l'onglet n'en choisit qu'un. Les surfaces qui n'ont pas de
    formulaire (serveur MCP hébergé, agents du chat) prennent donc ce preset,
    au lieu d'en dupliquer les valeurs en variables d'environnement
    (``BRAINED_LLM2_REASONING`` & co., qui ne servent plus qu'au serveur
    autonome ``python -m brained_search.mcp_server``, lequel ne peut pas lire
    un fichier de ktem).
    """
    empty = {
        "llm2_size": "little",
        "llm2_system_prompt": "",
        "llm2_reasoning": "",
        "llm2_max_input_tokens": 0,
        "llm2_max_output_tokens": 0,
        "llm2_temperature": None,
    }
    preset = sel_llm_preset()
    if preset is None:
        return empty
    return {
        "llm2_size": preset.size,
        "llm2_system_prompt": preset.system_prompt,
        "llm2_reasoning": preset.normalized_reasoning,
        "llm2_max_input_tokens": preset.max_input_tokens,
        "llm2_max_output_tokens": preset.max_output_tokens,
        # température de l'appel de présélection (None : rien n'est envoyé)
        "llm2_temperature": preset.temperature,
    }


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
    memory_embedder = _memory_embedder()
    config = BrainedSearchConfig(
        category_engines=category_settings["engines"],
        category_providers=category_settings["providers"],
        searxng_url=provider_config.searxng_url,
        searxng_timeout_s=provider_config.searxng_timeout_s,
        # réglages d'appel de sel_LLM : le preset par défaut du fichier
        # (``saves/sel_LLM/presets.json``), pas une copie en variables
        # d'environnement. L'onglet, lui, transmet le preset qu'il a choisi
        # dans la requête, qui l'emporte (``opts.llm2_*``).
        **sel_llm_preset_settings(),
        llm1=_llm_callable(
            _env_str("LLM1_NAME", getattr(flowsettings, "KH_LLM1_DEFAULT", "")) or None,
            "llm1",
        ),
        # le preset doit voyager avec la cascade **par défaut** aussi : la
        # résolution par requête (``llm_resolver``) ne reçoit le preset que
        # lorsqu'un ``llm2_name`` est demandé, ce que le serveur MCP ne fait
        # jamais — sans cela la présélection partait sans `reasoning`
        llm2=_llm_callable(
            _env_str("LLM2_NAME", getattr(flowsettings, "KH_LLM2_DEFAULT", "")) or None,
            "llm2",
            sel=sel_llm_settings(),
        ),
        llm_resolver=_llm_callable,
        claim_verifier=_make_verifier(),
        search_provider=provider,
        rag_backend=KtemRAGBackend(app, user_id),
        reranker=_make_reranker(),
        reranker_resolver=_make_reranker,
        # Journal des recherches : c'est la mesure que lit l'agent
        # d'optimisation (outils `recent_searches` et `search_metrics`). Sans
        # lui, aucune distribution n'existe et un « gain » ne se prouve pas.
        trace_journal_path=str(trace_journal_path()),
        trace_journal_max_records=400,
        # Empreinte non secrète de la configuration : deux runs comparables
        # portent la même ; comparer deux empreintes différentes est invalide.
        config_fingerprint=configuration_fingerprint(),
        # Mémoire de recherche (Mémoire/12.md) : magasin par utilisateur sous
        # ``<app_data>/memory``, embedder = celui du RAG de l'utilisateur.
        memory_dir=str(memory_dir()),
        memory_user_id=str(user_id or "default"),
        memory_embedder=memory_embedder[0],
        memory_embed_model=memory_embedder[1],
    )
    return UnifiedSearchOrchestrator(config)


# ---------------------------------------------------------------------------
# Empreinte de configuration du cache d'orchestrateurs
# ---------------------------------------------------------------------------
#
# Un orchestrateur fige à la construction des valeurs qui ne sont pas relues à
# chaque recherche (fournisseur SearXNG, catégories, profils, modèles de repli).
# Le cache est donc indexé par une empreinte de configuration, recalculée à
# chaque appel : sans elle, changer un plugin pipeline ou un manifeste laissait
# l'ancien orchestrateur en place jusqu'au TTL.
#
# L'empreinte est le SHA256 d'un JSON canonique ; elle ne contient **aucune
# valeur secrète** (variables dont le nom contient KEY, TOKEN, SECRET,
# PASSWORD, CREDENTIAL ou AUTH écartées) et n'est jamais journalisée en entier.
# Seul ``os.environ`` est lu : le fichier ``.env`` ne l'est pas ici.

# Noms des réglages : ils viennent du module partagé qui lit le fichier, pour
# qu'une seule définition serve à l'application et au serveur MCP autonome.
PIPELINE_PLUGINS_ENV = ALLOWLIST_ENV
PIPELINE_PLUGINS_DIR_ENV = ROOT_ENV
PIPELINE_MANIFEST_FIELDS = ("name", "active_version", "entry_point")
# Fichier de persistance des réglages de plugins, sous ``<racine>/saves``.
PIPELINE_PLUGINS_FILE = SETTINGS_FILE_NAME
# Note affichée par l'interface : ce qui reste propre au serveur autonome est
# assumé, pas caché (voir ``apply_plugin_settings``).
MCP_STANDALONE_NOTE = (
    "Les réglages s'appliquent au processus courant : l'onglet Unified search "
    "et le serveur MCP hébergé relisent les plugins à chaque recherche, donc "
    "l'effet est immédiat. Un serveur MCP autonome tourne dans un autre "
    f"processus et lit le même fichier {SETTINGS_FILE_NAME} à son démarrage : "
    "sa liste d'outils est figée à la construction, il faut donc le relancer "
    "pour la voir changer. Une variable BRAINED_PIPELINE_PLUGINS (ou "
    "BRAINED_PIPELINE_PLUGINS_DIR) posée à son lancement reste prioritaire : "
    "c'est la surcharge de déploiement."
)
_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")


def _plugins_root(raw_dir: str) -> Path:
    """Racine des plugins effective, résolue par le chargeur.

    Délègue à ``search_plugins.plugins_root`` : la même règle sert donc à
    l'empreinte et au chargement — ``~`` étendu, chemin relatif au CWD, et
    ``<racine>/saves/plugins`` quand rien n'est précisé.
    """
    return plugins_root(raw_dir)


def _plugin_descriptor(root: Path, name: str) -> dict:
    """Descripteur léger d'un plugin : chemin et champs de son manifeste.

    Le module du plugin n'est **pas** importé : seul ``manifest.json`` est lu
    (``name``, ``active_version``, ``entry_point``). Un manifeste absent ou
    illisible est un état décrit dans le descripteur, pas une erreur : les
    plugins peuvent ne pas être installés sur cette instance.
    """
    path = root / name / "manifest.json"
    descriptor: dict = {"manifest_path": str(path), "manifest": None}
    try:
        if not path.is_file():
            return descriptor
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("manifest is not a JSON object")
        descriptor["manifest"] = {
            field: data.get(field) for field in PIPELINE_MANIFEST_FIELDS
        }
    except Exception as exc:
        descriptor["error"] = type(exc).__name__
    return descriptor


#: Taille maximale lue dans un fichier de plugin pour l'empreinte (octets) :
#: au-delà, la fin du fichier n'entre pas dans le hachage — un plugin de cette
#: taille est déjà hors des bornes de l'interface (200 000 octets).
_FINGERPRINT_FILE_LIMIT = 1_000_000


def _file_digest(path: Path) -> Optional[str]:
    """SHA256 du contenu d'un fichier, ou ``None`` (absent, lien, illisible).

    Le contenu n'est jamais journalisé ni renvoyé : seule l'empreinte entre
    dans la configuration. Un lien symbolique est ignoré (le chargeur, lui,
    résout le chemin et vérifie le confinement).
    """
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as handle:
            data = handle.read(_FINGERPRINT_FILE_LIMIT + 1)
    except OSError:
        return None
    return hashlib.sha256(data).hexdigest()


def _pipeline_plugins_snapshot() -> dict:
    """État des plugins pipeline : allowlist, manifestes **et contenus**.

    Réutilise :func:`brained_search.search_plugins.describe_plugins` (une seule
    lecture des manifestes) et hache ``plugin.py``, ``config.toml`` et
    ``manifest.json`` du dossier **effectif** (snapshot actif ou fichiers de
    travail). Y figurent aussi les champs qui changent le comportement :
    ``target``, ``uses``, ``profiles``, ``local``, ``enabled``,
    ``active_version``, ``versions``. Aucune valeur de ``config.toml`` ni aucun
    contenu de fichier n'y entre : uniquement des hachages.
    """
    raw_dir = os.environ.get(PIPELINE_PLUGINS_DIR_ENV, "")
    # allowlist effective (défauts compris) : un plugin intégré qui change
    # compte pour l'empreinte exactement comme un plugin de la racine
    names = default_plugin_specs()
    root = _plugins_root(raw_dir)
    described = {entry.get("name"): entry for entry in describe_plugins(root)}
    entries: list[dict] = []
    for name in names:
        entry = described.get(name)
        if entry is None:
            # Dossier non installé : rien à lire ; manifeste présent reste couvert.
            entries.append({"name": name, "descriptor": _plugin_descriptor(root, name)})
            continue
        base = root / name
        effective = Path(str(entry.get("effective_path") or base))
        # Les deux configurations comptent : celle de travail (prioritaire clé
        # par clé) et celle du snapshot (valeurs par défaut). Changer l'une ou
        # l'autre peut changer le comportement effectif.
        config_digest = _file_digest(base / "config.toml")
        snapshot_config_digest = (
            _file_digest(effective / "config.toml") if effective != base else None
        )
        entries.append(
            {
                "name": name,
                "manifest": {
                    field: entry.get(field)
                    if field != "active_version"
                    else entry.get("active_version")
                    for field in PIPELINE_MANIFEST_FIELDS
                },
                "target": entry.get("target"),
                "uses": entry.get("uses"),
                "profiles": entry.get("profiles"),
                "local": entry.get("local"),
                "enabled": entry.get("enabled"),
                "active_version": entry.get("active_version"),
                "version": entry.get("version"),
                "versions": entry.get("versions"),
                "digests": {
                    "manifest.json": _file_digest(base / "manifest.json"),
                    "plugin.py": _file_digest(effective / "plugin.py"),
                    "config.toml": config_digest,
                    "snapshot_config.toml": snapshot_config_digest,
                },
            }
        )
    return {
        "plugins": names,
        "directory": raw_dir,
        "root": str(root),
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# Réglages des plugins de pipeline : état, application, gestes d'administration
# ---------------------------------------------------------------------------
#
# L'allowlist et la racine vivaient uniquement dans l'environnement : les
# changer exigeait de redémarrer le processus. Elles sont persistées dans
# ``pipeline_plugins.json`` **et** posées dans ``os.environ``, ce qui suffit à
# un effet immédiat : le chargeur relit la variable à chaque recherche et le
# cache d'orchestrateurs est vidé.
#
# Ce fichier est la **source de vérité unique** : le chemin, la lecture,
# l'écriture atomique et la précédence « fichier < environnement » vivent dans
# ``brained_search.search_plugins.settings``, que le serveur MCP autonome
# appelle aussi. Il ne reste ici que ce qui est propre à l'application : l'état
# affichable, les gestes d'administration et le vidage du cache.
#
# Priorité documentée : une variable **déjà définie** (au lancement, par un
# test, par un opérateur) l'emporte sur le fichier — c'est la surcharge de
# déploiement. ``_APPLIED_PLUGIN_ENV`` retient ce que nous avons posé ; une
# variable dont la valeur courante diffère de la nôtre a été posée par
# quelqu'un d'autre et n'est jamais écrasée.

#: Sources possibles d'une valeur effective.
_PLUGIN_SETTING_SOURCES = ("fichier", "environnement", "absent")


def _app_data_dir() -> Path:
    """Dossier de données de l'application (``KH_APP_DATA_DIR`` résolu)."""
    return Path(str(getattr(flowsettings, "KH_APP_DATA_DIR", "ktem_app_data")))


def _pipeline_plugins_path() -> Path:
    """Chemin du fichier de persistance (sous ``<racine>/saves``)."""
    return settings_path(_app_data_dir())


def load_pipeline_plugin_settings() -> dict:
    """Lit ``pipeline_plugins.json`` ; ne lève jamais.

    Retourne ``{"plugins": list | None, "directory": str | None,
    "errors": [...], "persisted": bool, "path": str}``. ``plugins=None``
    (fichier absent ou clé absente) signifie « rien de persisté » — à
    distinguer d'une liste **vide**, qui veut dire « aucune autorisation » et
    s'applique comme telle. Le parsing, la validation des entrées et les
    bornes sont ceux de :mod:`brained_search.search_plugins.settings`, partagés
    avec le serveur MCP autonome.
    """
    return load_settings(_app_data_dir())


def _save_pipeline_plugin_settings(
    plugins: Optional[list[str]], directory: Optional[str]
) -> Path:
    """Écrit le fichier de persistance de façon atomique ; retourne son chemin."""
    return save_settings(plugins, directory, _app_data_dir())


def apply_saved_pipeline_plugins() -> dict:
    """Applique ``pipeline_plugins.json`` à l'environnement (idempotent).

    Appelée au démarrage du pont (à l'import du module) et avant chaque
    lecture d'état. Une variable **déjà définie** par le lanceur, un test ou un
    opérateur n'est jamais écrasée : elle est signalée dans ``skipped``. Les
    valeurs que le fichier a posées suivent le fichier. Retourne ``{"applied",
    "skipped", "errors", "persisted"}``.
    """
    return apply_settings_to_environment(_app_data_dir())


def set_pipeline_plugin_allowlist(names) -> dict:
    """Enregistre l'allowlist des plugins de pipeline et l'applique aussitôt.

    ``names`` accepte une liste (ou une chaîne séparée par des virgules). Les
    entrées sont validées comme celles du chargeur
    (``^[a-z0-9_]+$`` non réservé) ; une entrée invalide
    fait lever ``ValueError`` **sans rien écrire**. Persiste le fichier, pose
    ``BRAINED_PIPELINE_PLUGINS`` et vide le cache d'orchestrateurs. Retourne
    ``{"plugins", "path", "message"}``.
    """
    if isinstance(names, str):
        candidates = parse_plugin_specs(names)
    elif names is None:
        candidates = []
    else:
        candidates = parse_plugin_specs([str(item) for item in names])
    valid, errors = validate_plugin_specs(candidates)
    if errors:
        raise ValueError("; ".join(errors))
    settings = load_pipeline_plugin_settings()
    path = _save_pipeline_plugin_settings(valid, settings["directory"])
    set_environment_value(ALLOWLIST_ENV, ",".join(valid))
    clear_orchestrators()
    return {
        "plugins": valid,
        "path": str(path),
        "message": (
            f"Allowlist enregistrée : {len(valid)} plugin(s) "
            "(effet immédiat, MCP hébergé compris)."
        ),
    }


def set_pipeline_plugins_root(path) -> dict:
    """Enregistre la racine des plugins de pipeline et l'applique aussitôt.

    Le chemin est étendu (``~``) et rendu absolu depuis le répertoire courant.
    Persiste le fichier, pose ``BRAINED_PIPELINE_PLUGINS_DIR`` et vide le cache
    d'orchestrateurs. La racine n'est **pas** créée ici (le chargeur ne la crée
    jamais non plus ; ``create_plugin`` s'en charge quand on crée un plugin).
    Retourne ``{"root", "path", "message"}``.
    """
    text = str(path or "").strip()
    if not text:
        raise ValueError("racine des plugins vide")
    if "\x00" in text:
        raise ValueError("racine des plugins invalide (octet nul)")
    root = Path(text).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    directory = str(root)
    settings = load_pipeline_plugin_settings()
    saved = _save_pipeline_plugin_settings(settings["plugins"], directory)
    set_environment_value(ROOT_ENV, directory)
    clear_orchestrators()
    return {
        "root": directory,
        "path": str(saved),
        "message": "Racine des plugins enregistrée (effet immédiat).",
    }


def plugin_dashboard_state(root=None) -> dict:
    """État complet pour la page « Resources → Plugins ».

    Réutilise :func:`brained_search.search_plugins.describe_plugins` (aucune
    lecture de manifeste n'est dupliquée ici) et n'expose **aucune valeur de
    ``config.toml``. Champs :

    ``root`` (facultatif) décrit une autre racine que celle de
    l'environnement — l'interface peut ainsi prévisualiser un dossier avant de
    l'enregistrer ; l'allowlist, elle, reste celle du fichier ou de
    l'environnement.

    Champs :

    - ``root`` / ``directory`` / ``root_exists`` : racine effective ;
    - ``allowlist`` : entrées déclarées (ordre conservé), ``allowlist_valid``
      les entrées valides, ``invalid`` leurs raisons ;
    - ``plugins`` : plugins installés décrits, avec ``installed`` (vrai),
      ``allowed`` (présent dans l'allowlist), ``enabled`` (config effective),
      ``active`` (``allowed && enabled``, donc ce qui tourne réellement) et
      ``tool`` (nom d'outil MCP ``plugin_<nom>`` quand la cible est ``output``) ;
      ``source``, ``effective_path``, ``versions``/``versions_detail`` viennent
      de ``describe_plugins`` — **aucun code de plugin n'est importé** ;
    - ``sources`` : d'où viennent les valeurs effectives (``fichier``,
      ``environnement`` ou ``absent``) ;
    - ``persisted`` / ``persisted_path`` : persistance de l'allowlist ;
    - ``errors`` : erreurs non bloquantes (fichier illisible, entrée
      invalide…) ;
    - ``mcp`` : note sur la limite du serveur MCP autonome.
    """
    apply_result = apply_saved_pipeline_plugins()
    raw_dir = os.environ.get(PIPELINE_PLUGINS_DIR_ENV, "")
    # allowlist effective : la variable si elle est présente (même vide), sinon
    # les plugins intégrés — l'affiche ce qui tourne réellement, et un
    # enregistrement de l'interface reconduit les défauts au lieu de les écraser
    names = default_plugin_specs()
    root_path = _plugins_root(raw_dir)
    preview = bool(root not in (None, ""))
    if preview:
        root_path = _plugins_root(str(root))
    valid, spec_errors = validate_plugin_specs(names)
    errors = list(apply_result.get("errors") or []) + spec_errors
    try:
        described = describe_plugins(root_path)
    except Exception as exc:  # une racine illisible ne casse pas la page
        described = []
        errors.append(f"plugins unreadable ({type(exc).__name__})")
    allowed = set(valid)
    plugins = []
    for entry in described:
        # État réel de chaque plugin installé, sans charger son code (les
        # manifestes suffisent) : ``installed`` toujours vrai ici, ``allowed``
        # = présent dans l'allowlist, ``enabled`` = config.toml effectif
        # (travail prioritaire sur snapshot), ``active`` = les deux.
        is_allowed = entry.get("name") in allowed
        is_enabled = bool(entry.get("enabled"))
        tool = (
            f"plugin_{entry.get('name')}" if entry.get("target") == "output" else None
        )
        plugins.append(
            dict(
                entry,
                installed=True,
                allowed=is_allowed,
                active=is_allowed and is_enabled,
                tool=tool if is_allowed and is_enabled and tool else None,
            )
        )
    settings = load_pipeline_plugin_settings()
    return {
        "root": str(root_path),
        "directory": raw_dir,
        "preview": preview,
        "root_exists": root_path.is_dir(),
        "allowlist": names,
        "allowlist_valid": valid,
        "invalid": list(spec_errors),
        "plugins": plugins,
        "errors": errors,
        "sources": {
            "allowlist": environment_source(ALLOWLIST_ENV),
            "root": environment_source(ROOT_ENV),
        },
        "persisted": settings["persisted"],
        "persisted_path": str(_pipeline_plugins_path()),
        "mcp": MCP_STANDALONE_NOTE,
    }


def apply_plugin_settings(payload) -> dict:
    """Applique un formulaire « Save/Apply » des réglages de plugins.

    ``payload`` (dict) accepte, tous facultatifs :

    - ``allowlist`` (ou ``plugins`` quand c'est une liste ou une chaîne) :
      liste d'entrées séparées par des virgules — validée comme le chargeur ;
    - ``root`` (ou ``directory``) : racine des plugins ; une valeur vide est
      ignorée (la racine courante est conservée) ;
    - ``enabled`` (ou ``activation``) : ``{nom: bool}`` — bascule
      ``enabled`` dans le ``config.toml`` de chaque plugin ;
    - ``plugins`` quand c'est un **dictionnaire** ``{nom: {réglage: valeur}}`` :
      surcharges écrites par ``set_plugin_config`` (``free_keys``, si présent,
      est fusionné dans les réglages). L'interface de « Unified search » les
      écrit aussi de son côté : réappliquer les mêmes valeurs est idempotent.

    Chaque étape est appliquée indépendamment : une erreur n'empêche pas les
    autres, elle est nommée dans ``errors``. Le cache d'orchestrateurs est vidé
    (l'effet est immédiat pour l'onglet et le serveur MCP **hébergé**). Retourne
    ``{"message", "state", "errors"}`` ; ne lève pas. La limite du MCP autonome
    (autre processus, autre environnement) est rappelée dans ``message`` et
    dans ``state["mcp"]``.
    """
    payload = payload if isinstance(payload, dict) else {}
    errors: list[str] = []
    if "root" in payload or "directory" in payload:
        value = payload.get("root", payload.get("directory"))
        # Racine vide : on conserve la racine courante (l'interface peut
        # soumettre un champ vidé sans vouloir l'effacer).
        if str(value or "").strip():
            try:
                set_pipeline_plugins_root(value)
            except (ValueError, OSError) as exc:
                errors.append(f"racine des plugins : {exc}")
    plugins_value = payload.get("plugins")
    if "allowlist" in payload or isinstance(plugins_value, (str, list, tuple)):
        value = payload.get("allowlist", plugins_value)
        try:
            set_pipeline_plugin_allowlist(value)
        except (ValueError, OSError) as exc:
            errors.append(f"allowlist : {exc}")
    if isinstance(plugins_value, dict) and plugins_value:
        root = _plugins_root(os.environ.get(PIPELINE_PLUGINS_DIR_ENV, ""))
        for plugin_name, entry in plugins_value.items():
            if not isinstance(entry, dict):
                continue
            config = {key: value for key, value in entry.items() if key != "free_keys"}
            free = entry.get("free_keys")
            if isinstance(free, dict):
                config.update(free)
            if not config:
                continue
            try:
                set_plugin_config(root, str(plugin_name), config)
            except (ValueError, OSError) as exc:
                errors.append(f"réglages du plugin « {plugin_name} » : {exc}")
    enabled = payload.get("enabled", payload.get("activation"))
    if isinstance(enabled, dict) and enabled:
        root = _plugins_root(os.environ.get(PIPELINE_PLUGINS_DIR_ENV, ""))
        for plugin_name, flag in enabled.items():
            try:
                set_plugin_enabled(root, str(plugin_name), bool(flag))
            except (ValueError, OSError) as exc:
                errors.append(f"plugin « {plugin_name} » : {exc}")
    clear_orchestrators()
    state = plugin_dashboard_state()
    if errors:
        message = "Settings applied with errors: " + "; ".join(errors)
    else:
        active = sum(1 for entry in state["plugins"] if entry.get("enabled"))
        message = (
            "Réglages des plugins appliqués : "
            f"{len(state['allowlist_valid'])} plugin(s) autorisé(s), "
            f"{active} activé(s) sur disque. Effet immédiat pour l'onglet "
            "Unified search et le serveur MCP hébergé ; un serveur MCP "
            "autonome garde son propre environnement."
        )
    return {"message": message, "state": state, "errors": errors}


def _non_secret_environment() -> dict[str, str]:
    """Variables ``BRAINED_*`` / ``BRAINDED_*`` non secrètes, telles quelles."""
    return {
        name: value
        for name, value in os.environ.items()
        if name.startswith(("BRAINED_", "BRAINDED_"))
        and not any(marker in name.upper() for marker in _SECRET_ENV_MARKERS)
    }


def _configured_llm_names() -> dict[str, str]:
    """Noms de modèles effectifs de la construction (même résolution qu'elle)."""
    return {
        "llm1": _env_str(
            "LLM1_NAME", str(getattr(flowsettings, "KH_LLM1_DEFAULT", "") or "")
        ),
        "llm2": _env_str(
            "LLM2_NAME", str(getattr(flowsettings, "KH_LLM2_DEFAULT", "") or "")
        ),
    }


def configuration_fingerprint() -> str:
    """Empreinte SHA256 non secrète de la configuration des orchestrateurs.

    Composition (JSON canonique, clés triées) :

    - ``BRAINED_PIPELINE_PLUGINS`` (liste ordonnée), ``BRAINED_PIPELINE_PLUGINS_DIR``
      (ou sa racine par défaut ``saves/plugins``) et, pour chaque plugin de
      la liste, les champs du manifeste (``name``, ``active_version``,
      ``entry_point``), ceux qui pilotent le pipeline (``target``, ``uses``,
      ``profiles``, ``local``, ``enabled``, ``version``, ``versions``) et le
      **SHA256** de ``plugin.py`` et ``manifest.json`` du dossier effectif
      (snapshot actif ou fichiers de travail) et de **deux** ``config.toml`` :
      celui de travail (prioritaire) et, quand une version est active, celui du
      snapshot (valeurs par défaut) — le contenu est haché, jamais recopié :
      modifier le code, l'une des configurations (y compris ``enabled``) ou
      activer une version invalide donc le cache ;
    - les réglages de catégories (``category_engines.json``) ;
    - les profils appliqués (:data:`brained_search.config.PROFILES`) ;
    - les noms de modèles effectifs (``LLM1_NAME`` / ``LLM2_NAME``) ;
    - l'URL SearXNG effective ;
    - toutes les variables ``BRAINED_*`` / ``BRAINDED_*`` non secrètes.

    Recalculée à chaque :func:`get_orchestrator` : c'est peu coûteux (fichiers
    locaux, quelques dizaines de variables) et c'est ce qui rend un changement
    de configuration immédiatement visible, sans redémarrage.
    """
    payload = {
        "environment": _non_secret_environment(),
        "pipeline_plugins": _pipeline_plugins_snapshot(),
        "category_settings": load_category_settings(),
        "profiles": PROFILES,
        "llm_names": _configured_llm_names(),
        # le preset de sel_LLM fait partie de la construction : en changer
        # change l'orchestrateur, donc l'empreinte (sinon un preset modifié
        # attendait la fin du TTL)
        "sel_llm_preset": sel_llm_preset_settings(),
        # même valeur effective que BrainedSearchConfig.searxng_url
        "searxng_url": _env_str("SEARXNG_URL", "") or "http://searxng:8080",
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Cache d'orchestrateurs : la reconstruction (reranker, LLM, backend) à chaque
# clic de la GUI est coûteuse. La clé est (user_id, empreinte de configuration)
# et non user_id seul, pour qu'un changement de configuration n'ait pas à
# attendre la fin du TTL. TTL conservé à 10 min.
#
# Compromis assumé : l'orchestrateur porte le registre des recherches de
# ``get_source`` (source_id -> résultat, TTL 30 s). Quand l'empreinte change,
# un nouvel orchestrateur — donc un nouveau registre — est construit : un
# source_id obtenu juste avant le changement n'est plus résolu (l'outil répond
# « source inconnue ») au lieu de servir une recherche bâtie sur l'ancienne
# configuration. Une recherche en cours n'est pas affectée : elle tient son
# orchestrateur, pas le cache.
_ORCHESTRATOR_TTL_S = 600.0
# (user_id, fingerprint) -> (expires_at_monotonic, orchestrator)
_orchestrators: dict = {}
# GUI et serveur MCP tournent dans le même processus : le dict est partagé.
_orchestrators_lock = threading.Lock()


def clear_orchestrators() -> None:
    """Vide le cache d'orchestrateurs (appelé après un enregistrement GUI)."""
    with _orchestrators_lock:
        _orchestrators.clear()


def get_orchestrator(app, user_id) -> UnifiedSearchOrchestrator:
    """Orchestrateur de l'utilisateur pour la configuration courante.

    Mis en cache 10 min sous ``(user_id, empreinte de configuration)`` :
    l'empreinte est recalculée à chaque appel, donc un changement de plugins
    pipeline, de manifeste, de catégories, de profils, de modèles ou d'une
    variable ``BRAINED_*`` non secrète reconstruit l'orchestrateur au lieu de
    réutiliser l'ancien. Voir :func:`configuration_fingerprint`.
    """
    fingerprint = configuration_fingerprint()
    key = (user_id, fingerprint)
    now = time.monotonic()
    with _orchestrators_lock:
        entry = _orchestrators.get(key)
        if entry and now < entry[0]:
            return entry[1]
    # Construit hors du verrou : la construction appelle LLM, reranker et index,
    # et peut prendre des secondes. Deux threads peuvent construire en même
    # temps : doublon bénin, le dernier inséré gagne.
    orchestrator = build_orchestrator(app, user_id)
    with _orchestrators_lock:
        _orchestrators[key] = (now + _ORCHESTRATOR_TTL_S, orchestrator)
        # Une seule configuration par utilisateur : les entrées de l'ancienne
        # configuration ne servent plus et feraient grossir le dict.
        for stale in [k for k in _orchestrators if k[0] == user_id and k != key]:
            del _orchestrators[stale]
    return orchestrator


# Au démarrage du pont (donc de l'application et du serveur MCP hébergé), la
# persistance des réglages de plugins est appliquée si l'environnement ne l'a
# pas déjà dit. L'appel est idempotent et sans effet quand aucun fichier
# ``pipeline_plugins.json`` n'existe ; une variable explicitement définie au
# lancement garde la priorité (voir ``apply_saved_pipeline_plugins``).
apply_saved_pipeline_plugins()
