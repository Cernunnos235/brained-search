"""Pont « Settings → Provider settings » → pool ktem.

Les modèles du catalogue d'un fournisseur **configuré** (sa variable de clé est
posée dans l'environnement) deviennent des entrées du pool ``llm_table`` : ils
apparaissent alors dans Resources → LLMs → View et dans les menus de l'onglet
Search, qui listent le pool. Le semis de ``flowsettings.KH_LLMS`` reste la seule
source des entrées **par défaut** : le pont n'ajoute que ce qui manque et
marque ses entrées (colonne booléenne ``provider_settings``), pour que la vue
puisse les distinguer (« Added » / « Seeded ») et les retirer quand le modèle
disparaît du catalogue.

Deux appelants, un seul comportement :

- le démarrage (``ktem.llms.manager.LLMManager``), juste après le semis, les
  renommages et l'élagage ;
- ``pages/providers_settings._save_models``, après l'écriture de
  ``providers.json`` (un enregistrement prend donc effet sans redémarrage).

La clé d'API n'est jamais lue dans le fichier : elle vient de l'environnement
au moment du pont, comme pour le semis (une spec du pool la porte, c'est ce que
``flowsettings`` fait déjà). Fichier de surcharges absent, illisible ou
invalide : avertissement puis pool inchangé, jamais d'exception.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Optional

from brained_search.llm_providers import load_providers, providers_path
from ktem.utils.pool_prune import entry_has_no_api_key
from ktem.utils.provider_env import provider_environment
from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import LLMTable, engine

logger = logging.getLogger(__name__)

#: Colonne de provenance des entrées créées par ce pont.
ORIGIN_COLUMN = "provider_settings"

#: Type de spec construit pour un fournisseur OpenAI-compatible.
OPENAI_COMPATIBLE_TYPE = "kotaemon.llms.ChatOpenAI"

#: Délai client des modèles ajoutés (le pool en utilise 30 à 60 s ; la cascade
#: de la recherche plafonne de toute façon chaque tentative).
MODEL_TIMEOUT_S = 60


def _normalise(base_url: Any) -> str:
    """Comparaison d'URL de base : sans espace, sans « / » final, minuscules."""
    return str(base_url or "").strip().rstrip("/").lower()


def _spec_model(spec: Any) -> str:
    """Identifiant de modèle porté par une spec du pool (``""`` sinon)."""
    return str((spec or {}).get("model") or "").strip() if isinstance(spec, dict) else ""


def _spec_base_url(spec: Any) -> str:
    """URL de base portée par une spec du pool (``""`` sinon)."""
    return str((spec or {}).get("base_url") or "") if isinstance(spec, dict) else ""


def _pool_name(model_id: str, label: str, taken: set[str]) -> str:
    """Nom d'une entrée ajoutée, selon la convention du pool.

    Le nom est l'identifiant du modèle (comme ``flowsettings._p``) ; si un même
    identifiant est déjà pris par un autre fournisseur, le libellé est ajouté
    entre parenthèses (« glm-5.3-flash (Ollama Cloud) »), puis un numéro.
    """
    if model_id not in taken:
        return model_id
    base = f"{model_id} ({label})" if label else model_id
    candidate = base
    index = 2
    while candidate in taken:
        candidate = f"{base} {index}"
        index += 1
    return candidate


def _catalog(path: Optional[str | Path], environ: Optional[Mapping[str, str]]) -> Any:
    """Catalogue résolu, ou ``None`` si ``providers.json`` existe et est invalide.

    ``load_providers`` retombe silencieusement sur le catalogue du code quand le
    fichier est illisible ; ce pont préfère ne rien changer dans ce cas (le
    fichier peut être en cours d'écriture ou édité à la main).
    """
    file_path = Path(path) if path is not None else providers_path()
    try:
        json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        logger.warning(
            "surcharges de fournisseurs illisibles (%s), pool inchangé : %s",
            file_path,
            exc,
        )
        return None
    try:
        return load_providers(path=path, environ=environ)
    except Exception as exc:  # noqa: BLE001 - un catalogue cassé ne bloque rien
        logger.warning("catalogue des fournisseurs illisible, pool inchangé : %s", exc)
        return None


def _wanted_models(
    entries: Mapping[str, Mapping[str, Any]],
    environ: Mapping[str, str],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[str]]:
    """Modèles à garantir dans le pool, et fournisseurs écartés.

    Clé ``(identifiant de modèle, base URL normalisée)`` : deux fournisseurs qui
    servent le même modèle restent deux entrées distinctes, une entrée semée et
    le même modèle du catalogue restent une seule entrée.
    """
    wanted: dict[tuple[str, str], dict[str, Any]] = {}
    skipped: list[str] = []
    for provider_id, entry in entries.items():
        if not entry.get("configured"):
            continue
        if str(entry.get("api") or "") != "openai":
            # ChatOpenAI ne sait pas parler aux API Anthropic / Google natives
            skipped.append(provider_id)
            continue
        base_url = str(entry.get("base_url") or "").strip()
        key_var = str(entry.get("api_key_env") or "")
        api_key = str(environ.get(key_var) or "") if key_var else ""
        label = str(entry.get("label") or provider_id)
        for model in entry.get("models") or []:
            if not isinstance(model, Mapping):
                continue
            model_id = str(model.get("id") or "").strip()
            if not model_id:
                continue
            spec = {
                "__type__": OPENAI_COMPATIBLE_TYPE,
                "base_url": base_url,
                "model": model_id,
                "api_key": api_key,
                "timeout": MODEL_TIMEOUT_S,
            }
            # même règle que l'élagage : pas de clé réelle, pas d'entrée
            if entry_has_no_api_key(spec):
                continue
            wanted[(model_id, _normalise(base_url))] = {
                "provider": provider_id,
                "label": label,
                "spec": spec,
            }
    return wanted, skipped


def sync_provider_models(
    table: Any = None,
    db_engine: Any = None,
    *,
    providers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    environ: Optional[Mapping[str, str]] = None,
    path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Aligne le pool sur les modèles des fournisseurs configurés.

    Ajoute les modèles manquants (``provider_settings = True``) et retire les
    entrées pontées dont le modèle a quitté le catalogue — via
    :func:`ktem.utils.pool_prune.retire_pool_entries`, donc sans perdre un rôle
    « par défaut » (il passe à la première entrée restante). Idempotent : un
    second appel ne change rien. Ne touche jamais une entrée semée.

    Args:
        table: table du pool (défaut : ``LLMTable``).
        db_engine: moteur de la base (défaut : celui de l'application).
        providers: catalogue déjà résolu (sinon lu via ``path``/l'environnement).
        environ: variables lues pour les clés (défaut : ``os.environ`` **et**
            le fichier ``.env``, comme ``flowsettings``).
        path: chemin de ``providers.json`` (défaut : ``providers_path()``).

    Returns:
        ``{"added": [...], "removed": [...], "kept": n, "skipped": [...]}`` —
        noms d'entrées, nombre de modèles déjà présents, fournisseurs écartés.
    """
    table = LLMTable if table is None else table
    db_engine = engine if db_engine is None else db_engine
    env = provider_environment() if environ is None else environ
    summary: dict[str, Any] = {"added": [], "removed": [], "kept": 0, "skipped": []}

    entries = providers if providers is not None else _catalog(path, env)
    if entries is None:
        return summary
    if not any(entry.get("configured") for entry in entries.values()):
        # aucune clé : ne rien purger (une installation sans clé garde son pool)
        logger.debug("pont fournisseurs → pool : aucun fournisseur configuré")
        return summary

    wanted, skipped = _wanted_models(entries, env)
    summary["skipped"] = skipped

    with Session(db_engine) as session:
        items = list(session.execute(select(table)).scalars())
        known = {
            (_spec_model(item.spec), _normalise(_spec_base_url(item.spec))) for item in items
        }
        taken = {item.name for item in items}
        for (model_id, _base), info in wanted.items():
            if (model_id, _base) in known:
                summary["kept"] += 1
                continue
            name = _pool_name(model_id, info["label"], taken)
            session.add(table(name=name, spec=info["spec"], **{ORIGIN_COLUMN: True}))
            taken.add(name)
            known.add((model_id, _base))
            summary["added"].append(name)
        stale = [
            item.name
            for item in items
            if getattr(item, ORIGIN_COLUMN, False)
            and (_spec_model(item.spec), _normalise(_spec_base_url(item.spec))) not in wanted
        ]
        session.commit()

    if stale:
        # retire_pool_entries gère les rôles « par défaut » et journalise
        from ktem.utils.pool_prune import retire_pool_entries

        summary["removed"] = retire_pool_entries(table, db_engine, stale)

    if summary["added"] or summary["removed"]:
        logger.info(
            "pont fournisseurs → pool : %d ajout(s), %d retrait(s), %d déjà présent(s)",
            len(summary["added"]),
            len(summary["removed"]),
            summary["kept"],
        )
    else:
        logger.debug(
            "pont fournisseurs → pool : rien à faire (%d modèle(s) déjà présent(s))",
            summary["kept"],
        )
    return summary


__all__ = ["ORIGIN_COLUMN", "sync_provider_models"]
