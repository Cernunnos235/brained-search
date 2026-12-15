"""Suppression des entrées de pool dont la clé API n'est pas réellement remplie.

Le manager n'ajoute au pool que les entrées de ``flowsettings`` qui manquent
en base : il ne retire jamais rien, donc une entrée semée par une ancienne
version (clé vide ou valeur d'exemple « your-key » / « <YOUR_OPENAI_KEY> » du
.env.example) resterait dans le pool indéfiniment et apparaîtrait dans toutes
les possibilités (menus du chat, Resources, etc.) alors que le fournisseur
n'est pas configuré.

Seules les entrées dont la spec possède un champ « *api_key » vide ou
placeholder sont supprimées : les modèles locaux sans clé (Ollama, LlamaCpp,
ONNX…) n'ont pas de champ api_key et sont conservés.
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


def _placeholder_keys(extra: Iterable[str] = ()) -> set[str]:
    from theflow.settings import settings as flowsettings

    keys = set(getattr(flowsettings, "PLACEHOLDER_KEYS", set()) or set())
    return keys | set(extra)


def entry_has_no_api_key(spec, placeholder_keys: Optional[set[str]] = None) -> bool:
    """True si la spec a un champ « *api_key » mais qu'aucune clé n'y est remplie."""
    if not isinstance(spec, dict):
        return False
    key_fields = [k for k in spec if k.endswith("api_key")]
    if not key_fields:
        return False
    placeholders = (
        placeholder_keys if placeholder_keys is not None else _placeholder_keys()
    )
    for field in key_fields:
        value = str(spec.get(field) or "").strip()
        if value and value not in placeholders:
            return False
    return True


def retired_names(section: str) -> set[str]:
    """Noms de modèles retirés du catalogue par leur fournisseur (flowsettings)."""
    from theflow.settings import settings as flowsettings

    retired = getattr(flowsettings, "KH_POOL_RETIRED", {}) or {}
    return {str(name) for name in (retired.get(section) or ()) if str(name)}


def retire_pool_entries(table, engine, names: Iterable[str]) -> list[str]:
    """Supprime du pool les entrées des modèles que leur fournisseur ne sert plus.

    Une entrée de pool dont le modèle n'existe plus ne se voit pas : elle est
    proposée dans tous les menus, choisie une fois, puis échoue (404) à chaque
    appel. C'est donc au démarrage qu'elle part, comme les entrées sans clé.

    Si l'entrée retirée portait un rôle « par défaut », le drapeau passe à la
    première entrée restante : l'application ne se retrouve pas sans modèle par
    défaut par la seule disparition d'un modèle chez un fournisseur. Le
    remplacement est journalisé, jamais silencieux.
    """
    names = {str(name) for name in names if str(name)}
    if not names:
        return []
    removed: list[str] = []
    with Session(engine) as session:
        items = list(session.execute(select(table)).scalars())
        remaining = [item for item in items if item.name not in names]
        for item in items:
            if item.name not in names:
                continue
            removed.append(item.name)
            if remaining:
                for column in _default_columns(item):
                    if getattr(item, column, False) and not any(
                        getattr(other, column, False) for other in remaining
                    ):
                        setattr(remaining[0], column, True)
                        logger.info(
                            "modèle retiré : le rôle « %s » passe à « %s »",
                            column,
                            remaining[0].name,
                        )
            session.delete(item)
        if removed:
            session.commit()
    for name in removed:
        logger.info("entrée du pool supprimée (modèle retiré) : « %s »", name)
    return removed


def _default_columns(item) -> list[str]:
    """Colonnes « défaut » réellement présentes sur une entrée du pool."""
    return [
        column
        for column in ("default", "default_deep_research", "default_optimization")
        if hasattr(item, column)
    ]


def prune_pool_entries(
    table, engine, extra_placeholders: Iterable[str] = ()
) -> list[str]:
    """Supprime de la base les entrées de pool sans clé API réelle.

    Retourne la liste des noms supprimés (idempotent : au second démarrage il
    ne reste rien à supprimer).
    """
    placeholders = _placeholder_keys(extra_placeholders)
    removed: list[str] = []
    with Session(engine) as session:
        for (item,) in session.execute(select(table)):
            if entry_has_no_api_key(item.spec, placeholders):
                removed.append(item.name)
                session.delete(item)
        if removed:
            session.commit()
    for name in removed:
        logger.info("entrée du pool supprimée (clé API non renseignée) : « %s »", name)
    return removed
