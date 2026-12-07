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
