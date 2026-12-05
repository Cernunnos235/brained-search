"""Renommage des entrées de pool vers le nom précis du modèle.

Le nom de chaque entrée du pool (``flowsettings.KH_LLMS`` etc.) est le nom
précis du modèle : c'est ce nom qui s'affiche dans tous les menus. Les
installations créées avant cette convention conservent des entrées portant
un ancien nom de fournisseur (« openai », « google », « nemotron »…) : elles
sont renommées automatiquement au démarrage via ``flowsettings.KH_POOL_RENAMES``,
sans suppression ni perte des réglages (le drapeau « default » est conservé).
"""

from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


def pool_renames(section: str) -> dict[str, str]:
    """La carte de renommage d'une section du pool (« llm », « embedding »…)."""
    from theflow.settings import settings as flowsettings

    renames = getattr(flowsettings, "KH_POOL_RENAMES", {}) or {}
    return dict(renames.get(section, {}) or {})


def resolve_pool_name(name: Optional[str], section: str) -> Optional[str]:
    """Un ancien nom du pool reste accepté : il est traduit vers le nom précis.

    Un nom absent de la carte, vide, ou déjà précis est retourné tel quel.
    """
    if not name:
        return name
    return pool_renames(section).get(name, name)


def apply_pool_renames(table, renames: dict[str, str], engine) -> None:
    """Renomme dans la base les anciennes entrées du pool (idempotent).

    ``renames`` : ancien nom -> nom précis du modèle. Une cible vide, déjà
    présente, ou égale à l'ancien nom est ignorée : aucune entrée n'est
    écrasée ni supprimée, et le renommage ne fait rien au second démarrage.
    """
    if not renames:
        return

    with Session(engine) as session:
        existing = {row for (row,) in session.execute(select(table.name))}

    for old_name, new_name in renames.items():
        new_name = (new_name or "").strip()
        if not new_name or old_name == new_name or old_name not in existing:
            continue
        if new_name in existing:
            logger.warning(
                "renommage du pool ignoré : « %s » existe déjà (ancien nom « %s »)",
                new_name,
                old_name,
            )
            continue
        with Session(engine) as session:
            row = session.execute(select(table).where(table.name == old_name)).first()
            if row is None:  # renommé entre-temps (processus concurrent)
                continue
            row[0].name = new_name
            session.commit()
        existing.discard(old_name)
        existing.add(new_name)
        logger.info("entrée du pool renommée : « %s » → « %s »", old_name, new_name)
