"""Ajout des colonnes de pool apparues après la création de la base.

Les tables de pool (``llm_table``…) sont créées par ``metadata.create_all``,
qui ne touche jamais une table existante : une base créée par une version
antérieure garderait donc l'ancien schéma et toute lecture de la nouvelle
colonne échouerait. ``ensure_boolean_columns`` ajoute les colonnes manquantes
en ``ALTER TABLE`` (SQLite, PostgreSQL et MySQL comprennent ``BOOLEAN DEFAULT
FALSE``), de façon idempotente : au démarrage suivant il n'y a plus rien à
faire.

Les valeurs existantes prennent ``FALSE`` : une installation antérieure garde
son réglage « défaut » historique et les nouveaux rôles démarrent sans modèle
propre, ce qui les fait suivre le rôle de repli.
"""

from __future__ import annotations

import logging
from typing import Iterable

from sqlalchemy import inspect, text

logger = logging.getLogger(__name__)


def ensure_boolean_columns(table, engine, columns: Iterable[str]) -> list[str]:
    """Ajoute les colonnes booléennes absentes de ``table``.

    Args:
        table: table SQLAlchemy dont ``__tablename__`` donne le nom réel.
        engine: moteur de la base à migrer.
        columns: noms des colonnes à garantir.

    Returns:
        Les colonnes réellement ajoutées (vide si le schéma était à jour).
    """
    table_name = getattr(table, "__tablename__", "")
    if not table_name:
        return []

    inspector = inspect(engine)
    if table_name not in inspector.get_table_names():
        return []

    preparer = engine.dialect.identifier_preparer
    existing = {column["name"] for column in inspector.get_columns(table_name)}
    added: list[str] = []
    for name in columns:
        if name in existing:
            continue
        with engine.begin() as connection:
            connection.execute(
                text(
                    f"ALTER TABLE {preparer.quote(table_name)} "
                    f"ADD COLUMN {preparer.quote(name)} BOOLEAN DEFAULT FALSE"
                )
            )
        added.append(name)
    if added:
        logger.info("colonnes ajoutées à %s : %s", table_name, ", ".join(added))
    return added
