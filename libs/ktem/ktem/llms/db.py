from typing import Type

from ktem.db.engine import engine
from ktem.utils.pool_columns import ensure_boolean_columns
from sqlalchemy import JSON, Boolean, Column, String
from sqlalchemy.orm import DeclarativeBase
from theflow.settings import settings as flowsettings
from theflow.utils.modules import import_dotted_string


class Base(DeclarativeBase):
    pass


class BaseLLMTable(Base):
    """Base table to store language model

    ``default`` est le modèle du chat (agent « Chat agent with quick search »)
    et de tout composant qui n'a pas de modèle propre (Simple QA, ReAct…).
    Les deux autres colonnes portent le défaut de l'agent de recherche
    profonde et celui de l'agent d'optimisation, qui n'ont pas besoin du même
    modèle : un agent conversationnel rapide et un agent de synthèse longue
    n'ont pas le même arbitrage latence/qualité.
    """

    __abstract__ = True

    name = Column(String, primary_key=True, unique=True)
    spec = Column(JSON, default={})
    default = Column(Boolean, default=False)
    default_deep_research = Column(Boolean, default=False)
    default_optimization = Column(Boolean, default=False)


_base_llm: Type[BaseLLMTable] = (
    import_dotted_string(flowsettings.KH_TABLE_LLM, safe=False)
    if hasattr(flowsettings, "KH_TABLE_LLM")
    else BaseLLMTable
)


class LLMTable(_base_llm):  # type: ignore
    __tablename__ = "llm_table"


if not getattr(flowsettings, "KH_ENABLE_ALEMBIC", False):
    LLMTable.metadata.create_all(engine)

# create_all ne modifie pas une table existante : une base créée avant les
# rôles de défaut reçoit ici les deux colonnes manquantes (idempotent).
ensure_boolean_columns(
    LLMTable, engine, ("default_deep_research", "default_optimization")
)
