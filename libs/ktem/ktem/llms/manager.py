import logging
from typing import Optional, Type, overload

from ktem.utils.pool_prune import (
    prune_pool_entries,
    retire_pool_entries,
    retired_names,
)
from ktem.utils.pool_rename import apply_pool_renames, pool_renames, resolve_pool_name
from sqlalchemy import select
from sqlalchemy.orm import Session
from theflow.settings import settings as flowsettings
from theflow.utils.modules import deserialize, import_dotted_string

from kotaemon.llms import ChatLLM

from .db import LLMTable, engine
from .provider_bridge import sync_provider_models

logger = logging.getLogger(__name__)

# Rôles qui ont leur propre modèle par défaut (Resources → LLMs → View : une
# case « Set as default » par rôle). « chat » est aussi le défaut de tout
# composant sans modèle propre (Simple QA, ReAct, ReWOO…), d'où le repli des
# autres rôles sur celui-ci.
LLM_DEFAULT_ROLES = ("chat", "deep_research", "optimization")

#: Libellé de chaque rôle dans la colonne « default » du tableau.
LLM_DEFAULT_ROLE_LABELS = {
    "chat": "chat",
    "deep_research": "deep research",
    "optimization": "optimization",
}

#: Colonne de ``LLMTable`` qui porte l'indicateur de chaque rôle.
LLM_DEFAULT_COLUMNS = {
    "chat": "default",
    "deep_research": "default_deep_research",
    "optimization": "default_optimization",
}

# Libellés affichés dans le menu « LLM providers » (Resources → LLMs → Add) :
# le nom de classe seul (« LCGeminiChat », « ChatOpenAI »…) n'est pas parlant.
VENDOR_LABELS = {
    "ChatOpenAI": "OpenAI (API compatible)",
    "AzureChatOpenAI": "Azure OpenAI",
    "LCAnthropicChat": "Anthropic (Claude)",
    "LCGeminiChat": "Google (Gemini)",
    "LCCohereChat": "Cohere",
    "LCOllamaChat": "Ollama (local)",
    "LlamaCppChat": "LlamaCpp (local)",
    "Provider1OpenAICompatibleAPI1": "Provider 1 OpenAI compatible API 1",
    "Provider2OpenAICompatibleAPI2": "Provider 2 OpenAI compatible API 2",
    "Provider3OpenAICompatibleAPI3": "Provider 3 OpenAI compatible API 3",
}


def vendor_label(vendor: Type) -> str:
    """Libellé affiché d'un provider (nom de classe si non répertorié)."""
    return VENDOR_LABELS.get(vendor.__qualname__, vendor.__qualname__)


class LLMManager:
    """Represent a pool of models"""

    def __init__(self):
        self._models: dict[str, ChatLLM] = {}
        self._info: dict[str, dict] = {}
        self._default: str = ""
        self._defaults: dict[str, str] = {}
        self._vendors: list[Type] = []

        # renomme les entrées créées avant que leur nom ne devienne le nom
        # précis du modèle (flowsettings.KH_POOL_RENAMES)
        apply_pool_renames(LLMTable, pool_renames("llm"), engine)

        if hasattr(flowsettings, "KH_LLMS"):
            for name, model in flowsettings.KH_LLMS.items():
                with Session(engine) as session:
                    stmt = select(LLMTable).where(LLMTable.name == name)
                    result = session.execute(stmt)
                    if not result.first():
                        item = LLMTable(
                            name=name,
                            spec=model["spec"],
                            default=model.get("default", False),
                        )
                        session.add(item)
                        session.commit()

        # retire les entrées des **modèles retirés du catalogue** par leur
        # fournisseur (flowsettings.KH_POOL_RETIRED) : elles resteraient
        # proposées dans tous les menus pour échouer à chaque appel (404).
        # Avant l'élagage des clés vides : une entrée retirée peut avoir une
        # clé remplie, et c'est bien le modèle qui n'existe plus.
        retire_pool_entries(LLMTable, engine, retired_names("llm"))

        # retire les entrées des fournisseurs dont la clé API n'est pas
        # remplie (vide ou placeholder) : elles ne doivent pas apparaître
        # dans les possibilités (gemini, gpt… sans clé configurée)
        prune_pool_entries(LLMTable, engine)

        # ajoute les modèles du catalogue des fournisseurs configurés
        # (Settings → Provider settings) : ils manquent au pool, donc aux menus
        # de Resources et de l'onglet Search. Marque ses entrées et retire les
        # siennes quand un modèle disparaît du catalogue.
        try:
            sync_provider_models()
        except Exception as exc:  # noqa: BLE001 - le pool doit rester utilisable
            logger.warning("pont fournisseurs → pool inapplicable : %s", exc)

        self.load()
        self.load_vendors()

    def load(self):
        """Load the model pool from database"""
        self._models, self._info, self._default = {}, {}, ""
        self._defaults = {}
        with Session(engine) as session:
            stmt = select(LLMTable)
            items = session.execute(stmt)

            for (item,) in items:
                self._models[item.name] = deserialize(item.spec, safe=False)
                defaults = {
                    role: bool(getattr(item, column, False))
                    for role, column in LLM_DEFAULT_COLUMNS.items()
                }
                self._info[item.name] = {
                    "name": item.name,
                    "spec": item.spec,
                    "default": item.default,
                    "defaults": defaults,
                    "provider_settings": bool(
                        getattr(item, "provider_settings", False)
                    ),
                }
                for role, is_default in defaults.items():
                    if is_default:
                        self._defaults[role] = item.name
        self._default = self._defaults.get("chat", "")

    def load_vendors(self):
        from kotaemon.llms import (
            AzureChatOpenAI,
            ChatOpenAI,
            LCAnthropicChat,
            LCCohereChat,
            LCGeminiChat,
            LCOllamaChat,
            LlamaCppChat,
        )

        from .providers import (
            Provider1OpenAICompatibleAPI1,
            Provider2OpenAICompatibleAPI2,
            Provider3OpenAICompatibleAPI3,
        )

        self._vendors = [
            ChatOpenAI,
            AzureChatOpenAI,
            LCAnthropicChat,
            LCGeminiChat,
            LCCohereChat,
            LCOllamaChat,
            LlamaCppChat,
            # trois API OpenAI-compatibles distinctes (base_url + clé propres)
            Provider1OpenAICompatibleAPI1,
            Provider2OpenAICompatibleAPI2,
            Provider3OpenAICompatibleAPI3,
        ]

        for extra_vendor in getattr(flowsettings, "KH_LLM_EXTRA_VENDORS", []):
            self._vendors.append(import_dotted_string(extra_vendor, safe=False))

    def __getitem__(self, key: str) -> ChatLLM:
        """Get model by name"""
        return self._models[resolve_pool_name(key, "llm")]

    def __contains__(self, key: str) -> bool:
        """Check if model exists"""
        return resolve_pool_name(key, "llm") in self._models

    @overload
    def get(self, key: str, default: None) -> Optional[ChatLLM]:
        ...

    @overload
    def get(self, key: str, default: ChatLLM) -> ChatLLM:
        ...

    def get(self, key: str, default: Optional[ChatLLM] = None) -> Optional[ChatLLM]:
        """Get model by name with default value"""
        return self._models.get(resolve_pool_name(key, "llm"), default)

    def settings(self) -> dict:
        """Present model pools option for gradio"""
        return {
            "label": "LLM",
            "choices": list(self._models.keys()),
            "value": self.get_default_name(),
        }

    def options(self) -> dict:
        """Present a dict of models"""
        return self._models

    def get_random_name(self) -> str:
        """Get the name of random model

        Returns:
            str: random model name in the pool
        """
        import random

        if not self._models:
            raise ValueError("No models in pool")

        return random.choice(list(self._models.keys()))

    def get_default_name(self, role: str = "chat") -> str:
        """Get the name of the default model of a role

        In case the role has no default model, the chat model is used (it is
        the model of every component without a model of its own). In case
        there is no default model at all, choose a random model from the pool.
        In case there are multiple default models for the role, choose one of
        them.

        Args:
            role: one of ``LLM_DEFAULT_ROLES``.

        Returns:
            str: model name
        """
        if not self._models:
            raise ValueError("No models in pool")

        for candidate in (role, "chat"):
            name = self._defaults.get(candidate) or ""
            if name and name in self._models:
                return name

        return self.get_random_name()

    def default_names(self) -> dict[str, str]:
        """Résolution effective des trois rôles : rôle -> nom du modèle."""
        return {role: self.get_default_name(role) for role in LLM_DEFAULT_ROLES}

    def default_roles(self, name: str) -> list[str]:
        """Rôles dont ce modèle est le défaut (vide s'il ne l'est d'aucun)."""
        return [role for role in LLM_DEFAULT_ROLES if self._defaults.get(role) == name]

    def get_random(self) -> ChatLLM:
        """Get random model"""
        return self._models[self.get_random_name()]

    def get_default(self, role: str = "chat") -> ChatLLM:
        """Get the default model of a role

        In case the role has no default model, the chat model is used. In case
        there is no default model at all, choose a random model from the pool.

        Args:
            role: one of ``LLM_DEFAULT_ROLES``.

        Returns:
            ChatLLM: model
        """
        return self._models[self.get_default_name(role)]

    def info(self) -> dict:
        """List all models"""
        return self._info

    def add(
        self,
        name: str,
        spec: dict,
        default: bool = False,
        defaults: Optional[dict[str, bool]] = None,
    ):
        """Add a new model to the pool

        Args:
            name: pool name of the model.
            spec: model specification.
            default: shorthand for the ``chat`` role.
            defaults: per-role default flags (``LLM_DEFAULT_ROLES``); they win
                over ``default`` for the roles they name.
        """
        if not name:
            raise ValueError("Name must not be empty")

        flags = self._role_flags(default, defaults)
        try:
            with Session(engine) as session:

                if any(flags.values()):
                    # turn all models to non-default for these roles
                    self._clear_defaults(session, flags)

                item = LLMTable(
                    name=name,
                    spec=spec,
                    **{
                        column: bool(flags[role])
                        for role, column in LLM_DEFAULT_COLUMNS.items()
                    },
                )
                session.add(item)
                session.commit()
        except Exception as e:
            raise ValueError(f"Failed to add model {name}: {e}")

        self.load()

    def delete(self, name: str):
        """Delete a model from the pool"""
        try:
            with Session(engine) as session:
                item = session.query(LLMTable).filter_by(name=name).first()
                session.delete(item)
                session.commit()
        except Exception as e:
            raise ValueError(f"Failed to delete model {name}: {e}")

        self.load()

    def update(
        self,
        name: str,
        spec: dict,
        default: bool = False,
        new_name: str = "",
        defaults: Optional[dict[str, bool]] = None,
    ):
        """Update a model in the pool, optionally renaming it.

        ``default`` et ``defaults`` suivent la même règle que :meth:`add` : les
        drapeaux par rôle l'emportent sur le raccourci ``chat``.
        """
        if not name:
            raise ValueError("Name must not be empty")

        if new_name and new_name != name:
            # Check uniqueness before destructive delete
            if new_name in self._info:
                raise ValueError(
                    f"Model '{new_name}' already exists. Use a unique name."
                )
            self.delete(name)
            self.add(new_name, spec=spec, default=default, defaults=defaults)
            return

        flags = self._role_flags(default, defaults)
        try:
            with Session(engine) as session:

                if any(flags.values()):
                    # turn all models to non-default for these roles
                    self._clear_defaults(session, flags)

                item = session.query(LLMTable).filter_by(name=name).first()
                if not item:
                    raise ValueError(f"Model {name} not found")
                item.spec = spec
                for role, column in LLM_DEFAULT_COLUMNS.items():
                    if flags[role] is not None:
                        setattr(item, column, flags[role])
                session.commit()
        except Exception as e:
            raise ValueError(f"Failed to update model {name}: {e}")

        self.load()

    def _role_flags(
        self, default: bool, defaults: Optional[dict[str, bool]]
    ) -> dict[str, Optional[bool]]:
        """Drapeaux par rôle ; ``None`` laisse la valeur en base inchangée.

        ``default`` est le raccourci du rôle « chat » (compatibilité des
        appelants qui ne connaissent pas les rôles) ; ``defaults`` nomme les
        rôles explicitement et l'emporte sur lui.
        """
        flags: dict[str, Optional[bool]] = {role: None for role in LLM_DEFAULT_ROLES}
        if defaults is None:
            flags["chat"] = bool(default)
        for role, value in (defaults or {}).items():
            if role not in flags:
                raise ValueError(
                    f"Unknown default role {role} "
                    f"(expected one of {', '.join(LLM_DEFAULT_ROLES)})"
                )
            flags[role] = bool(value)
        return flags

    def _clear_defaults(self, session, flags: dict[str, Optional[bool]]):
        """Retire l'ancien défaut des rôles qu'on s'apprête à réattribuer.

        Le pool n'a qu'un défaut par rôle : poser le drapeau sur une entrée le
        retire des autres, dans la même transaction.
        """
        columns = {LLM_DEFAULT_COLUMNS[role]: False for role, on in flags.items() if on}
        if columns:
            session.query(LLMTable).update(columns)
            session.commit()

    def vendors(self) -> dict:
        """Return vendors as {libellé affiché: classe}"""
        return {vendor_label(vendor): vendor for vendor in self._vendors}

    def vendor_by_qualname(self, qualname: str) -> Type:
        """Provider class from its class name (last part of a spec __type__)."""
        for vendor in self._vendors:
            if vendor.__qualname__ == qualname:
                return vendor
        raise KeyError(f"Unknown LLM provider: {qualname}")


llms = LLMManager()
