"""Budget d'outils des agents MCP : défaut global, surcharge optimisation.

Aucun modèle ni service n'est appelé : le modèle est un script de tours qui
demande un outil tant qu'un outil lui est lié, puis conclut ; le serveur est un
faux serveur MCP. On vérifie que la boucle s'arrête après exactement le budget
de l'agent (6 par défaut, 14 pour l'agent d'optimisation), sans en changer le
contrat pour les autres.
"""

from __future__ import annotations

from types import SimpleNamespace

from brained_search.mcp_local import ToolSpec
from ktem.brained_search_tools import ChatToolbox
from ktem.reasoning import brained_agents as ba

from kotaemon.base import LLMInterface, SystemMessage

SETTINGS = {
    "reasoning.lang": "fr",
    "reasoning.options.agent_rapide.llm": "",
    "reasoning.options.agent_recherche_profonde.llm": "gpt-x",
    "reasoning.options.agent_optimisation.llm": "",
}

STATES = {"app": {"regen": False, "user_id": 7}, "app_ref": object()}

SPECS = (
    ToolSpec(
        name="fast_search",
        description="Quick Web and RAG extracts.",
        parameters={
            "type": "object",
            "properties": {"brief": {"type": "string"}},
            "required": ["brief"],
        },
    ),
)


class FakeServer:
    """Serveur MCP factice : publie ``SPECS`` et répond aux appels."""

    def __init__(self, specs=SPECS) -> None:
        self.specs = specs
        self.calls: list[tuple[str, dict]] = []

    async def list_tools(self):
        return [
            SimpleNamespace(
                name=spec.name,
                description=spec.description,
                inputSchema=spec.parameters,
            )
            for spec in self.specs
        ]

    async def call_tool(self, name, arguments):
        self.calls.append((name, dict(arguments or {})))
        return [SimpleNamespace(text='{"ok": true}')]


class ToolUntilAskedStopLLM:
    """Demande un outil tant qu'un outil est lié, puis répond en clair.

    La boucle lie des outils ``budget`` fois, puis fait un dernier tour sans
    outil : le modèle y répond avec ce qu'il a collecté, comme le contrat
    l'exige. Chaque tour lié demande « un outil de plus ».
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), "kwargs": dict(kwargs)})
        if kwargs.get("tools"):
            return LLMInterface(
                content="",
                additional_kwargs={
                    "tool_calls": [
                        {
                            "id": f"c{len(self.calls)}",
                            "type": "function",
                            "function": {"name": "fast_search", "arguments": "{}"},
                        }
                    ]
                },
            )
        return LLMInterface(content="The final answer.")


def agent_with(monkeypatch, cls, llm):
    """Branche le faux serveur et le modèle scripté sur l'agent."""
    server = FakeServer()
    monkeypatch.setattr(
        ba,
        "build_toolbox",
        lambda app, user_id, local=(): ChatToolbox(
            server=server, specs=SPECS, local=tuple(local)
        ),
    )
    monkeypatch.setattr(ba.llms, "get", lambda name, default=None: llm)
    monkeypatch.setattr(ba.llms, "get_default", lambda role="chat": llm)
    return cls.get_pipeline(SETTINGS, STATES), llm, server


def chat_text(pipeline):
    documents = list(pipeline.stream("question", "conv", []))
    return "".join(d.content for d in documents if d.channel == "chat" and d.content)


def bound_tool_turns(llm) -> int:
    """Tours où des outils étaient liés au modèle (appels exécutés)."""
    return sum(1 for entry in llm.calls if entry["kwargs"].get("tools"))


def test_budgets_are_exposed_on_constants_and_agents():
    assert ba.MAX_TOOL_STEPS == 6
    assert ba.OPTIMIZER_TOOL_BUDGET == 14
    assert ba.AgentOptimisationPipeline().tool_budget == 14
    assert ba.AgentPluginPipeline().tool_budget == 6


def test_default_agent_stops_after_exactly_six_tool_calls(monkeypatch):
    llm = ToolUntilAskedStopLLM()
    pipeline, llm, server = agent_with(monkeypatch, ba.AgentRapidePipeline, llm)
    assert pipeline.tool_budget == 6

    text = chat_text(pipeline)

    # 6 tours d'outils liés + 1 tour de conclusion sans outil ; une réponse a
    # été émise, pas un épuisement de budget
    assert bound_tool_turns(llm) == 6
    assert len(llm.calls) == 7
    assert len(server.calls) == 6
    assert text.startswith("The final answer.")
    assert "exhausted" not in text


def test_optimizer_agent_stops_after_exactly_fourteen_tool_calls(monkeypatch):
    llm = ToolUntilAskedStopLLM()
    pipeline, llm, server = agent_with(monkeypatch, ba.AgentOptimisationPipeline, llm)
    assert pipeline.tool_budget == 14

    text = chat_text(pipeline)

    # 14 tours d'outils liés + 1 tour de conclusion sans outil
    assert bound_tool_turns(llm) == 14
    assert len(llm.calls) == 15
    assert len(server.calls) == 14
    assert text.startswith("The final answer.")
    assert "exhausted" not in text


def test_optimizer_get_info_describes_changes_and_rollback():
    info = ba.AgentOptimisationPipeline.get_info()
    assert info["id"] == "agent_optimisation"
    assert "changes no setting" not in info["description"]
    assert "effective configuration" in info["description"]
    assert "backup" in info["description"]
    assert "rollback" in info["description"]


def test_fallback_prompt_reads_config_and_names_experiments():
    prompt = ba._FALLBACK_SYSTEM_PROMPT
    assert "effective_config" in prompt
    assert "experiment" in prompt
    assert "past_experiments" in prompt
    assert "cannot read the live configuration" not in prompt
    assert "cannot read the live" not in prompt
    # les outils réels sont nommés, sans outil « feedback »
    assert "feedback" not in prompt


# ---------------------------------------------------------------------------
# État de session : le bloc rappelé ne touche ni les budgets ni le chat
# ---------------------------------------------------------------------------
def _history(size: int = 3) -> list[tuple[str, str]]:
    return [(f"question {index}", f"réponse {index}") for index in range(size)]


def test_the_session_block_does_not_change_the_tool_budget(monkeypatch):
    """Un bloc système en plus, un seul, et exactement les mêmes tours d'outils."""
    llm = ToolUntilAskedStopLLM()
    pipeline, _, _ = agent_with(monkeypatch, ba.AgentOptimisationPipeline, llm)

    chat_text_with_history = "".join(
        document.content
        for document in pipeline.stream("question", "budget", _history())
        if document.channel == "chat" and document.content
    )

    assert bound_tool_turns(llm) == ba.OPTIMIZER_TOOL_BUDGET == 14
    assert len(llm.calls) == ba.OPTIMIZER_TOOL_BUDGET + 1
    for entry in llm.calls:
        systems = [
            item for item in entry["messages"] if isinstance(item, SystemMessage)
        ]
        assert len(systems) == 1
        assert "## Session state" in systems[0].content
    # le texte de chat porte la réponse puis le rappel d'appels, jamais l'état
    assert chat_text_with_history.startswith("The final answer.")
    assert "Session state" not in chat_text_with_history


def test_the_session_block_never_reaches_the_chat_channel(monkeypatch):
    """L'état est du contexte système : il ne s'affiche jamais dans la réponse."""
    llm = ToolUntilAskedStopLLM()
    pipeline, _, _ = agent_with(monkeypatch, ba.AgentRapidePipeline, llm)

    documents = list(pipeline.stream("question", "chat", _history()))

    chat = "".join(d.content for d in documents if d.channel == "chat" and d.content)
    info = "".join(d.content for d in documents if d.channel == "info" and d.content)
    assert chat.startswith("The final answer.")
    assert "Session state" not in chat
    assert "Session state" not in info
    assert bound_tool_turns(llm) == ba.MAX_TOOL_STEPS == 6
