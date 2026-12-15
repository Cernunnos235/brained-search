"""Tests des trois agents Brained Search de l'onglet CHAT.

Aucun modèle ni service n'est appelé : la surface d'outils est un faux serveur
MCP (mêmes ``ToolSpec`` que l'endpoint) et le modèle est un script de tours. On
vérifie le câblage — surface -> appels d'outils -> messages -> réponse — et
l'absence de contexte injecté, qui est la condition de la parité avec un client
MCP externe.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from brained_search.config import BrainedSearchConfig
from brained_search.mcp_local import ToolSpec
from brained_search.mcp_server import create_server
from brained_search.models import Claim, Passage, SearchResult, Trace
from ktem.brained_search_tools import ChatToolbox, LocalTool
from ktem.reasoning import brained_agents as ba
from ktem.utils import plugins as plugins_api

from kotaemon.base import LLMInterface, SystemMessage, ToolMessage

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
    ToolSpec(
        name="rag_search",
        description="Search the indexed documents.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    ),
    ToolSpec(
        name="get_source",
        description="Read one passage in full.",
        parameters={
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    ),
)


def fake_result() -> SearchResult:
    return SearchResult(
        search_id="abc123",
        answer="Le délai par défaut est de 8 s [w1].",
        claims=[
            Claim(
                text="Le délai par défaut est de 8 s",
                evidence=["w1"],
                verified=True,
            )
        ],
        passages=[
            Passage(
                id="w1",
                kind="web",
                text="SEARXNG_TIMEOUT_S vaut 8 secondes par défaut.",
                source="https://example.org/searxng",
                url="https://example.org/searxng",
                title="Réglages SearXNG",
                date="2026-11-01",
            )
        ],
        missing=["Aucune valeur propre à cette instance."],
        trace=Trace(queries=["délai SearXNG"], duration_s=1.5, stages={"web": 0.4}),
    )


class _SearchOrchestrator:
    """Orchestrateur minimal pour `create_server` (aucun réseau)."""

    def __init__(self) -> None:
        self.config = BrainedSearchConfig()
        self.last_passages: dict = {}

    async def research(self, request):
        return fake_result()

    async def research_raw(self, request):
        return fake_result()


class FakeServer:
    """Serveur MCP factice : publie ``SPECS`` et joue les charges utiles."""

    def __init__(self, payloads: dict | None = None, specs=SPECS) -> None:
        self.specs = specs
        self.payloads = payloads or {}
        self.records: list[tuple[str, dict]] = []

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
        self.records.append((name, dict(arguments or {})))
        if name not in self.payloads:
            raise RuntimeError(f"Unknown tool: {name}")
        return [SimpleNamespace(text=self.payloads[name])]


class ScriptedLLM:
    """Modèle scripté : chaque tour est un dict ``tools``/``text``."""

    def __init__(self, turns: list[dict | Exception]) -> None:
        self.turns = list(turns)
        self.calls: list[dict] = []

    def __call__(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), "kwargs": dict(kwargs)})
        if not self.turns:
            raise AssertionError("tour de modèle non prévu")
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return LLMInterface(
            content=turn.get("text", ""),
            additional_kwargs={"tool_calls": turn.get("tool_calls", [])},
        )


def tool_call(name: str, arguments: dict, call_id: str = "c1") -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def install(
    monkeypatch, server: FakeServer, llm: ScriptedLLM, specs=SPECS
) -> ChatToolbox:
    """Branche le faux serveur et le modèle scripté sur les agents."""
    toolbox = ChatToolbox(server=server, specs=specs)
    monkeypatch.setattr(
        ba,
        "build_toolbox",
        lambda app, user_id, local=(): ChatToolbox(
            server=server, specs=specs, local=tuple(local)
        ),
    )
    monkeypatch.setattr(ba.llms, "get", lambda name, default=None: llm)
    return toolbox


def collect(pipeline, message: str = "Quel est le délai SearXNG ?"):
    documents = list(pipeline.stream(message, "conv", []))
    chat = "".join(d.content for d in documents if d.channel == "chat")
    info = "".join(d.content for d in documents if d.channel == "info" and d.content)
    return chat, info, documents


def test_build_toolbox_takes_the_endpoint_surface(monkeypatch):
    """La boîte à outils vient du serveur MCP, sans surface redéclarée."""
    server = create_server(_SearchOrchestrator())
    monkeypatch.setattr(
        "ktem.mcp.server.build_mcp_server", lambda app, user_id=None: server
    )

    toolbox = ba.build_toolbox(object(), 7)
    published = asyncio.run(server.list_tools())

    assert toolbox.names == tuple(tool.name for tool in published)
    assert "fast_search" in toolbox.names


def test_agent_runs_on_the_real_mcp_server(monkeypatch):
    """Bout en bout : schémas du serveur, appel réel, résultat renvoyé au modèle."""
    server = create_server(_SearchOrchestrator())
    monkeypatch.setattr(
        "ktem.mcp.server.build_mcp_server", lambda app, user_id=None: server
    )
    llm = ScriptedLLM(
        [
            {"tool_calls": [tool_call("settings", {})]},
            {"text": "Catégories listées."},
        ]
    )
    monkeypatch.setattr(ba.llms, "get", lambda name, default=None: llm)

    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, STATES)
    chat, info, _ = collect(pipeline, "Quelles catégories puis-je demander ?")

    published = [tool.name for tool in asyncio.run(server.list_tools())]
    assert [tool["function"]["name"] for tool in llm.calls[0]["kwargs"]["tools"]] == (
        published
    )

    payload = json.loads(llm.calls[1]["messages"][-1].text)
    # deux vocabulaires distincts depuis la séparation des catégories : les
    # valeurs admises par `category` d'un groupe, et les catégories SearXNG
    assert payload["search_categories"]
    assert payload["searxng_categories"]
    assert chat.startswith("Catégories listées.")
    assert "settings" in info


def test_agent_calls_the_mcp_tool_then_answers(monkeypatch):
    server = FakeServer({"fast_search": fake_result().model_dump_json()})
    llm = ScriptedLLM(
        [
            {"tool_calls": [tool_call("fast_search", {"brief": "délai SearXNG"})]},
            {"text": "Le délai par défaut est de 8 s [w1]."},
        ]
    )
    toolbox = install(monkeypatch, server, llm)

    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, STATES)
    chat, info, _ = collect(pipeline)

    # la surface transmise au modèle est celle du serveur, ni plus ni moins
    first = llm.calls[0]["kwargs"]
    assert [tool["function"]["name"] for tool in first["tools"]] == list(toolbox.names)
    assert first["tools_pydantic"] == first["tools"]
    for tool in first["tools"]:
        assert tool["type"] == "function"
        assert tool["function"]["parameters"]

    # aucun contexte n'est injecté : le prompt ne porte que la consigne
    system = llm.calls[0]["messages"][0].text
    assert "MCP tools" in system
    assert "<context>" not in system
    assert "Answer in French" in system

    # l'outil est appelé avec les arguments du modèle
    assert server.records == [("fast_search", {"brief": "délai SearXNG"})]

    # le résultat revient au modèle comme message `tool` du même appel
    second = llm.calls[1]["messages"]
    assert isinstance(second[-1], ToolMessage)
    assert second[-1].tool_call_id == "c1"
    assert json.loads(second[-1].text)["answer"].startswith("Le délai")
    echoed = second[-2].additional_kwargs["tool_calls"][0]
    assert echoed["function"]["name"] == "fast_search"

    assert chat.startswith("Le délai par défaut est de 8 s")
    assert "1 MCP tool call(s)" in chat
    assert "fast_search" in info
    assert "https://example.org/searxng" in info
    assert "Claims" not in info  # l'agent rapide reste concis


def test_deep_agent_shows_claims_and_trace(monkeypatch):
    server = FakeServer({"deep_brained_search": fake_result().model_dump_json()})
    llm = ScriptedLLM(
        [
            {"tool_calls": [tool_call("deep_brained_search", {"brief": "délai"})]},
            {"text": "Réponse profonde."},
        ]
    )
    install(monkeypatch, server, llm)

    pipeline = ba.AgentRechercheProfondePipeline.get_pipeline(SETTINGS, STATES)
    chat, info, _ = collect(pipeline)

    assert chat.startswith("Réponse profonde.")
    assert "Claims" in info
    assert "Missing information" in info
    assert "Trace" in info
    assert "abc123" in info


def test_plugin_output_shows_beside_the_answer(monkeypatch):
    """Une sortie de plugin « output » a son bloc replié, rien dans la réponse."""
    result = SearchResult(
        search_id="plugin1",
        answer="Le délai par défaut est de 8 s.",
        plugin_results={
            "demo_echo": {
                "title": "demo_echo — écho de la recherche",
                "summary": "Note de démonstration",
                "items": [{"title": "piste searxng", "snippet": "délai par défaut"}],
            }
        },
    )
    server = FakeServer({"fast_search": result.model_dump_json()})
    llm = ScriptedLLM(
        [
            {"tool_calls": [tool_call("fast_search", {"brief": "délai SearXNG"})]},
            {"text": "Le délai par défaut est de 8 s."},
        ]
    )
    install(monkeypatch, server, llm)

    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, STATES)
    chat, info, _ = collect(pipeline)

    # un bloc replié par plugin, avec sa mention de provenance
    assert info.count("<details") >= 2  # sources + plugin
    assert "Plugin results demo_echo" in info
    assert "demo_echo — écho de la recherche" in info
    assert "piste searxng" in info
    assert "not part of the synthesis" in info
    # l'agent rapide reste concis : les détails de la synthèse restent cachés
    assert "Claims" not in info
    # jamais dans la réponse, ni dans le chat, ni dans le champ answer
    assert "demo_echo" not in chat
    assert "piste searxng" not in chat
    assert "demo_echo" not in result.answer
    assert "Note de démonstration" not in result.answer


def test_agent_answers_without_calling_a_tool(monkeypatch):
    server = FakeServer()
    llm = ScriptedLLM([{"text": "Bonjour !"}])
    install(monkeypatch, server, llm)

    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, STATES)
    chat, info, _ = collect(pipeline, "bonjour")

    assert server.records == []
    assert chat == "Bonjour !"  # pas de pied « appels d'outils » sans appel
    assert "No tool call" in info


def test_tool_errors_are_returned_to_the_model(monkeypatch):
    server = FakeServer()  # aucun outil connu : tout appel échoue
    llm = ScriptedLLM(
        [
            {"tool_calls": [tool_call("does_not_exist", {})]},
            {"text": "Je n'ai pas pu interroger cet outil."},
        ]
    )
    install(monkeypatch, server, llm)

    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, STATES)
    chat, info, _ = collect(pipeline)

    assert "Unknown tool" in info
    assert "Tool error" in info
    assert "Unknown tool" in llm.calls[1]["messages"][-1].text
    assert chat.startswith("Je n'ai pas pu interroger cet outil.")


def test_model_without_tool_support_is_an_explicit_error(monkeypatch):
    server = FakeServer()
    llm = ScriptedLLM([RuntimeError("tools are not supported by this model")])
    install(monkeypatch, server, llm)

    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, STATES)
    chat, info, _ = collect(pipeline)

    assert chat.startswith("❌")
    assert "tools are not supported" in chat
    assert "function calling" in info
    assert server.records == [], "aucun repli interne ne doit lancer une recherche"


def test_empty_tool_selection_is_refused(monkeypatch):
    server = FakeServer(specs=())
    llm = ScriptedLLM([])
    install(monkeypatch, server, llm, specs=())

    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, STATES)
    chat, _, _ = collect(pipeline)

    assert chat.startswith("❌")
    assert "No MCP tool is exposed" in chat
    assert llm.calls == []


def test_normalise_tool_calls_accepts_both_formats():
    calls = ba.normalise_tool_calls(
        [
            {
                "id": "a",
                "function": {"name": "fast_search", "arguments": '{"brief": "b"}'},
            },
            {"name": "rag_search", "args": {"query": "q"}, "id": "b"},
            {"id": "c"},  # sans nom : ignoré
        ]
    )

    assert [call.name for call in calls] == ["fast_search", "rag_search"]
    assert calls[0].arguments == {"brief": "b"}
    assert calls[1].arguments == {"query": "q"}
    assert calls[0].raw == {
        "id": "a",
        "type": "function",
        "function": {"name": "fast_search", "arguments": '{"brief": "b"}'},
    }


def test_llm_tool_turn_binds_tools_and_releases_them_at_the_end():
    class SpyLLM:
        def __init__(self) -> None:
            self.kwargs: list[dict] = []

        def __call__(self, messages, **kwargs):
            self.kwargs.append(kwargs)
            return LLMInterface(content="ok", additional_kwargs={})

    spy = SpyLLM()
    tools = [{"type": "function", "function": {"name": "fast_search"}}]

    text, calls = ba.llm_tool_turn(spy, [], tools)
    assert spy.kwargs[0]["tools"] == tools
    assert spy.kwargs[0]["tool_choice"] == "auto"
    assert spy.kwargs[0]["tools_pydantic"] == tools
    assert (text, calls) == ("ok", [])

    # dernier tour : plus d'outils liés, le modèle doit conclure
    ba.llm_tool_turn(spy, [], [])
    assert spy.kwargs[1] == {}


def test_parse_search_result_ignores_other_payloads():
    assert ba.parse_search_result(fake_result().model_dump_json()) is not None
    assert ba.parse_search_result(json.dumps({"query": "x", "hits": []})) is None
    assert ba.parse_search_result("pas du JSON") is None


def test_optimizer_prompt_comes_from_the_repository():
    prompt = ba.optimizer_system_prompt()

    assert "optimization agent" in prompt.lower()
    assert "MCP tools" in prompt
    assert (
        "<context>" not in prompt
    ), "le prompt ne doit plus décrire un contexte injecté"
    assert ba.project_root() is not None


def test_each_agent_is_selectable_and_unique():
    classes = (
        ba.AgentRapidePipeline,
        ba.AgentRechercheProfondePipeline,
        ba.AgentOptimisationPipeline,
        ba.AgentPluginPipeline,
    )
    ids = [cls.get_info()["id"] for cls in classes]
    assert ids == [
        "agent_rapide",
        "agent_recherche_profonde",
        "agent_optimisation",
        "agent_plugin",
    ]
    assert len(set(ids)) == 4
    for cls in classes:
        info = cls.get_info()
        assert info["name"] and info["description"]
        assert "." not in info["id"], "un identifiant sert de clé de réglage"
        # seul le modèle est réglable : aucun réglage ne contourne la surface MCP
        assert set(cls.get_user_settings()) == {"llm"}
        pipeline = cls.get_pipeline(SETTINGS, STATES)
        assert pipeline.app is STATES["app_ref"]
        assert pipeline.user_id == 7


def test_search_agents_name_their_preferred_tool():
    fast = ba.AgentRapidePipeline.get_pipeline(SETTINGS, STATES)
    deep = ba.AgentRechercheProfondePipeline.get_pipeline(SETTINGS, STATES)

    assert "fast_search" in fast._system_prompt()
    assert "deep_brained_search" in deep._system_prompt()
    assert "settings" in fast._system_prompt()


# ---------------------------------------------------------------------------
# Runs sauvegardés (agent d'optimisation) et brouillons (agent plugin)
# ---------------------------------------------------------------------------
@pytest.fixture
def saves_directory(tmp_path, monkeypatch):
    """Dossier des sauvegardes isolé, comme le fait ``BRAINED_SAVES_DIR``."""
    from theflow.settings import settings as flowsettings

    directory = tmp_path / "saves"
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(directory))
    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path / "app_data"))
    return directory


def test_a_run_goes_round_the_whole_cycle(saves_directory):
    ba.save_run("run-1", {"objective": "mesurer", "metrics": {"mrr": 0.4}})
    ba.save_run("run-2", {"objective": "mesurer", "metrics": {"mrr": 0.5}})

    rows = ba.list_runs()
    assert [row["name"] for row in rows] == ["run-2", "run-1"]
    assert (saves_directory / "optimization" / "run-1.json").is_file()

    loaded = ba.load_run("run-1")
    assert loaded["kind"] == "optimization"
    assert loaded["payload"]["metrics"] == {"mrr": 0.4}

    diff = ba.compare_runs("run-1", "run-2")
    assert diff["a"] == "run-1" and diff["b"] == "run-2"
    assert diff["changed"] == {"metrics.mrr": {"a": 0.4, "b": 0.5}}
    assert "moins" not in diff["summary_md"]
    assert diff["summary_md"]

    # la suppression exige le nom répété : un nom qui ne correspond pas ne
    # supprime rien
    with pytest.raises(Exception, match="not confirmed"):
        ba.delete_run("run-2")
    assert [row["name"] for row in ba.list_runs()] == ["run-2", "run-1"]

    removed = ba.delete_run("run-2", confirm_name="run-2")
    assert removed["deleted"] == "run-2"
    # le fichier est déplacé, pas effacé : la suppression est réversible
    assert Path(removed["trash"]).is_file()
    assert Path(removed["trash"]).parent.name == "deleted"
    assert "restore" in removed
    assert [row["name"] for row in ba.list_runs()] == ["run-1"]
    with pytest.raises(Exception, match="not found"):
        ba.load_run("run-2")


def test_a_run_is_never_overwritten_without_a_confirmation(saves_directory):
    ba.save_run("run-1", {"objective": "premier"})

    with pytest.raises(Exception, match="already exists"):
        ba.save_run("run-1", {"objective": "second"})
    assert ba.load_run("run-1")["payload"]["objective"] == "premier"

    ba.save_run("run-1", {"objective": "second"}, overwrite=True)
    assert ba.load_run("run-1")["payload"]["objective"] == "second"


def test_the_optimizer_agent_exposes_the_run_tools(saves_directory):
    pipeline = ba.AgentOptimisationPipeline.get_pipeline(SETTINGS, STATES)
    tools = {tool.spec.name: tool for tool in pipeline._local_tools()}

    assert set(tools) == {
        # lecture de l'état réel et des mesures
        "effective_config",
        "settings_reference",
        "recent_searches",
        "search_metrics",
        # écriture contrôlée (proposition, application, sauvegardes, rollback)
        "propose_config_change",
        "apply_config_change",
        "list_config_backups",
        "rollback_config_change",
        # banc d'essai (cas de référence, exécution bornée, verdict)
        "benchmark_cases",
        "add_benchmark_case",
        "run_benchmark",
        "list_benchmarks",
        "compare_benchmarks",
        # mémoire des effets : historique et cycle complet
        "past_experiments",
        "experiment",
        # runs enregistrés
        "save_run",
        "list_runs",
        "load_run",
        "compare_runs",
        "delete_run",
    }
    saved = json.loads(
        tools["save_run"].handler(
            {"name": "run-1", "data": {"objective": "mesurer", "api_key": "sk-x"}}
        )
    )
    assert saved["name"] == "run-1"
    assert "sk-x" not in json.dumps(ba.load_run("run-1"))

    # une erreur d'outil arrive au modèle comme un contenu, pas comme une
    # exception qui casserait le tour
    toolbox = ChatToolbox(server=object(), specs=(), local=pipeline._local_tools())
    result = toolbox.call("load_run", {"name": "absent"})
    assert result.is_error
    assert "not found" in result.text


def test_delete_run_needs_the_name_repeated_and_keeps_the_file(saves_directory):
    """Supprimer un run exige une confirmation et reste réversible."""
    pipeline = ba.AgentOptimisationPipeline.get_pipeline(SETTINGS, STATES)
    toolbox = ChatToolbox(server=object(), specs=(), local=pipeline._local_tools())
    ba.save_run("run-1", {"objective": "mesurer"})

    refused = toolbox.call("delete_run", {"name": "run-1"})
    assert refused.is_error
    assert "confirm_name" in refused.text
    assert [row["name"] for row in ba.list_runs()] == ["run-1"]

    wrong = toolbox.call("delete_run", {"name": "run-1", "confirm_name": "run-2"})
    assert wrong.is_error
    assert [row["name"] for row in ba.list_runs()] == ["run-1"]

    removed = json.loads(
        toolbox.call("delete_run", {"name": "run-1", "confirm_name": "run-1"}).text
    )
    assert removed["deleted"] == "run-1"
    assert Path(removed["trash"]).is_file(), "le fichier est déplacé, pas effacé"
    assert ba.list_runs() == []


def test_the_optimizer_prompt_documents_the_run_tools():
    prompt = ba.optimizer_system_prompt()

    for name in (
        "save_run",
        "list_runs",
        "load_run",
        "compare_runs",
        "delete_run",
        "effective_config",
        "settings_reference",
        "recent_searches",
        "search_metrics",
        "propose_config_change",
        "apply_config_change",
        "list_config_backups",
        "rollback_config_change",
        "benchmark_cases",
        "add_benchmark_case",
        "run_benchmark",
        "compare_benchmarks",
        "past_experiments",
        "experiment",
    ):
        assert name in prompt
    assert "overwrite" in prompt, "la règle anti-écrasement est écrite noir sur blanc"
    assert "max_provider_calls" in prompt, "le plafond de coût est nommé"
    assert "confirm_name" in prompt, "la confirmation de suppression est nommée"
    assert "standalone MCP server" in prompt, "l'autre hôte et sa relance sont dits"


def test_effective_config_shows_provenance_and_never_a_secret(
    saves_directory, monkeypatch
):
    """La configuration effective porte sa provenance ; aucune clé ne sort."""
    from ktem import optimizer_kit

    monkeypatch.setenv("LANGSEARCH_API_KEY", "sk-langsearch-secret")
    monkeypatch.setenv("DECODO_API_KEY", "sk-decodo-secret")
    (saves_directory.parent / "app_data").mkdir(parents=True, exist_ok=True)
    (saves_directory.parent / "app_data" / "profiles.json").write_text(
        json.dumps({"profiles": {"brained_search": {"max_urls": 12}}}),
        encoding="utf-8",
    )

    payload = optimizer_kit.effective_config()
    text = json.dumps(payload, ensure_ascii=False)
    assert "sk-langsearch-secret" not in text
    assert "sk-decodo-secret" not in text

    providers = {item["name"]: item for item in payload["providers"]}
    assert providers["langsearch"]["configured"] is True
    assert providers["decodo"]["configured"] is True
    assert providers["anysearch"]["configured"] is False

    balanced = payload["profiles"]["balanced"]
    # la surcharge du fichier est appliquée **et** annoncée comme telle : une
    # valeur venue de profiles.json ne se présente jamais comme celle du profil
    # le fichier a été écrit mais **pas relu** : la valeur effective reste celle
    # du code, et la valeur en attente est nommée plutôt que présentée comme
    # appliquée
    assert balanced["values"]["max_urls"]["value"] == 8
    assert balanced["values"]["max_urls"]["source"] == "surcharge non appliquée"
    assert balanced["values"]["max_urls"]["pending"] == 12
    assert payload["overrides_applied"] == ["balanced"]
    assert balanced["code_only"]["stage_share"]["search"] == 0.16
    assert balanced["values"]["max_urls"]["editable"] is True


def test_effective_config_says_what_needs_a_restart(saves_directory):
    """L'agent sait ce qui est immédiat et ce qui exige une relance.

    L'application et le serveur MCP autonome lisent les mêmes fichiers, mais
    seul le premier relit les réglages à chaud : sans cette distinction, un
    changement est annoncé actif pour un client externe qui ne le voit pas.
    """
    from ktem import optimizer_kit

    deployment = optimizer_kit.effective_config()["deployment"]

    assert "application" in deployment["process"]
    assert "autonome" in deployment["other_host"]
    immediate = " ".join(deployment["applies_without_restart"])
    assert "profiles.json" in immediate
    assert "plugin" in immediate
    restart = deployment["restart_required"]
    assert "environment" in restart and ".env" in restart["environment"]
    assert "mcp_endpoint" in restart and "standalone_server" in restart
    assert "pipeline_plugins.json" in " ".join(deployment["shared_files"])
    assert "relance" in deployment["note"]


def test_the_search_journal_feeds_the_optimizer_tools(saves_directory):
    """Le journal écrit par l'orchestrateur se lit dans les deux outils."""
    from brained_search.trace_journal import TraceJournal, build_record
    from ktem import optimizer_kit

    journal = TraceJournal(optimizer_kit.journal_path(), 50)
    journal.append(
        build_record(
            None,
            profile="balanced",
            config_fingerprint="abc",
            provider_calls={"searxng": {"calls": 2, "errors": 0, "duration_s": 1.5}},
            lang=["fr"],
        )
    )

    metrics = optimizer_kit.search_metrics()
    assert metrics["records"] == 1
    assert metrics["provider_calls"] == {"searxng": 2}
    assert metrics["profiles"] == {"balanced": 1}

    latest = optimizer_kit.recent_searches()
    assert latest["count"] == 1
    assert latest["searches"][0]["profile"] == "balanced"


def test_the_settings_reference_is_generated_from_the_code():
    """La référence des réglages suit le code : bornes, profils et secrets."""
    from brained_search import settings_reference as ref

    markdown = ref.render_markdown()
    for profile in ref.PROFILES:
        assert f"## Profil `{profile}`" in markdown
    assert "stage_share" in markdown and "locks" in markdown
    assert "1 – 50" in markdown, "les bornes viennent de SearchOptions"
    # un champ secret est nommé mais sa valeur par défaut n'est jamais écrite
    assert "`anysearch_api_key`" in markdown
    secrets = {
        item["name"] for item in ref.request_settings_catalog() if item["secret"]
    }
    assert "anysearch_api_key" in secrets
    assert all(
        item["default"] == "secret"
        for item in ref.request_settings_catalog()
        if item["secret"]
    )


def test_the_plugin_agent_exposes_the_creation_kit_and_never_activates(
    monkeypatch, tmp_path, saves_directory
):
    """Le kit crée et valide ; il n'active, ne supprime et n'importe jamais."""
    root = tmp_path / "brained_plugins"
    root.mkdir()
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS_DIR", str(root))
    monkeypatch.setenv("BRAINED_PIPELINE_PLUGINS", "")
    pipeline = ba.AgentPluginPipeline.get_pipeline(SETTINGS, STATES)

    tools = {tool.spec.name: tool for tool in pipeline._local_tools()}
    assert set(tools) == {
        "list_plugins",
        "plugin_template",
        "create_plugin",
        "create_url_plugin",
        "read_plugin_file",
        "write_plugin_file",
        "validate_plugin",
        "test_plugin",
        "snapshot_plugin",
        "list_plugin_versions",
    }
    for forbidden in ("activate", "delete", "import", "allowlist", "enable"):
        assert not any(forbidden in name for name in tools), forbidden

    created = json.loads(
        tools["create_plugin"].handler(
            {
                "name": "mon_plugin",
                "target": "output",
                "uses": "both",
                "template": "data",
            }
        )
    )
    assert created["created"]["enabled"] is False
    assert created["created"]["test_state"] == "never"
    assert (root / "mon_plugin" / "config.toml").read_text() == "enabled = false\n"

    validation = json.loads(tools["validate_plugin"].handler({"name": "mon_plugin"}))
    assert validation["ok"] is True, validation["errors"]

    read = json.loads(
        tools["read_plugin_file"].handler(
            {"name": "mon_plugin", "filename": "manifest.json"}
        )
    )
    assert json.loads(read["content"])["api_version"] == 1

    # une syntaxe invalide est refusée avant écriture : le fichier reste intact
    with pytest.raises(Exception):
        tools["write_plugin_file"].handler(
            {
                "name": "mon_plugin",
                "filename": "plugin.py",
                "content": "class Plugin(:\n",
            }
        )
    assert "class Plugin(:" not in (root / "mon_plugin" / "plugin.py").read_text()

    # le test exige un jeton venu de l'interface : sans lui, rien n'est exécuté
    with pytest.raises(Exception, match="authorization"):
        tools["test_plugin"].handler({"name": "mon_plugin", "brief": "un brief"})
    with pytest.raises(Exception, match="unknown"):
        tools["test_plugin"].handler(
            {
                "name": "mon_plugin",
                "brief": "un brief",
                "authorization": "0" * 32,
            }
        )

    brief = "un brief suffisant pour le contrat"
    granted = plugins_api.issue_test_authorization(
        str(root), "mon_plugin", brief, [["test"]], []
    )
    report = json.loads(
        tools["test_plugin"].handler(
            {
                "name": "mon_plugin",
                "brief": brief,
                "keyword_sets": [["test"]],
                "authorization": granted["token"],
            }
        )
    )
    assert report["ok"] is True, report["errors"]
    assert report["test_state"] == "tested"
    assert (saves_directory / "plugin_tests.json").is_file()

    # usage unique : le même jeton ne sert pas deux fois
    with pytest.raises(Exception, match="already used"):
        tools["test_plugin"].handler(
            {
                "name": "mon_plugin",
                "brief": brief,
                "keyword_sets": [["test"]],
                "authorization": granted["token"],
            }
        )

    # aucune activation n'a eu lieu
    state = json.loads(tools["list_plugins"].handler({}))
    entry = next(item for item in state["plugins"] if item["name"] == "mon_plugin")
    assert entry["enabled"] is False and entry["active"] is False


def test_the_plugin_prompt_documents_the_creation_kit():
    prompt = ba.plugin_agent_system_prompt()

    for name in (
        "list_plugins",
        "plugin_template",
        "create_plugin",
        "create_url_plugin",
        "read_plugin_file",
        "write_plugin_file",
        "validate_plugin",
        "test_plugin",
        "snapshot_plugin",
    ):
        assert name in prompt
    assert "authorization" in prompt, "le test exige un token, pas un booléen"
    assert "confirmed" not in prompt, "un booléen du modèle ne prouve aucun accord"
    assert "Resources → Plugins" in prompt, "l'activation reste un geste utilisateur"
    # économie de tours : plan court, lectures groupées, budget inchangé
    assert "six tours" in prompt
    assert "filenames" in prompt
    assert ba.MAX_TOOL_STEPS == 6, "le budget ne bouge pas sans mesure du parcours"


# ---------------------------------------------------------------------------
# État de session : objectif, contraintes, hypothèse, dernier ``change_id``
#
# Un objet pipeline ne vit qu'un message (``create_pipeline``) et l'historique
# transmis au modèle est borné à ``HISTORY_TURNS`` : l'état de session vit donc
# dans ``states["pipeline"]["sessions"][conv_id]``, porté par ``chat_state``.
# ---------------------------------------------------------------------------
def _fresh_states() -> dict:
    """État de conversation neuf : jamais le ``STATES`` partagé du module."""
    return {"app": {"regen": False, "user_id": 7}, "app_ref": object()}


def _history(size: int = 6) -> list[tuple[str, str]]:
    return [(f"question {index}", f"réponse {index}") for index in range(size)]


def _serve(monkeypatch, llm, payloads: dict | None = None) -> FakeServer:
    server = FakeServer(payloads=payloads or {})
    install(monkeypatch, server, llm)
    return server


def _chat_documents(
    pipeline, message: str, history: list, conv_id: str = "conv"
) -> tuple[str, list]:
    documents = list(pipeline.stream(message, conv_id, history))
    chat = "".join(d.content for d in documents if d.channel == "chat" and d.content)
    return chat, documents


def _local_spec(name: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=f"Fake local tool {name}.",
        parameters={"type": "object", "properties": {}},
    )


def test_no_session_block_without_history(monkeypatch):
    """Premier tour : le message utilisateur porte déjà l'objectif, sans bloc."""
    llm = ScriptedLLM([{"text": "Bonjour."}])
    _serve(monkeypatch, llm)
    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, _fresh_states())

    _chat_documents(pipeline, "Quel est le délai SearXNG ?", [])

    system = llm.calls[0]["messages"][0]
    assert isinstance(system, SystemMessage)
    assert system.content == pipeline._system_prompt()


def test_the_objective_survives_the_history_window(monkeypatch):
    """Le premier message sort de la fenêtre de 5 tours, l'objectif reste."""
    objective = "Mesure la latence sans activer Decodo."
    states = _fresh_states()

    first_llm = ScriptedLLM([{"text": "Compris."}])
    _serve(monkeypatch, first_llm)
    first = ba.AgentRapidePipeline.get_pipeline(SETTINGS, states)
    _chat_documents(first, objective, [])

    history = [(objective, "Compris.")] + _history(5)
    second_llm = ScriptedLLM([{"text": "Je continue."}])
    monkeypatch.setattr(ba.llms, "get", lambda name, default=None: second_llm)
    second = ba.AgentRapidePipeline.get_pipeline(SETTINGS, states)
    assert second is not first, "un objet pipeline ne vit qu'un message"
    _chat_documents(second, "Et maintenant ?", history)

    system = second_llm.calls[0]["messages"][0]
    assert objective in system.content
    assert "## Session state" in system.content
    # la fenêtre de 5 tours a bien laissé sortir le premier message
    rest = " ".join(str(m.content) for m in second_llm.calls[0]["messages"][1:])
    assert objective not in rest


def test_the_session_block_is_one_system_message(monkeypatch):
    """Un seul message système, rafraîchi en place : aucune duplication."""
    payloads = {"fast_search": json.dumps({"passages": []})}
    llm = ScriptedLLM(
        [
            {"tool_calls": [tool_call("fast_search", {"brief": "un"}, "c1")]},
            {"tool_calls": [tool_call("fast_search", {"brief": "deux"}, "c2")]},
            {"text": "Fini."},
        ]
    )
    _serve(monkeypatch, llm, payloads)
    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, _fresh_states())
    history = [("Objectif : réduire la latence sans Decodo.", "ok")]

    _chat_documents(pipeline, "Continue.", history)

    assert len(llm.calls) == 3
    for entry in llm.calls:
        systems = [m for m in entry["messages"] if isinstance(m, SystemMessage)]
        assert len(systems) == 1
        assert systems[0].content.count("## Session state") == 1
        assert systems[0].content.count("Objectif : réduire la latence") <= 1


def test_constraints_are_extracted_and_bounded(monkeypatch):
    """Contraintes : marqueurs fixes, une ligne, jamais plus de cinq."""
    llm = ScriptedLLM([{"text": "Noté."}])
    _serve(monkeypatch, llm)
    states = _fresh_states()
    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, states)
    message = "\n".join(
        [f"Ne pas activer Decodo {index}." for index in range(4)]
        + [f"Sans budget supplémentaire {index}." for index in range(4)]
    )

    _chat_documents(pipeline, message, [])

    session = states["pipeline"]["sessions"]["conv"]
    constraints = session["constraints"]
    assert len(constraints) == ba.SESSION_MAX_CONSTRAINTS
    assert constraints[-1] == "Sans budget supplémentaire 3"
    assert all(len(item) <= ba.SESSION_CONSTRAINT_CHARS for item in constraints)
    assert all("\n" not in item for item in constraints)
    assert len(ba._session_block(session)) <= ba.SESSION_BLOCK_CHARS


def test_change_id_from_a_tool_result_reaches_the_next_turn(monkeypatch):
    """Le ``change_id`` et le diff rendus par l'outil entrent dans le bloc."""
    payload = {
        "ok": True,
        "change_id": "abc123def456",
        "diff": {"max_urls": {"before": 10, "after": 14}},
    }
    spec = _local_spec("propose_config_change")
    monkeypatch.setattr(
        ba.AgentOptimisationPipeline,
        "_local_tools",
        lambda self: (
            LocalTool(spec=spec, handler=lambda arguments: json.dumps(payload)),
        ),
    )
    llm = ScriptedLLM(
        [
            {
                "tool_calls": [
                    tool_call(
                        "propose_config_change",
                        {"profile": "balanced", "changes": {"max_urls": 14}},
                        "c1",
                    )
                ]
            },
            {"text": "Proposition prête."},
        ]
    )
    _serve(monkeypatch, llm)
    pipeline = ba.AgentOptimisationPipeline.get_pipeline(SETTINGS, _fresh_states())
    history = [("Objectif : réduire la latence sans Decodo.", "ok")]

    _chat_documents(pipeline, "Propose 14 URL.", history)

    system = llm.calls[1]["messages"][0]
    assert "abc123def456" in system.content
    assert "max_urls: 10 → 14" in system.content


def test_change_id_from_apply_arguments_is_kept_even_if_the_tool_fails(monkeypatch):
    """Un outil en échec ne perd pas le ``change_id`` reçu en argument."""
    spec = _local_spec("apply_config_change")

    def _boom(arguments: dict) -> str:
        raise RuntimeError("refusé")

    monkeypatch.setattr(
        ba.AgentOptimisationPipeline,
        "_local_tools",
        lambda self: (LocalTool(spec=spec, handler=_boom),),
    )
    llm = ScriptedLLM(
        [
            {
                "tool_calls": [
                    tool_call(
                        "apply_config_change",
                        {
                            "change_id": "feedface1234",
                            "profile": "balanced",
                            "changes": {"max_urls": 12},
                        },
                        "c1",
                    )
                ]
            },
            {"text": "L'outil a refusé."},
        ]
    )
    _serve(monkeypatch, llm)
    pipeline = ba.AgentOptimisationPipeline.get_pipeline(SETTINGS, _fresh_states())

    _chat_documents(pipeline, "Applique.", [("Objectif : réduire la latence.", "ok")])

    system = llm.calls[1]["messages"][0]
    assert "feedface1234" in system.content
    assert (
        "refusé" not in system.content
    ), "le résultat d'erreur n'entre pas dans l'état"


def test_session_state_is_isolated_per_conversation(monkeypatch):
    """Deux conversations de la même page ne partagent pas leur objectif."""
    states = _fresh_states()
    first_llm = ScriptedLLM([{"text": "A."}])
    _serve(monkeypatch, first_llm)
    _chat_documents(
        ba.AgentRapidePipeline.get_pipeline(SETTINGS, states),
        "Objectif A sans Decodo.",
        [],
        conv_id="a",
    )

    second_llm = ScriptedLLM([{"text": "B."}])
    monkeypatch.setattr(ba.llms, "get", lambda name, default=None: second_llm)
    _chat_documents(
        ba.AgentRapidePipeline.get_pipeline(SETTINGS, states),
        "Autre chose.",
        [("question B", "réponse B")],
        conv_id="b",
    )

    system = second_llm.calls[0]["messages"][0]
    assert "Objectif A" not in system.content
    assert "question B" in system.content


def test_sessions_are_bounded(monkeypatch):
    """Trop de conversations : les plus anciennes sont évincées (FIFO)."""
    states = _fresh_states()
    total = ba.SESSION_MAX_CONVERSATIONS + 2
    for index in range(total):
        llm = ScriptedLLM([{"text": "ok"}])
        monkeypatch.setattr(ba.llms, "get", lambda name, default=None, _llm=llm: _llm)
        _chat_documents(
            ba.AgentRapidePipeline.get_pipeline(SETTINGS, states),
            f"Objectif {index}.",
            [],
            conv_id=f"conv{index}",
        )

    sessions = states["pipeline"]["sessions"]
    assert len(sessions) == ba.SESSION_MAX_CONVERSATIONS
    assert "conv0" not in sessions
    assert f"conv{total - 1}" in sessions


def test_an_arbitrary_tool_injects_nothing(monkeypatch):
    """Un outil de recherche ne remplit ni change_id, ni levier, ni verdict."""
    payload = {
        "change_id": "abc123def456",
        "diff": {"max_urls": {"before": 10, "after": 14}},
        "verdict": "gain",
    }
    llm = ScriptedLLM(
        [
            {"tool_calls": [tool_call("fast_search", {"brief": "un"}, "c1")]},
            {"text": "Fini."},
        ]
    )
    _serve(monkeypatch, llm, {"fast_search": json.dumps(payload)})
    states = _fresh_states()
    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, states)
    _chat_documents(pipeline, "Cherche.", [("Objectif : réduire la latence.", "ok")])

    system = llm.calls[1]["messages"][0]
    session = states["pipeline"]["sessions"]["conv"]
    assert session["change_id"] == ""
    assert session["hypothesis"] == ""
    assert session["verdict"] == ""
    assert "abc123def456" not in system.content
    assert "Last verdict" not in system.content


def test_a_free_text_lever_value_is_refused(monkeypatch):
    """Une valeur de levier libre n'entre pas dans l'hypothèse ; un scalaire oui."""
    spec = _local_spec("propose_config_change")
    monkeypatch.setattr(
        ba.AgentOptimisationPipeline,
        "_local_tools",
        lambda self: (LocalTool(spec=spec, handler=lambda arguments: '{"ok": true}'),),
    )
    llm = ScriptedLLM(
        [
            {
                "tool_calls": [
                    tool_call(
                        "propose_config_change",
                        {
                            "profile": "balanced",
                            "changes": {"max_urls": "beaucoup plus d'URL"},
                        },
                        "c1",
                    )
                ]
            },
            {
                "tool_calls": [
                    tool_call(
                        "propose_config_change",
                        {"profile": "balanced", "changes": {"max_urls": 4242}},
                        "c2",
                    )
                ]
            },
            {"text": "Fini."},
        ]
    )
    _serve(monkeypatch, llm)
    pipeline = ba.AgentOptimisationPipeline.get_pipeline(SETTINGS, _fresh_states())
    _chat_documents(pipeline, "Propose.", [("Objectif : réduire la latence.", "ok")])

    # après le premier appel : valeur refusée, seul le nom du levier reste
    first = llm.calls[1]["messages"][0].content
    assert "Current hypothesis: balanced max_urls\n" in first
    assert "beaucoup plus" not in first
    # après le second : une valeur scalaire est acceptée telle quelle
    second = llm.calls[2]["messages"][0].content
    assert "Current hypothesis: balanced max_urls=4242\n" in second


def test_a_question_is_not_a_constraint(monkeypatch):
    """Une question (avec ou sans ``?``) n'est jamais enregistrée comme contrainte."""
    llm = ScriptedLLM([{"text": "Noté."}])
    _serve(monkeypatch, llm)
    states = _fresh_states()
    pipeline = ba.AgentRapidePipeline.get_pipeline(SETTINGS, states)
    message = (
        "Peux-tu éviter Decodo ?\n"
        "Comment régler le budget\n"
        "Sans budget supplémentaire."
    )

    _chat_documents(pipeline, message, [])

    constraints = states["pipeline"]["sessions"]["conv"]["constraints"]
    assert constraints == ["Sans budget supplémentaire"]


def test_the_verdict_is_stored_once_and_never_concatenated(monkeypatch):
    """Le verdict est stocké à part et affiché une fois, sans concaténation."""
    spec = _local_spec("propose_config_change")
    payloads = [
        json.dumps(
            {
                "ok": True,
                "change_id": "abc123def456",
                "verdict": "gain",
                "diff": {"max_urls": {"before": 10, "after": 14}},
            }
        ),
        json.dumps(
            {
                "ok": True,
                "verdict": "peut-être",
                "diff": {"max_urls": {"before": 14, "after": 16}},
            }
        ),
    ]

    def _next_result(arguments: dict) -> str:
        return payloads.pop(0) if payloads else '{"ok": true}'

    monkeypatch.setattr(
        ba.AgentOptimisationPipeline,
        "_local_tools",
        lambda self: (LocalTool(spec=spec, handler=_next_result),),
    )
    llm = ScriptedLLM(
        [
            {
                "tool_calls": [
                    tool_call(
                        "propose_config_change",
                        {"changes": {"max_urls": 14}},
                        "c1",
                    )
                ]
            },
            {
                "tool_calls": [
                    tool_call(
                        "propose_config_change",
                        {"changes": {"max_urls": 16}},
                        "c2",
                    )
                ]
            },
            {"text": "Fini."},
        ]
    )
    _serve(monkeypatch, llm)
    states = _fresh_states()
    pipeline = ba.AgentOptimisationPipeline.get_pipeline(SETTINGS, states)
    _chat_documents(pipeline, "Propose.", [("Objectif : réduire la latence.", "ok")])

    session = states["pipeline"]["sessions"]["conv"]
    assert session["verdict"] == "gain", "un verdict hors barème est ignoré"
    block = ba._session_block(session)
    assert block.count("Last verdict") == 1
    assert block.count("gain") == 1
    assert "— gain" not in block, "le verdict n'est jamais concaténé à l'hypothèse"
    assert "peut-être" not in block


def _stream_once(monkeypatch, states, conv_id: str) -> None:
    llm = ScriptedLLM([{"text": "ok"}])
    monkeypatch.setattr(ba.llms, "get", lambda name, default=None, _llm=llm: _llm)
    _chat_documents(
        ba.AgentRapidePipeline.get_pipeline(SETTINGS, states),
        f"Objectif {conv_id}.",
        [],
        conv_id=conv_id,
    )


def test_sessions_are_evicted_lru(monkeypatch):
    """Une conversation relue redevient récente : c'est la plus ancienne qui part."""
    states = _fresh_states()
    for index in range(ba.SESSION_MAX_CONVERSATIONS):
        _stream_once(monkeypatch, states, f"conv{index}")

    _stream_once(monkeypatch, states, "conv0")
    _stream_once(monkeypatch, states, "conv-new")

    sessions = states["pipeline"]["sessions"]
    assert len(sessions) == ba.SESSION_MAX_CONVERSATIONS
    assert "conv0" in sessions, "une conversation relue n'est pas évincée"
    assert "conv1" not in sessions, "la plus ancienne non relue part la première"
