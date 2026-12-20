"""Tests des presets de sel_LLM (``saves/sel_LLM/presets.json``).

- un preset porte la taille (``little``/``medium``), le prompt système ajouté,
  le niveau de raisonnement et les plafonds de tokens d'entrée et de sortie ;
- le fichier est réglé à la main : l'application le crée s'il manque, mais ne
  le réécrit jamais ensuite ;
- un fichier incomplet ne casse pas l'onglet : les valeurs valides sont
  gardées, les autres retombent sur les défauts et le problème est signalé ;
- le pont ktem passe le raisonnement et le plafond de sortie à **chaque**
  modèle de la chaîne, replis compris.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from ktem import brained_search_bridge as bridge
from ktem import sel_llm_presets as presets


@pytest.fixture(autouse=True)
def isolated_saves(tmp_path, monkeypatch):
    """Dossier ``saves/`` isolé : aucun test ne touche le fichier réel."""
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))
    return tmp_path


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_missing_file_is_created_with_examples_then_left_alone():
    target = presets.presets_path()

    loaded, default, problems = presets.load_presets()

    assert target.is_file()
    assert problems == []
    # le preset neutre est écrit en tête du fichier d'exemple
    assert [preset.name for preset in loaded][1:] == [
        item.name for item in presets.default_presets()
    ]
    assert loaded[0].name == presets.NEUTRAL_PRESET.name == "none"
    # l'installation neuve applique le preset neutre, qui ne règle rien
    assert default == presets.DEFAULT_PRESET_NAME == "none"
    assert "muse-ember" in [preset.name for preset in loaded]
    assert "lfm-3-1.7b" in [preset.name for preset in loaded]

    # le fichier est un réglage : la relecture ne le réécrit pas
    target.write_text("{}", encoding="utf-8")
    preset_list, default, _problems = presets.load_presets()
    assert target.read_text(encoding="utf-8") == "{}"
    # fichier vide de presets : le preset d'avant les presets s'applique,
    # le preset neutre restant offert juste après
    assert [preset.name for preset in preset_list] == ["little", "none"]
    assert default == "little"


def test_a_fresh_file_defaults_to_the_neutral_preset():
    """Fichier absent : le défaut est ``none``, et il est en tête du menu."""
    _loaded, default, _problems = presets.load_presets()

    document = json.loads(presets.presets_path().read_text(encoding="utf-8"))
    assert document["default"] == "none"
    assert document["presets"][0]["name"] == "none"
    assert default == "none"


def test_the_neutral_preset_is_merged_when_the_file_lacks_it():
    """Un fichier antérieur à ``none`` le reçoit en mémoire, sans réécriture."""
    target = _write(
        presets.presets_path(),
        {
            "default": "none",
            "presets": [{"name": "petit", "size": "little", "reasoning": "high"}],
        },
    )
    before = target.read_text(encoding="utf-8")

    loaded, default, problems = presets.load_presets()

    assert [preset.name for preset in loaded] == ["petit", "none"]
    assert default == "none"
    assert problems == []
    assert target.read_text(encoding="utf-8") == before, "fichier réécrit"
    # un preset ``none`` réglé à la main garde ses valeurs (pas de doublon)
    _write(
        target,
        {"presets": [{"name": "none", "reasoning": "high"}, {"name": "petit"}]},
    )
    loaded, _default, _problems = presets.load_presets()
    assert [preset.name for preset in loaded] == ["none", "petit"]
    assert loaded[0].reasoning == "high"


def test_the_neutral_preset_sets_nothing():
    """``none`` : réglages vides, exactement le comportement sans preset."""
    preset = presets.NEUTRAL_PRESET

    assert preset.name == "none"
    assert preset.label == (
        "None — model defaults: built-in prompt, no reasoning level, no caps, "
        "no temperature"
    )
    assert preset.size == "little"
    settings = presets.settings_of(preset)
    assert settings.generation_kwargs() == {}
    assert settings.system_prompt == ""
    assert settings.max_input_tokens == 0
    assert settings.max_output_tokens == 0
    assert settings.temperature is None


def test_a_default_naming_a_missing_preset_falls_back_as_before():
    """``default`` introuvable : premier preset du fichier, ``none`` offert."""
    _write(
        presets.presets_path(),
        {"default": "disparu", "presets": [{"name": "petit"}, {"name": "gros"}]},
    )

    loaded, default, problems = presets.load_presets()

    assert default == "petit"
    assert [preset.name for preset in loaded] == ["petit", "gros", "none"]
    assert any("default preset `disparu` not found" in text for text in problems)


def test_preset_fields_are_read_and_normalized():
    _write(
        presets.presets_path(),
        {
            "default": "gros",
            "presets": [
                {
                    "name": "petit",
                    "size": "little",
                    "reasoning": "off",
                    "max_input_tokens": -5,
                    "max_output_tokens": "800",
                },
                {
                    "name": "gros",
                    "label": "Gros modèle",
                    "size": "medium",
                    "system_prompt": "  Réponds en JSON.  ",
                    "reasoning": "High",
                    "max_input_tokens": 24000,
                },
            ],
        },
    )

    loaded, default, problems = presets.load_presets()
    by_name = {preset.name: preset for preset in loaded}

    assert problems == []
    assert default == "gros"
    # « off » n'envoie aucun niveau de raisonnement, et un plafond négatif
    # vaut « aucun plafond » plutôt qu'un prompt vide
    assert by_name["petit"].normalized_reasoning == ""
    assert by_name["petit"].max_input_tokens == 0
    assert by_name["petit"].max_output_tokens == 800
    # casse et espaces sont normalisés, le libellé sert de titre
    assert by_name["gros"].normalized_reasoning == "high"
    assert by_name["gros"].system_prompt == "Réponds en JSON."
    assert by_name["gros"].title == "Gros modèle"
    assert "reasoning `high`" in by_name["gros"].summary()


def test_incomplete_file_keeps_what_is_usable_and_reports_the_rest():
    _write(
        presets.presets_path(),
        {
            "default": "absent",
            "presets": [
                {"label": "sans nom"},
                {"name": "ok", "size": "enorme", "inconnu": 1},
                {"name": "ok"},
                "pas un objet",
            ],
        },
    )

    loaded, default, problems = presets.load_presets()

    names = [preset.name for preset in loaded]
    # l'entrée sans nom et la chaîne sont écartées, la taille inconnue
    # retombe sur ``little``, le doublon est renommé au lieu d'être perdu,
    # et le preset neutre absent du fichier vient à la fin
    assert names == ["ok", "ok-2", "none"]
    assert all(preset.size == "little" for preset in loaded)
    assert default == "ok", "le défaut du fichier est introuvable : le premier preset"
    text = " · ".join(problems)
    assert "'name' is required" in text
    assert "unknown size `enorme`" in text
    assert "unknown key(s)" in text
    assert "duplicate name `ok`" in text
    assert "default preset `absent` not found" in text


def test_unreadable_file_falls_back_without_writing():
    target = _write(presets.presets_path(), "{ pas du json")

    loaded, default, problems = presets.load_presets()

    assert target.read_text(encoding="utf-8") == "{ pas du json"
    # preset d'avant les presets, plus le preset neutre toujours offert
    assert [preset.name for preset in loaded] == ["little", "none"]
    assert default == "little"
    assert problems and "unreadable" in problems[0]


def test_choices_put_the_default_first_and_keep_names():
    loaded, default, _problems = presets.load_presets()
    choices = presets.preset_choices(loaded, default)

    assert choices[0] == (presets.get_preset(loaded, default).title, default)
    assert {name for _label, name in choices} == {preset.name for preset in loaded}


def test_settings_of_maps_every_field():
    preset = presets.SelLLMPreset(
        name="x",
        system_prompt="Réponds en JSON.",
        reasoning="max",
        max_input_tokens=9000,
        max_output_tokens=1200,
    )

    settings = presets.settings_of(preset)

    assert settings.generation_kwargs() == {
        "reasoning_effort": "max",
        "max_tokens": 1200,
    }
    assert settings.system_prompt == "Réponds en JSON."
    assert settings.max_input_tokens == 9000


def test_bridge_passes_the_preset_to_every_model_of_the_chain(monkeypatch):
    """Raisonnement et plafond de sortie atteignent le modèle et ses replis."""
    calls: list[tuple[str, dict]] = []

    def _llm(label, fails=False):
        def _call(prompt, **kwargs):
            calls.append((label, kwargs))
            if fails:
                raise RuntimeError("modèle indisponible")
            return type("Réponse", (), {"text": "ok"})()

        return _call

    class PoolLLMs:
        def get(self, name):
            return _llm("primaire", fails=True) if name == "petit" else None

        def get_default(self):
            return _llm("défaut du pool")

    monkeypatch.setattr("ktem.llms.manager.llms", PoolLLMs())
    monkeypatch.setattr(
        bridge,
        "_provider_client",
        lambda provider, model: _llm(f"{provider}/{model}"),
    )
    monkeypatch.setattr(bridge, "FALLBACK_MODELS", {"llm1": [], "llm2": []})

    sel = presets.settings_of(
        presets.SelLLMPreset(name="x", reasoning="high", max_output_tokens=700)
    )
    call = bridge._llm_callable(
        "petit", "llm2", [{"provider": "openrouter", "model": "repli"}], sel
    )

    assert asyncio.run(call("prompt")) == "ok"
    # le modèle demandé échoue, le repli reçoit exactement les mêmes réglages
    assert calls == [
        ("primaire", {"reasoning_effort": "high", "max_tokens": 700}),
        ("openrouter/repli", {"reasoning_effort": "high", "max_tokens": 700}),
    ]


def test_per_call_overrides_reach_the_model_without_touching_the_preset(monkeypatch):
    """La présélection retire plafond et température ; le plan garde le preset."""
    seen: list[dict] = []

    def _llm(prompt, **kwargs):
        seen.append(kwargs)
        return type("Réponse", (), {"text": "3, 7"})()

    class PoolLLMs:
        def get(self, name):
            return _llm

        def get_default(self):
            return _llm

    monkeypatch.setattr("ktem.llms.manager.llms", PoolLLMs())
    monkeypatch.setattr(bridge, "FALLBACK_MODELS", {"llm1": [], "llm2": []})

    sel = presets.settings_of(
        presets.SelLLMPreset(name="x", reasoning="high", max_output_tokens=700)
    )
    call = bridge._llm_callable("petit", "llm2", [], sel)

    # valeurs ``None`` : la clé est écartée, le modèle garde ses propres réglages
    assert asyncio.run(call("prompt", max_tokens=None, temperature=None)) == "3, 7"
    # sans override (plan de recherche, variantes) : le preset seul
    asyncio.run(call("prompt"))

    assert seen == [
        {"reasoning_effort": "high"},
        {"reasoning_effort": "high", "max_tokens": 700},
    ]


def test_a_disabled_reasoning_goes_out_as_openrouter_syntax():
    """``disabled`` = aucun raisonnement, pas « rien n'est envoyé »."""
    preset = presets.SelLLMPreset(name="x", reasoning="disabled")

    assert preset.normalized_reasoning == "disabled"
    assert presets.settings_of(preset).generation_kwargs() == {
        "reasoning": {"enabled": False}
    }
    # « off » garde son sens : rien n'est envoyé
    assert presets.settings_of(
        presets.SelLLMPreset(name="y", reasoning="off")
    ).generation_kwargs() == {}


def test_the_system_override_becomes_a_real_system_message(monkeypatch):
    """La présélection envoie sa consigne à part du message utilisateur."""
    received: list[object] = []

    def _llm(messages, **kwargs):
        received.append(messages)
        return type("Réponse", (), {"text": "3, 7"})()

    class PoolLLMs:
        def get(self, name):
            return _llm

        def get_default(self):
            return _llm

    monkeypatch.setattr("ktem.llms.manager.llms", PoolLLMs())
    monkeypatch.setattr(bridge, "FALLBACK_MODELS", {"llm1": [], "llm2": []})
    call = bridge._llm_callable("petit", "llm2", [])

    asyncio.run(call("Query: rag hybride", system="You rank web search results."))

    messages = received[0]
    assert [type(message).__name__ for message in messages] == [
        "SystemMessage",
        "HumanMessage",
    ]
    assert messages[0].content == "You rank web search results."
    assert messages[1].content == "Query: rag hybride"


def test_the_preset_temperature_only_reaches_the_selection_call(monkeypatch):
    """Une température de preset : présélection oui, plan et variantes non."""
    from brained_search.llm2 import select_urls
    from brained_search.providers.base import SearchHit

    calls: list[dict] = []

    def _llm(prompt, **kwargs):
        calls.append(kwargs)
        return type("Réponse", (), {"text": "1"})()

    class PoolLLMs:
        def get(self, name):
            return _llm

        def get_default(self):
            return _llm

    monkeypatch.setattr("ktem.llms.manager.llms", PoolLLMs())
    monkeypatch.setattr(bridge, "FALLBACK_MODELS", {"llm1": [], "llm2": []})

    sel = presets.settings_of(
        presets.SelLLMPreset(name="x", reasoning="disabled", temperature=0.0)
    )
    call = bridge._llm_callable("petit", "llm2", [], sel)
    assert call.selection_temperature == 0.0

    hits = [
        SearchHit(title="A", url="https://a.example/1", snippet="rag hybride"),
        SearchHit(title="B", url="https://b.example/2", snippet="autre"),
    ]
    asyncio.run(select_urls(call, "rag hybride", hits, 1))
    # la présélection porte la température du preset et le raisonnement coupé
    assert calls[-1]["temperature"] == 0.0
    assert calls[-1]["extra_body"] == {"reasoning": {"enabled": False}}
    # un appel sans override (plan de recherche, variantes) n'en porte pas
    asyncio.run(call("prompt"))
    assert "temperature" not in calls[-1]


def test_a_preset_without_temperature_sends_none():
    settings = presets.settings_of(presets.SelLLMPreset(name="x"))

    assert settings.temperature is None


def test_nemotron_is_the_default_sel_llm_and_opens_the_chain():
    """Le modèle qui présélectionne est celui de la chaîne OpenRouter, en tête."""
    import flowsettings

    chain = flowsettings.KH_LLM2_OPENROUTER_CHAIN
    assert chain[0] == "nvidia/nemotron-3.5-super-vl:free"
    assert flowsettings.KH_LLM2_DEFAULT == chain[0]
    # depuis le 2026-12-20 : liquid puis intellect-4 (muse-ember a quitté la
    # chaîne). liquid reste lent (11 à 26 s : hors budget de fast_search) mais
    # passe devant intellect-4.
    assert chain[1:] == [
        "liquid/lfm-3-1.7b:free",
        "prime-intellect/intellect-4:free",
    ]
    assert bridge.FALLBACK_MODELS["llm2"] == chain


def test_the_selection_call_tries_nemotron_first_and_only_once(monkeypatch):
    """``max_attempts=1`` : le premier modèle de la chaîne est le seul appelé.

    nemotron n'est **pas** dans le pool ktem : il vient de la chaîne OpenRouter
    du rôle. La présélection ne tentant qu'un modèle, c'est bien lui qui répond.
    """
    from brained_search.llm2 import select_urls
    from brained_search.providers.base import SearchHit

    calls: list[str] = []

    def _client(model):
        def _call(prompt, **kwargs):
            calls.append(model)
            return type("Réponse", (), {"text": "1"})()

        return _call

    class EmptyPool:
        """Pool ktem vide : aucun modèle nommé, aucun défaut."""

        def get(self, name):
            return None

        def options(self):
            return {}

        def get_default(self):
            return None

    monkeypatch.setattr("ktem.llms.manager.llms", EmptyPool())
    monkeypatch.setattr(
        bridge,
        "FALLBACK_MODELS",
        {
            "llm1": [],
            "llm2": [
                "nvidia/nemotron-3.5-super-vl:free",
                "meta/muse-ember-1.1:free",
            ],
        },
    )
    monkeypatch.setattr(bridge, "_provider_client", lambda provider, model: _client(model))

    # cache de présélection vide : un hit rendrait le test vert sans appel
    from brained_search import llm2 as bs_llm2

    bs_llm2._SELECTION_CACHE = None
    call = bridge._llm_callable("nvidia/nemotron-3.5-super-vl:free", "llm2", [])
    hits = [
        SearchHit(title="A", url="https://a.example/1", snippet="rag hybride"),
        SearchHit(title="B", url="https://b.example/2", snippet="autre"),
    ]
    asyncio.run(select_urls(call, "rag hybride", hits, 1))

    assert calls == ["nvidia/nemotron-3.5-super-vl:free"]


def test_the_default_preset_for_nemotron_disables_reasoning_and_sets_temperature():
    """Réglage enregistré de l'utilisateur : preset ``lfm-3-1.7b`` (plus le défaut)."""
    preset = presets.get_preset(presets.default_presets(), "lfm-3-1.7b")

    assert preset.name == "lfm-3-1.7b"
    assert preset.normalized_reasoning == "disabled"
    assert preset.temperature == 0.0
    settings = presets.settings_of(preset)
    assert settings.generation_kwargs()["reasoning"] == {"enabled": False}
    # la température n'est pas dans les réglages de tous les appels
    assert "temperature" not in settings.generation_kwargs()


def test_the_config_default_llm2_cascade_carries_the_preset(monkeypatch):
    """Servi par le MCP hébergé : le preset voyage avec la cascade par défaut.

    L'orchestrateur est construit comme dans l'app (``build_orchestrator``) :
    ``config.llm2`` doit déjà porter les réglages du preset, parce que la
    résolution par requête (``llm_resolver``) ne les reçoit que si un
    ``llm2_name`` est demandé — ce que le serveur MCP ne fait jamais.
    """
    import types

    class _IndexManager:
        indices = []

    app = types.SimpleNamespace(index_manager=_IndexManager(), user_id="u1")

    # un preset réglé pour un modèle : c'est lui qui doit voyager, pas ``none``
    _write(
        presets.presets_path(),
        {
            "default": "bounded",
            "presets": [
                {
                    "name": "bounded",
                    "reasoning": "disabled",
                    "max_output_tokens": 4000,
                    "temperature": 0.0,
                }
            ],
        },
    )

    orchestrator = bridge.build_orchestrator(app, "u1")

    sel = bridge.sel_llm_settings()
    assert getattr(orchestrator.config.llm2, "generation", None) == (
        sel.generation_kwargs()
    )
    assert orchestrator.config.llm2.generation["reasoning"] == {"enabled": False}
    assert orchestrator.config.llm2.selection_temperature == sel.temperature


def test_reasoning_travels_through_extra_body_for_kotaemon_models(monkeypatch):
    """``reasoning`` n'est pas un paramètre typé de ``create`` : ``extra_body``."""
    import inspect

    import openai.resources.chat.completions as completions

    create = inspect.signature(completions.Completions.create)
    assert "reasoning" not in create.parameters
    assert "extra_body" in create.parameters

    seen: list[dict] = []

    def _llm(messages, **kwargs):
        seen.append(kwargs)
        return type("Réponse", (), {"text": "1"})()

    class PoolLLMs:
        def get(self, name):
            return _llm

        def get_default(self):
            return _llm

    monkeypatch.setattr("ktem.llms.manager.llms", PoolLLMs())
    monkeypatch.setattr(bridge, "FALLBACK_MODELS", {"llm1": [], "llm2": []})
    sel = presets.settings_of(
        presets.SelLLMPreset(name="x", reasoning="disabled", temperature=0.0)
    )
    call = bridge._llm_callable("modèle", "llm2", sel=sel)

    asyncio.run(
        call(
            "Query: rag hybride",
            system="You rank web search results.",
            reasoning={"enabled": False},
            max_tokens=None,
            temperature=0.0,
        )
    )

    assert "reasoning" not in seen[0]
    assert seen[0]["extra_body"] == {"reasoning": {"enabled": False}}
    assert seen[0]["temperature"] == 0.0
    assert "max_tokens" not in seen[0]


def test_the_openai_client_merges_extra_body_into_the_json_body():
    """Preuve du corps final : ``extra_body`` finit bien dans la requête."""
    import json

    import httpx
    import openai

    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "1"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    client = openai.OpenAI(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client.chat.completions.create(
        model="nvidia/nemotron-3.5-super-vl:free",
        messages=[{"role": "user", "content": "Query: rag hybride"}],
        temperature=0.0,
        extra_body={"reasoning": {"enabled": False}},
    )

    assert bodies[0]["reasoning"] == {"enabled": False}
    assert bodies[0]["temperature"] == 0.0


def test_bridge_without_preset_calls_the_model_unchanged(monkeypatch):
    seen: list[dict] = []

    def _llm(prompt, **kwargs):
        seen.append(kwargs)
        return type("Réponse", (), {"text": "ok"})()

    class PoolLLMs:
        def get(self, name):
            return _llm

        def get_default(self):
            return _llm

    monkeypatch.setattr("ktem.llms.manager.llms", PoolLLMs())
    monkeypatch.setattr(bridge, "FALLBACK_MODELS", {"llm1": [], "llm2": []})

    call = bridge._llm_callable("petit", "llm2", [])

    assert asyncio.run(call("prompt")) == "ok"
    assert seen == [{}], "aucun paramètre inventé sans preset"


def test_surfaces_without_a_form_take_the_default_preset_of_the_file():
    """MCP hébergé, agents du chat : le preset du fichier, pas l'environnement.

    C'est le remplacement des variables ``BRAINED_LLM2_REASONING`` & co., qui
    dupliquaient le preset dans ``.env`` : un seul endroit à régler.
    """
    _write(
        presets.presets_path(),
        {
            "default": "bounded",
            "presets": [
                {
                    "name": "bounded",
                    "size": "little",
                    "system_prompt": "JSON only.",
                    "reasoning": "medium",
                    "max_output_tokens": 4000,
                }
            ],
        },
    )

    assert bridge.sel_llm_preset_settings() == {
        "llm2_size": "little",
        "llm2_system_prompt": "JSON only.",
        "llm2_reasoning": "medium",
        "llm2_max_input_tokens": 0,
        "llm2_max_output_tokens": 4000,
        "llm2_temperature": None,
    }


def test_a_broken_preset_file_gives_the_model_defaults_not_a_crash():
    _write(presets.presets_path(), "{ this is not json")

    settings = bridge.sel_llm_preset_settings()

    assert settings["llm2_system_prompt"] == ""
    assert settings["llm2_reasoning"] == ""
    assert settings["llm2_max_output_tokens"] == 0


def test_the_preset_enters_the_configuration_fingerprint():
    """Un preset modifié reconstruit l'orchestrateur, sans attendre le TTL."""
    before = bridge.configuration_fingerprint()

    _write(
        presets.presets_path(),
        {"default": "x", "presets": [{"name": "x", "reasoning": "high"}]},
    )

    assert bridge.configuration_fingerprint() != before
