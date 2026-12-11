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
    assert [preset.name for preset in loaded] == [
        item.name for item in presets.default_presets()
    ]
    # l'installation neuve applique le preset du sel_LLM par défaut
    assert default == presets.DEFAULT_PRESET_NAME
    assert "muse-ember" in [preset.name for preset in loaded]
    assert "lfm-3-1.7b" in [preset.name for preset in loaded]

    # le fichier est un réglage : la relecture ne le réécrit pas
    target.write_text("{}", encoding="utf-8")
    preset_list, default, _problems = presets.load_presets()
    assert target.read_text(encoding="utf-8") == "{}"
    # fichier vide de presets : le preset d'avant les presets s'applique
    assert [preset.name for preset in preset_list] == ["little"]
    assert default == "little"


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
    # retombe sur ``little``, le doublon est renommé au lieu d'être perdu
    assert names == ["ok", "ok-2"]
    assert all(preset.size == "little" for preset in loaded)
    assert default == "ok", "le défaut du fichier est introuvable : le premier preset"
    text = " · ".join(problems)
    assert "'name' is required" in text
    assert "unknown size `enorme`" in text
    assert "unknown key(s) inconnu" in text
    assert "duplicate name `ok`" in text
    assert "default preset `absent` not found" in text


def test_unreadable_file_falls_back_without_writing():
    target = _write(presets.presets_path(), "{ pas du json")

    loaded, default, problems = presets.load_presets()

    assert target.read_text(encoding="utf-8") == "{ pas du json"
    assert [preset.name for preset in loaded] == ["little"]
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
