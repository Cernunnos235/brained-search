"""Le juge sémantique du pont ktem respecte le contrat de l'orchestrateur.

Bug corrigé : `_make_verifier` prenait `(affirmation, passage)` et appelait une
cascade **asynchrone** sans l'attendre. L'orchestrateur, lui, appelle un juge
`prompt -> str` via `call_llm` : chaque vérification levait donc `TypeError`, et
`semantic_verify` ne servait jamais.
"""

from __future__ import annotations

import asyncio

from ktem import brained_search_bridge as bridge


def test_verifier_is_async_prompt_to_text_and_forwards_the_prompt(monkeypatch):
    prompts = []

    async def fake_llm(prompt):
        prompts.append(prompt)
        return "SUPPORTED"

    monkeypatch.setattr(bridge, "_llm_callable", lambda *a, **k: fake_llm)

    verifier = bridge._make_verifier()
    assert verifier is not None
    raw = asyncio.run(verifier("Affirmation : MCP est un protocole."))

    assert raw == "SUPPORTED"
    assert prompts == ["Affirmation : MCP est un protocole."]
