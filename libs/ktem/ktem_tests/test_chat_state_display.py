"""Diagnostic de l'état de raisonnement : des clés, jamais du contenu.

L'onglet CHAT journalise la **forme** de l'état passé au pipeline (ses clés),
pas ses valeurs : l'état porte l'utilisateur et, pour les agents, l'objectif,
les contraintes, l'hypothèse et le dernier ``change_id`` d'une conversation.
Un ``print`` de l'état entier fuirait ce contenu dans les journaux du serveur.
"""

from __future__ import annotations

from pathlib import Path

from ktem.pages.chat import _state_key_names

CHAT_PAGE = (
    Path(__file__).resolve().parents[1] / "ktem" / "pages" / "chat" / "__init__.py"
)


def test_only_the_keys_of_a_state_are_returned():
    state = {
        "app": {"user_id": 7, "regen": True},
        "app_ref": object(),
        "pipeline": {"sessions": {"conv": {"objective": "objectif privé"}}},
    }

    assert _state_key_names(state) == {
        "app": ["regen", "user_id"],
        "pipeline": ["sessions"],
    }


def test_no_value_of_the_state_leaks_in_the_diagnostic():
    state = {
        "pipeline": {
            "sessions": {
                "conv": {
                    "objective": "objectif privé",
                    "constraints": ["contrainte privée"],
                    "hypothesis": "hypothèse privée",
                    "change_id": "abc123def456",
                }
            }
        }
    }

    rendered = repr(_state_key_names(state))

    assert "sessions" in rendered
    for value in (
        "objectif privé",
        "contrainte privée",
        "hypothèse privée",
        "abc123def456",
    ):
        assert value not in rendered


def test_a_missing_or_empty_state_is_safe():
    assert _state_key_names(None) == {}
    assert _state_key_names({}) == {}
    assert _state_key_names({"pipeline": "texte"}) == {}


def test_the_chat_page_never_prints_the_state_content():
    source = CHAT_PAGE.read_text(encoding="utf-8")

    assert 'print("Reasoning state", reasoning_state)' not in source
    assert 'print("Reasoning state keys", _state_key_names(reasoning_state))' in source
    for field in ("objective", "constraints", "hypothesis", "change_id"):
        printed = [
            line for line in source.splitlines() if "print(" in line and field in line
        ]
        assert not printed, f"{field} ne doit jamais être imprimé : {printed}"
