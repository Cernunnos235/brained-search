"""Signal de l'utilisateur : journal borné, rattachement, refus, métriques.

Le taux d'affirmations vérifiées mesure la cohérence avec les sources, pas la
pertinence : ce journal est le seul à porter le jugement humain. Ces tests
fixent le rattachement par ``search_id``, le refus d'un avis non rattachable,
la rotation du fichier et le croisement avec le journal des recherches.
"""

from __future__ import annotations

import json

import pytest
from brained_search import feedback


def test_a_verdict_is_recorded_with_its_search_id(tmp_path):
    path = tmp_path / feedback.FEEDBACK_FILE_NAME

    entry = feedback.record(
        path,
        "abc123",
        "good",
        opened_sources=["w1", "w1", "r2"],
        comment="  réponse   claire  ",
        profile="balanced",
    )

    assert entry["search_id"] == "abc123"
    assert entry["verdict"] == "good"
    assert entry["opened_sources"] == ["w1", "r2"]
    assert entry["comment"] == "réponse claire"
    assert json.loads(path.read_text(encoding="utf-8").strip()) == entry


def test_an_unattachable_or_unknown_verdict_is_refused(tmp_path):
    path = tmp_path / feedback.FEEDBACK_FILE_NAME

    with pytest.raises(ValueError, match="search_id"):
        feedback.record(path, "", "good")
    with pytest.raises(ValueError, match="verdict"):
        feedback.record(path, "abc", "peut-être")
    assert feedback.load(path) == []


def test_the_last_verdict_wins_but_history_is_kept(tmp_path):
    path = tmp_path / feedback.FEEDBACK_FILE_NAME

    feedback.record(path, "abc", "good")
    feedback.record(path, "abc", "bad")

    assert len(feedback.load(path)) == 2
    assert feedback.latest(path)["verdict"] == "bad"


def test_the_file_is_bounded(tmp_path):
    path = tmp_path / feedback.FEEDBACK_FILE_NAME

    for index in range(12):
        feedback.record(path, f"s{index}", "good", max_records=5)

    entries = feedback.load(path)
    assert len(entries) == 5
    assert entries[0]["search_id"] == "s11"


def test_the_summary_counts_and_names_the_bad_searches(tmp_path):
    path = tmp_path / feedback.FEEDBACK_FILE_NAME
    feedback.record(path, "s1", "good", profile="balanced", comment="ok")
    feedback.record(path, "s2", "bad", profile="balanced")
    feedback.record(path, "s3", "bad", profile="fast")

    summary = feedback.summary(path)

    assert summary["entries"] == 3
    assert summary["good"] == 1 and summary["bad"] == 2
    assert summary["ratio"] == 0.333
    assert summary["with_comment"] == 1
    assert summary["by_profile"]["balanced"] == {"good": 1, "bad": 1}
    assert summary["by_profile"]["fast"] == {"good": 0, "bad": 1}
    assert summary["bad_search_ids"] == ["s3", "s2"]


def test_joining_a_run_gives_the_verdict_of_each_search(tmp_path):
    path = tmp_path / feedback.FEEDBACK_FILE_NAME
    feedback.record(path, "s1", "good")
    feedback.record(path, "s2", "bad")

    joined = feedback.join(
        [
            {"search_id": "s1", "duration_s": 12.0},
            {"search_id": "s2", "duration_s": 30.0},
            {"search_id": "s3", "duration_s": 20.0},
        ],
        feedback.load(path),
    )

    assert joined["counts"] == {"good": 1, "bad": 1, "sans avis": 1}
    assert [row["feedback"] for row in joined["searches"]] == [
        "good",
        "bad",
        "sans avis",
    ]


def test_a_corrupted_line_is_ignored(tmp_path):
    path = tmp_path / feedback.FEEDBACK_FILE_NAME
    path.write_text('{"search_id": "s1", "verdict": "good"}\n{ pas du json\n', "utf-8")

    assert [entry["search_id"] for entry in feedback.load(path)] == ["s1"]
