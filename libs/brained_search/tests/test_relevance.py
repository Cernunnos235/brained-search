"""Tests des métriques de pertinence et du gold set livré.

Tout est hors ligne : des classements fabriqués, la vérité terrain du fichier
``data/gold_consumer_fr.json``, aucun appel réseau.

Les valeurs attendues sont calculées à la main : gain linéaire (la note du
gold), ``log2`` du rang pour le nDCG.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from brained_search import relevance

#: Gold minimal : deux officielles (note 2) et une non officielle (note 1).
GOLD = [
    {"domain": "ameli.fr", "grade": 2, "official": True},
    {"domain": "service-public.gouv.fr", "grade": 2, "official": True},
    {"url": "https://www.quechoisir.org/conseils/", "grade": 1, "official": False},
]


def _passage(url: str, source: str = "") -> SimpleNamespace:
    return SimpleNamespace(url=url, source=source or url, title="", text="")


def test_perfect_ranking_scores_one():
    ranked = [
        "https://www.ameli.fr/assure/sante",
        "https://www.service-public.gouv.fr/particuliers",
        "https://www.quechoisir.org/conseils/",
    ]

    assert relevance.ndcg_at_k(ranked, GOLD, 10) == 1.0
    assert relevance.mrr_at_k(ranked, GOLD, 10) == 1.0
    assert relevance.recall_at_k(ranked, GOLD, 10) == 1.0


def test_known_partial_ordering():
    """B (note 1) puis un intrus puis A (note 2) : nDCG calculé à la main."""
    gold = [
        {"url": "https://a.example/x", "grade": 2, "official": True},
        {"url": "https://b.example/y", "grade": 1, "official": False},
    ]
    ranked = [
        "https://b.example/y",
        "https://c.example/rien",
        "https://a.example/x",
    ]
    # DCG = 1/log2(2) + 0 + 2/log2(4) = 2 ; idéal = 2 + 1/log2(3)
    expected = 2.0 / (2.0 + 1.0 / math.log2(3))

    assert relevance.ndcg_at_k(ranked, gold, 10) == pytest.approx(expected)
    # la première source pertinente est au rang 1 (B, note 1)
    assert relevance.mrr_at_k(ranked, gold, 10) == 1.0
    assert relevance.recall_at_k(ranked, gold, 10) == 1.0
    # tronqué avant A : seul B est retrouvé
    assert relevance.recall_at_k(ranked, gold, 2) == 0.5


def test_mrr_uses_the_first_hit_rank_and_respects_k():
    gold = [{"url": "https://a.example/x", "grade": 2, "official": True}]
    ranked = ["https://b.example/y", "https://c.example/z", "https://a.example/x"]

    assert relevance.mrr_at_k(ranked, gold, 10) == pytest.approx(1 / 3)
    assert relevance.mrr_at_k(ranked, gold, 2) == 0.0
    assert relevance.ndcg_at_k(ranked, gold, 2) == 0.0


def test_domain_matching_is_suffix_bounded():
    gold = [{"domain": "ameli.fr", "grade": 2, "official": True}]

    assert relevance.recall_at_k(["https://www.ameli.fr/assure"], gold, 10) == 1.0
    assert relevance.recall_at_k(["https://assure.ameli.fr/page"], gold, 10) == 1.0
    # ni un domaine qui se termine pareil sans être un sous-domaine…
    assert relevance.recall_at_k(["https://faux-ameli.fr/page"], gold, 10) == 0.0
    # …ni un autre domaine
    assert relevance.recall_at_k(["https://ameli.com/page"], gold, 10) == 0.0


def test_url_matching_ignores_tracking_and_fragment():
    gold = [
        {
            "url": "https://www.quechoisir.org/conseils/",
            "grade": 1,
            "official": False,
        }
    ]
    ranked = ["HTTPS://www.QueChoisir.org/conseils?utm_source=news#haut"]

    assert relevance.recall_at_k(ranked, gold, 10) == 1.0
    assert relevance.ndcg_at_k(ranked, gold, 10) == 1.0


def test_authority_share_counts_official_domains_only():
    ranked = [
        "https://www.ameli.fr/assure",
        "https://www.service-public.gouv.fr/particuliers",
        "https://www.quechoisir.org/conseils/",
    ]

    assert relevance.authority_share_at_k(ranked, GOLD, 5) == pytest.approx(2 / 3)
    # à k = 2, les deux premières sont officielles
    assert relevance.authority_share_at_k(ranked, GOLD, 2) == 1.0
    # non officielle seule, ou top-k vide
    assert relevance.authority_share_at_k(ranked[2:], GOLD, 5) == 0.0
    assert relevance.authority_share_at_k([], GOLD, 5) == 0.0


def test_authority_share_reads_the_official_flag_not_the_domain():
    """Un domaine officiel marqué ``official: false`` ne compte pas."""
    gold = [{"domain": "ameli.fr", "grade": 1, "official": False}]

    assert relevance.authority_share_at_k(["https://www.ameli.fr/x"], gold, 5) == 0.0


def _write_gold(tmp_path, cases):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps({"cases": cases}, ensure_ascii=False), encoding="utf-8")
    return path


def _valid_case(**overrides):
    case = {
        "id": "cas-1",
        "query": "Une question de consommateur.",
        "category": "general",
        "lang": "fr",
        "country": "fr",
        "relevant": [
            {"domain": "service-public.gouv.fr", "grade": 2, "official": True}
        ],
    }
    case.update(overrides)
    return case


def test_load_gold_normalises_a_valid_file(tmp_path):
    path = _write_gold(
        tmp_path,
        [
            _valid_case(
                expect=[" Pièces justificatives ", "Mairie", "  "],
                relevant=[
                    {
                        "url": "https://www.service-public.gouv.fr/particuliers",
                        "grade": 2,
                        "official": True,
                    },
                    {"domain": "www.quechoisir.org", "grade": 1, "official": False},
                ],
            )
        ],
    )

    loaded = relevance.load_gold(path)

    assert len(loaded) == 1
    case = loaded[0]
    assert case["id"] == "cas-1"
    assert case["expect"] == ["pieces justificatives", "mairie"]
    assert case["relevant"] == [
        {
            "url": "https://www.service-public.gouv.fr/particuliers",
            "grade": 2,
            "official": True,
        },
        {"domain": "www.quechoisir.org", "grade": 1, "official": False},
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"cases": []},
        {"cases": [_valid_case(query="")]},
        {"cases": [_valid_case(id="")]},
        {"cases": [_valid_case(relevant=[])]},
        {"cases": [_valid_case(relevant=[{"url": "https://a.example/x"}])]},
        {
            "cases": [
                _valid_case(
                    relevant=[
                        {"url": "https://a.example/x", "grade": 3, "official": True}
                    ]
                )
            ]
        },
        {
            "cases": [
                _valid_case(
                    relevant=[
                        {"url": "https://a.example/x", "grade": 2, "official": "oui"}
                    ]
                )
            ]
        },
        {"cases": [_valid_case(relevant=[{"grade": 2, "official": True}])]},
        {
            "cases": [
                _valid_case(
                    relevant=[
                        {"url": "ftp://a.example/x", "grade": 2, "official": True}
                    ]
                )
            ]
        },
        {
            "cases": [
                _valid_case(
                    relevant=[
                        {
                            "domain": "https://a.example/x",
                            "grade": 2,
                            "official": True,
                        }
                    ]
                )
            ]
        },
        {"cases": [_valid_case(), _valid_case()]},
    ],
)
def test_load_gold_rejects_malformed_data(tmp_path, payload):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        relevance.load_gold(path)


def test_load_gold_rejects_non_json_and_missing_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{pas du json", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON"):
        relevance.load_gold(bad)
    with pytest.raises(ValueError, match="illisible"):
        relevance.load_gold(tmp_path / "absent.json")


def test_gold_cases_keep_the_benchmark_case_shape():
    gold = [
        _valid_case(
            expect=["Pièces justificatives", "Mairie"],
            relevant=[
                {"domain": "ameli.fr", "grade": 2, "official": True},
                {"domain": "quechoisir.org", "grade": 1, "official": False},
            ],
        )
    ]

    cases = relevance.gold_cases(gold)

    assert cases == [
        {
            "id": "cas-1",
            "category": "general",
            "brief": "Une question de consommateur.",
            "query": "Une question de consommateur.",
            "expect": ["pieces justificatives", "mairie"],
            "relevant": [
                {"domain": "ameli.fr", "grade": 2, "official": True},
                {"domain": "quechoisir.org", "grade": 1, "official": False},
            ],
        }
    ]


def test_evaluate_passages_returns_the_four_benchmark_metrics():
    passages = [
        _passage("https://www.ameli.fr/assure"),
        _passage("https://www.quechoisir.org/conseils/"),
    ]

    metrics = relevance.evaluate_passages(passages, {"relevant": GOLD})

    assert set(metrics) == set(relevance.RELEVANCE_METRICS)
    # seules deux des trois sources du gold sont classées : l'idéal en compte
    # trois (2, 2, 1), le classement deux (2, 1)
    ideal = 2 + 2 / math.log2(3) + 1 / 2
    assert metrics["ndcg_at_10"] == pytest.approx((2 + 1 / math.log2(3)) / ideal)
    assert metrics["mrr_at_10"] == 1.0
    assert metrics["recall_at_20"] == pytest.approx(2 / 3)
    assert metrics["authority_share_at_5"] == pytest.approx(1 / 2)


def test_evaluate_passages_deduplicates_urls_and_uses_source_fallback():
    passages = [
        _passage("https://www.ameli.fr/a"),
        _passage("https://www.ameli.fr/a"),
        SimpleNamespace(url=None, source="https://www.quechoisir.org/conseils/"),
    ]

    metrics = relevance.evaluate_passages(passages, {"relevant": GOLD})

    # deux documents distincts seulement : le doublon ne gonfle pas le rappel
    assert metrics["recall_at_20"] == pytest.approx(2 / 3)
    assert metrics["authority_share_at_5"] == pytest.approx(1 / 2)


def test_evaluate_passages_is_none_without_gold_relevance():
    passages = [_passage("https://www.ameli.fr/assure")]

    for gold_case in ({}, {"relevant": []}, []):
        metrics = relevance.evaluate_passages(passages, gold_case)
        assert metrics == dict.fromkeys(relevance.RELEVANCE_METRICS)


def test_the_shipped_gold_set_is_valid_and_complete():
    cases = relevance.load_gold(relevance.DEFAULT_GOLD_PATH)

    assert len(cases) == 20
    assert all(len(case["relevant"]) >= 3 for case in cases)
    assert all(case["lang"] == "fr" and case["country"] == "fr" for case in cases)
    assert (
        sum(1 for case in cases for entry in case["relevant"] if entry["official"]) > 0
    )
    # 7 démarches (legal), 6 santé (medical), 7 consommation (general)
    counts = {category: 0 for category in ("legal", "medical", "general")}
    for case in cases:
        counts[case["category"]] += 1
    assert counts == {"legal": 7, "medical": 6, "general": 7}
    # une note 2 est toujours officielle, une note 1 jamais
    for case in cases:
        for entry in case["relevant"]:
            assert entry["grade"] == (2 if entry["official"] else 1)


def test_main_validates_the_gold_file(capsys):
    assert relevance.main([]) == 0
    out = capsys.readouterr().out
    assert "20 cas" in out
    assert "demarches-carte-identite" in out
    assert len(out.strip().splitlines()) == 21

    assert relevance.main(["/absent/gold.json"]) == 1
    assert "invalide" in capsys.readouterr().out
