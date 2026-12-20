"""Fusion RRF par familles d'index : un index ne vote qu'une fois par URL.

Les moteurs ne sont pas indépendants — Startpage, Decodo, ReefAPI et SerpApi
lisent l'index Google, DuckDuckGo interroge Bing. Additionner leurs rangs
comptait deux fois le même document ; ``rrf_by_family`` plafonne la
contribution d'un couple ``(url, famille)`` à son maximum.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search.fusion import (  # noqa: E402
    INDEX_FAMILIES,
    rrf,
    rrf_by_family,
)
from brained_search.providers.base import SearchHit  # noqa: E402

K = 60


def _hit(url: str, engine: str) -> SearchHit:
    return SearchHit(title=url, url=url, snippet="extrait", engine=engine)


def _by_engine(*engines: str) -> list[list[SearchHit]]:
    """Un classement d'un hit par moteur, tous sur la même URL."""
    return [[_hit("https://a.example/x", engine)] for engine in engines]


def _score(lists, *, weights=None) -> tuple[float, list[str]]:
    ranked, families = rrf_by_family(
        lists,
        k=K,
        id_of=lambda h: h.url,
        weights=weights,
        family_of=lambda h: h.engine,
    )
    assert len(ranked) == 1
    return ranked[0][1], families[ranked[0][0].url]


class FamilyTableTests(unittest.TestCase):
    def test_mirrors_map_to_the_index_they_read(self):
        for name in ("startpage", "decodo", "reefapi", "keenable", "serpapi"):
            self.assertEqual(INDEX_FAMILIES[name], "google", name)
        self.assertEqual(INDEX_FAMILIES["duckduckgo"], "bing")

    def test_unknown_engine_is_its_own_family(self):
        self.assertNotIn("brave", INDEX_FAMILIES)
        score, families = _score(_by_engine("brave"))
        self.assertEqual(families, ["brave"])
        self.assertAlmostEqual(score, 1 / (K + 1))


class OneVotePerFamilyTests(unittest.TestCase):
    def test_two_mirrors_of_one_index_count_once(self):
        same_index, families = _score(_by_engine("google", "startpage"))
        two_indexes, two_families = _score(_by_engine("google", "brave"))
        self.assertEqual(families, ["google"])
        self.assertEqual(two_families, ["brave", "google"])
        self.assertAlmostEqual(same_index, 1 / (K + 1))
        self.assertAlmostEqual(two_indexes, 2 / (K + 1))
        self.assertLess(same_index, two_indexes)

    def test_the_best_rank_of_a_family_wins_not_the_sum(self):
        # Google au rang 1 et Startpage au rang 3 : la famille garde 1/61,
        # l'addition aurait donné 1/61 + 1/63
        lists = [
            [_hit("https://a.example/x", "google")],
            [_hit("https://b.example/y", "mojeek"), _hit("https://a.example/x", "startpage")],
        ]
        ranked, families = rrf_by_family(
            lists, k=K, id_of=lambda h: h.url, family_of=lambda h: h.engine
        )
        scores = {hit.url: score for hit, score in ranked}
        self.assertEqual(families["https://a.example/x"], ["google"])
        self.assertAlmostEqual(scores["https://a.example/x"], 1 / (K + 1))
        self.assertAlmostEqual(scores["https://b.example/y"], 1 / (K + 1))
        # égalité de score : départage alphabétique, comme ``rrf``
        self.assertEqual([hit.url for hit, _ in ranked][0], "https://a.example/x")

    def test_weights_do_not_resurrect_a_second_vote(self):
        # la variante (poids 0,7) redisait la même chose que Google : la
        # famille garde la contribution la plus forte, pas la somme
        score, _ = _score(_by_engine("google", "startpage"), weights=[1.0, 0.7])
        self.assertAlmostEqual(score, 1 / (K + 1))

    def test_missing_engine_falls_back_to_unknown(self):
        ranked, families = rrf_by_family(
            [[_hit("https://a.example/x", "")]],
            k=K,
            id_of=lambda h: h.url,
            family_of=lambda h: None,
        )
        self.assertEqual(families["https://a.example/x"], ["unknown"])
        # et « unknown » reste distinct d'un vrai index
        score, families = _score(_by_engine("google", ""))
        self.assertEqual(families, ["google", "unknown"])
        self.assertAlmostEqual(score, 2 / (K + 1))


class CorroborationTests(unittest.TestCase):
    def test_corroboration_counts_indexes_not_engines(self):
        ranked, families = rrf_by_family(
            _by_engine("google", "startpage", "decodo", "brave"),
            k=K,
            id_of=lambda h: h.url,
            family_of=lambda h: h.engine,
        )
        self.assertEqual(families[ranked[0][0].url], ["brave", "google"])
        self.assertEqual(len(families[ranked[0][0].url]), 2)

    def test_families_are_sorted_and_per_identifier(self):
        lists = [
            [_hit("https://a.example/x", "mojeek"), _hit("https://b.example/y", "google")],
            [_hit("https://b.example/y", "startpage")],
        ]
        ranked, families = rrf_by_family(
            lists, k=K, id_of=lambda h: h.url, family_of=lambda h: h.engine
        )
        self.assertEqual(
            families, {"https://a.example/x": ["mojeek"], "https://b.example/y": ["google"]}
        )
        # google et startpage ne font qu'une voix : égalité, départage alphabétique
        self.assertEqual([hit.url for hit, _ in ranked][0], "https://a.example/x")


class EqualityWithRrfTests(unittest.TestCase):
    def test_same_ranking_when_every_family_is_distinct(self):
        lists = [
            [
                _hit("https://a.example/1", "google"),
                _hit("https://b.example/2", "brave"),
            ],
            [
                _hit("https://c.example/3", "mojeek"),
                _hit("https://a.example/1", "qwant"),
            ],
            [_hit("https://d.example/4", "seznam")],
        ]
        weights = [1.0, 0.7, 1.0]
        plain = rrf(lists, k=K, id_of=lambda h: h.url, weights=weights)
        by_family, families = rrf_by_family(
            lists,
            k=K,
            id_of=lambda h: h.url,
            weights=weights,
            family_of=lambda h: h.engine,
        )
        self.assertEqual(
            [hit.url for hit, _ in plain], [hit.url for hit, _ in by_family]
        )
        for (_, expected), (_, got) in zip(plain, by_family):
            self.assertAlmostEqual(got, expected)
        # chaque identifiant n'a été trouvé qu'une fois par famille : c'est la
        # condition d'égalité avec ``rrf``
        self.assertEqual(families["https://a.example/1"], ["google", "qwant"])

    def test_equality_holds_for_untagged_hits(self):
        """Sans étiquette, la famille d'un hit est son moteur : donc unique."""
        lists = [
            [_hit("https://a.example/1", "google")],
            [_hit("https://b.example/2", "brave")],
        ]
        plain = rrf(lists, k=K, id_of=lambda h: h.url)
        by_family, _ = rrf_by_family(lists, k=K, id_of=lambda h: h.url)
        self.assertEqual(
            [(hit.url, round(score, 12)) for hit, score in plain],
            [(hit.url, round(score, 12)) for hit, score in by_family],
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
