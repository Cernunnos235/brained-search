"""Tests du cache TTL (brained_search.cache).

Deux propriétés sont vérifiées ici :

- **symétrie en cas de panne** : quand le backend partagé (Valkey/Redis)
  échoue, ``get`` et ``set`` basculent ensemble en mémoire. L'ancien code
  écrivait en mémoire quand ``set`` échouait alors que ``get`` continuait
  d'interroger Redis : les valeurs écrites n'étaient jamais relues ;
- **bornes du backend mémoire** : plafond en octets (et non seulement en
  nombre d'entrées), éviction LRU (une entrée relue survit), et refus d'une
  entrée plus grosse que le plafond.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search.cache import TTLCache  # noqa: E402


class _FailingBackend:
    """Backend partagé factice : ``get`` et/ou ``setex`` en panne."""

    def __init__(self, *, fail_get: bool = False, fail_set: bool = False):
        self.fail_get = fail_get
        self.fail_set = fail_set
        self.gets: list[str] = []
        self.sets: list[str] = []

    def get(self, key):
        self.gets.append(key)
        if self.fail_get:
            raise ConnectionError("backend down")
        return None

    def setex(self, key, ttl, value):
        self.sets.append(key)
        if self.fail_set:
            raise ConnectionError("backend down")
        return True


def _cache_with(backend: _FailingBackend, **kwargs) -> TTLCache:
    cache = TTLCache(**kwargs)
    cache._url = "redis://valkey:6379/1"  # pour le message de repli
    cache._redis = backend
    return cache


class FailureSymmetryTests(unittest.TestCase):
    def test_value_written_after_a_failed_set_is_readable(self):
        """``set`` en échec → mémoire ; ``get`` doit interroger la même mémoire."""
        backend = _FailingBackend(fail_set=True)
        cache = _cache_with(backend)

        cache.set("page", {"url": "https://a.example"}, {"text": "contenu"})

        self.assertTrue(cache.degraded)
        self.assertEqual(
            cache.get("page", {"url": "https://a.example"})["text"], "contenu"
        )
        # une seule tentative sur le backend : le reste va en mémoire
        self.assertEqual(len(backend.sets), 1)

    def test_failed_read_does_not_split_the_cache(self):
        """``get`` en échec → mémoire, et ``set`` n'écrit plus dans Redis."""
        backend = _FailingBackend(fail_get=True)
        cache = _cache_with(backend)

        self.assertIsNone(cache.get("page", {"url": "https://b.example"}))
        cache.set("page", {"url": "https://b.example"}, {"text": "relu"})

        self.assertEqual(backend.sets, [], "l'écriture doit suivre le drapeau du get")
        self.assertEqual(
            cache.get("page", {"url": "https://b.example"})["text"], "relu"
        )

    def test_working_backend_is_still_used(self):
        """Pas de panne : le backend partagé reste la seule écriture."""
        backend = _FailingBackend()
        cache = _cache_with(backend)

        cache.set("page", {"url": "https://c.example"}, {"text": "x"})

        self.assertFalse(cache.degraded)
        self.assertEqual(len(backend.sets), 1)
        self.assertEqual(cache.memory_bytes, 0)

    def test_unreadable_entry_does_not_condemn_the_backend(self):
        """Une entrée corrompue est un miss, pas une panne."""
        backend = _FailingBackend()
        backend.get = lambda key: b"{pas du json"
        cache = _cache_with(backend)

        self.assertIsNone(cache.get("page", {"url": "https://d.example"}))
        self.assertFalse(cache.degraded)


class MemoryBoundTests(unittest.TestCase):
    def test_memory_is_bounded_in_bytes(self):
        """Le plafond est en octets : les plus anciennes entrées partent."""
        cache = TTLCache(max_size=100, max_bytes=300)
        for i in range(10):
            cache.set("page", {"i": i}, {"text": "x" * 60})

        self.assertLessEqual(cache.memory_bytes, 300)
        self.assertLess(len(cache._mem), 10)
        # la dernière écrite est toujours là
        self.assertIsNotNone(cache.get("page", {"i": 9}))

    def test_max_size_is_a_per_entry_bound(self):
        cache = TTLCache(max_size=3)
        for i in range(5):
            cache.set("page", {"i": i}, {"text": "x"})

        self.assertEqual(len(cache._mem), 3)
        self.assertEqual(
            [k for k in cache._mem], [cache._key("page", {"i": i}) for i in (2, 3, 4)]
        )

    def test_get_refreshes_the_lru_order(self):
        """Une entrée relue ne doit pas être la première évincée."""
        cache = TTLCache(max_size=2)
        cache.set("page", {"i": 0}, {"text": "a"})
        cache.set("page", {"i": 1}, {"text": "b"})
        self.assertIsNotNone(cache.get("page", {"i": 0}))
        cache.set("page", {"i": 2}, {"text": "c"})

        self.assertIsNotNone(cache.get("page", {"i": 0}))
        self.assertIsNone(cache.get("page", {"i": 1}))
        self.assertIsNotNone(cache.get("page", {"i": 2}))

    def test_entry_bigger_than_the_bound_is_not_kept(self):
        cache = TTLCache(max_size=10, max_bytes=100)
        cache.set("page", {"url": "https://big.example"}, {"text": "x" * 500})

        self.assertEqual(cache.memory_bytes, 0)
        self.assertIsNone(cache.get("page", {"url": "https://big.example"}))


class TTLTests(unittest.TestCase):
    def test_expired_entries_are_not_served(self):
        cache = TTLCache(ttl_s=1)
        cache.set("page", {"url": "https://e.example"}, {"text": "court"}, ttl_s=1)
        with mock.patch(
            "brained_search.cache.time.monotonic", return_value=time.monotonic() + 5
        ):
            self.assertIsNone(cache.get("page", {"url": "https://e.example"}))

    def test_expiry_frees_the_byte_budget(self):
        cache = TTLCache(ttl_s=1, max_bytes=10_000)
        cache.set("page", {"i": 0}, {"text": "x" * 100})
        used = cache.memory_bytes
        self.assertGreater(used, 0)
        with mock.patch(
            "brained_search.cache.time.monotonic", return_value=time.monotonic() + 5
        ):
            self.assertIsNone(cache.get("page", {"i": 0}))
        self.assertEqual(cache.memory_bytes, 0)


if __name__ == "__main__":
    unittest.main()
