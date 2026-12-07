"""Tests du SERP Decodo (Google, US/anglais par défaut) — 4.md §4.26.

Quatre propriétés sont vérifiées ici :

- **la requête** : ``{"query", "gl": "US", "locale": "en", "page": 1}`` par
  défaut, puis la **langue du groupe** décide du couple pays/langue
  (``fr`` → Google France en français, ``fr-CA`` → Google Canada, ``en-GB``
  → Google Royaume-Uni ; sans langue, les défauts réglés s'appliquent) et
  ``geo`` n'est pas envoyé (Decodo lui donnerait la priorité sur ``gl``) ;
- **le parsing** : ``organic[]`` normalisé, ``original_link`` préféré à
  ``link`` (les résultats passent par ``google.com/goto``), déduplication, URL
  inutilisables écartées ;
- **les pannes** : ``status: faulted`` est une erreur nommée, une clé absente
  est nommée avant tout appel, un cache hit n'émet aucune requête.

Aucun réseau : le transport HTTP est simulé.
"""

from __future__ import annotations

import json
import unittest

import httpx
from brained_search.providers.decodo import DecodoProvider

DECODO_BODY = {
    "status": "done",
    "url": "https://www.google.com/search?hl=en&gl=US&q=rust+memory+safety",
    "search_parameters": {
        "engine": "search",
        "query": "rust memory safety",
        "locale": "en",
        "gl": "US",
    },
    "organic": [
        {
            "rank": 1,
            "title": "Meet Safe and Unsafe - The Rustonomicon",
            "link": "https://doc.rust-lang.org/nomicon/meet-safe-and-unsafe.html",
            "description": "Rust's memory safety guarantees explained.",
            "extensions": [],
        },
        {
            "rank": 2,
            "title": "Redirected result",
            "link": "https://www.google.com/goto?url=CAEShgEBxCJF1",
            "original_link": (
                "https://stanford-cs242.github.io/f18/lectures/"
                "05-1-rust-memory-safety.html"
            ),
            "description": "Lecture notes.",
        },
        {
            "rank": 3,
            "title": "Rebond sans cible",
            "link": "https://www.google.com/goto?url=abc",
        },
        {
            "rank": 4,
            "title": "Doublon",
            "link": "https://doc.rust-lang.org/nomicon/meet-safe-and-unsafe.html",
        },
        {"rank": 5, "title": "Sans hôte", "link": "http:///go/v1/promo"},
        {
            "rank": 6,
            "title": "Reddit discussion",
            "link": (
                "https://www.reddit.com/r/rust/comments/1f59yz3/" "what_does_memorysafe"
            ),  # slash final retiré
            "description": "",
        },
    ],
}


def _provider(handler=None, **kwargs) -> DecodoProvider:
    """Fournisseur branché sur un transport simulé."""
    provider = DecodoProvider("test-key", **{"max_retries": 0, **kwargs})

    def _default(request):
        return httpx.Response(200, json=DECODO_BODY)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler or _default))
    provider._client = lambda: client  # type: ignore[method-assign]
    return provider


# --------------------------------------------------------------------- requête
def test_payload_defaults_to_google_us_in_english():
    provider = DecodoProvider("k")
    payload = provider.build_payload("rust memory safety")
    assert payload == {
        "query": "rust memory safety",
        "gl": "US",
        "locale": "en",
        "page": 1,
    }
    # ``geo`` l'emporterait sur ``gl`` : il n'est jamais envoyé
    assert "geo" not in payload
    assert "api_key" not in payload


def test_scope_follows_the_group_language():
    """US/en par défaut ; la langue du groupe décide sinon (BCP 47).

    Une langue seule prend son pays usuel, une langue-région prend la région,
    et une langue hors table garde le pays réglé.
    """
    provider = DecodoProvider("k", gl="US", locale="en")
    assert provider.scope(None) == ("US", "en")
    assert provider.scope([]) == ("US", "en")
    assert provider.scope(["en"]) == ("US", "en")
    assert provider.scope(["fr"]) == ("FR", "fr")
    assert provider.scope(["fr-CA"]) == ("CA", "fr")
    assert provider.scope(["en-GB"]) == ("GB", "en")
    assert provider.scope(["zh"]) == ("CN", "zh")
    assert provider.scope(["xx"]) == ("US", "xx")
    # un réglage localisé reste le défaut quand aucun groupe ne parle
    assert DecodoProvider("k", gl="FR", locale="fr").scope(None) == ("FR", "fr")


def test_payload_can_be_reconfigured_or_localised():
    payload = DecodoProvider("k", gl="FR", locale="fr", uule="Paris").build_payload("q")
    assert payload["gl"] == "FR"
    assert payload["locale"] == "fr"
    assert payload["uule"] == "Paris"


def test_caller_domains_become_operators():
    provider = DecodoProvider("k")
    payload = provider.build_payload(
        "rag", include_domains=["python.org"], exclude_domains=["spam.example"]
    )
    assert payload["query"] == "rag site:python.org -site:spam.example"


# --------------------------------------------------------------------- parsing
def test_organic_results_prefer_original_link_and_are_deduplicated():
    hits, dropped = DecodoProvider("k").parse_hits(DECODO_BODY, "rust memory safety")
    assert [h.url for h in hits] == [
        "https://doc.rust-lang.org/nomicon/meet-safe-and-unsafe.html",
        "https://stanford-cs242.github.io/f18/lectures/05-1-rust-memory-safety.html",
        "https://www.reddit.com/r/rust/comments/1f59yz3/"
        "what_does_memorysafe",  # slash final retiré
    ]
    # rebond sans ``original_link``, doublon, URL sans hôte
    assert dropped == 3
    assert hits[0].engine == "google"
    assert hits[0].title.startswith("Meet Safe and Unsafe")
    assert hits[0].snippet == "Rust's memory safety guarantees explained."
    assert hits[0].query == "rust memory safety"


def test_an_empty_or_faulted_payload_yields_no_hit():
    provider = DecodoProvider("k")
    assert provider.parse_hits({}, "q") == ([], 0)
    assert provider.parse_hits({"organic": "x"}, "q") == ([], 0)
    assert provider.parse_hits({"organic": []}, "q") == ([], 0)


# ------------------------------------------------------------------------ cache
class DecodoCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_follows_the_group_language(self):
        """La langue du groupe atteint le corps de la requête réellement émis
        (BCP 47) ; sans langue, les défauts réglés s'appliquent."""
        calls: list = []

        def handler(request):
            calls.append(json.loads(request.content))
            return httpx.Response(200, json=DECODO_BODY)

        provider = _provider(handler)
        await provider.search("récit historique", lang=["fr"], use_cache=False)
        await provider.search("histoire du Québec", lang=["fr-CA"], use_cache=False)
        await provider.search("rust memory safety", use_cache=False)
        self.assertEqual(
            [(call["gl"], call["locale"]) for call in calls],
            [("FR", "fr"), ("CA", "fr"), ("US", "en")],
        )

    async def test_a_cache_hit_does_not_issue_a_second_http_request(self):
        calls: list = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, json=DECODO_BODY)

        provider = _provider(handler)
        self.assertEqual(len(await provider.search("rust memory safety")), 3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(await provider.search("rust memory safety")), 3)
        self.assertEqual(len(calls), 1)

    async def test_a_faulted_status_is_named(self):
        def handler(request):
            return httpx.Response(
                200, json={"status": "faulted", "error": "target throttled"}
            )

        provider = _provider(handler)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("q", use_cache=False)
        self.assertIn("faulted", str(ctx.exception))
        self.assertIn("target throttled", str(ctx.exception))

    async def test_a_http_error_is_named_without_the_key(self):
        def handler(request):
            return httpx.Response(401, text="Invalid token test-key")

        provider = _provider(handler)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("q", use_cache=False)
        message = str(ctx.exception)
        self.assertIn("Decodo HTTP 401", message)
        self.assertNotIn("test-key", message)

    async def test_missing_key_is_reported_before_any_call(self):
        with self.assertRaises(RuntimeError) as ctx:
            await DecodoProvider("").search("q", use_cache=False)
        self.assertIn("DECODO_API_KEY", str(ctx.exception))

    async def test_a_timeout_is_named(self):
        def handler(request):
            raise httpx.ReadTimeout("muet", request=request)

        provider = _provider(handler)
        with self.assertRaises(RuntimeError) as ctx:
            await provider.search("q", use_cache=False)
        self.assertIn("pas de réponse", str(ctx.exception))
