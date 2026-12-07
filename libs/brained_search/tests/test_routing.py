"""Routage langue × catégorie : moteurs SearXNG et API sollicitées (4.md §4.34).

Ce que ces tests protègent :

- la table des langues est **ordonnée** et cohérente (un pays, une locale) ;
- un moteur anglophone n'est pas interrogé pour un ensemble français, et un
  moteur germanophone n'est pas interrogé pour un ensemble anglais ;
- une catégorie sans moteur pour la langue (``medical`` en français) retombe sur
  les moteurs généraux de cette langue au lieu de rendre un ensemble muet ;
- le canal chinois n'est ouvert que pour un ensemble **chinois** d'une catégorie
  technique, et il est alors le seul appel payant de cet ensemble ;
- SearXNG reçoit un jeu de moteurs **par langue** dans une même recherche, et
  le cache distingue ces jeux.
"""

from __future__ import annotations

import asyncio
import unittest

import httpx
from brained_search import routing
from brained_search.categories import (
    BAIDU_CATEGORIES,
    CategorySourceRegistry,
    WebQuery,
    route_category,
)
from brained_search.providers.searxng import SearXNGProvider


class LanguageTableTests(unittest.TestCase):
    def test_only_languages_with_a_native_engine_are_described(self):
        """Une langue sans particularité n'a pas de ligne : elle est neutre."""
        codes = [lang.code for lang in routing.LANGUAGES]
        self.assertEqual(codes[0], "en", "l'anglais ouvre le tableau")
        self.assertEqual(len(codes), len(set(codes)), "aucun doublon")
        self.assertIn("zh", codes)
        self.assertIn("fr", codes)
        self.assertIn("cs", codes, "le tchèque est décrit par son moteur seznam")
        for lang in routing.LANGUAGES:
            self.assertTrue(
                lang.native or lang.code == "en",
                f"{lang.code} : une ligne sans moteur natif n'apporte rien",
            )
            self.assertEqual(
                routing.LANGUAGE_COUNTRIES[lang.code],
                lang.country,
                f"{lang.code} : deux tables ne doivent pas diverger",
            )
            self.assertTrue(lang.locale)

    def test_every_native_engine_is_declared_in_its_language(self):
        """Un moteur natif non déclaré serait envoyé à **toutes** les langues."""
        for lang in routing.LANGUAGES:
            for engine in lang.native:
                self.assertIn(
                    lang.code,
                    routing.languages_of(engine) or (),
                    f"{engine} : déclaré natif de {lang.code}",
                )

    def test_an_unknown_language_gets_its_own_neutral_profile(self):
        """Le bengali n'est pas l'anglais : il garde son code et sa locale."""
        profile = routing.language_profile("bn")
        self.assertEqual(profile.code, "bn")
        self.assertEqual(profile.locale, "bn")
        self.assertEqual(profile.native, ())
        self.assertEqual(routing.serp_scope("bn"), ("US", "bn"))
        # une langue de LANGUAGE_COUNTRIES mais sans moteur natif a son pays
        self.assertEqual(routing.serp_scope("da"), ("DK", "da"))
        # la région d'un code connu n'est pas perdue
        self.assertEqual(routing.country_of("fr-CA"), "CA")
        self.assertEqual(routing.serp_scope("en-GB"), ("GB", "en"))
        self.assertEqual(routing.serp_scope("pt"), ("PT", "pt"))

    def test_engines_absent_from_the_searxng_catalogue_are_not_declared(self):
        """``goo`` (japonais) a quitté le catalogue SearXNG : ne pas le déclarer.

        Déclaré natif du japonais, il partait en ``strict_engines`` et faisait
        échouer l'ensemble (« None of the engines configured for this category
        is loaded by SearXNG »).
        """
        self.assertNotIn("goo", routing.ENGINE_LANGUAGES)
        self.assertEqual(
            [lang.code for lang in routing.LANGUAGES if lang.native == ("goo",)], []
        )
        self.assertEqual(
            routing.fallback_engines("ja"),
            ["brave", "duckduckgo", "google", "startpage"],
        )

    def test_keyword_set_language_maps_to_a_serp_scope(self):
        for code in (
            "en",
            "fr",
            "de",
            "es",
            "it",
            "pt",
            "nl",
            "sv",
            "pl",
            "ru",
            "zh",
            "ja",
            "ko",
            "ar",
            "tr",
            "hi",
        ):
            gl, locale = routing.serp_scope(code)
            self.assertEqual(len(gl), 2, f"{code} : pays ISO à deux lettres")
            self.assertEqual(locale, code)


class EngineLanguageTests(unittest.TestCase):
    def test_english_only_engines_serve_english_only(self):
        for engine in (
            "github",
            "stackoverflow",
            "arxiv",
            "pubmed",
            "semantic scholar",
        ):
            self.assertTrue(routing.serves_language(engine, "en"), engine)
            self.assertFalse(routing.serves_language(engine, "fr"), engine)

    def test_native_engines_keep_their_language(self):
        self.assertFalse(routing.serves_language("gmx", "en"))
        self.assertTrue(routing.serves_language("gmx", "de"))
        self.assertTrue(routing.serves_language("qwant", "fr-FR"))
        self.assertFalse(routing.serves_language("qwant", "en"))
        self.assertTrue(routing.serves_language("baidu", "zh-Hans"))

    def test_unknown_engines_are_kept(self):
        """Un moteur absent de la table sert toutes les langues (règle 1)."""
        self.assertTrue(routing.serves_language("openalex", "ja"))
        self.assertEqual(
            routing.engines_for_language(["openalex", "gmx"], "ja"), ["openalex"]
        )

    def test_fallback_puts_native_engines_first(self):
        self.assertEqual(
            routing.fallback_engines("fr"),
            ["qwant", "brave", "duckduckgo", "google", "startpage"],
        )
        self.assertEqual(routing.fallback_engines("de")[0], "gmx")
        self.assertEqual(
            routing.fallback_engines("en"),
            ["brave", "duckduckgo", "google", "startpage"],
        )


class CategoryRoutingTests(unittest.TestCase):
    def test_a_category_without_engine_for_the_language_falls_back(self):
        """``medical`` n'a que des moteurs anglophones : en français, repli."""
        registry = CategorySourceRegistry()
        self.assertEqual(registry.searxng_engines("medical", 0, "en"), ["europepmc"])
        self.assertEqual(registry.searxng_engines("medical", 0, "fr"), ["qwant"])
        # sans langue (contrat d'origine, sélection explicite) : inchangé
        self.assertEqual(registry.searxng_engines("medical", 1), ["pubmed"])

    def test_the_next_engine_indexes_the_filtered_list(self):
        registry = CategorySourceRegistry()
        # ``it`` = github, stackoverflow, dblp, wikipedia : deux anglophones, et
        # les trois premiers sont servis par une **API** (§4.39) — l'instance ne
        # garde donc que ``wikipedia``, dans toutes les langues
        self.assertEqual(
            [registry.searxng_engines("it", i, "fr") for i in range(2)],
            [["wikipedia"], ["wikipedia"]],
        )
        self.assertEqual(
            [registry.searxng_engines("it", i, "en") for i in range(3)],
            [["wikipedia"], ["wikipedia"], ["wikipedia"]],
        )

    def test_dispatch_sends_the_filtered_engine_and_the_language(self):
        registry = CategorySourceRegistry()
        group = WebQuery(keywords=["RAG hybride"], language="fr", category="it")
        spec = registry.dispatch(group, 0)[0]
        self.assertEqual(spec["provider"], "searxng")
        self.assertEqual(spec["engines"], ["wikipedia"])
        self.assertEqual(spec["language"], "fr")

    def test_route_opens_baidu_only_for_a_chinese_technical_set(self):
        route = route_category("physics", "zh-Hans")
        self.assertTrue(route["baidu"])
        self.assertFalse(route["paid"], "un ensemble ne consomme qu'un quota")
        self.assertFalse(route["langsearch"])
        self.assertEqual(route["engines"][0], "baidu", "l'index chinois d'abord")
        self.assertIn("crossref", route["engines"], "la discipline reste interrogée")
        # chinois mais catégorie non technique : les moteurs habituels
        news = route_category("news", "zh-Hans")
        self.assertFalse(news["baidu"])
        self.assertTrue(news["paid"])
        # technique mais pas chinois : le SERP, pas Baidu
        latin = route_category("physics", "en")
        self.assertFalse(latin["baidu"])
        self.assertTrue(latin["paid"])

    def test_every_baidu_category_is_covered_by_the_route(self):
        for category in BAIDU_CATEGORIES:
            self.assertTrue(route_category(category, "zh")["baidu"], category)

    def test_the_route_never_leaves_an_empty_engine_list(self):
        for category in ("general", "news", "medical", "academic", "coding"):
            for code in ("en", "fr", "zh", "ja"):
                route = route_category(category, code)
                self.assertTrue(route["engines"], (category, code))


class SearxngPerLanguageEnginesTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_language_gets_its_own_engine_set(self):
        """Une recherche en deux langues n'envoie pas les mêmes moteurs aux deux."""
        from brained_search.categories import DEFAULT_CATEGORY_SOURCES

        requests: list[dict] = []

        class Recording(SearXNGProvider):
            async def fetch_engines(self, **kwargs):
                return {
                    name: ["general"]
                    for values in DEFAULT_CATEGORY_SOURCES.values()
                    for name in values
                }

            async def _fetch(self, query, language, params):
                requests.append({"language": language, **params})
                return [], []

        provider = Recording(
            "http://searxng:8080", engines=["brave", "gmx", "github"], max_retries=0
        )
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        )
        provider._client = lambda: client  # type: ignore[method-assign]
        await provider.search("rag", lang=["fr", "de"], use_cache=False)

        by_language = {item["language"]: item["engines"] for item in requests}
        self.assertEqual(by_language["fr"], "brave")
        self.assertEqual(by_language["de"], "brave,gmx")

    async def test_an_explicit_engine_list_is_never_emptied(self):
        """``github`` demandé explicitement part même pour un ensemble français."""
        requests: list[dict] = []

        class Recording(SearXNGProvider):
            async def fetch_engines(self, **kwargs):
                return {"github": ["it"]}

            async def _fetch(self, query, language, params):
                requests.append({"language": language, **params})
                return [], []

        provider = Recording("http://searxng:8080", max_retries=0)
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
        )
        provider._client = lambda: client  # type: ignore[method-assign]
        await provider.search("rag", lang=["fr"], engines=["github"], use_cache=False)
        self.assertEqual(requests[0]["engines"], "github")


class DocumentationTests(unittest.TestCase):
    """Le tableau de ``routage-langues.md`` ne peut pas décrire un autre routage."""

    def _block(self, name: str) -> list[str]:
        from pathlib import Path

        doc = Path(__file__).resolve().parents[3] / "routage-langues.md"
        text = doc.read_text(encoding="utf-8")
        start = text.index(f"<!-- table:{name} -->")
        end = text.index(f"<!-- /table:{name} -->")
        return [
            line
            for line in text[start:end].splitlines()
            if line.startswith(("|", "- "))
        ]

    def test_the_engines_table_matches_the_code(self):
        import importlib.util
        from pathlib import Path

        script = Path(__file__).resolve().parents[3] / "scripts" / "routing_matrix.py"
        spec = importlib.util.spec_from_file_location("routing_matrix", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        self.assertEqual(self._block("engines"), module.engines_table().splitlines())
        self.assertEqual(self._block("apis"), module.apis_table().splitlines())
        self.assertEqual(self._block("baidu"), module.baidu_table().splitlines())


if __name__ == "__main__":
    asyncio.run  # noqa: B018 - pytest/unittest suffisent
    unittest.main()
