"""Tests du registre d'autorité et de son branchement (``authority.py``).

Le registre est une table **pure et hors ligne** : un domaine inconnu n'est
jamais officiel, chaque pays a ses suffixes et ses hôtes, et l'entrée
internationale s'applique partout. Le module alimente deux choses :

- le tag de type de page de la présélection (``llm2.guess_page_type``), qui
  devient ``official`` pour un domaine officiel ou institutionnel du pays ;
- la phrase ajoutée au prompt de présélection quand le registre est actif
  (``llm2.select_urls(prefer_authority=True)``).

Aucun réseau : l'appel de sélection est simulé, comme dans les autres tests
``llm2``.
"""

from __future__ import annotations

import asyncio
import json
import unittest

from brained_search.authority import (
    AUTHORITY_COUNTRIES,
    AUTHORITY_MODES,
    AUTHORITY_TIERS,
    FUSION_BOOST,
    REGISTRY,
    RERANK_BOOST,
    TOP_N,
    authority_tier,
    country_from_lang,
    normalize_authority_country,
    normalize_authority_mode,
)
from brained_search.llm2 import AUTHORITY_PREFERENCE_LINE, guess_page_type, select_urls
from brained_search.models import SearchOptions
from brained_search.providers.base import SearchHit

try:  # pragma: no cover - dépend de l'extra `mcp`
    import mcp  # noqa: F401

    HAVE_MCP = True
except ImportError:  # pragma: no cover
    HAVE_MCP = False


class RegistryShapeTests(unittest.TestCase):
    def test_the_three_levels_exist_everywhere_and_are_known(self):
        for tier in AUTHORITY_TIERS:
            self.assertIn(tier, ("official", "institutional", "reference"))
        for country, tiers in REGISTRY.items():
            self.assertEqual(set(tiers) - set(AUTHORITY_TIERS), set(), country)
            for tier, entry in tiers.items():
                self.assertEqual(set(entry), {"suffixes", "hosts"}, (country, tier))
                self.assertIsInstance(entry["suffixes"], tuple)
                self.assertIsInstance(entry["hosts"], tuple)

    def test_every_country_of_the_setting_but_auto_has_a_registry_or_none(self):
        names = set(AUTHORITY_COUNTRIES) - {"auto"}
        self.assertLessEqual(set(REGISTRY) - {"int"}, names)
        self.assertIn("int", REGISTRY, "l'entrée internationale est obligatoire")

    def test_boost_tables_only_name_modes_and_levels(self):
        for table in (RERANK_BOOST, FUSION_BOOST, TOP_N):
            self.assertLessEqual(set(table), set(AUTHORITY_MODES) - {"off"})
        for table in (RERANK_BOOST, FUSION_BOOST):
            for mode, levels in table.items():
                self.assertLessEqual(set(levels), set(AUTHORITY_TIERS), mode)
                self.assertTrue(all(factor >= 1 for factor in levels.values()))
        # la fusion reste neutre en mode « registry » : elle n'y figure pas
        self.assertNotIn("registry", FUSION_BOOST)
        self.assertEqual(TOP_N["weighted"], {"k": 10, "min_official": 2})


class AuthorityTierTests(unittest.TestCase):
    def test_french_official_domains_are_recognised(self):
        for url in (
            "https://www.service-public.fr/particuliers/vosdroits/F1234",
            "https://www.ameli.fr/assure/sante",
            "https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI",
            "https://www.impots.gouv.fr/particulier",
        ):
            self.assertEqual(authority_tier(url, "fr"), "official", url)

    def test_a_french_institutional_domain_is_not_official(self):
        self.assertEqual(authority_tier("https://www.has-sante.fr/jcms", "fr"), "institutional")
        self.assertEqual(authority_tier("https://www.inserm.fr/actualites", "fr"), "institutional")

    def test_a_french_reference_domain_is_only_a_reference(self):
        self.assertEqual(authority_tier("https://www.quechoisir.org/comparatif", "fr"), "reference")

    def test_new_reference_hosts_are_reference(self):
        for url in (
            "https://www.lesnumeriques.com/comparatif",
            "https://www.ufc-que-choisir.fr/assurance",
        ):
            self.assertEqual(authority_tier(url, "fr"), "reference", url)
        # ``cnet.com`` est déclaré dans l'entrée internationale : il se résout sans pays
        self.assertEqual(
            authority_tier("https://www.cnet.com/reviews/", "us"), "reference"
        )
        self.assertEqual(authority_tier("https://www.cnet.com/reviews/"), "reference")
        self.assertEqual(RERANK_BOOST["registry"]["reference"], 1.15)

    def test_a_us_reference_site_is_a_reference_only_for_the_us(self):
        url = "https://www.mayoclinic.org/diseases-conditions"
        self.assertEqual(authority_tier(url, "us"), "reference")
        # .org : aucun pays ne la revendique, et le registre international
        # ne la connaît pas
        self.assertEqual(authority_tier(url), "")

    def test_us_government_hosts_are_official(self):
        for url in (
            "https://www.usa.gov/benefits",
            "https://www.consumerfinance.gov/consumer-tools",
            "https://www.cdc.gov/vaccines",
        ):
            self.assertEqual(authority_tier(url, "us"), "official", url)

    def test_german_government_host_is_official(self):
        self.assertEqual(
            authority_tier("https://www.bundesregierung.de/breg-fr", "de"), "official"
        )
        self.assertEqual(
            authority_tier("https://www.stiftung-warentest.de/test", "de"), "reference"
        )

    def test_other_countries_of_the_registry(self):
        cases = [
            ("https://www.canada.ca/fr/services", "ca", "official"),
            ("https://www.quebec.ca/sante", "ca", "official"),
            ("https://www.gov.uk/universal-credit", "uk", "official"),
            ("https://www.nhs.uk/conditions", "uk", "official"),
            ("https://www.which.co.uk/reviews", "uk", "reference"),
            ("https://www.belgium.be/fr", "be", "official"),
            ("https://www.ch.ch/fr", "ch", "official"),
            ("https://www.seg-social.es/wps", "es", "official"),
            ("https://www.inps.it/it", "it", "official"),
            ("https://www.seg-social.pt/inicio", "pt", "official"),
        ]
        for url, country, tier in cases:
            self.assertEqual(authority_tier(url, country), tier, url)

    def test_an_unknown_domain_has_no_tier(self):
        self.assertEqual(authority_tier("https://inconnu.example/page", "fr"), "")
        self.assertEqual(authority_tier(""), "")
        self.assertEqual(authority_tier("pas une url"), "")

    def test_the_international_entry_applies_with_any_country(self):
        for country in ("auto", "fr", "us", "de", ""):
            self.assertEqual(
                authority_tier("https://ec.europa.eu/info/index_fr", country),
                "official",
                country,
            )
            self.assertEqual(
                authority_tier("https://www.who.int/news", country), "official", country
            )
            self.assertEqual(
                authority_tier("https://www.oecd.org/fr", country),
                "institutional",
                country,
            )

    def test_country_is_resolved_from_the_language_when_auto(self):
        # ``fr-CA`` : le registre canadien, pas le français
        self.assertEqual(authority_tier("https://www.canada.ca/fr", "auto", "fr-CA"), "official")
        self.assertEqual(authority_tier("https://www.impots.gouv.fr", "auto", "fr-CA"), "")
        self.assertEqual(authority_tier("https://www.impots.gouv.fr", "auto", "fr"), "official")

    def test_without_language_the_page_domain_gives_the_country(self):
        """Un site officiel français reste officiel pour un appelant muet."""
        self.assertEqual(authority_tier("https://www.ameli.fr/assure"), "official")

    def test_an_explicit_country_wins_over_the_language(self):
        self.assertEqual(authority_tier("https://www.impots.gouv.fr", "us", "fr"), "")

    def test_the_match_is_case_insensitive_and_ignores_www(self):
        self.assertEqual(authority_tier("HTTPS://WWW.AMELI.FR/Assure", "fr"), "official")
        self.assertEqual(authority_tier("https://assure.ameli.fr/page", "fr"), "official")


class CountryFromLangTests(unittest.TestCase):
    def test_regions_that_change_the_country(self):
        self.assertEqual(country_from_lang("fr-CA"), "ca")
        self.assertEqual(country_from_lang("fr-BE"), "be")
        self.assertEqual(country_from_lang("fr-CH"), "ch")
        self.assertEqual(country_from_lang("en-US"), "us")
        self.assertEqual(country_from_lang("en-GB"), "uk")
        self.assertEqual(country_from_lang("en-uk"), "uk")
        self.assertEqual(country_from_lang("en-CA"), "ca")

    def test_a_language_alone_or_an_unknown_region(self):
        self.assertEqual(country_from_lang("fr"), "fr")
        self.assertEqual(country_from_lang("fr-LU"), "fr", "fr-* reste la France")
        self.assertEqual(country_from_lang("de"), "de")
        self.assertEqual(country_from_lang("de-AT"), "de")
        self.assertEqual(country_from_lang("pt-BR"), "pt")
        self.assertEqual(country_from_lang("nl"), "nl")

    def test_nothing_to_resolve(self):
        self.assertEqual(country_from_lang(None), "")
        self.assertEqual(country_from_lang(""), "")
        self.assertEqual(country_from_lang("en"), "", "en seul ne désigne aucun pays")
        self.assertEqual(country_from_lang("zh-Hans"), "")


class NormalizeTests(unittest.TestCase):
    def test_mode(self):
        self.assertEqual(normalize_authority_mode("weighted"), "weighted")
        self.assertEqual(normalize_authority_mode(" OFF "), "off")
        self.assertEqual(normalize_authority_mode("registry"), "registry")
        # une valeur inconnue retombe sur le défaut, sans casser la recherche
        self.assertEqual(normalize_authority_mode("banana"), "registry")
        self.assertEqual(normalize_authority_mode(None), "registry")

    def test_country(self):
        self.assertEqual(normalize_authority_country("FR"), "fr")
        self.assertEqual(normalize_authority_country("auto"), "auto")
        self.assertEqual(normalize_authority_country("zz"), "auto")
        self.assertEqual(normalize_authority_country(None), "auto")


class GuessPageTypeTests(unittest.TestCase):
    def test_a_registry_domain_becomes_official(self):
        """``ameli.fr`` n'a pas de suffixe officiel : seul le registre le sait."""
        self.assertEqual(guess_page_type("https://www.ameli.fr/assure"), "official")
        self.assertEqual(guess_page_type("https://www.has-sante.fr/jcms"), "official")

    def test_the_suffix_fallback_still_works(self):
        self.assertEqual(guess_page_type("https://www.legifrance.gouv.fr/x"), "official")
        self.assertEqual(guess_page_type("https://www.ncbi.nlm.nih.gov/x"), "official")

    def test_a_reference_domain_is_not_official(self):
        self.assertEqual(guess_page_type("https://www.mayoclinic.org/x", "us"), "unknown")

    def test_commercial_markers_still_win(self):
        self.assertEqual(
            guess_page_type("https://www.amazon.fr/dp/123"), "commercial"
        )

    def test_comparison_hosts_are_commercial_without_matching_paths(self):
        for url in (
            "https://www.le-comparateur.fr/assurance",
            "https://comparateur-xyz.fr/",
            "https://www.moicombien.fr/article",
            "https://maniaques.fr/",
            "https://meilleurs-aspirateurs-robots.fr/choisir",
        ):
            self.assertEqual(guess_page_type(url), "commercial", url)
        for url in (
            "https://service-public.fr/comparateur",
            "https://www.service-public.fr/",
        ):
            self.assertEqual(guess_page_type(url), "official", url)


class PreferAuthorityPromptTests(unittest.TestCase):
    def _hits(self):
        return [
            SearchHit(
                title="Assurance maladie",
                url="https://www.ameli.fr/assure/sante",
                snippet="rag hybride",
                engine="bing",
            ),
            SearchHit(
                title="Un blog",
                url="https://blog.example.com/post",
                snippet="rag hybride",
                engine="bing",
            ),
            SearchHit(
                title="Une page",
                url="https://doc.example.org/page",
                snippet="rag hybride",
                engine="bing",
            ),
        ]

    def _prompt(self, monkeypatch_side_effect, **kwargs):
        prompts: list[str] = []

        async def fake_llm(prompt: str) -> str:
            prompts.append(prompt)
            return "1"

        selection = asyncio.run(
            select_urls(fake_llm, "rag hybride", self._hits(), 2, **kwargs)
        )
        self.assertTrue(selection.selected, monkeypatch_side_effect)
        return prompts[0]

    def test_the_authority_sentence_is_absent_by_default(self):
        prompt = self._prompt("une présélection est attendue")
        self.assertNotIn("cite them first", prompt)

    def test_the_authority_sentence_is_added_exactly_once(self):
        prompt = self._prompt("une présélection est attendue", prefer_authority=True)
        self.assertEqual(prompt.count("cite them first"), 1)
        self.assertIn(AUTHORITY_PREFERENCE_LINE.strip(), prompt)
        # la phrase demandée, mot pour mot
        self.assertIn(
            "For administrative, health and consumer questions, prefer pages "
            "whose type is official and cite them first.",
            prompt,
        )
        # le reste du message ne bouge pas
        self.assertIn("Choose exactly 2 results.", prompt)
        self.assertTrue(prompt.rstrip().endswith("Answer (numbers only):"))


@unittest.skipUnless(HAVE_MCP, "paquet mcp absent (extra 'mcp')")
class SettingsTests(unittest.TestCase):
    def test_search_options_default_to_none(self):
        options = SearchOptions()
        self.assertIsNone(options.authority_mode)
        self.assertIsNone(options.authority_country)

    def test_the_mcp_tools_forward_both(self):
        from brained_search.config import BrainedSearchConfig
        from brained_search.mcp_server import create_server
        from brained_search.models import SearchResult

        class _Orchestrator:
            """Orchestrateur minimal : il retient la requête, sans réseau."""

            def __init__(self):
                self.config = BrainedSearchConfig()
                self.requests: list = []

            async def research(self, request):
                self.requests.append(request)
                return SearchResult(answer="ok")

        orchestrator = _Orchestrator()
        server = create_server(orchestrator)
        asyncio.run(
            server.call_tool(
                "brained_search",
                {
                    "brief": "Un brief suffisamment long pour la validation.",
                    "keyword_sets": [{"keywords": ["decoherence"]}],
                    "authority_mode": "weighted",
                    "authority_country": "fr",
                },
            )
        )
        options = orchestrator.requests[0].options
        self.assertEqual(options.authority_mode, "weighted")
        self.assertEqual(options.authority_country, "fr")

    def test_the_settings_catalogs_name_both(self):
        from brained_search.config import BrainedSearchConfig
        from brained_search.mcp_server import create_server
        from brained_search.models import SearchResult
        from brained_search.settings_reference import request_settings_catalog

        class _Orchestrator:
            def __init__(self):
                self.config = BrainedSearchConfig(searxng_url="")

            async def research(self, request):
                return SearchResult(answer="ok")

        server = create_server(_Orchestrator())
        blocks = asyncio.run(server.call_tool("settings", {}))
        payload = json.loads(blocks[0].text)
        self.assertEqual(payload["authority_mode"], "registry")
        self.assertEqual(payload["authority_country"], "auto")
        self.assertIn("authority_mode", payload["advanced_parameters"])
        self.assertIn("authority_country", payload["advanced_parameters"])
        catalog = {row["name"] for row in request_settings_catalog()}
        self.assertIn("authority_mode", catalog)
        self.assertIn("authority_country", catalog)


if __name__ == "__main__":
    unittest.main()
