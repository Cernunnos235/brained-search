"""Tests des API du code et de l'actualité : Stack Exchange, GitHub, HN, GDELT.

Couverture, fournisseur par fournisseur :

- les **paramètres** respectent le contrat de chaque API (``site``/``sort`` pour
  Stack Exchange, ``q`` + qualificatif ``pushed:>=`` pour GitHub, ``tags=story``
  et ``numericFilters`` pour HN Algolia, ``mode=artlist``/``timespan`` pour
  GDELT) ;
- la **réponse** est normalisée comme celle des autres fournisseurs (titre, URL
  citable, extrait borné, date, moteur), y compris les formes creuses : une
  histoire « Ask HN » sans URL, un corps de question en HTML, un dépôt sans
  description, une date ``seendate`` de GDELT ;
- les **limites annoncées** sont respectées : ``backoff`` et quota épuisé de
  Stack Exchange mettent le fournisseur en veille, l'espacement de GDELT
  (une requête toutes les 5 s) est réservé sans verrou, et une réponse en clair
  de GDELT est une **erreur nommée**, pas un silence ;
- le **routage** : les catégories ``it``/``coding`` citent ``github``,
  ``stackoverflow`` et ``hackernews``, ``geopolitics`` et ``news`` citent
  ``gdelt``, chaque API est interrogée dans les langues qu'elle sert, et le
  relais SearXNG n'existe que pour les noms qui sont aussi des moteurs.

Aucun réseau : le transport HTTP est simulé.
"""

from __future__ import annotations

import unittest

import httpx
from brained_search.categories import (
    API_ENGINES,
    CategorySourceRegistry,
    WebQuery,
    apis_requested,
    relay_engine,
)
from brained_search.config import BrainedSearchConfig
from brained_search.providers import gdelt, stackexchange
from brained_search.providers.gdelt import GdeltProvider
from brained_search.providers.gdelt import parse_hits as gdelt_hits
from brained_search.providers.github import GitHubCodeProvider, GitHubProvider
from brained_search.providers.github import parse_code_hits as github_code_hits
from brained_search.providers.github import parse_hits as github_hits
from brained_search.providers.hackernews import HackerNewsProvider
from brained_search.providers.hackernews import parse_hits as hn_hits
from brained_search.providers.stackexchange import StackExchangeProvider
from brained_search.providers.stackexchange import parse_hits as so_hits


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# --------------------------------------------------------------- Stack Exchange
class StackExchangeContractTests(unittest.TestCase):
    def setUp(self):
        self.provider = StackExchangeProvider()

    def test_the_query_names_the_site_and_the_order(self):
        params = self.provider.build_params("rag hybride", max_results=7)
        self.assertEqual(params["q"], "rag hybride")
        self.assertEqual(params["site"], "stackoverflow")
        self.assertEqual(params["order"], "desc")
        self.assertEqual(params["sort"], "relevance")
        self.assertEqual(params["pagesize"], 7)
        # sans clé, aucune clé n'est envoyée (l'API la refuserait vide)
        self.assertNotIn("key", params)

    def test_the_key_is_sent_only_when_configured(self):
        provider = StackExchangeProvider(api_key="so-key", site="serverfault")
        params = provider.build_params("dns", max_results=5)
        self.assertEqual(params["key"], "so-key")
        self.assertEqual(params["site"], "serverfault")

    def test_pagesize_is_bounded(self):
        self.assertEqual(
            self.provider.build_params("q", max_results=5000)["pagesize"], 100
        )
        self.assertEqual(self.provider.build_params("q", max_results=0)["pagesize"], 10)

    def test_a_question_body_is_stripped_and_unescaped(self):
        payload = {
            "items": [
                {
                    "title": "How do I &quot;merge&quot; two RAG indexes?",
                    "link": "https://stackoverflow.com/questions/1",
                    "body": "<p>Use <code>RRF</code>.</p><p>Then rerank.</p>",
                    "creation_date": 1700000000,
                    "score": 4,
                    "is_answered": False,
                },
                {"title": "Doublon", "link": "https://stackoverflow.com/questions/1"},
                {"title": "Sans lien"},
            ]
        }
        hits = so_hits(payload, "rag")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].title, 'How do I "merge" two RAG indexes?')
        self.assertEqual(hits[0].snippet, "Use RRF. Then rerank. (score 4)")
        self.assertEqual(hits[0].published, "2023-11-14")
        self.assertEqual(hits[0].engine, "stackoverflow")

    def test_a_backoff_puts_the_provider_to_sleep(self):
        stackexchange.reset_cooldown()
        provider = StackExchangeProvider(max_retries=0)
        provider._client = lambda: _client(
            lambda request: httpx.Response(
                200, json={"items": [], "quota_remaining": 3, "backoff": 30}
            )
        )
        import asyncio

        asyncio.run(provider.search("rag", use_cache=False))
        self.assertGreater(stackexchange._cooldown_remaining("stackoverflow"), 0)
        # l'appel suivant ne part pas : la veille est nommée
        with self.assertRaises(RuntimeError) as caught:
            asyncio.run(provider.search("rag", use_cache=False))
        self.assertIn("quota épuisé", str(caught.exception))
        stackexchange.reset_cooldown()

    def test_an_empty_quota_without_backoff_also_puts_it_to_sleep(self):
        stackexchange.reset_cooldown()
        provider = StackExchangeProvider(max_retries=0, cooldown_s=120)
        provider._client = lambda: _client(
            lambda request: httpx.Response(
                200, json={"items": [], "quota_remaining": 0}
            )
        )
        import asyncio

        asyncio.run(provider.search("rag", use_cache=False))
        self.assertGreater(stackexchange._cooldown_remaining("stackoverflow"), 0)
        stackexchange.reset_cooldown()


# ---------------------------------------------------------------------- GitHub
class GitHubContractTests(unittest.TestCase):
    def setUp(self):
        self.provider = GitHubProvider()

    def test_the_query_carries_the_freshness_qualifier(self):
        params = self.provider.build_params(
            "hybrid rag", max_results=8, freshness="year"
        )
        self.assertTrue(params["q"].startswith("hybrid rag pushed:>="))
        self.assertEqual(params["per_page"], 8)
        self.assertNotIn("sort", params)

    def test_the_headers_name_the_api_version_and_the_client(self):
        headers = self.provider.headers()
        self.assertEqual(headers["Accept"], "application/vnd.github+json")
        self.assertEqual(headers["X-GitHub-Api-Version"], "2022-11-28")
        self.assertEqual(headers["User-Agent"], "brained-search")
        self.assertNotIn("Authorization", headers)

    def test_the_token_is_sent_as_a_bearer(self):
        headers = GitHubProvider(token="ghp_x").headers()
        self.assertEqual(headers["Authorization"], "Bearer ghp_x")

    def test_the_response_is_normalized(self):
        payload = {
            "total_count": 2,
            "items": [
                {
                    "full_name": "infiniflow/ragflow",
                    "html_url": "https://github.com/infiniflow/ragflow",
                    "description": "RAG engine with hybrid retrieval",
                    "language": "Python",
                    "stargazers_count": 1234,
                    "pushed_at": "2026-11-02T09:00:00Z",
                },
                {"full_name": "no-url", "html_url": ""},
            ],
        }
        hits = github_hits(payload, "rag")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].title, "infiniflow/ragflow")
        self.assertEqual(hits[0].url, "https://github.com/infiniflow/ragflow")
        self.assertIn("(Python)", hits[0].snippet)
        self.assertIn("1234 ★", hits[0].snippet)
        self.assertEqual(hits[0].published, "2026-11-02")
        self.assertEqual(hits[0].engine, "github")


class GitHubCodeContractTests(unittest.TestCase):
    """Recherche de **code** de GitHub : fichiers des dépôts, jeton obligatoire."""

    def setUp(self):
        self.provider = GitHubCodeProvider(token="test-token")

    def test_the_query_is_the_keyword_set_and_carries_no_date(self):
        group = WebQuery(keywords=["hybrid", "rag"], category="it")
        params = self.provider.build_params(
            group.query, max_results=8, freshness="week"
        )
        self.assertEqual(params["q"], "hybrid rag")
        self.assertEqual(params["per_page"], 8)
        # la recherche de code n'a pas de date : aucun qualificatif ``pushed:``
        self.assertNotIn("pushed:", params["q"])

    def test_the_url_is_the_code_search_of_the_same_host(self):
        self.assertEqual(self.provider.base_url, "https://api.github.com/search/code")
        self.assertEqual(
            GitHubCodeProvider(
                base_url="https://ghe.example/api/search/repositories"
            ).base_url,
            "https://ghe.example/api/search/code",
        )

    def test_the_headers_ask_for_text_matches_and_carry_the_token(self):
        headers = self.provider.headers()
        self.assertEqual(headers["Accept"], "application/vnd.github.text-match+json")
        self.assertEqual(headers["X-GitHub-Api-Version"], "2022-11-28")
        self.assertEqual(headers["User-Agent"], "brained-search")
        self.assertEqual(headers["Authorization"], "Bearer test-token")

    def test_the_response_is_normalized(self):
        payload = {
            "total_count": 2,
            "items": [
                {
                    "name": "rag.py",
                    "path": "rag.py",
                    "sha": "abc123",
                    "html_url": "https://github.com/acme/rag/blob/main/rag.py",
                    "repository": {"full_name": "acme/rag"},
                    "score": 1.0,
                    "text_matches": [
                        {
                            "fragment": "def hybrid_search(q, k):\n    return q",
                            "matches": [{"text": "hybrid"}],
                        }
                    ],
                },
                {
                    "name": "README.md",
                    "path": "README.md",
                    "html_url": "https://github.com/acme/rag/blob/main/README.md",
                    "repository": {"full_name": "acme/rag"},
                },
            ],
        }
        hits = github_code_hits(payload, "hybrid rag")
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].title, "acme/rag: rag.py")
        self.assertEqual(hits[0].url, "https://github.com/acme/rag/blob/main/rag.py")
        # le fragment de ``text_matches`` devient l'extrait, sur une ligne
        self.assertEqual(hits[0].snippet, "def hybrid_search(q, k): return q")
        self.assertEqual(hits[0].engine, "github_code")
        self.assertIsNone(hits[0].published)
        # sans ``text_matches`` : chemin et dépôt
        self.assertEqual(hits[1].snippet, "README.md — acme/rag")

    def test_a_rate_limit_answer_is_a_named_error(self):
        provider = GitHubCodeProvider(token="test-token", max_retries=0)
        provider._client = lambda: _client(
            lambda request: httpx.Response(
                403, json={"message": "API rate limit exceeded"}
            )
        )
        import asyncio

        with self.assertRaises(RuntimeError) as caught:
            asyncio.run(provider.search("hybrid rag", use_cache=False))
        self.assertIn("github_code HTTP 403", str(caught.exception))

    def test_the_provider_exists_only_with_a_token(self):
        from brained_search import orchestrator as bs_orch
        from brained_search.models import SearchOptions

        without = bs_orch.UnifiedSearchOrchestrator(
            BrainedSearchConfig(github_enabled=True, github_token="")
        )
        self.assertIsNone(without.github_code_provider(SearchOptions()))
        self.assertNotIn("github_code", without.api_providers(SearchOptions()))

        with_token = bs_orch.UnifiedSearchOrchestrator(
            BrainedSearchConfig(github_enabled=True, github_token="test-token")
        )
        self.assertIn("github_code", with_token.api_providers(SearchOptions()))


# ------------------------------------------------------------------- HN Algolia
class HackerNewsContractTests(unittest.TestCase):
    def setUp(self):
        self.provider = HackerNewsProvider()

    def test_the_query_asks_for_stories_only(self):
        params = self.provider.build_params("hybrid rag", max_results=9)
        self.assertEqual(params["query"], "hybrid rag")
        self.assertEqual(params["tags"], "story")
        self.assertEqual(params["hitsPerPage"], 9)
        self.assertNotIn("numericFilters", params)

    def test_freshness_becomes_a_numeric_filter(self):
        params = self.provider.build_params("rag", max_results=5, freshness="week")
        self.assertTrue(params["numericFilters"].startswith("created_at_i>"))

    def test_an_ask_hn_story_falls_back_on_its_discussion_page(self):
        payload = {
            "hits": [
                {
                    "title": "Ask HN: what do you use for local RAG?",
                    "url": None,
                    "story_text": "I want &lt;b&gt;offline&lt;/b&gt; retrieval.",
                    "created_at": "2026-11-20T10:00:00Z",
                    "objectID": "12345",
                    "points": 42,
                    "num_comments": 17,
                },
                {
                    "title": "A blog post",
                    "url": "https://example.com/rag",
                    "created_at": "2026-11-19T10:00:00Z",
                    "objectID": "12346",
                    "points": 3,
                    "num_comments": 0,
                },
            ]
        }
        hits = hn_hits(payload, "rag")
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].url, "https://news.ycombinator.com/item?id=12345")
        self.assertEqual(hits[0].snippet, "I want offline retrieval.")
        self.assertEqual(hits[0].published, "2026-11-20")
        # sans texte, l'extrait porte les chiffres de la discussion
        self.assertEqual(hits[1].snippet, "3 points, 0 comments")
        self.assertEqual(hits[1].engine, "hackernews")


# ------------------------------------------------------------------------ GDELT
class GdeltContractTests(unittest.TestCase):
    def setUp(self):
        self.provider = GdeltProvider()

    def test_the_query_asks_for_the_article_list(self):
        params = self.provider.build_params("ceasefire talks", max_results=12)
        self.assertEqual(params["mode"], "artlist")
        self.assertEqual(params["format"], "json")
        self.assertEqual(params["maxrecords"], 12)
        self.assertEqual(params["sort"], "hybridrel")
        self.assertNotIn("timespan", params)

    def test_freshness_becomes_a_timespan_and_sorts_by_date(self):
        params = self.provider.build_params(
            "ceasefire", max_results=5, freshness="week"
        )
        self.assertEqual(params["timespan"], "7d")
        self.assertEqual(params["sort"], "datedesc")

    def test_the_article_list_is_normalized(self):
        payload = {
            "articles": [
                {
                    "url": "https://news.example/talks",
                    "title": "Talks resume",
                    "seendate": "20260131T120000Z",
                    "domain": "news.example",
                    "language": "French",
                },
                {"url": "not-a-url", "title": "Sans hôte"},
            ]
        }
        hits = gdelt_hits(payload, "talks")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].published, "2026-01-31")
        self.assertEqual(hits[0].snippet, "news.example — French")
        self.assertEqual(hits[0].engine, "gdelt")

    def test_a_plain_text_answer_is_a_named_error(self):
        provider = GdeltProvider(max_retries=0)
        provider._client = lambda: _client(
            lambda request: httpx.Response(
                200, text="The specified query is too short."
            )
        )
        import asyncio

        with self.assertRaises(RuntimeError) as caught:
            asyncio.run(provider.search("rag", use_cache=False))
        self.assertIn("réponse illisible", str(caught.exception))

    def test_a_cached_answer_does_not_wait_for_a_slot(self):
        """Le cache répond sans réseau, donc sans consommer de créneau GDELT."""
        gdelt.reset_throttle()
        provider = GdeltProvider(min_interval_s=30.0, timeout_s=10.0, max_retries=0)
        provider._client = lambda: _client(
            lambda request: httpx.Response(200, json={"articles": []})
        )
        import asyncio

        asyncio.run(provider.search("seendate cache probe"))
        # même requête, cache actif : aucun créneau réservé, aucune attente
        self.assertEqual(asyncio.run(provider.search("seendate cache probe")), [])
        gdelt.reset_throttle()

    def test_calls_are_spaced(self):
        """Deux appels rapprochés : le second attend son créneau, ou le refuse."""
        gdelt.reset_throttle()
        provider = GdeltProvider(min_interval_s=30.0, timeout_s=10.0, max_retries=0)
        provider._client = lambda: _client(
            lambda request: httpx.Response(200, json={"articles": []})
        )
        import asyncio

        asyncio.run(provider.search("rag", use_cache=False))
        # 30 s d'espacement demandé, 10 s de délai : l'attente dépasserait le
        # budget de l'appel, donc l'appel est refusé et nommé
        with self.assertRaises(RuntimeError) as caught:
            asyncio.run(provider.search("rag", use_cache=False))
        self.assertIn("moins de 30 s", str(caught.exception))
        gdelt.reset_throttle()

    def test_a_budget_clamps_the_http_timeout_and_disables_retries(self):
        """Budget 8,5 s : délai HTTP ≤ 8 s, et aucune reprise au-delà."""
        gdelt.reset_throttle()
        seen: list[dict] = []

        def handler(request):
            seen.append(request.extensions.get("timeout") or {})
            return httpx.Response(503, text="busy")

        provider = GdeltProvider(timeout_s=10.0, max_retries=1)
        provider._client = lambda: _client(handler)
        import asyncio

        with self.assertRaises(httpx.HTTPStatusError):
            asyncio.run(
                provider.search(
                    "budget clamp probe", use_cache=False, budget_s=8.5
                )
            )
        self.assertEqual(len(seen), 1, "sous budget, aucune reprise ne part")
        values = [float(v) for v in seen[0].values()]
        self.assertTrue(values and max(values) <= 8.0, seen[0])
        gdelt.reset_throttle()

    def test_without_budget_the_defaults_are_unchanged(self):
        gdelt.reset_throttle()
        seen: list[dict] = []

        def handler(request):
            seen.append(request.extensions.get("timeout") or {})
            return httpx.Response(200, json={"articles": []})

        provider = GdeltProvider(timeout_s=10.0, max_retries=1)
        provider._client = lambda: _client(handler)
        import asyncio

        asyncio.run(provider.search("no budget probe", use_cache=False))
        self.assertEqual(provider._effective_limits(None), (10.0, 1))
        values = [float(v) for v in seen[0].values()]
        self.assertTrue(values and max(values) == 10.0, seen[0])
        gdelt.reset_throttle()


# ---------------------------------------------------------------------- routage
class ItAndNewsRoutingTests(unittest.TestCase):
    def _providers(
        self, category: str, language: str = "en", index: int = 0
    ) -> list[str]:
        registry = CategorySourceRegistry()
        group = WebQuery(keywords=["hybrid rag"], category=category, language=language)
        return [item["provider"] for item in registry.dispatch(group, index)]

    def test_the_four_apis_are_declared_with_their_relay(self):
        for name in ("stackoverflow", "github", "hackernews", "gdelt"):
            self.assertIn(name, API_ENGINES)
        # seuls les noms qui sont aussi des moteurs SearXNG ont un relais
        self.assertEqual(relay_engine("stackoverflow"), "stackoverflow")
        self.assertEqual(relay_engine("github"), "github")
        self.assertEqual(relay_engine("hackernews"), "")
        self.assertEqual(relay_engine("gdelt"), "")

    def test_the_it_and_coding_categories_ask_them(self):
        self.assertIn("github", self._providers("it"))
        self.assertIn("stackoverflow", self._providers("it"))
        self.assertIn("hackernews", self._providers("coding"))
        self.assertIn("github", self._providers("coding"))

    def test_the_code_search_has_no_relay_and_serves_the_three_categories(self):
        self.assertIn("github_code", API_ENGINES)
        # aucun moteur SearXNG ne porte ce nom : un échec est nommé tel quel
        self.assertEqual(relay_engine("github_code"), "")
        for category in ("it", "coding", "cybersecurity"):
            self.assertIn("github_code", self._providers(category), category)
        for category in ("general", "news", "legal", "academic"):
            self.assertNotIn("github_code", self._providers(category), category)

    def test_the_code_search_is_asked_for_the_first_keyword_set_only(self):
        """10 requêtes par minute : seul le premier ensemble la demande."""
        for category in ("it", "coding", "cybersecurity"):
            self.assertNotIn(
                "github_code", self._providers(category, index=1), category
            )
            # le reste de la catégorie suit son cours
            self.assertIn("searxng", self._providers(category, index=1), category)
            self.assertIn("langsearch", self._providers(category, index=1), category)
        # elle n'est pas coupée par la langue (aucun moteur SearXNG homonyme)
        self.assertIn("github_code", self._providers("it", "fr"))

    def test_the_news_and_geopolitics_categories_ask_gdelt(self):
        self.assertEqual(self._providers("news")[-1], "gdelt")
        self.assertIn("gdelt", self._providers("geopolitics"))

    def test_gdelt_serves_every_language_but_the_english_indexes_do_not(self):
        self.assertIn("gdelt", self._providers("news", "fr"))
        self.assertNotIn("github", self._providers("it", "fr"))
        self.assertNotIn("hackernews", self._providers("coding", "fr"))

    def test_the_tab_opens_them_from_its_categories(self):
        self.assertEqual(
            apis_requested(["it"], None), {"github", "stackoverflow", "hackernews"}
        )
        self.assertEqual(apis_requested(["news"], None), {"gdelt"})
        self.assertEqual(apis_requested(None, ["gdelt"]), {"gdelt"})


class ConfigContractTests(unittest.TestCase):
    def test_each_api_has_its_switch_and_its_url(self):
        config = BrainedSearchConfig()
        for name in ("stackexchange", "github", "hackernews", "gdelt", "keenable"):
            # l'interrupteur existe ; ``conftest`` le force à ``false`` pour ces
            # tests, donc seule sa présence est vérifiée ici
            self.assertIsInstance(getattr(config, f"{name}_enabled"), bool, name)
        for name in ("stackexchange", "github", "hackernews", "gdelt"):
            self.assertTrue(str(getattr(config, f"{name}_url")).startswith("https://"))
        self.assertEqual(config.stackexchange_site, "stackoverflow")
        self.assertEqual(config.gdelt_min_interval_s, 5.0)
        # Keenable : le chemin public est celui du sans-clé (§4.39)
        self.assertTrue(config.keenable_public_url.endswith("/search/public"))
        self.assertEqual(config.keenable_mode, "realtime")


if __name__ == "__main__":
    unittest.main()
