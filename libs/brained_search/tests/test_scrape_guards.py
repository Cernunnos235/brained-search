"""Tests des gardes de scraping : SSRF, DNS borné, IP de repli, clé de cache.

Couverture des corrections :
- une seule résolution DNS par hôte (assert_public_host + resolve_public_ips) ;
- résolution bornée dans le temps : un résolveur lent lève une erreur au lieu
  de dépasser le délai HTTP ;
- les IP validées sont essayées l'une après l'autre (IPv6 injoignable) ;
- la clé de cache d'une page distingue ``respect_robots`` et le repli Jina.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpcore  # noqa: E402
from brained_search import scrape  # noqa: E402
from brained_search.cache import TTLCache  # noqa: E402

HTML = (
    "<html><head><title>T</title></head><body><article>"
    + "contenu " * 100
    + "</article></body></html>"
)


def _document(html: str) -> tuple[bytes, str, dict]:
    """Réponse de ``fetch_document`` : corps, content-type, en-têtes."""
    return html.encode("utf-8"), "text/html; charset=utf-8", {}


def _dying_extract_worker(html: str, url: str) -> dict:
    """Ouvrier qui meurt brutalement : simule un SIGBUS/SIGSEGV dans lxml."""
    os._exit(1)


class SSRFGuardTests(unittest.TestCase):
    def test_private_and_reserved_targets_are_blocked(self):
        for url in (
            "http://127.0.0.1/",
            "http://169.254.169.254/latest/meta-data",
            "http://localhost/admin",
            "http://service.internal/",
            "http://printer.local/",
            "file:///etc/passwd",
            "ftp://example.com/",
            "http://10.0.0.5/",
            "http://[::1]/",
        ):
            self.assertFalse(scrape.is_safe_url(url), url)

    def test_public_url_passes_static_check(self):
        self.assertTrue(scrape.is_safe_url("https://example.com/page"))

    def test_loopback_literal_is_refused_by_resolution(self):
        with self.assertRaises(ValueError):
            scrape.resolve_public_ips("http://127.0.0.1/")


class DNSTests(unittest.TestCase):
    def setUp(self):
        scrape._dns_results.clear()

    def tearDown(self):
        scrape._dns_results.clear()

    def test_single_resolution_for_assert_and_resolve(self):
        host = "unique-dns-test.example"
        calls = {"n": 0}
        real = scrape.socket.getaddrinfo

        def counting(hostname, port, *args, **kwargs):
            calls["n"] += 1
            return real("example.com", port, *args, **kwargs)

        with mock.patch.object(scrape.socket, "getaddrinfo", counting):
            scrape.assert_public_host(f"https://{host}/")
            ips = scrape.resolve_public_ips(f"https://{host}/")
        self.assertEqual(calls["n"], 1, "l'hôte ne doit être résolu qu'une fois")
        self.assertTrue(ips)

    def test_slow_resolver_is_bounded(self):
        host = "slow-resolver.example"

        def slow(hostname, port, *args, **kwargs):
            time.sleep(0.5)
            raise OSError("timeout")

        with mock.patch.object(scrape.socket, "getaddrinfo", slow), mock.patch.object(
            scrape, "_DNS_TIMEOUT_S", 0.05
        ):
            started = time.monotonic()
            with self.assertRaises(ValueError) as ctx:
                scrape.resolve_public_ips(f"https://{host}/")
            elapsed = time.monotonic() - started
        self.assertIn("trop lente", str(ctx.exception))
        self.assertLess(elapsed, 0.4, "la résolution doit rendre la main au délai")

    def test_resolution_failure_is_cached(self):
        host = "unresolvable.example"
        calls = {"n": 0}

        def failing(hostname, port, *args, **kwargs):
            calls["n"] += 1
            raise OSError("nxdomain")

        with mock.patch.object(scrape.socket, "getaddrinfo", failing):
            for _ in range(3):
                with self.assertRaises(ValueError):
                    scrape.resolve_public_ips(f"https://{host}/")
        self.assertEqual(calls["n"], 1)


class MultiIPTests(unittest.IsolatedAsyncioTestCase):
    async def test_second_ip_is_tried_when_first_fails(self):
        attempts: list[str] = []
        sentinel = object()

        async def fake_get(url, ip, *, timeout_s, headers):
            attempts.append(ip)
            if len(attempts) == 1:
                raise httpcore.ConnectError("injoignable")
            return sentinel

        with mock.patch.object(scrape, "_pinned_get", fake_get):
            result = await scrape._pinned_get_any(
                "https://example.com/",
                ("2001:db8::1", "93.184.216.34"),
                timeout_s=1.0,
                headers={},
            )
        self.assertIs(result, sentinel)
        self.assertEqual(attempts, ["2001:db8::1", "93.184.216.34"])


class PinnedPoolTests(unittest.IsolatedAsyncioTestCase):
    async def test_pools_are_bounded(self):
        limit = scrape._MAX_POOLS_PER_LOOP
        with mock.patch.object(scrape, "_MAX_POOLS_PER_LOOP", 2):
            for ip in ("93.184.216.1", "93.184.216.2", "93.184.216.3"):
                scrape._pinned_pool(ip)
            loop = asyncio.get_running_loop()
            self.assertEqual(len(scrape._pools[loop]), 2)
        await scrape.close_pools()
        self.assertEqual(limit, scrape._MAX_POOLS_PER_LOOP)


class PageCacheKeyTests(unittest.IsolatedAsyncioTestCase):
    async def test_robots_and_jina_change_the_cache_key(self):
        """Régression : une page mise en cache sans robots.txt était resservie à
        une requête qui l'exige."""
        cache = TTLCache(ttl_s=60, prefix="test_page")
        fetched: list[bool] = []

        async def fake_fetch(url, *, respect_robots=True, **kwargs):
            fetched.append(respect_robots)
            return _document(HTML)

        with mock.patch.object(scrape, "fetch_document", fake_fetch):
            await scrape.extract_page_content(
                "https://example.com/x", respect_robots=True, page_cache=cache
            )
            await scrape.extract_page_content(
                "https://example.com/x", respect_robots=False, page_cache=cache
            )
            # même mode : servi par le cache
            await scrape.extract_page_content(
                "https://example.com/x", respect_robots=True, page_cache=cache
            )
        # deux entrées distinctes : le mode robots fait partie de la clé
        self.assertEqual(fetched, [True, False])

    async def test_jina_setting_changes_the_cache_key(self):
        cache = TTLCache(ttl_s=60, prefix="test_page2")
        fetched: list[bool] = []

        async def fake_fetch(url, **kwargs):
            fetched.append(True)
            return _document(HTML)

        with mock.patch.object(scrape, "fetch_document", fake_fetch):
            for use_jina in (True, False, True):
                await scrape.extract_page_content(
                    "https://example.com/y",
                    use_jina_fallback=use_jina,
                    page_cache=cache,
                )
        self.assertEqual(len(fetched), 2)

    async def test_use_cache_false_bypasses_the_cache(self):
        cache = TTLCache(ttl_s=60, prefix="test_page3")
        fetched: list[int] = []

        async def fake_fetch(url, **kwargs):
            fetched.append(1)
            return _document(HTML)

        with mock.patch.object(scrape, "fetch_document", fake_fetch):
            await scrape.extract_page_content("https://example.com/z", page_cache=cache)
            await scrape.extract_page_content(
                "https://example.com/z", page_cache=cache, use_cache=False
            )
        self.assertEqual(len(fetched), 2)


class RobotsTests(unittest.IsolatedAsyncioTestCase):
    async def test_robots_disallow_stops_the_fetch(self):
        class _DenyingRobots:
            async def allows(self, url):
                return False

        async def fake_get(url, ips, *, timeout_s, headers):
            raise AssertionError("aucune requête ne doit partir")

        with mock.patch.object(
            scrape, "resolve_public_ips", lambda url: ("93.184.216.34",)
        ), mock.patch.object(scrape, "_pinned_get_any", fake_get):
            with self.assertRaises(ValueError) as ctx:
                await scrape.fetch_page(
                    "https://example.com/page",
                    respect_robots=True,
                    robots=_DenyingRobots(),
                )
        self.assertIn("robots.txt", str(ctx.exception))


class JinaCascadeTests(unittest.IsolatedAsyncioTestCase):
    """Le repli Jina couvre tous les échecs locaux, pas seulement une page courte."""

    async def test_http_error_falls_back_to_jina(self):
        seen: list[str] = []

        async def failing_fetch(url, **kwargs):
            raise ValueError(f"HTTP 403 pour {url}")

        async def fake_jina(url, **kwargs):
            seen.append(url)
            return ("contenu rendu par le lecteur " * 20, "2024-05-12", "Titre Jina")

        with mock.patch.object(
            scrape, "fetch_document", failing_fetch
        ), mock.patch.object(
            scrape, "extract_via_jina", fake_jina
        ):
            title, text, date = await scrape.extract_page_content(
                "https://example.com/bloque",
                page_cache=TTLCache(ttl_s=60, prefix="cascade_http"),
            )
        self.assertEqual(seen, ["https://example.com/bloque"])
        self.assertIn("lecteur", text)
        self.assertEqual(title, "Titre Jina")
        self.assertEqual(date, "2024-05-12")

    async def test_timeout_falls_back_to_jina(self):
        async def slow_fetch(url, **kwargs):
            raise httpcore.ReadTimeout("read timeout")

        async def fake_jina(url, **kwargs):
            return ("page lente rendue par jina " * 20, None, "")

        with mock.patch.object(
            scrape, "fetch_document", slow_fetch
        ), mock.patch.object(
            scrape, "extract_via_jina", fake_jina
        ):
            _title, text, _date = await scrape.extract_page_content(
                "https://example.com/lent",
                page_cache=TTLCache(ttl_s=60, prefix="cascade_timeout"),
            )
        self.assertIn("page lente", text)

    async def test_policy_refusal_is_never_sent_to_jina(self):
        """SSRF et robots.txt sont des refus : le repli tiers les contournerait."""

        async def refusing_fetch(url, **kwargs):
            raise scrape.RefusedURLError(f"robots.txt interdit: {url}")

        async def fake_jina(url, **kwargs):
            raise AssertionError("un refus de politique ne doit pas partir chez Jina")

        with mock.patch.object(
            scrape, "fetch_document", refusing_fetch
        ), mock.patch.object(
            scrape, "extract_via_jina", fake_jina
        ):
            with self.assertRaises(scrape.RefusedURLError):
                await scrape.extract_page_content(
                    "https://example.com/prive",
                    page_cache=TTLCache(ttl_s=60, prefix="cascade_refus"),
                )

    async def test_failure_is_raised_when_jina_is_disabled(self):
        async def failing_fetch(url, **kwargs):
            raise ValueError("HTTP 500")

        with mock.patch.object(scrape, "fetch_document", failing_fetch):
            with self.assertRaises(ValueError):
                await scrape.extract_page_content(
                    "https://example.com/x",
                    use_jina_fallback=False,
                    page_cache=TTLCache(ttl_s=60, prefix="cascade_off"),
                )

    async def test_a_403_gets_exactly_one_jina_attempt(self):
        """403 : **un seul** essai tiers, puis l'échec nommé (4.md §8.2)."""
        calls: list[str] = []

        async def failing_fetch(url, **kwargs):
            raise scrape.HTTPStatusError(url, 403)

        async def refusing_jina(url, **kwargs):
            calls.append(url)
            return None  # le rendu tiers est refusé lui aussi

        with mock.patch.object(
            scrape, "fetch_document", failing_fetch
        ), mock.patch.object(
            scrape, "extract_via_jina", refusing_jina
        ):
            with self.assertRaises(scrape.HTTPStatusError) as ctx:
                await scrape.extract_page_content(
                    "https://example.com/interdit",
                    page_cache=TTLCache(ttl_s=60, prefix="cascade_403"),
                )
        self.assertEqual(calls, ["https://example.com/interdit"], "un seul essai")
        self.assertEqual(ctx.exception.status, 403)
        self.assertIn("403", str(ctx.exception))

    async def test_a_403_without_the_fallback_names_its_status(self):
        """Sans repli, le 403 remonte tel quel : c'est la réserve qui prend la suite."""

        async def failing_fetch(url, **kwargs):
            raise scrape.HTTPStatusError(url, 403)

        async def fake_jina(url, **kwargs):
            raise AssertionError("le repli est désactivé")

        with mock.patch.object(
            scrape, "fetch_document", failing_fetch
        ), mock.patch.object(
            scrape, "extract_via_jina", fake_jina
        ):
            with self.assertRaises(scrape.HTTPStatusError) as ctx:
                await scrape.extract_page_content(
                    "https://example.com/interdit",
                    use_jina_fallback=False,
                    page_cache=TTLCache(ttl_s=60, prefix="cascade_403_off"),
                )
        self.assertEqual(ctx.exception.status, 403)

    async def test_a_403_page_is_named_in_the_scrape_errors(self):
        """L'erreur d'une page refusée dit son statut (trace de la recherche)."""

        async def failing_fetch(url, **kwargs):
            raise scrape.HTTPStatusError(url, 403)

        with mock.patch.object(scrape, "fetch_document", failing_fetch):
            _passages, errors = await scrape.scrape_urls(
                ["https://example.com/interdit"],
                use_jina_fallback=False,
                use_cache=False,
            )
        self.assertEqual(len(errors), 1)
        self.assertIn("403", errors[0]["error"])

    async def test_jina_error_stub_is_not_page_content(self):
        """Un corps « Target URL returned error » n'est pas le contenu de la page."""
        body = (
            b"Title: Example\nURL: https://example.com/x\n\n"
            b"Warning: Target URL returned error 403: Forbidden\n"
        )

        class _Resp:
            status = 200
            headers = [(b"content-type", b"text/plain; charset=utf-8")]

            async def aiter_stream(self):
                yield body

            async def aclose(self):
                pass

        async def fake_get(url, ips, *, timeout_s, headers):
            return _Resp()

        with mock.patch.object(
            scrape, "resolve_public_ips", lambda url, timeout_s=None: ("93.184.216.34",)
        ), mock.patch.object(scrape, "_pinned_get_any", fake_get):
            self.assertIsNone(await scrape.extract_via_jina("https://example.com/x"))


class ExtractionGuardTests(unittest.IsolatedAsyncioTestCase):
    """Gardes d'entrée avant lxml et survie à la mort d'un ouvrier."""

    async def _scrape_html(self, pages: dict[str, str]):
        async def fake_fetch(url, **kwargs):
            return _document(pages[url])

        with mock.patch.object(scrape, "fetch_document", fake_fetch):
            return await scrape.scrape_urls(
                list(pages),
                respect_robots=False,
                use_jina_fallback=False,
                use_cache=False,
            )

    def test_deep_page_is_rejected_by_the_guard_not_lxml(self):
        html = "<html><body>" + "<div>" * 150 + "x" + "</div>" * 150 + "</body></html>"
        with self.assertRaises(scrape.HtmlTooDeepError) as ctx:
            scrape.extract_main_content(html, "https://example.com/deep")
        self.assertEqual(ctx.exception.code, "html_too_deep")

    def test_four_megabyte_page_is_rejected_as_too_large(self):
        html = "<html><body>" + "a" * 4_000_000 + "</body></html>"
        with self.assertRaises(scrape.HtmlTooLargeError) as ctx:
            scrape.extract_main_content(html, "https://example.com/large")
        self.assertEqual(ctx.exception.code, "html_too_large")

    async def test_guard_errors_surface_as_typed_scrape_errors(self):
        pages = {
            "https://example.com/deep": "<html><body>"
            + "<div>" * 150
            + "x"
            + "</div>" * 150
            + "</body></html>",
            "https://example.com/large": "<html><body>"
            + "a" * 4_000_000
            + "</body></html>",
            "https://example.com/ok": "<html><head><title>Page</title></head>"
            "<body><article>" + "Le contenu principal de la page. " * 30
            + "</article></body></html>",
        }
        passages, errors = await self._scrape_html(pages)
        codes = {e["url"]: e.get("code") for e in errors}
        self.assertEqual(
            codes.get("https://example.com/deep"),
            "html_too_deep",
        )
        self.assertEqual(
            codes.get("https://example.com/large"),
            "html_too_large",
        )
        self.assertNotIn("https://example.com/ok", codes)
        self.assertTrue(any(p["title"] == "Page" for p in passages))

    async def test_title_entities_are_unescaped_once(self):
        body = "<body><article>" + "Le contenu principal de la page. " * 30 + "</article></body>"
        pages = {
            "https://example.com/entities": (
                "<html><head><title>&quot;Test&quot; &amp; &#039;ok&#039;</title></head>"
                + body + "</html>"
            ),
            "https://example.com/double": (
                "<html><head><title>&amp;lt;b&amp;gt;</title></head>"
                + body + "</html>"
            ),
        }
        passages, errors = await self._scrape_html(pages)
        self.assertEqual(errors, [])
        titles = {p["url"]: p["title"] for p in passages}
        self.assertEqual(titles["https://example.com/entities"], "\"Test\" & 'ok'")
        self.assertEqual(titles["https://example.com/double"], "&lt;b&gt;")

    def test_too_many_tags_is_rejected(self):
        html = "<html><body>" + "<p>x</p>" * 20 + "</body></html>"
        with mock.patch.object(scrape, "MAX_HTML_TAGS", 20):
            with self.assertRaises(scrape.HtmlTooManyTagsError) as ctx:
                scrape.extract_main_content(html, "https://example.com/many")
        self.assertEqual(ctx.exception.code, "html_too_many_tags")

    async def test_worker_death_is_typed_and_the_pool_is_recreated(self):
        pages = {
            "https://example.com/crash": "<html><head><title>X</title></head>"
            "<body><article>" + "Le contenu principal de la page. " * 30
            + "</article></body></html>",
        }
        old_pool = scrape._get_extract_pool()
        with mock.patch.object(
            scrape, "_extract_html_worker", _dying_extract_worker
        ):
            passages, errors = await self._scrape_html(pages)
        self.assertEqual(passages, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["code"], "extraction_worker_died")
        # le pool suivant est neuf et sert encore les pages ordinaires
        passages, errors = await self._scrape_html(pages)
        self.assertEqual(errors, [])
        self.assertTrue(passages)
        new_pool = scrape._get_extract_pool()
        self.assertIsNot(new_pool, old_pool)


class Soft404Tests(unittest.IsolatedAsyncioTestCase):
    """Page HTTP 200 « introuvable » ou trop courte : erreur typée soft_404."""

    async def test_soft_404_title_is_typed_and_absent_from_pages(self):
        html = (
            "<html><head><title>Page introuvable</title></head><body><article>"
            + "Le contenu de la page d'erreur est long mais ce n'est pas la page. "
            * 20
            + "</article></body></html>"
        )

        async def fake_fetch(url, **kwargs):
            return _document(html)

        with mock.patch.object(scrape, "fetch_document", fake_fetch):
            passages, errors = await scrape.scrape_urls(
                ["https://example.com/absente"],
                respect_robots=False,
                use_jina_fallback=False,
                use_cache=False,
            )
        self.assertEqual(passages, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["url"], "https://example.com/absente")
        self.assertEqual(errors[0]["code"], "soft_404")

    async def test_page_shorter_than_400_after_jina_is_soft_404(self):
        html = (
            "<html><head><title>Accueil</title></head><body><article>"
            "Court.</article></body></html>"
        )

        async def fake_fetch(url, **kwargs):
            return _document(html)

        async def fake_jina(url, **kwargs):
            return "Page rendue trop courte.", None, "Accueil"

        with mock.patch.object(
            scrape, "fetch_document", fake_fetch
        ), mock.patch.object(scrape, "extract_via_jina", fake_jina):
            passages, errors = await scrape.scrape_urls(
                ["https://example.com/courte"],
                respect_robots=False,
                use_jina_fallback=True,
                use_cache=False,
            )
        self.assertEqual(passages, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["code"], "soft_404")
        self.assertIn("court", errors[0]["error"])

    async def test_normal_page_is_unaffected(self):
        html = (
            "<html><head><title>Documentation</title></head><body><article>"
            + "Le contenu principal de la page est ici et il est suffisamment long. "
            * 20
            + "</article></body></html>"
        )

        async def fake_fetch(url, **kwargs):
            return _document(html)

        with mock.patch.object(scrape, "fetch_document", fake_fetch):
            passages, errors = await scrape.scrape_urls(
                ["https://example.com/normale"],
                respect_robots=False,
                use_jina_fallback=False,
                use_cache=False,
            )
        self.assertEqual(errors, [])
        self.assertTrue(passages)


class WallJinaRetryTests(unittest.IsolatedAsyncioTestCase):
    """Un mur anti-bot retente le rendu Jina une fois."""

    WALL_HTML = (
        "<html><head><title>Just a moment...</title></head><body>"
        "<p>Checking your browser before accessing</p></body></html>"
    )
    WALL_JINA = (
        "Just a moment... " + "Enable JavaScript and cookies to continue. " * 10,
        None,
        "Just a moment...",
    )
    GOOD_JINA = (
        "Contenu principal rendu par Jina, assez long pour être gardé. " * 20,
        None,
        "Titre Jina",
    )

    async def _extract(self, answers, prefix):
        calls: list[str] = []

        async def fake_fetch(url, **kwargs):
            return _document(self.WALL_HTML)

        async def fake_jina(url, **kwargs):
            calls.append(url)
            return answers[len(calls) - 1]

        with mock.patch.object(
            scrape, "fetch_document", fake_fetch
        ), mock.patch.object(scrape, "extract_via_jina", fake_jina):
            result = await scrape.extract_page_content(
                "https://example.com/mur",
                use_jina_fallback=True,
                page_cache=TTLCache(ttl_s=60, prefix=prefix),
            )
        return result, calls

    async def test_wall_answer_retries_jina_once(self):
        (title, text, _date), calls = await self._extract(
            [self.WALL_JINA, self.GOOD_JINA], "wall_retry"
        )
        self.assertEqual(len(calls), 2)
        self.assertIn("Contenu principal", text)
        self.assertEqual(title, "Titre Jina")

    async def test_successful_jina_answer_is_called_once(self):
        (_title, text, _date), calls = await self._extract(
            [self.GOOD_JINA], "wall_once"
        )
        self.assertEqual(len(calls), 1)
        self.assertIn("Contenu principal", text)

    async def test_two_wall_answers_keep_the_typed_captcha_error(self):
        with self.assertRaises(scrape.CaptchaWallError) as ctx:
            await self._extract(
                [self.WALL_JINA, self.WALL_JINA], "wall_twice"
            )
        self.assertEqual(ctx.exception.code, "captcha_wall")


if __name__ == "__main__":
    unittest.main()
