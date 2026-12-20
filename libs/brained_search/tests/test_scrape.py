"""Tests unitaires du scraping (brained_search.scrape).

Couverture : lecture HTML via le pool httpcore épinglé (régression API
httpcore 1.x : timeouts en extensions de requête, headers en liste de
tuples, flux via aiter_stream), redirections (+ re-vérification SSRF),
robots.txt (interdit / absent / fail-open), plafond d'octets, erreurs HTTP.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou
pytest. Un vrai serveur HTTP local est utilisé : les gardes SSRF
(is_safe_url / assert_public_host / resolve_public_ips) sont remplacés
pour faire pointer le "pinning" vers 127.0.0.1.
"""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

import httpcore  # noqa: E402
from brained_search import scrape  # noqa: E402

HTML_PAGE = (
    b"<html><head><title>Test</title></head>"
    b"<body><article>contenu principal de la page</article></body></html>"
)
BIG_BODY = b"a" * 100_000


def _test_is_safe_url(url: str) -> bool:
    """Garde SSRF de test : autorise le serveur local, bloque quand même
    l'endpoint de métadonnées cloud (pour tester la re-vérification SSRF
    après redirection)."""
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https"):
        return False
    host = (parts.hostname or "").lower()
    return host != "169.254.169.254"


class _Handler(BaseHTTPRequestHandler):
    robots_response: tuple[int, bytes] = (404, b"")  # surchargé par les tests

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/robots.txt":
            status, body = self.robots_response
            ctype = "text/plain"
        elif path in ("/", "/page", "/ok", "/private"):
            status, body, ctype = 200, HTML_PAGE, "text/html; charset=utf-8"
        elif path == "/final":
            status, body, ctype = 200, b"<html>page finale</html>", "text/html"
        elif path == "/redir":
            self.send_response(301)
            self.send_header("Location", "/final")
            self.end_headers()
            return
        elif path == "/loop":
            self.send_response(301)
            self.send_header("Location", "/loop")
            self.end_headers()
            return
        elif path == "/redir-priv":
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta")
            self.end_headers()
            return
        elif path == "/boom":
            status, body, ctype = 500, b"err", "text/html"
        elif path == "/json":
            status, body, ctype = 200, b"{}", "application/json"
        elif path == "/zip":
            status, body, ctype = 200, b"PK\x03\x04archive", "application/zip"
        elif path == "/big":
            status, body, ctype = 200, BIG_BODY, "text/html; charset=utf-8"
        elif path == "/latin1":
            status, body, ctype = (
                200,
                "caf\xe9".encode("latin-1"),
                "text/html; charset=latin-1",
            )
        else:
            status, body, ctype = 404, b"nope", "text/html"
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


class ScrapeTestCase(unittest.IsolatedAsyncioTestCase):
    server: ThreadingHTTPServer
    thread: threading.Thread
    base: str

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _Handler.robots_response = (404, b"")
        self._patchers: list = [
            mock.patch.object(scrape, "is_safe_url", _test_is_safe_url),
            mock.patch.object(scrape, "assert_public_host", lambda url: None),
            mock.patch.object(scrape, "resolve_public_ips", lambda url: ("127.0.0.1",)),
        ]
        for p in self._patchers:
            p.start()

    def tearDown(self):
        for p in self._patchers:
            p.stop()

    # --- HTML / chemin httpcore de bout en bout -----------------------------

    async def test_fetch_html_page(self):
        html = await scrape.fetch_page(f"{self.base}/page", respect_robots=False)
        self.assertIn(b"contenu principal".decode(), html)
        self.assertIn("<title>Test</title>", html)

    async def test_pinned_get_returns_httpcore_response(self):
        resp = await scrape._pinned_get(
            f"{self.base}/page",
            "127.0.0.1",
            timeout_s=5.0,
            headers={"User-Agent": "test"},
        )
        try:
            self.assertIsInstance(resp, httpcore.Response)
            self.assertEqual(resp.status, 200)
            # headers : liste de tuples d'octets, lecture via _header
            self.assertEqual(
                scrape._header(resp, "Content-Type"), "text/html; charset=utf-8"
            )
            body = b""
            async for chunk in resp.aiter_stream():
                body += chunk
            self.assertIn(b"contenu principal", body)
        finally:
            await resp.aclose()

    async def test_charset_from_content_type(self):
        html = await scrape.fetch_page(f"{self.base}/latin1", respect_robots=False)
        self.assertIn("café", html)

    # --- redirections --------------------------------------------------------

    async def test_redirect_followed(self):
        html = await scrape.fetch_page(f"{self.base}/redir", respect_robots=False)
        self.assertIn("page finale", html)

    async def test_redirect_to_private_ip_blocked(self):
        with self.assertRaises(ValueError) as ctx:
            await scrape.fetch_page(f"{self.base}/redir-priv", respect_robots=False)
        self.assertIn("SSRF", str(ctx.exception))

    async def test_too_many_redirects(self):
        with self.assertRaises(ValueError) as ctx:
            await scrape.fetch_page(f"{self.base}/loop", respect_robots=False)
        self.assertIn("trop de redirections", str(ctx.exception))

    # --- erreurs et types de contenu ----------------------------------------

    async def test_http_error_raises(self):
        with self.assertRaises(ValueError) as ctx:
            await scrape.fetch_page(f"{self.base}/boom", respect_robots=False)
        self.assertIn("HTTP 500", str(ctx.exception))

    async def test_non_html_content_type_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            await scrape.fetch_page(f"{self.base}/zip", respect_robots=False)
        self.assertIn("type de contenu", str(ctx.exception))

    # --- plafond d'octets ----------------------------------------------------

    async def test_max_bytes_cap(self):
        html = await scrape.fetch_page(
            f"{self.base}/big", max_bytes=1000, respect_robots=False
        )
        self.assertEqual(len(html.encode("utf-8")), 1000)

    async def test_read_capped_stops_early(self):
        async def gen():
            for _ in range(10):
                yield b"x" * 1000

        resp = httpcore.Response(
            200, headers=[(b"content-type", b"text/html")], content=gen()
        )
        text = await scrape._read_capped(resp, 2500)
        self.assertEqual(len(text), 2500)

    # --- robots.txt ----------------------------------------------------------

    async def test_robots_disallow_blocks_page(self):
        _Handler.robots_response = (200, b"User-agent: *\nDisallow: /private\n")
        robots = scrape.RobotsCache(user_agent="test-agent")
        with self.assertRaises(ValueError) as ctx:
            await scrape.fetch_page(
                f"{self.base}/private", respect_robots=True, robots=robots
            )
        self.assertIn("robots.txt", str(ctx.exception))
        # une page autorisée passe
        html = await scrape.fetch_page(
            f"{self.base}/ok", respect_robots=True, robots=robots
        )
        self.assertIn("contenu principal", html)

    async def test_robots_missing_fail_open(self):
        _Handler.robots_response = (404, b"")
        robots = scrape.RobotsCache(user_agent="test-agent")
        html = await scrape.fetch_page(
            f"{self.base}/page", respect_robots=True, robots=robots
        )
        self.assertIn("contenu principal", html)

    async def test_robots_unreachable_fail_open(self):
        # robots.txt qui plante côté réseau -> fail-open (allow_all)
        robots = scrape.RobotsCache(user_agent="test-agent")
        with mock.patch.object(
            scrape, "_pinned_get", side_effect=OSError("connexion refusée")
        ):
            self.assertTrue(await robots.allows(f"{self.base}/page"))


class SafeUrlTestCase(unittest.TestCase):
    """Garde SSRF synchrone (sans patch) : IP littérales privées bloquées."""

    def test_private_and_metadata_blocked(self):
        self.assertFalse(scrape.is_safe_url("http://127.0.0.1/"))
        self.assertFalse(scrape.is_safe_url("http://169.254.169.254/latest"))
        self.assertFalse(scrape.is_safe_url("http://10.0.0.5/"))
        self.assertFalse(scrape.is_safe_url("http://[::1]/"))
        self.assertFalse(scrape.is_safe_url("file:///etc/passwd"))
        self.assertFalse(scrape.is_safe_url("http://localhost/"))

    def test_public_allowed(self):
        self.assertTrue(scrape.is_safe_url("https://example.com/page"))


if __name__ == "__main__":
    unittest.main()
