"""Tests de la lecture des documents et des murs anti-bot (brained_search.scrape).

Couverture : extraction PDF locale (pypdf) sur un vrai serveur HTTP local —
passages étiquetés par page, plafond de pages choisi par BM25, PDF deviné au
``%PDF-``, budget dépassé typé — puis détection des murs anti-bot : page de
défi Cloudflare (jamais rendue comme contenu), article légitime qui cite un
marqueur, ``429`` et ``403`` typés.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import scrape  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PDF_BYTES = (FIXTURES / "sample_three_pages.pdf").read_bytes()
PDF_TITLE = "Document de test des pages"

WALL_HTML = b"""<html><head><title>Just a moment...</title>
<script src="/cdn-cgi/challenge-platform/h/b/orchestrate/jsch/v1"></script>
</head><body><h1>Checking your browser before accessing</h1>
<p>Enable JavaScript and cookies to continue</p></body></html>"""

#: Article légitime qui *cite* un marqueur de défi : il ne doit pas être écarté.
LONG_ARTICLE = (
    "<html><head><title>Pourquoi les murs anti-bot gênent la recherche</title>"
    "</head><body><article>"
    + "Le blogueur raconte son enquête sur les protections des sites. " * 6
    + "Il cite la phrase just a moment que Cloudflare affiche à ses visiteurs. "
    + "Puis il explique comment un lecteur tiers rend la page à sa place. " * 6
    + "</article></body></html>"
)


def _test_is_safe_url(url: str) -> bool:
    """Garde SSRF de test : autorise le serveur local."""
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https"):
        return False
    return (parts.hostname or "").lower() != "169.254.169.254"


class _Handler(BaseHTTPRequestHandler):
    hits: dict[str, int] = {}

    def do_GET(self):
        path = urlsplit(self.path).path
        _Handler.hits[path] = _Handler.hits.get(path, 0) + 1
        extra: dict[str, str] = {}
        if path == "/doc.pdf":
            status, body, ctype = 200, PDF_BYTES, "application/pdf"
        elif path == "/sniff":
            status, body, ctype = 200, PDF_BYTES, "application/octet-stream"
        elif path == "/wall":
            status, body, ctype = 200, WALL_HTML, "text/html; charset=utf-8"
        elif path == "/wall-header":
            status, body, ctype = 200, LONG_ARTICLE.encode(), "text/html"
            extra["cf-mitigated"] = "challenge"
        elif path == "/long":
            status, body, ctype = 200, LONG_ARTICLE.encode(), "text/html"
        elif path == "/wall-403":
            status, body, ctype = 403, b"<html><body>blocked</body></html>", "text/html"
            extra["cf-mitigated"] = "challenge"
        elif path == "/wall-503":
            status, body, ctype = 503, WALL_HTML, "text/html; charset=utf-8"
        elif path == "/rate":
            status, body, ctype = 429, b"slow down", "text/html"
        elif path == "/deny":
            status, body, ctype = 403, b"forbidden", "text/html"
        else:
            status, body, ctype = 404, b"nope", "text/html"
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for name, value in extra.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


class DocumentScrapeTests(unittest.IsolatedAsyncioTestCase):
    server: ThreadingHTTPServer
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
        _Handler.hits = {}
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

    async def _scrape(self, path: str, **kwargs):
        kwargs.setdefault("use_jina_fallback", False)
        kwargs.setdefault("use_cache", False)
        return await scrape.scrape_urls(
            [f"{self.base}{path}"], respect_robots=False, **kwargs
        )

    # --- PDF -----------------------------------------------------------------

    async def test_pdf_pages_become_labelled_passages(self):
        passages, errors = await self._scrape("/doc.pdf")
        self.assertEqual(errors, [])
        labels = {p.get("page_label") for p in passages}
        self.assertEqual(labels, {"p. 1", "p. 2", "p. 3"})
        self.assertTrue(all(p["content_type"] == "application/pdf" for p in passages))
        self.assertTrue(all(p["title"] == PDF_TITLE for p in passages))
        by_label = {p["page_label"]: p["text"] for p in passages}
        self.assertIn("baleine", by_label["p. 2"])
        self.assertIn("zebre", by_label["p. 3"])

    async def test_pdf_page_cap_keeps_the_pages_the_query_asks_for(self):
        passages, errors = await self._scrape(
            "/doc.pdf", pdf_max_pages=2, query="baleine zebre"
        )
        self.assertEqual(errors, [])
        # deux pages retenues, rendues dans l'ordre du document
        self.assertEqual([p["page_label"] for p in passages], ["p. 2", "p. 3"])

    async def test_pdf_is_sniffed_from_octet_stream(self):
        passages, errors = await self._scrape("/sniff")
        self.assertEqual(errors, [])
        self.assertEqual(len({p["page_label"] for p in passages}), 3)
        self.assertTrue(all(p["content_type"] == "application/pdf" for p in passages))

    async def test_pdf_budget_overrun_is_typed(self):
        passages, errors = await self._scrape("/doc.pdf", pdf_budget_s=0.001)
        self.assertEqual(passages, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["code"], "pdf_extraction_failed")
        self.assertIn("PDF", errors[0]["error"])

    async def test_pdf_extraction_is_not_cached(self):
        first, _errors = await self._scrape("/doc.pdf", use_cache=True)
        second, _errors = await self._scrape("/doc.pdf", use_cache=True)
        self.assertTrue(first and second)
        self.assertEqual(
            _Handler.hits["/doc.pdf"], 2, "un PDF ne doit pas être mis en cache"
        )

    async def test_pdf_without_pypdf_is_typed(self):
        with mock.patch.object(scrape, "_pdf_pages", side_effect=ImportError("pypdf")):
            _passages, errors = await self._scrape("/doc.pdf")
        self.assertEqual(errors[0]["code"], "pdf_unsupported")

    async def test_a_failed_pdf_gets_one_jina_attempt(self):
        jina_text = "Rendu tiers du PDF par le lecteur. " * 20

        async def fake_jina(url, **kwargs):
            return jina_text, None, "Titre Jina"

        with (
            mock.patch.object(scrape, "extract_via_jina", fake_jina),
            mock.patch.object(scrape, "_pdf_pages", side_effect=ImportError("pypdf")),
        ):
            passages, errors = await self._scrape("/doc.pdf", use_jina_fallback=True)
        self.assertEqual(errors, [])
        self.assertTrue(passages)
        self.assertNotIn("page_label", passages[0])

    # --- murs anti-bot -------------------------------------------------------

    async def test_cloudflare_challenge_is_a_typed_wall(self):
        passages, errors = await self._scrape("/wall")
        self.assertEqual(passages, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["code"], "captcha_wall")
        self.assertIn("anti-bot", errors[0]["error"])

    async def test_cf_mitigated_header_is_a_wall(self):
        passages, errors = await self._scrape("/wall-header")
        self.assertEqual(passages, [])
        self.assertEqual(errors[0]["code"], "captcha_wall")

    async def test_a_403_with_the_cloudflare_challenge_header_is_a_wall(self):
        # le cas réel : Cloudflare répond 403 (et non 200) avec cet en-tête
        passages, errors = await self._scrape("/wall-403")
        self.assertEqual(passages, [])
        self.assertEqual(errors[0]["code"], "captcha_wall")
        # le statut survit à l'erreur typée
        self.assertIsInstance(
            scrape.CaptchaWallError("https://x/", 403), scrape.HTTPStatusError
        )

    async def test_a_503_with_a_challenge_body_is_a_wall(self):
        passages, errors = await self._scrape("/wall-503")
        self.assertEqual(passages, [])
        self.assertEqual(errors[0]["code"], "captcha_wall")

    async def test_a_long_article_quoting_a_marker_is_kept(self):
        passages, errors = await self._scrape("/long")
        self.assertEqual(errors, [])
        self.assertTrue(passages)
        self.assertTrue(any("just a moment" in p["text"] for p in passages))

    async def test_rate_limited_is_typed(self):
        _passages, errors = await self._scrape("/rate")
        self.assertEqual(errors[0]["code"], "rate_limited")
        self.assertIn("429", errors[0]["error"])

    async def test_access_denied_is_typed(self):
        _passages, errors = await self._scrape("/deny")
        self.assertEqual(errors[0]["code"], "access_denied")
        self.assertIn("403", errors[0]["error"])

    # --- briques testées directement ----------------------------------------

    def test_pdf_query_never_scores_pages_beyond_the_scan_window(self):
        # fenêtre réduite à deux pages : la requête parle de la page 3, qui
        # n'est donc jamais candidate (aucune extraction au-delà du plafond)
        data = PDF_BYTES
        with mock.patch.object(scrape, "_PDF_SCAN_MAX_PAGES", 2):
            pages = scrape.extract_pdf_pages(data, max_pages=2, query="zebre")
        self.assertEqual([number for number, _text in pages], [1, 2])

    def test_detect_bot_wall_signatures(self):
        self.assertEqual(
            scrape.detect_bot_wall(
                200, {}, WALL_HTML.decode(), "Just a moment", min_chars=400
            ),
            "captcha_wall",
        )
        self.assertEqual(
            scrape.detect_bot_wall(
                200, {"cf-mitigated": "challenge"}, "", "x" * 900, min_chars=400
            ),
            "captcha_wall",
        )
        self.assertEqual(
            scrape.detect_bot_wall(429, {}, "", "", min_chars=400), "rate_limited"
        )
        self.assertEqual(
            scrape.detect_bot_wall(403, {}, "", "", min_chars=400), "access_denied"
        )
        self.assertIsNone(scrape.detect_bot_wall(200, {}, "", "y" * 900, min_chars=400))


if __name__ == "__main__":
    unittest.main()
