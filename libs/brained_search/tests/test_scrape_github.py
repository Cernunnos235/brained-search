"""Tests de la lecture des vues fichier GitHub : texte brut, pas la page HTML.

``https://github.com/<owner>/<repo>/blob/<ref>/<chemin>`` est lu à
``raw.githubusercontent.com`` ; l'URL d'origine reste celle de la page
(cache, passages, erreurs), et tout échec de la lecture brute retombe sur la
lecture normale de la page.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import scrape  # noqa: E402
from brained_search.cache import TTLCache  # noqa: E402

BLOB = "https://github.com/python/cpython/blob/main/README.rst"
RAW = "https://raw.githubusercontent.com/python/cpython/main/README.rst"
FILE_TEXT = (
    "This is Python\n==============\n\n"
    + "Python is an interpreted programming language. " * 30
)
PAGE_HTML = (
    "<html><head><title>GitHub</title></head><body><article>"
    + "contenu de la page html " * 40
    + "</article></body></html>"
)


def _fake_fetch(responses: dict) -> tuple:
    """fetch_document simulé : URL lues, exception ou corps encodé."""
    calls: list[str] = []

    async def fetch(url: str, **kwargs):
        calls.append(url)
        outcome = responses[url]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome.encode("utf-8"), "text/plain; charset=utf-8", {}

    return fetch, calls


class GithubHelpersTests(unittest.TestCase):
    def test_blob_url_maps_to_the_raw_url(self):
        self.assertEqual(scrape.github_raw_url(BLOB), RAW)
        self.assertEqual(scrape.github_raw_url(BLOB + "#L10"), RAW)
        self.assertEqual(scrape.github_raw_url(BLOB + "?plain=1"), RAW)

    def test_only_file_views_are_mapped(self):
        for url in (
            "https://github.com/python/cpython",
            "https://github.com/python/cpython/tree/main/Doc",
            "https://example.com/python/cpython/blob/main/README.rst",
        ):
            self.assertIsNone(scrape.github_raw_url(url), url)

    def test_title_comes_from_the_path(self):
        self.assertEqual(scrape.github_file_title(BLOB), "python/cpython/README.rst")
        self.assertEqual(scrape.github_file_title("https://example.com/x"), "")


class GithubRawReadTests(unittest.IsolatedAsyncioTestCase):
    def _cache(self, name: str) -> TTLCache:
        return TTLCache(ttl_s=60, prefix=name)

    async def test_blob_url_is_read_raw_and_keeps_the_github_url(self):
        fetch, calls = _fake_fetch({RAW: FILE_TEXT, BLOB: PAGE_HTML})
        with mock.patch.object(scrape, "fetch_document", fetch):
            title, text, date = await scrape.extract_page_content(
                BLOB,
                use_jina_fallback=False,
                page_cache=self._cache("github_raw"),
            )
        self.assertEqual(calls, [RAW])
        self.assertEqual(text, FILE_TEXT)
        self.assertEqual(title, "python/cpython/README.rst")
        self.assertIsNone(date)

    async def test_the_page_cache_is_keyed_by_the_github_url(self):
        fetch, calls = _fake_fetch({RAW: FILE_TEXT, BLOB: PAGE_HTML})
        cache = self._cache("github_cache")
        with mock.patch.object(scrape, "fetch_document", fetch):
            await scrape.extract_page_content(
                BLOB, use_jina_fallback=False, page_cache=cache
            )
            second, _calls = _fake_fetch({})  # aucune lecture ne doit repartir
            with mock.patch.object(scrape, "fetch_document", second):
                title, text, _date = await scrape.extract_page_content(
                    BLOB, use_jina_fallback=False, page_cache=cache
                )
        self.assertEqual(title, "python/cpython/README.rst")
        self.assertEqual(text, FILE_TEXT)

    async def test_a_line_fragment_is_stripped(self):
        fetch, calls = _fake_fetch({RAW: FILE_TEXT, BLOB + "#L10": PAGE_HTML})
        with mock.patch.object(scrape, "fetch_document", fetch):
            await scrape.extract_page_content(
                BLOB + "#L10",
                use_jina_fallback=False,
                page_cache=self._cache("github_fragment"),
            )
        self.assertEqual(calls, [RAW])

    async def test_a_raw_failure_falls_back_to_the_page(self):
        fetch, calls = _fake_fetch(
            {RAW: scrape.HTTPStatusError(RAW, 404), BLOB: PAGE_HTML}
        )
        with mock.patch.object(scrape, "fetch_document", fetch):
            _title, text, _date = await scrape.extract_page_content(
                BLOB,
                use_jina_fallback=False,
                page_cache=self._cache("github_fallback"),
            )
        self.assertEqual(calls, [RAW, BLOB])
        self.assertIn("contenu de la page html", text)

    async def test_an_empty_raw_body_falls_back_to_the_page(self):
        fetch, calls = _fake_fetch({RAW: "  \n ", BLOB: PAGE_HTML})
        with mock.patch.object(scrape, "fetch_document", fetch):
            _title, text, _date = await scrape.extract_page_content(
                BLOB,
                use_jina_fallback=False,
                page_cache=self._cache("github_empty"),
            )
        self.assertEqual(calls, [RAW, BLOB])
        self.assertIn("contenu de la page html", text)

    async def test_a_robots_refusal_on_the_raw_url_falls_back(self):
        fetch, calls = _fake_fetch(
            {RAW: scrape.RefusedURLError("robots.txt interdit"), BLOB: PAGE_HTML}
        )
        with mock.patch.object(scrape, "fetch_document", fetch):
            _title, text, _date = await scrape.extract_page_content(
                BLOB,
                use_jina_fallback=False,
                page_cache=self._cache("github_robots"),
            )
        self.assertEqual(calls, [RAW, BLOB])
        self.assertIn("contenu de la page html", text)

    async def test_non_github_urls_are_untouched(self):
        url = "https://example.com/page"
        fetch, calls = _fake_fetch({url: PAGE_HTML})
        with mock.patch.object(scrape, "fetch_document", fetch):
            await scrape.extract_page_content(
                url,
                use_jina_fallback=False,
                page_cache=self._cache("github_other"),
            )
        self.assertEqual(calls, [url])

    async def test_repository_home_and_tree_are_not_rewritten(self):
        for i, url in enumerate(
            (
                "https://github.com/python/cpython",
                "https://github.com/python/cpython/tree/main/Doc",
            )
        ):
            with self.subTest(url=url):
                fetch, calls = _fake_fetch({url: PAGE_HTML})
                with mock.patch.object(scrape, "fetch_document", fetch):
                    await scrape.extract_page_content(
                        url,
                        use_jina_fallback=False,
                        page_cache=self._cache(f"github_home_{i}"),
                    )
                self.assertEqual(calls, [url])

    async def test_passages_keep_the_github_url(self):
        fetch, _calls = _fake_fetch({RAW: FILE_TEXT, BLOB: PAGE_HTML})
        with mock.patch.object(scrape, "fetch_document", fetch):
            passages, errors = await scrape.scrape_urls(
                [BLOB], use_jina_fallback=False, use_cache=False
            )
        self.assertEqual(errors, [])
        self.assertTrue(passages)
        self.assertTrue(all(p["url"] == BLOB for p in passages))
        self.assertEqual(passages[0]["title"], "python/cpython/README.rst")


if __name__ == "__main__":
    unittest.main()
