"""Tests unitaires de ``brained_search.repo_files`` (outil MCP list_repo_files).

L'API GitHub est simulée par ``httpx.MockTransport`` : aucun test ne part sur
le réseau, aucun jeton n'est utilisé.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search.repo_files import list_repo_files, parse_repo  # noqa: E402


def _mock(routes):
    """(client, requêtes) : routes = {chemin: (statut, corps JSON)}."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        status, payload = routes.get(
            request.url.path, (404, {"message": "Not Found"})
        )
        return httpx.Response(status, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), calls


def _tree(*paths, truncated=False):
    items = [{"path": path, "type": "blob", "size": 10} for path in paths]
    items.append({"path": "src", "type": "tree"})
    return {"sha": "abc123", "tree": items, "truncated": truncated}


class ParseRepoTests(unittest.TestCase):
    """Formes de ``repo`` acceptées, et refus des autres (avant tout appel)."""

    def test_owner_repo(self):
        self.assertEqual(parse_repo("octo/hello"), ("octo", "hello", ""))
        self.assertEqual(parse_repo("  octo/hello/  "), ("octo", "hello", ""))

    def test_repository_urls(self):
        for value in (
            "https://github.com/octo/hello",
            "https://github.com/octo/hello/",
            "http://www.github.com/octo/hello",
            "https://github.com/octo/hello.git",
            "https://github.com/octo/hello?tab=readme-ov-file",
        ):
            self.assertEqual(parse_repo(value), ("octo", "hello", ""), value)

    def test_tree_and_blob_urls_carry_the_ref(self):
        self.assertEqual(
            parse_repo("https://github.com/octo/hello/tree/dev"),
            ("octo", "hello", "dev"),
        )
        self.assertEqual(
            parse_repo("https://github.com/octo/hello/blob/v1.2/src/a.py"),
            ("octo", "hello", "v1.2"),
        )

    def test_other_forms_are_refused(self):
        for value in (
            "",
            "   ",
            "octo",
            "octo/hello/extra",
            "https://gitlab.com/octo/hello",
            "https://github.com/octo/hello/issues",
            "https://github.com/octo/hello/tree",
            "https://github.com/search?q=hello",
            "ftp://github.com/octo/hello",
            "https://github.com/octo",
        ):
            self.assertIsNone(parse_repo(value), value)


class ListRepoFilesTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_branch_then_recursive_tree(self):
        client, calls = _mock(
            {
                "/repos/octo/hello": (200, {"default_branch": "main"}),
                "/repos/octo/hello/git/trees/main": (
                    200,
                    _tree("README.md", "src/app.py"),
                ),
            }
        )
        data = await list_repo_files("https://github.com/octo/hello", client=client)

        self.assertEqual(
            [call.url.path for call in calls],
            ["/repos/octo/hello", "/repos/octo/hello/git/trees/main"],
        )
        self.assertEqual(calls[1].url.params["recursive"], "1")
        self.assertEqual(data["repo"], "octo/hello")
        self.assertEqual(data["ref"], "main")
        # seuls les fichiers (type blob) sont rendus, jamais les répertoires
        self.assertEqual(
            [item["path"] for item in data["files"]], ["README.md", "src/app.py"]
        )
        self.assertEqual(
            data["files"][0]["url"],
            "https://github.com/octo/hello/blob/main/README.md",
        )
        self.assertEqual(
            (data["total"], data["returned"], data["truncated"], data["error"]),
            (2, 2, False, ""),
        )

    async def test_ref_skips_the_repository_call(self):
        client, calls = _mock(
            {"/repos/octo/hello/git/trees/dev": (200, _tree("a.py"))}
        )
        data = await list_repo_files("octo/hello", ref="dev", client=client)

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].url.path, "/repos/octo/hello/git/trees/dev")
        self.assertEqual(data["ref"], "dev")
        self.assertEqual(
            data["files"][0]["url"], "https://github.com/octo/hello/blob/dev/a.py"
        )

    async def test_pattern_filters_case_insensitively_on_the_full_path(self):
        client, _ = _mock(
            {
                "/repos/octo/hello": (200, {"default_branch": "main"}),
                "/repos/octo/hello/git/trees/main": (
                    200,
                    _tree("README.md", "src/App.PY", "src/app.py", "docs/app.txt"),
                ),
            }
        )
        data = await list_repo_files("octo/hello", pattern="*.PY", client=client)

        self.assertEqual(
            [item["path"] for item in data["files"]], ["src/App.PY", "src/app.py"]
        )
        self.assertEqual((data["total"], data["returned"]), (2, 2))

    async def test_pattern_with_question_mark(self):
        client, _ = _mock(
            {
                "/repos/octo/hello/git/trees/main": (
                    200,
                    _tree("a.py", "b.py", "ab.py"),
                ),
            }
        )
        data = await list_repo_files("octo/hello", "?.py", ref="main", client=client)

        self.assertEqual([item["path"] for item in data["files"]], ["a.py", "b.py"])

    async def test_cap_marks_truncated(self):
        client, _ = _mock(
            {
                "/repos/octo/hello/git/trees/main": (
                    200,
                    _tree("a.py", "b.py", "c.py"),
                ),
            }
        )
        data = await list_repo_files(
            "octo/hello", ref="main", max_files=2, client=client
        )

        self.assertEqual([item["path"] for item in data["files"]], ["a.py", "b.py"])
        self.assertEqual((data["total"], data["returned"]), (3, 2))
        self.assertTrue(data["truncated"])

    async def test_api_truncated_tree_is_reported(self):
        client, _ = _mock(
            {
                "/repos/octo/hello/git/trees/main": (
                    200,
                    _tree("a.py", truncated=True),
                ),
            }
        )
        data = await list_repo_files("octo/hello", ref="main", client=client)

        self.assertEqual((data["total"], data["returned"]), (1, 1))
        self.assertTrue(data["truncated"])

    async def test_api_error_returns_the_error_field(self):
        client, _ = _mock({"/repos/octo/missing": (404, {"message": "Not Found"})})
        data = await list_repo_files("octo/missing", client=client)

        self.assertEqual(data["files"], [])
        self.assertEqual((data["total"], data["returned"]), (0, 0))
        self.assertFalse(data["truncated"])
        self.assertIn("404", data["error"])
        self.assertIn("Not Found", data["error"])

    async def test_network_failure_is_an_error_not_an_exception(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectTimeout("timed out", request=request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        data = await list_repo_files("octo/hello", client=client)

        self.assertEqual(data["files"], [])
        self.assertIn("injoignable", data["error"])
        self.assertIn("ConnectTimeout", data["error"])

    async def test_invalid_repo_makes_no_request(self):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            raise AssertionError("appel réseau inattendu")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        data = await list_repo_files("https://gitlab.com/octo/hello", client=client)

        self.assertEqual(calls, [])
        self.assertTrue(data["error"])
        self.assertEqual(data["files"], [])

    async def test_token_goes_in_the_header_and_never_in_the_result(self):
        routes = {
            "/repos/octo/hello": (200, {"default_branch": "main"}),
            "/repos/octo/hello/git/trees/main": (200, _tree("README.md")),
        }
        client, calls = _mock(routes)
        data = await list_repo_files(
            "octo/hello", token="secret-token-123", client=client
        )

        self.assertEqual(
            calls[0].headers["Authorization"], "Bearer secret-token-123"
        )
        self.assertNotIn("secret-token-123", json.dumps(data))

        plain, plain_calls = _mock(routes)
        await list_repo_files("octo/hello", client=plain)
        self.assertNotIn("Authorization", plain_calls[0].headers)


if __name__ == "__main__":
    unittest.main()
