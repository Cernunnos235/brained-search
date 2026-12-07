"""Tests des noms de modèles : l'étiquette fournisseur ne part jamais en HTTP.

L'interface affiche les entrées du pool sous « or-baidu/… », « lgw-kimi… » :
c'est une étiquette de fournisseur (2-3 lettres) stockée dans la **clé** du
pool. Le nom envoyé au fournisseur est le modèle seul. Ce fichier verrouille
cette frontière aux deux endroits où elle peut fuir :

- ``provider_labels`` : la séparation étiquette / modèle elle-même ;
- ``mcp_server._openai_compatible_llm`` : le corps HTTP d'un serveur MCP
  autonome, qui recopie ``BRAINED_LLM1_MODEL``.

Exécutables avec ``python -m unittest`` (depuis libs/brained_search) ou pytest.
"""

from __future__ import annotations

import asyncio
import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search.mcp_server import (  # noqa: E402
    _fallback_specs,
    _openai_compatible_llm,
    _provider_llm,
    _with_fallbacks,
)
from brained_search.provider_labels import (  # noqa: E402
    PROVIDER_PREFIXES,
    split_provider_prefix,
    strip_provider_prefix,
)


class StripProviderPrefixTests(unittest.TestCase):
    def test_known_prefixes_are_removed(self):
        self.assertEqual(
            strip_provider_prefix("or-baidu/ernie-5.5-flash-preview:free"),
            "baidu/ernie-5.5-flash-preview:free",
        )
        self.assertEqual(strip_provider_prefix("lgw-kimi-k3.1-pro"), "kimi-k3.1-pro")
        self.assertEqual(strip_provider_prefix("oc-gpt-oss:20b"), "gpt-oss:20b")

    def test_bare_model_name_is_unchanged(self):
        for name in (
            "baidu/ernie-5.5-flash-preview:free",
            "particle-ai/particle-1:free",
            "liquid/lfm-3-1.7b:free",
            "mistralai/mistral-small-3.2-24b-instruct",
            "qwen4:8b",
        ):
            self.assertEqual(strip_provider_prefix(name), name)

    def test_is_idempotent(self):
        once = strip_provider_prefix("or-baidu/ernie-5.5-flash-preview:free")
        self.assertEqual(strip_provider_prefix(once), once)

    def test_model_name_starting_with_a_prefix_letter_is_not_amputated(self):
        """Un modèle qui commence vraiment par « or » n'y perd pas la tête."""
        self.assertEqual(strip_provider_prefix("orion-14b"), "orion-14b")
        self.assertEqual(strip_provider_prefix("openai/gpt-4o"), "openai/gpt-4o")

    def test_empty_values(self):
        self.assertEqual(strip_provider_prefix(None), "")
        self.assertEqual(strip_provider_prefix(""), "")
        self.assertEqual(strip_provider_prefix("   "), "")

    def test_split_returns_provider(self):
        self.assertEqual(
            split_provider_prefix("or-baidu/x:free"), ("openrouter", "baidu/x:free")
        )
        self.assertEqual(split_provider_prefix("baidu/x:free"), (None, "baidu/x:free"))

    def test_prefixes_map_to_expected_providers(self):
        self.assertEqual(PROVIDER_PREFIXES["or"], "openrouter")
        self.assertEqual(PROVIDER_PREFIXES["lgw"], "llmgateway")
        self.assertEqual(PROVIDER_PREFIXES["oc"], "ollama")


def _fake_post(capture: dict):
    async def fake_post(self, url, **kwargs):  # noqa: ANN001 - signature httpx
        capture["url"] = url
        capture["model"] = kwargs["json"]["model"]

        class _Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"choices": [{"message": {"content": "ok"}}]}

        return _Response()

    return fake_post


class OpenAiCompatibleLlmTests(unittest.TestCase):
    """Le corps HTTP porte le modèle seul, jamais l'étiquette fournisseur."""

    def _call_with_env(self, env: dict, prompt: str = "p") -> dict:
        capture: dict = {}
        with unittest.mock.patch.dict("os.environ", env, clear=False):
            llm = _openai_compatible_llm("LLM1")
            self.assertIsNotNone(
                llm, "configuration sum_LLM (LLM1) considérée incomplète"
            )
            with unittest.mock.patch.object(
                __import__("httpx").AsyncClient, "post", _fake_post(capture)
            ):
                asyncio.run(llm(prompt))
        return capture

    def test_prefixed_model_is_stripped_before_the_request(self):
        capture = self._call_with_env(
            {
                "BRAINED_LLM1_BASE_URL": "https://openrouter.ai/api/v1",
                "BRAINED_LLM1_API_KEY": "k",
                "BRAINED_LLM1_MODEL": "or-baidu/ernie-5.5-flash-preview:free",
            }
        )
        self.assertEqual(capture["model"], "baidu/ernie-5.5-flash-preview:free")
        self.assertEqual(
            capture["url"], "https://openrouter.ai/api/v1/chat/completions"
        )

    def test_bare_model_is_sent_unchanged(self):
        capture = self._call_with_env(
            {
                "BRAINED_LLM1_BASE_URL": "https://openrouter.ai/api/v1",
                "BRAINED_LLM1_API_KEY": "k",
                "BRAINED_LLM1_MODEL": "baidu/ernie-5.5-flash-preview:free",
            }
        )
        self.assertEqual(capture["model"], "baidu/ernie-5.5-flash-preview:free")

    def test_prefix_alone_is_not_a_model(self):
        """Une valeur réduite à l'étiquette ne doit pas produire « or- »."""
        with unittest.mock.patch.dict(
            "os.environ",
            {
                "BRAINED_LLM1_BASE_URL": "https://x/v1",
                "BRAINED_LLM1_API_KEY": "k",
                "BRAINED_LLM1_MODEL": "or-",
            },
            clear=False,
        ):
            self.assertIsNone(_openai_compatible_llm("LLM1"))


class FallbackSpecTests(unittest.TestCase):
    def test_accepts_provider_slash_model_string(self):
        specs = _fallback_specs("openrouter/baidu/x:free,lgw/kimi-k3.1-pro")
        self.assertEqual(
            [(s.provider, s.model) for s in specs],
            [("openrouter", "baidu/x:free"), ("llmgateway", "kimi-k3.1-pro")],
        )

    def test_accepts_object_list(self):
        specs = _fallback_specs(
            [{"provider": "openrouter", "model": "particle-ai/particle-1:free"}]
        )
        self.assertEqual(
            [(s.provider, s.model) for s in specs],
            [("openrouter", "particle-ai/particle-1:free")],
        )

    def test_prefixed_fallback_model_is_cleaned(self):
        """Un client qui recopie le nom du pool obtient le bon modèle HTTP."""
        specs = _fallback_specs([{"provider": "or", "model": "or-baidu/x:free"}])
        self.assertEqual(specs[0].model, "baidu/x:free")

    def test_empty_entries_are_dropped(self):
        self.assertEqual(_fallback_specs(None), [])
        self.assertEqual(_fallback_specs(""), [])
        self.assertEqual(
            _fallback_specs([{"provider": "openrouter", "model": " "}]), []
        )


class WithFallbacksTests(unittest.TestCase):
    def test_primary_failure_falls_back(self):
        calls: list[str] = []

        async def primary(prompt):
            calls.append("primary")
            raise RuntimeError("404 model unavailable")

        async def backup(prompt):
            calls.append("backup")
            return "ok"

        chain = _with_fallbacks(
            primary, _fallback_specs([{"provider": "x", "model": "y"}])
        )
        # _provider_llm refuse le fournisseur inconnu : on teste la cascade
        # explicitement en remplaçant la construction du repli
        with unittest.mock.patch(
            "brained_search.mcp_server._provider_llm", return_value=backup
        ):
            chain = _with_fallbacks(
                primary, _fallback_specs([{"provider": "openrouter", "model": "y"}])
            )
        self.assertEqual(asyncio.run(chain("p")), "ok")
        self.assertEqual(calls, ["primary", "backup"])

    def test_without_any_model_returns_none(self):
        self.assertIsNone(_with_fallbacks(None, []))

    def test_provider_without_key_is_skipped(self):
        with unittest.mock.patch.dict("os.environ", {}, clear=False):
            self.assertIsNone(_provider_llm("openrouter", "baidu/x:free"))


if __name__ == "__main__":
    unittest.main()
