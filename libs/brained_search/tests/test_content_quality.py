"""Règles « contenu exploitable » (llm2 + scrape), mesurées le 2026-12-02.

Trois observations des appels MCP réels ont produit ce fichier :

1. `fast_search` « Rust vs C++ » retenait une vidéo YouTube alors que le
   prompt sel_LLM l'interdit — la sélection était faite par le **repli par
   règles**, qui ne connaît pas cette consigne ;
2. le passage rendu pour cette vidéo était `Présentation Presse Droits
   d'auteur … © 2026 Google LLC`, c'est-à-dire l'habillage de la page : une
   page de suivi JavaScript n'a aucun contenu principal à extraire, et le
   texte de remplacement de Trafilatura (liens + navigation) était pris pour
   du contenu ;
3. ce passage finissait premier au reranking, donc sum_LLM recevait une vidéo
   vide au lieu des pages réelles.

Exécutable avec pytest ou ``python -m unittest`` (depuis
``libs/brained_search``).
"""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brained_search import llm2, scrape  # noqa: E402
from brained_search.providers.base import SearchHit  # noqa: E402

YOUTUBE_CHROME = (
    "Présentation Presse Droits d'auteur Nous contacter Créateurs Publicité "
    "Développeurs Résilier vos abonnements Conditions d'utilisation "
    "Confidentialité Règles et sécurité Premiers pas sur YouTube Tester de "
    "nouvelles fonctionnalités © 2026 Google LLC"
)
ARTICLE = (
    "Rust protège la mémoire sans ramasse-miettes grâce aux emprunts vérifiés "
    "à la compilation, tandis que C++ laisse au programmeur la responsabilité "
    "des durées de vie. Les benchmarks publics montrent un écart faible sur "
    "les noyaux serrés et un coût d'entrée plus élevé côté équipe."
)


def _hit(url: str, title: str = "t", snippet: str = "s", rank: int = 0) -> SearchHit:
    return SearchHit(title=title, url=url, snippet=snippet, engine="brave")


class UselessUrlTests(unittest.TestCase):
    def test_video_platforms_are_useless(self):
        for url in (
            "https://www.youtube.com/watch?v=abc",
            "https://youtu.be/abc",
            "https://player.vimeo.com/video/1",
            "https://m.twitch.tv/chan",
        ):
            self.assertTrue(llm2.is_useless_url(url), url)

    def test_interview_transcript_sites_are_useless(self):
        self.assertTrue(
            llm2.is_useless_url("https://www.interviewjet.com/questions/java")
        )

    def test_regular_pages_are_not_useless(self):
        for url in (
            "https://doc.rust-lang.org/book/",
            "https://en.wikipedia.org/wiki/Rust_(programming_language)",
            "https://blog.example.com/video-encoding-rust",
        ):
            self.assertFalse(llm2.is_useless_url(url), url)


class RuleBasedSelectionTests(unittest.TestCase):
    def test_rule_selection_rejects_videos_even_without_llm2(self):
        hits = [
            _hit("https://www.youtube.com/watch?v=abc", "Rust vs C++ memory safety"),
            _hit("https://doc.rust-lang.org/nomicon/", "Rust memory safety", "borrow"),
            _hit("https://en.cppreference.com/w/", "C++ lifetimes"),
        ]
        sel = llm2.rule_based_select(hits, "rust c++ memory safety", 2)
        urls = [item["url"] for item in sel.selected]
        self.assertNotIn("https://www.youtube.com/watch?v=abc", urls)
        self.assertIn(
            {"url": "https://www.youtube.com/watch?v=abc", "reason": "vidéo"},
            sel.rejected,
        )

    def test_llm2_selection_is_completed_by_rules_without_videos(self):
        hits = [
            _hit("https://www.youtube.com/watch?v=abc", "Rust memory safety"),
            _hit("https://doc.rust-lang.org/nomicon/", "Rust memory safety"),
            _hit("https://en.cppreference.com/w/", "C++ lifetime"),
        ]

        async def fake_llm(prompt: str) -> str:
            # sel_LLM ne remplit qu'une place sur deux : le complément passe par
            # les règles, qui ne doivent pas resservir la vidéo
            return (
                '{"selected": [{"url": "https://www.youtube.com/watch?v=abc",'
                ' "score": 9}], "rejected": []}'
            )

        sel = asyncio.run(
            llm2.select_urls(fake_llm, "rust memory safety", hits, 2)
        )
        urls = [item["url"] for item in sel.selected]
        self.assertEqual(urls[0], "https://www.youtube.com/watch?v=abc")
        self.assertEqual(len(urls), 2)
        self.assertTrue(all("youtube" not in u for u in urls[1:]))


class PageChromeTests(unittest.TestCase):
    def test_youtube_footer_is_page_chrome(self):
        self.assertTrue(llm2.looks_like_page_chrome(YOUTUBE_CHROME))

    def test_real_article_is_not_page_chrome(self):
        self.assertFalse(llm2.looks_like_page_chrome(ARTICLE))

    def test_short_clean_text_is_kept(self):
        self.assertFalse(llm2.looks_like_page_chrome("WASI est un standard."))

    def test_empty_text_is_flagged_defensively(self):
        self.assertFalse(llm2.looks_like_page_chrome(""))
        self.assertFalse(llm2.looks_like_page_chrome(None))


class ScrapeDropsChromePagesTests(unittest.IsolatedAsyncioTestCase):
    async def test_chrome_page_becomes_a_failure_not_a_passage(self):
        async def fake_extract(url, **kwargs):
            return "Rust is Killing C++ - YouTube", YOUTUBE_CHROME, None

        with mock.patch.object(scrape, "extract_page_content", fake_extract):
            passages, errors = await scrape.scrape_urls(
                ["https://www.youtube.com/watch?v=abc"],
                respect_robots=False,
                use_jina_fallback=False,
                use_cache=False,
            )
        self.assertEqual(passages, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("contenu non exploitable", errors[0]["error"])

    async def test_real_page_still_yields_passages(self):
        async def fake_extract(url, **kwargs):
            return "Rust memory", ARTICLE, None

        with mock.patch.object(scrape, "extract_page_content", fake_extract):
            passages, errors = await scrape.scrape_urls(
                ["https://doc.rust-lang.org/nomicon/"],
                respect_robots=False,
                use_jina_fallback=False,
                use_cache=False,
            )
        self.assertEqual(errors, [])
        self.assertEqual(len(passages), 1)
        self.assertIn("emprunts vérifiés", passages[0]["text"])


if __name__ == "__main__":
    unittest.main()
