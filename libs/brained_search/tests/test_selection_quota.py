"""Quota par domaine assoupli, rejets regroupés, route de sélection, `verified`.

Ce que ces tests protègent (relecture d'une recherche ``it`` qui rendait deux
URL sur dix-neuf) :

- le quota par domaine se compte **par document** sur les hôtes qui hébergent
  des documents distincts (``github.com/<propriétaire>``, ``arxiv.org``) ;
- les rejets sont **regroupés par raison** — c'est ce qui dit *pourquoi* une
  recherche a retenu deux pages ;
- ``Trace.selection`` nomme la route (``llm``, ``llm+rules``, ``rules``) et le
  délai réellement accordé à sel_LLM, et le journal les garde ;
- ``Passage.verified`` vaut ``None`` quand rien n'a été vérifié (voie brute) :
  ``false`` affirmait un rejet qui n'avait pas eu lieu ;
- DBLP, derrière le contrôle anti-robot Anubis, n'est plus interrogé par
  défaut et ne figure plus dans la ligne de trace qui le citait.
"""

from __future__ import annotations

import asyncio
import json
from unittest import mock

from brained_search import config as bs_config
from brained_search import orchestrator as bs_orch
from brained_search.categories import (
    API_ENGINES,
    CATEGORIES_DOC_PLACEHOLDER,
    DOC_CATEGORIES,
    categories_doc,
)
from brained_search.llm2 import DOCUMENT_HOSTS, quota_group, rule_based_select
from brained_search.models import (
    Passage,
    SearchOptions,
    SearchRequest,
    rejection_reasons,
)
from brained_search.providers.base import SearchHit, SearchProvider
from brained_search.trace_journal import build_record


def _hit(url: str, title: str = "t", snippet: str = "s") -> SearchHit:
    return SearchHit(title=title, url=url, snippet=snippet, engine="searxng")


# --- quota par domaine -------------------------------------------------------


def test_the_quota_group_is_the_domain_for_editorial_sites():
    """Un site, un blog, une documentation : le plafond par domaine s'applique."""
    assert quota_group("https://blog.example.com/a") == "blog.example.com"
    assert quota_group("https://blog.example.com/b") == "blog.example.com"
    assert "blog.example.com" not in DOCUMENT_HOSTS


def test_github_counts_per_owner_not_per_domain():
    """``github.com`` héberge un dépôt par propriétaire : le quota suit l'owner."""
    assert quota_group("https://github.com/mistralai/mistral-src") == (
        "github.com/mistralai"
    )
    assert quota_group("https://github.com/mistralai/docs") == "github.com/mistralai"
    assert quota_group("https://github.com/other/repo") == "github.com/other"
    # la page d'accueil d'un propriétaire reste son document
    assert quota_group("https://github.com/mistralai") == "github.com/mistralai"
    # un domaine vide ne casse pas la clé
    assert quota_group("https://github.com/") == "github.com"


def test_arxiv_counts_per_article():
    """Chaque article d'arXiv est un document, même sur le même domaine."""
    first = quota_group("https://arxiv.org/abs/2501.01234")
    second = quota_group("https://arxiv.org/abs/2501.05678")
    assert first != second
    # deux formes de la même notice restent deux URL distinctes : la dédup
    # s'en occupe, pas le quota
    assert quota_group("https://arxiv.org/pdf/2501.01234v2") != first


def test_six_github_repositories_are_no_longer_cut_to_two():
    """Le cas mesuré : 19 résultats, 2 URL retenues, toutes ``github.com``."""
    hits = [
        _hit(f"https://github.com/owner{index}/repo", f"repo {index}")
        for index in range(6)
    ]
    selection = rule_based_select(hits, "rag hybride", 4, max_per_domain=2)
    assert len(selection.selected) == 4


def test_an_editorial_domain_keeps_its_cap_of_two():
    """Assouplir ne veut pas dire laisser un site monopolisé la lecture."""
    hits = [
        _hit(f"https://stackoverflow.com/questions/{index}", f"question {index}")
        for index in range(4)
    ]
    selection = rule_based_select(hits, "rag hybride", 4, max_per_domain=2)
    assert len(selection.selected) == 2
    assert rejection_reasons(selection.rejected) == {"quota domaine atteint": 2}


# --- rejets regroupés -------------------------------------------------------


def test_rejections_are_grouped_by_reason_most_frequent_first():
    rejected = [
        {"url": "https://a.example/1", "reason": "quota domaine atteint"},
        {"url": "https://a.example/2", "reason": "quota domaine atteint"},
        {"url": "https://youtube.com/watch?v=1", "reason": "vidéo"},
        {"url": "https://b.example/3", "reason": "  quota   domaine atteint "},
        {"url": "https://c.example/4", "reason": ""},
    ]
    assert rejection_reasons(rejected) == {
        "quota domaine atteint": 3,
        "vidéo": 1,
        "sans raison": 1,
    }
    assert rejection_reasons([]) == {}


# --- route de sélection, délai effectif, journal -----------------------------


class _Provider(SearchProvider):
    """Deux URL : la présélection a de quoi choisir, sans réseau."""

    name = "searxng"

    async def search(self, *_args, **_kwargs):
        return [
            _hit("https://web.example/one", "un"),
            _hit("https://web.example/two", "deux"),
        ]


def _request(**options) -> SearchRequest:
    return SearchRequest(
        brief="Brief de test suffisamment long pour la validation.",
        keyword_sets=[["decoherence"]],
        sources=["web"],
        profile="balanced",
        options=SearchOptions(
            use_cache=False,
            use_jina_fallback=False,
            deadline_s=20,
            **options,
        ),
    )


def _orchestrator(llm2=None) -> bs_orch.UnifiedSearchOrchestrator:
    config = bs_config.BrainedSearchConfig(
        search_provider=_Provider(),
        llm1=None,
        llm2=llm2,
        rag_backend=None,
        langsearch_enabled=False,
        anysearch_enabled=False,
    )
    return bs_orch.UnifiedSearchOrchestrator(config)


async def _fake_scrape(urls, **_kwargs):
    """Une page par URL retenue : la recherche rend donc de vrais passages."""
    return (
        [
            {"text": f"passage {url}", "url": url, "title": url, "date": None}
            for url in urls
        ],
        [],
    )


def _run_raw(orchestrator, request):
    """Recherche brute, hors réseau : seul le pipeline de sélection nous intéresse."""
    with (
        mock.patch.object(orchestrator, "langsearch_provider", return_value=None),
        mock.patch.object(orchestrator, "anysearch_provider", return_value=None),
        mock.patch.object(orchestrator, "api_providers", return_value={}),
        mock.patch.object(orchestrator, "paid_allowed", return_value=False),
        mock.patch.object(bs_orch, "scrape_urls", _fake_scrape),
    ):
        return asyncio.run(orchestrator.research_raw(request))


def test_the_trace_names_the_rules_route_when_no_model_is_asked():
    result = _run_raw(_orchestrator(None), _request(use_llm2=False))

    assert result.trace.selection["route"] == "rules"
    assert result.trace.selection["used_fallback"] is True
    # le délai effectif est écrit même quand aucun modèle n'est appelé : c'est
    # le budget qui aurait été accordé
    assert result.trace.selection["timeout_s"] > 0


def test_the_trace_says_the_model_answered_and_the_rules_completed_it():
    """``llm+rules`` : le modèle a répondu **à moitié**, ce n'est pas un repli."""

    def llm2(_prompt):
        # une seule URL retenue par le modèle : les règles complètent le quota
        return json.dumps(
            {
                "selected": [{"url": "https://web.example/one", "score": 8}],
                "rejected": [],
            }
        )

    result = _run_raw(_orchestrator(llm2), _request(use_llm2=True, max_urls=2))

    assert result.trace.selection["route"] == "llm+rules"
    assert result.trace.selection["used_fallback"] is True


def test_the_trace_says_llm_when_the_model_filled_the_quota():
    def llm2(_prompt):
        return json.dumps(
            {
                "selected": [
                    {"url": "https://web.example/one", "score": 8},
                    {"url": "https://web.example/two", "score": 7},
                ],
                "rejected": [],
            }
        )

    result = _run_raw(_orchestrator(llm2), _request(use_llm2=True, max_urls=2))

    assert result.trace.selection["route"] == "llm"
    assert result.trace.selection["used_fallback"] is False


def test_the_journal_keeps_the_route_the_delay_and_the_rejection_histogram():
    """Le journal ne gardait que des longueurs : il garde maintenant le pourquoi."""
    result = _run_raw(_orchestrator(None), _request(use_llm2=False))
    result.trace.urls_rejected = [
        {"url": "https://a.example/1", "reason": "quota domaine atteint"},
        {"url": "https://a.example/2", "reason": "quota domaine atteint"},
    ]

    record = build_record(result)

    assert record["selection"]["route"] == "rules"
    assert record["selection"]["timeout_s"] == result.trace.selection["timeout_s"]
    assert record["rejected_reasons"] == {"quota domaine atteint": 2}
    assert record["counts"]["urls_rejected"] == 2


# --- verified : null quand rien n'a été vérifié -----------------------------


def test_a_passage_is_not_marked_unverified_when_nothing_was_checked():
    """La voie brute ne vérifie rien : ``false`` y affirmait un rejet."""
    result = _run_raw(_orchestrator(None), _request(use_llm2=False))

    unused = Passage(id="w1", kind="web", text="texte", source="https://a.example")
    assert unused.verified is None
    assert result.passages, "la recherche brute doit rendre des passages"
    assert all(passage.verified is None for passage in result.passages)


# --- DBLP : désactivé par défaut, et absent de la ligne de trace -------------


def test_dblp_is_disabled_by_default():
    config = bs_config.BrainedSearchConfig()
    assert config.dblp_enabled is False
    orchestrator = bs_orch.UnifiedSearchOrchestrator(config)
    assert orchestrator.dblp_provider(SearchOptions()) is None
    assert "dblp" not in orchestrator.api_providers(SearchOptions())


def test_the_trace_line_does_not_name_a_disabled_api():
    """``dispatch`` cite DBLP (il est dans la liste de ``it``), la trace non.

    La ligne de trace décrit les appels **possibles** ; une API coupée ne doit
    pas y figurer, sinon elle annonce un fournisseur qui n'a pas répondu. C'est
    ce que fait l'orchestrateur en passant ``skip`` (les API qu'il n'a pas
    construites), et c'est ce qui manquait pour DBLP : désactivé, il restait
    annoncé comme interrogé.
    """
    orchestrator = bs_orch.UnifiedSearchOrchestrator(bs_config.BrainedSearchConfig())
    registry = orchestrator.category_sources
    group = bs_orch.WebQuery(keywords=["rag"], category="it", language="en")
    disabled = tuple(
        name
        for name in API_ENGINES
        if name not in orchestrator.api_providers(SearchOptions())
    )

    assert "dblp" in registry.trace(group, 0), "dispatch cite DBLP par défaut"
    line = registry.trace(group, 0, skip=disabled)
    assert "dblp" not in line


# --- docstrings d'outils MCP générées ---------------------------------------


def test_the_category_docstring_follows_the_source_lists():
    """La liste des catégories est dérivée, elle ne peut plus diverger."""
    text = categories_doc()
    assert "{category_sources}" not in text
    # DBLP est dans les sources de ``it`` : la docstring doit le dire
    assert "        - it: GitHub, GitHub code, Stack Overflow, DBLP, Wikipedia" in text
    assert "        - legal: OpenAlex, Crossref, HAL, Google Scholar, Wikipedia" in text
    # une ligne par catégorie détaillée, et rien d'autre
    assert len(text.splitlines()) == len(DOC_CATEGORIES)


def test_the_mcp_descriptions_carry_the_generated_list():
    from brained_search.mcp_server import create_server

    server = create_server(
        bs_orch.UnifiedSearchOrchestrator(bs_config.BrainedSearchConfig())
    )
    tools = {tool.name: tool for tool in asyncio.run(server.list_tools())}

    for name in ("brained_search", "fast_search", "deep_brained_search"):
        description = tools[name].description or ""
        assert CATEGORIES_DOC_PLACEHOLDER not in description
        assert "DBLP" in description, name
        assert "call `settings`" in description or "`settings`" in description, name
        # la description part à chaque tools/list : elle reste bornée
        assert len(description) < 3350, name
