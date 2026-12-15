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
from unittest import mock

import pytest

from brained_search import config as bs_config
from brained_search import llm2 as bs_llm2
from brained_search import orchestrator as bs_orch
from brained_search.cascade import LLMCascade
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


@pytest.fixture(autouse=True)
def _empty_selection_cache():
    """Chaque test part d'un cache de présélection vide.

    Le cache est propre au processus et se clé sur les seules URL candidates :
    sans ce nettoyage, un test lisait la sélection d'un autre (mêmes deux URL)
    et ne voyait donc aucun appel au modèle.
    """
    bs_llm2._SELECTION_CACHE = None
    yield
    bs_llm2._SELECTION_CACHE = None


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
        # un seul numéro : les règles complètent le quota
        return "1"

    result = _run_raw(_orchestrator(llm2), _request(use_llm2=True, max_urls=2))

    assert result.trace.selection["route"] == "llm+rules"
    assert result.trace.selection["used_fallback"] is True
    # la mesure du modèle accompagne la route : un numéro rendu sur le quota
    assert result.trace.selection["model_count"] == 1
    assert result.trace.selection["fallback_reason"] == "partial"
    assert result.trace.selection["cached"] is False


def test_the_trace_says_llm_when_the_model_filled_the_quota():
    def llm2(_prompt):
        # deux numéros pour un quota de deux : le modèle a tout classé
        return "2 1"

    with mock.patch.dict(bs_config.PROFILES["balanced"], {"reserve_urls": 0}):
        result = _run_raw(_orchestrator(llm2), _request(use_llm2=True, max_urls=2))

    assert result.trace.selection["route"] == "llm"
    assert result.trace.selection["used_fallback"] is False
    assert result.trace.selection["model_count"] == 2
    assert result.trace.selection["fallback_reason"] is None
    # les deux URL du modèle sont les deux des règles : recouvrement complet
    assert result.trace.selection["overlap_with_rules"] == 1.0


def test_the_journal_keeps_what_the_model_rendered_and_why_it_was_not_used():
    """Le journal garde les compteurs de la sélection, jamais son contenu."""

    def llm2(_prompt):
        return "2 1"

    with mock.patch.dict(bs_config.PROFILES["balanced"], {"reserve_urls": 0}):
        result = _run_raw(_orchestrator(llm2), _request(use_llm2=True, max_urls=2))

    record = build_record(result)["selection"]
    assert record["model_count"] == 2
    assert record["cached"] is False
    assert record["fallback_reason"] == ""
    assert record["overlap_with_rules"] == result.trace.selection["overlap_with_rules"]
    assert record["overlap_with_rules"] == 1.0


def test_the_journal_names_the_reason_of_a_fallback():
    """Un repli dit *pourquoi* : délai, 429, réponse vide, réponse partielle."""

    async def llm2(_prompt):
        raise asyncio.TimeoutError()

    result = _run_raw(_orchestrator(llm2), _request(use_llm2=True, max_urls=2))

    assert result.trace.selection["fallback_reason"] == "timeout"
    assert result.trace.selection["model_count"] == 0
    assert result.trace.selection["overlap_with_rules"] is None
    assert result.trace.selection["cached"] is False

    record = build_record(result)["selection"]
    assert record["fallback_reason"] == "timeout"
    assert record["model_count"] == 0
    assert record["overlap_with_rules"] is None
    assert record["route"] == "llm+rules"


# --- température du preset : l'appel de présélection, et lui seul -----------


def _recording_cascade(seen: list[dict], reply: str = "1 2"):
    """Cascade factice : enregistre les réglages reçus par chaque tentative."""

    def step(_prompt, **params):
        seen.append(dict(params))
        return reply

    return LLMCascade([("factice", step)], generation={"reasoning_effort": "high"})


def _temperature_orchestrator(llm2, temperature) -> bs_orch.UnifiedSearchOrchestrator:
    config = bs_config.BrainedSearchConfig(
        search_provider=_Provider(),
        llm1=None,
        llm2=llm2,
        rag_backend=None,
        langsearch_enabled=False,
        anysearch_enabled=False,
        llm2_temperature=temperature,
    )
    return bs_orch.UnifiedSearchOrchestrator(config)


def test_the_preset_temperature_reaches_the_selection_call_only():
    """Le preset pose la température : elle part avec la présélection, pas ailleurs.

    ``select_urls`` la passe en override de **son** appel ; le plan de recherche
    et les variantes de requêtes reçoivent les réglages de génération de la
    cascade, qui ne la portent pas (``LLMCascade.selection_temperature``).
    """
    seen: list[dict] = []
    llm2 = _recording_cascade(seen)
    orchestrator = _temperature_orchestrator(llm2, temperature=0.0)

    _run_raw(orchestrator, _request(use_llm2=True, max_urls=2))

    selection = [params for params in seen if "system" in params]
    assert len(selection) == 1, seen
    assert selection[0]["temperature"] == 0.0

    # le même modèle appelé pour autre chose (plan de recherche, variantes) ne
    # reçoit pas la température de la présélection
    assert "temperature" not in llm2.generation
    assert llm2.selection_temperature is None
    asyncio.run(llm2("prompt"))
    assert "temperature" not in seen[-1]


def test_a_request_temperature_wins_over_the_configuration():
    """Le preset de l'onglet voyage dans la requête, comme les autres llm2_*."""
    orchestrator = _temperature_orchestrator(None, temperature=0.7)

    def merged(**option):
        return orchestrator.sel_llm_settings(_request(**option)).temperature

    assert merged() == 0.7
    # ``0.0`` est une valeur, pas un « non renseigné »
    assert merged(llm2_temperature=0.0) == 0.0
    assert merged(llm2_temperature=None) == 0.7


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
        # la description part à chaque tools/list : elle reste bornée (3700 :
        # sources ajoutées depuis la borne de 3 350 — AnySearch, GitHub code,
        # HAL, DBLP, HN Algolia, finance)
        assert len(description) < 3700, name
