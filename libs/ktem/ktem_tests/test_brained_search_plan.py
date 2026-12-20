"""Tests du plan de recherche sel_LLM dans l'onglet « Unified search ».

- lancement avec la case « Plan the search from the brief » : les requêtes, les
  langues, la fraîcheur et la catégorie viennent du plan quand les champs sont
  vides, et les champs de l'interface sont mis à jour pour les montrer ;
- une valeur saisie l'emporte toujours sur le plan (même règle que les curseurs
  face au profil), et « general » compte comme un champ vide ;
- plan indisponible : la recherche continue si les mots-clés sont saisis, sinon
  elle est refusée comme avant ;
- case décochée : sel_LLM n'est pas appelé pour planifier.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest
from brained_search import SearchRequest, SearchResult
from brained_search.planner import ResearchPlan
from ktem.pages import brained_search as page_module
from ktem.pages.brained_search import BrainedSearchPage
from ktem.sel_llm_presets import default_presets

PLAN_JSON = (
    '{"queries": [["hybrid RAG", "BM25"], ["RRF", "fusion"], ["kotaemon"]],'
    ' "lang": ["fr", "en"], "freshness": "week", "category": "news"}'
)


class FakeLLM2:
    """sel_LLM factice : rend le plan demandé et compte ses appels."""

    def __init__(self, answer: str = PLAN_JSON):
        self.answer = answer
        self.calls = 0

    def __call__(self, _prompt: str) -> str:
        self.calls += 1
        return self.answer


class FakeOrchestrator:
    """Orchestrateur factice : capture la requête au lieu de chercher."""

    def __init__(self, llm2: FakeLLM2):
        self.llm2 = llm2
        self.requests: list[SearchRequest] = []
        self.resolved: list[tuple] = []
        # budget du plan (BRAINED_PLAN_TIMEOUT_S), indépendant du curseur sel_LLM
        # et clé LangSearch de l'environnement, lue avant le lancement
        self.config = SimpleNamespace(
            plan_timeout_s=45.0,
            langsearch_api_key="",
            anysearch_api_key="",
            decodo_api_key="",
            brightdata_api_key="",
            brightdata_zone="",
            reefapi_api_key="",
        )

    def resolve_llm2(self, name=None, fallbacks=None, sel=None):
        self.resolved.append((name, fallbacks, sel))
        return self.llm2

    async def research(self, request: SearchRequest) -> SearchResult:
        self.requests.append(request)
        return SearchResult(search_id="abc123", answer="réponse", missing=["m"])


def kwargs(**overrides):
    """Arguments de ``_run`` : une recherche web valide, surchargeable."""
    values = dict(
        brief="Recherche sur le RAG hybride et la fusion RRF",
        keyword_raw="",
        auto_plan=True,
        sources=["web"],
        profile="balanced",
        collections=[],
        llm1_name="",
        llm2_name="",
        llm2_preset="little",
        llm1_fb1_provider="",
        llm1_fb1_model="",
        llm1_fb2_provider="",
        llm1_fb2_model="",
        llm2_fb1_provider="openrouter",
        llm2_fb1_model="",
        llm2_fb2_provider="openrouter",
        llm2_fb2_model="",
        max_urls=8,
        max_passages=40,
        max_tokens=60000,
        freshness="",
        lang=[],
        deadline=67.5,
        output="synthesis",
        verify=False,
        semantic=False,
        strict=False,
        robots=True,
        use_llm2=True,
        results_per_query=20,
        query_variants=2,
        rag_top_k=15,
        second_pass=False,
        max_urls_per_domain=2,
        max_passages_per_url=7,
        page_timeout=10,
        max_page_bytes=2000000,
        use_jina=False,
        jina_api_key="",
        ignore_cache=False,
        engines="",
        categories=[],
        safesearch="0",
        langsearch_enabled=True,
        langsearch_api_key="",
        langsearch_count=10,
        langsearch_freshness="",
        langsearch_text=False,
        langsearch_text_chars=5000,
        langsearch_timeout=10,
        anysearch_enabled=True,
        anysearch_api_key="",
        parallel_enabled=True,
        quota_mode="light",
        authority_mode="registry",
        authority_country="auto",
        decodo_enabled=True,
        decodo_api_key="",
        decodo_timeout=10,
        # Keenable occupe le même créneau à quota (§4.39) : désactivé ici pour
        # que ces tests ne dépendent pas de son appel
        keenable_enabled=False,
        keenable_api_key="",
        keenable_timeout=10,
        brightdata_enabled=True,
        brightdata_api_key="",
        brightdata_zone="",
        brightdata_timeout=8,
        reefapi_enabled=False,
        reefapi_api_key="",
        reefapi_engine="bing",
        reefapi_timeout=8,
        llm1_timeout=60,
        llm2_timeout=15,
        use_reranker=False,
        reranker_name="",
        user_id="default",
        progress=lambda *args, **kw: None,
    )
    values.update(overrides)
    return values


@pytest.fixture
def page():
    """``_run`` sans interface : seul ``_app.user_id`` est lu."""
    return SimpleNamespace(
        _app=SimpleNamespace(user_id="default"),
        _exports=lambda result: (None, None),
        # presets de sel_LLM : lus depuis ``saves/sel_LLM/presets.json`` par la
        # page réelle, figés ici pour que les tests ne dépendent pas du fichier
        sel_llm_presets=default_presets(),
        _sources_markdown=BrainedSearchPage._sources_markdown,
        _details_markdown=BrainedSearchPage._details_markdown,
        _apply_plan_to=BrainedSearchPage._apply_plan_to,
        _plan_outputs=BrainedSearchPage._plan_outputs,
    )


def run(page, orchestrator, **overrides):
    with mock.patch(
        "ktem.brained_search_bridge.get_orchestrator", return_value=orchestrator
    ):
        return asyncio.run(BrainedSearchPage._run(page, **kwargs(**overrides)))


# sorties : status, answer, claims, sources, passages, rejected, contradictions,
# missing, details, errors, trace, export_md, export_json, keyword_sets, lang,
# freshness, categories
KEYWORDS_OUT, LANG_OUT, FRESHNESS_OUT, CATEGORIES_OUT = 13, 14, 15, 16


def test_plan_fills_empty_fields(page):
    llm2 = FakeLLM2()
    orchestrator = FakeOrchestrator(llm2)
    outputs = run(page, orchestrator)

    assert llm2.calls == 1
    request = orchestrator.requests[0]
    assert request.keyword_sets == [
        ["hybrid RAG", "BM25"],
        ["RRF", "fusion"],
        ["kotaemon"],
    ]
    assert request.options.lang == ["fr", "en"]
    assert request.options.freshness == "week"
    assert request.options.categories == ["news"]
    # les champs affichés montrent ce qui a réellement été cherché
    assert outputs[KEYWORDS_OUT]["value"] == "hybrid RAG, BM25\nRRF, fusion\nkotaemon"
    assert outputs[LANG_OUT]["value"] == ["fr", "en"]
    assert outputs[FRESHNESS_OUT]["value"] == "week"
    assert outputs[CATEGORIES_OUT]["value"] == ["news"]
    assert "Plan (sel_LLM)" in outputs[0]


def test_the_last_output_carries_the_search_id_for_feedback(page):
    """L'avis 👍/👎 se rattache à la recherche sans que l'utilisateur la copie."""
    outputs = run(page, FakeOrchestrator(FakeLLM2()))

    assert outputs[-1] == "abc123"


def test_explicit_values_win(page):
    orchestrator = FakeOrchestrator(FakeLLM2())
    outputs = run(
        page,
        orchestrator,
        keyword_raw="mes mots, clés\nautre requête",
        lang=["de"],
        freshness="day",
        categories=["science"],
    )

    request = orchestrator.requests[0]
    assert request.keyword_sets == [["mes mots", "clés"], ["autre requête"]]
    assert request.options.lang == ["de"]
    assert request.options.freshness == "day"
    assert request.options.categories == ["science"]
    # aucun champ n'est réécrit
    assert outputs[KEYWORDS_OUT] == {"__type__": "update"}
    assert outputs[CATEGORIES_OUT] == {"__type__": "update"}


def test_general_category_is_a_blank(page):
    orchestrator = FakeOrchestrator(FakeLLM2())
    run(page, orchestrator, categories=["general"])
    assert orchestrator.requests[0].options.categories == ["news"]


def test_typed_keywords_survive_a_failed_plan(page):
    orchestrator = FakeOrchestrator(FakeLLM2(answer="bavardage sans JSON"))
    outputs = run(page, orchestrator, keyword_raw="un, deux")

    assert orchestrator.requests[0].keyword_sets == [["un", "deux"]]
    assert outputs[KEYWORDS_OUT] == {"__type__": "update"}


def test_failed_plan_without_keywords_is_refused(page):
    orchestrator = FakeOrchestrator(FakeLLM2(answer=""))
    outputs = run(page, orchestrator)

    assert orchestrator.requests == []
    assert outputs[0].startswith("❌ No keyword set entered")


def test_plan_case_off_does_not_call_llm2(page):
    llm2 = FakeLLM2()
    orchestrator = FakeOrchestrator(llm2)
    outputs = run(page, orchestrator, auto_plan=False, keyword_raw="un, deux")

    assert llm2.calls == 0
    assert orchestrator.requests[0].keyword_sets == [["un", "deux"]]
    assert outputs[KEYWORDS_OUT] == {"__type__": "update"}


def test_query_variants_only_for_deep_brained_search(page):
    """Les variantes de requêtes n'existent que pour ``deep_brained_search`` :
    le curseur est verrouillé ailleurs, mais un réglage chargé depuis un
    fichier pourrait quand même porter une valeur — elle n'est pas lue, 0
    part à l'orchestrateur."""
    for profile in ("fast_search", "brained_search"):
        orchestrator = FakeOrchestrator(FakeLLM2())
        run(page, orchestrator, profile=profile, query_variants=3)
        assert orchestrator.requests[0].options.query_variants == 0, profile

    orchestrator = FakeOrchestrator(FakeLLM2())
    run(page, orchestrator, profile="deep_brained_search", query_variants=3)
    assert orchestrator.requests[0].options.query_variants == 3


def test_plan_uses_its_own_budget(page):
    """Le plan est borné par BRAINED_PLAN_TIMEOUT_S, pas par les 15 s de sel_LLM."""
    seen: list[float] = []

    async def fake_plan(llm2, brief, *, timeout_s=0.0):
        seen.append(timeout_s)
        return ResearchPlan(keyword_sets=[["un"]]), ""

    orchestrator = FakeOrchestrator(FakeLLM2())
    with mock.patch("ktem.pages.brained_search.plan_research", fake_plan):
        run(page, orchestrator, llm2_timeout=15)

    assert seen == [45.0]
    assert orchestrator.requests[0].keyword_sets == [["un"]]


def preview(page, orchestrator, **overrides):
    values = dict(
        brief="Recherche sur le RAG hybride et la fusion RRF",
        llm2_name="",
        llm2_preset="little",
        llm2_fb1_provider="openrouter",
        llm2_fb1_model="",
        llm2_fb2_provider="openrouter",
        llm2_fb2_model="",
        user_id="default",
        progress=lambda *args, **kw: None,
    )
    values.update(overrides)
    with mock.patch(
        "ktem.brained_search_bridge.get_orchestrator", return_value=orchestrator
    ):
        return asyncio.run(BrainedSearchPage._plan_preview(page, **values))


def test_preview_writes_the_plan_without_searching(page):
    orchestrator = FakeOrchestrator(FakeLLM2())
    keywords, lang, freshness, categories, status = preview(page, orchestrator)

    assert orchestrator.requests == []  # aucune recherche lancée
    assert keywords["value"] == "hybrid RAG, BM25\nRRF, fusion\nkotaemon"
    assert lang["value"] == ["fr", "en"]
    assert freshness["value"] == "week"
    assert categories["value"] == ["news"]
    assert "Plan (sel_LLM)" in status


def test_preview_needs_a_brief(page):
    orchestrator = FakeOrchestrator(FakeLLM2())
    outputs = preview(page, orchestrator, brief="court")

    assert orchestrator.resolved == []
    assert outputs == ({"__type__": "update"},) * 4 + ("",)


def test_preset_reaches_the_request_and_the_model_settings(page):
    """Le preset de sel_LLM porte la taille, le prompt, le raisonnement, les tokens."""
    orchestrator = FakeOrchestrator(FakeLLM2())
    run(page, orchestrator, llm2_preset="medium-reasoning")

    options = orchestrator.requests[0].options
    assert options.llm2_size == "medium"
    assert options.llm2_reasoning == "high"
    assert options.llm2_max_input_tokens == 32_000
    assert options.llm2_max_output_tokens == 4_000
    assert "JSON object only" in options.llm2_system_prompt
    # le modèle résolu pour le plan et la présélection reçoit les mêmes réglages
    sel = orchestrator.resolved[-1][2]
    assert sel.generation_kwargs() == {"reasoning_effort": "high", "max_tokens": 4_000}


def test_the_preset_temperature_reaches_the_request(page):
    """Le preset ``lfm-3-1.7b`` demande 0 : la requête le porte tel quel.

    ``0.0`` est une valeur, pas « non renseigné » : la présélection ne l'envoie
    que si le preset la demande (``None`` sinon).
    """
    orchestrator = FakeOrchestrator(FakeLLM2())
    run(page, orchestrator, llm2_preset="lfm-3-1.7b")

    assert orchestrator.requests[0].options.llm2_temperature == 0.0


def test_unknown_preset_falls_back_to_the_first_one(page):
    """Un nom de preset inconnu (fichier édité entre-temps) ne casse rien."""
    orchestrator = FakeOrchestrator(FakeLLM2())
    run(page, orchestrator, llm2_preset="disparu")

    options = orchestrator.requests[0].options
    assert options.llm2_size == "little"
    assert options.llm2_reasoning is None
    assert options.llm2_max_output_tokens == 0
    assert orchestrator.resolved[-1][2].generation_kwargs() == {}


def test_langsearch_options_reach_the_request(page):
    """Les réglages LangSearch de l'onglet arrivent dans la requête."""
    orchestrator = FakeOrchestrator(FakeLLM2())
    run(
        page,
        orchestrator,
        keyword_raw="rag hybride",
        auto_plan=False,
        langsearch_enabled=True,
        langsearch_api_key="  ls-key  ",
        langsearch_count=25,
        langsearch_freshness="oneWeek",
        langsearch_text=True,
        langsearch_text_chars=2500,
        langsearch_timeout=8,
        anysearch_enabled=True,
        anysearch_api_key="",
    )

    options = orchestrator.requests[0].options
    assert options.langsearch_enabled is True
    assert options.langsearch_api_key == "ls-key"
    assert options.langsearch_count == 25
    assert options.langsearch_freshness == "oneWeek"
    assert options.langsearch_text_max_chars == 2500
    assert options.langsearch_timeout_s == 8


def test_langsearch_text_mode_off_asks_for_snippets(page):
    """Curseur de texte ignoré tant que la case « texte complet » est décochée."""
    orchestrator = FakeOrchestrator(FakeLLM2())
    run(
        page,
        orchestrator,
        keyword_raw="rag",
        auto_plan=False,
        langsearch_text=False,
        langsearch_text_chars=9000,
    )

    assert orchestrator.requests[0].options.langsearch_text_max_chars == 0


def test_parallel_switch_reaches_the_request(page):
    """L'interrupteur « Parallel » arrive dans la requête (4.md §4.43)."""
    for enabled in (True, False):
        orchestrator = FakeOrchestrator(FakeLLM2())
        run(
            page,
            orchestrator,
            keyword_raw="rag hybride",
            auto_plan=False,
            parallel_enabled=enabled,
        )

        assert orchestrator.requests[0].options.parallel_enabled is enabled


def test_authority_settings_reach_the_request(page):
    """Les deux réglages du registre d'autorité arrivent dans la requête."""
    orchestrator = FakeOrchestrator(FakeLLM2())
    run(
        page,
        orchestrator,
        keyword_raw="rag hybride",
        auto_plan=False,
        authority_mode="weighted",
        authority_country="be",
    )

    options = orchestrator.requests[0].options
    assert options.authority_mode == "weighted"
    assert options.authority_country == "be"


def test_empty_engines_and_categories_defer_to_the_service(page):
    """Champs vides (le défaut de la page) : ni liste d'engins ni catégorie ne
    sont imposées à l'orchestrateur, le service et le routage décident."""
    orchestrator = FakeOrchestrator(FakeLLM2())
    run(page, orchestrator, auto_plan=False, keyword_raw="rag hybride")

    options = orchestrator.requests[0].options
    assert options.engines is None
    assert options.categories == []


def test_the_synthesis_output_label_excludes_fast_search():
    """L'option de synthèse dit qu'elle ne vaut pas pour ``fast_search``."""
    label = {value: label for label, value in page_module.OUTPUT_CHOICES}["synthesis"]

    assert label == "Synthesis citing sources (not for fast_search)"
