"""Tests des menus sum_LLM/sel_LLM de l'onglet Recherche unifiée.

- sum_LLM propose tout le pool ktem, avec l'étiquette de fournisseur de
  ``flowsettings.KH_LLM1_CHOICES`` quand elle existe et le modèle OpenRouter
  par défaut présélectionné ;
- sel_LLM propose le pool ktem avec ``liquid/lfm-3-1.7b:free`` présélectionné ;
- aucun des deux n'a de pseudo-choix « défaut » : le modèle par défaut est
  affiché sous son nom ;
- les replis OpenRouter de sum_LLM et sel_LLM sont essayés en cascade.
"""

import asyncio
from types import SimpleNamespace

from ktem import brained_search_bridge as bridge
from ktem.pages import brained_search as page
from theflow.settings import settings as flowsettings

import kotaemon.llms

# nom du modèle OpenRouter par défaut, lu dans les réglages : un nom recopié ici
# vieillit (baidu/ernie-5.5-flash-preview:free a quitté le catalogue OpenRouter
# le 2026-12-11, particle-ai/particle-1:free est passé payant)
OPENROUTER = flowsettings.KH_LLM1_DEFAULT
PARTICLE = "particle-ai/particle-1:free"
LIQUID = "liquid/lfm-3-1.7b:free"


class FakeLLMs:
    """Pool LLM factice : noms disponibles et modèle par défaut."""

    def __init__(self, names, default=""):
        self._names = list(names)
        self._default = default

    def info(self):
        return {name: {"name": name} for name in self._names}

    def get_default_name(self):
        return self._default


def _curated(*items, default=""):
    return SimpleNamespace(KH_LLM1_CHOICES=list(items), KH_LLM1_DEFAULT=default)


def test_llm1_choices_are_the_pool_with_the_curated_labels(monkeypatch):
    monkeypatch.setattr(
        page,
        "flowsettings",
        _curated(
            ("particle-ai/particle-1:free (OpenRouter)", PARTICLE),
            ("glm-5.3-flash (LLM Gateway)", "glm-5.3-flash"),
            ("gpt-luna (OpenAI)", "gpt-luna"),
            default=PARTICLE,
        ),
    )
    monkeypatch.setattr(
        page,
        "llms",
        FakeLLMs(
            [PARTICLE, "glm-5.3-flash", "deepseek-v4.1-flash"], default=OPENROUTER
        ),
    )

    choices = page._llm1_choices()

    # tout le pool, trié par nom : étiquette curatée quand elle existe, sinon le
    # nom du modèle — un modèle absent de KH_LLM1_CHOICES reste proposé
    assert choices == [
        ("deepseek-v4.1-flash", "deepseek-v4.1-flash"),
        ("glm-5.3-flash (LLM Gateway)", "glm-5.3-flash"),
        ("particle-ai/particle-1:free (OpenRouter)", PARTICLE),
    ]
    # aucun choix « par défaut » : la valeur initiale est le nom du modèle
    assert page._llm1_value(choices) == PARTICLE


def test_a_bridged_model_appears_in_both_search_menus(monkeypatch):
    """Un modèle ajouté par le pont des fournisseurs est dans sum_LLM et sel_LLM.

    Le pont (``ktem.llms.provider_bridge``) marque ses entrées
    ``provider_settings`` et les ajoute au pool : les deux menus listent le pool
    entier, sans filtre d'origine.
    """

    class BridgedPool:
        def info(self):
            return {
                "nvidia/nemotron-3.5-super-vl:free": {
                    "name": "nvidia/nemotron-3.5-super-vl:free",
                    "provider_settings": False,
                },
                "prime-intellect/intellect-4:free": {
                    "name": "prime-intellect/intellect-4:free",
                    "provider_settings": True,
                },
            }

    monkeypatch.setattr(page, "flowsettings", _curated())
    monkeypatch.setattr(page, "llms", BridgedPool())

    labelled = ("prime-intellect/intellect-4:free", "prime-intellect/intellect-4:free")
    assert labelled in page._llm1_choices()
    assert labelled in page._llm2_choices()


def test_llm1_choices_show_a_model_added_in_provider_settings(monkeypatch):
    """Un modèle ajouté dans les réglages des fournisseurs entre dans le menu."""
    monkeypatch.setattr(
        page,
        "flowsettings",
        _curated(
            ("particle-ai/particle-1:free (OpenRouter)", PARTICLE), default=PARTICLE
        ),
    )
    monkeypatch.setattr(
        page,
        "llms",
        FakeLLMs(["mistral-large-latest", PARTICLE], default=PARTICLE),
    )

    choices = page._llm1_choices()

    # il n'est pas dans la liste curatée : il apparaît sous son nom, trié avant
    assert choices == [
        ("mistral-large-latest", "mistral-large-latest"),
        ("particle-ai/particle-1:free (OpenRouter)", PARTICLE),
    ]
    assert page._llm1_value(choices) == PARTICLE


def test_llm1_choices_are_the_pool_without_pseudo_default(monkeypatch):
    monkeypatch.setattr(page, "flowsettings", _curated())
    monkeypatch.setattr(
        page, "llms", FakeLLMs(["zz-autre-modele"], default="zz-autre-modele")
    )

    choices = page._llm1_choices()

    # pool complet, toujours sans pseudo-choix « défaut »
    assert choices == [("zz-autre-modele", "zz-autre-modele")]
    assert page._llm1_value(choices) == "zz-autre-modele"


def test_llm1_value_falls_back_to_first_choice(monkeypatch):
    monkeypatch.setattr(
        page, "flowsettings", _curated(("a-modele (Ollama)", "a-modele"))
    )
    monkeypatch.setattr(page, "llms", FakeLLMs(["a-modele"], default="absent-du-menu"))

    choices = page._llm1_choices()

    assert page._llm1_value(choices) == "a-modele"


def test_llm1_choices_config_covers_every_provider():
    """Un modèle par fournisseur, sous son nom précis (sans préfixe)."""
    # le module est importé directement : l'objet ``theflow.settings`` ne
    # expose que les réglages en majuscules, pas la fonction ``_p``
    import flowsettings as fs

    curated = flowsettings.KH_LLM1_CHOICES
    names = [name for _label, name in curated]

    expected = [
        fs._p("or", flowsettings._OPENROUTER_LLM1_MODEL),
        fs._p("oai", flowsettings._OPENAI_CHAT_MODEL),
        fs._p("ant", flowsettings._ANTHROPIC_HAIKU_MODEL),
        fs._p("lgw", flowsettings._LLMGATEWAY_GLM_MODEL),
        fs._p("oc", flowsettings._OLLAMA_CLOUD_GLM_MODEL),
    ]
    if flowsettings.GOOGLE_API_KEY:
        # Gemini n'entre dans le menu qu'avec sa clé, et en dernier : le quota
        # gratuit d'AI Studio (20 requêtes par jour et par modèle) interdit d'en
        # faire sum_LLM par défaut
        expected.append(fs._p("gem", flowsettings._GOOGLE_CHAT_MODEL))

    assert names == expected
    assert all(label.endswith(")") for label, _ in curated)


def test_llm1_openrouter_chain_is_default_then_two_fallbacks():
    chain = flowsettings.KH_LLM1_OPENROUTER_CHAIN

    assert chain == [
        flowsettings._OPENROUTER_LLM1_MODEL,
        flowsettings._OPENROUTER_LLM1_FALLBACK1_MODEL,
        flowsettings._OPENROUTER_LLM1_FALLBACK2_MODEL,
    ]
    # le pont ktem utilise exactement cette chaîne, quel que soit le défaut
    assert bridge.FALLBACK_MODELS["llm1"] == chain
    # le modèle par défaut du menu est bien celui de la chaîne, nom nu
    assert flowsettings.KH_LLM1_DEFAULT == chain[0]


def test_llm2_choices_are_the_pool_without_pseudo_default(monkeypatch):
    monkeypatch.setattr(page, "llms", FakeLLMs([OPENROUTER, LIQUID], default=OPENROUTER))

    # le pool est trié par nom : le test compare donc des ensembles ordonnés
    # (les noms par défaut changent avec le catalogue du fournisseur)
    assert page._llm2_choices() == sorted([(OPENROUTER, OPENROUTER), (LIQUID, LIQUID)])


def test_llm2_value_is_liquid_by_default(monkeypatch):
    monkeypatch.setattr(page, "flowsettings", SimpleNamespace(KH_LLM2_DEFAULT=LIQUID))
    monkeypatch.setattr(page, "llms", FakeLLMs([OPENROUTER, LIQUID], default=OPENROUTER))

    choices = page._llm2_choices()

    # son nom s'affiche, et pas l'entrée « Par défaut (env / pool ktem) »
    assert page._llm2_value(choices) == LIQUID


def test_llm2_value_falls_back_to_first_choice(monkeypatch):
    monkeypatch.setattr(page, "flowsettings", SimpleNamespace(KH_LLM2_DEFAULT=LIQUID))
    monkeypatch.setattr(
        page, "llms", FakeLLMs(["autre-modele"], default="autre-modele")
    )

    choices = page._llm2_choices()

    assert page._llm2_value(choices) == "autre-modele"


def test_llm2_openrouter_chain_is_default_then_two_fallbacks():
    chain = flowsettings.KH_LLM2_OPENROUTER_CHAIN

    assert chain == [
        flowsettings._OPENROUTER_LLM2_MODEL,
        flowsettings._OPENROUTER_LLM2_FALLBACK1_MODEL,
        flowsettings._OPENROUTER_LLM2_FALLBACK2_MODEL,
    ]
    # le modèle par défaut du menu est bien celui de la chaîne, nom nu
    assert flowsettings.KH_LLM2_DEFAULT == chain[0]
    # le pont ktem utilise exactement cette chaîne
    assert bridge.FALLBACK_MODELS["llm2"] == chain


def test_openrouter_fallback_cascades_to_the_next_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setattr(
        bridge, "FALLBACK_MODELS", {"llm1": ["m1", "m2"], "llm2": ["m1", "m2", "m3"]}
    )
    calls = []

    class FakeChat:
        def __init__(self, *, model, **kwargs):
            self.model = model

        def __call__(self, prompt):
            calls.append(self.model)
            if self.model != "m3":
                raise RuntimeError("modèle indisponible")
            return SimpleNamespace(text="ok")

    monkeypatch.setattr(kotaemon.llms, "ChatOpenAI", FakeChat)

    call = bridge._openrouter_fallback("llm2")

    assert call is not None
    assert asyncio.run(call("prompt")) == "ok"
    # les modèles sont essayés dans l'ordre : repli 1 puis repli 2
    assert calls == ["m1", "m2", "m3"]
    assert call.attempts == 3


def test_fallback_defaults_keep_only_the_two_replis():
    assert page._fallback_defaults(["defaut", "repli1", "repli2"]) == [
        "repli1",
        "repli2",
    ]
    assert page._fallback_defaults([]) == ["", ""]
    assert page._fallback_defaults(["defaut"]) == ["", ""]


def test_fallback_defaults_use_the_configured_chains():
    assert page._fallback_defaults(flowsettings.KH_LLM1_OPENROUTER_CHAIN) == [
        flowsettings._OPENROUTER_LLM1_FALLBACK1_MODEL,
        flowsettings._OPENROUTER_LLM1_FALLBACK2_MODEL,
    ]
    assert page._fallback_defaults(flowsettings.KH_LLM2_OPENROUTER_CHAIN) == [
        flowsettings._OPENROUTER_LLM2_FALLBACK1_MODEL,
        flowsettings._OPENROUTER_LLM2_FALLBACK2_MODEL,
    ]


def test_fallback_specs_skip_empty_models():
    specs = page._fallback_specs(
        ("openrouter", " tencent/hy4-flash "),
        ("openai", "   "),
        ("llmgateway", "glm-5.3-flash"),
    )

    assert [(s.provider, s.model) for s in specs] == [
        ("openrouter", "tencent/hy4-flash"),
        ("llmgateway", "glm-5.3-flash"),
    ]


def test_search_request_carries_the_configured_fallbacks():
    from brained_search.models import LLMFallback, SearchRequest

    request = SearchRequest(
        brief="Un brief suffisamment long pour valider.",
        keyword_sets=[["test"]],
        llm1_fallbacks=[LLMFallback(provider="openrouter", model="a/b")],
        llm2_fallbacks=[LLMFallback(provider="ollama", model="c:1b")],
    )

    assert request.llm1_fallbacks[0].provider == "openrouter"
    assert request.llm1_fallbacks[0].model == "a/b"
    assert request.llm2_fallbacks[0].model == "c:1b"


def test_provider_client_builds_each_provider(monkeypatch):
    built: dict = {}

    class FakeChat:
        def __init__(self, *, base_url, model, api_key, timeout):
            built.update(base_url=base_url, model=model, api_key=api_key)

    monkeypatch.setattr(kotaemon.llms, "ChatOpenAI", FakeChat)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    monkeypatch.setenv("LLMGATEWAY_API_KEY", "lgw")
    monkeypatch.setenv("OLLAMA_API_KEY", "ol-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-oa")
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)

    cases = {
        "openrouter": ("https://openrouter.ai/api/v1", "sk-or"),
        "llmgateway": ("https://api.llmgateway.io/v1", "lgw"),
        "ollama": ("https://ollama.com/v1", "ol-key"),
        "openai": ("https://api.openai.com/v1", "sk-oa"),
    }
    for provider, (base_url, api_key) in cases.items():
        assert bridge._provider_client(provider, f"{provider}-model") is not None
        assert (built["base_url"], built["api_key"]) == (base_url, api_key)
        assert built["model"] == f"{provider}-model"


def test_provider_client_ollama_falls_back_to_local_without_key(monkeypatch):
    built: dict = {}

    class FakeChat:
        def __init__(self, *, base_url, model, api_key, timeout):
            built.update(base_url=base_url, api_key=api_key)

    monkeypatch.setattr(kotaemon.llms, "ChatOpenAI", FakeChat)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    assert bridge._provider_client("ollama", "glm-5.3-flash") is not None
    assert built == {"base_url": "http://localhost:11434/v1", "api_key": "ollama"}


def test_provider_client_rejects_unknown_provider_and_missing_key(monkeypatch):
    """Un fournisseur hors catalogue et une clé absente rendent ``None``."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert bridge._provider_client("acme", "modele") is None
    assert bridge._provider_client("openai", "gpt-x") is None
    assert bridge._provider_client("openrouter", "") is None


def test_provider_client_resolves_any_catalog_provider(monkeypatch):
    """Tout fournisseur OpenAI-compatible du catalogue est accepté, clé lue."""
    built: dict = {}

    class FakeChat:
        def __init__(self, *, base_url, model, api_key, timeout):
            built.update(base_url=base_url, api_key=api_key, model=model)

    monkeypatch.setattr(kotaemon.llms, "ChatOpenAI", FakeChat)
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-fake-mistral")

    assert bridge._provider_client("mistral", "mistral-small-latest") is not None
    assert built == {
        "base_url": "https://api.mistral.ai/v1",
        "api_key": "sk-fake-mistral",
        "model": "mistral-small-latest",
    }


def test_provider_client_refuses_a_non_openai_api(monkeypatch):
    """Anthropic n'est pas OpenAI-compatible : le client ne doit pas le viser."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")

    assert bridge._provider_client("anthropic", "claude-sonnet-5.5") is None


def test_llm_callable_cascades_primary_then_request_fallbacks(monkeypatch):
    calls = []

    def _llm(label):
        def _call(prompt):
            calls.append(label)
            if label != "openai/fb2":
                raise RuntimeError("modèle indisponible")
            return SimpleNamespace(text="ok")

        return _call

    class PoolLLMs:
        def get(self, name):
            return _llm("primary") if name == PARTICLE else None

        def get_default(self):
            return _llm("défaut du pool")

    monkeypatch.setattr("ktem.llms.manager.llms", PoolLLMs())
    monkeypatch.setattr(
        bridge,
        "_provider_client",
        lambda provider, model: _llm(f"{provider}/{model}"),
    )

    call = bridge._llm_callable(
        PARTICLE,
        "llm1",
        [
            SimpleNamespace(provider="openrouter", model="fb1"),
            {"provider": "openai", "model": "fb2"},
        ],
    )

    assert call is not None
    assert asyncio.run(call("prompt")) == "ok"
    # ordre : modèle choisi, puis repli 1, puis repli 2 (la chaîne OpenRouter du
    # rôle est toujours ajoutée ensuite, d'où les tentatives suivantes)
    assert call.labels()[:3] == [PARTICLE, "openrouter/fb1", "openai/fb2"]
    assert calls == ["primary", "openrouter/fb1", "openai/fb2"]


def test_llm_callable_resolves_a_bare_model_name_to_its_pool_entry(monkeypatch):
    """« nvidia/… » (nom réel du modèle) doit trouver une entrée « or-nvidia/… ».

    Le pool ne nomme plus ses entrées avec l'étiquette fournisseur, mais les
    installations antérieures gardent des clés préfixées : la résolution par
    le ``model`` du spec doit continuer de trouver l'entrée — un client MCP
    qui demande le modèle par son vrai nom ne doit pas retomber sur le modèle
    par défaut du pool.
    """
    calls = []

    def _llm(label):
        def _call(prompt):
            calls.append(label)
            return SimpleNamespace(text="ok")

        return _call

    prefixed = f"or-{OPENROUTER}"

    class _Real:
        model = OPENROUTER

        def __call__(self, prompt):
            calls.append("réel")
            return SimpleNamespace(text="ok")

    real = _Real()

    class PoolLLMs:
        def get(self, name):
            # seule la clé préfixée existe dans le pool
            return real if name == prefixed else None

        def get_default(self):
            return _llm("défaut du pool")

        def options(self):
            return {prefixed: real}

    monkeypatch.setattr("ktem.llms.manager.llms", PoolLLMs())
    monkeypatch.setattr(bridge, "_provider_client", lambda provider, model: None)

    call = bridge._llm_callable(OPENROUTER, "llm1", [])

    assert call is not None
    assert asyncio.run(call("prompt")) == "ok"
    assert calls == ["réel"], "le modèle par défaut ne doit pas être utilisé"


def _catalog(**entries):
    """Catalogue factice : ``id=dict(api=…, label=…, configured=…, models=…)``."""
    return {
        provider_id: {
            "api": entry.get("api", "openai"),
            "label": entry.get("label", provider_id.title()),
            "configured": entry.get("configured", True),
            "base_url": entry.get("base_url", f"https://{provider_id}.example/v1"),
            "api_key_env": entry.get("api_key_env", f"{provider_id.upper()}_API_KEY"),
            "models": [{"id": model} for model in entry.get("models", [])],
        }
        for provider_id, entry in entries.items()
    }


def test_fallback_providers_are_the_openai_catalog_entries(monkeypatch):
    """Les replis proposent tout le catalogue OpenAI-compatible, plus Ollama."""
    monkeypatch.setattr(
        page,
        "provider_catalog",
        lambda *args, **kw: _catalog(
            openrouter=dict(label="OpenRouter", models=["a"]),
            mistral=dict(label="Mistral", configured=False, models=["b"]),
            anthropic=dict(label="Anthropic", api="anthropic", models=["c"]),
        ),
    )

    choices = page._fallback_provider_choices()

    # OpenRouter reste en tête (défaut de la chaîne), puis alphabétique ; une
    # clé absente se lit dans le libellé et Anthropic est écarté (API non
    # OpenAI-compatible)
    assert choices == [
        ("OpenRouter", "openrouter"),
        ("Mistral — no key", "mistral"),
    ]
    assert page._provider_model_choices("openrouter") == ["a"]
    assert page._provider_model_choices("mistral") == ["b"]
    assert page._provider_model_choices("inconnu") == []


def test_a_broken_catalog_leaves_the_fallback_menus_empty(monkeypatch):
    """Un catalogue illisible rend des listes vides, pas une page en erreur."""

    def explode(*args, **kw):
        raise RuntimeError("catalogue cassé")

    monkeypatch.setattr(page, "provider_catalog", explode)

    assert page._fallback_provider_choices() == []
    assert page._provider_model_choices("openrouter") == []
