"""Tests du fichier de réglages de l'onglet « Unified search ».

Le workflow demandé : on règle le formulaire, on teste (une recherche), puis
- « Save to file » écrit les réglages (clés masquées) et les passages de la
  dernière recherche, au chemin affiché — absolu, ou relatif au dossier des
  sauvegardes ;
- « Load from file » remplit le formulaire depuis ce fichier (une clé
  masquée ou absente garde sa valeur) ;
- « Apply to the selected MCP tool » rend les limites courantes effectives
  pour l'outil sélectionné : l'endpoint MCP et les agents du chat les
  utilisent dès l'appel suivant.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
from brained_search.config import PROFILES
from ktem.pages.brained_search import SAVE_FIELD_COMPONENTS, BrainedSearchPage
from ktem.utils import plugins as plugins_api


class _Widget:
    """Composant Gradio minimal (seul ``.value`` est lu par les callbacks)."""

    def __init__(self, value):
        self.value = value


def _page_stub():
    """Une « page » minimale dont les callbacks ont besoin (méthodes liées)."""
    import types

    page = SimpleNamespace(_app=SimpleNamespace(user_id="default"))
    for name in ("_settings_payload", "_settings_updates", "_form_update_count"):
        setattr(page, name, types.MethodType(getattr(BrainedSearchPage, name), page))
    page._save_settings_file = types.MethodType(
        BrainedSearchPage._save_settings_file, page
    )
    return page


def _form_values(**overrides):
    """Valeurs du formulaire dans l'ordre de ``SAVE_FIELD_COMPONENTS``."""
    values: dict = {name: "" for name in SAVE_FIELD_COMPONENTS}
    values.update(
        {
            "brief": "Un brief suffisamment long pour la sauvegarde.",
            "keyword_sets": "test\nrecherche",
            "sources": ["rag", "web"],
            "profile": "deep_brained_search",
            "deadline": 90.0,
            "max_urls": 12,
            "max_passages": 45,
            "max_tokens": 60000,
            "results_per_query": 25,
            "query_variants": 2,
            "rag_top_k": 20,
            "second_pass": True,
            "use_llm2": True,
            "llm2_preset": "medium",
            "output": "synthesis",
            "decodo_api_key": "sk-secret",
        }
    )
    values.update(overrides)
    return [values[name] for name in SAVE_FIELD_COMPONENTS]


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    from theflow.settings import settings as flowsettings

    monkeypatch.setattr(flowsettings, "KH_APP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(flowsettings, "BRAINED_SAVES_DIR", str(tmp_path / "saves"))


#: Instantané pris à l'import (avant tout test) : chaque test repart des
#: valeurs du code, et ses surcharges ne fuient pas dans les autres.
_ORIGINAL_PROFILES = {
    name: copy.deepcopy(dict(entry)) for name, entry in PROFILES.items()
}


@pytest.fixture(autouse=True)
def restore_profiles():
    yield
    PROFILES.clear()
    PROFILES.update(copy.deepcopy(_ORIGINAL_PROFILES))


def test_save_writes_settings_masked_and_passages(tmp_path):
    page = _page_stub()
    path = tmp_path / "saves" / "mes-reglages.json"

    message, downloadable = BrainedSearchPage._save_settings_file(
        page, "default", str(path), *_form_values()
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["part"] == "Unified search"
    settings = payload["data"]["settings"]
    assert settings["deadline"] == 90.0
    assert settings["max_urls"] == 12
    assert settings["decodo_api_key"] == "***", "la clé est masquée"
    # les passages de la dernière recherche : une liste, vide sans recherche
    assert payload["data"]["last_search_passages"] == []
    # le chemin revient en pièce jointe cliquable (téléchargement navigateur)
    assert downloadable == str(path)
    assert "mes-reglages.json" in message


def test_load_fills_the_form_and_skips_masked_values(tmp_path):
    page = _page_stub()
    path = tmp_path / "saves" / "mes-reglages.json"
    BrainedSearchPage._save_settings_file(page, "default", str(path), *_form_values())

    result = BrainedSearchPage._load_settings_file(_page_stub(), str(path))

    message, updates = result[0], result[1:]
    assert len(updates) == len(SAVE_FIELD_COMPONENTS)
    assert "Loaded" in message
    by_name = dict(zip(SAVE_FIELD_COMPONENTS, updates))
    assert by_name["deadline"]["value"] == 90.0
    assert by_name["max_urls"]["value"] == 12
    assert by_name["llm2_preset"]["value"] == "medium"
    assert by_name["keyword_sets"]["value"] == "test\nrecherche"
    assert by_name["profile"]["value"] == "deep_brained_search"
    # une clé masquée ne recharge pas : le secret ne quitte pas la machine
    assert "value" not in by_name["decodo_api_key"]


def test_load_leaves_the_form_untouched_on_error(tmp_path):
    result = BrainedSearchPage._load_settings_file(
        _page_stub(), str(tmp_path / "saves" / "absent.json")
    )

    message, updates = result[0], result[1:]
    assert message.startswith("❌")
    assert all("value" not in update for update in updates)


def test_apply_makes_the_form_limits_effective_for_the_tool(tmp_path):
    result = BrainedSearchPage._apply_settings_to_tool(
        _page_stub(),
        "deep_brained_search",
        True,  # also set as the default tool
        90.0,  # deadline
        25,  # results_per_query
        12,  # max_urls
        20,  # rag_top_k
        45,  # max_passages
        60000,  # max_tokens
        7,  # max_passages_per_url
        2,  # query_variants
        True,  # use_llm2
        False,  # second_pass
        "synthesis",  # output
    )

    assert "deep_brained_search" in result
    saved = json.loads((tmp_path / "profiles.json").read_text(encoding="utf-8"))
    assert saved["default"] == "deep_brained_search"
    assert saved["profiles"]["deep_brained_search"]["deadline_s"] == 90.0
    assert saved["profiles"]["deep_brained_search"]["max_urls"] == 12
    assert saved["profiles"]["deep_brained_search"]["query_variants"] == 2
    assert saved["profiles"]["deep_brained_search"]["second_pass"] is False
    assert saved["profiles"]["deep_brained_search"]["synthesize"] is True
    # appliqué au moteur : le profil de l'outil est changé, les autres non
    assert PROFILES["extended"]["deadline_s"] == 90.0
    assert PROFILES["extended"]["second_pass"] is False
    assert PROFILES["balanced"]["deadline_s"] == 87.0


def test_apply_without_the_default_flag_keeps_the_saved_default(tmp_path):
    BrainedSearchPage._apply_settings_to_tool(
        _page_stub(),
        "brained_search",
        False,
        80.0,
        20,
        10,
        15,
        40,
        60000,
        7,
        0,
        True,
        False,
        "synthesis",
    )

    saved = json.loads((tmp_path / "profiles.json").read_text(encoding="utf-8"))
    assert saved["default"] is None
    assert "default tool" not in json.dumps(saved)


def test_apply_refuses_out_of_range_values_by_naming_them(tmp_path):
    result = BrainedSearchPage._apply_settings_to_tool(
        _page_stub(),
        "fast_search",
        False,
        0.0,  # deadline hors bornes
        20,
        4,
        15,
        28,
        45000,
        7,
        0,
        True,
        False,
        "extracts",
    )

    assert "Refused" in result
    assert "deadline_s" in result
    assert PROFILES["fast"]["deadline_s"] == 29.0
    # le reste est appliqué quand même
    assert PROFILES["fast"]["synthesize"] is False


def test_apply_to_fast_search_keeps_the_query_variants_lock(tmp_path):
    """``query_variants`` n'est réglable que pour ``deep_brained_search`` :
    l'écrire pour un autre outil retirerait son verrou
    (:func:`brained_search.config.apply_profile_overrides`) et rendrait le
    curseur réglable — « Apply » ne l'écrit donc pas, la valeur du code tient."""
    BrainedSearchPage._apply_settings_to_tool(
        _page_stub(),
        "fast_search",
        False,
        29.0,  # deadline
        24,  # results_per_query
        8,  # max_urls
        15,  # rag_top_k
        26,  # max_passages
        42000,  # max_tokens
        4,  # max_passages_per_url
        3,  # query_variants (hors deep_brained_search : ignoré)
        True,  # use_llm2
        False,  # second_pass
        "extracts",
    )

    saved = json.loads((tmp_path / "profiles.json").read_text(encoding="utf-8"))
    assert "query_variants" not in saved["profiles"]["fast_search"]
    # le verrou du code tient toujours : le curseur reste non réglable
    assert PROFILES["fast"]["locks"]["query_variants"] == 0
    assert PROFILES["fast"]["query_variants"] == 0


def _plugin_page(tmp_path):
    """Page minimale avec un plugin dans la section « Plugins »."""
    import types

    page = _page_stub()
    page.plugins_root = _Widget(str(tmp_path / "plugins"))
    page.plugins_allowlist = _Widget("alpha, beta")
    page.plugins_page_url = _Widget("https://example.org/plugins")
    page.plugin_setting_fields = {
        "alpha": {
            "max_results": _Widget(5),
            "timeout_s": _Widget(2.5),
            "weight": _Widget(0.8),
            "profiles": _Widget("fast, balanced"),
            "local": _Widget(True),
            "free_keys": _Widget(
                "api_url = https://example.org/search\napi_key = sk-secret"
            ),
        }
    }
    for name in (
        "_plugin_settings_payload",
        "_plugin_settings_updates",
        "_plugin_setting_components",
        "_restart_hosted_mcp",
    ):
        setattr(page, name, types.MethodType(getattr(BrainedSearchPage, name), page))
    return page


def test_plugins_section_is_saved_masked_with_the_settings(tmp_path):
    page = _plugin_page(tmp_path)
    path = tmp_path / "saves" / "unified_search.json"

    BrainedSearchPage._save_settings_file(
        page,
        "default",
        str(path),
        *_form_values(
            plugins_root=str(tmp_path / "plugins"),
            plugins_allowlist="alpha, beta",
            plugins_page_url="https://example.org/plugins",
        ),
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    plugins = payload["data"]["plugins"]
    assert plugins["root"] == str(tmp_path / "plugins")
    assert plugins["allowlist"] == ["alpha", "beta"]
    assert plugins["page_url"] == "https://example.org/plugins"
    entry = plugins["plugins"]["alpha"]
    assert entry["max_results"] == 5
    assert entry["timeout_s"] == 2.5
    assert entry["weight"] == 0.8
    assert entry["profiles"] == ["fast", "balanced"]
    assert entry["local"] is True
    # une clé libre secrète est masquée dans le fichier
    assert entry["free_keys"]["api_url"] == "https://example.org/search"
    assert entry["free_keys"]["api_key"] == "***"


def test_plugins_section_is_loaded_and_masked_secrets_are_not_restored(tmp_path):
    page = _plugin_page(tmp_path)
    path = tmp_path / "saves" / "unified_search.json"
    BrainedSearchPage._save_settings_file(
        page,
        "default",
        str(path),
        *_form_values(
            plugins_root=str(tmp_path / "plugins"),
            plugins_allowlist="alpha, beta",
            plugins_page_url="https://example.org/plugins",
        ),
    )

    result = BrainedSearchPage._load_settings_file(_plugin_page(tmp_path), str(path))

    message, base_updates = result[0], result[1 : 1 + len(SAVE_FIELD_COMPONENTS)]
    plugin_updates = result[1 + len(SAVE_FIELD_COMPONENTS) :]
    assert "Loaded" in message
    assert len(base_updates) == len(SAVE_FIELD_COMPONENTS)
    assert len(plugin_updates) == 6, "un composant par champ du plugin"
    assert plugin_updates[0]["value"] == 5
    assert plugin_updates[1]["value"] == 2.5
    assert plugin_updates[2]["value"] == 0.8
    assert plugin_updates[3]["value"] == "fast, balanced"
    assert plugin_updates[4]["value"] is True
    free_keys = plugin_updates[5]["value"]
    assert "api_url = https://example.org/search" in free_keys
    assert "sk-secret" not in free_keys
    assert "***" not in free_keys, "un secret masqué ne remplace pas la valeur"


def test_plugin_apply_calls_the_socle_and_notes_the_standalone_mcp(
    tmp_path, monkeypatch
):
    page = _plugin_page(tmp_path)
    captured = {}

    def fake_apply(payload):
        captured.update(payload)
        return {"ok": True, "errors": []}

    monkeypatch.setattr(plugins_api, "apply_plugin_settings", fake_apply)
    saved_urls: dict = {}
    monkeypatch.setattr(
        plugins_api,
        "save_download_page_url",
        lambda url: saved_urls.update(url=url) or tmp_path / "plugins_page.json",
    )

    message = BrainedSearchPage._apply_plugin_settings(
        page,
        str(tmp_path / "plugins"),
        "alpha, beta",
        "https://example.org/plugins",
        5,
        2.5,
        0.8,
        "fast, balanced",
        True,
        "api_url = https://example.org/search",
    )

    assert "applied" in message or "applied" in message
    assert "Hosted MCP server" in message
    assert "standalone MCP server" in message
    assert "restart" in message
    assert captured["root"] == str(tmp_path / "plugins")
    assert captured["allowlist"] == ["alpha", "beta"]
    entry = captured["plugins"]["alpha"]
    assert entry["max_results"] == 5
    assert entry["profiles"] == ["fast", "balanced"]
    assert entry["local"] is True
    assert entry["free_keys"] == {"api_url": "https://example.org/search"}
    assert captured["page_url"] == "https://example.org/plugins"
    assert saved_urls["url"] == "https://example.org/plugins"


def test_plugin_apply_reports_a_missing_socle_api(tmp_path, monkeypatch):
    page = _plugin_page(tmp_path)

    def unavailable(payload):
        raise plugins_api.PluginApiUnavailable("apply_plugin_settings")

    monkeypatch.setattr(plugins_api, "apply_plugin_settings", unavailable)

    message = BrainedSearchPage._apply_plugin_settings(
        page,
        str(tmp_path / "plugins"),
        "alpha",
        "",
        5,
        2.5,
        0.8,
        "fast",
        False,
        "",
    )

    assert message.startswith("❌")
    assert "indisponible" in message
    assert "apply_plugin_settings" in message


def _dynamic_values(**overrides):
    """Valeurs des six champs du plugin ``alpha`` (ordre des composants)."""
    values = {
        "max_results": 6,
        "timeout_s": 3.0,
        "weight": 0.9,
        "profiles": "extended",
        "local": False,
        "free_keys": "api_url = https://dynamic.example",
    }
    values.update(overrides)
    return [
        values["max_results"],
        values["timeout_s"],
        values["weight"],
        values["profiles"],
        values["local"],
        values["free_keys"],
    ]


def test_save_uses_submitted_values_not_stale_widgets(tmp_path):
    page = _plugin_page(tmp_path)
    # les widgets Gardio n'ont pas encore été relus : valeurs périmées
    page.plugins_root.value = "/stale"
    page.plugins_allowlist.value = "stale"
    page.plugins_page_url.value = "https://stale.example"
    path = tmp_path / "saves" / "unified_search.json"

    BrainedSearchPage._save_settings_file(
        page,
        "default",
        str(path),
        *_form_values(
            plugins_root="/submitted",
            plugins_allowlist="gamma, delta",
            plugins_page_url="https://submitted.example",
        ),
        *_dynamic_values(),
    )

    plugins = json.loads(path.read_text(encoding="utf-8"))["data"]["plugins"]
    assert plugins["root"] == "/submitted"
    assert plugins["allowlist"] == ["gamma", "delta"]
    assert plugins["page_url"] == "https://submitted.example"
    entry = plugins["plugins"]["alpha"]
    assert entry["max_results"] == 6, "la valeur soumise gagne sur le widget"
    assert entry["profiles"] == ["extended"]
    assert entry["local"] is False
    assert entry["free_keys"] == {"api_url": "https://dynamic.example"}


def test_apply_uses_submitted_root_allowlist_and_page_url(tmp_path, monkeypatch):
    page = _plugin_page(tmp_path)
    page.plugins_root.value = "/stale"
    page.plugins_allowlist.value = "stale"
    page.plugins_page_url.value = "https://stale.example"
    captured = {}
    saved_urls: dict = {}

    def fake_apply(payload):
        captured.update(payload)
        return {"message": "ok", "errors": []}

    monkeypatch.setattr(plugins_api, "apply_plugin_settings", fake_apply)
    monkeypatch.setattr(
        plugins_api,
        "save_download_page_url",
        lambda url: saved_urls.update(url=url) or tmp_path / "plugins_page.json",
    )

    BrainedSearchPage._apply_plugin_settings(
        page,
        "/submitted",
        "gamma, delta",
        "https://submitted.example",
        *_dynamic_values(max_results=7),
    )

    assert captured["root"] == "/submitted"
    assert captured["allowlist"] == ["gamma", "delta"]
    assert captured["page_url"] == "https://submitted.example"
    assert captured["plugins"]["alpha"]["max_results"] == 7
    assert saved_urls["url"] == "https://submitted.example"


def test_load_restores_root_allowlist_and_page_url(tmp_path):
    page = _plugin_page(tmp_path)
    path = tmp_path / "saves" / "unified_search.json"
    BrainedSearchPage._save_settings_file(
        page,
        "default",
        str(path),
        *_form_values(
            plugins_root="/saved-root",
            plugins_allowlist="alpha, beta",
            plugins_page_url="https://saved.example",
        ),
        *_dynamic_values(),
    )

    result = BrainedSearchPage._load_settings_file(_plugin_page(tmp_path), str(path))
    base_updates = result[1 : 1 + len(SAVE_FIELD_COMPONENTS)]
    by_name = dict(zip(SAVE_FIELD_COMPONENTS, base_updates))

    assert by_name["plugins_root"]["value"] == "/saved-root"
    assert by_name["plugins_allowlist"]["value"] == "alpha, beta"
    assert by_name["plugins_page_url"]["value"] == "https://saved.example"


def test_dynamic_component_order_is_stable_between_save_and_load(tmp_path):
    page = _plugin_page(tmp_path)
    page.plugin_setting_fields["beta"] = {
        "max_results": _Widget(2),
        "timeout_s": _Widget(1.0),
        "weight": _Widget(0.4),
        "profiles": _Widget("fast"),
        "local": _Widget(False),
        "free_keys": _Widget(""),
    }

    first = page._plugin_setting_components()
    second = page._plugin_setting_components()
    assert first == second, "l'ordre des composants ne doit pas varier"
    assert len(first) == 12

    payload = page._plugin_settings_payload()
    updates = page._plugin_settings_updates({"plugins": payload["plugins"]})
    assert len(updates) == len(first)
    # alpha (5, 2.5, …) puis beta (2, 1.0, …)
    assert updates[0]["value"] == 5
    assert updates[6]["value"] == 2


def _direct_page():
    import types

    page = _page_stub()
    page.direct_plugin = _Widget("demo")
    page.direct_plugin_query = _Widget("")
    page._run_direct_plugin = types.MethodType(
        BrainedSearchPage._run_direct_plugin, page
    )
    page._refresh_direct_plugins = types.MethodType(
        BrainedSearchPage._refresh_direct_plugins, page
    )
    page._plugin_services = types.MethodType(BrainedSearchPage._plugin_services, page)
    return page


def test_direct_plugin_runs_in_its_own_block(monkeypatch):
    page = _direct_page()
    seen: dict = {}
    monkeypatch.setattr(
        plugins_api,
        "run_direct_plugin",
        lambda root, name, query, services=None: seen.update(
            root=str(root), name=name, query=query, services=services
        )
        or {"ok": True, "output": {"hits": 3}},
    )

    rendered = BrainedSearchPage._run_direct_plugin(page, "demo", "python 3.14")

    assert rendered["ok"] is True
    assert rendered["plugin"] == "demo"
    assert rendered["query"] == "python 3.14"
    assert rendered["result"]["output"]["hits"] == 3
    assert "independent of the hosted MCP server" in rendered["mcp"]
    assert seen["name"] == "demo"
    assert seen["query"] == "python 3.14"
    assert seen["services"] is not None, "services du pipeline injectés"
    assert getattr(seen["services"], "fetch_url", None) is not None


def test_direct_plugin_reports_a_missing_socle_api(monkeypatch):
    page = _direct_page()

    def unavailable(*args, **kwargs):
        raise plugins_api.PluginApiUnavailable("run_direct_plugin")

    monkeypatch.setattr(plugins_api, "run_direct_plugin", unavailable)
    rendered = BrainedSearchPage._run_direct_plugin(page, "demo", "requête")

    assert rendered["ok"] is False
    assert "run_direct_plugin" in rendered["error"]


def test_direct_plugin_refresh_keeps_a_valid_selection(monkeypatch):
    page = _direct_page()
    monkeypatch.setattr(
        plugins_api,
        "safe_dashboard_state",
        lambda: {
            "root": "/tmp",
            "allowlist": [],
            "plugins": [{"name": "alpha"}, {"name": "beta"}],
            "errors": [],
        },
    )

    page.direct_plugin.value = "beta"
    update = BrainedSearchPage._refresh_direct_plugins(page)
    assert update["choices"] == ["alpha", "beta"]
    assert update["value"] == "beta"


def test_run_direct_plugin_forwards_to_the_public_api(monkeypatch):
    """Le pont appelle l'API publique, sans deviner de signature."""
    sentinel = object()
    calls: dict = {}

    def fake_direct(root, name, query, services=None):
        calls.update(root=str(root), name=name, query=query, services=services)
        return {"ok": True}

    monkeypatch.setattr(plugins_api, "_run_direct_plugin", fake_direct)

    result = plugins_api.run_direct_plugin("/tmp/plugins", "demo", "requête", sentinel)

    assert result == {"ok": True}
    assert calls == {
        "root": "/tmp/plugins",
        "name": "demo",
        "query": "requête",
        "services": sentinel,
    }


def test_plugin_api_mismatch_is_reported_at_import(monkeypatch):
    """Un socle incomplet échoue au démarrage, en nommant la fonction absente.

    L'ancien pont cherchait la fonction dans une liste de modules et retombait
    sur d'autres formes d'appel : un décalage de version devenait un
    comportement silencieusement différent. Le pont direct, lui, ne peut pas
    démarrer sans l'API publique — et le dit.
    """
    import importlib
    import sys
    import types

    real = sys.modules["brained_search.search_plugins"]
    incomplete = types.ModuleType("brained_search.search_plugins")
    for name in getattr(real, "__all__", ()):
        if name != "create_snapshot":
            setattr(incomplete, name, getattr(real, name))

    monkeypatch.setitem(sys.modules, "brained_search.search_plugins", incomplete)
    monkeypatch.delitem(sys.modules, "ktem.utils.plugins", raising=False)

    # Le module réimporté définit sa propre classe d'erreur : on vérifie le
    # contrat (RuntimeError, nom de la fonction, remède), pas l'identité.
    with pytest.raises(RuntimeError) as failure:
        importlib.import_module("ktem.utils.plugins")

    assert "create_snapshot" in str(failure.value)
    assert "brained_search.search_plugins" in str(failure.value)


def test_the_bridge_has_no_dynamic_lookup(monkeypatch):
    """Aucun repli dynamique ne doit revenir dans le pont."""
    for name in ("_find", "_require", "_API_MODULES"):
        assert not hasattr(plugins_api, name), name
