"""Tests du rendu HTML des résultats des plugins de cible « output ».

Ces résultats sont des résultats de recherche rendus **à côté** de la synthèse,
dans un bloc replié par plugin : on vérifie l'ordre, les clés de liste
reconnues, le repli JSON, l'échappement, la non-cliquabilité des URL non
http(s) et les plafonds d'affichage.
"""

from __future__ import annotations

import json

from ktem.utils.plugin_results import (
    BANNER,
    MAX_ENTRIES,
    MAX_JSON_CHARS,
    MAX_TEXT_CHARS,
    MAX_URL_CHARS,
    plugin_results_html,
    plugin_sections,
    sections_html,
)


def _html(plugin_results) -> str:
    return plugin_results_html(plugin_results)


def test_sections_keep_the_declaration_order():
    sections = plugin_sections(
        {
            "zebra": {"title": "Z"},
            "alpha": {"title": "A"},
            "middle": {"title": "M"},
        }
    )
    assert [section.name for section in sections] == ["zebra", "alpha", "middle"]
    rendered = _html({"zebra": {"title": "Z"}, "alpha": {"title": "A"}})
    assert rendered.index("zebra") < rendered.index("alpha")


def test_each_output_key_of_the_contract_is_recognised():
    for key in ("hits", "results", "documents", "items", "links"):
        sections = plugin_sections(
            {"demo": {key: [{"title": "un", "url": "https://example.org/a"}]}}
        )
        assert len(sections) == 1
        assert sections[0].total == 1
        assert sections[0].entries == [("un", "https://example.org/a", "")], key


def test_the_first_list_key_wins():
    sections = plugin_sections(
        {
            "demo": {
                "hits": [{"title": "hit"}],
                "items": [{"title": "item"}],
            }
        }
    )
    assert [entry[0] for entry in sections[0].entries] == ["hit"]
    # la liste non retenue n'est pas rendue deux fois : elle part en JSON
    assert "item" in sections[0].extra_json


def test_data_without_a_list_is_rendered_as_json():
    sections = plugin_sections(
        {"demo": {"title": "T", "summary": "S", "counts": {"pages": 3, "urls": 8}}}
    )
    section = sections[0]
    assert section.entries == []
    assert section.total == 0
    assert json.loads(section.extra_json) == {"counts": {"pages": 3, "urls": 8}}
    rendered = sections_html(sections)
    assert "T" in rendered and "S" in rendered
    assert "&quot;pages&quot;: 3" in rendered


def test_the_banner_and_the_plugin_title_are_present():
    rendered = _html({"demo_echo": {"title": "Écho", "summary": "Note"}})
    assert "Résultats du plugin" in rendered
    assert "demo_echo" in rendered
    assert BANNER in rendered
    assert "Écho" in rendered and "Note" in rendered
    # un bloc replié par plugin
    assert rendered.count("<details") == 1
    assert "<summary>" in rendered


def test_html_from_a_plugin_is_escaped():
    rendered = _html(
        {
            "demo": {
                "title": "<script>alert(1)</script>",
                "summary": "<img src=x onerror=alert(2)>",
                "items": [
                    {
                        "title": "<b>gras</b>",
                        "snippet": "<script>alert(3)</script>",
                        "url": "https://example.org/?a=<script>",
                    }
                ],
                "extra": {"k": "<script>alert(4)</script>"},
            }
        }
    )
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "&lt;b&gt;gras&lt;/b&gt;" in rendered
    assert "&lt;img src=x onerror=alert(2)&gt;" in rendered


def test_a_non_http_url_is_text_and_not_a_link():
    rendered = _html(
        {
            "demo": {
                "links": [
                    {"title": "piège", "url": "javascript:alert(1)"},
                    {"title": "donnée", "url": "data:text/html,<script>"},
                    {"title": "bon", "url": "https://example.org/ok"},
                ]
            }
        }
    )
    assert 'href="javascript' not in rendered
    assert "javascript:alert(1)" in rendered
    assert 'href="https://example.org/ok"' in rendered
    assert 'target="_blank"' in rendered and 'rel="noopener"' in rendered


def test_entries_without_a_url_and_plain_strings():
    sections = plugin_sections(
        {
            "demo": {
                "items": [
                    {"title": "sans lien", "snippet": "extrait"},
                    {"text": "texte"},
                    "chaîne brute",
                    3,
                    None,
                    [{"nested": True}],
                ]
            }
        }
    )
    labels = [entry[0] for entry in sections[0].entries]
    assert labels[0] == "sans lien"
    assert sections[0].entries[0][2] == "extrait"
    assert labels[1] == "texte"
    assert labels[2] == "chaîne brute"
    # les valeurs non scalaires ne font pas échouer le rendu
    assert len(sections[0].entries) == 6
    assert all(entry[1] == "" for entry in sections[0].entries)
    assert "sans lien" in sections_html(sections)


def test_entry_count_is_capped_and_the_truncation_is_reported():
    items = [{"title": f"entrée {index}"} for index in range(MAX_ENTRIES + 5)]
    sections = plugin_sections({"demo": {"items": items}})
    assert len(sections[0].entries) == MAX_ENTRIES
    assert sections[0].total == MAX_ENTRIES + 5
    rendered = sections_html(sections)
    assert "5 entrée(s) supplémentaire(s) non affichée(s)" in rendered
    assert f"plafond de {MAX_ENTRIES}" in rendered
    assert f"entrée {MAX_ENTRIES + 4}" not in rendered


def test_long_text_is_capped():
    long_text = "a" * (MAX_TEXT_CHARS + 120)
    sections = plugin_sections(
        {"demo": {"title": long_text, "summary": long_text, "items": [long_text]}}
    )
    section = sections[0]
    assert len(section.title) == MAX_TEXT_CHARS + 1  # texte + « … »
    assert section.title.endswith("…")
    assert len(section.entries[0][0]) == MAX_TEXT_CHARS + 1


def test_long_json_is_capped_and_says_so():
    sections = plugin_sections({"demo": {"blob": "b" * (MAX_JSON_CHARS + 500)}})
    assert len(sections[0].extra_json) <= MAX_JSON_CHARS + len("\n… (JSON tronqué)")
    assert sections[0].extra_json.endswith("(JSON tronqué)")
    assert "(JSON tronqué)" in sections_html(sections)


def test_non_dict_values_are_ignored():
    sections = plugin_sections(
        {
            "ok": {"title": "gardé"},
            "none": None,
            "liste": [{"title": "pas un dict"}],
            "texte": "pas un dict",
        }
    )
    assert [section.name for section in sections] == ["ok"]
    assert _html({"none": None, "texte": "x"}).count("<details") == 0


def test_empty_and_odd_inputs_render_nothing():
    inputs: tuple = ({}, None, [], "", "pas un dict")
    for value in inputs:
        assert plugin_results_html(value) == ""
    # un plugin sans donnée affichable produit tout de même son bloc
    rendered = _html({"demo": {}})
    assert "Résultats du plugin" in rendered
    assert "Aucune entrée à afficher" in rendered


def test_nested_data_of_any_shape_does_not_raise():
    rendered = _html(
        {
            "demo": {
                "title": 3,
                "summary": ["a", "b"],
                "hits": [
                    {"url": "https://example.org", "meta": {"nested": [1, 2]}},
                    {"title": None, "snippet": {"deep": {"deeper": None}}},
                ],
                "extra": {"list": [None, {"a": [1, 2]}]},
            }
        }
    )
    assert "Résultats du plugin" in rendered
    assert "demo" in rendered


def test_deeply_nested_data_does_not_raise_and_stays_bounded():
    """``json`` et ``repr`` lèvent sur une structure très profonde : filet requis."""
    deep: dict = {"feuille": 1}
    for _ in range(2000):
        deep = {"niveau": deep}
    rendered = _html(
        {
            "profond": {
                "title": "structure profonde",
                "items": [deep],
                "extra": deep,
                "hits": [{"title": "ok", "url": "https://example.org/ok"}],
            }
        }
    )
    assert "Résultats du plugin profond" in rendered
    assert "structure profonde" in rendered
    # selon la limite de récursion de l'interpréteur, ``json`` échoue (texte de
    # repli) ou réussit (JSON tronqué) : dans les deux cas la sortie est bornée
    assert ("données non affichables" in rendered) or ("JSON tronqué" in rendered)
    assert len(rendered) < 20_000


def test_a_huge_deep_structure_never_escapes_the_helper():
    deep: dict = {}
    for _ in range(2500):
        deep = {"niveau": deep}
    sections = plugin_sections({"profond": {"items": [deep], "extra": {"x": deep}}})
    assert sections and sections[0].name == "profond"
    assert isinstance(plugin_results_html({"profond": {"items": [deep]}}), str)


def test_huge_urls_are_never_rendered_as_links():
    huge = "https://example.org/" + "a" * (1024 * 1024)
    items = [{"title": f"titre {index}", "url": huge} for index in range(25)]
    rendered = _html({"demo": {"links": items}})

    # 25 URL d'un mégaoctet : ni href, ni HTML géant
    assert "<a href" not in rendered
    assert "href=" not in rendered
    assert len(rendered) < 100_000
    # l'URL reste visible en texte, borné
    assert "https://example.org/aaa" in rendered
    assert "…" in rendered


def test_the_url_cap_is_inclusive():
    limit = "https://example.org/" + "a" * (MAX_URL_CHARS - len("https://example.org/"))
    assert len(limit) == MAX_URL_CHARS
    rendered = _html({"demo": {"links": [{"title": "limite", "url": limit}]}})
    assert f'href="{limit}"' in rendered

    over = limit + "a"
    rendered = _html({"demo": {"links": [{"title": "dépassement", "url": over}]}})
    assert "href=" not in rendered
    assert over[:200] in rendered  # texte borné, jamais un lien


def test_the_global_net_renders_an_error_block(monkeypatch):
    import ktem.utils.plugin_results as helper

    def boom(plugin_results):
        raise RuntimeError("bug de rendu")

    monkeypatch.setattr(helper, "plugin_sections", boom)
    rendered = helper.plugin_results_html({"demo": {"title": "T"}, "autre": {}})
    assert rendered.count("<details") == 2
    assert "Résultats du plugin demo" in rendered
    assert "Résultats du plugin autre" in rendered
    assert "Résultat non affichable" in rendered
