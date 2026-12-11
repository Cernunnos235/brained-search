"""Rendu HTML des résultats des plugins de pipeline de cible ``output``.

Un plugin ``output`` rend un **résultat de recherche** (titre, résumé, entrées,
liens) dans ``SearchResult.plugin_results`` — jamais dans ``answer``. Ces
résultats s'affichent donc **à côté** de la synthèse, dans un bloc replié par
plugin, avec la mention qu'ils n'y sont pas intégrés et ne sont pas vérifiés.
Les métadonnées de fonctionnement (durée, erreurs) restent dans ``trace`` et
``partial_errors`` : ce module ne rend que les données du plugin.

Module volontairement sans dépendance (stdlib seulement) : il sert aussi bien
l'onglet Gradio que le panneau du chat, et se teste isolément. Toute donnée est
échappée : un plugin est du code de confiance, mais rien ne garantit qu'il ne
renvoie pas du HTML, et une URL n'est cliquable que si elle est http(s).
"""

from __future__ import annotations

import html
import json
import logging
from dataclasses import dataclass, field
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

#: Mention affichée en tête de chaque bloc : la provenance et les limites.
BANNER = (
    "Résultats fournis par un plugin — non intégrés à la synthèse " "et non vérifiés."
)

#: Même mention pour un **fournisseur** (Parallel, 4.md §4.43) : ses extraits
#: ne sont pas synthétisés non plus, mais ils ne viennent pas d'un plugin.
PROVIDER_BANNER = (
    "Extraits du fournisseur Parallel — non intégrés à la synthèse "
    "et non vérifiés."
)

#: Première de ces clés qui porte une liste : ses éléments sont les entrées.
LIST_KEYS = ("hits", "results", "documents", "items", "links")

#: Clés déjà rendues en tête de bloc : le reste part en JSON.
HEAD_KEYS = ("title", "summary")

MAX_ENTRIES = 20
MAX_TEXT_CHARS = 300
MAX_JSON_CHARS = 4000
#: Au-delà, une URL n'est plus un lien : affichée en texte borné. Une URL
#: démesurée dans un ``href`` produirait un HTML énorme côté navigateur.
MAX_URL_CHARS = 2048

#: Texte de repli quand une donnée n'est pas rendable (structure trop profonde).
UNRENDERABLE = "<données non affichables (structure trop profonde ou exotique)>"

#: Texte du bloc d'erreur rendu par le filet global de :func:`plugin_results_html`.
RENDER_ERROR = "Résultat non affichable (erreur de rendu)."


@dataclass
class PluginSection:
    """Un plugin de sortie, prêt à être rendu."""

    name: str
    title: str = ""
    summary: str = ""
    #: ``(label, url, snippet)`` ; ``url`` est vide si elle n'est pas http(s).
    entries: list[tuple[str, str, str]] = field(default_factory=list)
    #: Autres clés de la sortie, déjà sérialisées en JSON et tronquées.
    extra_json: str = ""
    #: Nombre d'entrées annoncées par le plugin, avant le plafond d'affichage.
    total: int = 0


def _scalar(value) -> str:
    """Texte d'une valeur scalaire ; une structure n'est pas un libellé."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _safe_text(value) -> str:
    """Représentation textuelle d'un objet quelconque, sans jamais lever.

    ``repr`` d'une structure très profonde lève ``RecursionError`` : c'est le
    seul repli possible quand ``json`` a déjà échoué, il doit donc être
    protégé lui aussi.
    """
    for render in (str, repr):
        try:
            return render(value)
        except Exception:
            continue
    return UNRENDERABLE


def _safe_name(value) -> str:
    try:
        return str(value)
    except Exception:
        return "<plugin>"


def _clip(text, limit: int = MAX_TEXT_CHARS) -> str:
    """Texte sur une ligne, borné ; ne lève pas et ne coûte pas O(n) inutile."""
    try:
        text = text if isinstance(text, str) else _safe_text(text)
        # borner avant ``split()`` : une chaîne d'un mégaoctet ne doit pas être
        # découpée en mots juste pour en garder 300 caractères
        if len(text) > limit * 8:
            text = text[: limit * 8]
        text = " ".join(text.split())
    except Exception:
        return UNRENDERABLE
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def _json_text(value) -> str:
    """JSON lisible et borné ; ne lève jamais sur des données arbitraires."""
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except Exception:  # référence circulaire, trop profond, objet exotique…
        text = _safe_text(value)
    if len(text) <= MAX_JSON_CHARS:
        return text
    return text[:MAX_JSON_CHARS].rstrip() + "\n… (JSON tronqué)"


def _is_http_url(url: str) -> bool:
    if not isinstance(url, str):
        return False
    url = url.strip()
    if not url or len(url) > MAX_URL_CHARS:
        return False
    if any(char.isspace() for char in url):
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme.lower() in ("http", "https") and bool(parts.netloc)


def _entry(value) -> tuple[str, str, str]:
    """Un élément de liste -> ``(label, url cliquable, snippet)``."""
    if isinstance(value, dict):
        raw_url = value.get("url")
        raw_url = raw_url.strip() if isinstance(raw_url, str) else ""
        label = (
            _scalar(value.get("title"))
            or _scalar(value.get("name"))
            or _scalar(value.get("text"))
            or raw_url
            or _json_text(value)
        )
        snippet = (
            _scalar(value.get("snippet"))
            or _scalar(value.get("description"))
            or _scalar(value.get("summary"))
            or ""
        )
        if _is_http_url(raw_url):
            return _clip(label), raw_url, _clip(snippet)
        # une URL non http(s) ou démesurée reste du texte échappé et borné
        if raw_url and raw_url != label:
            shown = raw_url
            if len(shown) > MAX_URL_CHARS:
                shown = shown[:MAX_URL_CHARS] + "…"
            snippet = (snippet + " " if snippet else "") + f"({shown})"
        return _clip(label), "", _clip(snippet)

    text = _scalar(value)
    if text:
        return _clip(text), "", ""
    return _clip(_json_text(value)), "", ""


def _entry_list(data: dict) -> tuple[str, list]:
    """Première clé de :data:`LIST_KEYS` qui porte une liste."""
    for key in LIST_KEYS:
        value = data.get(key)
        if isinstance(value, list):
            return key, value
    return "", []


def _section(name, data: dict) -> PluginSection:
    """Une section à partir du dictionnaire d'un plugin ; ne lève pas."""
    section = PluginSection(name=_safe_name(name))
    section.title = _clip(_scalar(data.get("title")))
    section.summary = _clip(_scalar(data.get("summary")))
    list_key, items = _entry_list(data)
    section.total = len(items)
    entries: list[tuple[str, str, str]] = []
    for item in items[:MAX_ENTRIES]:
        try:
            entries.append(_entry(item))
        except Exception:  # donnée exotique : une entrée de repli suffit
            logger.warning("entrée de plugin non rendable", exc_info=True)
            entries.append((UNRENDERABLE, "", ""))
    section.entries = entries
    extra = {
        _safe_name(key): value
        for key, value in data.items()
        if _safe_name(key) not in HEAD_KEYS and key != list_key
    }
    if extra:
        section.extra_json = _json_text(extra)
    return section


def plugin_sections(plugin_results) -> list[PluginSection]:
    """Un :class:`PluginSection` par plugin, dans l'ordre de déclaration.

    Les valeurs qui ne sont pas des dicts sont ignorées : un plugin qui rend
    autre chose qu'un dictionnaire n'a pas de résultat affichable, et cela ne
    doit pas faire échouer le rendu de la réponse. Un plugin dont la donnée
    résiste au rendu obtient une section de repli, sans faire perdre les
    autres.
    """
    if not isinstance(plugin_results, dict):
        return []
    sections: list[PluginSection] = []
    for name, data in plugin_results.items():
        if not isinstance(data, dict):
            continue
        try:
            sections.append(_section(name, data))
        except Exception:
            logger.warning("section de plugin non rendable", exc_info=True)
            sections.append(
                PluginSection(name=_safe_name(name), extra_json=RENDER_ERROR)
            )
    return sections


def sections_html(sections, *, label: str = "Résultats du plugin ", banner: str = BANNER) -> str:
    """Un ``<details>`` replié par section, prêt pour ``gr.HTML`` ou le chat.

    ``label`` et ``banner`` distinguent un plugin d'un fournisseur externe : le
    rendu (échappement, plafonds, liens) est le même, seule la provenance
    affichée change (Parallel, 4.md §4.43).
    """
    blocks: list[str] = []
    for section in sections or []:
        parts = [
            "<details class='plugin-results'>",
            f"<summary>{html.escape(label)}{html.escape(str(section.name))}</summary>",
            f"<p class='plugin-banner'><em>{html.escape(banner)}</em></p>",
        ]
        if section.title:
            parts.append(f"<p><strong>{html.escape(section.title)}</strong></p>")
        if section.summary:
            parts.append(f"<p>{html.escape(section.summary)}</p>")
        if section.entries:
            parts.append("<ul>")
            for label, url, snippet in section.entries:
                body = html.escape(label)
                if url:
                    body = (
                        f'<a href="{html.escape(url)}" target="_blank" '
                        f'rel="noopener">{body}</a>'
                    )
                if snippet:
                    body += f" — {html.escape(snippet)}"
                parts.append(f"<li>{body}</li>")
            parts.append("</ul>")
        hidden = section.total - len(section.entries)
        if hidden > 0:
            parts.append(
                "<p><em>"
                f"{hidden} entrée(s) supplémentaire(s) non affichée(s) "
                f"(plafond de {MAX_ENTRIES})."
                "</em></p>"
            )
        if section.extra_json:
            parts.append("<p><strong>Autres données du plugin</strong></p>")
            parts.append(f"<pre>{html.escape(section.extra_json)}</pre>")
        if not section.entries and not section.extra_json:
            parts.append("<p><em>Aucune entrée à afficher.</em></p>")
        parts.append("</details><br>")
        blocks.append("".join(parts))
    return "".join(blocks)


def _error_html(plugin_results) -> str:
    """Bloc d'erreur échappé, un par plugin, quand le rendu a échoué."""
    try:
        names = (
            [_safe_name(name) for name in plugin_results]
            if isinstance(plugin_results, dict)
            else []
        )
    except Exception:
        names = []
    if not names:
        names = [""]
    blocks = []
    for name in names:
        title = (
            f"Résultats du plugin {html.escape(_clip(name, 80))}"
            if name
            else "Résultats du plugin"
        )
        blocks.append(
            "<details class='plugin-results'>"
            f"<summary>{title}</summary>"
            f"<p><em>{html.escape(RENDER_ERROR)}</em></p>"
            "</details><br>"
        )
    return "".join(blocks)


def external_results_html(name: str, data) -> str:
    """Bloc d'un **fournisseur** externe (Parallel) : chaîne vide s'il est vide.

    Même rendu qu'un plugin ``output`` (échappement, liens http(s) seuls,
    plafonds d'entrées et de JSON, repli sans exception), avec son propre
    libellé et son propre bandeau : les extraits de Parallel ne sont pas des
    résultats de plugin (4.md §4.43).
    """
    if not isinstance(data, dict) or not data:
        return ""
    try:
        section = _section(name, data)
        return sections_html([section], label="Extraits ", banner=PROVIDER_BANNER)
    except Exception:
        logger.warning("rendu des extraits du fournisseur impossible", exc_info=True)
        return _error_html({name: data})


def plugin_results_html(plugin_results) -> str:
    """Bloc HTML des résultats de plugins ; chaîne vide s'il n'y en a aucun.

    Filet global : une donnée de plugin ne doit jamais faire perdre la réponse
    de recherche, donc aucune exception ne sort d'ici — le pire cas est un bloc
    d'erreur échappé, un par plugin.
    """
    try:
        sections = plugin_sections(plugin_results)
        if not sections:
            return ""
        return sections_html(sections)
    except Exception:
        logger.warning("rendu des résultats de plugins impossible", exc_info=True)
        return _error_html(plugin_results)
