"""Service ``parallel_search`` : le MCP public de Parallel, sans inscription.

Seconde et dernière voie réseau ouverte aux plugins de pipeline (la première
est ``fetch_url``, :mod:`brained_search.fetch_service`) : un appelable
asynchrone, injecté dans
:class:`~brained_search.search_plugins.contract.PluginServices`,
qui interroge le serveur MCP public de Parallel et rend des extraits web
**normalisés et bornés**. Le service est volontairement étroit :

- **endpoint fixé côté serveur** : ``https://mcp.parallel.ai/mcp``, sans clé
  ni inscription (``web_search`` y tourne en mode « fast » gratuit) ; un
  plugin ne choisit ni l'hôte ni le port ni l'outil ;
- **un seul outil** : ``web_search`` — ni ``web_fetch``, ni image, ni vertical ;
- **un seul appel par recherche** : une session MCP courte (handshake puis
  ``tools/call``) ; **aucune relance** sur 429 et aucun traitement de
  ``Retry-After`` : le keyless est un pool partagé, insister aggrave la limite ;
- **bornes dures** : nombre de requêtes et de mots par requête, extraits par
  résultat, résultats par appel, caractères par extrait et par réponse, délai
  plafonné par le budget de la recherche ;
- **erreurs explicites** : :class:`ParallelSearchError` porte un code court
  (``rate_limited``, ``timeout``, ``mcp_error``, ``bad_response``) et un
  message borné ; l'appelant (le runtime des plugins) le rapporte dans
  ``partial_errors`` et la recherche continue avec les autres sources.

La réponse de ``web_search`` — ``{"results": [{"url", "title",
"publish_date", "excerpts": [...]}, ...]}`` — est validée champ par champ :
une entrée illisible est écartée, une réponse mal formée lève
``bad_response``. Les dates sont normalisées
(:func:`~brained_search.search_plugins.contract.normalize_source_date`) :
absentes ou invalides, elles sont omises, jamais inventées.

Ce module est autonome (contrat + stdlib) et importable sans le SDK ``mcp`` :
seul :func:`_mcp_web_search` l'importe, et les tests le remplacent.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Optional

from .search_plugins.contract import (
    MAX_TITLE_CHARS,
    MAX_URL_CHARS,
    normalize_source_date,
    validate_url,
)

logger = logging.getLogger(__name__)

#: Endpoint public du MCP Parallel, figé : sans clé, sans inscription.
PARALLEL_MCP_URL = "https://mcp.parallel.ai/mcp"
#: Seul outil autorisé sur cet endpoint.
PARALLEL_TOOL = "web_search"

#: Requêtes envoyées en un appel : une par ensemble de mots-clés, plafonnées.
PARALLEL_MAX_QUERIES = 6
#: Parallel demande 3 à 6 mots par requête : les ensembles sont coupés à 6 mots.
PARALLEL_MAX_WORDS_PER_QUERY = 6
#: Résultats rendus par appel (chaque résultat peut porter plusieurs extraits).
PARALLEL_DEFAULT_RESULTS = 10
#: Borne absolue du paramètre ``max_results``.
PARALLEL_MAX_RESULTS = 50
#: Extraits conservés par résultat.
PARALLEL_MAX_EXCERPTS = 3
#: Caractères par extrait (les extraits Parallel font typiquement < 2 500).
PARALLEL_EXCERPT_MAX_CHARS = 4000
#: Caractères de l'objectif transmis (le brief, tronqué).
PARALLEL_OBJECTIVE_MAX_CHARS = 500
#: Caractères de la réponse brute de l'outil : au-delà, refus explicite.
PARALLEL_RESPONSE_MAX_CHARS = 500_000
#: Délai par défaut du service quand l'appelant n'en fixe pas.
PARALLEL_DEFAULT_TIMEOUT_S = 10.0
#: Plafond absolu du délai (le budget de la recherche borne déjà en amont).
PARALLEL_MAX_TIMEOUT_S = 30.0


class ParallelSearchError(Exception):
    """Erreur du service Parallel, bornée et codée, sans nouvelle tentative.

    ``code`` ∈ ``rate_limited`` | ``timeout`` | ``mcp_error`` | ``bad_response`` ;
    le message est court (l'erreur part dans ``partial_errors``) et se lit
    sans le contexte de l'appel.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message[:300])
        self.code = code


def parallel_timeout(timeout_s: Any = None) -> float:
    """Délai du service : celui demandé, plafonné à 30 s.

    L'appelant (le plugin) passe ``ctx.timeout_s``, déjà calculé par le
    runtime comme ``min(déclaré, temps restant de la recherche)`` : le budget
    de l'appel ne dépasse donc ni celui du plugin ni celui de la recherche.
    """
    try:
        wanted = (
            float(timeout_s) if timeout_s is not None else PARALLEL_DEFAULT_TIMEOUT_S
        )
    except (TypeError, ValueError):
        wanted = PARALLEL_DEFAULT_TIMEOUT_S
    if not wanted > 0:
        wanted = PARALLEL_DEFAULT_TIMEOUT_S
    return min(wanted, PARALLEL_MAX_TIMEOUT_S)


def normalize_queries(keyword_sets: Any) -> list[str]:
    """Ensembles de mots-clés → requêtes Parallel (3 à 6 mots, dédoublonnées).

    Chaque ensemble devient une requête : ses termes sont joints par des
    espaces, coupés à :data:`PARALLEL_MAX_WORDS_PER_QUERY` mots. Les requêtes
    vides ou déjà vues sont écartées ; la liste est plafonnée à
    :data:`PARALLEL_MAX_QUERIES`.
    """
    if not isinstance(keyword_sets, (list, tuple)):
        return []
    queries: list[str] = []
    seen: set[str] = set()
    for terms in keyword_sets:
        if isinstance(terms, str):
            terms = terms.split()
        if not isinstance(terms, (list, tuple)):
            continue
        words = [str(term).strip() for term in terms if str(term or "").strip()]
        query = " ".join(words[:PARALLEL_MAX_WORDS_PER_QUERY]).strip()
        if not query or query.lower() in seen:
            continue
        seen.add(query.lower())
        queries.append(query)
        if len(queries) >= PARALLEL_MAX_QUERIES:
            break
    return queries


def _text_of(content: Any) -> str:
    """Texte cumulé des blocs ``text`` d'une réponse d'outil MCP."""
    parts: list[str] = []
    for item in content or []:
        if getattr(item, "type", "") == "text" and getattr(item, "text", None):
            parts.append(str(item.text))
    return "\n".join(parts)


def _parse_json_object(text: str) -> Optional[dict]:
    """Premier objet JSON d'un texte (tolérant aux clôtures de code)."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?", "", candidate).strip()
        candidate = re.sub(r"```$", "", candidate).strip()
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _short_text(value: Any, limit: int) -> str:
    return str(value or "").strip()[:limit]


def _normalize_items(data: dict, max_results: int) -> list[dict[str, Any]]:
    """``results`` bruts → entrées validées, bornées et dédoublonnées.

    Une entrée sans URL http(s) ou sans extrait est écartée (résultat vide) ;
    chaque résultat fournit au plus :data:`PARALLEL_MAX_EXCERPTS` extraits et la
    liste est plafonnée à ``max_results`` entrées. La déduplication est
    **interne** à la réponse : mêmes URL et même extrait ne sont gardés qu'une
    fois.
    """
    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        raise ParallelSearchError(
            "bad_response", "parallel : réponse web_search illisible"
        )
    limit = max(1, min(int(max_results), PARALLEL_MAX_RESULTS))
    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in raw_results:
        if len(items) >= limit:
            break
        if not isinstance(raw, dict):
            continue
        try:
            url = validate_url(raw.get("url"))
        except ValueError:
            continue
        date = normalize_source_date(raw.get("publish_date"))
        kept = 0
        for excerpt in raw.get("excerpts") or []:
            if kept >= PARALLEL_MAX_EXCERPTS or len(items) >= limit:
                break
            text = _short_text(excerpt, PARALLEL_EXCERPT_MAX_CHARS)
            key = (url, text[:300])
            if not text or key in seen:
                continue
            seen.add(key)
            kept += 1
            items.append(
                {
                    "url": url[:MAX_URL_CHARS],
                    "title": _short_text(raw.get("title"), MAX_TITLE_CHARS),
                    "date": date,
                    "text": text,
                }
            )
    return items


async def _mcp_web_search(
    objective: str, queries: list[str], timeout_s: float, url: str = PARALLEL_MCP_URL
):
    """Handshake + un ``tools/call web_search`` sur le MCP Parallel.

    Seule fonction qui touche au réseau : les tests la remplacent. Le SDK
    ``mcp`` (déjà requis par le serveur MCP de l'app) fournit le transport
    streamable HTTP ; les erreurs de transport sont laissées à l'appelant.
    """
    from datetime import timedelta

    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    async with streamablehttp_client(url, timeout=timeout_s) as (
        read,
        write,
        _get_session_id,
    ):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await session.call_tool(
                PARALLEL_TOOL,
                {"objective": objective, "search_queries": queries},
                read_timeout_seconds=timedelta(seconds=timeout_s),
            )


async def parallel_web_search(
    objective: Any,
    keyword_sets: Any,
    timeout_s: Any = None,
    max_results: Any = None,
) -> list[dict[str, Any]]:
    """Un appel ``web_search`` au MCP Parallel ; extraits normalisés.

    Rend une liste d'entrées ``{"url", "title", "date", "text"}`` — ``date``
    vaut ``None`` quand Parallel ne la donne pas — dédoublonnées par
    (URL, extrait), plafonnées à ``max_results`` entrées. Une liste vide est
    une réponse légitime (rien trouvé).

    Lève :class:`ParallelSearchError` (429, délai, erreur MCP, réponse
    mal formée) : l'appelant rapporte l'erreur dans ``partial_errors`` et
    poursuit ; **aucune relance n'est tentée ici**.

    Args:
        objective: le brief de la recherche (langage naturel, tronqué à 500).
        keyword_sets: ensembles de mots-clés (:attr:`PluginContext.keyword_sets`).
        timeout_s: budget de l'appel (défaut 10 s, plafond 30 s).
        max_results: nombre de résultats (défaut 10, plafond 50).
    """
    queries = normalize_queries(keyword_sets)
    if not queries:
        return []
    budget = parallel_timeout(timeout_s)
    try:
        limit = (
            int(max_results) if max_results is not None else PARALLEL_DEFAULT_RESULTS
        )
    except (TypeError, ValueError):
        limit = PARALLEL_DEFAULT_RESULTS
    try:
        result = await asyncio.wait_for(
            _mcp_web_search(
                _short_text(objective, PARALLEL_OBJECTIVE_MAX_CHARS),
                queries,
                budget,
            ),
            timeout=budget,
        )
    except asyncio.TimeoutError as exc:
        raise ParallelSearchError(
            "timeout", f"parallel : délai dépassé ({budget:g} s)"
        ) from exc
    except ParallelSearchError:
        raise
    except Exception as exc:  # transport SDK, HTTP, DNS…
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status == 429 or "rate limit" in str(exc).lower():
            raise ParallelSearchError(
                "rate_limited",
                "parallel : limite de débit (429), aucune nouvelle tentative",
            ) from exc
        message = str(exc).strip() or type(exc).__name__
        raise ParallelSearchError(
            "mcp_error", f"parallel : erreur MCP ({message})"
        ) from exc

    text = _text_of(getattr(result, "content", None))
    if len(text) > PARALLEL_RESPONSE_MAX_CHARS:
        raise ParallelSearchError(
            "bad_response",
            "parallel : réponse trop volumineuse "
            f"({len(text)} caractères, plafond {PARALLEL_RESPONSE_MAX_CHARS})",
        )
    if getattr(result, "isError", False):
        lowered = text.lower()
        if "rate limit" in lowered:
            raise ParallelSearchError(
                "rate_limited",
                "parallel : limite de débit (429), aucune nouvelle tentative",
            )
        raise ParallelSearchError(
            "mcp_error",
            f"parallel : erreur MCP ({_short_text(text, 200) or 'sans détail'})",
        )
    structured = getattr(result, "structuredContent", None)
    data = structured if isinstance(structured, dict) else _parse_json_object(text)
    if not isinstance(data, dict):
        raise ParallelSearchError(
            "bad_response", "parallel : réponse web_search illisible"
        )
    return _normalize_items(data, limit)
