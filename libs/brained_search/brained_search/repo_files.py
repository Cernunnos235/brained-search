"""Fichiers d'un dépôt GitHub (outil MCP ``list_repo_files``).

``fast_search`` rend des pages de dépôt (``github.com/<owner>/<repo>``) ; pour
aller jusqu'au fichier il manque la liste des chemins — la lecture, elle, est
déjà faite par ``scrape_urls`` sur la vue ``/blob/<ref>/<chemin>``. Ce module
ne fait donc que la première étape : deux GET en lecture seule sur l'API
GitHub (dépôt → branche par défaut, puis arbre récursif), un filtre glob
simple (``*``, ``?``) et un plafond.

Le jeton de l'instance (``config.github_token``, comme le fournisseur
``github``) relève le quota : il ne sert qu'à l'en-tête ``Authorization`` et
n'est ni journalisé ni rendu. Les erreurs de l'API reviennent dans le
dictionnaire (champ ``error``), jamais en exception.
"""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import quote, urlsplit

import httpx

#: Racine de l'API GitHub (même hôte que le fournisseur de recherche).
API_BASE = "https://api.github.com"

#: Version d'API demandée (GitHub refuse une version inconnue).
API_VERSION = "2022-11-28"

#: Nombre de fichiers rendus par défaut.
DEFAULT_MAX_FILES = 200

#: Délai d'un appel ; les deux GET partagent le délai de l'instance GitHub.
DEFAULT_TIMEOUT_S = 10.0

#: Caractères admis dans un nom de propriétaire ou de dépôt GitHub.
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def parse_repo(repo: str) -> Optional[tuple[str, str, str]]:
    """``(propriétaire, dépôt, ref)`` d'une forme acceptée, ``None`` sinon.

    Formes acceptées : ``owner/repo`` et les URL github.com du dépôt (page du
    dépôt, ``/tree/<ref>/...``, ``/blob/<ref>/...``). La ref est vide quand
    l'URL n'en porte pas : c'est alors la branche par défaut du dépôt.
    """
    text = str(repo or "").strip()
    if not text:
        return None
    ref = ""
    if "://" in text:
        parts = urlsplit(text)
        if parts.scheme not in ("http", "https"):
            return None
        if parts.netloc.lower() not in ("github.com", "www.github.com"):
            return None
        segments = [segment for segment in parts.path.split("/") if segment]
        if len(segments) >= 3:
            # une vue de fichier ou d'arborescence : /tree/<ref>/..., /blob/<ref>/...
            if segments[2].lower() not in ("tree", "blob") or len(segments) < 4:
                return None
            ref = segments[3]
            segments = segments[:2]
        if len(segments) != 2:
            return None
    else:
        segments = [segment for segment in text.split("/") if segment]
        if len(segments) != 2:
            return None
    owner, name = segments
    if name.lower().endswith(".git"):
        name = name[:-4]
    if not _NAME.match(owner) or not _NAME.match(name):
        return None
    if owner in (".", "..") or name in (".", ".."):
        return None
    return owner, name, ref


def _pattern_regex(pattern: str) -> Optional["re.Pattern[str]"]:
    """Glob simple (``*``, ``?``) sur le chemin complet, insensible à la casse."""
    text = str(pattern or "").strip()
    if not text:
        return None
    parts = []
    for char in text:
        if char == "*":
            parts.append(".*")
        elif char == "?":
            parts.append(".")
        else:
            parts.append(re.escape(char))
    return re.compile("".join(parts), re.IGNORECASE)


def _error(message: str, repo: str, ref: str) -> dict:
    """Résultat d'erreur : mêmes clés que le succès, ``files`` vide."""
    return {
        "repo": repo,
        "ref": ref,
        "files": [],
        "total": 0,
        "returned": 0,
        "truncated": False,
        "error": message,
    }


def _headers(token: str) -> dict:
    """En-têtes GitHub ; le jeton ne sort que dans ``Authorization``."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": API_VERSION,
        "User-Agent": "brained-search",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


class _ApiError(Exception):
    """Refus de l'API, message déjà dépourvu de jeton."""


def _payload(resp: httpx.Response) -> dict:
    """Corps JSON d'une réponse, ou ``_ApiError`` avec le message de GitHub."""
    if resp.status_code >= 400:
        try:
            body = resp.json()
        except ValueError:
            body = None
        detail = ""
        if isinstance(body, dict):
            detail = str(body.get("message") or body.get("error") or "").strip()
        detail = detail or (resp.text or "").strip()[:200] or "no detail"
        raise _ApiError(f"GitHub API HTTP {resp.status_code} : {detail}"[:300])
    try:
        payload = resp.json()
    except ValueError:
        raise _ApiError("GitHub API : réponse JSON illisible")
    if not isinstance(payload, dict):
        raise _ApiError("GitHub API : réponse inattendue")
    return payload


async def _fetch(
    client: httpx.AsyncClient,
    owner: str,
    name: str,
    ref: str,
    *,
    token: str,
    timeout_s: float,
) -> tuple[str, dict]:
    """``(ref résolue, arbre)`` : dépôt (si besoin) puis arbre récursif."""
    headers = _headers(token)
    if not ref:
        resp = await client.get(
            f"{API_BASE}/repos/{owner}/{name}", headers=headers, timeout=timeout_s
        )
        ref = str(_payload(resp).get("default_branch") or "").strip()
        if not ref:
            raise _ApiError("GitHub API : branche par défaut inconnue")
    resp = await client.get(
        f"{API_BASE}/repos/{owner}/{name}/git/trees/{quote(ref, safe='')}",
        params={"recursive": "1"},
        headers=headers,
        timeout=timeout_s,
    )
    return ref, _payload(resp)


async def list_repo_files(
    repo: str,
    pattern: str = "",
    ref: str = "",
    max_files: int = DEFAULT_MAX_FILES,
    *,
    token: str = "",
    timeout_s: float = DEFAULT_TIMEOUT_S,
    client: Optional[httpx.AsyncClient] = None,
) -> dict:
    """Liste les fichiers d'un dépôt GitHub (lecture seule, aucun POST).

    Args:
        repo: ``owner/repo`` ou une URL github.com du dépôt.
        pattern: glob simple (``*``, ``?``) sur le chemin complet, insensible
            à la casse ; seuls les fichiers sont rendus.
        ref: branche, tag ou commit (défaut : la branche par défaut).
        max_files: nombre de fichiers rendus au plus.
        token: jeton personnel facultatif (quota relevé), jamais rendu.
        timeout_s: délai de chaque appel.
        client: client HTTP déjà ouvert (sinon un client temporaire est créé).

    Returns: ``{"repo", "ref", "files": [{"path", "url"}], "total",
    "returned", "truncated", "error"}`` ; ``url`` est la vue
    ``https://github.com/<owner>/<repo>/blob/<ref>/<path>`` à passer à
    ``scrape_urls``.
    """
    requested = str(repo or "").strip()
    wanted_ref = str(ref or "").strip()
    target = parse_repo(requested)
    if target is None:
        return _error(
            "dépôt non reconnu : donner owner/repo ou une URL github.com "
            "du dépôt",
            requested,
            wanted_ref,
        )
    owner, name, url_ref = target
    if not wanted_ref:
        wanted_ref = url_ref
    cap = max(1, int(max_files))
    matcher = _pattern_regex(pattern)
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=timeout_s) as own:
                wanted_ref, payload = await _fetch(
                    own, owner, name, wanted_ref, token=token, timeout_s=timeout_s
                )
        else:
            wanted_ref, payload = await _fetch(
                client, owner, name, wanted_ref, token=token, timeout_s=timeout_s
            )
    except _ApiError as exc:
        return _error(str(exc), f"{owner}/{name}", wanted_ref)
    except httpx.HTTPError as exc:
        return _error(
            f"GitHub API injoignable : {type(exc).__name__}",
            f"{owner}/{name}",
            wanted_ref,
        )

    paths = []
    for item in payload.get("tree") or []:
        if not isinstance(item, dict) or item.get("type") != "blob":
            continue
        path = str(item.get("path") or "").strip()
        if not path:
            continue
        if matcher is not None and not matcher.fullmatch(path):
            continue
        paths.append(path)
    total = len(paths)
    kept = paths[:cap]
    files = [
        {
            "path": path,
            "url": f"https://github.com/{owner}/{name}/blob/{wanted_ref}/{path}",
        }
        for path in kept
    ]
    return {
        "repo": f"{owner}/{name}",
        "ref": wanted_ref,
        "files": files,
        "total": total,
        "returned": len(files),
        "truncated": bool(payload.get("truncated")) or total > len(files),
        "error": "",
    }
