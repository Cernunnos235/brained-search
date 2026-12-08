"""Signal de l'utilisateur : « cette réponse m'a-t-elle servi ? ».

Le taux d'affirmations vérifiées mesure la **cohérence avec les sources**, pas la
pertinence : une réponse parfaitement sourcée peut être hors sujet, et une
réponse utile peut citer peu. Le seul juge de la pertinence est l'utilisateur —
encore faut-il enregistrer son avis au lieu de le perdre.

Ce module tient donc un journal borné des avis, **indexé par ``search_id``**,
pour que les métriques d'un run se joignent aux recherches correspondantes :

- :func:`record` — un avis (``good`` ou ``bad``), éventuellement accompagné d'un
  commentaire court et des sources que l'utilisateur a ouvertes ;
- :func:`load` — les avis lisibles, les plus récents d'abord ;
- :func:`summary` — compteurs et taux, par profil et sur une fenêtre de dates.

Règle tenue ici : le signal vient d'un **geste humain** (les boutons de
l'onglet « Unified search »). Un modèle ne doit pas pouvoir s'attribuer un 👍 :
c'est la même raison qui interdit un ``confirmed=True`` pour un test de plugin.
Aucun contenu de réponse n'est conservé dans ce journal.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

#: Nom du fichier par défaut, sous ``<données>/optimization/``.
FEEDBACK_FILE_NAME = "search_feedback.jsonl"

#: Avis acceptés.
VERDICTS = ("good", "bad")

#: Nombre d'avis conservés (rotation : les plus anciens partent).
DEFAULT_MAX_RECORDS = 1000

#: Longueur maximale d'un commentaire conservé.
COMMENT_CHARS = 400

_LOCK = threading.Lock()


def _clean_sources(sources: Optional[Iterable[Any]]) -> list[str]:
    """Identifiants de passages ouverts, bornés et uniques."""
    out: list[str] = []
    for item in sources or []:
        value = str(item or "").strip()
        if value and value not in out:
            out.append(value)
    return out[:50]


def record(
    path: str | Path,
    search_id: str,
    verdict: str,
    *,
    opened_sources: Optional[Iterable[Any]] = None,
    comment: str = "",
    profile: str = "",
    max_records: int = DEFAULT_MAX_RECORDS,
) -> dict[str, Any]:
    """Enregistre un avis et rend l'entrée écrite.

    Refuse un ``search_id`` vide (on ne saurait plus à quelle recherche l'avis
    se rapporte) et un verdict hors :data:`VERDICTS`. Un même ``search_id``
    peut recevoir un second avis : le dernier compte, les deux restent dans le
    journal (un changement d'avis est une information, pas une erreur).
    """
    target_id = str(search_id or "").strip()
    if not target_id:
        raise ValueError("`search_id` requis : sans lui l'avis n'est pas rattachable.")
    value = str(verdict or "").strip().lower()
    if value not in VERDICTS:
        raise ValueError(f"verdict attendu : {', '.join(VERDICTS)} (reçu {verdict!r})")
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "search_id": target_id,
        "verdict": value,
        "opened_sources": _clean_sources(opened_sources),
        "comment": " ".join(str(comment or "").split())[:COMMENT_CHARS],
        "profile": str(profile or "").strip()[:40],
    }
    line = json.dumps(entry, ensure_ascii=False)
    journal = Path(path)
    with _LOCK:
        journal.parent.mkdir(parents=True, exist_ok=True)
        try:
            with journal.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            return entry
        try:
            lines = [
                item
                for item in journal.read_text(encoding="utf-8").splitlines()
                if item.strip()
            ]
        except OSError:
            return entry
        if len(lines) > max_records:
            _rewrite(journal, lines[-max_records:])
    return entry


def _rewrite(path: Path, lines: list[str]) -> None:
    """Tronque le journal par fichier temporaire + remplacement atomique."""
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=str(path.parent), delete=False
        ) as handle:
            handle.write("\n".join(lines) + "\n")
            temporary = handle.name
        os.replace(temporary, path)
    except OSError:
        try:
            os.unlink(temporary)  # type: ignore[possibly-undefined]
        except (OSError, UnboundLocalError):
            pass


def load(path: str | Path, limit: int = 0) -> list[dict[str, Any]]:
    """Avis enregistrés, les plus récents d'abord (``limit`` = 0 : tous)."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return []
    entries: list[dict[str, Any]] = []
    for line in reversed(lines):
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            entries.append(item)
        if limit and len(entries) >= limit:
            break
    return entries


def latest(path: str | Path) -> Optional[dict[str, Any]]:
    """Dernier avis enregistré, ou ``None``."""
    entries = load(path, 1)
    return entries[0] if entries else None


def summary(path: str | Path, limit: int = 500) -> dict[str, Any]:
    """Compteurs et taux d'avis, et rapprochement avec les recherches du journal.

    Rend aussi la liste des ``search_id`` mal notés encore absents du banc
    d'essai : ce sont les meilleurs candidats à y entrer (une question réelle
    qui n'a pas été servie vaut mieux qu'un cas inventé).
    """
    entries = load(path, limit)
    good = sum(1 for item in entries if item.get("verdict") == "good")
    bad = sum(1 for item in entries if item.get("verdict") == "bad")
    total = good + bad
    return {
        "entries": total,
        "good": good,
        "bad": bad,
        "ratio": round(good / total, 3) if total else None,
        "with_comment": sum(1 for item in entries if item.get("comment")),
        "with_opened_sources": sum(1 for item in entries if item.get("opened_sources")),
        "by_profile": _by_profile(entries),
        "bad_search_ids": [
            str(item.get("search_id"))
            for item in entries
            if item.get("verdict") == "bad"
        ][:20],
        "journal": str(path),
    }


def _by_profile(entries: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Compteurs par profil (les avis sans profil sont regroupés à part)."""
    out: dict[str, dict[str, int]] = {}
    for item in entries:
        name = str(item.get("profile") or "inconnu")
        bucket = out.setdefault(name, {"good": 0, "bad": 0})
        verdict = str(item.get("verdict") or "")
        if verdict in bucket:
            bucket[verdict] += 1
    return out


def join(
    run_records: Iterable[dict[str, Any]], entries: Iterable[dict[str, Any]]
) -> dict:
    """Croise des recherches (journal) et des avis, par ``search_id``.

    Rend, pour les recherches journalisées, le verdict reçu (le dernier avis
    gagne) — c'est ce qui permet de dire « les recherches notées 👍 ont coûté
    tant d'appels, celles notées 👎 tant ».
    """
    verdicts: dict[str, str] = {}
    for item in reversed(list(entries)):
        sid = str(item.get("search_id") or "")
        if sid and item.get("verdict") in VERDICTS:
            verdicts[sid] = str(item["verdict"])
    joined: list[dict[str, Any]] = []
    counts = {"good": 0, "bad": 0, "sans avis": 0}
    for record in run_records:
        sid = str(record.get("search_id") or "")
        verdict = verdicts.get(sid, "sans avis")
        counts[verdict if verdict in counts else "sans avis"] += 1
        joined.append({**record, "feedback": verdict})
    return {"counts": counts, "searches": joined}


__all__ = [
    "COMMENT_CHARS",
    "DEFAULT_MAX_RECORDS",
    "FEEDBACK_FILE_NAME",
    "VERDICTS",
    "join",
    "latest",
    "load",
    "record",
    "summary",
]
