"""Compteurs d'appels aux fournisseurs, en mémoire et sans secret.

Les fournisseurs facturés (Decodo, ReefAPI, Keenable, Bright Data, AnySearch)
ne publient aucun compteur local : sans mesure, arbitrer le rappel contre le
coût est impossible — c'est exactement ce que l'agent d'optimisation doit
pouvoir faire. Ce module tient donc le seul compteur qui manquait : un appel
par fournisseur, sa durée et son issue.

Le comptage est posé une seule fois, dans
:meth:`brained_search.providers.base.SearchProvider.__init_subclass__` : toute
sous-classe qui définit ``search`` est comptée, y compris un fournisseur de
plugin. Aucune valeur secrète n'y entre : le fournisseur est nommé par son
attribut ``name``, jamais par sa clé.

Les compteurs sont **du processus** : ils repartent à zéro au redémarrage. Un
run d'optimisation les lit par différence (avant/après), ce qui suffit à
attribuer un coût à une recherche.
"""

from __future__ import annotations

import functools
import inspect
import threading
import time
from typing import Any, Callable

#: Nombre de fournisseurs distincts gardés en mémoire (borne de sécurité : un
#: plugin qui se renomme à chaque appel ne doit pas faire grossir le dict).
MAX_PROVIDERS = 64

_lock = threading.Lock()
_calls: dict[str, dict[str, Any]] = {}


def _empty() -> dict[str, Any]:
    return {"calls": 0, "errors": 0, "duration_s": 0.0, "last_at": ""}


def note_call(provider: str, *, ok: bool = True, duration_s: float = 0.0) -> None:
    """Compte un appel à ``provider`` (nom du fournisseur, jamais sa clé)."""
    name = str(provider or "").strip() or "unknown"
    with _lock:
        entry = _calls.setdefault(name, _empty())
        if entry["calls"] == 0 and len(_calls) > MAX_PROVIDERS:
            _calls.pop(name, None)
            return
        entry["calls"] += 1
        if not ok:
            entry["errors"] += 1
        entry["duration_s"] = round(entry["duration_s"] + max(0.0, duration_s), 3)
        entry["last_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def snapshot() -> dict[str, dict[str, Any]]:
    """Copie des compteurs : ``{fournisseur: {calls, errors, duration_s, last_at}}``."""
    with _lock:
        return {name: dict(entry) for name, entry in _calls.items()}


def reset() -> None:
    """Remet les compteurs à zéro (tests, ou début d'un run mesuré)."""
    with _lock:
        _calls.clear()


def delta(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> dict:
    """Écart entre deux :func:`snapshot` : les appels faits **entre** les deux.

    Les fournisseurs absents de ``before`` comptent pour leur total ; ceux qui
    n'ont pas bougé ne sortent que s'ils ont réellement été appelés.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, entry in (after or {}).items():
        previous = (before or {}).get(name) or {}
        calls = int(entry.get("calls", 0)) - int(previous.get("calls", 0))
        if calls <= 0:
            continue
        errors = int(entry.get("errors", 0)) - int(previous.get("errors", 0))
        duration = float(entry.get("duration_s", 0.0)) - float(
            previous.get("duration_s", 0.0)
        )
        out[name] = {
            "calls": calls,
            "errors": max(0, errors),
            "duration_s": round(max(0.0, duration), 3),
        }
    return out


def counted(name: str, method: Callable) -> Callable:
    """Enveloppe une méthode de fournisseur pour compter ses appels.

    Un fournisseur synchrone et un fournisseur asynchrone sont tous deux
    acceptés ; l'échec est compté puis relancé tel quel (le compteur ne change
    jamais le comportement).
    """

    def _label(self) -> str:
        return str(getattr(self, "name", "") or name or "unknown")

    if inspect.iscoroutinefunction(method):

        @functools.wraps(method)
        async def async_wrapper(*args, **kwargs):
            provider = _label(args[0]) if args else name
            started = time.monotonic()
            try:
                result = await method(*args, **kwargs)
            except BaseException:
                note_call(provider, ok=False, duration_s=time.monotonic() - started)
                raise
            note_call(provider, ok=True, duration_s=time.monotonic() - started)
            return result

        async_wrapper.__counted__ = True  # type: ignore[attr-defined]
        return async_wrapper

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        provider = _label(args[0]) if args else name
        started = time.monotonic()
        try:
            result = method(*args, **kwargs)
        except BaseException:
            note_call(provider, ok=False, duration_s=time.monotonic() - started)
            raise
        note_call(provider, ok=True, duration_s=time.monotonic() - started)
        return result

    wrapper.__counted__ = True  # type: ignore[attr-defined]
    return wrapper


__all__ = [
    "MAX_PROVIDERS",
    "counted",
    "delta",
    "note_call",
    "reset",
    "snapshot",
]
