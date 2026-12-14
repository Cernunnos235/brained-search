"""Exécution d'un test de plugin dans un **sous-processus** isolé.

Tester un plugin, c'est importer et exécuter du code que personne n'a relu
ligne à ligne. Ce module déplace cette exécution hors du processus de
l'application, avec quatre limites vérifiables :

- **environnement vidé** : l'enfant ne reçoit ni clé d'API, ni ``.env``, ni
  variable ``BRAINED_*`` — seulement de quoi démarrer un interpréteur, et un
  ``HOME`` temporaire ;
- **réseau coupé** : les connexions sortantes et la résolution de noms sont
  refusées, sauf si le manifeste du plugin déclare ``network: true`` (les
  gabarits ``fetch`` et les plugins créés depuis une URL le déclarent : ils
  lisent des pages par ``services.fetch_url``), ou si l'appelant demande une
  autorisation **ponctuelle** (``allow_network``, accord humain à usage
  unique : le réseau est alors ouvert **pour ce test seulement**, sans
  toucher au ``manifest.json``) ;
- **aucun processus enfant** : ``os.system``, ``os.popen``, ``os.exec*`` et
  ``subprocess.Popen`` sont refusés ;
- **délai réel** : le processus est tué au-delà du délai ; l'attente
  abandonnée n'est plus seulement une attente abandonnée, le code s'arrête ;
- **sorties bornées** : la réponse JSON de l'enfant est lue avec un plafond,
  et le rapport du plugin est déjà borné par :func:`run_plugin_once`.

L'enfant rend le **même rapport** que le chemin en processus
(``run_plugin_once``) et y ajoute un bloc ``sandbox`` : l'appelant n'a pas deux
formats de résultat à connaître.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Optional

#: Taille maximale de la réponse JSON de l'enfant (octets).
MAX_CHILD_OUTPUT_BYTES = 200_000

#: Marge ajoutée au délai du plugin avant de tuer le processus (secondes).
#: Elle couvre le démarrage de l'interpréteur, pas le travail du plugin.
KILL_MARGIN_S = 3.0

#: Longueur maximale de la sortie d'erreur reprise dans le rapport.
MAX_STDERR_CHARS = 600

#: Variables d'environnement transmises à l'enfant : rien qui porte un secret
#: ou une configuration d'application. ``PATH`` sert à l'interpréteur,
#: ``SYSTEMROOT``/``USERPROFILE`` à Windows, le reste à l'encodage.
_KEEP_ENV = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SYSTEMROOT",
    "COMSPEC",
    "USERPROFILE",
)

#: Programme de l'enfant : l'interpréteur courant, isolé des variables
#: ``PYTHON*`` (``-I``), avec un amorçage minimal qui lit une requête JSON sur
#: l'entrée standard et écrit un rapport JSON sur la sortie standard.
_BOOTSTRAP = """
import json, sys
request = json.loads(sys.stdin.read() or "{}")
for entry in reversed(request.get("sys_path") or []):
    if entry and entry not in sys.path:
        sys.path.insert(0, entry)
from brained_search.search_plugins.sandbox import run_in_child
report = run_in_child(request)
text = json.dumps(report, ensure_ascii=False, default=str)
limit = int(request.get("max_bytes") or 0)
if limit and len(text) > limit:
    text = json.dumps(
        {
            "ok": False,
            "name": request.get("name"),
            "errors": ["sortie du bac à sable démesurée : rapport tronqué"],
            "output": None,
            "truncated": True,
            "sandbox": {"isolated": True, "output_truncated": True},
        },
        ensure_ascii=False,
    )
sys.stdout.write(text)
"""


def minimal_environment(home: Optional[str] = None) -> dict[str, str]:
    """Environnement de l'enfant : ni secret, ni configuration d'application.

    ``HOME`` (et ``TMPDIR``) pointent vers un dossier temporaire dédié : un
    plugin n'a donc aucun chemin personnel à lire, même par accident.
    """
    env = {name: os.environ[name] for name in _KEEP_ENV if os.environ.get(name)}
    if home:
        env["HOME"] = home
        env["TMPDIR"] = home
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _manifest_declares_network(root: str | Path | None, name: str) -> bool:
    """Vrai si le manifeste effectif du plugin déclare ``network: true``."""
    from . import storage

    try:
        entry = storage.describe_plugin(root, name)
    except Exception:  # noqa: BLE001 - un manifeste illisible coupe le réseau
        return False
    return bool((entry or {}).get("network"))


def _error_report(name: str, message: str, **extra: Any) -> dict[str, Any]:
    """Rapport d'échec au même format que :func:`run_plugin_once`."""
    return {
        "ok": False,
        "name": str(name or ""),
        "target": None,
        "uses": None,
        "duration_ms": 0.0,
        "output": None,
        "errors": [message],
        "warnings": [],
        "counts": {"hits": 0, "passages": 0, "documents": 0, "data": False},
        "truncated": False,
        **extra,
    }


def run_isolated(
    name: str,
    root: str | Path | None = None,
    brief: str = "",
    keyword_sets: Optional[Iterable[Iterable[str]]] = None,
    languages: Optional[Iterable[str]] = None,
    timeout_s: float | None = 5.0,
    include_disabled: bool = True,
    allow_network: bool = False,
) -> dict[str, Any]:
    """Exécute un plugin une fois dans un sous-processus isolé.

    Rend le rapport de :func:`~brained_search.search_plugins.loader.
    run_plugin_once` enrichi d'un bloc ``sandbox`` (``isolated``, ``network``,
    ``killed``, ``exit_code``). **Aucune exception ne sort** : un enfant qui ne
    démarre pas, qui dépasse le délai ou qui rend un JSON illisible devient un
    rapport en échec avec sa raison.

    ``timeout_s`` est le délai **du plugin** ; le processus est tué
    :data:`KILL_MARGIN_S` secondes après. Un plugin qui bloque en C ou ignore
    son délai est donc réellement arrêté.

    ``allow_network`` autorise le réseau **pour ce test seulement** (accord
    humain à usage unique) quand le manifeste ne le déclare pas : la permission
    réseau effective vaut ``_manifest_declares_network(...) or allow_network``.
    Le ``manifest.json`` n'est jamais modifié, la création de sous-processus
    reste interdite et l'environnement reste vidé — ``allow_network`` n'ouvre
    que les connexions sortantes du processus enfant.
    """
    from .plugin_policy import clamp_timeout

    started = time.monotonic()
    limit = clamp_timeout(timeout_s, 5.0, 60.0)
    declared = _manifest_declares_network(root, name)
    network = bool(declared or allow_network)
    granted = bool(allow_network) and not declared
    # La raison effective, rendue telle quelle dans le bloc ``sandbox`` :
    # ``declared`` (manifeste), ``granted`` (autorisation ponctuelle humaine)
    # ou ``blocked``. Les deux valeurs historiques sont préservées.
    network_reason = "declared" if declared else ("granted" if granted else "blocked")
    request = {
        "name": str(name or ""),
        "root": str(root) if root is not None else None,
        "brief": str(brief or ""),
        "keyword_sets": [
            [str(term) for term in terms] for terms in (keyword_sets or [])
        ],
        "languages": [str(code) for code in (languages or [])],
        "timeout_s": limit,
        "include_disabled": bool(include_disabled),
        "network": network,
        "sys_path": [entry for entry in sys.path if entry],
        "max_bytes": MAX_CHILD_OUTPUT_BYTES,
    }
    command = [sys.executable, "-I", "-c", _BOOTSTRAP]
    workdir = tempfile.mkdtemp(prefix="brained-plugin-sandbox-")
    environment = minimal_environment(workdir)
    try:
        process = subprocess.Popen(  # noqa: S603 - l'interpréteur courant
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workdir,
            env=environment,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        return _error_report(
            name,
            f"bac à sable indisponible : {type(exc).__name__}: {exc}",
            duration_ms=round((time.monotonic() - started) * 1000.0, 1),
            sandbox={
                "isolated": False,
                "network": network_reason,
                "killed": False,
                "exit_code": None,
            },
        )

    killed = False
    try:
        stdout, stderr = process.communicate(
            json.dumps(request, ensure_ascii=False), timeout=limit + KILL_MARGIN_S
        )
    except subprocess.TimeoutExpired:
        killed = True
        process.kill()
        stdout, stderr = process.communicate()
    elapsed = round((time.monotonic() - started) * 1000.0, 1)
    sandbox = {
        "isolated": True,
        "network": network_reason,
        "environment": "epure",
        "killed": killed,
        "exit_code": process.returncode,
        "child_ms": elapsed,
    }
    if killed:
        return _error_report(
            name,
            f"délai dépassé ({limit:g} s) : le processus du plugin a été tué",
            duration_ms=elapsed,
            sandbox=sandbox,
        )
    text = (stdout or "")[:MAX_CHILD_OUTPUT_BYTES]
    try:
        report = json.loads(text)
    except ValueError:
        detail = " ".join(str(stderr or "").split())[:MAX_STDERR_CHARS]
        return _error_report(
            name,
            f"rapport du bac à sable illisible (code {process.returncode})"
            + (f" : {detail}" if detail else ""),
            duration_ms=elapsed,
            sandbox=sandbox,
        )
    if not isinstance(report, dict):
        return _error_report(
            name,
            "rapport du bac à sable invalide (objet JSON attendu)",
            duration_ms=elapsed,
            sandbox=sandbox,
        )
    duration = report.get("duration_ms")
    # le bloc de l'enfant (ce qu'il a effectivement bloqué) est conservé, mais
    # les faits mesurés par le parent — isolé, réseau, tué, code de sortie —
    # font foi : c'est le parent qui a lancé et arrêté le processus.
    child_sandbox = report.get("sandbox")
    report["sandbox"] = {
        **(child_sandbox if isinstance(child_sandbox, dict) else {}),
        **sandbox,
    }
    if not isinstance(duration, (int, float)):
        report["duration_ms"] = elapsed
    return report


# ---------------------------------------------------------------------------
# Côté enfant : la seule fonction importée par l'amorçage
# ---------------------------------------------------------------------------
def _refuse(message: str):
    """Fonction de refus : même signature que ce qu'elle remplace."""

    def denied(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(message)

    return denied


def seal(network: bool = False) -> dict[str, Any]:
    """Ferme réseau et processus dans le processus courant (l'enfant).

    Appelé **avant** l'import du plugin, donc avant tout code de plugin. Rend
    la liste de ce qui a été bloqué, pour que le rapport le dise.
    """
    import socket

    blocked: list[str] = []
    if not network:
        message = (
            "réseau coupé : le manifeste du plugin ne déclare pas "
            "`network: true` (test isolé)"
        )
        socket.socket.connect = _refuse(message)  # type: ignore[method-assign]
        socket.socket.connect_ex = _refuse(message)  # type: ignore[method-assign]
        socket.create_connection = _refuse(message)  # type: ignore[assignment]
        socket.getaddrinfo = _refuse(message)  # type: ignore[assignment]
        blocked.append("network")
    process_message = "exécution de processus interdite pendant un test de plugin"
    os.system = _refuse(process_message)  # type: ignore[assignment]
    os.popen = _refuse(process_message)  # type: ignore[assignment]
    for attr in ("execv", "execve", "execvp", "execvpe", "spawnv", "spawnve"):
        if hasattr(os, attr):
            setattr(os, attr, _refuse(process_message))
    # ``Popen`` est une classe : l'affectation directe est refusée par le
    # vérificateur de types, pas par Python — ``setattr`` dit la même chose.
    setattr(subprocess, "Popen", _refuse(process_message))  # noqa: B010
    blocked.append("subprocess")
    return {"blocked": blocked, "network": bool(network)}


def run_in_child(request: dict[str, Any]) -> dict[str, Any]:
    """Exécute le plugin demandé dans le processus enfant et rend le rapport.

    Le plugin est chargé par le chemin normal (``run_plugin_once``) : mêmes
    bornes, même troncature, même validation de sortie. Les services sont
    **reconstruits** ici (``fetch_url`` par défaut) : aucun objet de
    l'application, donc aucune clé, ne traverse la frontière du processus.
    """
    from .loader import run_plugin_once

    # l'import du chargeur doit précéder le scellement : il tire la pile HTTP
    # et Pydantic, qui ont besoin du réseau *au chargement* pour rien du tout
    sandbox = seal(network=bool(request.get("network")))
    report = run_plugin_once(
        name=str(request.get("name") or ""),
        root=request.get("root") or None,
        brief=str(request.get("brief") or ""),
        keyword_sets=request.get("keyword_sets") or [],
        languages=request.get("languages") or [],
        services=None,
        timeout_s=request.get("timeout_s"),
        include_disabled=bool(request.get("include_disabled", True)),
    )
    report["sandbox"] = sandbox
    return report


__all__ = [
    "KILL_MARGIN_S",
    "MAX_CHILD_OUTPUT_BYTES",
    "MAX_STDERR_CHARS",
    "minimal_environment",
    "run_in_child",
    "run_isolated",
    "seal",
]
