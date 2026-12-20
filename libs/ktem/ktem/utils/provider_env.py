"""Clés et URL de base des fournisseurs : une seule lecture de l'environnement.

``flowsettings`` lit ses clés avec ``decouple.config`` : une variable
d'environnement **ou** une ligne du fichier ``.env`` (l'application ne
l'exporte pas dans ``os.environ``). Deux autres surfaces lisent les mêmes clés :

- le pont « Settings → Provider settings » → pool (``llms/provider_bridge``),
  qui construit la spec de chaque modèle ajouté ;
- le pont de recherche (``brained_search_bridge._provider_client``), qui
  construit le client d'un repli.

Les deux doivent voir exactement les mêmes valeurs, d'où ce module unique :
:func:`provider_environment` complète ``os.environ`` avec les valeurs ``.env``
des variables que le catalogue nomme (``<ID>_API_KEY`` et ``<ID>_API_BASE``), et
:func:`provider_catalog` rend le catalogue résolu avec cet environnement (donc
``configured`` et ``base_url`` à jour).
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

from brained_search.llm_providers import load_providers
from decouple import config


def provider_environment(environ: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Environnement effectif des fournisseurs (``os.environ`` + ``.env``).

    Seules les variables nommées par le catalogue sont complétées : une clé
    (``api_key_env``) et une URL de base (``base_url_env``, ``<ID>_API_BASE``).
    Une variable déjà posée dans l'environnement l'emporte et n'est jamais
    écrasée par le fichier.

    Args:
        environ: environnement de départ (défaut : ``os.environ``) — les tests
            passent une copie sans toucher au processus.

    Returns:
        Le dictionnaire complété (les valeurs ne sont jamais journalisées).
    """
    env = dict(os.environ if environ is None else environ)
    try:
        known = load_providers(environ={})
    except Exception:  # noqa: BLE001 - sans catalogue, l'environnement suffit
        return env
    for name in _catalog_variable_names(known):
        if env.get(name):
            continue
        value = config(name, default="")
        if value:
            env[name] = str(value)
    return env


def provider_catalog(
    environ: Optional[Mapping[str, str]] = None,
) -> dict[str, dict]:
    """Catalogue résolu (catalogue du code ← ``providers.json`` ← environnement).

    ``configured`` reflète la présence réelle de la clé, ``base_url`` la
    surcharge d'environnement éventuelle (``<ID>_API_BASE``).
    """
    env = provider_environment() if environ is None else environ
    return load_providers(environ=env)


def _catalog_variable_names(entries: Mapping[str, Mapping[str, object]]) -> list[str]:
    """Variables d'environnement que le catalogue sait lire, sans doublon."""
    names: list[str] = []
    for provider_id, entry in entries.items():
        for key in ("api_key_env", "base_url_env"):
            name = str(entry.get(key) or "").strip()
            if name and name not in names:
                names.append(name)
        # ``base_url_env`` n'est posé que par ``_resolve_entry`` ; on le
        # recalcule par sécurité pour un catalogue construit à la main.
        fallback = f"{str(provider_id).upper()}_API_BASE"
        if fallback not in names:
            names.append(fallback)
    return names


__all__ = ["provider_catalog", "provider_environment"]
