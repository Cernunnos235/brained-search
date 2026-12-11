"""Garde-fous communs des tests de ``brained_search``.

Les API gratuites sont interrogées directement (OpenAlex, 4.md §4.35 ;
Semantic Scholar, §4.36 ; HAL, arXiv, Crossref et DBLP, §4.38 ; Stack Exchange,
GitHub, HN Algolia, GDELT et Keenable, §4.39), et Unpaywall résout les DOI
(§4.38). Un test qui atteint une catégorie scientifique, ``it``, ``coding``,
``news`` ou ``geopolitics`` les appellerait pour de vrai : lent, dépendant du
réseau, et flaky (Semantic Scholar répond ``429`` presque en continu sans clé,
DBLP demande une requête par seconde, GDELT une toutes les cinq). Les tests les
**désactivent donc par défaut** — un test qui veut les voir tourner construit sa
configuration avec ``openalex_enabled=True`` / ``keenable_enabled=True``… ou
remplace la classe du fournisseur.
"""

from __future__ import annotations

import os
from unittest import mock

import pytest
from brained_search.providers import gdelt, semanticscholar, stackexchange


@pytest.fixture(autouse=True)
def _no_pipeline_plugins_from_env():
    """Aucun plugin de pipeline de l'environnement ne fuit d'un test à l'autre.

    Le chargeur lit ``BRAINED_PIPELINE_PLUGINS`` et
    ``BRAINED_PIPELINE_PLUGINS_DIR`` : une variable posée par le shell, un
    ``.env`` ou un test précédent ferait charger de vrais plugins dans des tests
    qui n'en veulent pas. Les deux sont donc vidées pour chaque test ; un test
    qui veut des plugins les déclare lui-même (``mock.patch.dict``), et son
    patch — posé **après** cette fixture — l'emporte, puis est défait avant le
    rétablissement final.
    """
    with mock.patch.dict(
        os.environ,
        {"BRAINED_PIPELINE_PLUGINS": "", "BRAINED_PIPELINE_PLUGINS_DIR": ""},
    ):
        yield


@pytest.fixture(autouse=True)
def _no_external_apis():
    """Aucun test ne part vers une API externe par défaut."""
    with mock.patch.dict(
        os.environ,
        {
            "BRAINED_OPENALEX_ENABLED": "false",
            "BRAINED_SEMANTIC_SCHOLAR_ENABLED": "false",
            "BRAINED_HAL_ENABLED": "false",
            "BRAINED_ARXIV_ENABLED": "false",
            "BRAINED_CROSSREF_ENABLED": "false",
            "BRAINED_DBLP_ENABLED": "false",
            "BRAINED_UNPAYWALL_ENABLED": "false",
            "BRAINED_STACKEXCHANGE_ENABLED": "false",
            "BRAINED_GITHUB_ENABLED": "false",
            "BRAINED_HACKERNEWS_ENABLED": "false",
            "BRAINED_GDELT_ENABLED": "false",
            "BRAINED_KEENABLE_ENABLED": "false",
            # Parallel (4.md §4.43) : fournisseur Web **sans clé**, donc actif
            # par défaut — un test du chemin Web ouvrirait à chaque fois une
            # session MCP vers mcp.parallel.ai. Coupé ici ; un test qui veut le
            # voir tourner construit sa configuration avec
            # ``parallel_enabled=True`` ou remplace ``parallel_provider``.
            "BRAINED_PARALLEL_ENABLED": "false",
        },
    ):
        # les veilles et créneaux sont portés par les modules : une réponse 429
        # ou un appel d'un test ne doit pas suivre le suivant
        semanticscholar.reset_cooldown()
        stackexchange.reset_cooldown()
        gdelt.reset_throttle()
        yield
        semanticscholar.reset_cooldown()
        stackexchange.reset_cooldown()
        gdelt.reset_throttle()
