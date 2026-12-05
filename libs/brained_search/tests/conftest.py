"""Garde-fous communs des tests de ``brained_search``.

Deux APIs scientifiques sont désormais interrogées directement (OpenAlex,
4.md §4.35 ; Semantic Scholar, §4.36). Un test qui atteint une catégorie
scientifique les appellerait pour de vrai : lent, dépendant du réseau, et
flaky (Semantic Scholar répond ``429`` presque en continu sans clé). Les tests
les **désactivent donc par défaut** — un test qui veut les voir tourner
construit sa configuration avec ``openalex_enabled=True`` /
``semantic_scholar_enabled=True``, ou remplace la classe du fournisseur.
"""

from __future__ import annotations

import os
from unittest import mock

import pytest

from brained_search.providers import semanticscholar


@pytest.fixture(autouse=True)
def _no_external_science_apis():
    """Aucun test ne part vers OpenAlex ni Semantic Scholar par défaut."""
    with mock.patch.dict(
        os.environ,
        {
            "BRAINED_OPENALEX_ENABLED": "false",
            "BRAINED_SEMANTIC_SCHOLAR_ENABLED": "false",
        },
    ):
        # le cooldown est porté par le module : une réponse 429 d'un test ne doit
        # pas suivre le suivant
        semanticscholar.reset_cooldown()
        yield
        semanticscholar.reset_cooldown()
