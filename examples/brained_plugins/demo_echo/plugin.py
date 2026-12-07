"""Plugin de pipeline d'exemple : ne fait aucun réseau, ne lit aucun secret.

Un plugin de pipeline est une **étape** du pipeline, pas un fournisseur Web.
Il reçoit un ``PluginContext`` et rend un ``PluginOutput`` destiné à **une
seule** cible, déclarée par ``target`` :

- ``llm2``   : ``hits`` (URL candidates pour la présélection / le plan) ;
- ``scraper``: ``hits`` (pages à lire ; le scraping garde ses garde-fous) ;
- ``llm1``   : ``passages`` et/ou ``documents`` (texte déjà extrait ; le
               découpage en passages reste fait par l'orchestrateur) ;
- ``output`` : ``data`` (dictionnaire libre, rendu dans
               ``SearchResult.plugin_results`` — jamais dans ``answer``).

Cet exemple choisit ``output`` parce qu'il est sans effet de bord : il renvoie
un petit **résultat de recherche** déterministe (titre, résumé, pistes issues
des mots-clés), présenté dans ``SearchResult.plugin_results`` à côté de la
réponse — jamais mélangé à ``answer``.
Une sortie ne mélange jamais deux familles (``hits`` / ``passages-documents``
/ ``data``).
"""

from __future__ import annotations

from brained_search.search_plugins import PluginOutput


class Plugin:
    # Le manifeste et config.toml font foi ; ces attributs ne sont que des
    # valeurs de repli quand un champ y est absent.
    name = "demo_echo"
    target = "output"
    uses = "both"
    max_results = 5
    profiles = ["balanced", "extended"]
    local = False

    def __init__(self, services=None):
        # ``services.config`` reprend les paramètres libres de config.toml
        # (dont « prefix »). Rien de cette configuration n'est journalisé.
        self.services = services

    async def search(self, ctx):
        config = getattr(self.services, "config", {}) or {}
        prefix = str(config.get("prefix", "demo_echo"))
        # ``data`` porte un **résultat de recherche** exploitable (titre,
        # résumé, pistes), pas les compteurs de fonctionnement du plugin :
        # ceux-ci restent dans la trace et les erreurs du pipeline.
        items = [
            {
                "title": f"{prefix} : {' / '.join(terms)}",
                "snippet": f"Piste de recherche : {' '.join(terms)}",
            }
            for terms in ctx.keyword_sets[: self.max_results]
        ]
        return PluginOutput(
            data={
                "title": f"{prefix} — écho de la recherche",
                "summary": f"Note de démonstration pour : {ctx.brief}",
                "items": items,
            }
        )
