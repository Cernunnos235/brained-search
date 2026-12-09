"""Plugin de pipeline « parallel_search » : extraits web du MCP public Parallel.

Cible ``llm1``, profil ``balanced`` (``brained_search``) : les extraits
deviennent des passages ``plugin`` versés au corpus **avant** la fusion — la
déduplication quasi-exacte du pipeline les rapproche des passages Web, puis
sum_LLM les synthétise. Ils sont confinés en
``<web_source plugin="parallel_search" …>`` comme toute donnée externe, avec
la ``date`` de publication en indice de fraîcheur quand Parallel la donne.

Aucun réseau propre : le service ``services.parallel_search`` est la voie
étroite (endpoint Parallel figé, outil ``web_search`` seul, un appel par
recherche, aucune relance sur 429). Sur erreur (limite de débit, délai,
réponse mal formée), le runtime la rapporte dans ``partial_errors`` (stage
``plugin:parallel_search``) et la recherche continue avec les autres sources.

N'ajoutez pas le profil ``fast`` : la réponse rapide de Parallel est servie par
le plugin jumeau ``parallel_fast`` (cible ``output``) sous forme de bloc
séparé, hors plafond de passages — des profils qui se chevaucheraient
appelleraient Parallel deux fois par recherche.
"""

from __future__ import annotations

from brained_search.search_plugins import PluginOutput, PluginPassage


class Plugin:
    # Le manifeste et config.toml font foi ; ces attributs ne sont que des
    # valeurs de repli quand un champ y est absent.
    name = "parallel_search"
    target = "llm1"
    uses = "both"
    max_results = 10
    profiles = ["balanced"]
    local = False
    timeout_s = 15.0

    def __init__(self, services=None):
        self.services = services

    async def search(self, ctx):
        service = getattr(self.services, "parallel_search", None)
        if service is None:
            raise RuntimeError(
                "service parallel_search absent : ce plugin ne vit que dans "
                "le runtime (recherche ou outil MCP de plugin)"
            )
        items = await service(
            ctx.brief,
            ctx.keyword_sets,
            timeout_s=ctx.timeout_s,
            max_results=self.max_results,
        )
        passages = [
            PluginPassage(
                text=item["text"],
                source=item["url"],
                title=item["title"],
                url=item["url"],
                date=item["date"],
            )
            for item in items
        ]
        return PluginOutput(passages=passages)
