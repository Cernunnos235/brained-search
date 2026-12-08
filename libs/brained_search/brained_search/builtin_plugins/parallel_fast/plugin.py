"""Plugin de pipeline « parallel_fast » : bloc Parallel de ``fast_search``.

Cible ``output``, profil ``fast`` (``fast_search``) : la réponse de Parallel
vient **en plus** de la réponse habituelle, dans le bloc séparé
``plugin_results["parallel_fast"]`` — jamais fusionnée aux passages, jamais
soumise au plafond ni au reranking, jamais synthétisée. C'est à l'appelant de
présenter le bloc à côté des passages.

Aucun réseau propre : le service ``services.parallel_search`` est la voie
étroite (endpoint Parallel figé, outil ``web_search`` seul, un appel par
recherche, aucune relance sur 429). Sur erreur (limite de débit, délai,
réponse mal formée), le runtime la rapporte dans ``partial_errors`` (stage
``plugin:parallel_fast``) et la recherche continue avec ses sources.

N'ajoutez pas d'autres profils : la synthèse Parallel (``brained_search``)
est servie par le plugin jumeau ``parallel_search`` (cible ``llm1``), dont
les passages rejoignent le corpus de sum_LLM — des profils qui se
chevaucheraient appelleraient Parallel deux fois par recherche.
"""

from __future__ import annotations

from brained_search.search_plugins import PluginOutput


class Plugin:
    # Le manifeste et config.toml font foi ; ces attributs ne sont que des
    # valeurs de repli quand un champ y est absent.
    name = "parallel_fast"
    target = "output"
    uses = "both"
    max_results = 10
    profiles = ["fast"]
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
        if not items:
            # rien trouvé : pas de bloc vide dans ``plugin_results`` — la trace
            # des providers suffit à dire que Parallel a été interrogé
            return PluginOutput()
        return PluginOutput(
            data={
                "title": "Parallel — extraits web (MCP sans inscription)",
                "summary": f"web_search parallel.ai pour : {ctx.brief}".strip()[:400],
                "items": [
                    {
                        "title": item["title"],
                        "url": item["url"],
                        "date": item["date"],
                        "text": item["text"],
                    }
                    for item in items
                ],
            }
        )
