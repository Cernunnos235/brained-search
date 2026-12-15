"""Cascade « primaire -> replis » des modèles sum_LLM / sel_LLM.

Un seul endroit pour la politique d'exécution de la chaîne : le pont ktem
(``brained_search_bridge._llm_callable``) et le serveur MCP autonome
(``mcp_server._with_fallbacks``) en construisent une, l'orchestrateur ne voit
qu'un appelable ``prompt -> str``.

Deux réglages se répondent :

- **chaque tentative est plafonnée** (``BRAINED_LLM_ATTEMPT_TIMEOUT_S``, 15 s) :
  un modèle lent ou saturé ne consomme pas la part des suivants ;
- **l'enveloppe de l'appel s'allonge de ce même pas par repli disponible**
  (:meth:`~brained_search.orchestrator.UnifiedSearchOrchestrator._llm_budget`) :
  sans elle, le budget sel_LLM de 15 s ne laissait jamais sa chance au premier
  repli.

Sans le premier point, trois modèles à 30 s consommaient les 60 s de la
synthèse avant qu'un seul ne réponde : la deadline était mangée et l'appel
ressemblait à un bug silencieux.

L'appel est **asynchrone** : ``asyncio.wait_for`` annule la tentative en cours
(les clients HTTP ferment alors leur connexion). Un appelable synchrone (un
modèle du pool ktem) tourne dans :data:`LLM_POOL` : la tentative est
abandonnée à l'expiration et le thread termine sa requête en arrière-plan,
borné par son propre timeout client.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import inspect
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from .config import DEFAULT_LLM_ATTEMPT_TIMEOUT_S, _env_float, _env_int

logger = logging.getLogger(__name__)

# Pool dédié aux LLM **synchrones** : distinct de l'executor par défaut, que
# ``asyncio.run`` attend à son arrêt. Une tentative abandonnée (délai, repli
# suivant) libère l'appelant mais occupe encore un thread : le pool borne donc
# ce coût et se vide de lui-même au fil des appels suivants.
LLM_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=max(1, _env_int("LLM_SYNC_WORKERS", 4)),
    thread_name_prefix="brained-llm",
)


def attempts_of(llm) -> int:
    """Nombre de modèles qu'un appel de ``llm`` peut essayer.

    Un appelable simple (pas une cascade) vaut une tentative : c'est la seule
    différence dont l'orchestrateur a besoin pour dimensionner l'enveloppe.
    """
    return max(1, int(getattr(llm, "attempts", 1) or 1))


def is_async_callable(fn) -> bool:
    """Vrai pour une coroutine *ou* un objet dont ``__call__`` est une coroutine.

    ``inspect.iscoroutinefunction`` ne voit pas le second cas : une cascade ou
    un client HTTP encapsulé dans un objet serait alors exécuté dans un thread
    et rendrait une coroutine jamais attendue.
    """
    if inspect.iscoroutinefunction(fn):
        return True
    return inspect.iscoroutinefunction(getattr(fn, "__call__", None))


async def _invoke(
    fn: Callable[..., object], prompt: str, overrides: Optional[dict] = None
) -> str:
    """Appelle une étape : coroutine attendue, appelable synchrone dans le pool.

    Une étape rend une ``str`` par contrat (le pont ktem y ajoute l'extraction
    de ``llm(prompt).text``). ``overrides`` sont les réglages de génération de
    l'appel ; une étape les reçoit en arguments nommés (``**overrides``) et
    décide quoi en faire (le pont ktem les passe au modèle, le serveur
    autonome les fusionne dans son corps JSON).
    """
    params = overrides or {}
    if is_async_callable(fn):
        return await fn(prompt, **params)
    loop = asyncio.get_running_loop()
    call = functools.partial(fn, prompt, **params)
    return await loop.run_in_executor(LLM_POOL, call)


@dataclass
class LLMCascade:
    """Chaîne de modèles : le premier qui répond gagne, une tentative bornée chacun.

    ``steps`` porte des couples ``(libellé, appelable)`` ; le libellé sert aux
    journaux et à la trace (« modèle or-nvidia/nemotron-3.5-super-vl:free en échec … »).

    ``generation`` porte les réglages du preset (``reasoning_effort``,
    ``max_tokens``…) : ils partent avec **chaque** tentative, donc aussi vers un
    repli — sans quoi le repli répondrait avec d'autres paramètres que le modèle
    demandé. Un appel peut les remplacer ponctuellement (``**overrides``).
    """

    steps: list[tuple[str, Callable[..., object]]] = field(default_factory=list)
    attempt_timeout_s: float = field(
        default_factory=lambda: _env_float(
            "LLM_ATTEMPT_TIMEOUT_S", DEFAULT_LLM_ATTEMPT_TIMEOUT_S
        )
    )
    generation: dict = field(default_factory=dict)
    #: Température réservée à l'appel de **présélection** (champ ``temperature``
    #: du preset, voir ``llm2.SelLLMSettings``). Elle ne part pas avec
    #: ``generation`` : le plan de recherche et les variantes de requêtes ne la
    #: reçoivent pas. ``llm2.select_urls`` la relit ici et la passe en override
    #: de son seul appel.
    selection_temperature: Optional[float] = None

    @property
    def attempts(self) -> int:
        """Nombre de modèles que la chaîne peut essayer."""
        return len(self.steps)

    def labels(self) -> list[str]:
        """Libellés des modèles, dans l'ordre d'essai."""
        return [label for label, _ in self.steps]

    async def __call__(
        self,
        prompt: str,
        attempt_timeout_s: Optional[float] = None,
        max_attempts: Optional[int] = None,
        **overrides,
    ) -> str:
        """Essaie chaque modèle dans l'ordre ; lève la dernière erreur.

        ``attempt_timeout_s`` remplace le plafond par défaut pour cet appel :
        le plan de recherche, par exemple, laisse son budget entier à chaque
        modèle au lieu de le découper en tentatives de 15 s.

        ``max_attempts`` borne le nombre de modèles essayés pour cet appel : la
        présélection passe ``1`` (un 429, un délai ou une réponse vide ne
        déclenche pas un second modèle, les règles finissent la sélection).

        ``overrides`` remplacent ponctuellement les réglages de génération
        (``{**self.generation, **overrides}``) : la présélection demande 60
        jetons et une température nulle sans toucher aux autres appels du même
        modèle (plan de recherche, variantes de requêtes).
        """
        budget = float(attempt_timeout_s or self.attempt_timeout_s)
        params = {**self.generation, **overrides}
        steps = (
            self.steps[: max(1, int(max_attempts))]
            if max_attempts is not None
            else self.steps
        )
        last: Optional[BaseException] = None
        timed_out = False
        for label, fn in steps:
            try:
                return await asyncio.wait_for(
                    _invoke(fn, prompt, params), timeout=budget
                )
            except asyncio.TimeoutError as e:
                last, timed_out = e, True
                logger.warning(
                    "modèle %s : aucune réponse en %s s, repli suivant",
                    label,
                    f"{budget:g}",
                )
            except Exception as e:  # modèle retiré (404), saturé (429)…
                last, timed_out = e, False
                logger.warning("modèle %s en échec (%s), repli suivant", label, e)
        if timed_out:
            # TimeoutError n'a pas de texte : le laisser remonter nu produisait
            # « synthèse sum_LLM en échec: », indistinguable d'un bug silencieux
            raise asyncio.TimeoutError(
                f"aucun des {self.attempts} modèles n'a répondu en {budget:g} s"
            )
        raise last or RuntimeError("no model available")
