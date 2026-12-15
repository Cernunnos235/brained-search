"""Runtime des plugins de **pipeline** (chargement, exécution, conversion).

Les plugins de ``search_plugins`` ne remplacent aucun fournisseur : ils
s'ajoutent à une cible du pipeline (``llm1``, ``llm2``, ``scraper``,
``output``). Ce module porte tout ce qui les fait tourner — constante de
garde-fou, chargement borné, sélection par profil, exécution parallèle avec
délai par plugin, conversion des sorties en hits/passages/données — pour que
:mod:`brained_search.orchestrator` n'en garde que les appels de pipeline.

Rien ici ne dépend du déroulé d'une recherche : le runtime reçoit la requête,
les réglages effectifs et le temps restant, et ne décide ni du timing, ni du
parallélisme, ni de la trace (les appelants les posent). Seuls deux services de
l'orchestrateur sont utilisés, parce qu'ils vivent avec son état :

- :meth:`PluginRuntime.call_loader` reçoit le ``SearXNGProvider`` partagé
  (:attr:`~brained_search.orchestrator.UnifiedSearchOrchestrator.shared_searxng`) :
  les plugins doivent profiter du même cache et de la même suspension de moteurs ;
- :meth:`PluginRuntime.load_runtime_plugins` passe par
  ``orchestrator._run_bounded`` : le chargement lit le disque, il ne doit donc
  pas bloquer la boucle.

L'état par recherche (dernières sorties ``output``, index par ``search_id``,
compteur des identifiants ``x…``, drapeau du second tour) vit dans le runtime,
créé une fois par orchestrateur : deux recherches simultanées sur la même
instance ne mélangent ni leurs identifiants ni leurs données.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

from .config import resolve_profile

# Service ``fetch_url`` réexporté (lecture gardée d'une page) : le loader peut
# l'utiliser pour l'essai d'un plugin sans passer par le runtime. Le noqa est
# répété sur chaque ligne : isort découpe le bloc et autoflake supprime les noms
# qui ne sont pas protégés individuellement.
from .fetch_service import PLUGIN_FETCH_DEFAULT_TIMEOUT_S  # noqa: F401
from .fetch_service import PLUGIN_FETCH_MAX_PASSAGES  # noqa: F401
from .fetch_service import PLUGIN_FETCH_MAX_TEXT_CHARS  # noqa: F401
from .fetch_service import PLUGIN_FETCH_MAX_TIMEOUT_S  # noqa: F401
from .fetch_service import build_plugin_services  # noqa: F401
from .fetch_service import complete_plugin_services  # noqa: F401
from .fetch_service import default_plugin_services  # noqa: F401
from .fetch_service import make_fetch_url  # noqa: F401
from .fetch_service import plugin_fetch_timeout  # noqa: F401
from .models import MAX_LANGUAGES, PartialError, Passage, SearchRequest, Trace
from .providers.base import SearchHit, normalize_url
from .scrape import html_to_passages
from .search_plugins import (
    MAX_PASSAGE_CHARS,
    PROFILE_ALIASES,
    TARGETS,
    PluginContext,
    PluginOutput,
    SearchPlugin,
    load_plugins,
    truncate_output,
    validate_output_for_target,
)
from .search_plugins.plugin_policy import MAX_TEST_DATA_CHARS, clamp_timeout

if TYPE_CHECKING:  # pragma: no cover - uniquement pour les annotations
    from .orchestrator import EffectiveSettings, UnifiedSearchOrchestrator

# Plugins de **pipeline** (search_plugins) : ils ne remplacent aucun
# fournisseur, ils s'ajoutent à une cible du pipeline. Chaque réglage ci-dessous
# est un garde-fou d'exécution, pas un réglage utilisateur.
#: Poids RRF par défaut de la liste de hits d'un plugin ``llm2`` ; le poids
#: déclaré par le plugin (manifeste/config.toml) l'emporte.
PLUGIN_HIT_WEIGHT = 0.8
#: Nombre maximal d'URL de plugin ``scraper`` lues par recherche.
PLUGIN_SCRAPE_QUOTA = 5
#: Délai par défaut d'un plugin quand il n'en déclare pas.
PLUGIN_DEFAULT_TIMEOUT_S = 10.0
#: Plafond absolu du délai d'un plugin, même déclaré plus long.
PLUGIN_MAX_TIMEOUT_S = 60.0
#: Délai du **chargement** (import des modules de plugins), hors boucle.
PLUGIN_LOAD_TIMEOUT_S = 5.0
#: Préfixe des identifiants de passages fournis par un plugin ``llm1`` : ils ne
#: peuvent pas entrer en collision avec ``p…`` (RAG) ni ``w…`` (Web).
PLUGIN_SOURCE_PREFIX = "x"
#: Longueur maximale d'un message d'erreur de plugin conservé dans la trace.
MAX_ERROR_CHARS_PLUGIN = 200
#: Taille maximale (JSON sérialisé) des ``data`` d'un plugin ``output`` : une
#: sortie plus grosse est refusée, pour ne pas remplir la mémoire ni la
#: réponse MCP avec un dictionnaire arbitraire. Le plafond est **par plugin** :
#: le nombre de plugins est borné par l'allowlist d'administration
#: (``BRAINED_PIPELINE_PLUGINS``), pas par le moteur, donc le pire cas d'une
#: recherche est ``PLUGIN_MAX_DATA_CHARS × nombre de plugins output``. C'est
#: une limite acceptée : c'est l'administrateur qui décide combien de plugins
#: sont chargés.
PLUGIN_MAX_DATA_CHARS = MAX_TEST_DATA_CHARS

#: Valeur par défaut du paramètre ``plugin_outputs`` des chemins Web : « non
#: fourni » (appel direct hors ``_retrieve``) — le chemin charge alors les
#: plugins lui-même. ``None`` veut dire « aucun plugin » et n'exécute rien.
PLUGINS_UNSET: Any = object()


async def _await_any(value: Awaitable[Any]) -> Any:
    """Attend un awaitable quelconque : ``asyncio.run`` exige une coroutine."""
    return await value


def plugin_error_text(exc: BaseException) -> str:
    """Message court d'une erreur de plugin (jamais vide, jamais long)."""
    text = str(exc).strip()
    if not text:
        text = type(exc).__name__
    return text[:MAX_ERROR_CHARS_PLUGIN]


def plugin_languages(request: SearchRequest) -> list[str]:
    """Langues transmises à un plugin : options puis groupes Web, sans doublon.

    Les deux chemins Web ne portent pas les langues au même endroit : le chemin
    historique les met dans ``SearchOptions.lang``, le chemin groupé (MCP) dans
    chaque ``WebQuery.language``. Un plugin reçoit l'**union** des deux, dans
    l'ordre où elles apparaissent, dédupliquée et plafonnée à
    :data:`~brained_search.models.MAX_LANGUAGES` — la même règle que la
    recherche, où une langue vaut une requête HTTP.
    """
    ordered: list[str] = []
    for code in list(request.options.lang or []) + [
        query.language for query in (request.web_queries or [])
    ]:
        text = str(code or "").strip()
        if text and text not in ordered:
            ordered.append(text)
    return ordered[:MAX_LANGUAGES]


@dataclass
class PluginBatch:
    """Sorties des plugins d'une recherche, avec leur cible et leur poids.

    ``inputs`` accepte aussi un simple ``dict[str, PluginOutput]`` (appel
    direct d'un test ou d'un intégrateur) : ses sorties sont alors traitées
    comme des hits ``llm2`` au poids par défaut (:data:`PLUGIN_HIT_WEIGHT`).
    """

    outputs: dict[str, PluginOutput] = field(default_factory=dict)
    targets: dict[str, str] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)

    def with_target(self, target: str) -> list[tuple[str, PluginOutput, float]]:
        """Sorties d'une cible, dans l'ordre de déclaration des plugins."""
        items: list[tuple[str, PluginOutput, float]] = []
        for name, output in self.outputs.items():
            if self.targets.get(name, "llm2") != target:
                continue
            weight = self.weights.get(name, PLUGIN_HIT_WEIGHT)
            items.append((name, output, float(weight)))
        return items


class PluginRuntime:
    """Chargement, sélection, exécution et conversion des plugins de pipeline.

    Une instance par orchestrateur (créée par ``UnifiedSearchOrchestrator``) :
    elle tient l'état par recherche et sert de point d'injection du chargeur
    (``runtime.loader``, exposé par ``orchestrator.plugin_loader``).
    """

    def __init__(self, orchestrator: "UnifiedSearchOrchestrator"):
        self.orchestrator = orchestrator
        #: Point d'injection des tests : un appelable ``loader(services=…) ->
        #: (plugins, erreurs)`` ; ``None`` retombe sur :func:`load_plugins`.
        self.loader: Optional[Callable[..., Any]] = load_plugins
        #: Sorties des plugins de cible ``output`` de la dernière recherche
        #: (même cycle de vie que ``last_trace``), réinitialisées à chaque appel.
        self.last_outputs: dict[str, dict] = {}
        #: Les mêmes, indexées par ``search_id`` : deux recherches simultanées
        #: sur la même instance ne mélangent pas leurs résultats de plugins.
        self.outputs_by_search: "OrderedDict[str, dict]" = OrderedDict()
        #: Profondeur de suppression du chargement « direct » des plugins : le
        #: second tour Web ne rejoue pas les plugins (premier tour uniquement).
        self.suppress_depth = 0
        #: Compteur des identifiants ``x…`` des passages de plugin : un compteur
        #: par recherche, partagé par tous les plugins ``llm1``.
        self.passage_seq = 0

    # ------------------------------------------------------------- chargement
    def call_loader(self, loader):
        """Appelle le chargeur de plugins (exécuté dans un thread).

        Les services portent le SearXNG **partagé**, la configuration et le
        service ``fetch_url`` (seule voie de lecture de page, avec les
        garde-fous du scraper) : les plugins reçoivent donc les mêmes
        dépendances ici et dans les outils MCP dynamiques.
        """
        services = build_plugin_services(self.orchestrator)
        return loader(services=services)

    async def load_runtime_plugins(
        self, remaining: Callable[[], float]
    ) -> tuple[list[SearchPlugin], list[str]]:
        """Charge les plugins déclarés pour cette recherche, hors de la boucle.

        Le chargement lit ``BRAINED_PIPELINE_PLUGINS`` et le disque : il passe
        donc par ``orchestrator._run_bounded`` avec un petit délai
        (:data:`PLUGIN_LOAD_TIMEOUT_S`, borné par le temps restant). Un chargeur
        défectueux rend une erreur lisible, jamais une exception : la recherche
        continue sans plugin.
        """
        loader = self.loader or load_plugins
        budget = min(PLUGIN_LOAD_TIMEOUT_S, max(0.0, float(remaining())))
        if budget <= 0.2:
            return [], ["chargement des plugins ignoré : temps restant insuffisant"]
        try:
            loaded, load_errors = await self.orchestrator._run_bounded(
                self.call_loader, budget, loader
            )
        except asyncio.TimeoutError:
            return [], [f"chargement des plugins interrompu après {budget:g} s"]
        except Exception as exc:  # un chargeur qui lève ne casse pas la recherche
            return [], [f"chargement des plugins impossible ({plugin_error_text(exc)})"]
        if not isinstance(loaded, (list, tuple)):
            return [], ["chargement des plugins : liste de plugins attendue"]
        errors = [str(item)[:MAX_ERROR_CHARS_PLUGIN] for item in (load_errors or [])]
        plugins: list[SearchPlugin] = []
        for item in loaded:
            if getattr(item, "target", None) not in TARGETS or not callable(
                getattr(item, "search", None)
            ):
                errors.append(
                    f"plugin ignoré : contrat invalide ({type(item).__name__})"
                )
                continue
            plugins.append(item)
        return plugins, errors

    async def active_plugins(
        self,
        request: SearchRequest,
        remaining: Callable[[], float],
        errors: list[PartialError],
    ) -> list[SearchPlugin]:
        """Charge les plugins de la recherche et rend ceux retenus pour elle.

        Les erreurs de chargement sont versées dans ``errors`` : un dossier de
        plugins illisible ne fait pas perdre la recherche, il laisse une
        ``PartialError(stage="plugin")``.
        """
        plugins, load_errors = await self.load_runtime_plugins(remaining)
        for message in load_errors:
            errors.append(PartialError(stage="plugin", target="loader", error=message))
        return self.selected_plugins(plugins, request)

    @staticmethod
    def plugin_timeout(plugin: Any, remaining: Callable[[], float]) -> float:
        """Délai d'un plugin : min(déclaré ou défaut, temps restant).

        Le plafond global (:data:`PLUGIN_MAX_TIMEOUT_S`) protège la recherche
        d'un plugin qui demanderait une éternité ; le temps restant garde la
        deadline intacte.
        """
        wanted = getattr(plugin, "timeout_s", None)
        timeout = clamp_timeout(wanted, PLUGIN_DEFAULT_TIMEOUT_S, PLUGIN_MAX_TIMEOUT_S)
        try:
            left = float(remaining())
        except Exception:  # pragma: no cover - remaining() est fourni
            left = 0.0
        return max(0.0, min(timeout, left))

    @staticmethod
    def run_blocking_plugin(plugin: Any, ctx: PluginContext):
        """Exécute un plugin ``blocking=True`` dans son propre fil et sa boucle."""
        result = plugin.search(ctx)
        if inspect.isawaitable(result):
            return asyncio.run(_await_any(result))
        return result

    @staticmethod
    def profile_key(value: Any) -> str:
        """Nom de profil canonique : casse, espaces, alias et noms d'outils MCP.

        ``config.resolve_profile`` ramène déjà ``fast_search``,
        ``brained_search``, ``deep_brained_search`` et les anciens noms
        (``deep``, ``long``) à leur clé ; on ajoute la casse et les espaces,
        puis les alias de :mod:`brained_search.search_plugins` (même table,
        tenue à jour pour les manifestes) en dernier recours.
        """
        text = str(value).strip().lower()
        resolved = resolve_profile(text)
        if resolved in ("fast", "balanced", "extended"):
            return resolved
        return PROFILE_ALIASES.get(text, resolved)

    def selected_plugins(
        self, plugins: list[SearchPlugin], request: SearchRequest
    ) -> list[SearchPlugin]:
        """Plugins retenus pour cette recherche.

        - ``profiles`` du plugin est une **liste blanche** (défaut : tous les
          profils) ; un plugin exclu n'est pas exécuté et ne produit aucune
          erreur ;
        - ``llm2`` et ``scraper`` fournissent des hits destinés au chemin Web :
          ils ne sont pas exécutés quand la requête ne demande pas ``web``.
        """
        profile = self.profile_key(request.profile)
        selected: list[SearchPlugin] = []
        for plugin in plugins:
            target = getattr(plugin, "target", "")
            if target not in TARGETS:
                continue
            declared = getattr(plugin, "profiles", None)
            if declared is not None:
                allowed = {
                    self.profile_key(item) for item in declared if isinstance(item, str)
                }
                if profile not in allowed:
                    continue
            if target in ("llm2", "scraper") and "web" not in request.sources:
                continue
            selected.append(plugin)
        return selected

    # ------------------------------------------------------------ exécution
    def coerce_output(
        self,
        raw: Any,
        plugin: Any,
        stage: str,
        errors: list[PartialError],
    ) -> Optional[PluginOutput]:
        """Ramène une sortie brute au contrat, la borne et la valide.

        Un ``dict`` est validé par Pydantic ; tout autre type est une erreur du
        plugin. :func:`truncate_output` borne les listes et les textes, puis
        :func:`validate_output_for_target` vérifie que la sortie correspond à
        la cible qui va la consommer. Toute erreur est signalée et la sortie
        est ignorée.
        """
        name = str(getattr(plugin, "name", "?"))
        target = str(getattr(plugin, "target", ""))
        output = raw
        if not isinstance(output, PluginOutput):
            if isinstance(output, dict):
                try:
                    output = PluginOutput.model_validate(output)
                except Exception as exc:
                    errors.append(
                        PartialError(
                            stage=stage,
                            target=name,
                            error=f"sortie invalide ({plugin_error_text(exc)})",
                        )
                    )
                    return None
            else:
                errors.append(
                    PartialError(
                        stage=stage,
                        target=name,
                        error=(
                            "sortie invalide : "
                            f"{type(output).__name__} reçu, PluginOutput attendu"
                        ),
                    )
                )
                return None
        try:
            limit = int(getattr(plugin, "max_results", 10) or 10)
        except (TypeError, ValueError):  # pragma: no cover - filtre du chargeur
            limit = 10
        bounded = truncate_output(output, limit, MAX_PASSAGE_CHARS)
        problems = validate_output_for_target(bounded, target)
        if problems:
            errors.append(
                PartialError(
                    stage=stage,
                    target=name,
                    error="; ".join(problems)[:MAX_ERROR_CHARS_PLUGIN],
                )
            )
            return None
        if bounded.data is not None:
            # ``truncate_output`` ne borne pas ``data`` : un plugin ``output``
            # pourrait rendre un dictionnaire arbitrairement gros (mémoire,
            # réponse MCP). La sortie doit être sérialisable et bornée, sinon
            # elle est refusée explicitement.
            try:
                encoded = json.dumps(bounded.data, ensure_ascii=False, default=str)
            except (TypeError, ValueError) as exc:
                errors.append(
                    PartialError(
                        stage=stage,
                        target=name,
                        error=(
                            "sortie invalide (data non sérialisable : "
                            f"{plugin_error_text(exc)})"
                        ),
                    )
                )
                return None
            if len(encoded) > PLUGIN_MAX_DATA_CHARS:
                errors.append(
                    PartialError(
                        stage=stage,
                        target=name,
                        error=(
                            "sortie trop volumineuse "
                            f"({len(encoded)} caractères, plafond "
                            f"{PLUGIN_MAX_DATA_CHARS})"
                        ),
                    )
                )
                return None
            # C'est la forme **sérialisable** qui est conservée (et non l'objet
            # Python d'origine) : ``plugin_results`` part vers l'interface et
            # le serveur MCP, où ``model_dump(mode="json")`` refuse un objet
            # arbitraire. Un ``object()`` devient donc sa ``str()``, comme il
            # l'aurait été dans la réponse JSON, au lieu d'échouer plus loin.
            bounded = bounded.model_copy(update={"data": json.loads(encoded)})
        return bounded

    async def run_plugins(
        self,
        plugins: list[SearchPlugin],
        request: SearchRequest,
        settings: "EffectiveSettings",
        remaining: Callable[[], float],
        search_id: str = "",
        errors: Optional[list[PartialError]] = None,
    ) -> dict[str, PluginOutput]:
        """Exécute les plugins retenus **en parallèle** ; ne lève jamais.

        Chaque plugin reçoit son propre délai (min(déclaré, temps restant)) et
        son :class:`PluginContext` (``user_id=None`` : aucun plugin ne reçoit
        d'identité). Un plugin ``blocking=True`` est exécuté dans un thread
        (``orchestrator._run_bounded``), abandonné à l'échéance ; un plugin
        asynchrone est annulé par ``asyncio.wait_for``. Toute défaillance
        devient une ``PartialError(stage="plugin:<nom>")`` : elle ne perd ni
        les autres plugins ni la recherche.
        """
        outputs: dict[str, PluginOutput] = {}
        if not plugins:
            return outputs
        if errors is None:
            errors = []
        languages = plugin_languages(request)
        keyword_sets = [list(item) for item in request.keyword_sets]

        async def _one(plugin: Any) -> Optional[PluginOutput]:
            name = str(getattr(plugin, "name", "?"))
            stage = f"plugin:{name}"
            left = max(0.0, float(remaining()))
            if left <= 0.2:
                # pas de temps restant : ne pas lancer un plugin pour l'abandonner
                errors.append(
                    PartialError(
                        stage=stage,
                        target=name,
                        error="temps restant insuffisant pour exécuter le plugin",
                    )
                )
                return None
            timeout = self.plugin_timeout(plugin, lambda: left)
            ctx = PluginContext(
                brief=request.brief,
                keyword_sets=keyword_sets,
                languages=languages,
                user_id=None,
                timeout_s=timeout,
                search_id=search_id or "",
            )
            try:
                if bool(getattr(plugin, "blocking", False)):
                    raw = await self.orchestrator._run_bounded(
                        self.run_blocking_plugin, timeout, plugin, ctx
                    )
                else:
                    raw = await asyncio.wait_for(plugin.search(ctx), timeout=timeout)
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                errors.append(
                    PartialError(
                        stage=stage,
                        target=name,
                        error=f"timeout exceeded ({timeout:g} s)",
                    )
                )
                return None
            except Exception as exc:
                errors.append(
                    PartialError(
                        stage=stage,
                        target=name,
                        error=plugin_error_text(exc),
                    )
                )
                return None
            return self.coerce_output(raw, plugin, stage, errors)

        results = await asyncio.gather(
            *(_one(plugin) for plugin in plugins), return_exceptions=True
        )
        for plugin, result in zip(plugins, results):
            name = str(getattr(plugin, "name", "?"))
            if isinstance(result, PluginOutput):
                outputs[name] = result
            elif isinstance(result, BaseException):
                # un plugin qui s'annule lui-même ne doit pas annuler la branche
                errors.append(
                    PartialError(
                        stage=f"plugin:{name}",
                        target=name,
                        error=plugin_error_text(result),
                    )
                )
        return outputs

    @staticmethod
    def batch_for(
        plugins: list[SearchPlugin], outputs: dict[str, PluginOutput]
    ) -> PluginBatch:
        """Associe à chaque sortie sa cible et son poids déclaré."""
        batch = PluginBatch()
        by_name = {str(getattr(p, "name", "")): p for p in plugins}
        for name, output in outputs.items():
            plugin = by_name.get(name)
            batch.outputs[name] = output
            batch.targets[name] = str(getattr(plugin, "target", "llm2"))
            weight = getattr(plugin, "weight", PLUGIN_HIT_WEIGHT)
            try:
                batch.weights[name] = (
                    PLUGIN_HIT_WEIGHT if weight is None else float(weight)
                )
            except (TypeError, ValueError):  # pragma: no cover - filtre du chargeur
                batch.weights[name] = PLUGIN_HIT_WEIGHT
        return batch

    async def runtime_batch(
        self,
        targets: tuple[str, ...],
        request: SearchRequest,
        settings: "EffectiveSettings",
        remaining: Callable[[], float],
        errors: list[PartialError],
    ) -> PluginBatch:
        """Charge et exécute les plugins des cibles demandées, sur place.

        Utilisé par les chemins Web quand ils sont appelés **directement**
        (hors ``_retrieve``, qui charge les plugins une seule fois et transmet
        leur sortie). Une recherche normale ne passe donc pas ici : les
        plugins n'y sont ni chargés ni exécutés deux fois.
        """
        plugins, load_errors = await self.load_runtime_plugins(remaining)
        for message in load_errors:
            errors.append(PartialError(stage="plugin", target="loader", error=message))
        selected = [
            plugin
            for plugin in self.selected_plugins(plugins, request)
            if getattr(plugin, "target", "") in targets
        ]
        if not selected:
            return PluginBatch()
        outputs = await self.run_plugins(
            selected, request, settings, remaining, "", errors
        )
        return self.batch_for(selected, outputs)

    async def resolve_outputs(self, plugin_outputs: Any) -> PluginBatch:
        """Résout le paramètre ``plugin_outputs`` des chemins Web.

        Il peut être ``None``, un :class:`PluginBatch` déjà construit, un simple
        ``dict[str, PluginOutput]``, ou une **attente** (la tâche de la branche
        plugins) : c'est cette dernière forme que ``_retrieve`` passe, pour que
        les plugins courent en parallèle du Web et que leurs hits soient
        seulement joints avant la fusion RRF.
        """
        if plugin_outputs is None:
            return PluginBatch()
        value = plugin_outputs
        if inspect.isawaitable(value):
            try:
                value = await value
            except asyncio.CancelledError:
                raise
            except Exception:
                return PluginBatch()
        if isinstance(value, PluginBatch):
            return value
        if isinstance(value, dict):
            return PluginBatch(
                outputs={
                    str(name): output
                    for name, output in value.items()
                    if isinstance(output, PluginOutput)
                }
            )
        return PluginBatch()

    async def web_batch(
        self,
        plugin_outputs: Any,
        request: SearchRequest,
        settings: "EffectiveSettings",
        remaining: Callable[[], float],
        errors: list[PartialError],
    ) -> PluginBatch:
        """Sorties de plugins du chemin Web, quelle que soit la forme reçue.

        ``plugin_outputs`` absent (:data:`PLUGINS_UNSET`) : le chemin a été
        appelé **directement**, hors ``_retrieve`` — les plugins sont donc
        chargés et exécutés ici, sinon un appelant qui ne connaît pas la
        branche plugins n'en verrait jamais les hits. Le second tour de
        ``research`` a posé :meth:`suppress_direct_load` : les plugins ne
        tournent qu'au premier tour.
        """
        if plugin_outputs is PLUGINS_UNSET:
            if self.suppress_depth:
                return PluginBatch()
            return await self.runtime_batch(
                ("llm2", "scraper"), request, settings, remaining, errors
            )
        return await self.resolve_outputs(plugin_outputs)

    @contextlib.contextmanager
    def suppress_direct_load(self):
        """N'exécute les plugins qu'au premier tour (second tour Web)."""
        self.suppress_depth += 1
        try:
            yield
        finally:
            self.suppress_depth -= 1

    # ------------------------------------------------------------ conversion
    @staticmethod
    def hits_for_rrf(name: str, output: PluginOutput) -> list[SearchHit]:
        """Hits bruts d'un plugin ``llm2``, prêts pour la fusion RRF."""
        engine = f"plugin:{name}"
        return [
            SearchHit(
                title=hit.title,
                url=hit.url,
                snippet=hit.snippet,
                engine=engine,
                query="",
            )
            for hit in (output.hits or [])
        ]

    def inputs_for_web(
        self, batch: PluginBatch, trace: Trace
    ) -> tuple[
        list[tuple[str, list[SearchHit], float]], list[SearchHit], dict[str, str]
    ]:
        """Entrées Web fournies par les plugins de cette recherche.

        Rend ``(hits_llm2, hits_scraper, noms_scraper)`` :

        - ``hits_llm2`` : ``(nom, hits, poids)``, à verser dans le RRF avant le
          scraping — leur provenance est nommée dans ``trace.providers`` ;
        - ``hits_scraper`` : des hit déjà filtrés par le plugin, à lire
          directement (quota :data:`PLUGIN_SCRAPE_QUOTA`), et ``noms_scraper``
          qui donne, par URL normalisée, le plugin à créditer. Ceux-là ne
          passent **ni** par sel_LLM **ni** par la réserve : le plugin a déjà
          choisi ses pages. La provenance n'est ajoutée à la trace qu'au
          moment où la page est réellement tentée (``_scrape_web_hits``).
        """
        llm2: list[tuple[str, list[SearchHit], float]] = []
        for name, output, weight in batch.with_target("llm2"):
            hits = self.hits_for_rrf(name, output)
            if hits:
                llm2.append((name, hits, weight))
                provider = f"plugin:{name}"
                if provider not in trace.providers:
                    trace.providers.append(provider)
        scraper_hits: list[SearchHit] = []
        scraper_names: dict[str, str] = {}
        for name, output, _weight in batch.with_target("scraper"):
            for hit in self.hits_for_rrf(name, output):
                url = normalize_url(hit.url)
                if not url or url in scraper_names:
                    continue
                scraper_names[url] = name
                scraper_hits.append(hit)
        return llm2, scraper_hits, scraper_names

    def passages(
        self, batch: PluginBatch, settings: "EffectiveSettings"
    ) -> list[Passage]:
        """Passages ``llm1`` : passages fournis et documents découpés.

        Le découpage des documents reste à l'orchestrateur (même fonction que
        le scraping, ``html_to_passages``) : un plugin ne décide pas de la
        granularité finale. Les identifiants ``x…`` viennent d'un compteur
        global à la recherche : un plugin ne peut donc pas écraser les
        passages d'un autre, ni les ``p…``/``w…`` du pipeline. La ``date``
        d'un passage fourni (publication de la source) est conservée : c'est
        un indice de fraîcheur pour sum_LLM, omis quand le plugin ne la connaît
        pas.
        """
        passages: list[Passage] = []
        for name, output, _weight in batch.with_target("llm1"):
            for item in output.passages or []:
                self.passage_seq += 1
                passages.append(
                    Passage(
                        id=f"{PLUGIN_SOURCE_PREFIX}{self.passage_seq}",
                        kind="plugin",
                        text=item.text,
                        quote=item.text[:300],
                        source=item.source,
                        url=item.url,
                        title=item.title,
                        date=item.date,
                        score=0.0,
                        metadata={"plugin": name},
                    )
                )
            for document in output.documents or []:
                chunks = html_to_passages(
                    document.text,
                    url=document.url or document.source,
                    title=document.title,
                    passage_chars=settings.passage_chars,
                )
                for chunk in chunks:
                    self.passage_seq += 1
                    passages.append(
                        Passage(
                            id=f"{PLUGIN_SOURCE_PREFIX}{self.passage_seq}",
                            kind="plugin",
                            text=chunk["text"],
                            quote=chunk["text"][:300],
                            source=document.source,
                            url=document.url,
                            title=document.title,
                            metadata={"plugin": name},
                        )
                    )
        return passages

    def scrape_urls(
        self,
        hits: Optional[list[SearchHit]],
        names: Optional[dict[str, str]],
        web_urls: list[str],
        trace: Trace,
    ) -> tuple[list[str], dict[str, str], dict[str, str]]:
        """URL à lire pour les plugins ``scraper`` : quota, dédup, provenance.

        Rend ``(urls, owners, titles)``. Les URL sont uniques, dans l'ordre de
        déclaration des plugins (et de leurs hits), plafonnées à
        :data:`PLUGIN_SCRAPE_QUOTA` ; une URL déjà **sélectionnée** par le Web
        comme une URL de sa **réserve** est écartée (elle sera lue une seule
        fois : la réserve est jouée quand une page manque, elle ne doit pas
        relire une page de plugin). Le plugin à créditer entre dans
        ``trace.providers`` dès que sa page est **tentée**.
        """
        if not hits:
            return [], {}, {}
        seen_web = {normalize_url(url) for url in web_urls if url}
        names = names or {}
        owners: dict[str, str] = {}
        titles: dict[str, str] = {}
        ordered: list[str] = []
        for hit in hits:
            url = normalize_url(hit.url)
            if not url or url in owners or url in seen_web:
                continue
            owner = str(names.get(url, ""))
            owners[url] = owner
            titles[url] = hit.title or ""
            ordered.append(url)
        ordered = ordered[:PLUGIN_SCRAPE_QUOTA]
        owners = {url: owners[url] for url in ordered}
        titles = {url: titles[url] for url in ordered}
        for owner in owners.values():
            provider = f"plugin:{owner}" if owner else "plugin"
            if provider not in trace.providers:
                trace.providers.append(provider)
        return ordered, owners, titles

    # ------------------------------------------------------- état par recherche
    def reset_search_state(self) -> None:
        """Réinitialise l'état de plugins d'une nouvelle recherche.

        Comme ``last_trace`` : une recherche sans plugin n'hérite pas des
        données de la précédente.
        """
        self.last_outputs = {}
        self.passage_seq = 0

    def store_outputs(self, search_id: str, batch: PluginBatch, limit: int) -> None:
        """Retient les données ``output`` de la recherche, par identifiant.

        L'index par ``search_id`` évite qu'une recherche concurrente (même
        orchestrateur) écrase les résultats d'une autre ; il est borné par
        ``limit`` (FIFO), comme le registre des passages.
        """
        self.last_outputs = self.output_results(batch)
        if search_id:
            self.outputs_by_search[search_id] = dict(self.last_outputs)
            while len(self.outputs_by_search) > limit:
                self.outputs_by_search.popitem(last=False)

    def results_for(self, search_id: str) -> dict[str, dict]:
        """Données ``output`` d'une recherche, par son identifiant.

        L'index par ``search_id`` évite qu'une recherche concurrente (même
        orchestrateur) écrase les résultats d'une autre. Un appel sans
        identifiant (``_retrieve`` direct, test) retombe sur le dernier état,
        comme ``last_trace``.
        """
        if search_id:
            stored = self.outputs_by_search.get(search_id)
            if stored is not None:
                return dict(stored)
        return dict(self.last_outputs)

    @staticmethod
    def output_results(batch: PluginBatch) -> dict[str, dict]:
        """Données des plugins ``output`` (jamais synthétisées dans ``answer``)."""
        results: dict[str, dict] = {}
        for name, output, _weight in batch.with_target("output"):
            if output.data is not None:
                results[name] = output.data
        return results
