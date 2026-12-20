"""SearXNG comme fournisseur de recherche, appelé en HTTP (service séparé,
non modifié — licence AGPL-3.0 : on ne l'importe pas comme bibliothèque).

Le format JSON doit être activé côté SearXNG (``search.formats: [html, json]``)
et le limiter désactivé pour un usage interne.
"""

from __future__ import annotations

import asyncio
import logging
import random
import threading
import time
import weakref
from typing import Optional

import httpx

from ..cache import TTLCache
from ..config import (
    DEFAULT_SEARXNG_CATEGORIES,
    DEFAULT_SEARXNG_ENGINES,
    _env_float,
    _env_int,
    _env_list,
    _env_str,
)
from ..models import MAX_LANGUAGES
from ..routing import engines_for_language
from .base import EngineReport, SearchHit, SearchProvider, is_usable_url, normalize_url

logger = logging.getLogger(__name__)

_TIME_RANGE = {
    "day": "day",
    "week": "week",
    "month": "month",
    "year": "year",
}

# Moteurs SearXNG dont le code déclare ``time_range_support`` (ou dont
# ``settings.yml`` active ``time_range_support: true`` pour l'instance brave
# générale). Vérifié le 2026-12-20 sur searxng/searxng master
# (commit d32e8c0b9d3457cb8fac222ab7696fe0dd1a7504), fichiers
# ``searx/engines/*.py`` et ``searx/settings.yml``. Liste volontairement
# « opt-in » : un moteur absent (y compris wikipedia, github, stackoverflow,
# arxiv, bing, google news, qwant) est écarté dès qu'une période est demandée,
# car SearXNG ignore silencieusement ``time_range`` pour les moteurs qui ne le
# supportent pas (et peut même les sauter).
_TIME_RANGE_ENGINES = frozenset(
    {
        "brave",
        "duckduckgo",
        "gmx",
        "google",
        "google scholar",
        "hackernews",
        "mojeek",
        "startpage",
    }
)

# TTL du cache selon la fraîcheur demandée : garder 24 h des résultats
# « fraîcheur = jour » revient à servir des pages périmées.
_FRESHNESS_TTL_S = {
    "day": 900,
    "week": 3600,
    "month": 3 * 3600,
    "year": 6 * 3600,
}

# TTL du cache négatif : une requête sans résultat est rejouée au bout de
# quelques minutes (le moteur a pu être momentanément bloqué) au lieu d'être
# réessayée à chaque appel.
NEGATIVE_CACHE_TTL_S = 300

# SearXNG n'accepte qu'un seul code de langue par requête : au-delà, on
# interroge chaque langue séparément (borné pour contenir la charge). La borne
# vient du contrat (``models.MAX_LANGUAGES``), que l'interface applique aussi
# pour ne pas laisser croire qu'une langue écartée est interrogée.

# Catégorie que SearXNG prend quand aucune n'est demandée. Elle ne sert que de
# portée par défaut : l'envoyer avec `engines` ajouterait tous ses moteurs.
DEFAULT_CATEGORY = DEFAULT_SEARXNG_CATEGORIES[0]

# Catégories standard de SearXNG. Une instance peut en définir d'autres
# (catégories d'engines dans settings.yml) : cette liste sert de choix par
# défaut dans l'interface et de repli quand ``/config`` est injoignable.
STANDARD_CATEGORIES = (
    "general",
    "news",
    "science",
    "it",
    "files",
    "images",
    "videos",
    "map",
    "music",
    "social media",
    "translate",
)

# TTL de la configuration de l'instance (/config) : les catégories et moteurs
# changent rarement, inutile de les redemander à chaque frappe.
CONFIG_CACHE_TTL_S = 600.0
# échec de /config : nouvelle tentative rapidement, sans marteler le service
CONFIG_ERROR_TTL_S = 30.0

# clés sérialisées d'un SearchHit pour le cache (domain recalculé à la lecture)
_HIT_FIELDS = ("title", "url", "snippet", "engine", "published", "query")

# cooldown de réhabilitation d'un moteur suspendu (circuit breaker) : l'absence
# de résultat pouvant venir du sujet de la requête, un moteur n'est jamais exclu
# définitivement.
DEFAULT_ENGINE_COOLDOWN_S = _env_float("SEARXNG_ENGINE_COOLDOWN_S", 3600.0)

#: Amplitude du tirage appliqué au cooldown d'une suspension (±10 %) : les
#: moteurs suspendus au même instant ne reviennent pas tous à la même seconde,
#: sinon la première requête qui suit les réessaie tous d'un coup.
ENGINE_COOLDOWN_JITTER = 0.1

_search_caches: dict[int, TTLCache] = {}


def _get_search_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("SEARCH_CACHE_TTL_S", 86400)
    cache = _search_caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_searxng")
        _search_caches[ttl] = cache
    return cache


# Un sémaphore par (boucle d'événements, limite) : le scraping est déjà borné,
# mais les requêtes SearXNG (une par variante de requête et par utilisateur)
# ne l'étaient pas — une rafale pouvait saturer l'instance et déclencher les
# captchas des moteurs.
_semaphores: (
    "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[int, asyncio.Semaphore]]"
) = weakref.WeakKeyDictionary()


def _get_semaphore(limit: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    by_limit = _semaphores.get(loop)
    if by_limit is None:
        by_limit = {}
        _semaphores[loop] = by_limit
    sem = by_limit.get(limit)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        by_limit[limit] = sem
    return sem


def _split_engines(value) -> list[str]:
    """Liste de moteurs depuis une liste ou une chaîne « a,b,c »."""
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return [str(v).strip() for v in value if str(v).strip()]


def _engine_names(value) -> list[str]:
    """Noms de moteurs/catégories en minuscules.

    SearXNG compare les noms tels quels (« Google » n'existe pas pour lui) et
    les siens sont tous en minuscules ; normaliser évite qu'une majuscule dans
    une requête fasse ignorer le moteur et retomber sur la catégorie par défaut.
    """
    return [name.lower() for name in _split_engines(value)]


class SearXNGProvider(SearchProvider):
    """Interroge une instance SearXNG via son API JSON.

    - retries avec backoff exponentiel + jitter sur les erreurs transitoires
      (timeout réseau, 429, 5xx) ;
    - concurrence globale bornée par un sémaphore (par boucle et par limite) ;
    - suivi des moteurs en échec : SearXNG renvoie ``unresponsive_engines``
      (captcha, délai dépassé, blocage) — seuls ces moteurs sont suspendus
      via ``disabled_engines`` pendant un cooldown, puis réhabilités. Un
      moteur qui ne renvoie simplement rien sur un sujet pointu (Wikipedia
      sur une niche) n'est plus puni ;
    - une langue qui échoue n'empêche pas les autres de contribuer.
    """

    name = "searxng"

    def __init__(
        self,
        base_url: str = "http://searxng:8080",
        timeout_s: float = 25.0,
        cache: Optional[TTLCache] = None,
        cache_ttl_s: Optional[int] = None,
        max_retries: int = 2,
        engine_cooldown_s: Optional[float] = None,
        max_concurrency: Optional[int] = None,
        engines: Optional[list[str]] = None,
        categories: Optional[list[str]] = None,
        safesearch: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._cache = cache
        self._cache_ttl_s = cache_ttl_s
        self._max_retries = max_retries
        self._engine_cooldown_s = (
            float(engine_cooldown_s)
            if engine_cooldown_s is not None
            else DEFAULT_ENGINE_COOLDOWN_S
        )
        self._max_concurrency = max(
            1,
            int(
                max_concurrency
                if max_concurrency is not None
                else _env_int("SEARXNG_MAX_CONCURRENCY", 4)
            ),
        )
        # Sélection par défaut de l'application, celle qu'une requête qui ne
        # précise rien obtient. `None` = réglage d'environnement (mêmes valeurs
        # par défaut que BrainedSearchConfig) ; une liste vide = aucune
        # sélection, SearXNG décide alors avec ses catégories.
        self._engines = (
            _engine_names(engines)
            if engines is not None
            else _engine_names(
                _env_list("SEARXNG_ENGINES", list(DEFAULT_SEARXNG_ENGINES))
            )
        )
        self._categories = (
            _engine_names(categories)
            if categories is not None
            else _engine_names(
                _env_list("SEARXNG_CATEGORIES", list(DEFAULT_SEARXNG_CATEGORIES))
            )
        )
        self._safesearch = (
            str(safesearch)
            if safesearch is not None
            else _env_str("SEARXNG_SAFESEARCH", "0")
        )
        # un AsyncClient par boucle d'événements : réutilisé entre requêtes
        # (pool de connexions), mais jamais partagé entre boucles. Timeout
        # client effectif : une requête ne peut pas pendre indéfiniment.
        self._clients: (
            "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]"
        ) = weakref.WeakKeyDictionary()
        # moteurs suspendus -> instant (time.monotonic) de fin de cooldown
        self._suspended_until: dict[str, float] = {}
        # état des moteurs de la dernière recherche (``EngineReport``)
        self.last_engine_report: EngineReport = EngineReport()
        # hits déjà reçus par la recherche **en cours**, publiés au fil de
        # l'eau pour qu'une coupure au quota de l'étape n'en perde pas le
        # bénéfice (option A : le contrat de ``search`` reste une liste)
        self._partial_hits: list[SearchHit] = []
        self._engines_lock = threading.Lock()
        # configuration de l'instance (/config) : (expire, contenu)
        self._config_cache: Optional[tuple[float, dict]] = None

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(timeout=self.timeout_s)
            self._clients[loop] = client
        return client

    async def fetch_config(
        self, *, use_cache: bool = True, timeout_s: Optional[float] = None
    ) -> dict:
        """Configuration de l'instance (``/config``) : catégories et moteurs.

        Sert à proposer les catégories réellement disponibles (une instance
        peut en définir d'autres que les catégories standard). Résultat
        mémorisé : ``CONFIG_CACHE_TTL_S`` en cas de succès, beaucoup moins
        longtemps en cas d'échec pour ne pas marteler le service. Toute erreur
        renvoie un dict vide — les appelants retombent alors sur
        :data:`STANDARD_CATEGORIES`.
        """
        now = time.monotonic()
        if use_cache and self._config_cache is not None and self._config_cache[0] > now:
            return self._config_cache[1]
        data: dict = {}
        try:
            resp = await self._client().get(
                f"{self.base_url}/config",
                timeout=timeout_s if timeout_s is not None else self.timeout_s,
            )
            resp.raise_for_status()
            payload = resp.json()
            data = payload if isinstance(payload, dict) else {}
            ttl = CONFIG_CACHE_TTL_S
        except Exception as e:
            logger.info("SearXNG /config indisponible (%s)", e)
            ttl = CONFIG_ERROR_TTL_S
        self._config_cache = (now + ttl, data)
        return data

    async def fetch_categories(self, *, use_cache: bool = True) -> list[str]:
        """Catégories proposées par l'instance (repli : catégories standard)."""
        data = await self.fetch_config(use_cache=use_cache)
        categories = [
            str(item).strip().lower()
            for item in (data.get("categories") or [])
            if str(item).strip()
        ]
        return categories or list(STANDARD_CATEGORIES)

    async def _fetch(
        self, query: str, language: str, params: dict
    ) -> tuple[list[dict], list[str]]:
        """Une requête SearXNG. Retourne (résultats, moteurs en échec)."""
        url = f"{self.base_url}/search"
        params = dict(params, q=query, language=language)
        last_exc: Optional[Exception] = None
        async with _get_semaphore(self._max_concurrency):
            for attempt in range(self._max_retries + 1):
                try:
                    resp = await self._client().get(url, params=params)
                    if resp.status_code in (429,) or resp.status_code >= 500:
                        raise httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    data = resp.json()
                    return data.get("results", []) or [], _unresponsive(data)
                except (httpx.TransportError, httpx.HTTPStatusError) as e:
                    last_exc = e
                    if attempt >= self._max_retries:
                        break
                    # backoff exponentiel + jitter
                    await asyncio.sleep(0.4 * (2**attempt) + random.uniform(0, 0.3))
        assert last_exc is not None
        raise last_exc

    def _rehabilitate_expired(self, now: float) -> None:
        """Retire les suspensions dont le cooldown est écoulé (sous verrou)."""
        for engine, until in list(self._suspended_until.items()):
            if until <= now:
                del self._suspended_until[engine]
                logger.info("SearXNG: moteur %r réhabilité", engine)

    @staticmethod
    def _collect_hits(
        results_per_lang: list, max_results: int, query: str
    ) -> list[SearchHit]:
        """Convertit les réponses par langue en hits normalisés et dédupliqués.

        Utilisée deux fois : à la fin (résultat complet) et au fil de l'eau
        (résultat partiel d'une recherche coupée).
        """
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for results in results_per_lang:
            if results is None or isinstance(results, BaseException):
                continue
            payload, _failed_engines = results
            for r in payload[: max_results * 3]:
                raw_url = r.get("url", "")
                norm = normalize_url(raw_url)
                if not norm or norm in seen or not is_usable_url(norm):
                    continue
                seen.add(norm)
                hits.append(
                    SearchHit(
                        title=r.get("title", "") or norm,
                        url=norm,
                        snippet=r.get("content", "") or "",
                        engine=r.get("engine", "") or "",
                        published=r.get("publishedDate"),
                        query=query,
                    )
                )
                if len(hits) >= max_results:
                    return hits
        return hits

    @property
    def last_partial_hits(self) -> list[SearchHit]:
        """Hits reçus par la recherche **en cours** ou la dernière terminée.

        Option A de §4.16 : le contrat de :meth:`search` reste une liste, mais
        quand l'appel est annulé (quota de l'étape, deadline) l'appelant peut
        lire ici ce qui avait déjà été rendu au lieu de tout perdre. Le tampon
        est remis à zéro au début de chaque recherche et sur un résultat servi
        par le cache.
        """
        return list(self._partial_hits)

    def _note_unresponsive(self, engines: list[tuple[str, str]]) -> None:
        """Suspend les moteurs que SearXNG lui-même signale en échec."""
        if not engines:
            return
        with self._engines_lock:
            now = time.monotonic()
            self._rehabilitate_expired(now)
            for engine, _reason in engines:
                # ±10 % : deux moteurs suspendus ensemble ne sont pas
                # réhabilités à la même seconde (ENGINE_COOLDOWN_JITTER)
                cooldown_s = self._engine_cooldown_s * random.uniform(
                    1.0 - ENGINE_COOLDOWN_JITTER, 1.0 + ENGINE_COOLDOWN_JITTER
                )
                self._suspended_until[engine] = now + cooldown_s
                logger.info(
                    "SearXNG: moteur %r suspendu pour %.0fs "
                    "(signalé en échec par l'instance)",
                    engine,
                    cooldown_s,
                )

    def _note_responsive(self, engines: list[str]) -> None:
        with self._engines_lock:
            for engine in engines:
                if engine in self._suspended_until:
                    del self._suspended_until[engine]

    def _disabled_engines_param(self) -> Optional[str]:
        with self._engines_lock:
            self._rehabilitate_expired(time.monotonic())
            if not self._suspended_until:
                return None
            return ",".join(sorted(self._suspended_until))

    def _cache_ttl(self, freshness: Optional[str], override: Optional[int]) -> int:
        """TTL du cache : borné par la fraîcheur demandée."""
        default = int(
            override
            if override
            else (self._cache_ttl_s or _env_int("SEARCH_CACHE_TTL_S", 86400))
        )
        window = _FRESHNESS_TTL_S.get(freshness or "")
        return min(default, window) if window else default

    def select_scope(
        self,
        engines: Optional[list[str]] = None,
        categories: Optional[list[str]] = None,
    ) -> tuple[list[str], list[str]]:
        """Moteurs et catégories effectivement interrogés pour une requête.

        SearXNG fait l'UNION du paramètre ``engines`` et des moteurs de chaque
        catégorie demandée (``searx/webadapter.py``, ``parse_generic``) : une
        catégorie n'est jamais un filtre, seulement un ajout de moteurs. La
        catégorie « general » ajouterait ainsi une cinquantaine de moteurs
        (wikipedia, bing images, arxiv…) aux moteurs par défaut. D'où :

        - rien de précisé : la sélection par défaut de l'application (brave,
          duckduckgo, google, startpage) et **aucune** catégorie ;
        - moteurs précisés : eux seuls, plus les catégories nommées à côté
          (union voulue par l'appelant) ;
        - catégories précisées sans moteurs : leurs moteurs seuls — une
          recherche « science » ne doit pas ramener du web généraliste ;
        - « general » n'ajoute rien : c'est la portée par défaut de SearXNG,
          pas une sélection.
        """
        explicit_engines = _engine_names(engines)
        explicit_categories = [
            c for c in _engine_names(categories) if c != DEFAULT_CATEGORY
        ]
        if explicit_engines:
            return explicit_engines, explicit_categories
        if explicit_categories:
            return [], explicit_categories
        default_engines = _engine_names(self._engines)
        if default_engines:
            return default_engines, []
        # aucune sélection : la catégorie par défaut du service décide
        return [], _engine_names(self._categories)

    async def fetch_engines(self, *, use_cache: bool = True) -> dict[str, list[str]]:
        """Moteurs de l'instance (``/config``) : nom -> catégories.

        Un dict vide signifie que la configuration n'a pas pu être lue : les
        appelants ne peuvent alors pas valider un nom et transmettent la
        sélection telle quelle.
        """
        data = await self.fetch_config(use_cache=use_cache)
        found: dict[str, list[str]] = {}
        for item in data.get("engines") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip().lower()
            if not name:
                continue
            categories = item.get("categories") or []
            if isinstance(categories, str):
                categories = [categories]
            found[name] = [str(c).strip().lower() for c in categories]
        return found

    async def _drop_unknown_engines(
        self, names: list[str], *, fallback: bool = True
    ) -> list[str]:
        """Moteurs nommés que l'instance ne charge pas : écartés.

        SearXNG ignore silencieusement un nom inconnu (``searx/webadapter.py``,
        ``parse_generic``) et, s'il ne reste plus aucun moteur explicitement
        demandé, il retombe sur la catégorie « general » et ses dizaines de
        moteurs — lents et sujets aux captchas. Mieux vaut revenir à la
        sélection par défaut de l'application.
        """
        known = await self.fetch_engines()
        if not known:
            return names
        unknown = [name for name in names if name not in known]
        if unknown:
            logger.warning(
                "SearXNG: moteur(s) absent(s) de l'instance, ignoré(s): %s",
                ", ".join(unknown),
            )
        kept = [name for name in names if name in known]
        if kept or not fallback:
            return kept
        fallback = [name for name in _engine_names(self._engines) if name in known]
        logger.warning(
            "SearXNG: aucun moteur demandé n'existe sur l'instance, "
            "moteurs par défaut utilisés: %s",
            ", ".join(fallback) or "(aucun)",
        )
        return fallback

    async def search(
        self,
        query: str,
        *,
        max_results: int = 20,
        lang: list[str] | None = None,
        freshness: str | None = None,
        engines: list[str] | None = None,
        categories: list[str] | None = None,
        safesearch: str | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        use_cache: bool = True,
        cache_ttl_s: int | None = None,
        strict_engines: bool = False,
    ) -> list[SearchHit]:
        # `include_domains` / `exclude_domains` : SearXNG ne filtre pas par
        # domaine — la présélection d'URL s'en charge (contrat commun).
        requested_engines = _engine_names(engines)
        selected_engines, selected_categories = self.select_scope(
            requested_engines, categories
        )
        if requested_engines:
            selected_engines = await self._drop_unknown_engines(
                selected_engines, fallback=not strict_engines
            )
            if strict_engines and not selected_engines:
                raise RuntimeError(
                    "None of the engines configured for this category is loaded "
                    f"by SearXNG: {', '.join(requested_engines)}"
                )
        # Une période ne doit pas partir vers des moteurs qui l'ignorent :
        # SearXNG ne filtre par date que pour les moteurs de la liste, et saute
        # les autres. Si le filtre ne laisse rien, on garde la sélection
        # d'origine (jamais de requête sans moteur), sans erreur même en mode
        # ``strict_engines``.
        if freshness and freshness in _TIME_RANGE and selected_engines:
            kept_engines = [
                name for name in selected_engines if name in _TIME_RANGE_ENGINES
            ]
            if kept_engines:
                selected_engines = kept_engines
            else:
                logger.info(
                    "SearXNG: aucun moteur de la sélection ne filtre par date "
                    "(time_range=%s), sélection d'origine conservée: %s",
                    freshness,
                    ", ".join(selected_engines),
                )
        params = {
            "format": "json",
            "safesearch": str(
                safesearch if safesearch is not None else self._safesearch
            ),
        }
        if selected_engines:
            params["engines"] = ",".join(selected_engines)
        if selected_categories:
            params["categories"] = ",".join(selected_categories)
        if freshness and freshness in _TIME_RANGE:
            params["time_range"] = _TIME_RANGE[freshness]
        disabled = self._disabled_engines_param()
        if disabled:
            params["disabled_engines"] = disabled
        # une seule langue valide par requête SearXNG ; plusieurs langues =
        # une requête chacune, fusionnées et dédupliquées
        langs = [code for code in (lang or []) if code][:MAX_LANGUAGES] or ["en"]
        # **Routage par langue** (``routing.py``) : un moteur anglophone
        # (``github``, ``arxiv``) interrogé pour un ensemble français rend une
        # page hors sujet, et ``gmx`` ne sert que l'allemand. Chaque langue
        # reçoit donc les seuls moteurs qui la servent ; une sélection
        # explicitement demandée n'est jamais vidée (l'appelant sait ce qu'il
        # veut), sinon la requête perdrait tous ses moteurs.
        engines_per_lang = {
            code: engines_for_language(selected_engines, code) or list(selected_engines)
            for code in langs
        }
        cache = self._cache or _get_search_cache(self._cache_ttl_s)
        cache_key = {
            "q": query,
            "max": max_results,
            "lang": langs,
            "freshness": freshness,
            "engines": engines_per_lang,
            "categories": selected_categories,
            "safesearch": params["safesearch"],
            # l'état des moteurs suspendus n'est volontairement PAS dans la clé :
            # il change en permanence, ce qui rendait le cache inutilisable.
        }
        if use_cache:
            cached = cache.get("search", cache_key)
            if cached is not None:
                # réponse servie par le cache : les moteurs n'ont pas été
                # interrogés, donc aucun échec à rapporter (le rapport d'une
                # requête précédente ne doit pas fuiter sur celle-ci)
                self.last_engine_report = EngineReport(requested=list(selected_engines))
                self._partial_hits = []
                return [SearchHit(**d) for d in cached]
        self.last_engine_report = EngineReport(requested=list(selected_engines))
        self._partial_hits = []
        # Les réponses déjà arrivées sont publiées au fil de l'eau
        # (``self._partial_hits``) : une coupure au quota de l'étape ne perd
        # plus tout ce que l'instance avait déjà rendu.
        fetch_tasks = {
            asyncio.create_task(
                self._fetch(
                    query,
                    l,
                    dict(params, engines=",".join(engines_per_lang[l]))
                    if engines_per_lang[l]
                    else params,
                )
            ): i
            for i, l in enumerate(langs)
        }
        results_per_lang: list = [None] * len(langs)
        try:
            while fetch_tasks:
                done, _pending = await asyncio.wait(
                    set(fetch_tasks), return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    index = fetch_tasks.pop(task)
                    results_per_lang[index] = (
                        task.exception() if task.cancelled() else task.result()
                    )
                self._partial_hits = self._collect_hits(
                    results_per_lang, max_results, query
                )
        except asyncio.CancelledError:
            # quota de l'étape / deadline : ce qui est déjà arrivé reste publié
            for task in fetch_tasks:
                task.cancel()
            self._partial_hits = self._collect_hits(
                results_per_lang, max_results, query
            )
            raise
        errors = [
            (code, result)
            for code, result in zip(langs, results_per_lang)
            if isinstance(result, BaseException)
        ]
        if len(errors) == len(langs):
            logger.warning("SearXNG search failed for %r: %s", query, errors[0][1])
            raise errors[0][1]
        for code, error in errors:
            logger.warning(
                "SearXNG search failed for %r (lang=%s): %s", query, code, error
            )

        unresponsive: list[tuple[str, str]] = []
        for results in results_per_lang:
            if isinstance(results, BaseException):
                continue
            _payload, failed_engines = results
            unresponsive.extend(failed_engines)
        hits = self._collect_hits(results_per_lang, max_results, query)
        self._note_unresponsive(unresponsive)
        self._note_responsive([h.engine for h in hits if h.engine])
        # état des moteurs pour l'appelant : sans lui, une requête stérile
        # (« arxiv » bloqué en HTTP 403) est indistinguable d'un « aucun
        # résultat ». Le contrat de ``search`` reste une liste de hits ; le
        # rapport est lu juste après par l'orchestrateur.
        report = self.last_engine_report
        report.requested = list(selected_engines)
        report.failed = []
        report.add(unresponsive)
        if unresponsive:
            logger.warning("SearXNG: %s (requête %r)", report.describe(), query)
        if use_cache:
            serialized = [{f: getattr(h, f) for f in _HIT_FIELDS} for h in hits]
            # cache négatif court : une réponse vide est mise en cache aussi,
            # sinon la même requête stérile repart à chaque appel
            ttl = self._cache_ttl(freshness, cache_ttl_s)
            cache.set(
                "search",
                cache_key,
                serialized,
                ttl_s=ttl if hits else min(ttl, NEGATIVE_CACHE_TTL_S),
            )
        return hits


def _unresponsive(data: dict) -> list[tuple[str, str]]:
    """Moteurs que SearXNG signale en échec dans ``unresponsive_engines``.

    La valeur est une liste de couples ``[moteur, raison]`` (ou de chaînes
    selon la version). On conserve la raison : c'est elle qui distingue un
    moteur bloqué (« HTTP error 403 (suspended_time=180) ») d'un simple délai,
    et c'est ce que l'appelant doit lire pour corriger sa configuration.
    """
    raw = data.get("unresponsive_engines") or []
    engines: list[tuple[str, str]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and item:
            reason = str(item[1]) if len(item) > 1 and item[1] else ""
            engines.append((str(item[0]), reason))
        elif isinstance(item, str):
            engines.append((item, ""))
    return engines


def _unresponsive_names(data: dict) -> list[str]:
    """Noms seuls, pour la journalisation et les chemins qui n'ont pas besoin
    de la raison."""
    return [name for name, _ in _unresponsive(data)]


class DummyProvider(SearchProvider):
    """Fournisseur de secours pour tests (aucun réseau)."""

    name = "dummy"

    def __init__(self, hits: Optional[list[SearchHit]] = None):
        self._hits = hits or []

    async def search(
        self,
        query,
        *,
        max_results=20,
        lang=None,
        freshness=None,
        engines=None,
        categories=None,
        safesearch=None,
        include_domains=None,
        exclude_domains=None,
        use_cache=True,
        cache_ttl_s=None,
    ):
        return [
            SearchHit(
                title=h.title,
                url=h.url,
                snippet=h.snippet,
                engine=h.engine,
                published=h.published,
                query=query,
            )
            for h in self._hits[:max_results]
        ]
