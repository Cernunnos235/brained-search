"""Scraping éthique et sécurisé des pages retenues.

Règles de sécurité :
- HTTP/HTTPS uniquement ; blocage des IP/host privés, de loopback et des
  métadonnées cloud (protection SSRF), re-vérifié à chaque redirection ;
- limite de taille, de type de contenu et de délai ;
- respect de robots.txt (désactivable) ;
- un user-agent identifiable ;
- le contenu Web est traité comme une donnée non fiable (voir llm1).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import ipaddress
import logging
import re
import socket
import threading
import time
import urllib.robotparser
import weakref
from collections import OrderedDict
from typing import Optional
from urllib.parse import urlsplit

import httpcore

from .cache import TTLCache
from .config import _env_float, _env_int
from .llm2 import looks_like_page_chrome
from .providers.base import normalize_url

logger = logging.getLogger(__name__)

ALLOWED_SCHEMES = {"http", "https"}
BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal"}
MAX_REDIRECTS = 5


class RefusedURLError(ValueError):
    """URL écartée par nos propres gardes (SSRF, robots.txt, IP non publique).

    Distincte d'une panne réseau ou d'un code HTTP en erreur : un refus de
    politique ne doit pas être rattrapé par le repli Jina Reader, qui
    contournerait la décision (page privée, page interdite) au lieu de la
    corriger.
    """


class HTTPStatusError(ValueError):
    """Réponse HTTP en erreur (``status >= 400``) pour une page.

    Porte le statut, parce que la politique ne peut pas être la même pour
    toutes les erreurs : un ``403``/``401``/``429`` n'est pas une page absente
    mais un **refus** — le rendu tiers (Jina) y a une chance, une seule, et
    s'il échoue c'est la page suivante de la réserve qui est lue (4.md §8.2).
    Les autres erreurs gardent le message lisible qui les nomme (``HTTP 404
    pour https://…``), sans quoi la trace ne disait pas pourquoi une page
    manquait.
    """

    def __init__(self, url: str, status: int):
        super().__init__(f"HTTP {status} pour {url}")
        self.url = url
        self.status = int(status)


#: Statuts qui sont un **refus** et non une page absente : le rendu tiers y a
#: une chance (une seule), et sans lui la page suivante de la réserve est lue.
JINA_REFUSAL_STATUSES = frozenset({401, 403, 429})


# Résolution DNS : une recherche web déclenche 10 à 15 fetch (+ redirections),
# souvent sur les mêmes domaines. Le résultat est mémorisé (succès comme échec),
# avec la liste des IP validées : une seule résolution par hôte et par fenêtre.
_DNS_TTL_S = 60.0
_DNS_TIMEOUT_S = _env_float("DNS_TIMEOUT_S", 5.0)
_dns_results: dict[str, tuple[float, str, tuple[str, ...], bool]] = {}
_dns_lock = threading.Lock()

# ``socket.getaddrinfo`` n'a pas de timeout et peut pendre sur un résolveur
# lent : il tourne dans un pool dédié et on attend son résultat avec une
# échéance explicite. Le thread bloqué ne retient donc jamais la page au-delà
# de ``_DNS_TIMEOUT_S``.
_DNS_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="brained-dns"
)

# Résolutions vues depuis l'asynchrone : pool **dédié**, jamais celui par défaut
# de la boucle (``asyncio.to_thread``). ``asyncio.run()`` attend la fin des
# threads du pool par défaut avant de rendre la main : une résolution encore en
# vol à l'échéance ajoutait donc son délai **après** la deadline de la
# recherche — mesuré 43 s pour une deadline de 25 s (25 s de pipeline + 18 s de
# résolutions DNS que la fermeture de la boucle attendait). Un pool à nous
# n'est pas attendu : la recherche rend sa réponse, les résolutions en cours
# finissent en arrière-plan.
_RESOLVE_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="brained-resolve"
)


async def _resolve_public_ips(url: str) -> tuple[str, ...]:
    """:func:`resolve_public_ips` hors de la boucle, sans retarder sa fermeture."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_RESOLVE_POOL, resolve_public_ips, url)


# Extraction et découpage du texte : du **calcul pur** (Trafilatura : lxml +
# regex, 10 à 40 ms par page, puis découpage en passages). Dans la coroutine, il
# bloque la boucle : pendant ce temps, les autres pages du même scraping
# n'avancent plus du tout, ni téléchargement ni lecture, et le scraping devient
# séquentiel sans que rien ne le signale. Deux fils suffisent à recouvrir ce
# calcul par le réseau des autres pages. Pool dédié, comme ``_RESOLVE_POOL`` :
# ``asyncio.run()`` n'attend que le pool par défaut de la boucle.
_CPU_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="brained-parse"
)


def _parse_html_sync(html: str, url: str) -> tuple[str, str, Optional[str]]:
    """Titre, texte principal et date d'une page (calcul bloquant)."""
    title = ""
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
    if m:
        title = re.sub(r"\s+", " ", m.group(1)).strip()
    text, date = extract_main_content(html, url)
    return title, text, date


async def _parse_html(html: str, url: str) -> tuple[str, str, Optional[str]]:
    """:func:`_parse_html_sync` hors de la boucle, qui reste libre pour les I/O."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_CPU_POOL, _parse_html_sync, html, url)


def is_safe_url(url: str) -> bool:
    """Vérifie qu'une URL est publique et sûre (anti-SSRF, niveau synchrone).

    Bloque : schémas non HTTP(S), hosts locaux, IP privées/loopback/link-local,
    endpoint de métadonnées cloud.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        return False
    host = (parts.hostname or "").lower()
    if not host or host in BLOCKED_HOSTNAMES:
        return False
    if host.endswith(".internal") or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
        ):
            return False
    except ValueError:
        # host n'est pas une IP littérale ; on acceptera si le domaine est public
        if host == "169.254.169.254":
            return False
    return True


_GITHUB_BLOB_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([^/?#]+)/([^/?#]+)/blob/([^/?#]+)/([^?#]+)"
)


def _github_blob_parts(url: str) -> Optional[tuple[str, str, str, str]]:
    """(owner, dépôt, ref, chemin) d'une vue fichier GitHub, sinon ``None``."""
    m = _GITHUB_BLOB_RE.match(url or "")
    if not m:
        return None
    path = m.group(4).split("#", 1)[0]
    if not path:
        return None
    return m.group(1), m.group(2), m.group(3), path


def github_raw_url(url: str) -> Optional[str]:
    """URL brute d'une vue fichier GitHub (``.../blob/...``), sinon ``None``.

    GitHub ne sert cette page qu'en HTML (menus, boutons, fil d'ariane) ; le
    texte du fichier est à ``raw.githubusercontent.com``. Le fragment ``#L10``
    est écarté.
    """
    parts = _github_blob_parts(url)
    if parts is None:
        return None
    owner, repo, ref, path = parts
    return f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}"


def github_file_title(url: str) -> str:
    """Titre d'une vue fichier GitHub : ``<owner>/<repo>/<chemin>``, sinon ``""``."""
    parts = _github_blob_parts(url)
    if parts is None:
        return ""
    owner, repo, _ref, path = parts
    return f"{owner}/{repo}/{path}"


def _lookup_public_ips(
    host: str, *, timeout_s: Optional[float] = None
) -> tuple[str, ...]:
    """Résout ``host`` une seule fois et valide **toutes** ses IP.

    - résultat (succès ou erreur) mémorisé ``_DNS_TTL_S`` secondes ;
    - échéance explicite : ``getaddrinfo`` tourne dans un pool dédié et un
      résolveur lent lève ``ValueError`` au lieu de dépasser le délai HTTP ;
    - refuse l'hôte dès qu'une IP est privée/loopback/link-local/réservée.
    """
    host = (host or "").lower()
    if not host:
        raise ValueError("URL sans hôte")
    now = time.monotonic()
    with _dns_lock:
        cached = _dns_results.get(host)
        if cached and cached[0] > now:
            if cached[1]:
                # le type de l'erreur est conservé : un refus de politique
                # (IP non publique) ne doit pas devenir une panne réseau
                raise (RefusedURLError if cached[3] else ValueError)(cached[1])
            return cached[2]
    timeout = timeout_s if timeout_s is not None else _DNS_TIMEOUT_S
    future = _DNS_POOL.submit(socket.getaddrinfo, host, None)
    try:
        infos = future.result(timeout=timeout)
    except concurrent.futures.TimeoutError as e:
        # pas de mise en cache : un résolveur lent peut redevenir rapide, et
        # une erreur mémorisée 60 s priverait la page d'une seconde chance
        raise ValueError(f"résolution DNS trop lente ({timeout:.1f}s) : {host}") from e
    except OSError as e:
        message = f"hôte non résolu : {host}"
        _remember_host(host, message, now)
        raise ValueError(message) from e
    ips: list[str] = []
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError as e:
            message = f"adresse invalide : {ip_str}"
            _remember_host(host, message, now)
            raise ValueError(message) from e
        if ip.version == 6 and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
        ):
            message = f"hôte résolvant une IP non publique : {host} -> {ip_str}"
            _remember_host(host, message, now, refused=True)
            raise RefusedURLError(message)
        ips.append(ip_str)
    if not ips:
        message = f"hôte sans adresse : {host}"
        _remember_host(host, message, now)
        raise ValueError(message)
    # IPv4 d'abord : plus souvent joignable depuis un réseau sans IPv6
    ordered = tuple(sorted(set(ips), key=lambda value: (":" in value, value)))
    _remember_host(host, "", now, ordered)
    return ordered


def _remember_host(
    host: str,
    error: str,
    now: float,
    ips: tuple[str, ...] = (),
    *,
    refused: bool = False,
) -> None:
    with _dns_lock:
        if len(_dns_results) > 512:
            expired = [
                h for h, (exp, _e, _ips, _r) in _dns_results.items() if exp < now
            ]
            for h in expired:
                _dns_results.pop(h, None)
        _dns_results[host] = (now + _DNS_TTL_S, error, ips, refused)


def assert_public_host(url: str) -> None:
    """Vérifie que le host de ``url`` résout uniquement vers des IP publiques.

    ``is_safe_url`` ne bloque que les IP *littérales* : sans cette résolution,
    un domaine pointant vers une IP interne (DNS rebinding) passerait. Le
    résultat est partagé avec :func:`resolve_public_ips` : une seule
    résolution par hôte, pas deux.
    """
    host = (urlsplit(url).hostname or "").lower()
    if not host:
        raise ValueError(f"URL sans hôte : {url}")
    _lookup_public_ips(host)


def resolve_public_ips(
    url: str, *, timeout_s: Optional[float] = None
) -> tuple[str, ...]:
    """IPs **validées publiques** du host de ``url`` (résolution mémorisée).

    Anti DNS rebinding : la connexion HTTP utilisera ensuite ces IPs
    directement (épinglage, voir ``_pinned_get``) au lieu de re-résoudre le
    nom au moment du connect. Toutes les IP sont retournées (IPv4 d'abord)
    pour pouvoir réessayer si la première est injoignable.
    """
    host = (urlsplit(url).hostname or "").lower()
    if not host:
        raise ValueError(f"URL sans hôte : {url}")
    return _lookup_public_ips(host, timeout_s=timeout_s)


# --- Connexion épinglée sur l'IP validée (anti DNS rebinding) -------------
#
# httpcore résout le nom d'hôte dans connect_tcp au moment de la connexion :
# en remplaçant ce host par l'IP validée, la connexion TCP part vers l'IP
# contrôlée, tandis que le SNI TLS et l'en-tête Host conservent le nom
# d'origine (gérés par httpcore via l'origin de la requête). Chaque
# redirection re-résout et re-valide (voir fetch_page).


class _PinnedBackend(httpcore.AsyncNetworkBackend):
    """Backend réseau qui connecte systématiquement à ``ip`` (déjà validée
    publique), quel que soit le nom d'hôte demandé."""

    def __init__(self, ip: str):
        # AutoBackend est le backend par défaut d'httpcore (celui qu'utilise
        # httpx) ; import via le module privé avec repli sur le backend anyio
        # (couverture asyncio) si la structure interne change. httpcore est
        # épinglé >=1.0,<2 dans pyproject.toml.
        try:
            from httpcore._backends.auto import AutoBackend as _DefaultBackend
        except ImportError:  # pragma: no cover
            from httpcore._backends.anyio import AnyIOBackend as _DefaultBackend

        self._ip = ip
        self._inner = _DefaultBackend()

    async def connect_tcp(
        self, host, port, timeout=None, local_address=None, socket_options=None
    ):
        return await self._inner.connect_tcp(
            self._ip,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        return await self._inner.connect_unix_socket(
            path, timeout=timeout, socket_options=socket_options
        )

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


# Un pool httpcore par (boucle d'événements, IP épinglée) : connexions
# réutilisées, mais chaque pool ne contacte jamais qu'une seule IP validée.
# Les pools sont bornés (LRU) et fermés explicitement : sur un serveur qui
# tourne longtemps, un pool par IP visitée finissait par s'accumuler.
_MAX_POOLS_PER_LOOP = max(1, _env_int("HTTP_POOLS", 16))
_pools: (
    "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, "
    "OrderedDict[str, httpcore.AsyncConnectionPool]]"
) = weakref.WeakKeyDictionary()


def _pinned_pool(ip: str) -> "httpcore.AsyncConnectionPool":
    loop = asyncio.get_running_loop()
    by_ip = _pools.get(loop)
    if by_ip is None:
        by_ip = OrderedDict()
        _pools[loop] = by_ip
    pool = by_ip.pop(ip, None)
    if pool is None:
        pool = httpcore.AsyncConnectionPool(network_backend=_PinnedBackend(ip))
    by_ip[ip] = pool  # réinsertion en fin : ordre LRU
    while len(by_ip) > _MAX_POOLS_PER_LOOP:
        _old_ip, old_pool = by_ip.popitem(last=False)
        loop.create_task(_aclose_quietly(old_pool))
    return pool


async def _aclose_quietly(pool) -> None:
    try:
        await pool.aclose()
    except Exception as e:  # pragma: no cover - fermeture de confort
        logger.debug("fermeture du pool httpcore: %s", e)


async def close_pools() -> None:
    """Ferme les pools httpcore de la boucle courante.

    À appeler à l'arrêt d'un serveur long : les connexions ouvertes ne sont
    pas libérées par le ramasse-miettes de façon déterministe.
    """
    loop = asyncio.get_running_loop()
    by_ip: dict[str, "httpcore.AsyncConnectionPool"] = _pools.pop(loop, None) or {}
    for pool in by_ip.values():
        await _aclose_quietly(pool)


async def _pinned_get(
    url: str,
    ip: str,
    *,
    timeout_s: float,
    headers: dict[str, str],
) -> "httpcore.Response":
    """GET via le pool épinglé sur ``ip`` (aucune re-résolution DNS).

    Timeouts client effectifs (connect/read/write/pool) : un hôte muet ne
    bloque pas indéfiniment. La réponse reste streamée.
    """
    # httpcore 1.x : les timeouts se déclarent dans les extensions de la
    # *requête* (lus via request.extensions["timeout"]), pas en argument de
    # handle_async_request() qui ne prend que la requête. À la différence
    # d'httpx, httpcore n'ajoute pas automatiquement l'en-tête Host :
    # il est obligatoire (LocalProtocolError sinon) et doit porter le nom
    # d'hôte d'origine — la connexion TCP, elle, part vers l'IP épinglée.
    host_header = urlsplit(url).netloc
    all_headers = {"Host": host_header, **headers}
    req = httpcore.Request(
        "GET",
        url,
        headers=[
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in all_headers.items()
        ],
        extensions={
            "timeout": {
                "connect": timeout_s,
                "read": timeout_s,
                "write": timeout_s,
                "pool": timeout_s,
            }
        },
    )
    return await _pinned_pool(ip).handle_async_request(req)


async def _pinned_get_any(
    url: str,
    ips: tuple[str, ...],
    *,
    timeout_s: float,
    headers: dict[str, str],
) -> "httpcore.Response":
    """GET épinglé en essayant les IP validées l'une après l'autre.

    Une seule IP était tentée (``ips[0]``) : une IPv6 injoignable alors que
    l'IPv4 répond faisait échouer la page. Les IP sont désormais essayées dans
    l'ordre (IPv4 d'abord) jusqu'à la première qui répond.
    """
    last_exc: Optional[BaseException] = None
    for ip in ips:
        try:
            return await _pinned_get(url, ip, timeout_s=timeout_s, headers=headers)
        except (
            httpcore.ConnectError,
            httpcore.ConnectTimeout,
            httpcore.ConnectionNotAvailable,
        ) as e:
            last_exc = e
            logger.info("connexion %s via %s impossible: %s", url, ip, e)
            continue
    if last_exc is not None:
        raise last_exc
    raise ValueError(f"aucune adresse exploitable pour {url}")


def _charset_of(content_type: str) -> str:
    m = re.search(r"charset=([\w.-]+)", content_type or "", re.IGNORECASE)
    return m.group(1) if m else "utf-8"


def _header(resp: "httpcore.Response", name: str) -> Optional[str]:
    """Lit un en-tête d'une réponse httpcore.

    ``httpcore.Response.headers`` est une liste de tuples ``(bytes, bytes)``
    (pas un objet Headers avec ``.get()``) : balayage insensible à la casse.
    """
    name_b = name.lower().encode("latin-1")
    for key, value in resp.headers:
        if key.lower() == name_b:
            return value.decode("latin-1")
    return None


class RobotsCache:
    """Cache robots.txt par origine (fetch avec les mêmes gardes SSRF).

    Résultat persisté dans un :class:`TTLCache` (mémoire ou Valkey), donc
    partagé entre les requêtes — et entre les processus si BRAINED_CACHE_URL
    est défini.
    """

    def __init__(
        self,
        timeout_s: float = 5.0,
        user_agent: str = "brained-search/0.1",
        cache: Optional[TTLCache] = None,
    ):
        self._timeout_s = timeout_s
        self._user_agent = user_agent
        self._cache = cache

    async def allows(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        key = {"origin": origin, "ua": self._user_agent}
        if self._cache is not None:
            cached = self._cache.get("robots", key)
            if cached is not None:
                return bool(cached)
        allowed = await self._allows_uncached(url, origin)
        if self._cache is not None:
            self._cache.set("robots", key, allowed)
        return allowed

    async def _allows_uncached(self, url: str, origin: str) -> bool:
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(f"{origin}/robots.txt")
        try:
            robots_url = f"{origin}/robots.txt"
            if is_safe_url(robots_url):
                # épinglage : connexion à une IP validée, pas de re-résolution DNS
                ips = await _resolve_public_ips(robots_url)
                resp = await _pinned_get_any(
                    robots_url,
                    ips,
                    timeout_s=self._timeout_s,
                    headers={
                        "User-Agent": self._user_agent,
                        "Accept": "text/plain,*/*",
                    },
                )
                if resp.status == 200:
                    body = await _read_capped(resp, 256 * 1024)
                    rp.parse(body.splitlines())
                else:
                    # ``typeshed`` ne modélise pas les drapeaux posés par
                    # ``urllib.robotparser`` (attributs créés par ``parse``).
                    rp.allow_all = True  # type: ignore[attr-defined]
            else:
                rp.disallow_all = True  # type: ignore[attr-defined]
        except Exception:
            rp.allow_all = True  # type: ignore[attr-defined]  # fail-open robots
        return rp.can_fetch(self._user_agent, url)


async def _read_capped(resp: "httpcore.Response", max_bytes: int) -> str:
    """Lit le corps d'une réponse streamée en s'arrêtant dès ``max_bytes``
    octets lus : une page énorme ne sature jamais la mémoire.

    httpcore 1.x : itération du flux via ``aiter_stream()`` (et non
    ``aiter_bytes()`` qui est une API httpx) ; pas d'attribut ``encoding``,
    le jeu de caractères vient de l'en-tête content-type.
    """
    chunks: list[bytes] = []
    size = 0
    async for chunk in resp.aiter_stream():
        chunks.append(chunk)
        size += len(chunk)
        if size >= max_bytes:
            break
    body = b"".join(chunks)[:max_bytes]
    encoding = _charset_of(_header(resp, "content-type") or "")
    return body.decode(encoding or "utf-8", errors="replace")


async def fetch_page(
    url: str,
    *,
    timeout_s: float = 10.0,
    max_bytes: int = 2_000_000,
    user_agent: str = "brained-search/0.1 (+kotaemon)",
    respect_robots: bool = True,
    robots: Optional[RobotsCache] = None,
) -> str:
    """Télécharge une page en suivant les redirections avec re-vérification SSRF.

    Anti DNS rebinding : à chaque étape (redirection incluse), le host est
    re-résolu, les IP obtenues sont validées publiques, puis la connexion part
    vers l'IP validée (épinglage) — le nom n'est jamais re-résolu au connect.

    Lecture en streaming : retourne le HTML tronqué à ``max_bytes`` octets
    sans jamais lire le corps complet en mémoire. Lève :class:`RefusedURLError`
    quand l'URL est écartée par nos gardes (SSRF, robots.txt) et ``ValueError``
    pour un échec de récupération (HTTP 4xx/5xx, type de contenu).
    """
    current = normalize_url(url)
    for _ in range(MAX_REDIRECTS):
        if not is_safe_url(current):
            raise RefusedURLError(f"URL bloquée (SSRF/private): {current}")
        # résolution DNS : refuse un domaine pointant vers une IP privée, et
        # épingle la connexion sur une IP validée (une seule résolution)
        ips = await _resolve_public_ips(current)
        if respect_robots and robots is not None:
            if not await robots.allows(current):
                raise RefusedURLError(f"robots.txt interdit: {current}")
        resp = await _pinned_get_any(
            current,
            ips,
            timeout_s=timeout_s,
            headers={"User-Agent": user_agent, "Accept": "text/html,*/*"},
        )
        try:
            if resp.status in (301, 302, 303, 307, 308):
                location = _header(resp, "location")
                if not location:
                    raise ValueError("redirection sans Location")
                from urllib.parse import urljoin

                current = normalize_url(urljoin(current, location))
                continue
            if resp.status >= 400:
                raise HTTPStatusError(current, resp.status)
            ctype = _header(resp, "content-type") or ""
            if "html" not in ctype and "text" not in ctype and "xml" not in ctype:
                raise ValueError(f"type de contenu non supporté: {ctype}")
            return await _read_capped(resp, max_bytes)
        finally:
            await resp.aclose()
    raise ValueError("trop de redirections")


def extract_main_content(html: str, url: str) -> tuple[str, Optional[str]]:
    """Stratégie A : extraction du contenu principal avec Trafilatura (Apache-2.0,
    ~10-42 ms/page, F1=0.955 benchmark ScrapingHub). Menus/pub écartés.

    Retourne (texte, date_de_publication_si_trouvée).
    """
    try:
        import trafilatura

        result = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        )
        date = None
        try:
            meta = trafilatura.extract_metadata(html, default_url=url)
            if meta is not None and getattr(meta, "date", None):
                date = str(meta.date)
        except Exception:
            pass
        if result:
            return result, date
    except ImportError:
        logger.debug("trafilatura non installé, repli strip-tags")
    # repli basique : script/style retirés, balises supprimées
    text = re.sub(
        r"(?is)<(script|style|nav|footer|header|aside|form)[^>]*>.*?</\1>", " ", html
    )
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(), None


async def extract_via_jina(
    url: str,
    *,
    jina_base: str = "https://r.jina.ai/",
    jina_api_key: str = "",
    timeout_s: float = 20.0,
    max_bytes: int = 2_000_000,
    min_chars: int = 200,
) -> Optional[tuple[str, Optional[str], str]]:
    """Stratégie B : Jina Reader API (``https://r.jina.ai/<url>``) en fallback.

    Utile pour les pages JS (SPA), protégées, binaires (PDF) ou dont le
    téléchargement direct échoue, que Trafilatura ne rend pas.
    Lecture streamée tronquée à ``max_bytes`` octets (idem fetch_page), via
    connexion épinglée sur l'IP validée de l'hôte Jina.
    Le contenu reste une donnée non fiable. Retourne (texte_markdown, date,
    titre) ou None si la page est trop courte ou l'appel échoue. Un corps qui
    ne fait que relater l'erreur de la cible (« Target URL returned error
    404 ») est refusé : il ne doit pas devenir le contenu de la page.
    """
    if not is_safe_url(url):
        return None
    headers = {"Accept": "text/plain"}
    if jina_api_key:
        headers["Authorization"] = f"Bearer {jina_api_key}"
    jina_url = f"{jina_base}{url}"
    try:
        if not is_safe_url(jina_url):
            return None
        ips = await _resolve_public_ips(jina_url)
        resp = await _pinned_get_any(
            jina_url, ips, timeout_s=timeout_s, headers=headers
        )
        try:
            if resp.status >= 400:
                return None
            text = await _read_capped(resp, max_bytes)
        finally:
            await resp.aclose()
        if len(text) < min_chars:
            return None
        if re.search(r"(?i)target url returned error", text):
            return None
        # Jina renvoie souvent "Title: ...\nURL: ...\nPublished: ...\n\n<contenu>"
        date = None
        title = ""
        m = re.search(r"(?im)^(?:Published|Date):\s*(.+)$", text)
        if m:
            date = m.group(1).strip()
        m = re.search(r"(?im)^Title:\s*(.+)$", text)
        if m:
            title = m.group(1).strip()
        return text, date, title
    except Exception as e:
        logger.info("jina reader fallback failed %s: %s", url, e)
        return None


# Caches de processus, indexés par TTL (le backend réel — mémoire ou Valkey
# via BRAINED_CACHE_URL — est résolu paresseusement par TTLCache). Les TTL
# viennent de BrainedSearchConfig, avec repli sur l'environnement.
_page_caches: dict[int, TTLCache] = {}
_robots_caches: dict[tuple[str, int], RobotsCache] = {}


def _get_page_cache(ttl_s: Optional[int] = None) -> TTLCache:
    ttl = int(ttl_s) if ttl_s else _env_int("PAGE_CACHE_TTL_S", 3600)
    cache = _page_caches.get(ttl)
    if cache is None:
        cache = TTLCache(ttl_s=ttl, prefix="brained_page")
        _page_caches[ttl] = cache
    return cache


def _get_robots_cache(user_agent: str, ttl_s: Optional[int] = None) -> RobotsCache:
    """Une instance RobotsCache par (user-agent, TTL), partagée entre requêtes."""
    ttl = int(ttl_s) if ttl_s else _env_int("ROBOTS_CACHE_TTL_S", 21600)
    key = (user_agent, ttl)
    cache = _robots_caches.get(key)
    if cache is None:
        cache = RobotsCache(
            user_agent=user_agent,
            cache=TTLCache(ttl_s=ttl, prefix="brained_robots"),
        )
        _robots_caches[key] = cache
    return cache


async def extract_page_content(
    url: str,
    *,
    timeout_s: float = 10.0,
    max_bytes: int = 2_000_000,
    user_agent: str = "brained-search/0.1 (+kotaemon)",
    respect_robots: bool = True,
    robots: Optional[RobotsCache] = None,
    jina_base: str = "https://r.jina.ai/",
    jina_api_key: str = "",
    use_jina_fallback: bool = True,
    min_trafilatura_chars: int = 400,
    page_cache: Optional[TTLCache] = None,
    use_cache: bool = True,
) -> tuple[str, str, Optional[str]]:
    """Cascade hybride : Trafilatura d'abord, Jina Reader en repli.

    Retourne (title, texte, date). Les extractions réussies sont mises en
    cache (``page_cache``, sinon TTL BRAINED_PAGE_CACHE_TTL_S, défaut 1 h).

    Le repli Jina couvre maintenant **tous** les échecs de la voie locale :
    page trop courte (SPA), erreur HTTP (4xx/5xx), délai de lecture et type de
    contenu binaire (PDF). Il ne couvre pas un :class:`RefusedURLError` (SSRF,
    robots.txt, IP non publique) : envoyer la page à un tiers contournerait la
    décision au lieu de la rattraper.

    Un refus (``401``/``403``/``429``) suit la même règle avec une garantie de
    plus : **un seul** essai tiers, jamais de nouvelle tentative sur la même
    page. S'il ne rend rien, l'erreur remonte (le statut y est conservé) et
    l'appelant lit la page suivante de la réserve (4.md §8.2).

    La clé de cache inclut le mode de récupération : ``respect_robots`` et le
    repli Jina changent le contenu obtenu, donc une page mise en cache sans
    robots.txt ne doit pas être resservie à une requête qui l'exige.
    """
    page_cache = page_cache if page_cache is not None else _get_page_cache()
    cache_key = {
        "url": normalize_url(url),
        "ua": user_agent,
        "robots": bool(respect_robots),
        "jina": bool(use_jina_fallback),
        "jina_base": jina_base if use_jina_fallback else "",
        "max_bytes": int(max_bytes),
    }
    if use_cache:
        cached = page_cache.get("page", cache_key)
        if cached is not None:
            return cached["title"], cached["text"], cached.get("date")

    def _remember(title: str, text: str, date: Optional[str]):
        if use_cache and len(text) >= min_trafilatura_chars:
            page_cache.set(
                "page", cache_key, {"title": title, "text": text, "date": date}
            )
        return title, text, date

    # Vue fichier GitHub : lire le texte brut, pas la page HTML qui l'entoure.
    # Tout échec (robots.txt, HTTP, délai, corps vide ou binaire) retombe sur la
    # lecture normale ci-dessous : cette voie ne retire jamais une page.
    raw_url = github_raw_url(url)
    if raw_url:
        try:
            raw_text = await fetch_page(
                raw_url,
                timeout_s=timeout_s,
                max_bytes=max_bytes,
                user_agent=user_agent,
                respect_robots=respect_robots,
                robots=robots,
            )
        except Exception as e:
            logger.info("lecture brute de %s en échec (%s)", raw_url, e)
        else:
            if raw_text.strip() and "\x00" not in raw_text:
                return _remember(github_file_title(url), raw_text, None)

    try:
        html = await fetch_page(
            url,
            timeout_s=timeout_s,
            max_bytes=max_bytes,
            user_agent=user_agent,
            respect_robots=respect_robots,
            robots=robots,
        )
    except RefusedURLError:
        raise
    except Exception as e:
        # page inaccessible : le repli Jina n'était tenté que sur une page
        # *courte*, donc un 403, un 404, un délai de lecture ou un PDF perdait
        # la page alors qu'un rendu tiers pouvait la fournir.
        # Politique (4.md §8.2) : **un seul** essai tiers, quel que soit
        # l'échec — un 403 compris, qui est un refus et non une page absente.
        # S'il ne rend rien, l'erreur remonte et l'appelant lit la page
        # suivante de la réserve au lieu de réessayer celle-ci.
        status = getattr(e, "status", None)
        if not use_jina_fallback:
            if status in JINA_REFUSAL_STATUSES:
                raise HTTPStatusError(url, status) from e
            raise
        logger.info(
            "lecture de %s en échec (%s), un seul essai via Jina Reader", url, e
        )
        jina = await extract_via_jina(
            url,
            jina_base=jina_base,
            jina_api_key=jina_api_key,
            timeout_s=timeout_s * 2,
            max_bytes=max_bytes,
            min_chars=min_trafilatura_chars,
        )
        if jina is None:
            raise
        text, date, title = jina
        return _remember(title, text, date)

    # titre + extraction Trafilatura : calcul pur, hors de la boucle (voir
    # ``_CPU_POOL``), sinon les autres pages du scraping attendent
    title, text, date = await _parse_html(html, url)
    if len(text) < min_trafilatura_chars and use_jina_fallback:
        # page SPA / protégée : fallback Jina Reader (rend le JavaScript)
        jina = await extract_via_jina(
            url,
            jina_base=jina_base,
            jina_api_key=jina_api_key,
            timeout_s=timeout_s * 2,
            max_bytes=max_bytes,
        )
        if jina and len(jina[0]) > len(text):
            text, jina_date, jina_title = jina
            date = date or jina_date
            title = title or jina_title
    return _remember(title, text, date)


def html_to_passages(
    text: str,
    *,
    url: str,
    title: str = "",
    date: Optional[str] = None,
    passage_chars: int = 1200,
) -> list[dict]:
    """Découpe le texte nettoyé en passages de taille homogène (même ordre de
    grandeur que les chunks RAG pour un reranking équitable)."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    passages: list[dict] = []
    paras = [p.strip() for p in re.split(r"\n+|(?<=[.!?])\s+", text) if p.strip()]

    def hard_split(para: str) -> list[str]:
        """Tronque un paragraphe trop long sur une frontière de mot."""
        if len(para) <= passage_chars:
            return [para]
        words, out, buf = para.split(), [], ""
        for w in words:
            if len(buf) + len(w) + 1 > passage_chars and buf:
                out.append(buf)
                buf = w
            else:
                buf = f"{buf} {w}".strip()
        if buf:
            out.append(buf)
        return out

    buf = ""
    for para in paras:
        for piece in hard_split(para):
            if len(buf) + len(piece) + 1 > passage_chars and buf:
                passages.append(buf.strip())
                buf = piece
            else:
                buf = f"{buf} {piece}".strip()
    if buf:
        passages.append(buf.strip())
    return [
        {"text": p, "url": url, "title": title, "date": date}
        for p in passages
        if len(p) > 40  # écarte les miettes (menus, pubs résiduelles)
    ]


async def scrape_urls(
    urls: list[str],
    *,
    timeout_s: float = 10.0,
    max_bytes: int = 2_000_000,
    user_agent: str = "brained-search/0.1 (+kotaemon)",
    respect_robots: bool = True,
    passage_chars: int = 1200,
    max_concurrency: int = 7,
    jina_base: str = "https://r.jina.ai/",
    jina_api_key: str = "",
    use_jina_fallback: bool = True,
    page_cache_ttl_s: Optional[int] = None,
    robots_cache_ttl_s: Optional[int] = None,
    use_cache: bool = True,
    budget_s: Optional[float] = None,
) -> tuple[list[dict], list[dict]]:
    """Scrape une liste d'URL en parallèle limité (cascade Trafilatura -> Jina).

    Retourne (passages, erreurs) où chaque passage est un dict
    {text, url, title, date} et chaque erreur {url, error}. ``use_cache`` à
    False ignore le cache de pages (bouton « ignorer le cache »).

    ``budget_s`` borne l'**ensemble** du scraping : chaque page reçoit le temps
    qui reste à l'échéance commune, et les pages déjà lues sont rendues même
    quand les autres sont coupées. Sans ce plafond, une seule page lente
    consommait le budget de la recherche entière et l'appelant perdait toutes
    les pages (voir ``orchestrator._retrieve``). Une page dont le budget est
    épuisé **avant** son tour n'est pas lancée, et toutes les pages non lues
    (jamais lancées ou coupées en vol) sont résumées par **une seule** erreur
    ``{"url": "", "error": …}`` : huit erreurs identiques ne disaient rien de
    plus et polluaient la trace.
    """
    robots = (
        _get_robots_cache(user_agent, robots_cache_ttl_s) if respect_robots else None
    )
    page_cache = _get_page_cache(page_cache_ttl_s)
    sem = asyncio.Semaphore(max_concurrency)
    passages: list[dict] = []
    errors: list[dict] = []
    # pages que le budget n'a pas laissé lire : jamais lancées (l'échéance était
    # passée avant leur tour) ou coupées en vol. Une seule erreur les résume plus
    # bas — huit lignes identiques n'apprenaient rien à l'appelant.
    unread: list[str] = []
    loop = asyncio.get_running_loop()
    deadline = None if budget_s is None else loop.time() + max(0.1, float(budget_s))
    fetch_kwargs = dict(
        timeout_s=timeout_s,
        max_bytes=max_bytes,
        user_agent=user_agent,
        respect_robots=respect_robots,
        robots=robots,
        jina_base=jina_base,
        jina_api_key=jina_api_key,
        use_jina_fallback=use_jina_fallback,
        page_cache=page_cache,
        use_cache=use_cache,
    )

    async def one(url: str):
        async with sem:
            try:
                if deadline is None:
                    title, text, date = await extract_page_content(url, **fetch_kwargs)
                else:
                    left = deadline - loop.time()
                    if left <= 0:
                        # page jamais commencée : le budget est déjà passé, la
                        # lancer ne peut que produire une erreur de plus
                        unread.append(url)
                        return
                    title, text, date = await asyncio.wait_for(
                        extract_page_content(url, **fetch_kwargs), timeout=left
                    )
                # page de suivi JavaScript : le texte extrait n'est que le menu
                # et les mentions du site. Le rendre comme passage faisait
                # remonter une vidéo YouTube au-dessus des vraies pages
                # (mesuré 2026-12-02, fast_search « Rust vs C++ »). Le test et
                # le découpage sont du calcul pur, hors de la boucle.
                chrome = functools.partial(looks_like_page_chrome, text)
                if await loop.run_in_executor(_CPU_POOL, chrome):
                    raise ValueError(
                        "contenu non exploitable (habillage du site seulement)"
                    )
                # découpage en passages : même calcul pur, hors de la boucle
                split = functools.partial(
                    html_to_passages,
                    text,
                    url=url,
                    title=title,
                    date=date,
                    passage_chars=passage_chars,
                )
                pages = await loop.run_in_executor(_CPU_POOL, split)
                if not pages and not looks_like_page_chrome(text):
                    # texte présent mais aucune phrase exploitable : même cause
                    raise ValueError("contenu non exploitable (aucun passage)")
                passages.extend(pages)
            except asyncio.TimeoutError:
                # ``asyncio`` ne donne aucun texte : l'erreur doit dire pourquoi
                logger.info("scrape budget exhausted for %s", url)
                unread.append(url)
            except Exception as e:
                logger.info("scrape failed %s: %s", url, e)
                errors.append({"url": url, "error": str(e)})

    await asyncio.gather(*(one(u) for u in urls))
    if unread:
        logger.info(
            "scrape budget exhausted (%g s): %d/%d page(s) not read",
            budget_s,
            len(unread),
            len(urls),
        )
        errors.append(
            {
                "url": "",
                "error": (
                    f"budget de scraping épuisé ({budget_s:.0f} s) : "
                    f"{len(unread)} page(s) sur {len(urls)} non lues"
                ),
            }
        )
    return passages, errors
