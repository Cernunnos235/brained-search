"""Liste noire de domaines : le filtrage « agressif » du canal Baidu (§4.25).

Baidu renvoie massivement des résultats qui n'ont aucune valeur de preuve pour
une recherche technique ou scientifique :

- **开发者搜索** (``kaifa.baidu.com``) : l'agrégateur de développement de Baidu,
  qui renvoie une page de résultats plutôt que le document lui-même ;
- les fermes de contenu qui recopient la documentation officielle
  (``csdn.net``), les réponses recopiées (``zhihu.com``) et les billets
  recyclés (``juejin.cn``).

D'où **une seule liste, deux usages** — c'est la même liste qui décide, donc les
deux filtres ne peuvent pas diverger :

- :meth:`DomainBlocklist.query_suffix` : les opérateurs ``-site:`` ajoutés à la
  requête envoyée au moteur (Baidu comprend ``site:`` et ``-site:``) ;
- :meth:`DomainBlocklist.blocks` : le rejet **après** parsing, indispensable
  parce qu'un moteur ne respecte pas toujours les opérateurs d'exclusion.

La liste de départ est modifiable (``BRAINED_BAIDU_BLOCK_DOMAINS``) et peut être
**étendue** par un ou plusieurs fichiers au format **uBlacklist**
(``BRAINED_UBLACKLIST_FILES``),
c'est-à-dire les listes publiques que les navigateurs chargent pour masquer des
domaines dans les résultats de recherche.

Formats acceptés dans un fichier uBlacklist (un motif par ligne) ::

    # commentaire            ! commentaire aussi
    site:csdn.net            # règle « site: »
    csdn.net                 # domaine nu
    *.csdn.net               # joker de sous-domaine
    *://*.csdn.net/*         # motif d'URL uBlacklist classique
    example.com/path         # le chemin est ignoré (seul l'hôte compte)

Sont ignorées, avec un avertissement unique : les règles de masquage d'éléments
(``example.com##.ad``), les expressions régulières (``/.../``) et les motifs
dont aucun hôte ne peut être extrait.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlsplit

from ..config import DEFAULT_BLOCKED_DOMAINS

logger = logging.getLogger(__name__)

#: Hôtes de redirection de Baidu : la page cible n'est pas connue avant
#: d'avoir suivi la redirection, et une URL ``www.baidu.com/link?url=…`` n'est
#: ni citable ni distinguable d'un résultat publicitaire. Rejetée avant tout
#: scraping (le coût de la page est alors payé pour un rebond).
REDIRECT_HOSTS: tuple[str, ...] = ("baidu.com", "baiducontent.com")

#: Chemins qui trahissent une redirection Baidu (``/link?url=``, ``/sf/vsearch``).
_REDIRECT_PATHS = ("/link", "/sf/vsearch")

_WARNED_PATTERNS: set[str] = set()


def normalize_domain(value: str) -> str:
    """Ramène un motif de liste noire à un domaine comparable.

    ``*://*.csdn.net/*``, ``*.csdn.net``, ``site:csdn.net`` et ``csdn.net``
    donnent tous ``csdn.net`` ; un chemin, un schéma, un port ou un suffixe
    ``www`` sont retirés. Rend ``""`` quand aucun hôte ne peut être extrait.
    """
    text = str(value or "").strip().lower()
    if not text:
        return ""
    # uBlacklist / Adblock : masquage d'éléments, expressions régulières
    if "##" in text or text.startswith("/") and text.endswith("/"):
        return ""
    for prefix in ("site:", "+site:"):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    if text.startswith("*://"):
        # motif d'URL uBlacklist : ``*://*.example.com/*`` — ``urlsplit`` ne
        # connaît pas le schéma ``*``, on le remplace par un schéma quelconque
        text = "http://" + text[4:]
    if "://" in text:
        text = urlsplit(text).hostname or ""
    elif text.startswith("//"):
        text = urlsplit("http:" + text).hostname or ""
    else:
        text = text.split("/", 1)[0]
        text = text.split("?", 1)[0].split("#", 1)[0]
        text = text.split(":", 1)[0]
    text = text.strip().strip(".").lower()
    if text.startswith("*."):
        text = text[2:]
    if text.startswith("www."):
        text = text[4:]
    if not text or "*" in text or " " in text or "." not in text:
        return ""
    return text


def parse_ublacklist(text: str) -> list[str]:
    """Domaines d'un fichier (ou d'un texte) au format uBlacklist.

    Les lignes vides, les commentaires (``#``, ``!``) et les motifs
    inexploitables (masquage d'éléments, expression régulière) sont ignorés ;
    l'ordre du fichier est conservé et les doublons sont écartés.
    """
    domains: list[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "!", "[")):
            continue
        domain = normalize_domain(line)
        if not domain:
            if line not in _WARNED_PATTERNS:
                _WARNED_PATTERNS.add(line)
                logger.warning(
                    "uBlacklist : motif ignoré (aucun hôte extractible) : %s", line
                )
            continue
        if domain not in domains:
            domains.append(domain)
    return domains


def load_ublacklist(paths: Iterable[str]) -> list[str]:
    """Domaines des fichiers uBlacklist lisibles (un fichier absent est ignoré)."""
    domains: list[str] = []
    for path in paths or []:
        text = str(path or "").strip()
        if not text:
            continue
        try:
            content = (
                Path(text).expanduser().read_text(encoding="utf-8", errors="replace")
            )
        except OSError as exc:
            logger.warning("uBlacklist : fichier illisible (%s) : %s", exc, text)
            continue
        for domain in parse_ublacklist(content):
            if domain not in domains:
                domains.append(domain)
    return domains


class DomainBlocklist:
    """Domaines rejetés, avec les deux filtres qui en dérivent.

    ``domains`` vient de la configuration (liste de départ + fichier(s)
    uBlacklist) ; une liste vide **ne bloque rien** et n'ajoute aucun opérateur
    (``BRAINED_BAIDU_BLOCK_DOMAINS=""`` désactive le filtrage).
    """

    def __init__(
        self,
        domains: Optional[Iterable[str]] = None,
        files: Optional[Iterable[str]] = None,
    ):
        self.domains: list[str] = []
        for value in domains if domains is not None else DEFAULT_BLOCKED_DOMAINS:
            domain = normalize_domain(value)
            if domain and domain not in self.domains:
                self.domains.append(domain)
        for domain in load_ublacklist(files or []):
            if domain not in self.domains:
                self.domains.append(domain)

    def __bool__(self) -> bool:
        return bool(self.domains)

    def __repr__(self) -> str:  # pragma: no cover - confort de débogage
        return f"DomainBlocklist({', '.join(self.domains)})"

    @property
    def redirect_hosts(self) -> tuple[str, ...]:
        """Hôtes de redirection, retirés de la liste pour rester lisibles."""
        return REDIRECT_HOSTS

    def blocks(self, url_or_host: str) -> bool:
        """Vrai quand l'URL (ou l'hôte) appartient à un domaine bloqué.

        Un domaine bloque aussi ses sous-domaines (``csdn.net`` bloque
        ``blog.csdn.net``) ; un suffixe qui n'est pas un domaine
        (``notcsdn.net``) n'est pas bloqué.
        """
        if not self.domains:
            return False
        host = _host_of(url_or_host)
        if not host:
            return False
        return any(host == d or host.endswith("." + d) for d in self.domains)

    @staticmethod
    def is_redirect(url: str) -> bool:
        """Vrai pour une URL de redirection Baidu, inutilisable comme source."""
        parts = urlsplit(str(url or ""))
        host = (parts.hostname or "").lower()
        if not host:
            return False
        if not any(host == h or host.endswith("." + h) for h in REDIRECT_HOSTS):
            return False
        return any(parts.path.startswith(p) for p in _REDIRECT_PATHS)

    def query_suffix(self) -> str:
        """Opérateurs ``-site:`` à ajouter à la requête (chaîne vide si aucun)."""
        return "".join(f" -site:{domain}" for domain in self.domains)

    def describe(self) -> str:
        """Phrase courte pour la trace et les tests."""
        if not self.domains:
            return "aucun domaine bloqué"
        return "bloqués : " + ", ".join(self.domains)


def _host_of(value: str) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    if "://" in text or text.startswith("//"):
        return (
            urlsplit(text if "://" in text else "http:" + text).hostname or ""
        ).lower()
    return text.split("/", 1)[0].split(":", 1)[0].strip(".")


def baidu_query(query: str, blocklist: DomainBlocklist) -> str:
    """Requête envoyée à Baidu : la requête de l'ensemble + les exclusions.

    Les exclusions ne sont ajoutées qu'une fois (un appelant qui les a déjà
    écrites n'obtient pas ``-site:csdn.net -site:csdn.net``), et jamais sur une
    requête vide.
    """
    text = " ".join(str(query or "").split())
    if not text:
        return text
    suffix = "".join(
        f" -site:{domain}"
        for domain in blocklist.domains
        if f"-site:{domain}" not in text
    )
    return text + suffix
