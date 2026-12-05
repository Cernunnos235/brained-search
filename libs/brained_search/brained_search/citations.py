"""Vérification des citations, sans LLM (gratuit et fiable).

La vérification prouve qu'une citation *existe* et qu'elle est *lexicalement
soutenue* par sa source : les mots pleins de l'affirmation doivent être
présents dans le passage. Elle ne prouve pas qu'elle *soutient* l'affirmation
au sens logique (négations, entités proches) — d'où le prompt de sum_LLM qui doit
rattacher chaque affirmation à un passage, plus cette vérification.

Trois écueils évités ici :
- comparer une affirmation courte au passage entier donnerait un ratio
  minuscule (tout échouait) : on mesure le **recouvrement des mots pleins** de
  l'affirmation, pas une ressemblance globale ;
- une normalisation limitée à ``[a-z0-9]`` détruirait les écritures non
  latines (CJK, arabe, cyrillique) : la normalisation est unicode ;
- une phrase quasi identique mais portant une **négation** ou une autre entité
  (« PostgreSQL » au lieu de « SQLite ») ne doit pas passer.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Optional

# mots outils : ils n'apportent aucune preuve de soutien
_STOPWORDS = frozenset(
    """
    a au aux avec ce ces cet cette dans de des du elle elles en et eux il ils
    je la le les leur leurs lui ma mais me meme mes moi mon ne nos notre nous
    on ou par pas plus pour qu que quel quelle qui sa se ses son sont sur ta
    te tes toi ton tu un une vos votre vous y d l s n c j m t
    ainsi alors aussi autre autres cela ceci chaque chez comme comment donc
    dont encore entre fait lors plusieurs puis quand sans si tout tous toute
    toutes tres
    the a an and are as at be been but by for from has have in into is it its
    of on or our that the their them then these this those to was were with
    """.split()
)

# marqueurs de négation : une affirmation niée n'est pas soutenue par un
# passage purement affirmatif (et inversement)
_NEGATIONS = frozenset(
    """
    ne n pas jamais aucun aucune rien sans non ni not no never none without
    """.split()
)


def normalize_for_match(text: str) -> str:
    """Normalisation unicode pour la comparaison citation/source.

    Conserve les lettres et chiffres de **toutes** les écritures (les signes
    diacritiques sont retirés), remplace la ponctuation par des espaces.
    """
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = "".join(c if c.isalnum() else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


def _content_tokens(words: list[str]) -> list[str]:
    """Mots porteurs de sens (hors mots outils et mots très courts)."""
    return [w for w in words if len(w) > 2 and w not in _STOPWORDS]


def _has_negation(words) -> bool:
    return any(w in _NEGATIONS for w in words)


def verify_quote(quote: str, source_text: str, threshold: float = 0.85) -> bool:
    """Vrai si ``quote`` est présente dans ``source_text`` et lexicalement étayée.

    - copie exacte (après normalisation) → vrai ;
    - sinon : part des mots pleins de la citation retrouvés dans la source
      (``threshold``, 0.6 pour une affirmation), avec au plus un mot plein
      absent par tranche de quatre, et sans inversion de négation.
    """
    q = normalize_for_match(quote)
    s = normalize_for_match(source_text)
    if not q or not s:
        return False
    if q in s:
        return True
    q_words = q.split()
    q_content = _content_tokens(q_words)
    # moins de deux mots pleins : rien de démontrable
    if len(q_content) < 2:
        return False
    s_words = s.split()
    s_set = set(s_words)
    missing = [w for w in q_content if w not in s_set]
    coverage = 1.0 - len(missing) / len(q_content)
    max_missing = max(1, len(q_content) // 4)
    if coverage < threshold or len(missing) > max_missing:
        return False
    if _has_negation(q_words) and not _has_negation(s_words):
        return False
    # garde-fou d'ordre : SequenceMatcher sert de départage sur les mots
    # présents, sans exiger une quasi-identité (les affirmations sont des
    # paraphrases réparties sur plusieurs phrases)
    present = [w for w in q_content if w in s_set]
    ratio = SequenceMatcher(None, " ".join(present), " ".join(q_content)).ratio()
    return ratio >= 0.5


VERIFIER_PROMPT = """Tu es un juge NLI (implication textuelle). On te donne une AFFIRMATION
produite par un moteur de synthèse et un PASSAGE source.

Décide si le passage SUPPORTE logiquement l'affirmation (peut être une
paraphrase), la RÉFUTE, ou si c'est INDÉTERMINÉ.

Affirmation :
{claim}

Passage source :
{passage}

Réponds UNIQUEMENT par un seul mot : SUPPORTED, REFUTED ou UNKNOWN.
"""


def build_verifier_prompt(claim: str, passage: str) -> str:
    return VERIFIER_PROMPT.format(claim=claim, passage=passage[:4000])


_VERDICT_RE = re.compile(r"\b(SUPPORTED|REFUTED|UNKNOWN|NOT SUPPORTED|UNSUPPORTED|UNCLEAR)\b", re.IGNORECASE)


def parse_verifier_verdict(raw: str) -> Optional[bool]:
    """Interprète la sortie d'un LLM juge : SUPPORTED -> True, REFUTED (ou
    NOT SUPPORTED / UNSUPPORTED) -> False, UNKNOWN/UNCLEAR ou absent -> None.

    Les négations sont prioritaires sur 'SUPPORTED' pour éviter de lire
    « NOT SUPPORTED » comme un support.
    """
    if not raw:
        return None
    verdicts = _VERDICT_RE.findall(raw)
    if not verdicts:
        return None
    last = verdicts[-1].upper()
    if last in ("REFUTED", "NOT SUPPORTED", "UNSUPPORTED"):
        return False
    if last == "SUPPORTED":
        return True
    return None
