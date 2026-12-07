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
    # Les séparateurs décimaux sont conservés *entre deux chiffres* avant de
    # retirer la ponctuation : ``12,5`` et ``12.50`` restent comparables.
    mark = chr(0xE000)
    text = re.sub(r"(?<=\d)[.,](?=\d)", mark, text)
    text = "".join(c if c.isalnum() or c == mark else " " for c in text)
    text = text.replace(mark, ".")
    return re.sub(r"\s+", " ", text).strip()


def _content_tokens(words: list[str]) -> list[str]:
    """Mots porteurs de sens (hors mots outils et mots très courts).

    Les nombres restent probants même quand ils font moins de trois
    caractères (``12 %``, ``GPT 4``) : les écarter laisserait passer une année
    ou un chiffre faux. Les marqueurs de négation restent aussi probants, même
    courts (``ne``, ``no``, ``non``), pour le contrôle de symétrie.
    """
    return [
        w
        for w in words
        if (w in _NEGATIONS or len(w) > 2 or any(c.isdigit() for c in w))
        and w not in _STOPWORDS
    ]


def _has_negation(words) -> bool:
    return any(w in _NEGATIONS for w in words)


_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set[str]:
    """Nombres normalisés (``12,5`` et ``12.50`` deviennent ``12.5``)."""
    found = set()
    for raw in _NUMBER_RE.findall(text or ""):
        value = raw.replace(",", ".")
        try:
            number = float(value)
        except ValueError:
            found.add(value)
            continue
        found.add(str(int(number)) if number.is_integer() else str(number))
    return found


def _sentence_parts(text: str) -> list[str]:
    """Phrases brutes, sans filtrer les plus pauvres en mots pleins."""
    flat = re.sub(r"\s+", " ", (text or "").strip())
    if not flat:
        return []
    parts = re.split(r"(?<=[.!?。！？])\s+(?=\D)|\n+", flat)
    return [part.strip() for part in parts if part.strip()]


def claim_segments(text: str) -> list[str]:
    """Phrases probantes d'une affirmation, contrôlées séparément.

    Une affirmation peut être étayée par plusieurs passages : chaque phrase
    doit alors trouver son support, au lieu de tronquer le texte aux 200
    premiers caractères (l'ancienne fin de phrase n'était jamais vérifiée).
    """
    return [
        part
        for part in _sentence_parts(text)
        if len(_content_tokens(normalize_for_match(part).split())) >= 2
    ]


def _canonical_number_token(word: str) -> str:
    """``12.50`` et ``12,50`` deviennent ``12.5`` pour la comparaison."""
    if not re.fullmatch(r"\d+(?:\.\d+)?", word or ""):
        return word
    try:
        number = float(word)
    except ValueError:
        return word
    return str(int(number)) if number.is_integer() else str(number)


def _source_windows(text: str) -> list[str]:
    """Fenêtres de 1 à 3 phrases normalisées de la source.

    La négation n'a de sens que dans son contexte : comparer une affirmation à
    un passage entier contenant un « ne…pas » sans rapport produirait un faux
    rejet. Les fenêtres courtes localisent la phrase probante ; les fenêtres de
    deux et trois phrases gardent les paraphrases qui enjambent une coupure.
    """
    sentences = [normalize_for_match(part) for part in _sentence_parts(text)]
    sentences = [part for part in sentences if part]
    if not sentences:
        return []
    if len(sentences) == 1:
        return sentences
    windows: list[str] = []
    for size in (1, 2, 3):
        for index in range(len(sentences) - size + 1):
            window = " ".join(sentences[index : index + size])
            if window not in windows:
                windows.append(window)
    return windows


def _verify_against(q: str, s: str, threshold: float) -> bool:
    """Compare deux textes déjà normalisés."""
    q_words = q.split()
    q_content = _content_tokens(q_words)
    if len(q_content) < 2:
        return False
    if not _numbers(q) <= _numbers(s):
        return False
    q_content = [_canonical_number_token(w) for w in q_content]
    s_words = s.split()
    s_set = {_canonical_number_token(w) for w in s_words}
    missing = [w for w in q_content if w not in s_set]
    coverage = 1.0 - len(missing) / len(q_content)
    max_missing = max(1, len(q_content) // 4)
    if coverage < threshold or len(missing) > max_missing:
        return False
    if _has_negation(q_words) != _has_negation(s_words):
        return False
    present = [w for w in q_content if w in s_set]
    ratio = SequenceMatcher(None, " ".join(present), " ".join(q_content)).ratio()
    return ratio >= 0.5


def verify_quote(quote: str, source_text: str, threshold: float = 0.85) -> bool:
    """Vrai si ``quote`` est lexicalement étayée par ``source_text``.

    - copie exacte (après normalisation) → vrai ;
    - sinon, chaque fenêtre de 1 à 3 phrases de la source est essayée : une
      inversion de négation (dans un sens ou dans l'autre) et un nombre de la
      citation absent de la source sont rédhibitoires ;
    - la couverture des mots pleins doit atteindre ``threshold`` (0.6 pour une
      affirmation), avec au plus un mot plein absent par tranche de quatre, et
      le garde-fou d'ordre ``SequenceMatcher`` doit rester ≥ 0.5.
    """
    q = normalize_for_match(quote)
    s = normalize_for_match(source_text)
    if not q or not s:
        return False
    if q in s:
        return True
    return any(
        _verify_against(q, window, threshold) for window in _source_windows(source_text)
    )


def supported_segments(claim: str, source: str, threshold: float = 0.6) -> list[str]:
    """Phrases de ``claim`` que ce passage source étaye réellement.

    Sert à ne créditer que les passages cités qui apportent une preuve, au lieu
    de marquer vérifiés tous les ids fournis par le modèle.
    """
    if not source or not source.strip():
        return []
    return [
        segment
        for segment in claim_segments(claim)
        if verify_quote(segment, source, threshold)
    ]


def verify_claim(claim: str, sources: list[str], threshold: float = 0.6) -> bool:
    """Vrai si **chaque phrase probante** de l'affirmation est étayée.

    ``sources`` contient les textes des passages cités : une phrase peut être
    soutenue par l'un, une autre par le suivant. Une affirmation sans segment
    probant (trop courte, vide) n'est pas déclarée vérifiée.
    """
    segments = claim_segments(claim)
    if not segments:
        return False
    texts = [s for s in sources if s and s.strip()]
    if not texts:
        return False
    return all(
        any(verify_quote(segment, source, threshold) for source in texts)
        for segment in segments
    )


VERIFIER_PROMPT = (
    "Tu es un juge NLI (implication textuelle). On te donne une AFFIRMATION\n"
    "produite par un moteur de synthèse et un PASSAGE source.\n"
    "\n"
    "Décide si le passage SUPPORTE logiquement l'affirmation (peut être une\n"
    "paraphrase), la RÉFUTE, ou si c'est INDÉTERMINÉ.\n"
    "\n"
    "Affirmation :\n"
    "{claim}\n"
    "\n"
    "Passage source :\n"
    "{passage}\n"
    "\n"
    "Réponds UNIQUEMENT par un seul mot : SUPPORTED, REFUTED ou UNKNOWN.\n"
)


def build_verifier_prompt(claim: str, passage: str) -> str:
    return VERIFIER_PROMPT.format(claim=claim, passage=passage[:4000])


_VERDICT_RE = re.compile(
    r"\b(SUPPORTED|REFUTED|UNKNOWN|NOT SUPPORTED|UNSUPPORTED|UNCLEAR)\b", re.IGNORECASE
)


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
