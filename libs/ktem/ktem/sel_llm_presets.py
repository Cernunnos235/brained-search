"""Presets de sel_LLM : un fichier JSON réglé **à la main**.

L'onglet « Unified search » n'a qu'un menu : le nom du preset à appliquer à
sel_LLM. Tout le reste se règle dans ``saves/sel_LLM/presets.json`` (sous
``BRAINED_SAVES_DIR`` s'il est défini) — c'est un fichier de configuration, pas
une sauvegarde : l'application ne l'écrit jamais, sauf pour le créer avec les
presets d'exemple quand il manque. Un preset porte :

- ``size`` : ``little`` (4 × k candidats envoyés à sel_LLM, plafonds du plan
  ``general`` inchangés) ou ``medium`` (7 × k, plafonds relevés de moitié) ;
- ``system_prompt`` : instructions placées devant le prompt de présélection
  (vide = prompt d'origine, sans ajout) ; une consigne écrite pour l'ancienne
  sortie JSON est ignorée, la présélection ne rend plus que des numéros ;
- ``reasoning`` : niveau de raisonnement demandé au fournisseur (``low``,
  ``medium``, ``high``… ; vide ou ``off`` = rien n'est envoyé ; ``disabled`` =
  ``{"reasoning": {"enabled": false}}``, syntaxe OpenRouter pour un modèle dont
  le raisonnement est optionnel) ;
- ``max_input_tokens`` : plafond du prompt de présélection, en tokens
  approximatifs (0 = aucun plafond) — les derniers candidats sont retirés ;
- ``max_output_tokens`` : plafond de tokens de sortie envoyé à chaque appel de
  sel_LLM (0 = valeur du modèle) ;
- ``temperature`` : température de l'appel de **présélection** seulement (vide
  = rien n'est envoyé ; ``0`` pour un modèle qu'un tirage rend instable). Les
  autres appels du rôle (plan de recherche, variantes) ne la reçoivent pas.

Le preset ``none`` est le défaut : il ne règle **rien** (le modèle garde son
prompt intégré, son niveau de raisonnement, ses plafonds et sa température),
parce qu'un preset réglé pour un modèle nommé envoie des réglages muets dès que
l'utilisateur change de sel_LLM. Il est toujours offert, même quand le fichier
ne le porte pas encore (ajouté en mémoire, sans le réécrire).

Un fichier illisible ou un preset incomplet ne casse pas l'onglet : les
valeurs valides sont gardées, le reste retombe sur les défauts, et les
problèmes sont journalisés (``presets_status`` les affiche aussi).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path

logger = logging.getLogger(__name__)

#: Sous-dossier de ``saves/`` qui porte les presets de sel_LLM.
PRESETS_KIND = "sel_LLM"

#: Nom du fichier des presets dans ce sous-dossier.
PRESETS_FILE = "presets.json"

#: Tailles de sel_LLM acceptées (voir ``brained_search.llm2``).
SIZES = ("little", "medium")

#: Niveaux de raisonnement documentés. Les autres valeurs sont transmises
#: telles quelles (le fournisseur tranche) : ``off`` et ``none`` valent « rien
#: n'est envoyé », ce qui n'est pas la même chose que le niveau ``low``.
#: ``disabled`` est l'inverse : il demande explicitement **aucun** raisonnement
#: (``{"reasoning": {"enabled": false}}``), donc il est transmis tel quel.
OFF_REASONING = ("", "off", "none")


@dataclass(frozen=True)
class SelLLMPreset:
    """Un preset de sel_LLM, tel que lu dans le fichier."""

    name: str
    label: str = ""
    size: str = "little"
    system_prompt: str = ""
    reasoning: str = ""
    max_input_tokens: int = 0
    max_output_tokens: int = 0
    #: Température de la présélection (``None`` = rien n'est envoyé).
    temperature: float | None = None

    @property
    def title(self) -> str:
        """Libellé affiché dans le menu (le nom à défaut)."""
        return self.label or self.name

    @property
    def normalized_reasoning(self) -> str:
        """Niveau de raisonnement à envoyer, vide pour « aucun réglage »."""
        value = (self.reasoning or "").strip().lower()
        return "" if value in OFF_REASONING else value

    def summary(self) -> str:
        """Une ligne lisible : ce que le preset change réellement."""
        parts = [f"sel_LLM **{self.size}**"]
        parts.append(
            f"reasoning `{self.normalized_reasoning}`"
            if self.normalized_reasoning
            else "no reasoning level"
        )
        if self.max_input_tokens:
            parts.append(f"input ≤ {self.max_input_tokens} tokens")
        if self.max_output_tokens:
            parts.append(f"output ≤ {self.max_output_tokens} tokens")
        if self.temperature is not None:
            parts.append(f"selection temperature {self.temperature:g}")
        if self.system_prompt:
            parts.append("own system prompt")
        return " · ".join(parts)


#: Preset neutre : aucun réglage, donc exactement le comportement sans preset
#: (``settings_of``). Un preset de modèle nommé (``lfm-3-1.7b`` & co.) envoie
#: des réglages muets dès que l'utilisateur change de sel_LLM : celui-ci suit
#: les défauts du modèle, quel qu'il soit.
NEUTRAL_PRESET = SelLLMPreset(
    name="none",
    label=(
        "None — model defaults: built-in prompt, no reasoning level, no caps, "
        "no temperature"
    ),
)

#: Preset que l'installation neuve applique : le preset neutre.
DEFAULT_PRESET_NAME = NEUTRAL_PRESET.name

#: Preset appliqué quand le fichier est absent, vide, ou ne porte aucun preset
#: valide : celui d'avant les presets (comportement inchangé).
FALLBACK_PRESET = SelLLMPreset(
    name="little",
    label="Little — built-in prompt, no reasoning",
)


def presets_path() -> Path:
    """Chemin du fichier des presets (``saves/sel_LLM/presets.json``)."""
    from ktem.saves import saves_dir

    return saves_dir() / PRESETS_KIND / PRESETS_FILE


#: Consigne de brièveté mesurée sur les petits modèles gratuits : sans elle,
#: un modèle à raisonnement consomme son plafond de sortie en raisonnement et
#: rend un contenu vide (4.md §4.44).
SHORT_JSON_PROMPT = (
    "Answer with the JSON object only: no preamble, no comment, no markdown "
    "fence, and keep the JSON short (url, score, page_type, date, reason in "
    "a few words)."
)


def default_presets() -> list[SelLLMPreset]:
    """Presets d'exemple, écrits quand le fichier manque.

    Trois usages courants : un petit modèle gratuit sans raisonnement (le
    comportement historique), le même modèle en ``medium`` (vivier de candidats
    plus large, plafonds du plan ``general`` relevés), et un modèle à
    raisonnement qui reçoit une consigne de brièveté et un plafond de sortie.

    Les deux derniers presets sont réglés **pour un modèle nommé** — ce sont
    les seuls gratuits qui tiennent la présélection en quelques secondes — et
    ne servent donc pas de défaut : ``none`` l'est (``DEFAULT_PRESET_NAME``).
    """
    return [
        SelLLMPreset(
            name="little",
            label="Little — built-in prompt, no reasoning",
            size="little",
        ),
        SelLLMPreset(
            name="medium",
            label="Medium — wider candidate pool, raised general-plan caps",
            size="medium",
            max_input_tokens=24_000,
            max_output_tokens=2_000,
        ),
        SelLLMPreset(
            name="medium-reasoning",
            label="Medium + reasoning — strict JSON, short answers",
            size="medium",
            system_prompt=(
                "Answer with the JSON object only: no preamble, no comment, "
                "no markdown fence. When the brief is ambiguous, prefer primary "
                "sources and recent pages."
            ),
            reasoning="high",
            max_input_tokens=32_000,
            max_output_tokens=4_000,
        ),
        # Mesuré le 2026-12-11 sur le prompt réel de sel_LLM (24 candidats,
        # 6 146 caractères) : 5,5 s et 8/8 URL avec ``medium`` + 4 000 jetons ;
        # sans niveau de raisonnement, 2 500 jetons partent en raisonnement et
        # le contenu revient vide ; 8 000 jetons tiennent mais coûtent 14,9 s.
        SelLLMPreset(
            name="muse-ember",
            label="muse-ember — reasoning medium, 4 000 output tokens (measured 5.5 s)",
            size="little",
            system_prompt=SHORT_JSON_PROMPT,
            reasoning="medium",
            max_output_tokens=4_000,
        ),
        # Preset **actif** de l'installation. Le nom reste `lfm-3-1.7b` (c'est
        # celui du fichier de l'utilisateur), mais le modèle qui présélectionne
        # est `nvidia/nemotron-3.5-super-vl:free` : son raisonnement est
        # **désactivé** explicitement, c'est ce qui le fait répondre en ~0,9 s.
        SelLLMPreset(
            name="lfm-3-1.7b",
            label="lfm-3-1.7b — reasoning disabled, temperature 0",
            size="little",
            system_prompt=SHORT_JSON_PROMPT,
            reasoning="disabled",
            max_output_tokens=4_000,
            temperature=0.0,
        ),
    ]


def example_document() -> dict:
    """Contenu JSON du fichier d'exemple (créé au premier besoin)."""
    return {
        "_comment": (
            "Presets of sel_LLM (URL preselection). Edited by hand: the GUI "
            "only picks one. 'size': little (4 × k candidates, unchanged "
            "general-plan caps) or medium (7 × k, caps raised by half). "
            "'system_prompt': instructions prepended to the preselection "
            "prompt (empty = built-in prompt alone; a prompt written for the "
            "former JSON output is ignored, the selection now answers with "
            "numbers only). 'reasoning': level sent as reasoning_effort "
            "(low/medium/high…, empty or 'off' = nothing sent; 'disabled' = "
            'explicitly no reasoning, {"reasoning": {"enabled": false}}). '
            "'max_input_tokens': approximate cap of the preselection prompt "
            "(0 = no cap; the last candidates are dropped, never the "
            "instructions). 'max_output_tokens': output cap sent with every "
            "sel_LLM call (0 = model default). 'temperature': temperature of "
            "the selection call only (empty = nothing sent; 0 = no sampling). "
            "The 'none' preset (default) sets nothing: the model keeps its "
            "built-in prompt, reasoning level, caps and temperature."
        ),
        # le preset neutre est le défaut : une installation neuve ne règle rien
        # et suit les défauts du modèle de sel_LLM, quel qu'il soit
        "default": DEFAULT_PRESET_NAME,
        "presets": [
            {
                "name": preset.name,
                "label": preset.label,
                "size": preset.size,
                "system_prompt": preset.system_prompt,
                "reasoning": preset.reasoning,
                "max_input_tokens": preset.max_input_tokens,
                "max_output_tokens": preset.max_output_tokens,
                "temperature": preset.temperature,
            }
            for preset in [NEUTRAL_PRESET, *default_presets()]
        ],
    }


def ensure_presets_file(path: Path | None = None) -> Path:
    """Écrit le fichier d'exemple s'il manque, et rend son chemin.

    Le fichier est un **réglage**, pas une sauvegarde : une fois créé, il n'est
    plus jamais réécrit par l'application — c'est la main de l'utilisateur qui
    le règle.
    """
    target = Path(path) if path is not None else presets_path()
    if target.is_file():
        return target
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(example_document(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("presets de sel_LLM créés : %s", target)
    except OSError as exc:
        logger.warning("presets de sel_LLM non écrits (%s) : %s", target, exc)
    return target


def _as_int(value, default: int = 0) -> int:
    """Entier positif ou nul ; toute autre valeur vaut le défaut."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, number)


def _as_optional_float(value) -> float | None:
    """Nombre (température) ou ``None`` : vide, illisible ou hors 0-2 → ``None``.

    Une température absente ne doit **rien** envoyer : c'est le comportement
    par défaut des presets existants.
    """
    text = _as_text(value)
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        logger.warning("température illisible (%r), aucun envoi", value)
        return None
    if number < 0 or number > 2:
        logger.warning("température hors 0-2 (%r), aucun envoi", value)
        return None
    return number


def _as_text(value) -> str:
    return "" if value is None else str(value).strip()


def _preset_from(raw, index: int, problems: list[str]) -> SelLLMPreset | None:
    """Un preset depuis une entrée du fichier, ou ``None`` si inutilisable."""
    if not isinstance(raw, dict):
        problems.append(f"entry {index + 1}: an object is expected, ignored")
        return None
    name = _as_text(raw.get("name"))
    if not name:
        problems.append(f"entry {index + 1}: 'name' is required, ignored")
        return None
    size = _as_text(raw.get("size")).lower() or "little"
    if size not in SIZES:
        problems.append(
            f"`{name}`: unknown size `{size}` (expected "
            f"{' or '.join(SIZES)}), using `little`"
        )
        size = "little"
    unknown = set(raw) - {
        "name",
        "label",
        "size",
        "system_prompt",
        "reasoning",
        "max_input_tokens",
        "max_output_tokens",
        "temperature",
    }
    if unknown:
        problems.append(
            f"`{name}`: unknown key(s) {', '.join(sorted(unknown))}, ignored"
        )
    return SelLLMPreset(
        name=name,
        label=_as_text(raw.get("label")),
        size=size,
        system_prompt=_as_text(raw.get("system_prompt")),
        reasoning=_as_text(raw.get("reasoning")),
        max_input_tokens=_as_int(raw.get("max_input_tokens")),
        max_output_tokens=_as_int(raw.get("max_output_tokens")),
        temperature=_as_optional_float(raw.get("temperature")),
    )


def load_presets(
    path: Path | None = None, *, create: bool = True
) -> tuple[list[SelLLMPreset], str, list[str]]:
    """Lit le fichier des presets.

    Retourne ``(presets, nom du preset par défaut, problèmes)``. Un fichier
    absent est créé avec les presets d'exemple (``create``) ; un fichier
    illisible rend les presets d'exemple **sans** l'écrire, et le dit dans les
    problèmes — l'onglet reste utilisable et l'utilisateur voit quoi corriger.
    """
    target = (
        ensure_presets_file(path)
        if create
        else (Path(path) if path else presets_path())
    )
    problems: list[str] = []
    raw: dict = {}
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        problems.append(f"`{target}` unreadable ({exc}); built-in presets in use")
        payload = None
    if isinstance(payload, dict):
        raw = payload
    elif payload is not None:
        problems.append(f"`{target}`: an object is expected; built-in presets in use")
    entries = raw.get("presets") if isinstance(raw, dict) else None
    if entries is None:
        entries = []
    if not isinstance(entries, list):
        problems.append("`presets` must be a list; built-in presets in use")
        entries = []
    presets: list[SelLLMPreset] = []
    seen: dict[str, int] = {}
    for index, entry in enumerate(entries):
        preset = _preset_from(entry, index, problems)
        if preset is None:
            continue
        if preset.name in seen:
            # deux presets du même nom : le premier garde le nom, le second
            # est renommé plutôt que perdu (le menu doit rester utilisable)
            seen[preset.name] += 1
            renamed = f"{preset.name}-{seen[preset.name]}"
            problems.append(
                f"duplicate name `{preset.name}`, the copy shows as `{renamed}`"
            )
            preset = replace(preset, name=renamed)
        else:
            seen[preset.name] = 1
        presets.append(preset)
    if not presets:
        if raw:
            problems.append("no usable preset in the file; built-in preset in use")
        presets = default_presets()[:1]
    if not any(preset.name == NEUTRAL_PRESET.name for preset in presets):
        # fichier antérieur au preset neutre : il est ajouté en mémoire (le
        # fichier n'est pas réécrit), pour que ``default: none`` le trouve
        presets.append(NEUTRAL_PRESET)
    default_name = _as_text(raw.get("default")) if isinstance(raw, dict) else ""
    names = [preset.name for preset in presets]
    if default_name and default_name not in names:
        problems.append(
            f"default preset `{default_name}` not found, using `{names[0]}`"
        )
        default_name = ""
    return presets, (default_name or names[0]), problems


def preset_choices(
    presets: list[SelLLMPreset], default: str = ""
) -> list[tuple[str, str]]:
    """Choix du menu : libellé du preset -> son nom, défaut en tête."""
    ordered = sorted(presets, key=lambda preset: (preset.name != default, preset.name))
    return [(preset.title, preset.name) for preset in ordered]


def get_preset(presets: list[SelLLMPreset], name) -> SelLLMPreset:
    """Preset demandé ; un nom inconnu (ou vide) vaut le preset de repli."""
    wanted = _as_text(name)
    for preset in presets:
        if preset.name == wanted:
            return preset
    return presets[0] if presets else FALLBACK_PRESET


def settings_of(preset: SelLLMPreset):
    """Réglages d'appel de sel_LLM pour ce preset (type de brained_search).

    Un preset vide rend des réglages vides : aucun prompt ajouté, aucun niveau
    de raisonnement, aucun plafond — exactement le comportement sans preset.
    """
    from brained_search.llm2 import SelLLMSettings

    return SelLLMSettings(
        system_prompt=preset.system_prompt,
        reasoning=preset.normalized_reasoning,
        max_input_tokens=preset.max_input_tokens,
        max_output_tokens=preset.max_output_tokens,
        temperature=preset.temperature,
    )
