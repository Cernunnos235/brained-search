"""Section « Fournisseurs » de la page Réglages (catalogue d'inférence).

Un écran, pas une seconde configuration : tout vient de
:mod:`brained_search.llm_providers` (catalogue ← ``providers.json`` ←
environnement). La carte d'un fournisseur ne montre **jamais** de clé d'API —
seulement le **nom** de la variable qui la porte et l'état « configured » /
« no key », lu dans l'environnement du processus. Un fournisseur sans clé
s'affiche en grisé, il ne bloque rien.

Pourquoi ``gr.render`` (Gradio 4.39 le fournit)
-----------------------------------------------
Le nombre de cartes n'est pas connu à la compilation : il suit le catalogue et
les fournisseurs ajoutés par l'utilisateur. ``gr.render`` reconstruit donc la
liste à chaque clic sur « Reload » (et au chargement de la page) ; sans lui,
un fournisseur ajouté n'apparaîtrait qu'au redémarrage de l'application.

Les callbacks n'échouent jamais dans l'interface : toute exception devient un
message dans la carte.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping, Optional

import gradio as gr
from brained_search.llm_providers import (
    CONNECTION_TEST_TIMEOUT_S,
    PROVIDERS,
    add_provider,
    load_providers,
    providers_path,
    reset_provider,
    test_connection,
    update_provider,
)
from ktem.llms.provider_bridge import sync_provider_models
from ktem.utils.status import StatusMarkdown

logger = logging.getLogger(__name__)

#: En-têtes du tableau des modèles d'une carte (modifiable dans l'interface).
MODEL_HEADERS = ("Model", "Context (tokens)", "Vision")


def _caption(entries: Mapping[str, Mapping[str, Any]]) -> str:
    """Texte d'introduction : où vit le fichier, ce qui y est persisté."""
    configured = sum(1 for entry in entries.values() if entry.get("configured"))
    return (
        f"**{len(entries)} providers**, {configured} with a key in the "
        f"environment. Overrides (base URL, models, added providers) are "
        f"written to `{providers_path()}` ; API keys, never: each card only "
        "gives the **name** of the variable to set (`OPENROUTER_API_KEY`, "
        "…), read from the process environment."
        "Precedence: catalog ← `providers.json` ← variables "
        "environment variables (`<ID>_API_BASE` wins over this field)."
    )


def _models_grid(models: Any) -> list[list[Any]]:
    """Lignes du tableau éditable : ``[identifiant, contexte, vision]``.

    Une valeur inconnue reste vide dans la grille (``None``) plutôt que « 0 »
    ou « non » : c'est la seule façon de distinguer « on ne sait pas » de
    « pas de vision ».
    """
    rows: list[list[Any]] = []
    for model in models or []:
        if not isinstance(model, Mapping):
            continue
        context = model.get("context_window")
        vision = model.get("vision")
        rows.append(
            [
                str(model.get("id") or ""),
                int(context) if context else None,
                None if vision is None else bool(vision),
            ]
        )
    return rows


def _vision_value(raw: Any) -> Optional[bool]:
    """Vision d'une cellule : ``None`` (vide), booléen, ou texte oui/non."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in ("oui", "true", "1", "yes", "vrai"):
        return True
    if text in ("non", "false", "0", "no", "faux"):
        return False
    raise ValueError(f"vision « {raw} » : attendu oui / non (ou vide)")


def _context_value(raw: Any) -> Optional[int]:
    """Fenêtre de contexte d'une cellule : entier positif, ou ``None`` (vide)."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise ValueError("contexte : un nombre de tokens attendu")
    try:
        value = int(float(str(raw).replace(" ", "").replace(",", "")))
    except (TypeError, ValueError):
        raise ValueError(f"contexte « {raw} » : un nombre de tokens attendu") from None
    if value < 0:
        raise ValueError("context: a negative value makes no sense")
    return value


def _save_models(provider_id: str, rows: Any) -> str:
    """Enregistre le tableau des modèles (identifiant, contexte, vision).

    Une ligne sans identifiant est ignorée ; un contexte ou une vision
    illisibles refusent l'enregistrement en nommant la ligne, plutôt que
    d'écrire une valeur corrigée en silence.
    """
    models: list[dict[str, Any]] = []
    try:
        for index, row in enumerate(rows or [], start=1):
            values = list(row) if isinstance(row, (list, tuple)) else []
            values += [None] * (3 - len(values))
            model_id = str(values[0] or "").strip()
            if not model_id:
                continue
            models.append(
                {
                    "id": model_id,
                    "context_window": _context_value(values[1]),
                    "vision": _vision_value(values[2]),
                }
            )
    except ValueError as exc:
        logger.info("modèles de %s refusés : %s", provider_id, exc)
        return f"❌ not saved: {exc}"
    try:
        update_provider(provider_id, {"models": models})
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        logger.warning("modèles de %s non enregistrés : %s", provider_id, exc)
        return f"❌ not saved: {exc}"
    # les modèles du catalogue entrent dans le pool ktem (Resources → LLMs,
    # menus de l'onglet Search) sans redémarrer : le pont est idempotent et ne
    # lève pas ; un échec laisse l'enregistrement valide.
    added = ""
    try:
        summary = sync_provider_models()
        if summary.get("added"):
            added = f" {len(summary['added'])} added to the model pool."
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        logger.warning("pont fournisseurs → pool inapplicable : %s", exc)
        added = " ⚠️ the model pool was not updated (see the logs)."
    return (
        f"✅ {len(models)} model(s) saved in `{providers_path()}`.{added}"
        " Click **Reload** to re-read the merged catalog."
    )


def _badge(entry: Mapping[str, Any]) -> str:
    """État d'un fournisseur : la **valeur** de la clé n'apparaît jamais ici."""
    key_env = str(entry.get("api_key_env") or "")
    if entry.get("configured"):
        return "✅ **configured** — the variable is set in the environment."
    if not key_env:
        return "⛔ **no key** — no key variable declared."
    return "⛔ **no key** — set the key variable in the environment."


def _save_base_url(provider_id: str, base_url: str) -> str:
    """Enregistre l'Base URL d'un fournisseur ; ne lève jamais."""
    try:
        update_provider(provider_id, {"base_url": (base_url or "").strip()})
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        logger.warning("Base URL de %s non enregistrée : %s", provider_id, exc)
        return f"❌ not saved: {exc}"
    source = os.environ.get(f"{provider_id.upper()}_API_BASE", "").strip()
    saved = f"✅ saved in `{providers_path()}`"
    if source:
        saved += (
            f"\n\n⚠️ `{provider_id.upper()}_API_BASE` is set and "
            "**takes precedence** over this value."
        )
    return saved


def _reset_base_url(provider_id: str) -> str:
    """Retire toutes les surcharges d'un fournisseur (retour au catalogue)."""
    try:
        reset_provider(provider_id)
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        logger.warning("surcharges de %s non retirées : %s", provider_id, exc)
        return f"❌ not reset: {exc}"
    return f"✅ overrides removed: the catalog applies again for `{provider_id}`"


def _run_connection_test(provider_id: str) -> str:
    """Test de connexion d'un fournisseur ; ne lève jamais."""
    try:
        result = test_connection(provider_id)
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        logger.warning("test de connexion %s : %s", provider_id, exc)
        return f"❌ test impossible : {type(exc).__name__}"
    icon = "✅" if result.ok else ("🔁" if result.retryable else "❌")
    hint = "" if not result.retryable else " — retryable"
    return (
        f"{icon} {result.message}{hint} "
        f"(`GET {provider_id}/models`, timeout {CONNECTION_TEST_TIMEOUT_S:g} s)"
    )


def _add_new_provider(
    provider_id: str,
    label: str,
    base_url: str,
    api_key_env: str,
    models: str,
) -> str:
    """Ajoute un fournisseur compatible OpenAI ; ne lève jamais."""
    try:
        add_provider(
            provider_id,
            label=label,
            base_url=base_url,
            api_key_env=api_key_env,
            models=models,
        )
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        return f"❌ addition refused: {exc}"
    return (
        f"✅ `{(provider_id or '').strip().lower()}` added in "
        f"`{providers_path()}` — click **Reload** to see its card. "
        "Its key is set in the indicated environment variable, never here."
    )


def _provider_card(provider_id: str, entry: Mapping[str, Any]) -> None:
    """Carte repliable d'un fournisseur (lecture seule sauf l'Base URL)."""
    label = str(entry.get("label") or provider_id)
    state = "configured" if entry.get("configured") else "no key"
    with gr.Accordion(f"{label} — {state}", open=False):
        gr.Markdown(_badge(entry))
        gr.Textbox(
            label="Key variable",
            value=str(entry.get("api_key_env") or ""),
            interactive=False,
            info="Name only: the value stays in the environment, never here.",
        )
        with gr.Row():
            base_url = gr.Textbox(
                label="Base URL",
                value=str(entry.get("base_url") or ""),
                scale=4,
                info=(
                    "Default du catalogue, surchargeable. "
                    f"`{entry.get('base_url_env') or ''}` l` wins if set."
                ),
            )
            save = gr.Button("Save", size="sm", scale=0)
            reset = gr.Button("Default", size="sm", scale=0)
        gr.Markdown(
            "**Models of this provider** — one row per model. *Name*: model ID "
            "sent to the API. *Context*: maximum input tokens (“token in”); 0 or "
            "empty = unknown. *Vision*: accepts images (yes/no; empty = unknown). "
            "Base URL comes from the catalog by default and can be overridden "
            f"above (`source: {entry.get('base_url_source') or 'catalog'}`)."
        )
        models = gr.Dataframe(
            headers=list(MODEL_HEADERS),
            datatype=["str", "number", "bool"],
            # colonnes fixes : le bouton « New column » de Gradio 4.39 n'apparaît
            # que pour un ``col_count`` dynamique, or le tableau a trois colonnes
            # imposées (il ne peut pas en recevoir une quatrième).
            col_count=(len(MODEL_HEADERS), "fixed"),
            value=_models_grid(entry.get("models")),
            type="array",
            interactive=True,
            wrap=True,
            label="Models (editable)",
            elem_id=f"provider-models-{provider_id}",
        )
        save_models = gr.Button("Save models", size="sm")
        with gr.Row():
            test = gr.Button("Test connection", size="sm")
        message = StatusMarkdown()
        save_models.click(
            lambda rows, pid=provider_id: _save_models(pid, rows),
            inputs=[models],
            outputs=[message],
        )
        save.click(
            lambda value, pid=provider_id: _save_base_url(pid, value),
            inputs=[base_url],
            outputs=[message],
        )
        reset.click(
            lambda pid=provider_id: _reset_base_url(pid),
            inputs=None,
            outputs=[message],
        )
        test.click(
            lambda pid=provider_id: _run_connection_test(pid),
            inputs=None,
            outputs=[message],
        )


def build_providers_section() -> None:
    """Construit la section « Fournisseurs » dans le contexte Gradio courant.

    À appeler depuis une page, dans un ``gr.Blocks`` : elle remplit le
    conteneur courant (le sous-onglet « Provider settings » de la page
    Settings, comme ``reasoning_tab`` remplit le sien). Le regroupement est
    celui de l'appelant, pas un accordéon de plus.
    """
    with gr.Group():
        with gr.Row():
            reload_btn = gr.Button("Reload", size="sm", scale=0)
            # Compteur invisible : dans Gradio 4.39, ``gr.render`` ne se
            # déclenche que sur le chargement de la page et sur le ``change``
            # d'une entrée — un bouton n'émet aucun ``change``. Le compteur
            # transforme le clic en changement, donc en nouveau rendu.
            reload_tick = gr.Number(value=0, precision=0, visible=False)
        reload_btn.click(
            lambda tick: (tick or 0) + 1,
            inputs=[reload_tick],
            outputs=[reload_tick],
        )

        @gr.render(inputs=[reload_tick])
        def _render_cards(_tick):
            # relu à chaque rendu : le fichier de surcharges et l'environnement
            # sont la seule vérité, rien n'est recopié dans un état Gradio.
            entries = load_providers()
            gr.Markdown(_caption(entries))
            with gr.Column():
                for provider_id, entry in entries.items():
                    _provider_card(provider_id, entry)

        with gr.Accordion("Add an OpenAI-compatible provider", open=False):
            gr.Markdown(
                "A back end exposing `/v1/models` and `/v1/chat/completions` (vLLM, LiteLLM, LM Studio, internal gateway). Only the **name** of the key variable is saved; the value stays in the environment."
            )
            with gr.Row():
                new_id = gr.Textbox(
                    label="Identifier",
                    placeholder="mon-proxy",
                    info="lowercase, digits, “-” and “_”",
                )
                new_label = gr.Textbox(label="Label", placeholder="My proxy")
            with gr.Row():
                new_base = gr.Textbox(
                    label="Base URL",
                    placeholder="https://proxy.example/v1",
                )
                new_key_env = gr.Textbox(
                    label="Key environment variable",
                    placeholder="MON_PROXY_API_KEY",
                )
            new_models = gr.Textbox(
                label="Models (comma-separated)",
                placeholder="mistral-small-latest, qwen4:8b",
            )
            add_btn = gr.Button("Add", size="sm")
            add_message = StatusMarkdown()
            add_btn.click(
                _add_new_provider,
                inputs=[new_id, new_label, new_base, new_key_env, new_models],
                outputs=[add_message],
            )


__all__ = ["MODEL_HEADERS", "build_providers_section", "PROVIDERS"]
