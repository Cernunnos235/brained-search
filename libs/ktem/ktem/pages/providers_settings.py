"""Section « Fournisseurs » de la page Réglages (catalogue d'inférence).

Un écran, pas une seconde configuration : tout vient de
:mod:`brained_search.llm_providers` (catalogue ← ``providers.json`` ←
environnement). La carte d'un fournisseur ne montre **jamais** de clé d'API —
seulement le **nom** de la variable qui la porte et l'état « configuré » /
« pas de clé », lu dans l'environnement du processus. Un fournisseur sans clé
s'affiche en grisé, il ne bloque rien.

Pourquoi ``gr.render`` (Gradio 4.39 le fournit)
-----------------------------------------------
Le nombre de cartes n'est pas connu à la compilation : il suit le catalogue et
les fournisseurs ajoutés par l'utilisateur. ``gr.render`` reconstruit donc la
liste à chaque clic sur « Recharger » (et au chargement de la page) ; sans lui,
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

logger = logging.getLogger(__name__)

#: En-têtes du tableau des modèles d'une carte (modifiable dans l'interface).
MODEL_HEADERS = ("Modèle", "Contexte (tokens)", "Vision")


def _caption(entries: Mapping[str, Mapping[str, Any]]) -> str:
    """Texte d'introduction : où vit le fichier, ce qui y est persisté."""
    configured = sum(1 for entry in entries.values() if entry.get("configured"))
    return (
        f"**{len(entries)} fournisseurs**, {configured} avec une clé dans "
        f"l'environnement. Les surcharges (URL de base, modèles, fournisseurs "
        f"ajoutés) sont écrites dans `{providers_path()}` ; les clés d'API, "
        "jamais : chaque carte donne seulement le **nom** de la variable à "
        "renseigner (`OPENROUTER_API_KEY`, …), lue dans l'environnement du "
        "processus. Précédence : catalogue ← `providers.json` ← variables "
        "d'environnement (`<ID>_API_BASE` l'emporte sur ce champ)."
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
        raise ValueError("contexte : une valeur négative n'a pas de sens")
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
        return f"❌ non enregistré : {exc}"
    try:
        update_provider(provider_id, {"models": models})
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        logger.warning("modèles de %s non enregistrés : %s", provider_id, exc)
        return f"❌ non enregistré : {exc}"
    return (
        f"✅ {len(models)} modèle(s) enregistré(s) dans `{providers_path()}`"
        " — cliquez sur **Recharger** pour relire le catalogue fusionné."
    )


def _badge(entry: Mapping[str, Any]) -> str:
    """État d'un fournisseur : la **valeur** de la clé n'apparaît jamais ici."""
    key_env = str(entry.get("api_key_env") or "")
    if entry.get("configured"):
        return "✅ **configuré** — la variable est posée dans l'environnement."
    if not key_env:
        return "⛔ **pas de clé** — aucune variable de clé déclarée."
    return "⛔ **pas de clé** — posez la variable de la clé dans l'environnement."


def _save_base_url(provider_id: str, base_url: str) -> str:
    """Enregistre l'URL de base d'un fournisseur ; ne lève jamais."""
    try:
        update_provider(provider_id, {"base_url": (base_url or "").strip()})
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        logger.warning("URL de base de %s non enregistrée : %s", provider_id, exc)
        return f"❌ non enregistré : {exc}"
    source = os.environ.get(f"{provider_id.upper()}_API_BASE", "").strip()
    saved = f"✅ enregistré dans `{providers_path()}`"
    if source:
        saved += (
            f"\n\n⚠️ `{provider_id.upper()}_API_BASE` est posée et reste "
            "**prioritaire** sur cette valeur."
        )
    return saved


def _reset_base_url(provider_id: str) -> str:
    """Retire toutes les surcharges d'un fournisseur (retour au catalogue)."""
    try:
        reset_provider(provider_id)
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        logger.warning("surcharges de %s non retirées : %s", provider_id, exc)
        return f"❌ non réinitialisé : {exc}"
    return f"✅ surcharges retirées : le catalogue reprend pour `{provider_id}`"


def _run_connection_test(provider_id: str) -> str:
    """Test de connexion d'un fournisseur ; ne lève jamais."""
    try:
        result = test_connection(provider_id)
    except Exception as exc:  # noqa: BLE001 - l'interface doit rester utilisable
        logger.warning("test de connexion %s : %s", provider_id, exc)
        return f"❌ test impossible : {type(exc).__name__}"
    icon = "✅" if result.ok else ("🔁" if result.retryable else "❌")
    hint = "" if not result.retryable else " — réessayable"
    return (
        f"{icon} {result.message}{hint} "
        f"(`GET {provider_id}/models`, délai {CONNECTION_TEST_TIMEOUT_S:g} s)"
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
        return f"❌ ajout refusé : {exc}"
    return (
        f"✅ `{(provider_id or '').strip().lower()}` ajouté dans "
        f"`{providers_path()}` — cliquez sur **Recharger** pour voir sa carte. "
        "Sa clé se pose dans la variable d'environnement indiquée, jamais ici."
    )


def _provider_card(provider_id: str, entry: Mapping[str, Any]) -> None:
    """Carte repliable d'un fournisseur (lecture seule sauf l'URL de base)."""
    label = str(entry.get("label") or provider_id)
    state = "configuré" if entry.get("configured") else "pas de clé"
    with gr.Accordion(f"{label} — {state}", open=False):
        gr.Markdown(_badge(entry))
        gr.Textbox(
            label="Variable de la clé",
            value=str(entry.get("api_key_env") or ""),
            interactive=False,
            info="Nom seul : la valeur reste dans l'environnement, jamais ici.",
        )
        with gr.Row():
            base_url = gr.Textbox(
                label="URL de base",
                value=str(entry.get("base_url") or ""),
                scale=4,
                info=(
                    "Défaut du catalogue, surchargeable. "
                    f"`{entry.get('base_url_env') or ''}` l'emporte si elle est posée."
                ),
            )
            save = gr.Button("Enregistrer", size="sm", scale=0)
            reset = gr.Button("Défaut", size="sm", scale=0)
        gr.Markdown(
            "**Modèles** · contexte = tokens d'entrée (« token in »), vision = "
            "oui/non ; une cellule vide veut dire « inconnu ». Source de l'URL "
            f"de base : `{entry.get('base_url_source') or 'catalog'}`."
        )
        models = gr.Dataframe(
            headers=list(MODEL_HEADERS),
            datatype=["str", "number", "bool"],
            value=_models_grid(entry.get("models")),
            type="array",
            interactive=True,
            wrap=True,
            label="Modèles (modifiable)",
        )
        save_models = gr.Button("Enregistrer les modèles", size="sm")
        with gr.Row():
            test = gr.Button("Tester la connexion", size="sm")
        message = gr.Markdown()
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
            reload_btn = gr.Button("Recharger", size="sm", scale=0)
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

        with gr.Accordion("Ajouter un fournisseur compatible OpenAI", open=False):
            gr.Markdown(
                "Un back-end qui expose `/v1/models` et "
                "`/v1/chat/completions` (vLLM, LiteLLM, LM Studio, passerelle "
                "interne). Seul le **nom** de la variable de clé est "
                "enregistré ; la valeur reste dans l'environnement."
            )
            with gr.Row():
                new_id = gr.Textbox(
                    label="Identifiant",
                    placeholder="mon-proxy",
                    info="minuscules, chiffres, « - » et « _ »",
                )
                new_label = gr.Textbox(label="Libellé", placeholder="Mon proxy")
            with gr.Row():
                new_base = gr.Textbox(
                    label="URL de base",
                    placeholder="https://proxy.example/v1",
                )
                new_key_env = gr.Textbox(
                    label="Variable d'environnement de la clé",
                    placeholder="MON_PROXY_API_KEY",
                )
            new_models = gr.Textbox(
                label="Modèles (séparés par des virgules)",
                placeholder="mistral-small-latest, qwen4:8b",
            )
            add_btn = gr.Button("Ajouter", size="sm")
            add_message = gr.Markdown()
            add_btn.click(
                _add_new_provider,
                inputs=[new_id, new_label, new_base, new_key_env, new_models],
                outputs=[add_message],
            )


__all__ = ["MODEL_HEADERS", "build_providers_section", "PROVIDERS"]
