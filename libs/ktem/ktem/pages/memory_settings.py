"""Sous-onglet « Memory settings » (page Settings) : les deux mémoires.

L'application garde deux mémoires distinctes (Mémoire/12.md, étape 6) :

- **mémoire de recherche** (``web_memory.db``) : ce que les recherches ont
  déjà payé — extraits scrapés, synthèses, URL vues. Active par défaut :
  c'est la valeur ajoutée, et une chatbox qui n'appelle que
  ``brained_search`` en bénéficie sans rien savoir ;
- **mémoire personnelle** (``personal_memory.db``) : des faits **explicites**
  (« retiens que… »), inactive par défaut — c'est le consent gate : aucune
  donnée personnelle n'est stockée sans demande, et la base n'est même pas
  ouverte quand l'option est éclose.

Ce panneau est la surface de revue exigée pour une mémoire personnelle
(lire, corriger, supprimer) et le seul endroit où la mémoire de recherche
s'oublie en un clic. Les interrupteurs s'appliquent pour la session (même
sémantique que les clés de « Search API settings ») : l'``.env`` garde ses
défauts (``WEB_MEMORY_ENABLED``, ``PERSONAL_MEMORY_ENABLED``).
"""

from __future__ import annotations

import logging
import os

import gradio as gr

from brained_search.config import BrainedSearchConfig

logger = logging.getLogger(__name__)


def _store_paths(user_id: str):
    """Chemins des deux bases d'un utilisateur, sans rien ouvrir."""
    from .brained_search_bridge import memory_dir

    base = str(memory_dir())
    from brained_search.memory_store import store_path_for

    user = str(user_id or "default")
    return (
        store_path_for(base, user, personal=False),
        store_path_for(base, user, personal=True),
    )


def _config() -> BrainedSearchConfig:
    return BrainedSearchConfig()


def _personal_store(user_id: str):
    """Magasin personnel, ou ``None`` — jamais ouvert si désactivé."""
    config = _config()
    if not config.personal_memory_enabled:
        return None
    _, personal_path = _store_paths(user_id)
    from brained_search.memory_store import MemoryStore

    return MemoryStore(
        personal_path, personal=True, max_db_bytes=config.memory_max_db_bytes
    )


def _web_stats(user_id: str) -> dict:
    """État de la mémoire de recherche (sans construire d'orchestrateur)."""
    config = _config()
    if not config.web_memory_enabled:
        return {"enabled": False}
    web_path, _ = _store_paths(user_id)
    if not web_path.exists():
        return {"enabled": True, "passages": 0, "note": "aucune recherche mémorisée"}
    from brained_search.memory_store import MemoryStore

    store = MemoryStore(web_path, personal=False, max_db_bytes=config.memory_max_db_bytes)
    try:
        data = store.stats()
    except Exception as exc:  # noqa: BLE001 - l'état ne casse jamais le panneau
        logger.info("état mémoire indisponible: %s", exc)
        data = {"error": str(exc)}
    data["enabled"] = True
    return data


def _format_bytes(size: float) -> str:
    for unit in ("o", "Kio", "Mio", "Gio"):
        if size < 1024 or unit == "Gio":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} Gio"


def _stats_markdown(user_id: str) -> str:
    """Bilan lisible des deux mémoires de l'utilisateur."""
    web = _web_stats(user_id)
    config = _config()
    lines = ["### Mémoire de recherche"]
    if not web.get("enabled"):
        lines.append("Désactivée (`WEB_MEMORY_ENABLED=false`).")
    elif "error" in web:
        lines.append(f"Indisponible : {web['error']}")
    else:
        by_kind = web.get("by_kind") or {}
        lines.append(
            f"{web.get('passages', 0)} entrée(s) dont {web.get('passages_valid', 0)} "
            f"encore valide(s) — extraits : {by_kind.get('passage', 0)}, "
            f"synthèses : {by_kind.get('synthesis', 0)}, "
            f"URL vues : {web.get('urls_seen', 0)}. "
            f"Taille : {_format_bytes(web.get('size_bytes', 0))}."
        )
        model = str(web.get("embed_model") or "")
        lines.append(
            "Recherche hybride (FTS5 + vecteurs)."
            if model
            else "Recherche lexicale (FTS5) : aucun embedder vectorise la mémoire."
        )
        if model:
            lines.append(f"Embedder : `{model}` ({web.get('embed_dim', '?')} dim).")
    lines.append("")
    lines.append("### Mémoire personnelle")
    if not config.personal_memory_enabled:
        lines.append(
            "Désactivée (`PERSONAL_MEMORY_ENABLED=false`) : la base n'est pas "
            "ouverte, `memory_save_fact` refuse poliment."
        )
    else:
        store = _personal_store(user_id)
        facts = store.list_facts() if store is not None else []
        lines.append(f"{len(facts)} fait(s) retenu(s), base ouverte.")
    return "\n".join(lines)


def _apply_toggles(web: bool, personal: bool) -> str:
    """Applique les interrupteurs pour la session et vide le cache d'orchestrateurs.

    Les variables d'environnement sont la seule source de vérité du pont
    (``BrainedSearchConfig`` les lit à la construction) : la valeur cochée
    l'emporte pour la session, l'``.env`` garde ses défauts au redémarrage.
    """
    from .brained_search_bridge import clear_orchestrators

    os.environ["BRAINED_WEB_MEMORY_ENABLED"] = "true" if web else "false"
    os.environ["BRAINED_PERSONAL_MEMORY_ENABLED"] = "true" if personal else "false"
    clear_orchestrators()
    return (
        "Appliqué : mémoire de recherche "
        + ("**active**" if web else "**coupée**")
        + ", mémoire personnelle "
        + ("**active**" if personal else "**coupée**")
        + " (vaut pour la session ; les défauts restent ceux du `.env`)."
    )


def _facts_rows(user_id: str) -> list[list]:
    store = _personal_store(user_id)
    if store is None:
        return []
    rows = []
    for fact in store.list_facts():
        rows.append(
            [
                fact["id"][:12],
                fact["subject"],
                fact.get("relation", ""),
                fact["value"],
                fact.get("provenance", ""),
                fact.get("updated_at", ""),
            ]
        )
    return rows


def _save_fact(user_id: str, subject: str, relation: str, value: str) -> str:
    store = _personal_store(user_id)
    if store is None:
        return "La mémoire personnelle est désactivée : activez-la ci-dessus."
    subject = (subject or "").strip()
    value = (value or "").strip()
    if not subject or not value:
        return "Un fait exige un sujet et une valeur."
    try:
        result = store.save_fact(
            subject=subject, relation=relation or "", value=value, provenance="user"
        )
    except Exception as exc:  # noqa: BLE001 - le panneau ne lève jamais
        return f"Échec : {exc}"
    return f"Retenu ({result['id'][:12]})."


def _forget_fact(user_id: str, fact_id: str) -> str:
    store = _personal_store(user_id)
    if store is None:
        return "La mémoire personnelle est désactivée."
    fact_id = (fact_id or "").strip()
    if not fact_id:
        return "Donnez l'identifiant du fait (colonne « id » du tableau)."
    result = store.forget_fact(fact_id)
    if result.get("deleted"):
        return "Fait oublié."
    return f"Aucun fait portant l'identifiant « {fact_id[:16]} »."


def _purge_web(user_id: str) -> str:
    """Oubli de la mémoire de recherche de l'utilisateur du panneau."""
    web_path, _ = _store_paths(user_id)
    if not web_path.exists():
        return "Aucune mémoire de recherche à vider."
    from brained_search.memory_store import MemoryStore

    store = MemoryStore(web_path, personal=False, max_db_bytes=_config().memory_max_db_bytes)
    counts = store.delete_all()
    return (
        f"Mémoire de recherche vidée : {counts.get('passages', 0)} entrée(s), "
        f"{counts.get('urls_seen', 0)} URL vue(s)."
    )


def _purge_personal(user_id: str) -> str:
    store = _personal_store(user_id)
    if store is None:
        return "La mémoire personnelle est désactivée."
    counts = store.delete_all()
    return f"Mémoire personnelle vidée : {counts.get('facts', 0)} fait(s)."


def build_memory_settings_section(app) -> dict:
    """Construit la section mémoire dans le contexte Gradio courant.

    Retourne les composants principaux ; les événements sont enregistrés ici,
    sur l'état ``user_id`` de l'app — la mémoire est un magasin **par
    utilisateur**, le panneau ne touche jamais celle d'un autre.
    """
    user_id = app.user_id
    config = _config()
    components: dict = {}
    with gr.Group():
        gr.Markdown(
            "La **mémoire de recherche** garde ce que les recherches ont déjà "
            "payé (extraits, synthèses, URL) et le réutilise — meilleur "
            "classement, scrapes évités. La **mémoire personnelle** retient des "
            "faits explicites (« retiens que… ») ; elle est **désactivée par "
            "défaut** et sa base n'est pas ouverte tant qu'elle ne l'est pas."
        )
        with gr.Row():
            web_toggle = gr.Checkbox(
                label="Mémoire de recherche",
                value=config.web_memory_enabled,
                info="WEB_MEMORY_ENABLED dans le .env ; vaut pour la session.",
            )
            personal_toggle = gr.Checkbox(
                label="Mémoire personnelle (faits)",
                value=config.personal_memory_enabled,
                info="PERSONAL_MEMORY_ENABLED dans le .env ; consentement "
                "requis — aucun fait n'est stocké sans activation.",
            )
            apply_btn = gr.Button("Appliquer", size="sm", scale=0)
        apply_msg = gr.Markdown()
        apply_btn.click(
            _apply_toggles,
            inputs=[web_toggle, personal_toggle],
            outputs=[apply_msg],
        )

        refresh_btn = gr.Button("Rafraîchir l'état", size="sm")
        # l'état initial ne lit **aucune** base : la page est construite au
        # démarrage du serveur, avant tout login — les données d'un utilisateur
        # ne sont lues que sur son clic, avec son identifiant de session
        stats_box = gr.Markdown(
            "Cliquez « Rafraîchir l'état » pour lire vos deux mémoires."
        )
        refresh_btn.click(
            _stats_markdown, inputs=[user_id], outputs=[stats_box]
        )

        with gr.Accordion("Faits personnels — lire, corriger, supprimer", open=False):
            facts_table = gr.Dataframe(
                headers=["id", "sujet", "relation", "valeur", "provenance", "maj"],
                datatype=["str", "str", "str", "str", "str", "str"],
                value=[],
                type="array",
                interactive=False,
            )
            facts_refresh = gr.Button("Recharger les faits", size="sm")
            facts_refresh.click(_facts_rows, inputs=[user_id], outputs=[facts_table])
            with gr.Row():
                new_subject = gr.Textbox(label="Sujet", placeholder="mon VPN")
                new_relation = gr.Textbox(
                    label="Relation (option)", placeholder="date d'expiration"
                )
                new_value = gr.Textbox(label="Fait", placeholder="expire en mars 2027")
            save_btn = gr.Button("Retenir ce fait", size="sm")
            save_msg = gr.Markdown()
            save_btn.click(
                _save_fact,
                inputs=[user_id, new_subject, new_relation, new_value],
                outputs=[save_msg],
            )
            with gr.Row():
                forget_id = gr.Textbox(
                    label="Identifiant du fait à oublier", placeholder="a1b2c3…"
                )
                forget_btn = gr.Button("Oublier ce fait", size="sm")
                purge_personal_btn = gr.Button(
                    "Vider la mémoire personnelle", size="sm", variant="stop"
                )
            forget_msg = gr.Markdown()
            forget_btn.click(
                _forget_fact, inputs=[user_id, forget_id], outputs=[forget_msg]
            )
            purge_personal_btn.click(
                _purge_personal, inputs=[user_id], outputs=[forget_msg]
            )

        with gr.Accordion("Mémoire de recherche — oubli", open=False):
            gr.Markdown(
                "Vider cette mémoire ne change aucune donnée source : elle "
                "repartira vide à la prochaine recherche. Les fenêtres de "
                "validité expirées sont purgées automatiquement une fois par "
                "jour."
            )
            purge_web_btn = gr.Button(
                "Oublier la mémoire de recherche", size="sm", variant="stop"
            )
            purge_msg = gr.Markdown()
            purge_web_btn.click(_purge_web, inputs=[user_id], outputs=[purge_msg])
        components = {
            "web_toggle": web_toggle,
            "personal_toggle": personal_toggle,
            "apply": apply_btn,
        }
    return components


__all__ = ["build_memory_settings_section"]
