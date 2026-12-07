# parallel_fast — bloc Parallel de `fast_search`

Plugin de pipeline (cible `output`, profil `fast` / `fast_search`) : un appel
`web_search` au serveur MCP public de Parallel
(`https://mcp.parallel.ai/mcp`, **sans inscription ni clé**), dont les
extraits sont rendus dans le bloc `plugin_results["parallel_fast"]` de la
réponse — **en plus** des passages habituels, jamais fusionnés à eux, jamais
soumis au plafond de passages ni au reranking.

- **Entrées** : le brief (objectif) et les ensembles de mots-clés de la
  recherche ; un seul appel par recherche, une requête par ensemble (3 à 6
  mots).
- **Sortie** : un bloc `data` `{title, summary, items: [{title, url, date,
  text}]}` (dédoublonné par URL et extrait), à présenter à côté des passages.
- **Erreurs** (limite de débit 429, délai, erreur MCP, réponse mal formée) :
  une entrée `partial_errors` (stage `plugin:parallel_fast`), aucune relance,
  la recherche continue.
- **Résultat nul** : zéro mot-clé ou zéro résultat → sortie vide, pas d'erreur.

`brained_search` n'est **pas** servi ici : la synthèse Parallel part au corpus
de sum_LLM via le plugin jumeau [`parallel_search`](../parallel_search/)
(cible `llm1`), fusionné et dédoublonné avec les passages Web. Les profils des
deux plugins ne doivent pas se chevaucher.

Ce plugin étant de cible `output`, l'activation expose aussi l'outil MCP
dynamique `plugin_parallel_fast` (un appel Parallel autonome, borné à 30 s).

## Activation

1. Copiez ce dossier dans la racine des plugins (`./brained_plugins` par
   défaut, ou celle de `pipeline_plugins.json`).
2. Passez `enabled = true` dans `config.toml`.
3. Autorisez-le dans l'allowlist (`BRAINED_PIPELINE_PLUGINS` ou l'onglet de
   gestion des plugins).

Réglages : `max_results` (défaut 10 résultats), `timeout_s` (défaut 15 s, borné
par le temps restant de la recherche et plafonné à 30 s côté service).
