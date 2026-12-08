# parallel_fast — bloc Parallel de `fast_search`

Plugin de pipeline **intégré**, actif par défaut (cible `output`, profil
`fast` / `fast_search`) : un appel `web_search` au serveur MCP public de
Parallel (`https://mcp.parallel.ai/mcp`, **sans inscription ni clé**), dont les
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
- **Résultat nul** : zéro mot-clé, zéro résultat ou plugin désactivé → pas de
  bloc dans `plugin_results`.

`brained_search` n'est **pas** servi ici : la synthèse Parallel part au corpus
de sum_LLM via le plugin jumeau [`parallel_search`](../parallel_search/)
(cible `llm1`), fusionné et dédoublonné avec les passages Web. Les profils des
deux plugins ne doivent pas se chevaucher.

Ce plugin étant de cible `output`, l'allowlist par défaut expose aussi l'outil
MCP dynamique `plugin_parallel_fast` (un appel Parallel autonome, borné à 30 s).

## Par défaut, sans rien faire

Ce plugin est **intégré au paquet** (`brained_search/builtin_plugins/`) et fait
partie de l'allowlist par défaut : une instance neuve l'exécute sans racine à
créer, sans allowlist à écrire. L'allowlist effective est :

- `BRAINED_PIPELINE_PLUGINS` **présente** (même vide) ou allowlist enregistrée
  dans `pipeline_plugins.json` → votre liste remplace les défauts ;
- sinon → les plugins intégrés (`parallel_search`, `parallel_fast`).

## Désactivation et personnalisation

- **Désactiver** : retirez `parallel_fast` de l'allowlist (interface
  « Resources → Plugins », ou `BRAINED_PIPELINE_PLUGINS` sans son nom).
- **Personnaliser** (`max_results`, `timeout_s`, code) : copiez ce dossier dans
  votre racine des plugins et modifiez votre copie — elle **éclipse** la
  version intégrée (la racine utilisateur est consultée en premier).

Réglages : `max_results` (défaut 10 résultats), `timeout_s` (défaut 15 s, borné
par le temps restant de la recherche et plafonné à 30 s côté service).
