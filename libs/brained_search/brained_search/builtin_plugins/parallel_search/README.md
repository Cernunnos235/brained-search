# parallel_search — extraits web Parallel vers sum_LLM

Plugin de pipeline **intégré**, actif par défaut (cible `llm1`, profil
`balanced` / `brained_search`) : un appel `web_search` au serveur MCP public de
Parallel (`https://mcp.parallel.ai/mcp`, **sans inscription ni clé**), dont les
extraits deviennent des passages du corpus de sum_LLM — fusionnés et
dédoublonnés avec les passages Web du pipeline, jamais exposés à part.

- **Entrées** : le brief (objectif) et les ensembles de mots-clés de la
  recherche ; un seul appel par recherche, une requête par ensemble (3 à 6
  mots).
- **Sortie** : passages `plugin` (texte, URL, titre, date de publication
  quand Parallel la donne), confinés en `<web_source plugin="parallel_search">`
  dans le prompt de sum_LLM.
- **Erreurs** (limite de débit 429, délai, erreur MCP, réponse mal formée) :
  une entrée `partial_errors` (stage `plugin:parallel_search`), aucune
  relance, la recherche continue.
- **Résultat nul** : zéro mot-clé ou zéro résultat → sortie vide, pas d'erreur.

Le profil `fast` n'est **pas** servi ici : `fast_search` attend la réponse de
Parallel _en plus_ de sa réponse habituelle, hors plafond de passages — c'est
le plugin jumeau [`parallel_fast`](../parallel_fast/) (cible `output`) qui s'en
charge. Les profils des deux plugins ne doivent pas se chevaucher.

## Par défaut, sans rien faire

Ce plugin est **intégré au paquet** (`brained_search/builtin_plugins/`) et fait
partie de l'allowlist par défaut : une instance neuve l'exécute sans racine à
créer, sans allowlist à écrire. L'allowlist effective est :

- `BRAINED_PIPELINE_PLUGINS` **présente** (même vide) ou allowlist enregistrée
  dans `pipeline_plugins.json` → votre liste remplace les défauts ;
- sinon → les plugins intégrés (`parallel_search`, `parallel_fast`).

## Désactivation et personnalisation

- **Désactiver** : retirez `parallel_search` de l'allowlist (interface
  « Resources → Plugins », ou `BRAINED_PIPELINE_PLUGINS` sans son nom).
- **Personnaliser** (`max_results`, `timeout_s`, code) : copiez ce dossier dans
  votre racine des plugins et modifiez votre copie — elle **éclipse** la
  version intégrée (la racine utilisateur est consultée en premier).

Réglages : `max_results` (défaut 10 résultats), `timeout_s` (défaut 15 s, borné
par le temps restant de la recherche et plafonné à 30 s côté service).
