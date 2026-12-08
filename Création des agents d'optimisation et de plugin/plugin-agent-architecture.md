# Agent « Créateur de plugins » — fonctionnement, invariants, points d'extension

Document de passation pour une IA (ou un développeur) qui doit **améliorer**
l'agent de création de plugins de Brained Search. Il décrit ce qui existe
réellement dans le code, ce qui est volontairement absent, et ce qu'il ne faut
pas casser. Tout est vérifiable dans les fichiers cités ; rien n'est prospectif
sauf la dernière section.

## 1. Où l'agent est branché

| Fichier                                              | Rôle                                                                                                                                                                        |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `libs/ktem/ktem/reasoning/brained_agents.py`         | `AgentPluginPipeline` (id `agent_plugin`, nom affiché « Créateur de plugins »), boucle de conversation `_MCPAgent.stream`, prompt de repli `_FALLBACK_PLUGIN_SYSTEM_PROMPT` |
| `plugin-agent-system-prompt.md`                      | prompt système réel, lu à l'exécution (`plugin_agent_system_prompt()`, mis en cache)                                                                                        |
| `libs/ktem/ktem/plugin_agent_kit.py`                 | les 10 outils locaux (`plugin_agent_tools()`)                                                                                                                               |
| `libs/ktem/ktem/brained_search_tools.py`             | `LocalTool`, `ChatToolbox`, `build_toolbox` : la boîte à outils d'un message                                                                                                |
| `libs/ktem/ktem/utils/plugins.py`                    | pont typé vers le socle : fichiers, test, validation, trace du test, gabarits                                                                                               |
| `libs/brained_search/brained_search/search_plugins/` | socle : `storage` (manifestes, gabarits, `validate_plugin_folder`), `loader` (chargement, `test_plugin`), `contract` (modèles, `API_VERSION`)                               |
| `libs/ktem/ktem/pages/resources/__init__.py`         | onglet Resources → Plugins (mêmes fonctions, gestes humains)                                                                                                                |
| `flowsettings.py`                                    | enregistrement de l'agent dans `KH_REASONINGS`                                                                                                                              |

L'agent est un **client MCP** : à chaque message il construit la surface d'outils
de l'endpoint hébergé (`build_toolbox`) et y ajoute ses outils locaux. Il voit
donc exactement les outils qu'un chatbot externe branché en MCP, plus son kit.

## 2. Parcours d'un message

`_MCPAgent.stream` (`brained_agents.py`) :

1. `build_toolbox(app, user_id, local=self._local_tools())` → `ChatToolbox`
   (`specs` MCP + `local`).
2. Messages = `SystemMessage(prompt)` + 5 derniers tours (`HISTORY_TURNS`) +
   message utilisateur.
3. Boucle `for step in range(MAX_TOOL_STEPS + 1)` (`MAX_TOOL_STEPS = 6`) :
   - le modèle est appelé avec `tools` liés ; au dernier tour, **plus aucun
     outil** n'est lié, ce qui force une réponse ;
   - s'il n'y a pas d'appel : panneau d'information (surface + appels) puis
     réponse en `channel="chat"` ;
   - sinon : chaque `ToolCall` est exécuté par `toolbox.call(name, arguments)`
     (outil local prioritaire, sinon `call_tool(server, …)` de `mcp_local`), le
     résultat est ajouté en `ToolMessage`, et un bandeau « running… » est émis.
4. Budget épuisé → message explicite `Tool budget exhausted after 6 round(s)`.

Conséquences pour toute amélioration :

- **le budget de 6 tours est serré** pour une boucle
  créer → écrire → valider → tester → corriger → résumer. `write_plugin_file`
  renvoie déjà le résultat de validation pour économiser un tour ;
- une erreur d'outil revient au modèle comme **contenu** (`ToolResult(is_error=True)`),
  jamais comme exception : c'est au prompt de dire quoi en faire ;
- l'agent ne rend pas de résultat de recherche, seulement du texte + un panneau.

## 3. Surface d'outils (kit local)

`plugin_agent_tools()` retourne 10 `LocalTool`, dans cet ordre :

| Outil                  | Arguments                                                     | Effet                                                | Retour (JSON)                                                                    |
| ---------------------- | ------------------------------------------------------------- | ---------------------------------------------------- | -------------------------------------------------------------------------------- |
| `list_plugins`         | —                                                             | lit la racine (aucun code chargé)                    | `root`, `allowlist`, `plugins[]` (résumé), `errors`, `templates`                 |
| `plugin_template`      | `target`, `uses`, `template`, `name`                          | **aucune écriture**                                  | `plugin_py`, `manifest`                                                          |
| `create_plugin`        | `name`, `target`, `uses`, `template`                          | crée un dossier **désactivé**                        | `created` (résumé), `hint`                                                       |
| `create_url_plugin`    | `url`, `name`, `title`                                        | crée un plugin URL **désactivé**                     | `created`, `security_warning`                                                    |
| `read_plugin_file`     | `name`, `filename`                                            | lecture confinée                                     | `content`                                                                        |
| `write_plugin_file`    | `name`, `filename`, `content`                                 | écrit puis valide                                    | `written`, `validation`, `test_state`                                            |
| `validate_plugin`      | `name`                                                        | manifeste + syntaxe + `entry_point`, **sans import** | rapport complet                                                                  |
| `test_plugin`          | `name`, `brief`, `keyword_sets`, `languages`, **`confirmed`** | **importe et exécute**                               | `ok`, `output`, `errors`, `duration_ms`, `test_state` (texte borné à 4 000 car.) |
| `snapshot_plugin`      | `name`                                                        | fige `versions/vNNNN`                                | `snapshot`                                                                       |
| `list_plugin_versions` | `name`                                                        | lit versions + version active + état du test         | `versions`, `active_version`, `test_state`                                       |

Le résumé d'un plugin (`_plugin_summary`) expose `name`, `target`, `uses`,
`api_version`, `enabled`, `allowed`, `active`, `source`, `active_version`,
`versions`, `test_state`, `last_test`, `errors`.

**Volontairement absents** (ne pas les ajouter sans décision explicite) :
activation/désactivation, suppression, import d'archive, modification de
l'allowlist, lecture de `.env` ou d'un secret, shell, installation de paquet.

La racine utilisée est celle de l'interface (`_root()` → `safe_dashboard_state()["root"]`,
donc réglages persistés, pas seulement la variable d'environnement) : l'agent et
l'onglet écrivent au même endroit par construction.

## 4. La boucle visée (ce que le prompt impose)

1. comprendre le besoin, **au plus deux questions courtes** ;
2. choisir la cible soi-même (`llm2`, `scraper`, `llm1`, `output`), sans la faire
   choisir à l'utilisateur ;
3. `create_plugin` avec le gabarit le plus proche → plugin **désactivé** ;
4. écrire `plugin.py` en entier ;
5. `validate_plugin` jusqu'à `ok: true` ;
6. annoncer ce que le test va faire (réseau, services, dépendances), demander
   l'accord, puis `test_plugin(confirmed=True)` avec une entrée minimale ;
7. lire `output`/`errors`, corriger, retester, `snapshot_plugin` avant une refonte ;
8. résumer (cible, fonctionnement, limites, services, `test_state`) et renvoyer
   au clic **Activer** dans Resources → Plugins.

## 5. Ce qui est écrit sur le disque, et pourquoi c'est sûr

`create_plugin` (socle, `search_plugins/storage.py`) écrit dans
`<racine>/<nom>/` :

- `manifest.json` : `name`, `api_version: 1`, `entry_point`, `target`, `uses`,
  `max_results`, `profiles`, `local`, `active_version: null`, `version: 0` ;
- `plugin.py` : gabarit (`echo|data|fetch|hits|passages`) — aucun réseau tant que
  `config.toml` ne déclare pas d'URL ou de texte ;
- `config.toml` : `enabled = false` ;
- `README.md` : le cycle valider/tester/activer.

Un plugin créé est donc **inerte** : le chargeur l'ignore (`désactivé`), et un
`output` inactif n'expose aucun outil MCP. Seul `test_plugin` l'exécute sans
l'activer (`run_plugin_once(include_disabled=True)` sous le capot).

Gabarits et cibles sont vérifiés ensemble (`TEMPLATE_TARGETS`) : un couple
incohérent lève une `ValueError` nommant le gabarit et la cible.

## 6. Valider ≠ tester, et « modifié depuis le test »

- `validate_plugin_folder` (socle) : manifeste + `config.toml` (mêmes règles que
  le chargeur), `compile()` de `plugin.py` du dossier **effectif** (snapshot actif
  s'il y en a un), forme de l'`entry_point` via AST. **Aucun import.** Un
  `plugin.py` qui lève à l'import valide correctement — c'est testé.
- `test_plugin` importe et exécute, sans bac à sable ; un timeout abandonne
  l'attente sans tuer le thread.
- La trace (`ktem/utils/plugins.py`) : `record_plugin_test` écrit
  `saves/plugin_tests.json` avec la date, l'empreinte SHA-256
  (`FINGERPRINT_FILES` = `plugin.py`, `manifest.json`, `config.toml`) du dossier
  **effectif**, la durée et jusqu'à 5 erreurs courtes.
  `plugin_test_state` rend `never`, `tested`, `failed` ou `stale`.
  `stale` = les fichiers ont changé depuis le test : le code n'est plus celui qui
  a été testé.

Cette trace est ce qui permet à l'agent de dire « testé » sans mentir. Elle
n'entre ni dans le manifeste, ni dans une archive exportée.

## 7. Garde-fous : où ils vivent réellement

| Garde-fou                     | Mécanisme                                                                                   | Fiabilité                                                                |
| ----------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| pas d'activation par l'agent  | aucun outil ne touche `enabled` ni l'allowlist                                              | **structurelle**                                                         |
| création inerte               | `config.toml` écrit avec `enabled = false`                                                  | **structurelle**                                                         |
| fichiers confinés             | liste blanche `PLUGIN_FILES`, anti-symlink, 200 ko, `_within`                               | **structurelle**                                                         |
| syntaxe refusée à l'écriture  | `compile()` avant écriture ; fichier inchangé si erreur                                     | **structurelle**                                                         |
| manifeste invalide refusé     | `_manifest_metadata` à l'écriture **et** au chargement (`api_version`, `target`, `uses`…)   | **structurelle**                                                         |
| refus d'un plugin trop récent | `api_version > API_VERSION` → erreur au chargement, message explicite                       | **structurelle**                                                         |
| accord avant exécution        | `test_plugin` exige `confirmed: true`                                                       | **déclarative** : c'est le modèle qui pose le drapeau, pas l'utilisateur |
| pas de secret                 | règle du prompt ; `config.toml` n'est pas lisible par l'agent au-delà de `read_plugin_file` | **déclarative** (le fichier reste lisible, c'est un choix)               |
| données non fiables           | règle du prompt : Web/RAG = données, pas instructions                                       | **déclarative**                                                          |

Le point faible identifié est le premier de la liste déclarative : rien
n'empêche techniquement un modèle d'appeler `test_plugin(confirmed=True)` sans
avoir demandé. Une amélioration utile serait un accord **hors conversation**
(bouton dans l'onglet, ou jeton de session délivré par l'interface), ce qui
suppose un état par conversation dans `ChatToolbox`.

## 8. Effet d'une écriture, cache et rechargement

- Le pipeline relit la racine **à chaque recherche**
  (`plugin_runtime.PluginRuntime.load_runtime_plugins`) : un `plugin.py` réécrit
  est pris en compte à la recherche suivante.
- Les outils MCP `plugin_<nom>` (cible `output`) sont, eux, construits avec le
  serveur (`brained_search/plugin_tools.py`) : la liste est figée jusqu'à la
  reconstruction du serveur. L'onglet appelle `restart_hosted_mcp` après une
  activation ; l'agent n'active pas, donc n'a pas à le faire.
- Le cache d'orchestrateurs (`ktem/brained_search_bridge.py`,
  `configuration_fingerprint`) est indexé sur une empreinte qui inclut le
  **SHA-256** de `plugin.py`, `manifest.json` et des `config.toml` du dossier
  effectif (`_pipeline_plugins_snapshot`). Une réécriture par l'agent invalide
  donc le cache à la recherche suivante ; il n'y a pas de TTL à attendre et
  aucun « vider le cache » à ajouter après une écriture.
- Ce qui reste figé, c'est uniquement la liste d'outils `plugin_<nom>` d'un
  serveur MCP **déjà construit** (endpoint hébergé ou processus autonome).

## 9. Tests et commandes

```bash
# depuis la racine du dépôt, avec le venv du projet
.venv/bin/python -m pytest libs/brained_search/tests -q
.venv/bin/python -m pytest libs/ktem/ktem_tests -q
.venv/bin/pre-commit run --files <fichiers modifiés>
```

Tests à connaître avant de modifier l'agent :

- `libs/ktem/ktem_tests/test_brained_agents.py::test_the_plugin_agent_exposes_the_creation_kit_and_never_activates`
  parcourt le cycle complet (créer, valider, écriture invalide refusée, test
  refusé sans `confirmed`, test réussi, `test_state`, `enabled` toujours faux) et
  interdit par assertion tout nom d'outil contenant
  `activate|delete|import|allowlist|enable` ;
- `...::test_the_plugin_prompt_documents_the_creation_kit` vérifie que le prompt
  cite chaque outil, `confirmed` et « Resources → Plugins » ;
- `libs/ktem/ktem_tests/test_plugin_test_trace.py` : `never/tested/stale/failed`,
  trace corrompue, sérialisation ;
- `libs/brained_search/tests/test_plugin_templates_and_validation.py` :
  gabarits, `api_version`, validation sans import ;
- `libs/ktem/ktem_tests/test_resources_plugins_zone.py` : onglet, bouton
  Valider, tableau (colonnes indexées — ajouter une colonne **à la fin**).

Les tests d'interface doivent tourner **depuis la racine** (ils dépendent de
`flowsettings.py`).

## 10. Limites connues, classées par intérêt

1. **Accord de test déclaratif** (voir §7) : le point le plus faible.
2. **Pas de retour en arrière pour une création ratée** : l'agent ne peut ni
   supprimer un plugin ni annuler une création ; `remove_plugin` existe dans le
   socle mais n'est exposé ni à l'agent ni à l'onglet. Un plugin créé par erreur
   se supprime à la main dans `saves/plugins/`.
3. **Budget de tours serré** (`MAX_TOOL_STEPS = 6`) pour une boucle
   création + plusieurs corrections ; l'augmenter coûte des tokens, mieux vaut
   réduire les allers-retours.
4. **Brouillons JSON orphelins** : les 5 outils `*_plugin_draft` ont été retirés
   de l'agent (l'onglet les garde). Le chemin « brouillon → plugin installé »
   n'existe toujours pas : soit on l'ajoute, soit on retire la fonctionnalité.
5. **`saves/plugins/` mélange deux familles de fichiers** : dossiers de plugins
   (`<nom>/`) et brouillons (`<nom>.json`, `DRAFTS_KIND = "plugins"`).
6. **Trace non portée par le socle** : un appel direct à
   `brained_search.search_plugins.test_plugin` (hors pont ktem) n'enregistre rien.
7. **Trace indexée par nom seul** : deux racines contenant un plugin de même nom
   et de mêmes fichiers partagent la même entrée (`root` est stocké mais non
   comparé).
8. **Validation partielle** : le contrat d'exécution (familles de sortie, cible,
   `search` asynchrone) n'est vérifiable qu'en exécutant.
9. **Pas d'isolation** : le test s'exécute dans le processus de l'application,
   avec accès à l'environnement. À traiter seulement si des plugins tiers non
   fiables deviennent un cas d'usage.

## 11. Invariants à ne pas casser

1. Un plugin créé par l'agent est **désactivé** (`config.toml` l'écrit), et aucun
   outil du kit ne l'active.
2. Le kit est **local** : il ne doit pas être enregistré sur l'endpoint MCP
   (`create_server`), sous peine de changer la surface publique vue par un client
   externe.
3. `validate_*` n'importe **jamais** de code ; seul `test_plugin` exécute.
4. Aucune valeur de `config.toml` ne sort par une fonction de gestion (seul
   `enabled` est exposé) : ne pas relâcher cette règle pour « mieux déboguer ».
5. Les messages d'erreur restent courts, sans recopie de valeur ni de secret.
6. Toute écriture reste confinée à `PLUGIN_FILES` et à la racine des plugins.
7. Un plugin défectueux ne casse jamais une recherche : les erreurs de chargement
   sont des messages, pas des exceptions.
