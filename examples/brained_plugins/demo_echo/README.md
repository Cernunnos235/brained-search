# demo_echo — exemple de plugin de pipeline

Plugin **d'exemple**, livré **désactivé** : ce n'est pas la racine par défaut
`./brained_plugins`, donc aucun scan automatique ne le charge. Il ne fait aucun
appel réseau, ne lit aucun secret et ne bloque pas la boucle d'événements.

Il illustre la cible `output` : son résultat s'affiche dans un bloc à part dans
l'onglet « Recherche unifiée » et, une fois le plugin actif, il devient l'outil
MCP `plugin_demo_echo`.

## Installer, puis activer

Un plugin s'**installe** (le dossier existe), s'**active** (`enabled = true`
dans son `config.toml`) et s'**autorise** (entrée dans la liste d'autorisation
ordonnée). Rien n'est exécuté avant ces trois états.

### Par l'interface (recommandé)

1. copier le dossier dans la racine des plugins :

   ```bash
   cp -r examples/brained_plugins/demo_echo ./brained_plugins/demo_echo
   ```

2. `Resources → Plugins` → « Rafraîchir » : le plugin apparaît, **désactivé** ;
3. « Tester le plugin » : il s'exécute une fois, l'état d'activation reste
   inchangé (utile pour lire la sortie avant de faire confiance au code) ;
4. cocher « Je comprends qu'activer un plugin exécute son code Python », puis
   « Activer » : le plugin passe `enabled = true` **et** entre dans la liste
   d'autorisation persistée (`saves/pipeline_plugins.json`, racine de l'appli) ;
5. l'endpoint MCP hébergé est redémarré par ce même geste : `tools/list` expose
   alors `plugin_demo_echo`. Un serveur MCP **autonome** (autre processus) lit
   le même `pipeline_plugins.json`, mais seulement à son démarrage : relancez-le.

### Par l'environnement

```bash
# depuis la racine du dépôt
cp -r examples/brained_plugins/demo_echo ./brained_plugins/demo_echo

# dans SON dossier copié : ./brained_plugins/demo_echo/config.toml
#   enabled = true

export BRAINED_PIPELINE_PLUGINS=demo_echo        # liste ordonnée, virgules
export BRAINED_PIPELINE_PLUGINS_DIR=./brained_plugins   # facultatif (défaut)
```

Les deux conditions sont nécessaires : `enabled = true` **et** présence dans la
liste d'autorisation. Sans la variable ni le fichier persisté, `load_plugins()`
ne parcourt aucun dossier. Le fichier `pipeline_plugins.json` est la source de
vérité (l'application **et** le serveur MCP autonome le lisent) ; une variable
définie au lancement garde la priorité sur lui — c'est la surcharge de
déploiement.

## Contrat

Un plugin est un objet structurel (aucune classe de base à hériter) avec :

| Attribut            | Sens                                                                                                   |
| ------------------- | ------------------------------------------------------------------------------------------------------ |
| `name`              | identique au nom du dossier, `^[a-z0-9_]+$`                                                            |
| `target`            | **une** cible : `llm2`, `scraper`, `llm1` ou `output`                                                  |
| `uses`              | entrées consommées : `brief`, `keywords` ou `both`                                                     |
| `max_results`       | 1 à 50 ; les sorties sont tronquées à cette borne                                                      |
| `profiles`          | liste blanche de profils (`fast`, `balanced`, `extended` ; alias `deep`/`long` et noms d'outils MCP)   |
| `local`             | métadonnée déclarative ; n'affaiblit **jamais** l'anti-SSRF du scraping                                |
| `async search(ctx)` | reçoit `PluginContext` (brief, ensembles de mots-clés, langues, budget restant) et rend `PluginOutput` |

Les quatre cibles :

- **`llm2`** : `hits` (URL et extraits) ajoutés aux candidats de la recherche ;
- **`scraper`** : `hits` de pages à lire, sans passer par la sélection d'URL
  (5 pages au plus par recherche) ;
- **`llm1`** : `passages` et/ou `documents` déjà extraits (le découpage final
  reste à l'orchestrateur) ;
- **`output`** : `data` (dictionnaire) rendu dans `SearchResult.plugin_results`,
  jamais injecté dans `answer` ; c'est aussi la seule cible exposée en outil
  MCP (`plugin_<nom>`).

`config.toml` peut surcharger `enabled`, `max_results`, `timeout_s`, `weight`,
`profiles` et `local` ; toutes les autres clés sont transmises au plugin dans
`services.config` (ici `prefix`). Les erreurs d'un plugin sont non bloquantes :
elles apparaissent dans `partial_errors` sous `plugin:<nom>` et la recherche
continue.

## Sortie directe

- **Onglet** : l'accordéon « Interroger un plugin directement » de
  « Recherche unifiée » exécute le plugin pour une requête précise, hors
  recherche. Le résultat
  s'affiche dans son propre bloc, jamais mélangé à la réponse ; l'activation et
  l'autorisation ne changent pas.
- **MCP** : une fois actif, le plugin est l'outil `plugin_demo_echo`
  (`query` requise, `keyword_sets` et `lang` facultatifs). Il exécute le plugin
  **une fois**, sans lancer de recherche Web, et rend
  `{ok, plugin, target, output, errors, duration_ms}`. Bornes dures : 30 s par
  appel, 2 appels simultanés. La liste des outils est figée à la construction
  du serveur MCP : réactiver ou changer l'autorisation demande un redémarrage.
- **Python** : `run_direct_plugin(racine, "demo_echo", "requête")` rend le même
  rapport, hors interface.

## Une source Web sans coder : plugin depuis une URL

`Resources → Plugins → Créer un plugin depuis une URL` génère un plugin
`output` équivalent, sans appel réseau à la création :

- **page fixe** : l'URL ne contient pas `{query}` ; le plugin relit cette page
  et en extrait les passages les plus proches de la requête ;
- **modèle de recherche** : l'URL contient `{query}` ; le marqueur est remplacé
  par la requête encodée, puis la page atteinte est lue et classée.

Le code généré lit la page par `services.fetch_url` (scraper du pipeline :
anti-SSRF, `robots.txt`, plafond d'octets, délai, repli Jina). Un paramètre
dont le nom évoque un secret masque la query string dans la description de
l'outil MCP, et une URL avec identifiants (`user:pass@`) est refusée.

## Arborescence et snapshots

```
brained_plugins/
└── demo_echo/
    ├── manifest.json        # name, target, uses, max_results, active_version…
    ├── plugin.py            # entry_point = plugin:Plugin
    ├── config.toml          # enabled, paramètres libres
    └── versions/v0001/      # snapshot figé (manifest, plugin, config)
```

`active_version` vaut `null` ici : les fichiers de travail sont lus. « Créer un
instantané des fichiers de travail » (ou
`brained_search.search_plugins.create_snapshot(racine, "demo_echo")`) copie les
fichiers dans `versions/vNNNN` et pointe `active_version` dessus. Un instantané
est immuable ; « Activer la version sélectionnée » ou « Revenir aux fichiers de
travail » décide de ce que le chargeur exécute, et les deux gestes demandent
une confirmation.

## Sécurité

- chargement **explicite** uniquement : installation + `enabled` + autorisation,
  chemins confinés à la racine (pas de `..`, pas de lien symbolique sortant) ;
- un plugin est du **code Python de confiance** : ne copiez que du code que
  vous avez lu ; il n'y a ni bac à sable ni signature ;
- aucune valeur de `config.toml` (clé d'API, jeton) n'est journalisée ; les
  messages d'erreur ne la recopient pas, et l'export ZIP expurge les clés dont
  le nom évoque un secret ;
- `local = true` est purement déclaratif : le scraping applique de toute façon
  ses gardes SSRF (schémas, IP privées, DNS épinglé) ;
- les sorties sont tronquées (résultats, extraits, textes, `data` ≤ 100 000
  caractères de JSON) pour protéger la mémoire et les jetons ;
- cet exemple ne fait aucun réseau et ne lit aucun secret.

Contrat complet (API, archives, empreinte, limites) :
[`plugins-api.md`](../../../plugins-api.md).
