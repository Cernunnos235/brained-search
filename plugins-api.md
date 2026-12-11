# Contrat d'API — plugins de pipeline

Ce fichier est le **contrat stable** entre le socle
(`brained_search.search_plugins`, `brained_search.fetch_service`,
`brained_search.plugin_tools`, `brained_search.plugin_runtime`), le pont
d'application (`ktem.brained_search_bridge`) et les pages Gradio
(« Resources → Plugins », « Unified search » → _Plugins_ et _Interroger un
plugin directement_). Il décrit les noms, les signatures et les retours
réellement livrés ; toute évolution garde ces noms (un alias est ajouté plutôt
qu'un renommage).

Le pont d'interface (`ktem.utils.plugins`) **importe** ces noms une fois, à
l'import du module : un socle incomplet échoue au démarrage avec le nom de la
fonction manquante (`PluginApiUnavailable`), au lieu de chercher la fonction
dans plusieurs modules et d'essayer plusieurs formes d'appel.

Trois principes valent pour toutes les fonctions :

1. **le rendu ne charge aucun code** — l'état vient de `describe_plugins`, qui
   ne lit que `manifest.json` et `config.toml` ; importer `plugin.py` est un
   acte explicite (activation, test, appel direct, outil MCP) ;
2. **rien de sensible ne sort** — aucune valeur de `config.toml` n'est renvoyée
   par une fonction de gestion (seul `enabled` est exposé), les messages
   d'erreur ne recopient jamais une valeur, les sorties sont bornées ;
3. **chemins confinés** — racine des plugins, écritures atomiques, liens
   symboliques refusés, archives validées avant toute écriture.

## 0. Deux mécanismes différents, deux vocabulaires

Le dépôt a deux sortes d'extensions tierces. Elles ne se chargent pas au même
moment, ne s'activent pas de la même façon et **ne se remplacent pas** :

|                | **fournisseur de recherche**                                                    | **plugin de pipeline**                                                                                        |
| -------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| module         | `brained_search.provider_plugins`                                               | `brained_search.search_plugins`                                                                               |
| paquetage      | paquet Python installé, groupe d'entry points `brained_search.providers`        | dossier sous la racine des plugins (`plugin.py` + `manifest.json` + `config.toml`)                            |
| ce qu'il rend  | des résultats web (comme SearXNG)                                               | une étape du pipeline : `hits` (`llm2`, `scraper`), `passages`/`documents` (`llm1`), `data` (`output`)        |
| où on le règle | `Resources → Categories` (un fournisseur par catégorie d'application)           | `Resources → Plugins` (installer, activer, autoriser)                                                         |
| cycle de vie   | installé avec `pip`, chargé à la recherche, **pas** de versionnement sur disque | installé/copié dans un dossier, versionné en snapshots `versions/vNNNN`, activé par `config.toml` + allowlist |
| désactivation  | retirer le nom de la liste de la catégorie                                      | `enabled = false` **et/ou** retirer de `BRAINED_PIPELINE_PLUGINS`                                             |

D'où les noms employés partout (documentation et interface) :
**« fournisseurs de recherche »** pour les entry points, **« plugins de
pipeline »** pour les étapes (l'onglet `Resources → Plugins`, la page
« Unified search » et les outils MCP `plugin_<nom>` ne parlent que de ces
derniers). Les deux mécanismes ne sont pas fusionnés : leurs cycles de vie
(paquet installé vs dossier versionné) et leurs droits (résultats web vs
exécution d'une étape) diffèrent trop pour un seul modèle.

## 1. Modèle : installé, activé, autorisé

Un plugin existe dès qu'un dossier est présent sous la racine
(`BRAINED_PIPELINE_PLUGINS_DIR`, défaut `saves/plugins` à la racine de
l'appli) :

```
<root>/<name>/manifest.json     # métadonnées, active_version
            /plugin.py          # le code exécuté (entry_point = plugin:Plugin)
            /config.toml        # enabled + surcharges + paramètres libres
            /README.md          # facultatif, texte libre
            /versions/vNNNN/    # instantanés figés (snapshot)
```

L'**exécution** demande deux gestes distincts, et c'est volontaire :

| Geste                                                     | Écrit                                                | Effet                                        |
| --------------------------------------------------------- | ---------------------------------------------------- | -------------------------------------------- |
| installer (copie, import ZIP, création, création par URL) | le dossier                                           | le plugin est visible, **jamais exécuté**    |
| `enabled = true` (`set_plugin_enabled`)                   | `config.toml`                                        | le plugin est actif **sur disque**           |
| autoriser (`set_pipeline_plugin_allowlist`)               | `pipeline_plugins.json` + `BRAINED_PIPELINE_PLUGINS` | le plugin peut être chargé par une recherche |

Un plugin est donc exécuté quand il est **installé + `enabled` + dans
l'allowlist**. L'allowlist est **ordonnée** : les plugins d'une même étape
s'exécutent en parallèle (`asyncio.gather`), mais l'ordre de la liste fixe
l'ordre d'agrégation des sorties. Le bouton « Activer » de
`Resources → Plugins` fait les deux gestes en un seul appel
(`apply_plugin_settings`), « Activer sur disque uniquement » ne touche pas à
l'allowlist, « Retirer de la liste » ne touche pas à `enabled`. Chaque geste
affiche ensuite l'état du serveur MCP hébergé.

### Plugins intégrés : plus aucun depuis la 39ᵉ passe (Parallel est un fournisseur)

Le paquet ne livre **aucun** plugin de pipeline (`BUILTIN_PLUGIN_SPECS` est
vide). Les deux qui l'étaient — `parallel_search` et `parallel_fast`, liés au
service Parallel — sont devenus un **fournisseur Web** à part entière
(`brained_search.providers.parallel`, 4.md §4.43), rangé avec LangSearch et
AnySearch parmi les API sans quota : un interrupteur, et une branche dédiée du
pipeline. Il n'est **pas** dans la vague : un seul appel MCP par recherche, et
ses extraits ne passent ni par sel_LLM ni par le scraping — avec synthèse ce
sont des passages `web` versés au corpus de sum_LLM, sans synthèse un bloc à
part en fin de réponse (`parallel_results`).

L'allowlist reste pour les plugins **écrits par l'utilisateur** :

- l'allowlist effective est la variable `BRAINED_PIPELINE_PLUGINS` (ou
  `pipeline_plugins.json`) quand elle est **présente** — même vide, car une
  allowlist vide est le choix explicite de n'autoriser rien ;
- sans variable ni fichier, il n'y a **rien** à charger (`default_plugin_specs()`
  rend `[]`) : une instance neuve n'exécute aucun plugin, et aucun dossier de la
  racine n'est scanné ;
- la racine de l'utilisateur reste **prioritaire** quand une allowlist nomme un
  plugin : un dossier de même nom sous sa racine éclipse une éventuelle copie
  intégrée ; `describe_plugins` marque les intégrés (`builtin: true`) — il n'y
  en a plus, mais la marque reste dans le contrat ;
- pour retirer un plugin : l'ôtez de l'allowlist (interface ou variable).
  L'empreinte de configuration et l'état du tableau de bord suivent
  l'allowlist **effective**.

## 2. Métadonnées et état d'une racine

```python
describe_plugins(root=None) -> list[dict]       # racine absente ou invalide => []
describe_plugin(root, name) -> dict | None      # None si nom invalide/absent/hors racine
```

Chaque entrée décrite porte : `name`, `api_version`, `path`, `entry_point`,
`target`, `uses`, `max_results`, `version`, `active_version`, `versions` (noms
`vNNNN` triés),
`versions_detail` (`[{name, active, path, has_plugin_py}]`), `has_config`,
`has_plugin_py`, `has_working_plugin_py`, `enabled` (bool), `source`
(`"working"` ou `"version"`), `effective_path` (dossier réellement chargé),
`profiles`, `local`, `weight`, `timeout_s`, `errors` (messages courts, jamais
de valeur de configuration).

`active_version` non nul + snapshot présent ⇒ `source = "version"` et
`effective_path` pointe le snapshot ; snapshot absent ⇒ erreur décrite
(`snapshot vNNNN introuvable`) et repli sur les fichiers de travail. Un
`config.toml` illisible est signalé sans désactiver le plugin (une faute de
frappe ne doit pas couper silencieusement une étape de recherche).

## 3. Activation, réglages, versions, création

```python
set_plugin_enabled(root, name, enabled: bool) -> dict          # état décrit
set_plugin_config(root, name, values: dict) -> dict            # état décrit
activate_version(root, name, version: str | None) -> dict      # état décrit
create_snapshot(root, name) -> Path                            # fige et active
delete_snapshot(root, name, version) -> dict                   # refuse le snapshot actif
create_plugin(root, name, target, uses="both", template="echo") -> dict
create_url_plugin(root, name, url, title="") -> dict           # cf. §4
remove_plugin(root, name, confirm=False) -> {"removed", "path"}
```

- `set_plugin_enabled` n'écrit que la clé `enabled`.
- `set_plugin_config` accepte les clés connues `enabled`, `max_results` (1–50),
  `timeout_s` (> 0, plafonné à 60 s), `weight` (0–10), `profiles` (alias
  `deep`/`long` et noms d'outils MCP ; liste vide = tous les profils) et
  `local`, plus des **clés libres** scalaires (str/int/float fini/bool) ou
  listes de scalaires. Refuse (`ValueError`) tables, `None`, dates, listes
  imbriquées, clés avec point ou séparateur de chemin, texte > 2 000
  caractères, liste > 100 éléments, fichier > 20 000 octets. Les autres clés du
  fichier sont **préservées** ; un `config.toml` illisible ou contenant des
  **sections TOML** est refusé plutôt que réécrit (aucune perte silencieuse).
- `create_snapshot` copie `plugin.py`, `manifest.json` et, s'il existe,
  `config.toml` dans `versions/vNNNN` (`max(existants) + 1` : rien n'est
  supprimé ni écrasé). Le manifeste du snapshot reçoit `version` (entier) et un
  `active_version` qui pointe **sur lui-même** ; celui de travail pointe sur le
  même snapshot.
- `activate_version(root, name, None)` revient aux fichiers de travail ; une
  version inexistante, mal nommée (`../../evil`), hors racine ou sans
  `plugin.py` lève `ValueError`/`FileNotFoundError`. Le manifeste de travail
  est réécrit atomiquement, les autres champs conservés ; un snapshot dont le
  manifeste déclare un autre `name` est refusé.
- `delete_snapshot` refuse le snapshot actif : revenir d'abord aux fichiers de
  travail, pour qu'un manifeste ne pointe jamais une version absente.
- `create_plugin` crée `manifest.json`, `plugin.py` (gabarit), `config.toml`
  avec `enabled = false` et un `README.md` qui décrit le cycle
  valider/tester/activer ; la racine est créée si elle manque (action
  d'administration explicite). Nom `^[a-z0-9_]+$` non réservé, dossier
  inexistant, cible/`uses`/gabarit valides. Le manifeste écrit porte
  `api_version` (voir §3 bis).
- `remove_plugin` exige `confirm=True` (suppression irréversible).

`RESERVED_NAMES` interdit les noms de cibles (`llm1`, `llm2`, `scraper`,
`output`) et ceux des fournisseurs (`searxng`, `langsearch`, `brightdata`…).

## 3 bis. Version de contrat, gabarits, validation sans exécution

```python
API_VERSION = 1                       # version de contrat acceptée par ce socle
TEMPLATES = ("echo", "data", "fetch", "hits", "passages")
TEMPLATE_TARGETS = {"echo": ("llm2", "scraper", "llm1", "output"),
                    "data": ("output",), "fetch": ("scraper",),
                    "hits": ("llm2", "scraper"), "passages": ("llm1",)}
render_plugin_template(target, uses="both", template="echo",
                       name="mon_plugin") -> dict   # {"plugin_py", "manifest", …}
validate_plugin_folder(root, name) -> dict           # {"ok", "errors", "warnings", …}
```

**`api_version`** est un entier du manifeste, absent des manifestes antérieurs
(il vaut alors `API_VERSION`). Une valeur supérieure à celle du socle est
refusée **au chargement**, avec le message `api_version N non prise en charge (contrat 1 attendu)` : le plugin n'est pas chargé, aucun code n'est exécuté, et
les autres plugins continuent de fonctionner. Une valeur non entière est
refusée de la même façon. C'est la seule façon propre de refuser un plugin
incompatible : un échec à l'exécution serait plus tardif et moins lisible.

**Gabarits** : `echo` (défaut) accepte les quatre cibles et ne fait aucun appel
réseau ; `data` (`output`), `fetch` (`scraper`), `hits` (`llm2`/`scraper`) et
`passages` (`llm1`) montrent la forme attendue et lisent leur entrée dans les
**clés libres** de `config.toml` (`source`, `url`, `urls`, `text`). Sans cette
configuration, ils rendent une sortie vide : un gabarit créé reste donc inerte,
et son test ne déclenche aucun accès réseau imprévu. Un couple
cible/gabarit incohérent lève `ValueError` en nommant le gabarit et sa cible.

**`validate_plugin_folder`** est la validation **sans exécution** :

- manifeste et `config.toml` : mêmes règles de normalisation que le chargeur,
  donc mêmes messages (`describe_plugin` est réutilisé) ;
- `plugin.py` du dossier **effectif** (snapshot actif s'il y en a un) : lecture
  bornée puis `compile()`, jamais d'import ;
- `entry_point` : `plugin:<attribut>`, l'attribut devant être défini au niveau
  du module ; une fabrique `create_plugin` est signalée (elle est prioritaire au
  chargement) ;
- avertissements : `description` absente, `config.toml` absent, version active
  différente des fichiers de travail.

Retour : `{ok, name, target, uses, entry_point, api_version, effective_path, errors, warnings}`. Ne lève pas pour un plugin absent (l'erreur est dans
`errors`). Ce que la validation **ne peut pas** voir : le contrat structurel
d'une instance (cibles, familles de sortie, `search` asynchrone), qui n'est
vérifié qu'à l'exécution par `test_plugin`.

### Trace du dernier test

```python
FINGERPRINT_FILES = ("plugin.py", "manifest.json", "config.toml")
TESTS_FILE_NAME = "plugin_tests.json"        # sous saves/
record_plugin_test(root, name, result) -> dict
plugin_test_record(name) -> dict | None
plugin_fingerprint(root, name) -> str        # SHA-256 des fichiers effectifs
plugin_test_state(root, name) -> str         # never | tested | failed | stale
```

Le pont d'interface (`ktem.utils.plugins`) enregistre le verdict de chaque
`test_plugin`, avec l'empreinte SHA-256 des fichiers **effectivement chargés**.
`stale` signifie que `plugin.py`, `manifest.json` ou `config.toml` a changé
depuis le test : le code n'est donc plus celui qui a été testé, et l'interface
comme l'assistant doivent le dire ainsi. La trace est une donnée d'affichage :
elle n'entre ni dans le manifeste, ni dans une archive exportée.

### Assistant « Créateur de plugins » (`ktem.plugin_agent_kit`)

L'agent du chat dispose d'outils **locaux** (ils n'entrent pas dans la surface
MCP publique) : `list_plugins`, `plugin_template`, `create_plugin`,
`create_url_plugin`, `read_plugin_file`, `write_plugin_file`,
`validate_plugin`, `test_plugin`, `snapshot_plugin`, `list_plugin_versions`.

Il n'a **aucun** outil pour activer, désactiver, supprimer, importer une archive
ou modifier l'allowlist : ces gestes restent ceux de l'utilisateur dans
« Resources → Plugins ». `test_plugin` exige `confirmed: true`, qui n'est posé
qu'après un accord explicite dans la conversation, parce que le test importe et
exécute le code. Le prompt système (`plugin-agent-system-prompt.md`) porte le
contrat, la boucle valider/tester/corriger et les règles de sécurité.

## 4. Plugins créés depuis une URL (page fixe ou modèle `{query}`)

```python
validate_page_url(url) -> (url, mode)       # "page" ou "search_template"
URL_TEMPLATE_MARKER = "{query}"
create_url_plugin(root, name, url, title="") -> dict   # état décrit (+ "warning")
# avertissement seul : brained_search.search_plugins.storage.url_warning(url) -> str
```

Le mode est décidé par l'URL, sans appel réseau :

| URL            | Mode              | À l'exécution                                                                   |
| -------------- | ----------------- | ------------------------------------------------------------------------------- |
| sans `{query}` | `page`            | la **même** page est relue à chaque appel                                       |
| avec `{query}` | `search_template` | `{query}` est remplacé par la requête encodée (`quote`, sans caractère réservé) |

`validate_page_url` refuse : non-chaîne, vide, > 2 048 caractères, espace ou
caractère de contrôle, schéma autre que `http`/`https` (donc `javascript:`,
`data:`, `file:`), URL sans hôte, **identifiants** (`user:pass@`) et `{query}`
dans l'hôte (un modèle ne peut pas changer de destination). `url_warning`
signale les paramètres de requête et, plus explicitement, ceux dont le nom
évoque un secret ; dans ce cas l'URL est **masquée** (query string retirée)
dans la description du manifeste et de l'outil MCP.

Le code généré (`URL_PLUGIN_TEMPLATE`) est petit et **sans réseau direct** : il
lit la page par `services.fetch_url` (§8), puis classe les passages :

- termes = mots normalisés (`normalize_for_match`) du brief et de tous les
  ensembles de mots-clés, longueur > 2 ;
- score d'un passage = nombre de ces termes **présents comme mots** (pas par
  sous-chaîne : « rag » ne compte pas dans « paragraphe ») ;
- tri décroissant par score, **stable** à score égal (ordre de la page) ;
- `items` = `max_passages` (défaut 5, plafonné par `max_results` et par 10) ;
- aucun passage pertinent ⇒ les premiers passages sont renvoyés avec la note
  « aucun passage ne correspond à la requête » ; page sans passage mais avec du
  texte ⇒ un item unique construit sur le texte.

Sortie (`PluginOutput.data`, sérialisable et bornée) :

```json
{
  "title": "…",
  "url": "…",
  "mode": "page|search_template",
  "query": "…",
  "items": [
    {
      "title": "…",
      "url": "…",
      "score": 2,
      "snippet": "≤400 c.",
      "text": "≤2000 c."
    }
  ],
  "score": 2,
  "matched": 1,
  "total": 4,
  "note": ""
}
```

`manifest.json` porte `target = "output"`, `uses = "both"`, une `description`
(et `mcp_description`) qui rappelle que le résultat est **la page consultée,
pas une SERP analysée** ; `config.toml` porte `enabled = false`, `url`, `mode`,
`title` et `max_passages = 5`. Un plugin créé n'est donc jamais actif :
l'activer est un geste explicite, l'autoriser un second.

## 5. Fichiers

```python
read_plugin_file(root, name, filename) -> str
write_plugin_file(root, name, filename, content: str) -> dict
    # {"name", "filename", "path", "size", "created"}
```

Liste blanche stricte : `plugin.py`, `config.toml`, `manifest.json`,
`README.md` (rien de `versions/`, rien d'ajouté par un plugin). Plafond
200 000 octets, UTF-8 strict, liens symboliques et chemins hors racine refusés.
Validation **avant** écriture : `plugin.py` doit compiler, `manifest.json` doit
être un objet JSON dont `name` égale le dossier (champs connus validés),
`config.toml` doit être du TOML relisible. Écrire `plugin.py` **n'active
rien** : un snapshot actif le reste jusqu'à `activate_version(root, name, None)`.

## 6. Archives (import / export)

```python
export_plugin_archive(root, name) -> bytes
import_plugin_archive(root, data: bytes, replace=False) -> dict   # état décrit
```

Export = fichiers de **travail** : `manifest.json` (`active_version` remis à
`null`), `plugin.py`, `README.md` s'il existe, `config.toml` **expurgé**. Les
clés dont le nom contient `key`, `token`, `secret`, `password`, `passwd`,
`credential`, `auth` ou `cookie` ne sont **jamais** exportées ; les sections
TOML non plus ; une configuration illisible n'est pas exportée du tout. Les
entrées s'appellent `<name>/<fichier>`, ce qu'accepte l'import.

Import : un **seul** dossier racine, nom `^[a-z0-9_]+$` non réservé, fichiers
de la liste blanche uniquement, anti **zip-slip** (chemin absolu, `..`,
profondeur ≠ 2), liens symboliques refusés, 20 fichiers / 2 Mo compressés / 2
Mo décompressés au plus, 200 000 octets par fichier. Manifeste, `config.toml`
(TOML relisible) et `plugin.py` (compilation) sont validés **avant** toute
écriture ; `active_version` doit être `null` (les snapshots ne sont pas
exportés). Décompression dans un dossier temporaire sous la racine, puis
renommage ; en cas d'échec, le dossier précédent est restauré. `replace=False`
refuse un plugin déjà installé ; le plugin importé est **désactivé**.

## 7. Chargement, test, services

```python
load_plugin(name, root=None, services=None, include_disabled=False) -> (plugin | None, list[str])
load_plugins(specs=None, services=None, root=None, include_disabled=False) -> (list, list[str])
parse_plugin_specs(specs) -> list[str]
validate_plugin_specs(specs) -> (valid: list[str], errors: list[str])

run_plugin_once(name=None, root=None, plugin=None, brief="", keyword_sets=None,
                 languages=None, services=None, timeout_s=10.0,
                 include_disabled=False) -> dict
test_plugin(name=None, root=None, plugin=None, brief="", keyword_sets=None,
            languages=None, services=None, timeout_s=10.0,
            include_disabled=True) -> dict
```

- `load_plugin` ne lève jamais ; les raisons sont explicites : `non trouvé sous la racine des plugins`, `désactivé (config.toml : enabled = false)`. Les entrées doivent être des noms
  de dossiers sous la racine.
- `test_plugin` exécute le plugin **une fois**, désactivé compris pour l'UI,
  **sans rien activer** ni modifier l'allowlist ; `run_plugin_once` est le
  chemin de production et refuse les plugins désactivés. Un
  plugin `blocking` (fonction `search` synchrone) est exécuté dans un fil.
  Retour : `{ok, name, target, uses, duration_ms, output, errors, warnings, counts, truncated}` ; `output` est le `PluginOutput` sérialisé
  (`model_dump(mode="json")`) **après** `truncate_output` et
  `validate_output_for_target` ; `ok == (errors == [])`, `truncated` signale une
  coupe par `max_results`. Un délai, une exception, une sortie illisible ou un
  contrat invalide deviennent un message dans `errors` — l'appel ne lève
  jamais.

### Le service `fetch_url` (`brained_search.fetch_service`)

```python
make_fetch_url(orchestrator_or_config=None)   # await fetch_url(url, timeout=None)
build_plugin_services(orchestrator=None, config=None) -> PluginServices
default_plugin_services() -> PluginServices    # hors runtime (essai, appel direct)
complete_plugin_services(services) -> PluginServices
```

`fetch_url` lit **une** page par le scraper du pipeline
(`scrape.extract_page_content`) : schémas http(s), hôtes publics (anti-SSRF,
résolution DNS épinglée), `robots.txt` (cache partagé par user-agent et TTL de
la configuration), plafond d'octets, délai, cache de pages et repli Jina
configuré. Une page interdite par `robots.txt` est refusée **sans** repli Jina
(envoyer la page à un tiers contournerait la décision). Le service rend un
dictionnaire borné `{url, title, text, date, passages: [{text, url, title, date}]}` : texte ≤ 20 000 caractères, ≤ 20 passages. Délai : celui demandé
(défaut 10 s), plafonné à 60 s ; en pratique `ctx.timeout_s`, déjà borné par le
temps restant de la recherche. Le plugin attend la fin et ne reçoit jamais
d'objet non sérialisable.

### Le service `parallel_search` (`brained_search.parallel_service`)

```python
await services.parallel_search(objective, keyword_sets, timeout_s=None, max_results=None)
# -> [{url, title, date, text}, ...]   lève ParallelSearchError(code, message)
# codes : rate_limited | timeout | mcp_error | bad_response
```

Seconde et dernière voie réseau des plugins : **un** appel `web_search` au
serveur MCP public de Parallel (`https://mcp.parallel.ai/mcp`, sans clé ni
inscription), l'endpoint étant figé côté serveur — un plugin ne choisit ni
l'hôte ni l'outil (`web_search` seul, pas de `web_fetch`). Les ensembles de
mots-clés deviennent des requêtes de 3 à 6 mots (≤ 6 requêtes, dédoublonnées) ;
une liste vide d'ensembles ne déclenche **aucun appel** et rend `[]`. La
réponse est validée champ par champ : URL http(s) obligatoire (sinon l'entrée
est écartée), ≤ 3 extraits par résultat, `max_results` entrées (défaut 10,
plafond 50), extrait ≤ 4 000 caractères, réponse brute ≤ 500 000 caractères ;
déduplication interne par (URL, extrait). Les dates `publish_date` sont
normalisées en `YYYY-MM-DD` — absentes ou invalides, elles valent `None`,
jamais inventées. Sur 429, délai, erreur MCP ou réponse mal formée :
`ParallelSearchError` borne et codée, **une seule tentative** (aucune relance,
aucun traitement de `Retry-After`) ; le runtime la rapporte dans
`partial_errors` (stage `plugin:<nom>`) et la recherche continue. Délai :
`timeout_s` (défaut 10 s, plafond 30 s), en pratique `ctx.timeout_s`.

Le service est **conservé** pour les plugins écrits par l'utilisateur (il est
aussi celui du fournisseur Web `providers/parallel.py`, qui ne fait que le
ramener au contrat commun des fournisseurs). Les deux plugins qui l'utilisaient
dans le paquet (`parallel_search`, `parallel_fast`) n'existent plus :
Parallel est un fournisseur Web à branche dédiée, interrogé **une fois par
recherche** avec les mots-clés de tous les ensembles et piloté par un
interrupteur (4.md §4.43). Un plugin tiers peut toujours l'appeler — c'est la même voie
réseau étroite, et la même erreur bornée.

## 8. Outils MCP dynamiques : un outil par plugin `output`

```python
PLUGIN_TOOL_PREFIX = "plugin_"
plugin_tool_name(name) -> "plugin_<name>"
plugin_name_from_tool(tool) -> name | None
list_plugin_tools(specs=None, root=None, reserved=()) -> (specs, errors)
call_plugin_tool(plugin_name, query, keyword_sets=None, lang=None, root=None,
                 services=None, timeout_s=None) -> dict
await call_plugin_tool_async(...) -> dict      # version bornée
run_direct_plugin(root=None, name="", query="", keyword_sets=None,
                  languages=None, services=None, timeout_s=None) -> dict
```

- **Le listing ne charge aucun code** : `list_plugin_tools` dérive de
  `describe_plugins` (manifestes, `enabled`, `target`) et de l'allowlist. Un
  outil n'apparaît que pour un plugin **installé, `enabled`, autorisé, de cible
  `output`, sans erreur de manifeste ni `plugin.py` absent**. Une collision avec un
  outil fixe (`ALL_TOOLS`, `TOOL_ALIASES`) écarte le plugin et journalise la
  raison.
- **L'appel charge le code**, dans la limite de l'allowlist : `call_plugin_tool`
  revérifie l'allowlist à l'appel (un plugin retiré après la construction du
  serveur n'est plus exécutable), charge le plugin avec ses services (SearXNG
  partagé, `fetch_url`, configuration), exige `target == "output"` et exécute
  `run_plugin_once` (mêmes bornes, même troncature, `data` ≤ 100 000 caractères de
  JSON). Aucune recherche Web n'est lancée.
- Contexte reçu : `PluginContext(brief=query, keyword_sets=keyword_sets ou [[query]], languages=languages ou lang ou [])`, `user_id=None`. Le champ
  MCP historique `lang` accepte aussi l'alias `languages` ; si les deux sont
  fournis avec des valeurs différentes, l'appel renvoie une erreur claire.
  Lorsque les valeurs sont identiques, `languages` est prioritaire.
- Retour, de forme stable : `{ok, plugin, target, output, errors, duration_ms}` (+ `warnings` éventuels). Ni configuration ni secret. Aucune
  exception ne sort : plugin absent, désactivé, hors allowlist, d'une autre
  cible ou en erreur ⇒ `{"ok": false, "errors": [...]}`.
- Politique partagée : timeout MCP plafonné à **30 s**, autres exécutions à
  **60 s**, au plus **2** appels simultanés à l'échelle du processus. Le timeout
  abandonne l'attente mais ne termine pas le thread Python sous-jacent. Le
  délai par défaut d'exécution est **10 s**.
- `run_direct_plugin` est l'alias public utilisé par l'interface (bouton
  « Interroger le plugin ») : même exécution, même allowlist, même rapport.
- Schéma d'entrée commun (`PLUGIN_TOOL_INPUT_SCHEMA`) : `query` (requis),
  `keyword_sets` (facultatif, défaut `[[query]]`), `lang` / `languages`
  (facultatifs, `languages` est l'alias du champ historique `lang`).

## 9. Sélection MCP

```python
create_server(orchestrator, *, tools=None, plugin_tools=None, ...)  # brained_search.mcp_server
plugin_tool_names(specs=None, root=None) -> list[str]
selected_plugin_tools(selection=_UNSET) -> set | None   # ktem.mcp.server
selected_fixed_tools(selection) -> set | None
available_plugin_tools() -> list[str]
```

- `create_server` enregistre les outils fixes selon `tools` et les outils de
  plugins selon `plugin_tools` : `None` = tous les plugins actifs ; un itérable
  n'expose que les noms demandés. Les deux sélections sont **séparées** : un
  nom `plugin_…` n'est jamais passé à `tools` (sinon il serait signalé comme
  outil inconnu et contournerait l'allowlist).
- Côté application, la sélection cochée (`mcp_tools.json`, priorité sur
  `BRAINED_MCP_TOOLS`) est découpée par `selected_fixed_tools` /
  `selected_plugin_tools` : une sélection explicite n'expose que les
  `plugin_…` qu'elle contient. L'interface liste les outils disponibles
  (`plugin_tool_names`, exposé côté application par
  `available_plugin_tools`) pour qu'ils puissent être cochés.
- **La liste est figée à la construction du serveur** : ajouter un plugin,
  l'activer, le désactiver ou changer l'allowlist exige une reconstruction —
  redémarrage de l'endpoint hébergé (`restart_mcp_server`, déclenché par les
  boutons d'activation) ou relance du serveur autonome.

## 10. Application : allowlist, racine, persistance (pont ktem)

```python
plugin_dashboard_state(root=None) -> dict
apply_saved_pipeline_plugins() -> {"applied", "skipped", "errors", "persisted"}
set_pipeline_plugin_allowlist(names) -> {"plugins", "path", "message"}
set_pipeline_plugins_root(path) -> {"root", "path", "message"}
apply_plugin_settings(payload) -> {"message", "state", "errors"}
configuration_fingerprint() -> str
```

`plugin_dashboard_state()` retourne : `root`, `directory`, `preview`,
`root_exists`, `allowlist` (ordre conservé), `allowlist_valid`, `invalid`,
`plugins` (entrées de `describe_plugins` + `allowed`), `errors`, `sources`
(`{"allowlist": "fichier"|"environnement"|"absent", "root": …}`),
`persisted`, `persisted_path`, `mcp` (note sur le MCP autonome). Un `root`
facultatif permet de **prévisualiser** un dossier avant de l'enregistrer.

Persistance : `saves/pipeline_plugins.json` à la racine de l'appli
(`{"plugins": [...], "directory": "…"}`), appliquée aussi à `os.environ`.
Priorité documentée : **une variable déjà définie l'emporte** (lancement, test,
opérateur) et n'est jamais écrasée ; les valeurs posées depuis le fichier
suivent le fichier (mécanisme `_APPLIED_ENV`, dans le module partagé).
`apply_saved_pipeline_plugins()` est appelée à l'import du pont (démarrage de
l'application et du MCP hébergé) : l'allowlist survit au redémarrage même sans
`BRAINED_PIPELINE_PLUGINS`.

## 10 bis. `pipeline_plugins.json` : une seule source de vérité

Le fichier, son chemin, sa lecture et son écriture vivent dans
`brained_search.search_plugins.settings` — **un seul** module, appelé par
l'application et par le serveur MCP autonome :

```python
settings_path(app_data_dir=None) -> Path
load_settings(app_data_dir=None) -> {"plugins", "directory", "errors", "persisted", "path"}
save_settings(plugins, directory, app_data_dir=None) -> Path    # atomique
apply_settings_to_environment(app_data_dir=None) -> {"applied", "skipped", "errors", "persisted", "path"}
set_environment_value(name, value) -> None                      # geste administratif
environment_source(name) -> "fichier" | "environnement" | "absent"
```

**Chemin** — le premier trouvé gagne :

1. `BRAINED_PIPELINE_PLUGINS_CONFIG` : chemin **du fichier** (surcharge de
   déploiement, utile si le serveur autonome ne partage pas le dossier de
   données de l'application) ;
2. `<dossier des sauvegardes>/pipeline_plugins.json` : `BRAINED_SAVES_DIR`
   s'il est posé, sinon `saves/` sous la **racine de l'appli**, c'est-à-dire le
   parent de `KH_APP_DATA_DIR` (`/app/saves` dans l'image Docker) — au même
   endroit que les autres sauvegardes de l'application.

L'application passe son `KH_APP_DATA_DIR` **résolu** : elle n'a besoin d'aucune
variable. `flowsettings.py` publie cette variable dans l'environnement, pour
que le paquet `brained_search` (qui ne lit pas ce fichier) résolve la même
racine par défaut des plugins, `saves/plugins`.

**Précédence** — fichier (base) < environnement (surcharge de déploiement). Une
variable **présente** dans l'environnement, même vide, l'emporte : c'est le
moyen de retirer tous les plugins d'un déploiement sans toucher au fichier.
`apply_settings_to_environment` ne pose donc une valeur que si la variable est
absente, ou si c'est le fichier qui l'avait posée (elle suit alors le fichier).

**Fichier absent** — aucun réglage persisté (`persisted = False`) : le chargeur
retombe sur l'environnement et sur `saves/plugins`, rien n'est créé, aucune
erreur n'est signalée. **Fichier illisible** (JSON invalide, mauvaise forme) :
l'erreur est nommée dans `errors`, le fichier est ignoré et l'environnement
n'est **pas** écrasé.

**Écritures concurrentes** — écriture **atomique** (fichier temporaire unique
dans le même dossier, `fsync`, puis `os.replace`) : un lecteur voit toujours un
JSON complet, deux écrivains (deux threads, deux instances de l'application) ne
se volent pas leur fichier temporaire. Le **dernier écrit gagne**, sans fusion
de champs ; un enregistrement ne portant que l'allowlist doit relire l'état
courant pour conserver la racine (c'est ce que fait le pont). Le serveur MCP
autonome ne fait que **lire** : il applique le fichier à la construction du
serveur (donc à son démarrage), et sa liste d'outils reste figée ensuite.

`set_pipeline_plugin_allowlist` / `set_pipeline_plugins_root` valident
(entrées `^[a-z0-9_]+$` non réservées ; racine non vide,
sans octet nul, rendue absolue), lèvent `ValueError` **sans rien écrire** en
cas d'erreur, posent la variable d'environnement et vident le cache
d'orchestrateurs.

`apply_plugin_settings(payload)` accepte : `allowlist` (ou `plugins` liste /
chaîne), `root` (ou `directory` ; vide = inchangé), `enabled` (ou
`activation`, `{nom: bool}`) et `plugins` **dictionnaire**
`{nom: {réglage: valeur}}` (`free_keys` fusionné) écrit par
`set_plugin_config`. Chaque étape est indépendante, les erreurs sont nommées,
la fonction **ne lève jamais** et retourne toujours `state`.

`configuration_fingerprint()` couvre, pour chaque plugin de l'allowlist, le
manifeste (`name`, `active_version`, `entry_point`), les champs de routage
(`target`, `uses`, `profiles`, `local`), `enabled`, `version`, `versions`, et
le **SHA256** de `plugin.py`, `config.toml` et `manifest.json` du dossier
effectif (snapshot actif ou fichiers de travail). Modifier un plugin autorisé
— code, configuration, `enabled`, version active — invalide le cache
d'orchestrateurs ; modifier un plugin non autorisé n'a aucun effet. Aucun
contenu n'entre dans l'empreinte : uniquement des hachages.

## 11. Limites assumées

- **Le code d'un plugin n'est pas isolé** (ni bac à sable, ni signature) :
  l'activation et l'allowlist sont les deux seules barrières, d'où la case de
  confiance de l'interface. Ne l'activez que si vous avez lu le code.
- **Aucun outil de gestion n'est exposé par MCP** : ni test, ni import, ni
  accès à la racine ou à `config.toml`. Un outil `plugin_<name>` ne rend que la
  sortie de son plugin.
- **Serveur MCP autonome** : autre processus, mais **le même fichier**. Il lit
  `pipeline_plugins.json` (chemin : `BRAINED_PIPELINE_PLUGINS_CONFIG`, sinon
  `saves/` sous la racine de l'appli) à la construction du serveur ; une
  variable `BRAINED_PIPELINE_PLUGINS` / `BRAINED_PIPELINE_PLUGINS_DIR` posée à
  son lancement reste prioritaire. Sa liste d'outils est figée à la
  construction : un changement dans l'interface demande une relance.
- **Serveur MCP hébergé** : même processus que l'application ; l'allowlist et
  `enabled` sont relus à chaque recherche, mais `tools/list` ne reflète un
  nouveau plugin qu'après reconstruction (redémarrage de l'endpoint).
- **Bornes par plugin** : `data` ≤ 100 000 caractères de JSON, texte de page
  ≤ 20 000 caractères, ≤ 20 passages, 5 URL de `scraper` par recherche, poids
  RRF 0,8 par défaut, délai ≤ 60 s (runtime) et ≤ 30 s (outil MCP). Le pire cas
  d'une recherche croît avec le nombre de plugins **output** autorisés : c'est
  l'administrateur qui décide combien il en charge.
- **Appel direct** : il exécute le plugin hors recherche unifiée ; il ne
  modifie ni l'activation ni l'allowlist, et ne redémarre pas le MCP.

## 12. Vérification

Socle : `libs/brained_search/tests/test_search_plugins.py`,
`test_plugin_management.py`, `test_plugin_runtime.py`, `test_plugin_tools.py`,
`test_plugin_settings.py` (fichier `pipeline_plugins.json` : chemin,
précédence, écritures concurrentes, lecture par le serveur autonome),
`test_orchestrator_plugins.py`, `test_pipeline_plugins_e2e.py`,
`test_parallel.py` (service Parallel, fournisseur, branche dédiée : passages
sum_LLM ou bloc fast, plus aucun plugin livré) et
`test_shared_searxng.py`. Application :
`libs/ktem/ktem_tests/test_brained_plugin_settings.py`,
`test_mcp_plugin_selection.py`, `test_resources_plugins_zone.py`,
`test_plugin_results.py` et `test_brained_orchestrator_cache.py`.

Ces suites couvrent : état sans fuite de configuration, persistance de
`enabled`, réglages validés, versions, création (squelette et URL),
fichiers (liste blanche, confinement, liens symboliques, bornes), archives
(zip-slip, lien symbolique, racine unique, validation avant écriture,
remplacement), suppression confirmée, `load_plugin`/`test_plugin` (délai,
exception, cible, troncature, plugin bloquant), `fetch_url` (robots, bornes),
allowlist (priorité, persistance), sélection MCP (outils fixes vs `plugin_…`),
`apply_plugin_settings` et empreinte de configuration.
