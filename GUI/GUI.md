# GUI.md — Modifier l'interface de Brained Search : ce qu'un agent doit savoir

> Ce document décrit **l'interface telle qu'elle est dans le code** (relecture des
> fichiers, puis construction réelle de l'UI et suite `libs/ktem/ktem_tests`
> exécutées dans cet environnement). Les références `fichier:ligne` renvoient à
> cet état ; les chiffres cités sont **mesurés**, pas estimés.
>
> Repères mesurés : Gradio **4.39.0** (`gradio>=4.31.0,<5`,
> `libs/ktem/pyproject.toml:29`), Python 3.10, **422 tests** `libs/ktem/ktem_tests`
> passés en 35,4 s, dont la construction complète de l'UI. L'onglet de recherche
> est un `run_btn.click` à **74 entrées / 19 sorties** et son callback `_run` fait
> plus de 400 lignes.
>
> À lire avec [`1.md`](1.md) §3 (assemblage de l'UI), §4.5 (onglet « Unified
> search »), §7 (ce qu'il faut préserver), §8.5 (dette d'UI déjà connue) et
> [`docs/reglages-reference.md`](docs/reglages-reference.md) (réglages exposés,
> généré depuis le code).

---

## 1. Ce qu'est ce GUI — et ce qu'il n'est pas

C'est une application **Gradio « Blocks » rendue côté serveur** : chaque écran est
du Python qui instancie des composants (`gr.Textbox`, `gr.Accordion`, …) et câble
des événements (`.click`, `.change`). Il n'y a :

- **aucun build front-end** — pas de `node_modules`, pas de bundler, pas de React.
  `assets/css/main.css`, `assets/js/main.js` et `assets/theme.py` sont **lus comme
  du texte au démarrage** (`app.py:47-61`) puis passés à `gr.Blocks`
  (`app.py:199-206`) ;
- **aucun framework d'i18n** — les libellés sont des chaînes littérales ;
- **aucune page HTML séparée** : les onglets sont déclarés ensemble et rendus
  ensemble, un onglet masqué reste construit.

Conséquence pratique : modifier le GUI = modifier du Python, plus éventuellement
le CSS/JS statique. Rien à compiler, rien à migrer. En revanche **beaucoup de
composants sont adressés par leur `elem_id` depuis le CSS/JS**, donc un
renommage casse silencieusement (§4).

Un seul serveur, trois modes de service choisis au lancement (`app.py:17-32`,
`launch.sh`), la GUI étant la même dans les trois :

| Condition             | Mode   | Serveur                                              |
| --------------------- | ------ | ---------------------------------------------------- |
| `KH_DEMO_MODE=true`   | démo   | FastAPI + login Google (`authlib`), monté sur `/app` |
| `KH_SSO_ENABLED=true` | SSO    | FastAPI + `gradiologin` (Keycloak ou Google)         |
| sinon                 | simple | `demo.queue().launch()` direct, port 7861 par défaut |

---

## 2. Carte du code

| Fichier                                                | Lignes | Rôle dans l'UI                                                                                 |
| ------------------------------------------------------ | ------ | ---------------------------------------------------------------------------------------------- |
| `app.py` (racine)                                      | 224    | point d'entrée : modes, port, `ALLOWED_PATHS`, `GRADIO_TEMP_DIR`                               |
| `libs/ktem/ktem/app.py`                                | 324    | `BaseApp.make()` (fabrique des `gr.Blocks`), cycle de vie, classe `BasePage`                   |
| `libs/ktem/ktem/main.py`                               | 219    | **déclaration des onglets** et de leurs `elem_id`                                              |
| `libs/ktem/ktem/pages/brained_search.py`               | 3268   | onglet « Unified search » : formulaire, exécution, rendu des résultats                         |
| `libs/ktem/ktem/pages/settings.py`                     | 518    | page Settings : onglets de réglages, rendu générique, enregistrement par utilisateur           |
| `libs/ktem/ktem/llms/provider_bridge.py`               | 269    | pont « Settings → Provider settings » → pool `llm_table` (origine `provider_settings`)          |
| `libs/ktem/ktem/pages/providers_settings.py`           | 375    | sous-onglet « Provider settings » (catalogue d'inférence, tableau des modèles → pool)          |
| `libs/ktem/ktem/pages/search_api_settings.py`          | 96     | sous-onglet « Search API settings » (clés de recherche)                                        |
| `libs/ktem/ktem/pages/resources/__init__.py`           | 1943   | onglet Resources : Index Collections, LLMs, Embeddings, Rerankings, Categories, Plugins, MCP … |
| `libs/ktem/ktem/pages/chat/`                           | 2255   | onglet Chat (panneau, contrôles, suggestions, rapport)                                         |
| `libs/ktem/ktem/pages/setup.py`, `login.py`, `help.py` | 699    | premier démarrage, connexion, aide                                                             |
| `libs/ktem/ktem/assets/css/main.css`                   | 1167   | **feuille unique** : `@font-face`, jetons `--brained-*`, variables Gradio dérivées, atomes, composants, pages |
| `libs/ktem/ktem/assets/js/main.js`                     | 395    | déplacement de boutons dans le DOM, globals appelés depuis Python (`toggleChatColumn`, …), thème persistant, renommage du bouton d'ajout du tableau des modèles |
| `libs/ktem/ktem/assets/theme.py`                       | 195    | `KotaemonTheme` (dérivé de `gradio.themes.Soft`) : familles locales, palette, rayons, clair + sombre |
| `libs/ktem/ktem/assets/fonts/`                         | 9 fichiers | `.woff2` embarqués (Inter 400/500/600/700, Space Grotesk 600/700, IBM Plex Mono 400/500/600), servis par `/file=` |
| `libs/ktem/ktem/utils/status.py`                       | 82     | `StatusMarkdown` : remplace ✅/❌/⚠️/🔁 par les badges `.brained-badge` **au rendu**            |
| `libs/ktem/ktem/settings.py`                           | 166    | `SettingItem` / `BaseSettingGroup` : le contrat de données des réglages                        |
| `flowsettings.py`                                      | 971    | valeurs `KH_*` lues à l'import : nom, docstrings, réglages exposés                             |
| `libs/ktem/ktem_tests/test_app_ui_builds.py`           | 119    | **construit toute l'UI** et vérifie que les contrôles existent et sont câblés                  |
| `libs/ktem/ktem_tests/test_providers_settings.py`      | 245    | construit la section Fournisseurs, vérifie qu'aucune clé ne s'affiche, que le tableau est fixe et que « Save models » alimente le pool |

Le paquet `libs/kotaemon` ne contient pas d'écran : c'est le moteur. Toute
modification d'interface se fait dans `libs/ktem/ktem`.

---

## 3. Cycle de vie : le contrat `BaseApp` / `BasePage`

`BaseApp.make()` (`libs/ktem/ktem/app.py:175`) ouvre un `gr.Blocks` puis appelle,
**dans cet ordre** : `ui()` → `declare_public_events()` → `subscribe_public_events()`
→ `register_events()` → `on_app_created()`.

Trois choses à retenir avant d'ajouter un écran :

1. **Une page doit être un `BasePage` posé en attribut de `App`.** Les quatre
   étapes parcourent `self.__dict__.values()` et testent `isinstance(value, BasePage)` (`app.py:222-250`, `:296-324`). Une page stockée dans une variable
   locale, dans une liste ou dans un dict **n'est jamais branchée** : ses hooks ne
   sont pas appelés, silencieusement. C'est le piège n° 1.
   _Exemple réel_ : `HelpPage` (`pages/help.py:34`) n'hérite pas de `BasePage` ;
   elle est construite mais ne participe pas au cycle. À imiter ou non selon le
   besoin, mais le savoir.
2. **Tout est construit dans le contexte du `gr.Blocks`** : les pages sont
   instanciées depuis `App.ui()` (`main.py:45-134`), donc leurs composants
   s'attachent au conteneur courant. Un composant créé dans un `__init__` de page
   avant le `with gr.Blocks` n'aurait pas de parent : c'est pourquoi les deux
   `gr.State` de l'app sont créés dans `__init__` puis explicitement `render()`és
   (`app.py:208-209`).
3. **`on_register_events()` court après la construction de tous les onglets.** Une
   page peut donc lire les composants d'une page construite **plus tard** dans
   `main.py`, à condition de le faire là et pas dans `__init__`. C'est exactement
   ce que fait l'onglet de recherche avec les clés de Settings (§7).

Pour ajouter un onglet principal : `with gr.Tab("Libellé", elem_id="mon-tab", id="mon-tab") as self._tabs["mon-tab"]: self.ma_page = MaPage(self)`, dans
`main.py`, en respectant `visible=...` (voir §4) et en ajoutant l'onglet à
`self._tabs` (utilisé par la bascule login et par « Save & Close »).

`BasePage` fournit aussi `render()` / `unrender()` : ils parcourent les attributs
et n'agissent que sur les `gr.blocks.Block` — un composant rangé dans un dict
n'est pas rendu par cette voie.

---

## 4. Les onglets, leurs `elem_id` — et pourquoi c'est un contrat

`libs/ktem/ktem/main.py:43-134` :

| Onglet            | Libellé                  | `elem_id`            | Visible si                                    |
| ----------------- | ------------------------ | -------------------- | --------------------------------------------- |
| Welcome           | `Welcome`                | `login-tab`          | `KH_FEATURE_USER_MANAGEMENT`                  |
| Chat              | `Chat`                   | `chat-tab`           | pas de gestion d'utilisateurs                 |
| Recherche unifiée | `Unified search`         | `brained-search-tab` | pas de gestion d'utilisateurs                 |
| Fichiers          | nom de l'index / `Files` | `indices-tab`        | pas de gestion d'utilisateurs, hors mode démo |
| Resources         | `Resources`              | `resources-tab`      | idem, **et** pas de SSO                       |
| Settings          | `Settings`               | `settings-tab`       | idem                                          |
| Help              | `Help`                   | `help-tab`           | idem                                          |
| Premier démarrage | (hors onglet)            | —                    | `KH_ENABLE_FIRST_SETUP`                       |

Les `elem_id` ne sont pas décoratifs : `assets/js/main.js` et `main.css` les
adressent directement. Consommés par le JS (vérifié par `grep` sur
`main.js:2-90`) : `chat-tab`, `conversation-dropdown`, `info-expand-button`,
`info-expand`, `chat-expand-button`, `main-chat-bot`, `conv-settings-panel`,
`settings-tab` (`.tab-nav`), `save-setting-btn`, `use-mindmap-checkbox`,
`citation-dropdown`, `chat-settings-expand`, `is-public-checkbox`,
`clpse-btn-*`, `chat-input`, `toggle-dark-button`. Consommés par le CSS :
`chat-tab`, `indices-tab`, `settings-tab`, `help-tab`, `resources-tab`,
`login-tab`, `file_list_view`, `toggle-dark-button`, `save-setting-btn`, etc.

Deux conséquences :

- **Renommer un `elem_id` ne casse aucun test** : l'écran s'affiche, mais la barre
  d'en-tête, le bouton de thème ou le replacement de « Save & Close » disparaît.
  Si vous devez le faire, mettez à jour CSS **et** JS dans le même commit.
- `main.js` définit des fonctions globales utilisées depuis Python :
  `toggleChatColumn` (appelée par `chat/__init__.py:570` via
  `js="function() {toggleChatColumn();}"`), `fillChatInput` (injectée en
  `onclick` dans du HTML généré, `chat/__init__.py:155`) et
  `toggleBrainedTheme` (bascule clair/sombre + `localStorage`, appelable depuis
  un `js=` si un jour le bouton devient un composant déclaré ailleurs). Un `js=` qui appelle une
  globale non définie échoue **côté navigateur uniquement**, sans erreur serveur.

Le bouton de thème ne change pas de `theme` : il bascule la classe `dark` du
`body`, et le CSS s'appuie sur les variables Gradio (`--body-text-color`,
`--border-color-primary`, …). Un style en dur (couleur littérale) cassera l'un
des deux modes.

Ce bouton (`elem_id="toggle-dark-button"`, page Chat) est **relevé par
`main.js`** : `chat/control.py:82-89` ne fait plus que basculer la classe, alors
que `main.js` intercepte le clic en phase de capture (donc avant le gestionnaire
Svelte du `<button>`), bascule lui-même, et enregistre le choix dans
`localStorage["brained-theme"]` (`globalThis.toggleBrainedTheme`). Au chargement,
le choix enregistré est appliqué ; sans choix, la préférence système
(`prefers-color-scheme`) décide. Conséquence : le `js=` de `control.py` ne
s'exécute plus, et un second bouton serait un doublon — c'est pourquoi la
persistance vit dans `main.js` plutôt que dans un nouveau composant.

---

## 5. La page Settings : le contrat des réglages

`SettingsPage` (`pages/settings.py:66`) est **générique** : elle rend ce que
`app.default_settings` décrit. Le contrat est explicite dans sa docstring :
_« le nom et l'id des composants doivent correspondre au nom du réglage dans
`app.default_settings` »_.

- La source de vérité est `BaseSettingGroup.flatten()` (`ktem/settings.py:40-48`) :
  des clés plates comme `reasoning.use` ou `index.options.<id>.<nom>`. Cette liste
  (`self._settings_keys`) pilote `components()`, `component_names()`,
  `save_setting()` et `load_setting()`.
- `render_setting_item()` (`settings.py:40`) ne connaît que sept valeurs de `component` :
  `text`, `textarea`, `number`, `checkbox`, `dropdown`, `radio`,
  `checkboxgroup`. Un `component` inconnu lève `ValueError` **à la construction** —
  donc au démarrage de l'application.
- `special_type == "llm"` / `"embedding"` marque les menus dont les `choices`
  sont remplies au chargement par `update_llms` / `update_embeddings`.
- `save_setting()` (`settings.py:439`) écrit la ligne `Settings` de l'utilisateur
  en base (SQLite `ktem_app_data/user_data/sql.db`) puis renvoie le dict dans
  `settings_state`. « Save & Close » est un `gr.Button`
  (`elem_id="save-setting-btn"`) créé **avant** les onglets et déplacé dans la
  barre d'onglets par `main.js` — ne pas le déplacer dans le code.
- Ordre des sous-onglets, donné par `on_building_ui()` (`settings.py:126`) :
  `User settings` (si gestion d'utilisateurs) → `General` → `Retrieval settings` →
  `Reasoning settings` → `Provider settings` → `Search API settings`. Les quatre
  premiers sont conditionnels (`_render_app_tab`, `_render_index_tab`,
  `_render_reasoning_tab`, et `KH_SSO_ENABLED` masque tout).
- `load_setting()` fusionne `{**défauts, **valeurs_sauvegardées}` : un réglage
  apparu après la sauvegarde prend sa valeur par défaut, il ne manque pas.

**Ajouter un sous-onglet de réglages** : suivre le modèle des deux sections
récentes — une fonction `build_xxx_section()` dans son propre module, appelée
depuis `on_building_ui()` à l'endroit voulu dans l'ordre des onglets
(`providers_tab`, `search_api_tab`, `settings.py:329-349`). Ne pas oublier que
l'ordre d'appel **est** l'ordre d'affichage.

---

## 6. « Provider settings » : la section à imiter

`pages/providers_settings.py` est le meilleur exemple récent de section riche.
Ce qui compte quand on la modifie :

- **Une seule source** : `brained_search.llm_providers` (`PROVIDERS`, `load_providers`,
  `update_provider`, `add_provider`, `reset_provider`, `test_connection`,
  `providers_path`). L'écran n'a **aucun état Gradio** : il relit le catalogue et
  l'environnement à chaque rendu. Précédence : catalogue ← `providers.json` ←
  variables d'environnement (`<ID>_API_BASE` l'emporte sur le champ).
- **`gr.render` + compteur caché** (`:290-316`). Le nombre de cartes suit le
  catalogue, inconnu à la compilation. Dans Gradio 4.39, `gr.render` ne se
  redéclenche **que** sur le chargement de la page ou sur le `change` d'une
  entrée : un bouton n'émet aucun `change`. D'où le `gr.Number(visible=False)`
  incrémenté par « Recharger ». Reproduire ce duo, ou accepter de ne voir un
  nouveau fournisseur qu'au redémarrage.
- **Aucune clé d'API ne s'affiche jamais.** La carte montre le **nom** de la
  variable (`OPENROUTER_API_KEY`), l'état « configuré / pas de clé » lu dans
  `os.environ`, et rien d'autre (`_badge`). Test : `_badge` et `configured`
  n'exposent pas la valeur. **Ne jamais** faire `value=os.environ.get(...)` sur un
  champ de clé, même `type="password"`.
- **Les callbacks ne lèvent pas** : toute exception devient un `str` dans le
  `gr.Markdown` de la carte (`_save_base_url`, `_run_connection_test`,
  `_add_new_provider`, `_save_models`). Une exception dans un callback Gradio perd
  le message pour l'utilisateur.
- **Les données inconnues restent vides** : `_models_grid` écrit `None` pour un
  contexte ou une vision inconnus, jamais `0` ni `False` ; `_context_value` /
  `_vision_value` acceptent `oui/non/true/false/vide` et **refusent**
  l'enregistrement en nommant la ligne plutôt que de corriger en silence.
- **Le tableau** : `gr.Dataframe(headers=MODEL_HEADERS, datatype=["str", "number", "bool"], type="array", interactive=True, wrap=True)`. `headers` et `datatype`
  doivent rester alignés, sinon les colonnes se décalent.
- **Structure** : `build_providers_section()` remplit le contexte courant (un
  `gr.Group`, comme `reasoning_tab` remplit le sien) et ne retourne rien. Une
  section qui doit exposer ses composants à une autre page retourne un dict (voir
  §7).

Test dédié : `ktem_tests/test_providers_settings.py`, dont
`test_a_provider_card_builds` — indispensable, car **les cartes ne sont
construites qu'au rendu** : un argument refusé par cette version de Gradio
(`info=` sur `gr.Dataframe`, par exemple) ne casse pas la compilation, seulement
l'écran, qui reste vide.

---

## 7. « Search API settings » : le pont entre deux pages

Sept clés (LangSearch, AnySearch, Jina, Decodo, Keenable, Bright Data, ReefAPI)
ont quitté la colonne de l'onglet de recherche pour Settings. Le montage est
volontairement indirect et **fragile si on le déplace** :

1. `search_api_settings.SEARCH_API_KEY_FIELDS` décrit
   `(attribut, libellé, aide)` ; `build_search_api_settings_section()` rend
   `{attribut: gr.Textbox}` et la page Settings le garde dans
   `self.search_api_keys` (`settings.py:339-349`).
2. `BrainedSearchPage.on_register_events()` commence par
   `_attach_search_api_keys()` (`brained_search.py:2236`), qui **recopie** les
   composants sur la page de recherche sous leurs anciens noms
   (`self.langsearch_api_key`, …). Tout le reste du fichier continue de lire ces
   attributs : lancement, sauvegarde des réglages, « Recharger les défauts ».
3. Si un champ manque, `_attach_search_api_keys` lève un `RuntimeError` explicite.
   L'onglet de recherche étant construit **avant** Settings dans `main.py`, ce
   n'est possible que parce que la lecture a lieu dans `on_register_events`, après
   toute la construction. **Ne déplacez pas cet appel** dans `__init__` ou
   `on_building_ui` : vous obtiendrez un `RuntimeError` au démarrage.

Règles pour un nouveau champ de clé :

- `gr.Textbox(type="password", value="")` — jamais de valeur par défaut, jamais
  de valeur lue depuis l'environnement ;
- l'`info` nomme la variable de repli (`Empty = …`) et, si la clé est gratuite,
  l'URL où l'obtenir ;
- la valeur saisie vaut **pour la session** : elle n'entre pas dans les réglages
  persistés (le dict `components()` ne la contient pas) ;
- un fichier de réglages enregistré **masque** les clés (`***`, `ktem/saves.py:75`
  et `mask_secrets`) et une valeur masquée n'est jamais relue : ne comptez pas sur
  le fichier pour transporter un secret.

La construction complète de l'UI (`test_app_ui_builds`) passe par ce chemin :
renommer un champ sans mettre à jour `SEARCH_API_KEY_NAMES` fait échouer ce test
avec le `RuntimeError`, c'est le garde-fou.

---

## 8. L'onglet « Unified search » (la page à connaître avant d'y toucher)

`pages/brained_search.py` fait 3505 lignes pour un seul écran. Structure :

- **colonne de saisie (`scale=2`, `#search-settings-col`)** : hors accordéon, la
  barre de recherche seulement — brief, pastilles de sources, profil et bouton
  `#search-run-btn` ; puis **sept** blocs repliés — `Search plan — queries and
  documents` (mots-clés, plan auto sel_LLM, collections), `Models (LLM)`
  (sum_LLM/sel_LLM, preset sel_LLM, replis : fournisseur choisi dans **tout**
  le catalogue OpenAI-compatible — `_fallback_provider_choices()`, « — no key »
  quand la clé manque — et modèle proposé par ce fournisseur, champ libre),
  `Limits, budget & web scraping`
  (limites, budget, scraping, et le registre d'autorité : mode
  `registry`/`weighted`/`off` et pays),
  `Engines, providers & quota` (SearXNG, LangSearch, AnySearch, Parallel,
  « How much do you search? », Decodo, Keenable, Bright Data, ReefAPI en
  sections `###`), `Plugins & direct query`, `Answer quality & export`,
  `Save & load the settings` ;
- **colonne de résultats (`scale=2`)** : statut, réponse, affirmations, sources,
  passages, URL rejetées, contradictions, informations manquantes, trace,
  exports, puis les accordéons de résultat.

### Le callback monolithique

`self.run_btn.click(self._run, inputs=[…75 composants…], outputs=[…19 sorties…])`
(`brained_search.py:2457`) et `async def _run(...)` (`:3044`). **Ajouter une
option demande cinq modifications cohérentes** :

1. le composant dans `on_building_ui()` ;
2. son ajout dans `inputs=[...]` du `run_btn.click` ;
3. le paramètre correspondant dans la signature de `_run` (**même position**) ;
4. son passage dans `SearchRequest` / `SearchOptions` (ou dans le réglage
   d'environnement prévu) ;
5. son ajout à `SAVE_FIELD_COMPONENTS` (`:160`) si l'option doit être
   sauvegardée/rechargée, et à `SECRET_FIELDS` (`:263`) si c'est un secret.

Les domaines préférés/exclus ne sont **plus** des champs de cet onglet (2026-12-20) :
le formulaire passe des listes vides (`SearchOptions` refuse `None`) et seuls
les outils MCP portent `include_domains`/`exclude_domains`. Un fichier de
réglages antérieur qui les contient reste lisible : `_settings_updates` ne lit
que les clés de `SAVE_FIELD_COMPONENTS`, les autres sont ignorées.

Une inversion de deux entrées produit un bug silencieux (aucune erreur de type) :
relisez la paire `inputs` / signature ligne à ligne. Les sorties sont aussi
positionnelles et **leur nombre est testé** (`test_app_ui_builds` exige 19) : si
vous en ajoutez une, mettez le test à jour, sinon vous ne saurez pas si le
câblage est complet.

Autres points durs de cette page :

- `_form_default_values` est relevé au début de `on_register_events` : c'est ce
  que restaure « Recharger les défauts ». Les secrets et le profil sont exclus
  (`KEPT_FIELDS`) — un secret n'a pas de défaut, et le profil commande les
  curseurs rechargés.
- Le profil (`gr.Radio`, valeurs `fast_search` / `brained_search` /
  `deep_brained_search`) ne fait que **pré-remplir** les curseurs
  (`_profile_limits`) ; une valeur modifiée l'emporte, y compris au-delà du profil.
- Les exports Markdown/JSON sont écrits dans
  `GRADIO_TEMP_DIR/brained_search/<search_id>.md|.json`
  (`exports_directory()`), parce que **Gradio ne sert que `GRADIO_TEMP_DIR` et
  `libs/ktem/ktem/assets`** (`app.py:40-44` (racine), `ALLOWED_PATHS`). Un
  `tempfile.mkdtemp()` produit un lien de téléchargement mort. Le répertoire est
  purgé au lancement suivant (`_on_app_created` → `purge_exports`).
- Les erreurs sont **rendues, pas avalées** : `_run` attrape, produit
  `❌ Search failed: <type>: <message>` et une trace partielle
  (`_failure_markdown`). Ne remplacez pas ce comportement par un `raise`.
- Les listes dynamiques se mettent à jour par `gr.update(...)`, pas en
  reconstruisant les composants (`refresh_collections`, `_load_categories`,
  `_preset_update`, `_refresh_presets`).

---

## 9. Conventions d'écriture d'écran

- **Langue** : les libellés vus par l'utilisateur sont en **anglais** dans
  l'onglet de recherche et dans Settings ; les commentaires, docstrings et
  messages de journal sont en **français**. Quelques libellés français subsistent
  (`Interroger un plugin directement`, `Résultat du plugin direct`) : ne pas
  généraliser l'un ou l'autre sans raison, et ne pas mélanger dans un même écran.
- **Boutons** : `gr.Button("Libellé", size="sm", scale=0)` dans une `gr.Row`
  (le `scale` règle la largeur). Les boutons d'action majeurs peuvent rester
  pleine largeur. `elem_classes=["right-button"]` pour un bouton aligné à droite.
- **Classes CSS utiles** : `right-button`, `fill-main-area-height`, `scrollable`,
  `no-background`, `body-text-color`, `cap-button-height`, `unset-overflow`.
- **`elem_id`** : kebab-case, stable, et référencé dans `main.css`/`main.js`
  quand il y en a besoin.
- **Sous-classe de composant** : Gradio dérive le composant Svelte de
  `get_block_name()` (`nom_de_classe.lower()`). Une sous-classe **doit** la
  surcharger (et `get_block_class()`) pour rendre le nom du composant d'origine
  — sinon la configuration envoie un type inconnu du front-end et la page reste
  sur « Chargement… » sans erreur serveur (voir `utils/status.py`).
- **Messages** : rendre un `str` dans un composant **`StatusMarkdown`**
  (`ktem/utils/status.py`) dès que c'est un statut, avec le préfixe `✅` / `❌` /
  `⚠️` / `🔁` déjà utilisé partout : le composant affiche un badge (pastille +
  libellé monospace), la chaîne garde son emoji pour les journaux, les exports
  et les tests. Un `gr.Markdown` nu n'affiche que l'emoji.
- **CSS** : aucune couleur ni rayon en dur hors des blocs de jetons. Trois
  rayons seulement (`--brained-radius-panel` 6 px, `--brained-radius-control`
  4 px, `--brained-radius-pill` 999 px, réservé aux chips) ; les variables
  Gradio sont dérivées des `--brained-*` dans le bloc `body, body.dark`.
  `!important` ne sert qu'aux propriétés que Gradio écrit en style inline.
- **Polices** : les familles sont embarquées (`assets/fonts`, `@font-face` dans
  `main.css`). Ne pas réintroduire `fonts.GoogleFont` : sans Internet, il ne
  produit qu'un `@import` qui échoue en silence. `gr.Info` / `gr.Warning` pour un
  retour transitoire (sauvegarde, mot de passe), pas pour un résultat de calcul.
- **Simplicité d'abord** : l'application vise des particuliers qui ne veulent pas
  configurer (`1.md`, préambule). Une nouvelle case à cocher ou un nouveau champ
  est un échec par défaut : préférer un comportement qui marche sans réglage et,
  au plus, un champ dans un accordéon fermé.
- **Docstrings** : ici elles expliquent **pourquoi** (contrainte Gradio, précédence
  des sources, ce qui casse sans ça), pas **quoi**. C'est le style du dépôt et
  c'est ce qui rend ces écrans reprenables ; un commentaire qui raconte le code
  sera refusé en revue.

---

## 10. Pièges Gradio 4.39 (rencontrés dans ce dépôt)

- **Arguments de composant** : la version installée fait foi. Un argument non
  supporté (`container=` sur `gr.Button`, `info=` sur `gr.Dataframe`) ne casse
  qu'à l'exécution — d'où les tests de construction. Vérifiez tout nouvel argument
  en construisant réellement le composant dans un test.
- **`gr.render`** : ne se déclenche que sur le chargement et sur le `change`
  d'une de ses entrées (§6). Pas de re-rendu à la demande sans compteur.
- **`gr.State` créé hors contexte** doit être `render()`é explicitement
  (`app.py:208-209`).
- **`gr.Dataframe`** : `type="array"` renvoie des listes (pas un DataFrame),
  `datatype` doit correspondre aux colonnes, et une cellule vide vaut `None` — pas
  `""`, pas `0`.
- **Pas d'annulation ni de limite de concurrence** : `demo.queue().launch()` sans
  `concurrency_*` (`app.py:68`, racine), aucun `cancels=` dans l'onglet de recherche. Une
  recherche `deep` (135 s) ne peut pas être interrompue et deux clics se
  sérialisent. Si vous ajoutez un bouton Stop, il faut `cancels=` **et** un
  `threading.Event` vérifié par l'orchestrateur, sinon vous ne coupez que l'UI.
- **`gr.update()`** pour modifier `choices`/`value`/`visible` d'un composant
  existant ; ne recréez pas un composant dans un callback.
- **Thème** : `Kotaemon` (`assets/theme.py`, exporté en `KotaemonTheme`), clair
  + `dark` par classe CSS sur `body` (§4). Passer par les variables Gradio.
  Depuis la passe « sobre et futuriste » : `Space Grotesk` (corps) et
  `JetBrains Mono` (traces, JSON), accent `colors.sky`, gris maison `graphite`
  (défini dans `theme.py`, neutre et sans bleu), `radius_size=sizes.radius_sm`
  (blocs 6 px, libellés 4 px) et **aucun dégradé** — les boutons primaires sont
  d'un seul ton, `sky_700` en clair (contraste 5,7:1) et `sky_600` avec texte
  `neutral_950` en sombre (4,7:1). En mode sombre, les surfaces montent par
  paliers de gris — fond `neutral_950`, panneaux `neutral_900`, cartes
  `neutral_800`, filets `neutral_600` — au lieu de plusieurs bleus : c'est cette
  échelle qui donne le relief, l'accent `sky` restant réservé aux actions.
  `GoogleFont` ne charge la police que si le navigateur a Internet ; les
  familles système qui suivent dans les tuples `font` / `font_mono` sont le
  repli obligatoire en installation isolée, et une police locale passerait par
  un `@font-face` dans `main.css`.
- **Boutons du chat** (`#chat-start-btn` ▶ et `#chat-stop-btn` ⏹,
  `pages/chat/chat_panel.py:49-63`) : leurs couleurs sont fixées dans
  `main.css`, pas par le `variant=` de Gradio. ▶ est une surface encre
  (`--body-text-color`) au glyphe inversé, ⏹ un simple contour
  (`--border-color-primary`) ; le rouge du `variant="stop"` est donc neutralisé,
  et le survol éclaircit sans couleur vive.

---

## 11. Vérifier un changement d'interface

Toutes les commandes se lancent **depuis la racine du dépôt**, avec
`THEFLOW_SETTINGS_MODULE=flowsettings` (sans quoi `theflow` charge ses réglages
par défaut et la collecte échoue sur `KH_DATABASE`).

| But                                          | Commande                                                                                                     | Attendu (mesuré)     |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | -------------------- |
| L'UI complète se construit, contrôles câblés | `THEFLOW_SETTINGS_MODULE=flowsettings .venv/bin/python -m pytest libs/ktem/ktem_tests/test_app_ui_builds.py` | 1 test passé         |
| Une section/carte se construit seule         | `… -m pytest libs/ktem/ktem_tests/test_providers_settings.py`                                                | 15 tests passés      |
| Suite ktem complète (garde-fou réel)         | `THEFLOW_SETTINGS_MODULE=flowsettings .venv/bin/python -m pytest libs/ktem/ktem_tests -q`                    | **565 passés**, 48 s |
| Vérification visuelle                        | `.venv/bin/python app.py` (port 7861, `launch.sh` pour le conteneur)                                         | —                    |
| Style avant commit                           | `pre-commit run --files <fichiers modifiés>`                                                                 | —                    |

`test_app_ui_builds` est le test le plus rentable : il réplique `BaseApp.make()`
sans serveur ni `on_app_created`, donc il attrape en quelques secondes un argument
de composant refusé, un contrôle non câblé, un onglet disparu. Il vérifie aussi des
invariants de placement (par exemple : les réglages d'outils ne sont plus dans
`Resources → MCP tools`, et les clés de recherche sont bien celles de Settings).

Style : `pre-commit` du dépôt fait black, isort (`--profile black`), flake8
(**88 colonnes**, `extend-ignore=E203`), autoflake, mypy, codespell (mots français
autorisés dans `.codespell-ignore`) et prettier sur le Markdown — donc un
`tableau` Markdown mal aligné sera reformaté. Messages de commit :
[Conventional Commits](.commitlintrc) (`feat`, `fix`, `docs`, `refactor`,
`test`, …), **sujet en français**, portée quand elle aide (`feat(reglages): …`).

---

## 12. Checklist pour une modification d'écran

1. Identifier l'endroit : onglet principal (`main.py`), page (`pages/`), ou
   section d'une page existante. Une page doit être un `BasePage` attribut de
   `App`.
2. Lire l'écran voisin qui fait déjà la même chose et le copier plutôt que
   d'inventer (`providers_settings.py` pour une liste dynamique,
   `search_api_settings.py` pour un formulaire partagé entre pages).
3. Vérifier la langue et le niveau de détail des libellés alentour ; ajouter
   l'`info=` qui dit la conséquence (« without a key, the search is skipped »).
4. Ne jamais afficher ni pré-remplir un secret ; ne jamais écrire une clé dans un
   fichier du dépôt.
5. Câbler l'événement avec des entrées/sorties **nommées dans le même ordre** que
   la signature ; mettre à jour le test si le nombre de sorties change.
6. Si un `elem_id` change : mettre à jour `main.css` et `main.js` dans le même
   commit.
7. Lancer `test_app_ui_builds` puis la suite ktem, et pour un changement visuel
   lancer l'application pour regarder l'écran (les tests ne voient pas les
   débordements ni le mode sombre).
8. Pour un nouveau réglage exposé, vérifier qu'il apparaît dans
   `docs/reglages-reference.md` (généré : `python scripts/generate_settings_reference.py`)
   si c'est un réglage de recherche.

---

## 13. Dette connue de l'interface (à ne pas aggraver)

Repris de [`1.md`](1.md) §8.5, toujours ouvert :

- **Aucune annulation** ni `concurrency_limit` sur la recherche (§10) ;
- **`_run` monolithique** : 74 entrées, 19 sorties positionnelles, un tuple de
  retour ; chaque nouvelle option touche cinq endroits ;
- **Duplication page ↔ agents du chat** : `_domain_of`, `_sources_markdown`,
  `_details_markdown` existent en double (Markdown côté page, HTML côté agents) ;
- **Deux vocabulaires de profils** : `fast`/`deep` dans `config.py`,
  `fast_search`/`deep_brained_search` dans l'UI ;
- **Références de documentation périmées** : la docstring de l'onglet cite
  `4.md §4.24` (`brained_search.py:27`) alors que le fichier s'appelle `1.md`, et
  `1.md` §6 annonce encore « 181 tests ktem » là où la suite en collecte **422**.
  Corriger au passage si vous touchez ces fichiers.

## 14. Ce que ces écrans doivent continuer de faire

Cinq propriétés sont visibles depuis l'UI et sont des exigences, pas des détails
(voir `1.md` §7) :

1. **Rien ne bloque un écran** : une clé absente se montre en grisé, une section
   sans donnée affiche un chapô, une exception devient un message.
2. **Un secret ne sort jamais** : ni à l'écran, ni dans un fichier de réglages,
   ni dans un export.
3. **Une erreur de recherche est lisible** : statut, message, trace partielle,
   `Search ID`.
4. **Les réglages sont par utilisateur** et une sauvegarde ancienne reste
   compatible (fusion avec les défauts).
5. **Les exports restent téléchargeables** (chemins servis par Gradio uniquement).

Si une demande de modification casse l'un de ces cinq points, signalez-le avant
d'implémenter.

## 15. Resources → LLMs : la vue, et le pont « Provider settings »

L'onglet **Add** a été retiré (nom, « LLM providers », spec YAML, case défaut) :
un modèle s'ajoute dans **Settings → Provider settings**, pas dans Resources.
Il reste le sous-onglet **View** : défauts par rôle, édition de la spec,
suppression, test de connexion, export `llms.json`.

Deux propriétés de la vue :

- **Colonne `origin`** : `Added` pour une entrée créée par le pont des
  fournisseurs (`provider_settings = True`), `Seeded` pour une entrée semée par
  `flowsettings.KH_LLMS`.
- **Case « Show seeded models (flowsettings) »**, décochée par défaut :
  `list_llms(show_seeded=False)` ne liste que les entrées `Added`. La cocher
  révèle les entrées semées — utile pour y déplacer un défaut de rôle, sans quoi
  un défaut semé serait invisible (le défaut bridgé, lui, est toujours listé).

Le pont vit dans `libs/ktem/ktem/llms/provider_bridge.py`
(`sync_provider_models`) : il lit le catalogue résolu (`load_providers`, clés
lues dans `os.environ` **et** `.env` par `decouple.config`, comme
`flowsettings`), crée l'entrée `LLMTable` manquante pour chaque modèle d'un
fournisseur `configured` et OpenAI-compatible (spec `ChatOpenAI` : base URL,
modèle, clé, délai 60 s), et retire ses propres entrées quand le modèle quitte
le catalogue (`retire_pool_entries`, défauts de rôle préservés). Il est appelé
au démarrage (`LLMManager.__init__`, après semis/renommages/élagages) et après
chaque enregistrement du tableau des modèles (`_save_models`) : un « Save
models » suffit, pas de redémarrage. Deux garde-fous à ne pas retirer : sans
aucun fournisseur `configured` il ne purge rien, et un `providers.json` illisible
laisse le pool inchangé. La provenance est une **colonne booléenne**
(`provider_settings`), migrée par `ensure_boolean_columns` — ne pas la mettre
dans `spec`, qui doit rester désérialisable telle quelle.

Conséquence à garder en tête : les entrées bridgées apparaissent dans **tous**
les menus qui listent le pool (sum_LLM/sel_LLM de l'onglet Search, agents du
chat, réglages des collections), pas seulement dans Resources.
