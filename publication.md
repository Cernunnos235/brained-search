# publication.md — sauvegardes, jetons, publication GitHub

Complément de [`1.md`](1.md) §8.7 : à lire avant toute publication, ou quand il
faut retrouver où est un jeton. Les numéros de section sont ceux de `1.md`.

| §     | Sujet                                                            |
| ----- | ---------------------------------------------------------------- |
| §4.26 | nouveau dépôt GitHub : un commit racine, sans l'historique local |
| §8.7  | où stocker les jetons (jamais dans le dépôt)                     |

Retour : [`1.md`](1.md) · [`fournisseurs-web.md`](fournisseurs-web.md) ·
[`mcp.md`](mcp.md) · [`diagnostics.md`](diagnostics.md)

---

## 4.26 Nouveau dépôt GitHub : un commit racine, sans l'historique local

Le dépôt `github.com/Cernunnos235/brained-search` a été **supprimé puis
recréé** par l'utilisateur, pour repartir d'un dépôt propre. La publication est
donc préparée autrement que les fois précédentes : **l'historique local n'est
pas publié du tout**.

**Pourquoi.** L'historique local compte 44 commits et, depuis `ee115d7`,
`AGENTS.md` y est suivi avec un jeton GitHub en clair (§8.7). Un dépôt neuf
était l'occasion de ne pas traîner ce passé : la branche publiée est un commit
**racine** (aucun parent), donc le jeton n'existe ni dans l'arbre publié ni dans
un objet publié.

**Ce qui est publié.** Branche locale `publication-github`, commit **`d454048`**
(« Publication initiale de Brained Search ») :

| Élément          | Valeur                                                                                                                                                                      |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| arbre source     | `master` = `171fd5d` (494 fichiers)                                                                                                                                         |
| retiré           | `AGENTS.md` (instructions locales + jeton)                                                                                                                                  |
| ajouté           | bloc en fin de `.gitignore` : `AGENTS.md`, `github-token/`, `pannes.md`, `<MagicMock*`                                                                                      |
| fichiers publiés | **493**                                                                                                                                                                     |
| `docs/images/`   | **publié** (24 images, 13 Mo) — c'est un changement : les publications précédentes l'excluaient, or `README.md:14` et `README.fr.md:14` affichent `docs/images/preview.png` |
| total arbre      | 21 Mo                                                                                                                                                                       |

`git diff --stat master publication-github` ne rend donc que **deux lignes**
(`.gitignore` +10, `AGENTS.md` −3) : le contenu publié est, au fichier près,
celui de `master`.

**Ce que contient le dépôt distant.** Un seul commit, `6f69978` « Initial
commit », créé par GitHub à la création du dépôt (`LICENSE` seul, 21 lignes).
Le push est donc une mise à jour **forcée** — la branche publiée n'a aucun
parent commun avec lui. Vérifié en `--dry-run` :

```
 + 6f69978...d454048 publication-github -> main (forced update)
```

**Authentification.** Le jeton d'`AGENTS.md` (révoqué le 2026-12-02) est
remplacé par celui de `github-token/github-token`, **valide** :
`GET https://api.github.com/user` → `200`. Il n'est jamais mis sur une ligne de
commande : le helper de credential est éphémère et lit le fichier (§8.7).

Commande de publication (à exécuter depuis la racine du dépôt) :

```bash
git -c credential.helper='!f(){ echo username=Cernunnos235; echo "password=$(cat github-token/github-token)"; }; f' push --force-with-lease github publication-github:main
```

Sur une ligne, `credential.helper` éphémère : rien n'est écrit sur disque et le
jeton n'apparaît pas dans la ligne de commande (elle lit le fichier). La même
commande est recopiée dans `AGENTS.md` (section « Publication GitHub »), qui
n'est jamais publié.

Puis, pour ne pas republier le jeton par accident, `github-token/` et
`AGENTS.md` restent hors de `git ls-files` côté branche publiée, et `master`
continue de ne jamais être poussé tel quel.

**État de `master`.** Seul `4.md` bouge, dans un commit posé sur `171fd5d` :
l'arbre applicatif reste celui de `171fd5d` ; les six répertoires
`<MagicMock name='create' …>/`, `github-token/` et `pannes.md` restent non
suivis. **Aucune ligne de code applicatif n'a bougé dans cette passe**, donc
aucune suite de tests n'a été relancée : les derniers chiffres mesurés restent
**419 tests** `libs/brained_search` et **151/152** `libs/ktem` (§4.25).

Cette section est commitée sur `master` **après** `d454048` : le `4.md` publié
par ce commit est donc la révision précédente. Pour l'aligner, reconstruire la
branche publiée depuis `master` (même procédé : `read-tree master`,
`update-index --force-remove AGENTS.md`, bloc `.gitignore`, `commit-tree` sans
parent).

### Sauvegarde locale puis GitHub du 2026-12-04 (20ᵉ passe)

| Étape             | Résultat                                                                                                                                                                                                                    |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| sauvegarde locale | commit **`66d3601`** sur `master` — `mcp.md` §4.31 et sa ligne de renvoi dans `1.md` ; **aucun code applicatif touché**, suites non relancées (**436** `libs/brained_search`, **151/152** `libs/ktem`, chiffres de §4.29)   |
| branche publiée   | `publication-github` reconstruite en commit **racine `259d2da`** depuis `master` `66d3601` : arbre de `master` moins `AGENTS.md` et `6.md`, plus le bloc d'exclusions de `.gitignore` — **499 fichiers**, 19,7 Mio de blobs |
| push              | `--force-with-lease github publication-github:main` → `+ 1c3d293...259d2da (forced update)` ; `refs/heads/main` distant vérifié à `259d2da`                                                                                 |

`git diff --stat master publication-github` rend toujours **trois lignes**
(`.gitignore` +12, `6.md` −259, `AGENTS.md` −3) : le contenu publié reste, au
fichier près, celui de `master`.

Deux constats de cette passe :

- **Le push a pris ~45 min pour un pack de 12,9 Mio** (≈ 4-7 Kio/s, mesuré aussi hors de git :
  `curl` sur `api.github.com` plafonne à 8 Kio/s). Un push coupé par un délai
  d'attente n'est pas perdu mais n'aboutit pas : `git ls-remote github refs/heads/main` reste l'ancien SHA tant que le `receive-pack` n'est pas
  terminé. Relancer le push dans un processus de fond est donc la bonne façon de
  faire ici, pas un appel borné à 2 minutes.
- **`4.md` existe dans l'arbre de travail mais n'est suivi par personne** : c'est
  la copie de l'archive `1+.md` restée après le découpage en cinq fichiers
  (`abc6e61`), dont elle ne diffère que par 52 lignes d'en-tête (journal des
  passes). Elle n'est ni commitée ni publiée ; `1+.md` reste l'archive de
  référence.

Ce paragraphe est commité sur `master` **après** `259d2da` : la révision publiée
ne le contient pas, exactement comme le §4.26 ci-dessus. Pour l'aligner,
reconstruire la branche publiée depuis `master` par le même procédé.

### Sauvegarde locale puis GitHub du 2026-12-05 (21ᵉ passe)

| Étape             | Résultat                                                                                                                                                                                                                                                                                                                                             |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| sauvegarde locale | commit **`1838a2e`** sur `master` — 24ᵉ passe : `fast_search` à 3 groupes (`max_keyword_sets` 2 → 3) et descriptions des trois outils de recherche réécrites, plus les tests et la doc qui vont avec ; suites relancées : **471** `libs/brained_search`, **180/181** `libs/ktem` (échec antérieur `test_optimizer_prompt_comes_from_the_repository`) |
| branche publiée   | `publication-github` reconstruite en commit **racine `c855ba6`** depuis `master` `1838a2e` : arbre de `master` moins `AGENTS.md`, `4.md`, `6.md` et `pannes.md`, plus le bloc d'exclusions de `.gitignore` — **511 fichiers**, 13,0 Mio de pack                                                                                                      |
| push              | `--force-with-lease=refs/heads/main:259d2da… github publication-github:main` → `+ 259d2da...c855ba6 (forced update)` ; `refs/heads/main` distant vérifié à `c855ba6`                                                                                                                                                                                 |

`git diff --stat master publication-github` rend **cinq lignes** (`.gitignore`
+12, `4.md` −3222, `6.md` −259, `AGENTS.md` −3, `pannes.md` −1) : le contenu
publié reste, au fichier près, celui de `master`.

Trois constats de cette passe :

- **`4.md` est désormais suivi par `master`** (contrairement à ce qui est écrit
  plus haut) : c'est la copie de travail de l'archive `1+.md`, enrichie du
  journal des passes. Il reste **hors de la branche publiée**, comme `AGENTS.md`,
  `6.md` et `pannes.md` : le retrait est explicite (`update-index --force-remove`), pas une conséquence du `.gitignore`.
- **Le push est passé en 67 Kio/s** (4 min 30 pour 13,0 Mio), contre 4-7 Kio/s
  la veille : la lenteur du 2026-12-04 n'était pas une constante du réseau. Le
  push est tout de même lancé en tâche de fond (`setsid nohup … > /tmp/push_github.log`) puis surveillé par `git ls-remote`, seul juge de
  l'arrivée du `receive-pack`.
- **Le jeton n'est jamais sur la ligne de commande** : le helper éphémère lit
  `github-token/github-token` (§8.7), et l'arbre publié a été vérifié sans
  `AGENTS.md`, `github-token/`, `pannes.md`, `dsh-bundles/`, `4.md` ni `6.md`.

Ce paragraphe est commité sur `master` **après** `c855ba6` : la révision publiée
ne le contient pas. Pour l'aligner, reconstruire la branche publiée depuis
`master` par le même procédé.

### Sauvegarde locale puis GitHub du 2026-12-05 (26ᵉ passe — APIs OpenAlex et Semantic Scholar)

| Étape             | Résultat                                                                                                                                                                                                                                                                                                                                                                                |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| sauvegarde locale | commits **`d104ff4`** sur `master` (les deux APIs scientifiques, leurs tests, `tests/conftest.py`, `.env.example`, `routage-langues.md`, 4.md §4.35–4.36) puis **`652858b`** (descriptions MCP et aide de l'onglet) ; suites relancées avant chaque commit : **523** `libs/brained_search`, **180/181** `libs/ktem` (échec antérieur `test_optimizer_prompt_comes_from_the_repository`) |
| branche publiée   | `publication-github` reconstruite **deux fois** en commit **racine** depuis `master` : `ac2976f` après `d104ff4`, puis **`33f2b42`** après `652858b` — arbre de `master` moins `AGENTS.md`, `4.md`, `6.md` et `pannes.md`, plus le bloc d'exclusions de `.gitignore` (blob **réutilisé** de la branche précédente, jamais réécrit) — **516 fichiers**                                   |
| push              | `--force-with-lease=refs/heads/main:<ancien> github publication-github:main`, deux fois : `+ c855ba6...ac2976f` puis `+ ac2976f...33f2b42` (forced update) ; `refs/heads/main` distant vérifié à **`33f2b42`**                                                                                                                                                                          |

`git diff --stat master publication-github` rend **cinq lignes** (`.gitignore`
+12, `4.md` −3478, `6.md` −259, `AGENTS.md` −3, `pannes.md` −1) : le contenu
publié reste, au fichier près, celui de `master`.

Trois constats de cette passe :

- **Un second commit a été nécessaire** : une autre session Vibe travaillait dans
  le même arbre de travail et a modifié `mcp_server.py`, l'aide de l'onglet,
  `.env.example` et `test_semanticscholar.py` **après** `d104ff4`. Ces
  modifications ont été commitées (`652858b`), puis la branche publiée et le push
  refaits ; le bloc Semantic Scholar de `.env.example`, écrit deux fois
  (une par session), a été dédoublonné — une seule version conservée.
- **Le push repart en entier à chaque reconstruction** : la branche publiée est
  un commit **racine**, donc un nouveau commit racine rend tous les objets
  inconnus du dépôt distant — **13,3 Mio**, 21–63 Kio/s, 5 à 6 min par push,
  mesurés deux fois ce jour.
- **Le jeton n'est jamais sur la ligne de commande** : le helper éphémère lit
  `github-token/github-token` (§8.7) ; l'arbre publié a été vérifié sans
  `AGENTS.md`, `github-token/`, `pannes.md`, `4.md` ni `6.md`, et un `git grep`
  des motifs `ghp_` / `github_pat_` ne rend rien.

Ce paragraphe est commité sur `master` **après** `33f2b42` : la révision publiée
ne le contient pas. Pour l'aligner, reconstruire la branche publiée depuis
`master` par le même procédé.

### Sauvegarde locale puis GitHub du 2026-12-06 (37ᵉ passe — passes 32 à 34)

| Étape             | Résultat                                                                                                                                                                                                                                                                                                                                                              |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| sauvegarde locale | commit **`52f6d21`** sur `master` — 48 fichiers : affirmations vérifiées phrase par phrase (32ᵉ), socle `providers/api_base.py` et onze fournisseurs avec leurs tests (33ᵉ), outil MCP `scrape_urls` (34ᵉ) ; suites relancées : **661** `libs/brained_search` (24,8 s), **181/182** `libs/ktem` (l'échec antérieur `test_optimizer_prompt_comes_from_the_repository`) |
| branche publiée   | `publication-github` = **`781bfa6`** : arbre de `master` `52f6d21` moins `AGENTS.md`, `4.md`, `6.md` et `pannes.md`, plus le bloc d'exclusions de `.gitignore` (blob `abe6efc` réutilisé) — **533 fichiers**                                                                                                                                                          |
| push              | `--force-with-lease=refs/heads/main:33f2b42… github publication-github:main` → `33f2b42..781bfa6` ; `refs/heads/main` distant vérifié à **`781bfa6`**                                                                                                                                                                                                                 |

`git diff --stat master publication-github` rend **cinq lignes** (`.gitignore`
+12, `4.md` −4213, `6.md` −259, `AGENTS.md` −3, `pannes.md` −1) : le contenu
publié reste, au fichier près, celui de `master`.

Trois constats de cette passe :

- **Le commit publié n'est plus un commit racine** (écart assumé avec §4.26
  ci-dessus). Un commit racine fait ré-envoyer tout l'arbre : **13 Mio**,
  mesurés à **27 Kio/s** (`Écriture des objets: 8% (49/610), 1.91 Mio | 27.00 Kio/s`), soit ~8 min, alors qu'une commande lancée par l'agent est
  coupée à 295 s — deux tentatives se sont terminées en `send-pack: unexpected disconnect while reading sideband packet`, une troisième n'a pas été
  approuvée. Le commit publié garde donc pour **parent** le commit publié
  précédent (`33f2b42`) : seuls **53 blobs**, **1,3 Mio**, manquaient au dépôt
  distant, et le push est passé en quelques secondes. L'arbre publié est celui
  qu'aurait donné un commit racine, et l'historique local (qui porte le jeton
  révoqué depuis `ee115d7`) n'est toujours pas publié. Pour revenir à un commit
  racine, le procédé de §4.26 marche toujours — il faut simplement disposer de
  ~8 min de réseau.
- **Un test de la 33ᵉ passe ne s'exécutait pas** :
  `test_the_bot_wall_is_named_instead_of_a_json_error` était un `async def`
  dans une classe `unittest.TestCase`, donc compté « passé » sans être attendu
  (`RuntimeWarning: coroutine … was never awaited`). Déplacé dans
  `DblpBotWallTests(IsolatedAsyncioTestCase)`, il passe réellement.
- **Une autre session travaille dans le même arbre** : les passes 35 (`RRF`) et
  36 (`SearXNGProvider`) sont apparues **après** `52f6d21` ; elles ne sont ni
  commitées ni publiées par cette passe. Le bloc de `4.md` ajouté ici a donc été
  indexé seul (`hash-object` + `update-index --cacheinfo`), pour ne pas commiter
  leur documentation sans leur code.

Ce paragraphe est commité sur `master` **après** `781bfa6` : la révision publiée
ne le contient pas.

### Sauvegarde locale puis GitHub du 2026-12-06 (39ᵉ passe — passes 35, 36 et 38)

| Étape             | Résultat                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| sauvegarde locale | commit **`4b6ed50`** sur `master` — 49 fichiers : départage déterministe du RRF (35ᵉ), `SearXNGProvider` unique par orchestrateur (36ᵉ), plugins de pipeline (38ᵉ : `search_plugins/`, `plugin_runtime.py`, `plugin_tools.py`, `fetch_service.py`, `ktem/utils/{plugins,plugin_results}.py`, `plugins-api.md`, `examples/brained_plugins/demo_echo/`) et `.gitignore` (+3, `github-token/`) ; suites relancées : **976** `libs/brained_search` (32,5 s), **291/292** `libs/ktem` (l'échec antérieur `test_optimizer_prompt_comes_from_the_repository`) |
| branche publiée   | `publication-github` = **`120faea`** (parent `781bfa6`) : arbre de `master` `4b6ed50` moins `AGENTS.md`, `4.md`, `6.md` et `pannes.md`, plus le bloc d'exclusions de `.gitignore` (blob `abe6efc` réutilisé) — **560 fichiers**                                                                                                                                                                                                                                                                                                                        |
| push              | `--force-with-lease=refs/heads/main:781bfa6… github publication-github:main` → `781bfa6..120faea` en quelques secondes ; `refs/heads/main` distant vérifié à **`120faea`**                                                                                                                                                                                                                                                                                                                                                                             |

`git diff --stat master publication-github` rend **cinq lignes** (`.gitignore`
+10/−1, `4.md` −4601, `6.md` −259, `AGENTS.md` −3, `pannes.md` −1) : le contenu
publié reste, au fichier près, celui de `master`.

Deux constats de cette passe :

- **L'arbre publié se construit désormais dans un worktree temporaire** :
  `git worktree add --detach /tmp/pubtree master`, retrait des fichiers privés
  **dans cette copie**, `.gitignore` remplacé par le blob publié, `git write-tree`, puis `git worktree remove`. L'index réel n'est plus modifié par
  des `update-index --force-remove` : une erreur de manipulation ne peut plus
  toucher l'arbre de travail.
- **L'échec ktem n'est plus une omission de `git add`** :
  `optimization-agent-system-prompt.md` **n'existe plus** dans l'arbre (absent
  de `git ls-files` _et_ du disque), donc `optimizer_system_prompt()` sert le
  repli interne, qui ne contient pas « MCP tools ». Le prompt est à retrouver ;
  le test reste le seul rouge de `libs/ktem`.

Ce paragraphe est commité sur `master` **après** `120faea` : la branche publiée
est reconstruite depuis ce commit (même procédé) pour l'inclure.

### Sauvegarde locale puis GitHub du 2026-12-15 (40ᵉ passe — présélection par numéros)

| Étape             | Résultat                                                                                                                                                                                                                                                                                                                                                                      |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| sauvegarde locale | commit **`e7a0fd3`** sur `feat/providers-ui` — 35 fichiers : présélection `sel_LLM` par **numéros** (plus de JSON), réglages de génération portés par le preset (`reasoning` dont `disabled`, `temperature` de la seule présélection), chaîne sel_LLM réordonnée, délais 27/87/159 s, `DEFAULT_MCP_DEADLINE_S` 25 → 27 s ; suites relancées : **1 289** `libs/brained_search`, **491** `libs/ktem` |
| archive locale    | `~/brained-search-sauv-20261215.zip` — arbre de travail entier, `.git/` et `.venv/` exclus, comme les sauvegardes précédentes                                                                                                                                                                                                                                                  |
| publication       | branche **`feat/providers-ui`** poussée sur `origin` (dépôt `Cernunnos235/brained-search`), sans force et sans reconstruction d'une branche de publication : les jetons restent hors dépôt par `.gitignore` (`AGENTS.md`, `github-token/`) ; `git ls-remote origin refs/heads/feat/providers-ui` sert de preuve d'arrivée                                                                 |

Quatre constats de cette passe :

- **Quatre tests étaient rouges avant la sauvegarde**, tous dans
  `libs/brained_search` : deux assertions de `test_langsearch.py` comparaient
  encore l'URL **complète** dans le prompt de présélection, qui rend désormais le
  vivier sans schéma (`alpha.example/a`) ; deux bornes de description MCP
  (`test_mcp_server.py`, `test_selection_quota.py`) étaient restées à 3 350
  caractères alors que les sources ajoutées (AnySearch, GitHub code, HAL, DBLP,
  HN Algolia, finance) portent la description à 3 628-3 631. Les assertions sont
  alignées sur le format réel et la borne relevée à **3 700** — la garde reste un
  garde-fou de `tools/list`, pas une cible.
- **Le texte des descriptions MCP annonçait encore « 25 s »** alors que
  `DEFAULT_MCP_DEADLINE_S` vaut **27 s** depuis cette passe : les deux docstrings
  (`brained_search`, `deep_brained_search`) sont corrigées.
- **`4.md`, `1+.md`, `1245.md` et `agent-optimisation.md` sortent de l'arbre**
  (déplacés par l'utilisateur dans `Nouveau dossier/` et `Création des agents
  d'optimisation et de plugin/`, non suivis) : le commit enregistre la
  suppression, le contenu reste dans l'historique, et `1.md` reprend le rôle de
  document d'état (nouveau §4.32). Les dossiers de destination ne sont pas
  publiés.
- **Le jeton n'est jamais sur la ligne de commande** : le helper éphémère lit
  `github-token/github-token` (§8.7).

### Sauvegarde locale du 2026-12-16 (41ᵉ passe — sauvegarde seule, aucun push)

| Étape          | Résultat                                                                                                                                                                                                                                                                                            |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| état de départ | arbre **propre** sur `feat/providers-ui` (= `0906b08`, à jour avec `origin`) : **rien à commiter**, seul `Nouveau dossier/` reste non suivi (choix du §40) ; deux branches locales en avance, `feat/saves-named-store` (+1, `742f8ac`) et `patch/plugins-bridge-allowlist` (+2, `e5000e9`) |
| archive locale | `~/brained-search-sauv-20261216.zip` — 33 Mo, 4 278 fichiers, arbre de travail entier moins `.git/`, `.venv/`, `__pycache__/` et `ktem_app_data/huggingface/` (cache de modèles de 759 Mo, retéléchargeable) ; `unzip -t` sans erreur                                                       |
| colis git      | `~/brained-search-20261216.bundle` — `git bundle create --all` (15 Mo), vérifié par `git bundle verify` (« historique complet ») : les commits non poussés des deux branches sont donc sauvegardés hors de `.git/`                                                                                  |
| publication    | **aucun push** (demandé) : les deux branches en avance restent locales, `feat/providers-ui` n'avait rien à envoyer                                                                                                                                                                                 |

Deux points à retenir : le cache `ktem_app_data/huggingface/` (759 Mo) n'entre plus dans l'archive — sinon elle passe de 33 Mo à 997 Mo pour des poids reproductibles ; et `1.md`/`4.md` n'ont pas bougé, faute de modification de code dans cette passe (le document d'état reste `1.md`, `4.md` vivant hors arbre dans `Nouveau dossier/`).

### Sauvegarde et mise en ligne du 2026-12-18 (42ᵉ passe)

| Étape             | Résultat                                                                                                                                                                                                                                                                                                                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| état de départ    | `feat/providers-ui` = `5f6bba9`, à jour avec `origin` ; quatre fichiers modifiés (le serveur MCP et trois tests), `Nouveau dossier/` toujours non suivi (choix du §40)                                                                                                                                                                                                                  |
| sauvegarde locale | commit **`399c2cc`** — `fast_search` n'expose plus que l'intention de recherche (17 → 6 paramètres) et la réponse MCP perd `trace`, `request`, `quote` et l'`answer` d'une recherche brute (**−28 %** sur 26 extraits) ; aucun autre fichier de code touché                                                                                                                          |
| tests             | relancés **avant** la sauvegarde : **1 334** `libs/brained_search` (1 échec antérieur à HEAD, `test_pipeline::ClaimVerificationTests::test_only_real_supporting_evidence_is_kept`, vérifié par `git stash`) et **540** `libs/ktem/ktem_tests`                                                                                                                                          |
| publication       | `git push origin feat/providers-ui` → `+ 5f6bba9...399c2cc` ; `refs/heads/feat/providers-ui` distant vérifié à `399c2cc`. Authentification par helper éphémère lisant `github-token/github-token` — le jeton ne passe pas sur la ligne de commande (§8.7)                                                                                                                                |
| hors dépôt        | `4.md` mis à jour (en-tête daté + §4.59, mesures comprises) dans `Nouveau dossier/` : toujours non suivi, et donc **non sauvegardé par le commit** — c'est le seul travail de cette passe qui vit uniquement sur le disque local                                                                                                                                                        |

Cette section est commitée **après** `399c2cc`, sur la même branche : la révision
publiée du fichier ne la contient pas encore, exactement comme les sections
précédentes.

### Sauvegarde et mise en ligne du 2026-12-20 (43ᵉ passe)

| Étape             | Résultat                                                                                                                                                                                                                                                                                                                       |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| état de départ    | `feat/providers-ui` = `546c8cb`, à jour avec `origin` ; **12 fichiers modifiés et 3 tests non suivis** (fraîcheur `time_range`, travail d'une session parallèle du jour), `Nouveau dossier/` et `search possibility.md` non suivis (choix du §40)                                                                            |
| tests             | relancés **avant** la sauvegarde : **1 368 passés** `libs/brained_search` (67 s ; 1 échec **antérieur à HEAD**, `test_pipeline::ClaimVerificationTests::test_only_real_supporting_evidence_is_kept`, vérifié par `git stash` — il échoue aussi sur l'arbre propre) et **540 passés** `libs/ktem` (40 s)                       |
| sauvegarde locale | commit **`a0e9096`** — 15 fichiers, **+1 528/−44** : la période demandée (`time_range`) devient effective — hits datés d'avant la fenêtre écartés avant la fusion RRF (`Trace.date_filter`), facteurs de fraîcheur au classement et à la présélection, période transmise à SearXNG, mémoire et court-circuit de scraping filtrés par fraîcheur, cache de page clé par TTL ; trois jeux de tests `test_time_range_{engines,pipeline,ranking}` |
| publication       | `git push origin feat/providers-ui` → `546c8cb..a0e9096` ; `refs/heads/feat/providers-ui` distant vérifié à **`a0e9096`** par `git ls-remote` (sans credential helper : le dépôt est public, le jeton ne sert qu'au push)                                                                      |
| hors dépôt        | `4.md` mis à jour dans `Nouveau dossier/` (deux entrées datées du 2026-12-20 + §4.60 : essai du MCP par un agent, mesures face au timeout 30 s des chatbox) : toujours non suivi, donc **non sauvegardé par le commit** — comme `search possibility.md`, note de travail d'un autre outil           |

Trois constats de cette passe :

- **Le travail committé n'est pas celui de la session qui sauvegarde** : la
  fraîcheur `time_range` est l'œuvre d'une session parallèle du même jour,
  laissée dans l'arbre (12 fichiers + 3 tests). Elle a été relancée en tests,
  puis commitée telle quelle — le §4.60 de `4.md` (essai MCP, mémoire et
  fraîcheur mesurées) en avait fait la recommandation n°5, la voilà appliquée.
- **`ls-remote` passe sans jeton** : le dépôt est public, la lecture des refs
  n'a pas besoin d'authentification — le helper éphémère ne sert qu'au push.
- **Le jeton n'est jamais sur la ligne de commande** (§8.7) : le helper
  éphémère lit `github-token/github-token` ; `AGENTS.md`, `github-token/` et
  `Nouveau dossier/` restent hors de `git ls-files`.

Cette section est commitée **après** `a0e9096`, sur la même branche : le push de
cette révision suit immédiatement.

### Sauvegarde et mise en ligne du 2026-12-22 (44ᵉ passe)

| Étape             | Résultat                                                                                                                                                                                                                                                                                                             |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| état de départ    | `feat/providers-ui` = `1cc8310`, **arbre propre** : quatre commits locaux en attente, `origin` encore à `dd24dee` ; seuls `Nouveau dossier/{1.md,1+.md,1245.md,8.md}` et `search possibility.md` non suivis                                                                                                                     |
| tests             | relancés **avant** la sauvegarde : **1 523 passés / 1 échec antérieur à HEAD** `libs/brained_search` (76,5 s — `test_pipeline::ClaimVerificationTests::test_only_real_supporting_evidence_is_kept`, `IndexError`, l'arbre étant propre au moment du lancement) et **569 passés** `libs/ktem` (69,7 s)                      |
| publication       | `git push origin feat/providers-ui` → **`dd24dee..1cc8310`**, puis le commit de documentation de cette passe ; `refs/heads/feat/providers-ui` distant vérifié par `git ls-remote` (dépôt public : la lecture des refs se passe de jeton, le helper éphémère ne sert qu'au push, §8.7)                                       |
| contenu poussé    | quatre commits, **aucune ligne écrite par cette passe** : `b83f840` (familles d'index, autorité par pays, PDF local, pertinence et GUI des fournisseurs — 20ᵉ), `9959791` (robustesse du scraping, mémoire, fraîcheur, autorité et payload — `fast_search`), `d4016bb` (`news` : la date de page ne tranche que sans date moteur, arrêt anticipé au seuil de base) et `1cc8310` (thème « instrument », barre supérieure Travail/Système) |
| hors dépôt        | `4.md` (en-tête daté, `Nouveau dossier/4.md`) suit dans le même commit ; `Nouveau dossier/` n'est plus exclu depuis que `4.md` y est suivi                                                                                                                        |

Trois constats de cette passe :

- **Rien à commiter, quatre commits à publier** : la sauvegarde demandée était une
  mise en ligne, pas une écriture. La seule écriture est la documentation de la
  passe elle-même (`publication.md` + l'en-tête de `4.md`), commitée puis poussée
  à la suite des quatre autres.
- **Les deux suites sont vertes à l'exception du rouge connu** : le même
  `test_only_real_supporting_evidence_is_kept` échoue depuis la 42ᵉ passe sur un
  arbre propre ; il n'est pas imputable aux commits poussés ici.
- **Le jeton n'est jamais sur la ligne de commande** (§8.7) : le helper éphémère
  lit `github-token/github-token` ; `AGENTS.md` et `github-token/` restent hors
  de `git ls-files`.

Cette section est commitée **après** `1cc8310`, sur la même branche : le push de
cette révision suit immédiatement.

---

## 8.7 Où stocker les jetons (jamais dans le dépôt)

État constaté : le jeton GitHub est écrit en clair dans `AGENTS.md`, qui **est
suivi par Git** (`git ls-files`), donc présent dans l'historique local depuis
`ee115d7`. `.gitignore` ne protège que `.env` : il ne protège **pas** un fichier
déjà suivi. Depuis la reconstruction du 2026-12-04 (§4.26), la branche
`publication-github` n'embarque plus `AGENTS.md` du tout (ni jeton, ni
instructions locales) : son arbre est celui de `master` moins `AGENTS.md`, plus
les exclusions ajoutées à `.gitignore`, donc un push de cette branche ne publie
pas le jeton — un push de `master` le publierait. Dans l'arbre de travail, la
ligne de jeton n'est plus dans `AGENTS.md` : elle ne subsiste que dans les
commits antérieurs (dont `171fd5d`).

Emplacements corrects, tous **hors** de l'arbre de travail :

| Mécanisme                                                  | Où le jeton atterrit            | Remarque                                           |
| ---------------------------------------------------------- | ------------------------------- | -------------------------------------------------- |
| `gh auth login`                                            | `~/.config/gh/hosts.yml` (0600) | le plus simple, gère aussi `git push`              |
| `git config --global credential.helper store`              | `~/.git-credentials` (0600)     | écrit en clair, mais hors dépôt et hors historique |
| `git credential-cache`                                     | mémoire / socket temporaire     | rien sur disque, expiration                        |
| `~/.netrc` (`machine github.com login … password …`, 0600) | hors dépôt                      | lisible par `curl`, pas par `git` sans helper      |
| variable d'environnement au moment du push                 | nulle part                      | `GITHUB_TOKEN` + `credential.helper` éphémère      |

À l'inverse, ne jamais écrire un jeton dans : un fichier suivi (`AGENTS.md`,
`README`, `PUBLIER-SUR-GITLAB.md` — supprimé pour cette raison), une ligne de
commande shell (elle finit dans l'historique du shell et dans les transcriptions
d'agent), ni dans `dsh-bundles/brained-search-mcp/cordis.patch.yml` s'il était un
jour ajouté au dépôt (il contient le bearer MCP en clair et n'est aujourd'hui
**pas** suivi : `git ls-files dsh-bundles` est vide).

Pour publier malgré cela, deux voies : retirer le jeton d'`AGENTS.md` **et**
réécrire l'historique (`ee115d7` en contient une copie), ou publier depuis une
branche construite sans ce fichier, comme `publication-github`. Dans les deux cas,
un jeton qui a circulé doit être **révoqué puis régénéré** sur GitHub
(Settings → Developer settings → Personal access tokens).

Constat du 2026-12-02 : le jeton d'`AGENTS.md` est **révoqué** — un push avec
lui rend `remote: Invalid username or token. Password authentication is not supported for Git operations`. La publication GitHub est restée bloquée tant
qu'aucun identifiant valide n'était installé.

Constat du 2026-12-04 (dépôt recréé, §4.26) : le jeton de
`github-token/github-token` **fonctionne** (`GET /repos/…` et `GET /user` →
`200`) et le dépôt distant ne contient qu'un « Initial commit ». La branche
locale `publication-github` est un **commit racine** (`d454048`, 493 fichiers),
donc l'historique local — qui porte encore le jeton révoqué depuis `ee115d7` —
n'est plus un obstacle : il n'est simplement pas publié. Attention : ce dépôt
est **public**, donc le jeton d'`AGENTS.md` doit rester hors de `master` s'il
est un jour poussé, et tout jeton qui a circulé doit être révoqué puis
régénéré sur GitHub (Settings → Developer settings → Personal access tokens).

---
