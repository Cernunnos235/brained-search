# mcp.md — la surface MCP de Brained Search en détail

Complément de [`1.md`](1.md) §4.7 : à lire quand on touche aux outils, à
l'authentification, aux transports, ou aux agents du chat qui consomment cette
surface. Les numéros de section sont ceux de `1.md` — `§4.20` désigne ici comme
là-bas le test réel du serveur MCP.

| §     | Sujet                                                       |
| ----- | ----------------------------------------------------------- |
| §4.7  | les deux serveurs, les huit outils, les trois consommateurs |
| §4.8  | essai réel des outils (7 recherches `general`, mesures)     |
| §4.14 | hints de lecture des outils MCP                             |
| §4.20 | test réel du serveur MCP en HTTP                            |
| §4.21 | le MCP répondait mais ne rendait rien                       |
| §4.28 | test du MCP publié sur le tailnet                           |
| §4.31 | essai de l'appli par le MCP, code §4.29 en production       |

Retour : [`1.md`](1.md) · [`fournisseurs-web.md`](fournisseurs-web.md) ·
[`diagnostics.md`](diagnostics.md) · [`publication.md`](publication.md)

---


### Budget de temps : réglage d'instance, jamais un paramètre d'appel

`deadline_s` a été **retiré des schémas d'outils**. Un agent qui demandait 45 s
alors que son transport coupait à 30 s ne recevait rien du tout (trois appels
sur quatre en « Not connected »). Le budget vient de l'instance :
`BRAINED_MCP_DEADLINE_S` (25 s par défaut, marge de 5 s sous la coupure usuelle)
et `BRAINED_MCP_SYNTHESIS_DEADLINE_S` pour `brained_search`, qui rédige une
synthèse. Passé `budget + 3 s`, l'outil rend une réponse **partielle** —
`error_code: "deadline_exceeded"`, `partial: true`, passages déjà lus,
`partial_errors` nommant la garde — au lieu de laisser le client couper sur un
transport muet.

## 4.7 MCP

Deux serveurs, un même `create_server()` :

- **standalone** : `python -m brained_search.mcp_server`, LLM OpenAI-compatible
  construits depuis l'environnement (`mcp_server.py:1278-1345`) ;
- **hébergé** : `ktem/mcp/server.py:218-245` démarre un thread démon si
  `BRAINED_MCP_TOKEN` est défini, avec `uvicorn.Server` piloté à la main (pour
  pouvoir redémarrer à chaud), OAuth maison (`_OAuthASGI`, `:958-1183`), et
  publication Tailscale optionnelle.

Huit outils (`ALL_TOOLS`, `mcp_server.py`) : `brained_search`,
`deep_brained_search`, `fast_search`, `rag_search`, `list_collections`,
`searxng_settings`, `get_source`, `scrape_urls` (lecture des URL données par
l'appelant : scraper local puis un essai Jina Reader, sans recherche ni
synthèse — voir `1.md` §4.7 et `4.md` §4.40). L'enregistrement est
conditionnel (`_maybe_tool`, `:431-440`) selon `BRAINED_MCP_TOOLS` ou la sélection
faite dans la GUI. Les moteurs de l'instance ont leur place dans
`searxng_settings` (outil `searxng_engines` supprimé : même source `/config` que
les catégories, pour un outil de moins à découvrir). Les descriptions d'outils
sont très soignées (contrat de
brief unique, catégories applicatives ≠ catégories SearXNG, interdiction des
sources vidéo) : c'est de la qualité rare pour un serveur MCP. `get_source` est
**strict** sur l'identifiant de recherche : avec un `search_id`, un identifiant
inconnu renvoie `{"error": "unknown search_id: …"}` (et un `id` absent de cette
recherche ne remonte pas depuis une autre), sans `search_id` les passages de la
dernière recherche sont servis.

Depuis le correctif de §4.14, les trois outils de lecture déclarent leurs hints
MCP (`readOnlyHint`, `destructiveHint: false`, `idempotentHint`,
`openWorldHint: false`) : sans cela, la spec impose `destructiveHint: true` et les
clients classent `get_source` en « écriture/suppression ».

**Trois consommateurs de cette surface** : l'endpoint HTTP (clients externes,
stdio/streamable-http, bearer ou OAuth), le client `kotaemon.agents.tools.mcp`
(`MCPTool`, transports stdio/SSE, utilisé par les pipelines ReAct/ReWOO via
`ktem.mcp.manager`), et les agents du Chat via `brained_search.mcp_local`
(en processus, sans transport). Les deux premiers passent par le réseau et
redécouvrent la surface à chaque connexion ; le troisième la lit dans l'objet
`FastMCP`, ce qui garantit la même liste sans ouvrir de socket.

---

## 4.8 Ce que donne un essai réel des outils MCP (catégorie `general`)

Session du 2026-12-01, outils MCP hébergés servis à un agent ; **7 recherches**
entièrement en catégorie `general` (la catégorie `it` n'a pas encore de moteurs
configurés — c'est un réglage côté `CATEGORY_IT_ENGINES`, pas un défaut de
l'outil). Des essais antérieurs en `arxiv` et `fast` n'ont servi qu'à isoler des
défauts (signalés plus bas), pas à juger la qualité.
Les volumes de sortie sont tirés des en-têtes `(Omitted N bytes)` du protocole
MCP, pas d'un comptage ligne à ligne.

| Recherche (informatique)                      | Profil   | Durée  | Pages OK / tentées | Résultat                                                              |
| --------------------------------------------- | -------- | ------ | ------------------ | --------------------------------------------------------------------- |
| benchmark de génération de code par LLM       | balanced | 29,2 s | 8 / 11             | passages très pertinents (CodeJudgeBench, EffiBench-X, HumanEvalComm) |
| runtime conteneur Docker/containerd/CRI-O     | balanced | 25,7 s | 2 / 11             | **1 seule source utile** (2 domaines), contenu excellent              |
| Python 3.10 fin de support, `include_domains` | balanced | 21,4 s | **0 / 5**          | **0 passage**                                                         |
| WebAssembly/WASI hors navigateur              | balanced | 21,9 s | 6 / 8              | très pertinent, mais sources faibles (cf. point 5)                    |
| Rust vs C++ (sécurité mémoire)                | balanced | 37,5 s | 4 / 9              | passage le mieux noté tiré d'une page non pertinente                  |
| PostgreSQL vs SQL distribué                   | deep     | 78,4 s | 11 / 19            | ~49 Ko de passages JSON, densité d'informations très élevée           |

Ce qui marche bien, mesuré :

- **La pertinence du contenu est le point fort.** Sur _WebAssembly_ comme sur
  _PostgreSQL distribué_, les passages contiennent des chiffres exploitables
  (latence de consensus, taux d'adoption, coûts de migration, critères objectifs
  de décision) — c'est au niveau d'un bon outil de recherche approfondie.
- **La dégradation gracieuse fonctionne réellement** : chaque échec (jusqu'à 8
  pages par recherche, synthèse sum_LLM en 404) est dans `partial_errors` et
  `pages_failed` avec sa raison ; l'appel ne lève jamais d'exception.
  `get_source(search_id, id)` rend le passage complet exact.
- **`deep` fait bien son second tour** : `web_second_pass` 41,2 s, 3 requêtes
  reformulées ajoutées à `trace.queries`, et les erreurs `synthesis` apparaissent
  **deux fois** — une par passe — ce qui confirme que la deuxième passe a bien
  reconstruit puis resynthétisé son corpus sans dépendre d'une synthèse réussie.
  En revanche, la première passe n'avait laissé qu'**une** entrée `missing` : le
  `deep` a payé 41,2 s (53 % de sa durée) sans objectif réel (cf. §8.4).
- **Le contrat est clair et les erreurs de validation sont explicites** (message
  Pydantic citant les 5 valeurs acceptées).

Défauts constatés, classés par gravité (état après la 2ᵉ passe de correction) :

1. ~~**Pas de synthèse du tout : sum_LLM par défaut mort + aucun repli côté MCP.**~~
   **Corrigé.** Trois causes distinctes, mesurées :
   - `or-baidu/…` partait en HTTP avec l'étiquette fournisseur → **400 « is not a
     valid model ID »** (le nom réel `baidu/…` répond 200) ;
   - le défaut `particle-ai/particle-1:free` est passé payant → **404** ;
   - la cascade ne se déclenchait jamais : le pool résolvait le modèle, donc
     `_llm_callable` n'ajoutait pas la chaîne OpenRouter.
     Après correction, le défaut est `baidu/ernie-5.5-flash-preview:free` et la
     chaîne replie toujours. **Vérifié en processus** (mêmes services réels) sur
     « Python 3.10 EOL » en `general` : **1754 caractères de synthèse, 11
     affirmations, 2 contradictions, 0 erreur de synthèse**, et la réponse date
     correctement « à la date du jour (2026-12-01) ».
2. **Le repli de sélection ne discrimine pas.** Les 23 passages observés en
   première passe portaient `"used_fallback": true` (« repli règles ») : sel*LLM
   n'est pas utilisé pour présélectionner. *(Cause du repli identifiée en 11ᵉ
   passe : l'appel sel*LLM de sélection dépasse son budget de 15 s —
   `LLM2_TIMEOUT_S` —, chaque modèle mesurant 33–42 s sur le prompt réel ;
   le réglage n'a pas été changé, il est mesuré puis documenté en §4.20.)*
   Résultat : une vidéo YouTube (page de
   pied de page) sur 22 passages, et un **classement inversé** — le passage le
   mieux reranké (`rerank_score` 15,6) était une page générique
   « HackerDictionary », notée 2 sous la page à 0,9. En seconde passe, la
   sélection reste par règles, mais les URL retenues sont meilleures
   (`bytecodealliance.org`, touches WASI) : le défaut est donc **intermittent**
   selon les requêtes, pas systématique.
3. **« trop de redirections » est le motif d'échec n°1, et il est trompeur.**
   Sur les 7 recherches, **16 pages** échouent avec ce message, dont
   `devguide.python.org/versions` et `python.org/downloads/…`.
   `curl -L` suit `devguide.python.org/versions` en **1 redirection**. Trois
   causes se cachent derrière ce message :
   - `scrape.py:474` boucle `for _ in range(MAX_REDIRECTS)` sans compteur
     distinct : chaque réponse 3xx sans `Location`, ou vers une URL qui
     normalise à l'identique, consomme une des 5 itérations → on sort par le
     `ValueError("trop de redirections")` de fin de boucle (`scrape.py:506`),
     sans dire quelle étape a échoué ;
   - les mêmes URLs reviennent avec des paramètres de tracking dégradés par le
     moteur (`?session_ref=direct`, `?form=MG0AV3&form=MG0AV3`,
     `draft.blogger.com/comment/delete/…`) : `urllib.parse.urljoin` transforme
     certains cas en **redirection vers soi-même**, et la dédup normalise le
     texte, pas les paramètres d'URL ;
   - une page média non-HTML ou une redirection vers un autre schéma sort par le
     même `ValueError` générique, donc indistinguable dans `pages_failed`. Le
     message doit porter la chaîne des statuts rencontrés.
4. **`include_domains` peut rendre un résultat totalement vide.** Recherche 3 :
   5 URLs du domaine `devguide.python.org` (variantes de la même page), les 5
   en échec, **0 passage**. Rien ne replie sur les domaines autorisés suivants
   ni sur la recherche ouverte ; la réponse est un objet valide mais
   inutilisable, sans `partial_error` de récupération.
5. **Pas de pondération par autorité de source.** Google Search Central,
   MDN ou `engineering.atspotify.com` ne pèsent pas plus qu'un blog SEO.
   Recherche 4 : 5 pages sur 6 sont des blogs de 2026 qui recyclent les mêmes
   chiffres de la même enquête, et **aucune source primaire** (changelog WASI,
   Bytecode Alliance) — la corrélation entre pages est invisible pour le
   lecteur. Recherche 2 : `include_domains` absent, et 9 pages sur 11 en échec,
   il ne reste qu'une source.
6. **Synthèse non sourcée pour un corpus technique.** `claims` et
   `contradictions` restent vides sans sum_LLM : l'outil peut récupérer, mais ne
   peut **pas** vérifier. Or c'est exactement ce que demande cette famille de
   questions (chiffres contradictoires sur la latence de CockroachDB, dates de
   WASI). La vérification des citations (§4.2, point 5) est inatteignable.

7. **La vérification lexicale échoue sur une synthèse en français de sources
   anglaises** (mesuré en 2ᵉ passe) : `verify_citations=true` sur un corpus
   anglophone rend **0 affirmation vérifiée** (`verified` à `false` partout),
   parce que la réponse reformule en français des passages anglais. Le seuil de
   0,6 et le garde d'ordre `SequenceMatcher ≥ 0,5` (§4.2) ne peuvent pas passer
   d'une langue à l'autre : c'est un faux négatif massif, pas une absence de
   preuve. Soit exiger la langue des sources, soit activer `semantic_verify`
   (un appel LLM par affirmation), soit ne pas mélanger les deux. À noter : le
   champ `evidence` reste correct — ce sont les preuves qui sont justes, pas le
   verdict.

Deux observations mineures :

- `searxng_settings` liste **33 catégories SearXNG** alors que le paramètre
  `category` d'un `WebQuery` n'en accepte **que 5** (`categories.py:20`) ; la
  description de l'outil est correcte (« it is NOT a SearXNG category »), mais
  la découverte est piégeuse — c'est ce qui a produit l'erreur de validation
  `input_value='q&a'`. Depuis la suppression de `searxng_engines`, le même
  appel rend aussi `searxng_engines` (liste complète) et
  `searxng_engines_by_category` (moteurs par catégorie SearXNG) : la réponse est
  plus grosse, mais un outil de moins à découvrir et un schéma de moins dans
  chaque `tools/list`.
- La date du jour est bien fournie à sum_LLM (`llm1.py:128`, `today_iso()`) : la
  consigne anti-péremption est donc armée côté prompt ; c'est la liste
  `keyword_sets.0` que sel_LLM recopie (`query_variants`, ex. « 2025 ») qui laisse
  le biais temporel entrer.

---

## 4.14 Pourquoi les outils de lecture étaient classés « écriture/suppression »

Constat côté client MCP : `list_collections`, `searxng_settings` et `get_source`
apparaissaient en **écriture/suppression** et non en **lecture seule**, alors
qu'aucun des trois ne modifie quoi que ce soit.

La cause n'est pas dans l'app mais dans ce que le serveur **déclarait** : les sept
outils étaient enregistrés par `mcp.tool()` **sans `annotations`**, donc le
`tools/list` partait avec `"annotations": null`. Or la spec MCP fixe des défauts
dangereux pour ce cas (`mcp/types.py`, `ToolAnnotations`) :

| Hint              | Défaut si absent | Effet côté client                                 |
| ----------------- | ---------------- | ------------------------------------------------- |
| `readOnlyHint`    | `false`          | l'outil est réputé **modifier** son environnement |
| `destructiveHint` | `true`           | l'outil est réputé **destructif**                 |
| `idempotentHint`  | `false`          | répétition supposée coûteuse                      |
| `openWorldHint`   | `true`           | domaine d'interaction ouvert                      |

Un client qui affiche ces hints — ou qui s'en sert pour décider d'une
confirmation — n'avait donc aucun moyen de distinguer `get_source` d'un outil de
suppression : **l'information manquait**, elle n'était pas erronée.

Correctif (`mcp_server.create_server`) : `_maybe_tool()` accepte désormais des
annotations, et les trois outils qui ne font que lire un état déjà présent en
portent une seule fois (`read_only`, défini à côté de `FastMCP`) :

| Outil              | `readOnlyHint` | `destructiveHint` | `idempotentHint` | `openWorldHint` |
| ------------------ | -------------- | ----------------- | ---------------- | --------------- |
| `list_collections` | `true`         | `false`           | `true`           | `false`         |
| `searxng_settings` | `true`         | `false`           | `true`           | `false`         |
| `get_source`       | `true`         | `false`           | `true`           | `false`         |

Deux choix assumés :

- **`openWorldHint: false`** : ces trois outils lisent l'index local, la
  configuration de l'instance SearXNG et le registre de passages de
  l'orchestrateur — un domaine fermé, pas le Web ouvert.
- **Les outils de recherche restent sans annotation.** Ils ne modifient rien non
  plus, mais les marquer `readOnlyHint` reviendrait à demander aux clients de les
  **auto-approuver** : un `deep_brained_search` consomme 135 s de deadline, des
  appels sum_LLM/sel_LLM et des dizaines de requêtes sortantes. Ce n'est pas un
  renseignement sur l'outil, c'est une politique d'approbation, et elle revient à
  l'appelant.

Conséquence pratique : un client qui regroupait les sept outils de l'époque dans la même
catégorie « écriture/suppression » dispose maintenant de la distinction ; un
client qui demandait confirmation avant chaque `get_source` peut l'éviter.

Vérification exécutée : `libs/brained_search/tests/test_mcp_server.py` —
`test_read_only_tools_declare_read_only_annotations` (les trois outils portent
les trois hints de lecture) et `test_search_tools_do_not_claim_to_be_read_only`
(les outils de recherche ne se déclarent pas en lecture seule), dans une suite de
**302 tests** verts.

---

## 4.20 Test réel du serveur MCP (2026-12-02) : ce qui marche, ce qui a été corrigé

Test mené en **HTTP** sur l'endpoint local `http://127.0.0.1:8765/mcp` (celui
que le bundle DSH `dsh-bundles/brained-search-mcp` expose en HTTPS sous
`poste-brained.tail112782.ts.net`) : `initialize` (protocole 2025-06-18,
`serverInfo` `brained_search` 1.12.4), `notifications/initialized`,
`tools/list` et sept `tools/call`. Sans jeton : **401** ; avec le bearer
`BRAINED_MCP_TOKEN` : **200**.

| Vérification                | Résultat                                                                                                                                                                      |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `initialize` / `tools/list` | **7 outils** ; `list_collections`, `searxng_settings`, `get_source` portent toujours leurs `annotations` de lecture seule (§4.14), les 4 outils de recherche n'en portent pas |
| 401 sans jeton              | ✅                                                                                                                                                                            |
| `list_collections`          | 3 collections (File, GraphRAG, LightRAG)                                                                                                                                      |
| `searxng_settings`          | 17 `search_categories`, `search_categories_labeled`, 262 `searxng_engines`, `brightdata` (`configured: false`, compteur `0 / 4500` pour `2026-12`), `category_hint`           |
| `get_source`                | `search_id` inconnu → `{"error": "unknown search_id: …"}` (contrat §4.7) ; passage exact rendu pour un `search_id` valide                                                     |
| `rag_search`                | `{"hits": []}` sur des collections vides (pas d'erreur)                                                                                                                       |
| `fast_search`               | **15,3 s** en HTTP, deadline interne respectée                                                                                                                                |
| `brained_search` (balanced) | 28 passages, mais **synthèse vide** (`deadline dépassée`)                                                                                                                     |
| `deep_brained_search`       | **135,0 s** (deadline entière), 1 passage, `web` 43,2 s + `web_second_pass` 61,6 s                                                                                            |

Défauts constatés, et état :

1. **Le repli par règles ne respectait pas la consigne « pas de vidéo ».**
   Mesuré : `fast_search` « Rust vs C++ memory safety » → `urls_selected`
   = 3 URLs, dont 2 YouTube ; le seul passage rendu était
   `Présentation Presse Droits d'auteur … © 2026 Google LLC` (pied de page) et
   il était **1ᵉʳ au reranking** (`rerank_score` 1,44 contre 0,016 pour la
   page reddit, en échec robots). Cause : le prompt sel_LLM interdit les vidéos
   (`llm2.py`), mais ce contrôle n'existait que dans le prompt ; le repli
   `rule_based_select`, qui complète toujours la sélection à `k` URL
   (`select_urls`), n'avait aucune règle de ce type. Reproduit en HTTP trois
   fois (`deep_brained_search` retient lui aussi une vidéo). **Corrigé** :
   `llm2.is_useless_url()` (plateformes vidéo + sites de retranscription
   d'entretiens, table `NEVER_USEFUL_HOSTS`) écarte ces URL dans
   `rule_based_select` avec la raison `"vidéo"`, donc dans **les deux** voies
   (repli seul et complément d'une sélection sel_LLM partielle).
2. **L'habillage d'une page devenait un passage.** En plus du filtre ci-dessus,
   une page dont le texte extrait n'est que menu + mentions (« © 2026 … »,
   « droits d'auteur », liens de plateforme) est traitée comme un **échec de
   scraping** : `llm2.looks_like_page_chrome()` (au moins 5 marqueurs
   d'habillage, et au moins un marqueur pour 25 mots) et, dans
   `scrape.scrape_urls`, un `ValueError("contenu non exploitable (habillage du site seulement)")` → `pages_failed` / `partial_errors`, la réserve prenant
   le relais. Une page **courte mais propre** reste un contenu (le test porte
   sur les marqueurs, pas sur la longueur) : deux tests existants
   (`test_fast_budget`) l'avaient montré à la première version de la règle.
3. **Le repli 1 de sel_LLM était mort** : `inclusionai/ling-3.0-tiny` répond
   **404** (« no provider serves this model anymore », vérifié auprès
   d'OpenRouter). **Corrigé** : `inclusionai/ling-3.1-flash` (servi, famille
   identique) dans `flowsettings.py`, README en/fr et `.env.example`.
4. **La présélection sel_LLM n'aboutit jamais en production** (non corrigé, à
   décider) : appelée avec `LLM2_TIMEOUT_S = 15 s`, alors que les trois modèles
   de la chaîne mesurent, sur le prompt de présélection réaliste (24 résultats),
   `liquid/lfm-3-1.7b:free` **37,6 s**, `~z-ai/glm-flash-latest` **32,7 s**,
   `inclusionai/ling-3.1-flash` **41,8 s** : toutes les tentatives dépassent, et
   `select_urls` replie sur les règles (d'où `used_fallback: true` partout,
   §4.8 point 2, et la cause du point 1). Sur un prompt court (2 résultats), le
   même modèle répond correctement en quelques secondes : c'est bien le volume
   du prompt qui coûte. Trois pistes, non tranchées : relever le budget sel_LLM
   (coût sur la deadline de `fast`), réduire `k × 4` résultats transmis à sel_LLM
   (24 aujourd'hui), ou assumer le repli et ne garder de sel_LLM que les variantes.
5. **La synthèse d'un `brained_search` a été perdue par la deadline** :
   `stage web` 36,25 s puis `synthesis: deadline dépassée` à 75 s, réponse
   vide. Ce n'est pas une panne — c'est la dégradation prévue —, mais il reste
   que le profil `balanced` peut rendre une recherche **sans synthèse** quand
   SearXNG est lent, et que l'appelant n'a alors que `partial_errors` pour le
   comprendre. Déjà signalé en §4.12 (coût de l'allongement de l'enveloppe).
6. **La qualité du pool SearXNG local est le vrai goulot d'étranglement**,
   mesuré directement sur `127.0.0.1:8888` : `duckduckgo` → `CAPTCHA`,
   `google` → `access denied` (et `Suspended`), `startpage` → `parsing error`,
   `gmx` → `CAPTCHA`, `qwant` → `access denied`, `wikidata` → `access denied` ;
   seuls **`brave`** (24–26 résultats), **`bing`** et **`mojeek`** rendent
   quelque chose. La catégorie `general` par défaut envoie _toujours_ les
   requêtes à `brave` : quand brave rend 0, la recherche n'a aucun résultat
   (mesuré : `fast_search` « Python 3.10 end of life » → **0 URL, 1,1 s**, sans
   aucun `partial_error`). Deux conséquences à traiter : mettre `bing` et
   `mojeek` en tête de `CATEGORY_GENERAL_ENGINES`, et **traduire « tous les
   moteurs ont rendu 0 » en `PartialError`** — un résultat vide sans cause
   nommée est le plus coûteux des succès apparents (§8.1, bug 7 voisin).
7. **`brained_search` répond en 75 s et `deep` en 135 s** : conforme aux
   deadlines, mais au-delà de la coupure des chatbots (30 s) sauf pour le
   `fast_search` (15–29 s). Rien à corriger dans le code ici, c'est un choix de
   profil à garder en tête pour un connecteur en ligne.

Note de méthode : un premier script de sonde passait le fichier `.env` (sa
première ligne, `BRAINED_MCP_TOKEN=…`) comme _argument_ du script — son
`sys.argv[1]` devenait donc ce texte et **pas** le bearer, d'où des **401**
systématiques qui ressemblaient à une panne d'authentification du serveur ;
avec le bearer dans les en-têtes (`probe.H`), tous les appels passent. Le
fichier `dsh-bundles/brained-search-mcp/cordis.patch.yml` contient le bearer
en clair et **n'est pas suivi par Git** : il doit rester hors des sauvegardes
et le jeton **révoqué** s'il a circulé (§8.7).

---

## 4.21 Le MCP répondait mais ne rendait rien : repli LangSearch et vide nommé

Symptôme rapporté : le serveur MCP **refonctionne**, mais « ni SearXNG, ni le
SERP, ni LangSearch ne donnent de résultats ». Mesuré, dans l'ordre :

1. **SERP Bright Data : jamais configuré, donc jamais appelé.** `.env` portait
   `BRIGHT_DATA=<jeton>`, alors que le code lit `BRAINED_BRIGHTDATA_API_KEY`
   **et** `BRAINED_BRIGHTDATA_ZONE` (`config.py:326-334`) : `configured: false`,
   `brightdata_provider()` → `None`, aucune trace de `brightdata` dans
   `Trace.providers`, et la table `api_usage` de
   `ktem_app_data/brained_search_api_usage.sqlite3` **vide** (aucun appel
   compté depuis l'ajout du compteur). Le jeton, lui, est valide : `GET /status` répond `{"status":"active","customer":"hl_317e13d1", "can_make_requests":false,"auth_fail_reason":"zone_not_found"}`, et
   `zone/get_active_zones` rend `[]` — **le compte n'a aucune zone SERP**. La
   création n'est pas possible avec ce jeton (`POST /zone` → **403** « Your API
   key lacks the required permissions »), et `POST /request` sur
   `zone=serp_api1` répond **401 « Customer not found »**. La zone doit donc
   être créée dans le tableau de bord (`https://brightdata.com/cp/zones`) ou le
   jeton remplacé par un jeton autorisé.
2. **LangSearch fonctionnait** — 15 résultats sans filtre, 14 avec
   `includeDomains: ["python.org"]`, 15 avec `freshness: oneMonth`, 1,5–1,8 s —
   mais **n'était jamais appelé pour une recherche à un seul ensemble de mots-clés** :
   `dispatch` envoie l'index 0 au SERP et les suivants à LangSearch
   (`categories.py:297-319`), et sans SERP configuré la branche `brightdata`
   faisait `continue` (`orchestrator.py:694`). Reproduction exacte du symptôme
   par un appel d'outil en processus (`mcp_local.call_tool(server, "fast_search", …)`, un ensemble) : **0 URL, 0 passage, `partial_errors: []`**
   — un vide totalement muet.
3. **`trace.providers` annonçait `langsearch`** alors que le fournisseur
   n'était pas interrogé : la liste décrit l'intention, pas les appels.

Correctifs de cette passe :

- **Repli** (`orchestrator.py`, `_run_grouped_web`) : sans SERP configuré
  (`serp_provider is None`), l'ensemble 0 est servi par **LangSearch** (même
  contrat `count=15`, `contents.text=false`, fraîcheur de l'ensemble) au lieu de
  rester à SearXNG seul. Une recherche à un seul ensemble n'a donc plus un
  moteur unique pour tout second index.
- **Vide nommé** (deux voies, `_run_grouped_web` **et** `_run_web`) : quand
  aucun fournisseur n'a rendu d'URL, un `PartialError(stage="web_search", error="aucun fournisseur n'a rendu d'URL (SearXNG vide ou moteurs en échec ; SERP non configuré)")` est ajouté — sauf si une interruption d'étape a déjà
  nommé sa cause, pour ne pas doubler le message.
- **`.env`** : `BRIGHT_DATA=` renommé `BRAINED_BRIGHTDATA_API_KEY=` et
  `BRAINED_BRIGHTDATA_ZONE=` ajouté (vide, commenté). La clé est désormais lue
  (`bool(cfg.brightdata_api_key) == True`) ; `configured` reste `false` tant que
  la zone manque.

Mesures après correctif : l'appel d'outil à **un seul ensemble** rend
**7 URL / 12 passages en 8,4 s** (au lieu de 0/0), `partial_errors` nommant les
pages en échec ; `Trace.providers` reste `['searxng', 'langsearch']` et les deux
sont réellement appelés. Le pool SearXNG reste le goulot : sur ce même créneau
`brave` répondait `too many requests` (429), `duckduckgo` `CAPTCHA`, `google`
`access denied`, `startpage` `Suspended: CAPTCHA`, `gmx` `CAPTCHA` — seul
`mwmbl` s'ajoutait à `brave` quand celui-ci répondait (§4.20 point 6, toujours
ouvert, et aggravé par mes propres sondes répétées).

Suites relancées : **373 tests** `libs/brained_search/tests` (372 avant, +1
`test_empty_web_search_names_its_cause`) et **164 tests** `libs/ktem` collectés,
**163 passés** (l'unique échec reste `test_optimizer_prompt_…`, antérieur).
Le test `test_provider_parameters_are_per_group` a été mis à jour : sans SERP,
LangSearch reçoit **deux** charges (`fresh news` en `oneWeek`, `research paper`
en `oneYear`). **Rien n'est actif tant que l'application n'est pas redémarrée** :
l'instance en cours (PID 8561, lancée à 22:40) tourne le code d'avant cette
passe. Modifications **non commitées** à la fin de cette passe.

---

## 4.28 Test du MCP publié sur le tailnet (2026-12-04, lecture seule)

**Demande.** « Test le MCP pour voir si tout fonctionne →
`https://poste-brained.tail112782.ts.net/mcp` ». Aucune ligne de code n'a été
modifiée : la seule artefact de la passe est une sonde jetable, supprimée après
mesure.

**Protocole.** Le transport est Streamable HTTP avec session : `initialize`
ouvre une session (en-tête `mcp-session-id` à réutiliser), tout `tools/*` sans
cet en-tête est refusé (`400 Missing session ID`). Le serveur est atteint par
Tailscale Serve (IP `100.105.44.41`, résolution et HTTPS identiques depuis
l'intérieur du sandbox `bwrap` de DSH), le processus applicatif tourne en local
(Gradio `127.0.0.1:7861`, MCP `127.0.0.1:8765`, SearXNG `127.0.0.1:8888`).

**Ce qui fonctionne, mesuré (jeton `BRAINED_MCP_TOKEN` de `.env`, identique à
celui référencé par le bundle DSH).**

| Vérification                                                                    | Résultat                                                                                                                                                                                                                                                                                                                                                                                 |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `POST /mcp` sans jeton                                                          | **401** + `www-authenticate: Bearer resource_metadata=…` (OAuth maison, §4.7)                                                                                                                                                                                                                                                                                                            |
| `initialize`                                                                    | **200** en 0,04 s, `serverInfo brained_search 1.12.4`, protocole `2025-06-18` (accepte aussi `2024-11-05`)                                                                                                                                                                                                                                                                               |
| `tools/list`                                                                    | **7 outils** ; `list_collections`, `searxng_settings`, `get_source` portent `readOnlyHint=true` / `destructiveHint=false` (§4.14), les 4 outils de recherche restent sans annotation                                                                                                                                                                                                     |
| `list_collections`                                                              | 3 collections (File, GraphRAG, LightRAG) en 0,02 s                                                                                                                                                                                                                                                                                                                                       |
| `get_source` avec `search_id` inconnu                                           | `{"error": "unknown search_id: …"}` — contrat strict de §4.7                                                                                                                                                                                                                                                                                                                             |
| `searxng_settings`                                                              | 21 863 car. : 17 catégories, 262 moteurs ; `decodo` configuré (`gl=US`, `locale=en`, relais `reefapi`), `brightdata` configuré (`baidu`, zone `serp_api1`, 9 catégories), `serpapi` `enabled=false` « hors routage », `quota_mode=light` — le serveur tourne bien le code de la §4.27                                                                                                    |
| `rag_search`                                                                    | `{"hits": []}` sur collections vides, sans erreur                                                                                                                                                                                                                                                                                                                                        |
| `fast_search` (1 ensemble `en`, catégorie `it`, WASM Component Model)           | **15,4 s** (deadline d'instance 29 s à l'époque), **10 passages**, `providers ['searxng', 'decodo']`, `engines_failed=[]`, `partial_errors=[]` ; sources primaires (`wasi.dev`, `component-model.bytecodealliance.org`) en tête du reranking ; `answer` = rendu brut « Raw results (without synthesis) », conforme à `synthesize: False`                                                                       |
| `brained_search` (balanced, 1 ensemble `en` + 1 ensemble `zh-Hans`, `it`, HNSW) | **75,0 s** (deadline entière), **22 passages**, `providers ['searxng', 'decodo', 'brightdata', 'langsearch']` — **le canal chinois Bright Data/Baidu a réellement répondu** : 5 pages chinoises scrapées (`tencentcloud.com/zh`, `codermast.com`, `xujun.org`, `skillup.host`, `blog.weidows.tech`). Synthèse **vide** : `synthesis: deadline dépassée`, l'étape `web` ayant pris 56,8 s |

**Erreurs de validation explicites, donc saines.** Un `WebQuery` attend
`keywords` (liste), pas `query` : le serveur répond `isError=true` avec le
message Pydantic (`keyword_sets.0.keywords Field required`) en 0,01 s, au lieu
d'un silence. Les `partial_errors` du `brained_search` nomment aussi : un
**400 de SearXNG** sur l'ensemble chinois (`engines=github` +
`language=zh-Hans` → `400 BAD REQUEST`), deux « trop de redirections » (bug 6
de §8.1, inchangé), un hôte non résolu, et la synthèse hors délai.

**Le point qui ne fonctionne pas, et qui n'est pas côté serveur.** Le client
MCP de DSH (`@deepseek-ai/dsh-mcp-client`, plugin `brained-search-mcp`,
`fiberPhase: active` dans le profil) répond `server is disconnected` à chaque
`list_mcp_resources`, et ce de façon **persistante**, alors que curl passe
immédiatement avec le même jeton, la même URL, depuis le même sandbox. Le
journal de session ne contient aucune erreur du client (seulement le prompt
système qui annonce `["brained_search"]`). Le bundle est déclaré dans le
profil (`package.json` : `link:` vers `dsh-bundles/brained-search-mcp`), mais
aucune entrée `brained-search-mcp` ne figure dans le `cordis.patch.yml` du
profil : la connexion vit donc dans la couche du bundle, non surchargeable
depuis le patch. **La cause n'a pas été isolée** (le code du client est dans
`app.asar`, non monté, et `--unshare-pid` masque les processus hôtes) :
candidats à vérifier — reconnexion du client après le démarrage du serveur
(`failOnStartupError: false`, `reconnect: enabled`), refus du `401` initial par
le client avant qu'il n'ajoute l'en-tête, ou délai (`toolCallTimeoutMs: 120000`) ; **redémarrer la session DSH après le serveur** est le premier
geste à tenter.

**Outils non appelés.** `deep_brained_search` (135 s) — même chemin que
`brained_search`, pas d'information nouvelle pour un test de fonctionnement.

---

## 4.31 Essai de l'appli par le MCP (2026-12-04, lecture seule)

**Demande.** « Essaye l'appli à travers le MCP. » Aucune ligne de code n'a été
modifiée ; la seule artefact de la passe est une sonde jetable, supprimée après
mesure. L'instance testée (démarrée à 10:28) tourne le code de la §4.29 —
vérifié par les dates de modification des fichiers concernés, toutes
antérieures au démarrage (état commité en b875cc6).

**Protocole.** Identique à §4.28 : HTTP local `http://127.0.0.1:8765/mcp`,
transport streamable avec session, bearer `BRAINED_MCP_TOKEN` lu dans
l'environnement du processus (jamais dans une ligne de commande, §8.7).

| Vérification                                     | Résultat                                                                                                                                                                                                                                     |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `POST /mcp` sans jeton                           | **401**                                                                                                                                                                                                                                      |
| `initialize`                                     | 200, `brained_search` 1.12.4, protocole `2025-06-18`, session ouverte                                                                                                                                                                        |
| `tools/list`                                     | **7 outils** ; hints de lecture en place sur les 3 outils concernés (§4.14)                                                                                                                                                                  |
| `list_collections`                               | **3 collections** (File, GraphRAG, LightRAG). Contrat à connaître : un item de contenu texte **par collection**, la liste entière est dans `structuredContent.result` — un client qui ne lit que le premier item de contenu n'en voit qu'une |
| `searxng_settings`                               | 17 catégories, 262 moteurs, `quota_mode=light`, `decodo` configuré, relais `reefapi`, `brightdata` (baidu) configuré, `serpapi` hors routage ; compteur Bright Data `None` (compteur retiré, §4.24)                                          |
| `get_source` `search_id` inconnu                 | `{"error": "unknown search_id: …"}` (contrat strict §4.7)                                                                                                                                                                                    |
| `get_source` sur un passage réel                 | passage exact (1 191 car., `developer.chrome.com`)                                                                                                                                                                                           |
| `rag_search`                                     | 0 hit — index vides, sans erreur                                                                                                                                                                                                             |
| `fast_search` (SQLite WASM/OPFS, `coding`, `en`) | **12,0 s**, 24 passages, `providers ['searxng', 'decodo']`, réponse brute (profil `fast`, `synthesize: False`) ; 1 erreur partielle : `google (access denied)` côté SearXNG                                                                  |

**Le compromis §4.12 mesuré bout en bout : la synthèse d'un `brained_search`
frais peut encore être perdue.** Même requête (Rust dans le noyau Linux,
`coding`, un ensemble `en` + un ensemble `zh-Hans`), deux passes :

| Passe                                       | Étape `web`                                                    | Total                         | Synthèse                                                                                                           |
| ------------------------------------------- | -------------------------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| fraîche                                     | 25,5 s (dans les 42 s allouées aux 56 % de la deadline, §4.29) | **75,0 s** (deadline entière) | **non rendue** : réponse vide, 0 affirmation, 13 passages quand même, 9 erreurs nommées                            |
| même requête, étape web servie par le cache | 15,4 s                                                         | **36,4 s**                    | **1 941 car., 10 affirmations sourcées**, manques nommés (données datées 2026, part chiffrée, pilotes nominatifs…) |

À 25,5 s d'étape web il restait 49,5 s ; or la première tentative sum_LLM est
plafonnée à 45 s (`BRAINED_LLM_ATTEMPT_TIMEOUT_S`, §4.12) : un premier modèle
lent (un `:free` d'OpenRouter, en file d'attente) ne laisse rien au repli.
C'est exactement le cas écrit en §4.12 — « le premier chiffre à regarder si une
recherche se remet à rendre des passages sans synthèse ». La seconde passe
prouve que la chaîne complète fonctionne : les **quatre** fournisseurs appelés
(`searxng`, `decodo`, `brightdata`, `langsearch` — le canal Baidu a répondu),
fusion, sum_LLM, affirmations rendues.

**Défauts confirmés (tous déjà documentés, aucun corrigé dans cette passe).**

- le pool SearXNG : `google (access denied / Suspended)` (§4.20 point 6) ;
- l'ensemble chinois perd SearXNG **en entier** : `400 BAD REQUEST` sur
  `engines=stackoverflow…&language=zh-Hans` — des moteurs de `coding` ne
  parlent pas chinois (même cause qu'en §4.28 avec `github`) ; les fournisseurs
  à quota servent alors l'ensemble ;
- « trop de redirections » sur 2 pages scrapées (bug 6 §8.1, ouvert) ;
- `robots.txt` respecté (reddit, un miroir `social-disaster.com`) — comportement
  voulu, §4.2.
