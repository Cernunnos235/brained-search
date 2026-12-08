Je lis les trois documents et le dépôt pour fonder les propositions sur l'existant.
J'ai lu les trois documents et comparé leur contenu avec le dépôt (`main`, commit `86309dd`). Un point compte avant tout le reste : **ce qui est pushé ne correspond pas toujours à ce que décrivent les documents.** L'agent d'optimisation existe bien (`AgentOptimisationPipeline` dans `libs/ktem/ktem/reasoning/brained_agents.py`, déclaré dans `flowsettings.py`). En revanche, je n'ai trouvé dans le dépôt ni l'agent créateur de plugins, ni ses outils, ni les outils `save_run` / `list_runs` / `compare_runs` / `delete_run`. Si ce code existe chez vous en local, poussez-le avant d'avancer, sinon les deux documents décrivent une architecture que personne ne peut vérifier.

## 0. Préalable commun (à faire d'abord)
1. **Aligner les documents sur le code.**
   - **Profils :** les clés réelles sont `fast` / `balanced` / `extended` dans `PROFILES` (`config.py`). Les valeurs indiquées dans `agent-optimisation-recherche.md` sont fausses (par exemple `balanced` a `max_passages=40`, `extended` en a 70). Le README dit aussi 4 URL pour `fast_search` alors que `PROFILES["fast"]` en donne 8.
   - **Outils MCP :** il y en a 8, pas 7 (`scrape_urls` en plus ; `searxng_settings` n'est qu'un ancien nom de `settings`).
   - **Fournisseurs payants ou à quota :** il n'y a pas une chaîne unique « Decodo → ReefAPI → Keenable ». AnySearch, Bright Data et SerpApi (ce dernier hors routage) ont chacun leur rôle.
2. **Générer automatiquement la référence des réglages** à partir de `SearchOptions` (`models.py`), `PROFILES` et `PROFILE_OVERRIDE_KEYS` : nom, type, bornes, valeur par défaut, coût et effet. Les agents liront ce fichier plutôt qu'une description écrite à la main, qui finit toujours par dériver.
3. **Ajouter des tests de cohérence** qui échouent dès que la documentation ou l'invite d'un agent cite un paramètre, un profil ou un outil absent du code.

## 1. Agent qui optimise
**Donner une vision complète des réglages**
4. Créer un outil en lecture seule `effective_config()` : la configuration réellement appliquée (`.env`, puis profil, puis surcharges), pour chaque fournisseur, avec `configured: bool` et jamais les clés secrètes.
5. Exposer à l'agent **tous** les réglages qui comptent, y compris `stage_caps`, `stage_share` et `locks`. Ils sont absents de `PROFILE_OVERRIDE_KEYS`, donc l'agent ne peut pas les modifier aujourd'hui. Choisir de les ouvrir ou de les déclarer hors de son périmètre.
6. Lui donner une fiche sur le fonctionnement de la recherche Web : comment les ensembles de mots-clés sont routés vers chaque moteur, le canal chinois, les modes `quota_mode` (`light` / `frequent`), `paid_web`, le second tour et le scraping.

**Pouvoir mesurer (c'est la principale lacune)**
7. **Enregistrer les traces de recherche.** L'objet `Trace` est rempli puis perdu : aucun historique n'est conservé. Il faut un journal local (SQLite ou JSONL) avec le profil, le hash de la configuration, la durée, chaque étape, les tokens, les moteurs en échec, les URL retenues ou rejetées, et le taux de claims vérifiés.
8. **Compter les appels par fournisseur.** Le code indique lui-même qu'il n'existe pas de compteur local pour les fournisseurs facturés. Sans ce compteur, impossible de faire de l'optimisation tenant compte des coûts.
9. Indiquer dans la trace quel fournisseur a servi pour chaque ensemble de mots-clés, et dans quel tour (premier ou second), afin d'attribuer la qualité obtenue à la bonne source.
10. Recueillir un **signal de l'utilisateur** : 👍/👎 sur la réponse, sources ouvertes. Le taux de citations vérifiées ne suffit pas, car il mesure la cohérence de la réponse avec ses sources, pas sa pertinence.

**Méthode**
11. Construire un **jeu de requêtes de référence** à partir de l'usage réel, en le mettant à jour régulièrement et par catégorie (it, juridique, actualité…).
12. Tester **un seul changement à la fois**, sur plusieurs passages, parce que les moteurs et le cache rendent les résultats variables. Fixer à l'avance un seuil de gain significatif.
13. Faire produire à l'agent un **diff de configuration chiffré** (gain de qualité, de latence, de coût) que vous validez. Ne l'autoriser à écrire lui-même qu'une fois qu'existe un chemin d'écriture validé, avec sauvegarde de l'ancienne configuration et retour arrière. Ce mécanisme n'existe pas encore.
14. Proposer des réglages **par catégorie ou par type de requête** plutôt qu'un réglage global, puisque l'usage varie d'un domaine à l'autre.

## 2. Agent qui crée les plugins
15. **Pousser l'agent et son kit d'outils**, ou mettre le document au conditionnel. Le socle existe déjà : `contract.py`, `storage.py`, `loader.py`, `validate_plugin()`, `test_plugin()`, l'exemple `demo_echo` et les tests associés.
16. **Isoler l'exécution des tests** (priorité sécurité). `test_plugin()` exécute le code dans le processus même de l'application, avec accès à l'environnement et donc aux clés. Il faut au minimum un sous-processus avec un environnement vidé, un délai maximal et des limites de ressources, et idéalement un conteneur sans réseau quand le manifeste ne déclare pas en avoir besoin.
17. **Remplacer `confirmed=True`**, qui n'est qu'une déclaration du modèle, par une vraie confirmation : un jeton émis par l'interface et lié au hash du code et au test demandé.
18. **Laisser l'activation d'un plugin à un humain** : l'agent n'a pas d'outil d'activation et doit rester ainsi. Restreindre aussi ses droits par rapport à l'API du socle, qui permet de supprimer et d'importer des plugins.
19. **Validation statique.** La garder comme un simple signal : liste blanche des imports, contrôle du champ `uses` du manifeste par rapport au code, refus de `eval`, `exec`, `subprocess`, et des accès réseau non déclarés. Ne pas prétendre qu'elle garantit la disponibilité des dépendances ou le bon comportement du code (c'est la limite de la proposition de l'agent 1).
20. Fournir à l'agent des **jeux d'entrées de test** (`PluginContext` réalistes tirés des traces enregistrées au point 7), puis vérifier la sortie avec `validate_output_for_target()`.
21. **Optimisation des plugins** : la brancher sur les mêmes mesures que l'agent d'optimisation (latence et gain sur le jeu de requêtes de référence). Ce sont ces mesures qui relient les deux agents.
22. **Cycle de vie** : brouillon → testé → activé par un humain → déprécié, avec versions, snapshots et retour arrière. Définir aussi ce que deviennent les brouillons abandonnés.

## 3. Propositions de l'agent 1
- **À garder :** lire la configuration effective, améliorer l'observabilité, le benchmark, un changement à la fois, la confirmation et le retour arrière, la confirmation de test hors conversation.
- **À corriger :**
  - (a) Une validation statique qui « prouve » la disponibilité des imports ou le résultat calculé : c'est impossible sans exécuter le code (voir le point 19).
  - (b) Le retour arrière et le jeton de confirmation supposent une persistance et un état de session qui n'existent pas encore. Il faut d'abord les construire.
  - (c) Utiliser le taux de citations vérifiées comme mesure de la qualité est insuffisant (voir le point 10).

**Ordre conseillé :** 1 à 3, puis 7 et 8 (sans mesure, l'agent d'optimisation travaille à l'aveugle), puis 16 et 17 (la sécurité des plugins), puis le reste.

Une limite : certaines parties des longs documents du dépôt (`mcp.md`, `fournisseurs-web.md`, `routage-langues.md`) n'ont été lues que sur les sections utiles, et je n'ai pas revérifié les résultats de tests qu'ils rapportent.
