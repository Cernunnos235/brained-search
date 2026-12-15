# Avis sur la mémoire (V1) et son intégration à Brained Search

**Pour Pierre — 2026-12-10.** Ce document est un avis, pas un plan de projet : ce que je pense
de la mémoire telle qu'elle est codée aujourd'hui, et de la façon dont elle s'accroche au
reste de l'application.

## En bref

Le diagnostic de départ est juste, et la V1 est mieux construite que les documents ne le
laissent croire : codée, committée, 37 tests verts, choix sobres. Le problème n'est pas
l'architecture, c'est l'état : la mémoire n'a jamais servi une seule recherche, rien ne dit si
elle aide ou si elle gêne, et plusieurs accroches sont cassées. Mon avis : ne rien ajouter,
faire vivre la V1, corriger d'abord ce qui la rend aveugle.

Quatre atouts : stockage local sans service, deux mémoires séparées (personnelle éteinte par
défaut), fenêtres de validité, écriture sans appel de modèle.

Trois réserves : aucune mesure d'utilité, un rappel qui peut se taire sans le dire, cinq
défauts de code dont deux bloquent une fonction affichée.

## 1. Trois documents, trois époques

Trois époques : une intention, une feuille de route, un journal de chantier. Les lire dans
l'ordre trompe.

| Document | Ce qu'il décrit | Ce qu'il faut en retenir aujourd'hui |
| :-- | :-- | :-- |
| `Synthèse des possibilités.md` | Le référentiel de conception, écrit avant la première ligne de code, quand le socle prévu était XERJ : statut « rien n'existe » (§0), non-négociables (§8), accords (§6). | Un document d'histoire. La décision de fond — deux mémoires, un seul embedder, fenêtres de validité — survit ; toute la mécanique XERJ est caduque. |
| `12.md` | La confrontation au code réel, cinq corrections, une feuille de route en six étapes, puis les commentaires de l'auteur de `11c`. | La feuille de route qui a été codée. Les deux critères qu'elle posait et qui n'ont pas été suivis — compteur d'utilité, mesure de performance — sont ceux qui manquent aujourd'hui. |
| `13-avancement.md` | Le journal de codage : les six étapes, les réglages, les décisions prises en route, le reste à faire. | Globalement fidèle au code. Trois affirmations sont démenties par le code, et son reste à faire n° 2 (commettre) est fait. |

**La `Synthèse` n'est plus un référentiel technique.** Elle annonce « rien n'existe » et garde
des non-négociables propres à XERJ : version épinglée et contrat d'identité d'embedding testé
au démarrage (Synthèse §8), 384 dimensions en dur, purge par `_delete_by_query` et son plafond
de 10 000 documents par appel. Le SQLite local n'a ni version à épingler, ni contrat
d'identité d'embedder, ni dimensions imposées : ces règles ne sont pas « non appliquées »,
elles sont sans objet, et les laisser dans un document de référence est un piège.

**Elle décrit aussi une mécanique que le code a délibérément refusée.** L'écriture par
`asyncio.create_task` (Synthèse §5.1) a cédé la place à un worker threadé, nécessaire puisque
les trois contextes d'exécution ne partagent pas de boucle asyncio ; et les souvenirs « jamais
transformés en `Passage` », « non citables » (Synthèse §5.3) sont devenus des passages
`kind="web"` citables (voir §3.7).

**Elle posait enfin une règle que le code n'applique pas.** L'accord n° 9 et le §5.2
interdisent tout court-circuit dès que `time_range` n'est pas `any` ; le filtre du code ne
regarde que la fenêtre de validité (voir §3.5). Le filtre global sur la seule fenêtre de
validité vient de la correction 3 de `12.md` ; le cas des recherches à période restreinte n'y
a pas été discuté.

**`13-avancement.md` est fiable sur l'essentiel, avec trois inexactitudes.** Les six étapes
sont codées et les 37 tests existent. Mais :

- « tous documentés dans `.env.example` » (§3) : `MEMORY_USER` et `MEMORY_EMBED_MODEL` ne
  vivent que dans le code (config.py:1224, 1231-1233) ;
- « zéro requête réseau pour une URL connue valide » (§2) : vrai pour les URL retenues, pas
  pour celles de la réserve, qui sont cherchées en mémoire puis retéléchargées
  (orchestrator.py:3179-3184, 3231-3236) ;
- la revue des faits « lire/retenir/oublier/vider » (§2) : l'oubli depuis l'onglet ne peut pas
  aboutir (voir §4.2).

Son reste à faire n° 2 est fait : le commit `b60dae0` porte la V1. Conséquence : pour la
technique, se fier au code et à `12.md`, pas à la `Synthèse` ; `13-avancement.md` reste un
journal de chantier, pas une preuve.

## 2. Ce qui est bien vu

1. **Mémoriser un travail déjà payé, à trois granularités.** La synthèse, l'extrait cité,
   l'URL déjà vue : les trois se repayent différemment (memory_writer.py:296-337). L'URL déjà
   vue est le gain le plus direct : il évite le réseau, pas seulement un appel de modèle
   (memory_store.py:744-750 ; orchestrator.py:3231-3236).
2. **Aucun appel de modèle à l'écriture, identifiants déterministes.** Le texte est stocké tel
   quel et l'identifiant est un hachage du contenu (memory_store.py:103-113) : une réécriture
   rafraîchit l'entrée au lieu de la dupliquer (memory_store.py:390-406). Coût marginal nul,
   pas de dérive d'extraction, idempotence gratuite.
3. **Des fenêtres ancrées sur la date de publication.** La fenêtre se calcule sur
   `published_at` quand il est fiable, sinon sur `fetched_at`, et l'archive permanente est
   réservée aux pages générales ou stables dont la date est explicite et ancienne
   (memory_freshness.py:150-186). Fermer l'ancienne fenêtre d'un fait plutôt que l'écraser
   garde « vrai en mars » interrogeable (memory_store.py:924-930).
4. **L'abandon de XERJ pour un SQLite local.** C'est le bon choix : un service de moins à
   installer, un seul embedder — celui du RAG — et aucune contrainte de 384 dimensions
   (libs/ktem/ktem/brained_search_bridge.py:798-801). La promesse d'installation immédiate ne
   survit pas à un sidecar à épingler.
5. **Deux mémoires séparées, la personnelle éteinte par défaut.** Tu as demandé deux mémoires
   séparées ; avec la personnelle éteinte par défaut, le parti est bon : la base personnelle
   n'est pas ouverte quand l'option est éteinte (mcp_server.py:1567-1579), les faits ne
   partent jamais dans les requêtes envoyées au web, et ils ne sont jamais vectorisés — la
   recherche sur les faits est textuelle (memory_store.py:998-1052).
6. **Des accroches bien placées.** La branche de rappel est fusionnée avec les autres sources
   à un poids inférieur, 0,7 : elle ne peut ni dominer ni être noyée
   (orchestrator.py:3429-3433). Un échec de rappel ne casse pas la recherche
   (orchestrator.py:3630-3648), et l'écriture part après la réponse par un fil séparé qui
   fonctionne dans les trois contextes d'exécution (memory_writer.py:82, 108-117).
7. **Aucun type de passage nouveau.** Un souvenir reste un passage web marqué
   (orchestrator.py:3311-3318) : l'affichage, `get_source` et les agents continuent de
   fonctionner, et le modèle reçoit un balisage `<memory_source … untrusted="true">`
   (llm1.py:201-217).
8. **De la sobriété.** Trois outils MCP seulement (mcp_server.py:200-212), un mode purement
   textuel sans embedder (memory_store.py:606-618), un onglet de réglages
   (memory_settings.py:225-330), une trace dans le détail d'une recherche
   (libs/ktem/ktem/pages/brained_search.py:2605-2630), des bases persistées par le volume
   Docker existant (docker-compose.yml:112-118).

## 3. Ce qui me fait hésiter ou m'inquiète

**1. La mémoire n'a encore jamais servi.** La base vient à peine d'être créée (fichiers de
     16 h 12) et elle était vide au moment de la vérification : zéro passage, zéro URL vue.
     Les suites de tests de l'interface n'ont pas été relancées depuis le codage
     (13-avancement.md §6), et l'onglet comme la persistance n'ont jamais été exercés en usage
     réel. Tout le reste raisonne donc sur du code lu : un onglet qui ne s'ouvre pas ou une
     écriture qui ne part jamais donneraient le même symptôme, une trace vide. Ma suggestion :
     une session de dix minutes, trois recherches dans trois classes de fraîcheur, un fait
     enregistré puis oublié, l'onglet ouvert, la trace lue.

**2. Rien ne dit si elle aide.** `12.md` faisait du compteur d'utilité — la part des extraits
     mémoire dans le classement final — le signal de sûreté de la V1, et il n'existe pas. La
     trace ne compte que les rappels : `enabled`, `recall_ms`, `hits`, `impasses_skipped`,
     `urls_from_memory`, `wrote` (orchestrator.py:3642-3648 ; models.py:697-705) ; le compteur
     de citations étant inopérant (§4.1), l'éviction (`hit_count` et `cited_count`,
     memory_store.py:813-817) ne distingue pas un souvenir utile d'un souvenir simplement
     rappelé. Ta décision de construire d'abord et de mesurer en usage réel se défend, à
     condition que la mesure existe. Ma suggestion : deux nombres dans la trace, la part de
     passages mémoire qui survivent à la fusion et leur position moyenne.

**3. Un rappel en retard se tait, et se tait sans le dire.** Le budget de 200 ms enveloppe
     tout le rappel, partie textuelle comprise (orchestrator.py:3598-3610, 3630-3638). Si
     l'embedder est lent, l'attente expire et le rappel rend une liste vide, partie textuelle
     comprise, sans que la trace porte la moindre marque d'abandon (models.py:697-705). Le
     code conserve pourtant la partie textuelle quand l'embedder est absent ou en erreur
     (memory_store.py:606-618) : c'est la lenteur qui jette tout. Et le cache des vecteurs est
     rechargé en entier dès que la version change (memory_store.py:652-689), version
     qu'incrémente chaque écriture (memory_store.py:426) : le rappel qui suit une écriture
     repaie la lecture complète, qui est le coût dominant — 121 ms à 20 000 entrées, 453 ms à
     100 000, d'après `12.md`. Plus la mémoire sert, plus elle approche du budget ; et si
     l'embedder est distant — le modèle OpenRouter peut être le défaut dès qu'une clé est
     présente (`12.md`) — un aller-retour réseau suffit. C'est le pire défaut possible selon
     `12.md` : une mémoire muette qu'on croit vide. Ma suggestion : calculer d'abord la partie
     textuelle et la rendre même si la partie vectorielle dépasse, puis inscrire l'abandon
     dans la trace, avec sa durée.

**4. La mémoire est interrogée avec le seul brief.** La requête de rappel est `request.brief`
     tronqué à 600 caractères ; les groupes de mots-clés n'y entrent pas
     (orchestrator.py:3634-3638 ; memory_writer.py:436). Or la consigne MCP demande un brief
     en anglais, les pages mémorisées sont dans leur langue d'origine, et l'index textuel ne
     ramène pas les mots à leur radical (memory_store.py:328-330) : union d'au plus 24 termes
     (memory_store.py:116-132). Sans embedder, un brief anglais retrouve donc peu d'extraits
     français, précisément dans le mode qui fonctionne toujours ; et le second tour de
     `deep_brained_search` n'interroge pas la mémoire (orchestrator.py:4104, 4194-4226). Ma
     suggestion : interroger avec le brief et les mots-clés du premier groupe, et réserver le
     brief seul à la partie vectorielle.

**5. Le court-circuit de scraping remplace une page par un seul extrait.** Pour une URL
     connue, un seul souvenir — le plus récent — est servi comme texte de la page ; la page
     compte comme lue et n'est plus retéléchargée pendant sa fenêtre de validité
     (memory_store.py:744-750 ; orchestrator.py:3000-3028, 3231-3236). Cette fenêtre peut être
     permanente pour une page générale ou stable portant une vieille date, et le filtre ignore
     le `time_range` demandé. Les URL de la réserve sont cherchées en mémoire mais jamais
     servies (orchestrator.py:3179-3184), et les pages ainsi servies reçoivent le poids réduit
     de 0,7 (orchestrator.py:3307-3318, 3429-3433). Une page longue réduite à l'extrait cité
     appauvrit la synthèse ; servir une page vieille de trois ans quand on demande la semaine
     dernière est un défaut de pertinence, pas une économie. Je suggère de trancher entre un
     extrait et la page entière, et d'ajouter le filtre de période.

**6. Les synthèses se réécrivent.** L'anti-boucle protège les extraits mais pas la synthèse :
     chaque recherche lente écrit une nouvelle entrée, même quand la réponse vient de la
     mémoire, puisque le texte change et donc l'identifiant (memory_writer.py:249-284,
     296-337). Les cinq places du rappel ne sont pas réparties entre synthèses et extraits
     (memory_store.py:561). La synthèse est l'entrée la plus lourde et la moins comparable :
     elle peut remonter sur un brief voisin sans avoir été confrontée à une source. Ma
     suggestion : n'écrire une synthèse que si une source fraîche a été scrapée, et laisser
     une place sur cinq aux synthèses.

**7. Un souvenir reste citable.** La `Synthèse` demandait l'inverse (§5.3). Le code en a
     décidé autrement, et ce choix se défend : le texte est bien celui d'une page
     (orchestrator.py:3522-3557), le modèle le reçoit balisé (llm1.py:201-217) et l'interface
     l'affiche « Web (memory) » (libs/ktem/ktem/pages/brained_search.py:3226-3233). À une
     condition : que la date de collecte reste visible partout, sinon une citation mémoire
     ressemble à une citation fraîche. Ma suggestion : assumer la décision par écrit dans
     `4.md`, et vérifier l'affichage de cette date dans le détail d'une recherche et dans
     `get_source`.

**8. « Active par défaut » ne vaut que dans l'application.** Dans le serveur MCP autonome, la
     mémoire est déclarée active par défaut (config.py:1206-1212) mais reste éteinte tant que
     `BRAINED_MEMORY_DIR` n'est pas renseigné (memory_writer.py:393-400), et rien ne le dit à
     l'appelant : `settings` rend `web_memory: false` tout en donnant un conseil qui affirme
     que la mémoire web est automatique (mcp_server.py:638-669). Un client qui installe le
     serveur seul ne comprend pas pourquoi sa mémoire est vide. Ma suggestion : un message
     d'état explicite — mémoire éteinte, dossier non configuré — et une phrase
     d'initialisation dans la description du serveur.

**9. Des capacités de l'application restent hors de la mémoire.** `scrape_urls` lit les pages
     sans consulter ni alimenter la mémoire (mcp_server.py:1283-1298) : c'est pourtant l'outil
     par lequel une chatbox lit les pages qu'elle a déjà : ce travail payé n'alimente pas la
     mémoire et n'en profite pas. La liste des URL déjà connues n'est pas donnée à `sel_LLM`
     (repoussée en V1.1, 13-avancement.md §5.4) : le coût de sélection n'est pas économisé, et
     la réduction des mots-clés de la `Synthèse` (§5.3) n'est pas faite. Ma suggestion :
     commencer par la liste d'URL connues pour `sel_LLM`, la moins risquée, puis brancher
     `scrape_urls` sur le même magasin.

**10. Ce que la `Synthèse` promettait et que la V1 ne fait pas.** L'export des deux mémoires
      (Synthèse §5.4) n'existe pas, contrepartie pourtant de la promesse d'exportabilité ; la
      correction d'un fait manque à l'onglet, qui sait ajouter, oublier et vider
      (memory_settings.py:225-330) ; l'état de compatibilité par client MCP est absent ; et le
      test d'empoisonnement demandé (§8, seul risque justifiant un test dédié) n'apparaît pas
      dans les 37 tests (13-avancement.md §6). Ma suggestion : faire le test d'empoisonnement
      dès qu'une base sera remplie, ajouter un export JSON par base, et écrire que la
      correction d'un fait attend la V1.1.

**11. De la complexité en plus face au principe du projet.** `1.md` demande que l'application
      reste simple. La mémoire ajoute treize variables dans `.env.example` (lignes 269-304),
      plus `BRAINED_EMBED_*`, plus deux clés qui n'existent que dans le code (config.py:1224,
      1231-1233). Un utilisateur qui ouvre ce fichier doit pouvoir décider en le lisant ;
      chaque variable est un contrat à maintenir. Ma suggestion : garder visibles ce qu'un
      humain change vraiment — mémoire web, mémoire personnelle, dossier, budget de rappel —
      et figer le reste en constantes commentées.

**12. La surface MCP.** Onze outils (mcp_server.py:200-212), aucune consigne d'initialisation
      (mcp_server.py:825), et la description de `memory_recall` ne dit pas quand l'appeler
      (mcp_server.py:1581-1624) : le seul texte qui parle de ces outils hors de leurs
      descriptions est le conseil renvoyé par `settings`, qu'un client ne voit que s'il
      l'appelle (mcp_server.py:638-669). Une mémoire personnelle n'existe, pour un client, que
      s'il pense à l'interroger. Ma suggestion : mettre la phrase « appelez-moi quand
      l'utilisateur pose une question sur lui-même » dans la description de l'outil, et une
      consigne de démarrage dans celle du serveur.

## 4. Défauts relevés en lisant le code

Aucun de ces défauts n'a été reproduit par un test : ils sont établis par lecture. Les trois
premiers sont graves : le premier tue le signal d'utilité, les deux suivants rendent
inopérante une fonction que l'interface propose.

| Défaut | Où | Effet | Gravité |
| :-- | :-- | :-- | :-- |
| 1. `cited_count` ne s'incrémente jamais | Le compteur reçoit l'identifiant du passage dans la réponse (`w1`…) alors que le magasin utilise des identifiants de 24 caractères (memory_writer.py:164-165, 328-335 ; memory_store.py:113, 755-765) | Le signal d'utilité est mort : l'éviction classe sur `hit_count` seul (memory_store.py:813-817) et un souvenir simplement rappelé pèse autant qu'un souvenir qui a servi (voir §3.2) | Grave |
| 2. Oubli d'un fait depuis l'onglet impossible | L'identifiant affiché est tronqué à 12 caractères, l'oubli exige le complet (libs/ktem/ktem/pages/memory_settings.py:161, 189-199 ; memory_store.py:924, 1054-1064) | Le bouton ne peut jamais aboutir : oublier un fait seul n'est possible que par un client MCP ; depuis l'onglet, seul le vidage complet fonctionne, alors que la revue humaine est la raison d'être du panneau | Grave |
| 3. « Apply » de Ressources → Outils MCP retire les trois outils mémoire | La liste cochable compte huit outils, sans les trois outils mémoire (libs/ktem/ktem/pages/resources/__init__.py:43-66) ; « Apply » n'enregistre que les outils cochés de cette liste (1901-1905), et sans sélection enregistrée l'endpoint expose tout sauf `rag_search` (libs/ktem/ktem/mcp/server.py:108-120) | Un clic sur « Apply » retire `memory_recall`, `memory_save_fact` et `memory_forget` de l'endpoint et de la boîte à outils des agents, sans message | Grave |
| 4. Message trompeur quand le dossier de mémoire manque | `memory_save_fact` refuse avec le même message dans les deux cas (mcp_server.py:1567-1579, 1626-1674) | L'utilisateur cherche le mauvais interrupteur : la cause est un dossier non configuré, pas `PERSONAL_MEMORY_ENABLED` (voir §3.8) | Moyen |
| 5. Les passages écrits sans embedder ne sont jamais vectorisés ensuite | Rien ne rattrape les entrées sans vecteur (memory_store.py:441-466), alors qu'un commentaire du magasin l'annonce (memory_store.py:443) | Une mémoire remplie hors ligne reste lexicale même après configuration de l'embedder : le rappel ne s'améliore pas, et le commentaire entretient la croyance inverse | Moyen |

## 5. Intégration avec le reste de l'application

| Capacité | État | Commentaire |
| :-- | :-- | :-- |
| `brained_search` | Branché | Rappel avant la récupération, écriture après la réponse (orchestrator.py:3634-3638, 3705) ; un échec de rappel ne dégrade pas la recherche. |
| `deep_brained_search` | Partiel | Même accroche au premier tour, mais le second tour ne repasse pas par `_retrieve` (orchestrator.py:4104, 4194-4226) : la mémoire n'est pas interrogée une seconde fois. |
| `fast_search` | Branché, asymétrique | Écrit le top-5 et rappelle (memory_writer.py:296-300) ; n'écrit pas de synthèse, ce qui est normal sans `sum_LLM`. |
| Recherche documentaire (RAG) | Exclue volontairement | Les documents internes ne sont ni écrits ni rappelés (memory_writer.py:296-337). Cohérent avec la règle d'admission de `13-avancement.md` (§2) : le RAG a déjà son index. |
| `scrape_urls` | Non branché | Lit les pages sans mémoire (mcp_server.py:1283-1298) — voir §3.9. |
| `get_source` | Compatible | Les souvenirs restent des passages `kind="web"` (orchestrator.py:3311-3318), donc retrouvables par identifiant ; la date de collecte doit rester visible (voir §3.7). |
| Outil `settings` | Informatif | Rend un bloc `memory` (mcp_server.py:638-669) ; c'est le seul endroit qui dit à un client quand appeler `memory_recall` (voir §3.12). |
| Agents du Chat | Dépend de la sélection MCP | Leur boîte à outils suit la sélection enregistrée (libs/ktem/ktem/mcp/server.py:108-120) : les outils mémoire y sont par défaut et en disparaissent au premier « Apply » (§4.3). |
| Sélection d'URL par `sel_LLM` | Non branchée | La liste des URL déjà connues ne lui est pas fournie ; repoussée en V1.1 (13-avancement.md §5.4), donc le gain de sélection n'est pas encore là. |
| Fusion et classement | Branché | Branche mémoire fusionnée puis pondérée à 0,7 (orchestrator.py:3429-3433) ; la déduplication se fait par texte, pas par URL (fusion.py:80-92), donc deux versions d'une même page peuvent coexister. |
| Onglet de réglages et affichage | Partiel | État, ajout, oubli, vidage (memory_settings.py:225-330) et libellé « Web (memory) » (libs/ktem/ktem/pages/brained_search.py:3226-3233) ; l'oubli d'un fait est cassé (§4.2), la correction et l'export manquent. |
| Déploiement Docker | Branché | Les bases vivent sous `ktem_app_data`, couvert par le volume nommé (docker-compose.yml:112-118) ; la dépendance `numpy` devenue explicite exige une réinstallation (13-avancement.md §5.1). |
| Serveur MCP autonome | Conditionnel | Mémoire éteinte sans `BRAINED_MEMORY_DIR` (memory_writer.py:393-400), outils exposés quand même (voir §3.8). |
| Profils de recherche | Non branché | Aucun réglage mémoire n'est rattaché aux profils (config.py:196-250) ; cohérent avec le parti pris de `12.md` (réglages côté humain), à condition de ne pas exposer treize variables pour autant (voir §3.11). |

## 6. Ce que je ferais, dans l'ordre

1. **Faire tourner la V1 pour de vrai et regarder la trace.** Installer, lancer trois
   recherches dans trois classes de fraîcheur, enregistrer puis oublier un fait, ouvrir
   l'onglet. Tant que ce n'est pas fait, tout le reste est une hypothèse (§3.1).
2. **Corriger les défauts de la section 4.** Deux rendent inopérante une fonction affichée, un
   troisième retire une capacité en silence : meilleur rapport effort/risque de la liste.
3. **Ne jamais jeter la partie textuelle d'un rappel, et rendre son silence visible.** Peu de
   code, et cela protège la suite : une mémoire dont on ne sait pas qu'elle a parlé ne peut
   pas être évaluée (§3.3).
4. **Ajouter le compteur d'utilité.** Sans lui, tu ne peux décider ni du poids 0,7, ni de la
   taille du rappel, ni de l'intérêt du court-circuit (§3.2, §4.1).
5. **Trancher le court-circuit et le `time_range`.** Une décision de produit, pas de
   performance : un extrait ou la page entière, et le respect de la période demandée. Une fois
   tranchée, elle se code vite (§3.5).
6. **Remettre les documents à niveau.** Marquer la `Synthèse` comme historique, corriger les
   trois affirmations de `13-avancement.md`, tenir `4.md` — l'obligation d'`AGENTS.md` reste
   ouverte.
7. **Réduire les réglages visibles, puis seulement ensuite la V1.1.** La liste d'URL connues
   pour `sel_LLM`, `scrape_urls` branché sur la mémoire, l'export, la correction d'un fait :
   dans cet ordre, et chacun après une mesure qui montre le besoin (§3.9 à §3.11).

## 7. Base de cet avis

**Vérifié.** Les trois documents ont été lus en entier. Les tests ont été relancés le
2026-12-10 : 37 réussis dans `tests/test_memory.py` (0,62 s) et 1189 réussis, 0 échec sur
`libs/brained_search/tests` (56,71 s). L'arbre était propre au moment de la vérification, et
le commit `b60dae0` porte la V1, 17 fichiers dont 16 liés à la mémoire. Le code a été lu aux
références citées (orchestrateur, magasin, worker, outils MCP, pont ktem, réglages, compose).
L'état des bases a été vérifié en lecture seule : schéma créé, aucune entrée.

**Non vérifié.** L'interface n'a pas été exécutée ; les suites `ktem` n'ont pas été relancées
depuis le codage ; aucun comportement n'a été mesuré avec une mémoire remplie, un embedder
distant ou plusieurs utilisateurs ; aucune image Docker n'a été construite. Les cinq défauts
de la section 4 sont établis par lecture, non reproduits. Les latences citées (121 ms à
20 000, 453 ms à 100 000) viennent de `12.md`, non re-mesurées ici. Enfin, aucun test
d'empoisonnement n'a été écrit : la seule crainte que la `Synthèse` jugeait digne d'un test
dédié reste une crainte.

