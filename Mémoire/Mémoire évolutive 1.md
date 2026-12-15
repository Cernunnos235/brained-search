

## Le paysage : quatre familles de mémoire auto-évolutive

Les surveys 2026 convergent sur la même formalisation : la mémoire est une boucle **écriture → gestion → lecture** couplée à la perception et à l'action, et c'est elle qui transforme un LLM sans état en agent « self-evolving » ([survey mémoire agents autonomes, arXiv 2603.07670](https://arxiv.org/html/2603.07670)). Le second survey propose une progression en trois étages — **Stockage → Réflexion → Expérience** ([arXiv 2605.06716](https://arxiv.org/html/2605.06716v1)), et un troisième ajoute la dimension « la gestion de la mémoire devient elle-même une capacité entraînable » ([arXiv 2602.06052](https://arxiv.org/html/2602.06052v4)).

Les quatre familles qui comptent en pratique :

| Famille | Mécanisme d'évolution | Représentation |
|---|---|---|
| Mémoire hiérarchique éditable (MemGPT/Letta) | l'agent réécrit des blocs de son propre prompt via des outils | texte dans le prompt + store externe |
| Playbook à items adressables (ACE) | deltas add/update/remove sur des « bullets » numérotés | texte structuré versionné |
| Réflexion épisodique (Reflexion) | notes verbales après échec, réinjectées au prochain essai | buffer borné de textes |
| Optimisation de prompt (GEPA/DSPy) | évolution de prompts hors ligne, validée par score | prompts candidats dans un arbre Pareto |

À quoi s'ajoute un cas concret très lisible : **Hermes Agent** (Nous Research, MIT), qui matérialise l'évolution en **fichiers** — `MEMORY.md`, `USER.md`, et des `SKILL.md` créés/patchnés par l'agent lui-même via `skill_manage` ([analyse détaillée](https://safeguard.sh/resources/blog/how-hermes-agent-learns-memory-skills-session-search-and-background-review)). Son intérêt : on peut lire, diff-er et rollback-er la mémoire.

---

## 1. MemGPT / Letta — mémoire = sections de prompt éditables

C'est le mécanisme le plus simple et le plus copiable. Le système prompt explique que la mémoire noyau est **dans le prompt système** et que l'agent peut l'éditer par outils ; la mémoire est matérialisée en blocs XML avec quota de caractères ([prompt système reconstitué](https://www.leoniemonigatti.com/papers/memgpt.html)) :

```
Core memory (limited size):
Your core memory unit is held inside the initial system instructions file,
and is always available in-context.
Persona Sub-Block: details about your current persona.
Human Sub-Block: key details about the person you are conversing with.
You can edit your core memory using 'core_memory_append'
and 'core_memory_replace' functions.
There is no function to search your core memory because it is always visible.
```

Et le bloc lui-même :

```xml
<human>
  <description>None</description>
  <metadata>chars_current="17" chars_limit="5000"</metadata>
  <value>My name is Sarah.</value>
</human>
<persona>
  <metadata>chars_current="28" chars_limit="5000"</metadata>
  <value>You are a helpful assistant.</value>
</persona>
```

**La partie qui fait évoluer le logiciel** : les définitions de fonctions. Trois outils suffisent — `core_memory_append(label, content)`, `core_memory_replace(label, old_content, new_content)` (remplacement exact, échoue sinon), et `request_heartbeat: true` qui permet à l'agent de s'auto-relancer juste après une écriture mémoire ([gpt_functions.py](https://github.com/cpacker/MemGPT/blob/main/memgpt/prompts/gpt_functions.py)). Le `chars_limit` est le vrai levier : il force la summarisation. Letta généralise aujourd'hui en blocs typés (`Task`, `Project`, `Safety`) avec `label`/`value`/`limit`/`description`, plus du **sleep-time compute** (un second agent consolide hors du chemin critique) et un FS mémoire git-backed où `system/` est toujours chargé ([vue d'ensemble](https://thndrs.stormlightlabs.org/docs/notebook/letta/)).

## 2. ACE — le playbook à items adressables (le plus « ingénierie »)

ACE (ICLR 2026) traite le contexte comme un **playbook de bullets identifiés**, jamais réécrit en bloc — c'est la réponse au *context collapse* dû aux réécritures monolithiques ([pattern décrit ici](https://agentpatternscatalog.github.io/patterns/patterns/agentic-context-engineering-playbook.html)). Boucle **Generator → Reflector → Curator**, avec séparation stricte des rôles : le Generator ne propose que des candidats, le Reflector ne fait que scorer, le Curator est le **seul écrivain** et n'applique que des deltas.

Format du playbook ([dépôt officiel](https://github.com/ace-agent/ace)) :

```
## STRATEGIES & INSIGHTS
[str-00001] helpful=5 harmful=0 :: Always verify data types before processing
[str-00002] helpful=3 harmful=1 :: Consider edge cases in financial data
## COMMON MISTAKES TO AVOID
[mis-00004] helpful=6 harmful=0 :: Don't forget timezone conversions
```

Le prompt Curator (version du code, [source](https://github.com/sci-m-wang/OpenCE/blob/6889086f/ace/prompts.py)) :

```
You are the curator of the ACE playbook.
Merge the latest reflection into structured updates.
Only add genuinely new material. Do not regenerate the entire playbook.
Respond with a single valid JSON object only.
Respond with JSON:
{
  "reasoning": "<how you decided on the updates>",
  "operations": [
    {"type": "ADD|UPDATE|TAG|REMOVE", "section": "...", "content": "...",
     "bullet_id": "<optional existing id>",
     "metadata": {"helpful": 1, "harmful": 0}}
  ]
}
If no updates are required, return an empty list for "operations".
```

Et le invariant de code qui garantit l'évolution *incrémentale* :

```python
for delta in keep:
    assert delta.op in {'add','edit','remove'}   # jamais de rewrite global
    playbook = apply_delta(playbook, delta)      # par id
```

**Attention à un détail que `fast_search` a sciemment gommé** : une analyse indépendante du code relève que le schéma du Curator annonce `ADD/UPDATE/MERGE/DELETE/CREATE_META` mais que **le chemin d'écriture réel n'implémente que `ADD`**, les compteurs `helpful/harmful` étant mis à jour séparément par les tags du Reflector ([note d'analyse](https://zby.github.io/commonplace/notes/related-systems/ace/)). Deux implémentations plus complètes existent : [DannyMac180/ACE](https://github.com/DannyMac180/ACE) (ADD + TAG + REMOVE, expose `ace evolve` en CLI/MCP) et [l'implémentation OpenAI Agents SDK](https://github.com/rrahimi-uci/agentic-context-engineering) (163 tests, offline-first). Les [deux](https://github.com/001shahab/Agentic_Context_Engineering) [autres](https://pypi.org/project/agentic-context-engineering/) sont des réimplémentations tierces, pas le code des auteurs.

## 3. Reflexion — la mémoire épisodique minimale

Le plus léger à intégrer : un buffer FIFO de 3 réflexions par défaut, injecté au prochain essai ([implémentation Go](https://pkg.go.dev/github.com/gollem-dev/gollem@v0.26.0/strategy/reflexion)). Le prompt de revue, avec la règle qui évite l'hallucination de leçon ([version complète](https://www.krishnaik.in/ai-tutorials/ai-security/self-reflection-memory)) :

```
You review one finished session of FinCoach, an AI financial advisor.
Judge the assistant on five dimensions: consistency, completeness, compliance,
communication, missed_signal.
Return JSON: {"reflections": [{"dimension": "...",
"severity": "critical|high|medium|low|positive",
"observation": "...", "evidence": "an exact quote from the transcript",
"improvement": "what to do differently next time"}]}
At most 3 reflections, most severe first.
Every reflection needs evidence copied word for word from the transcript.
No evidence, no reflection.
```

Le garde-fou associé est une vérification déterministe (`grounded()` : chaque fragment d'evidence doit se retrouver littéralement dans le transcript), puis les notes ouvertes sont ajoutées comme **second message système** après le prompt principal. C'est le pattern le plus rentable en ratio gain/coût pour un agent de code.

## 4. GEPA — évolution de prompt hors ligne (le seul avec des chiffres solides)

GEPA (ICLR 2026, `dspy.GEPA`) fait muter les instructions par **réflexion sur les traces d'exécution**, avec sélection Pareto ([doc DSPy](https://dspy.ai/api/optimizers/GEPA/overview/)). Cycle : échantillonner des trajectoires → un *reflection LM* (souvent un modèle plus fort) analyse échecs **et** succès → proposer une nouvelle instruction → valider sur un set Pareto → garder ou jeter → éventuellement crossover entre lignées.

Ce qui le distingue d'un simple « self-critique » : la métrique renvoie **un score *et* du texte**, ce qui donne au modèle la raison de l'échec. Les chiffres publiés : jusqu'à ~20 % au-dessus de GRPO avec ~35× moins de rollouts, et sur le cookbook Hugging Face +5,6 pts absolus (52,2 → 57,8 %) sur du raisonnement mathématique ([cookbook](https://huggingface.co/learn/cookbook/dspy_gepa), [retour production](https://decagon.ai/blog/optimizing-gepa-for-production)). C'est de l'optimisation *offline* : rien n'évolue en production, on fige un meilleur prompt — à ne pas confondre avec les trois familles précédentes.

## 5. Hermes — l'évolution exposée en fichiers (le plus auditable)

Le prompt système ne demande pas de « s'améliorer » : il demande d'**écrire des artefacts**. Dans `agent/prompt_builder.py`, le bloc est volontairement court : *« When you work out a non-trivial workflow, record it with skill_manage for future reuse »*, complété par « si un skill chargé manquait des étapes, avait de mauvaises commandes ou des pièges, mets-le à jour avant de finir ». Trois déclencheurs explicites : workflow multi-étapes reproductible, impasse résolue par tâtonnement, correction par l'utilisateur. Deux « nudges » périodiques relaient le prompt (`memory.nudge_interval: 10` tours, `skills.creation_nudge_interval: 15` itérations d'outils). Le tool `skill_manage` expose `create`, `patch` (old_string→new_string, préféré), `patch` avec contenu complet, `delete`, `write_file`, `remove_file` — et le skill est un `SKILL.md` en front-matter YAML, format agentskills.io. Point notable : une formulation plus longue du prompt avait causé des erreurs provider et a été raccourcie — la preuve que ces prompts sont réglés empiriquement.

---

## Ce que je retiendrais si tu dois en implémenter un

1. **Un seul écrivain.** Séparer proposition / évaluation / écriture (ACE) évite qu'un modèle réécrive tout son contexte et s'effondre. C'est le point le plus souvent raté.
2. **Des deltas, pas des réécritures.** Items identifiés + opérations typées, avec invariants vérifiés en code, pas seulement demandés dans le prompt.
3. **Une limite de taille qui force la compression.** Le `chars_limit` de MemGPT et les quotas de blocs de Letta ne sont pas décoratifs : sans plafond, la mémoire croît et devient du bruit.
4. **Une porte de validation.** Le compteur `helpful/harmful` d'ACE et le set Pareto de GEPA servent la même fonction : ne garder une leçon que si elle a été vérifiée. Pour du texte libre, la vérification d'*evidence* littérale de Reflexion est le garde-fou le moins coûteux.
5. **De l'auditabilité.** Format fichier/JSONL versionné + `git diff` sur la mémoire. Un agent qui évolue sans trace est un agent qu'on ne peut pas déboguer — et ACE comme Hermes ont tous deux été rétro-analysés pour des écarts entre ce que le prompt promet et ce que le code fait.

Deux réserves de fond : les gains d'ACE et de GEPA sont mesurés sur des benchmarks précis (AppWorld, finance, math) avec un optimiseur et un eval set propres — rien ne garantit un transfert direct sur ton domaine sans ton propre jeu d'évaluation. Et « évoluer » par réécriture de texte n'est pas de l'apprentissage : il n'y a aucune garantie de non-régression hors du set de validation.




## 6. Ce que la recherche a rapporté : les mécanismes qui font évoluer le logiciel

### A. Hermes Agent Self-Evolution — GEPA appliqué à un agent réel (le plus concret)

C'est le résultat le plus utile de cet appel. Le README (vérifié en direct) décrit un pipeline hors-ligne qui optimise les **artefacts** de l'agent, pas ses poids :

```
Read current skill/prompt/tool ──► Generate eval dataset
                                         │
                                         ▼
GEPA Optimizer ◄── Execution traces      │
      │  ▲                               │
      ▼  │                               ▼
Candidate variants ──► Evaluate ──► Constraint gates
                                         │
                                         ▼
                        Best variant ──► PR against hermes-agent
```

Ce qui **fait évoluer** le logiciel, ce ne sont pas les prompts de l'agent mais les **garde-fous** — c'est la partie à copier :

1. suite de tests complète, `pytest tests/ -q` à 100 %
2. limites de taille : skills ≤ 15 KB, descriptions d'outils ≤ 500 caractères
3. compatibilité de cache : aucune modification en milieu de conversation
4. préservation sémantique : pas de dérive de l'objectif initial
5. **PR humaine, jamais de commit direct**

État réel des phases : **seule la phase 1 (fichiers `SKILL.md`) est implémentée**. Tool descriptions, sections du system prompt et code d'outil sont « planned ». Coût annoncé : 2 à 10 $ par run, zéro GPU, tout par API. C'est la différence de nature avec l'auto-réécriture en production : ici un humain valide, et le diff est le produit.

### B. La correction la plus importante : RBC, ou « ne demandez pas à l'agent de juger sa propre mémoire »

Le papier [arXiv 2610.18427](https://arxiv.org/abs/2610.18427) (RBC, Randomized Block Curation) mesure ce que tout le monde suppose : les systèmes de playbook auto-écrits (ACE, Dynamic Cheatsheet) laissent **l'agent décider** quelles leçons garder. Résultat mesuré : *« la même procédure peut écrire un playbook qui aide, ou un qui tombe jusqu'à 69,6 points sous l'absence de playbook »*.

Sa méthode : regrouper les leçons en blocs assez gros pour déplacer mesurablement le taux de succès, puis **inclure ou exclure chaque bloc au hasard** sur des tâches d'entraînement. L'écart de succès est alors une estimation causale de l'effet du bloc. Il cultive plusieurs playbooks et sert celui — entier ou vide — qui score le mieux sur de nouveaux épisodes.

Chiffres sur 2 systèmes de mémoire × 3 modèles × 3 benchmarks :

| Politique de sélection | Succès moyen |
|---|---|
| RBC (effet mesuré, randomisé) | **66,9** |
| playbook entier (tout garder) | 55,5 |
| aucun playbook | 54,1 |
| jugement de l'agent | 53,8 |

Le jugement de l'agent fait **moins bien que pas de mémoire du tout**. C'est le résultat à retenir de toute cette recherche : le compteur `helpful/harmful` d'ACE et les tags du Curator sont une heuristique non validée ; un A/B test par bloc est la seule mesure défendable.

### C. Letta / MemGPT — la mémoire comme blocs éditables dans le prompt

Architecture en trois étages, confirmée par plusieurs sources indépendantes : **core memory** (blocs texte épinglés dans le system prompt, latence de récupération 0 ms), **recall memory** (historique complet paginé), **archival memory** (vector store interrogé à la demande).

Les outils par lesquels l'agent s'édite lui-même : `core_memory_append`, `core_memory_replace`, `memory_replace`, `memory_rethink`, `archival_memory_insert`, `archival_memory_search`, `conversation_search`. Aucun pipeline externe n'écrit derrière son dos : le modèle appelle l'outil dans sa boucle de raisonnement. Deux limites documentées : la **latence** (chaque écriture est un aller-retour d'inférence supplémentaire) et la **non-déterminisme** des écritures d'un run à l'autre. Letta ajoute des **agents gestionnaires de mémoire en arrière-plan** qui compressent les transcripts dans les blocs du agent principal.

Le levier d'évolution reste le plafond de caractères par bloc : c'est lui qui force la compression. Sans plafond, la mémoire croît et devient du bruit.

### D. Evo-Harness — le vrai apport du papier 2608.15071

Formulation du problème : **online harness learning** — un agent dont les poids sont gelés s'améliore en mettant à jour un « harness » structuré au fil des tâches séquentielles. Point clé, très proche de ton usage : dans un environnement réel, l'agent n'a souvent **qu'un seul essai** par tâche, et cet essai produit un contexte riche mais très bruité, où des leçons générales sont enchevêtrées avec des artefacts spécifiques à la tâche. Le travail consiste donc à **distiller une exécution one-shot en skill réutilisable** (context-to-harness skill compilation), évalué sur 5 benchmarks (TerminalBench2, SWE-bench, CL-Bench, WebArena-Infinity). Code : `A-EVO-Lab/a-evolve`, branche `release/evo-harness`.

C'est la formalisation correcte du problème que tu poses : la difficulté n'est pas d'écrire de la mémoire, c'est de **séparer la leçon du bruit de l'épisode**.

---

## 7. Synthèse actionnable

Si tu construis une mémoire qui évolue, dans cet ordre :

1. **Artefacts en fichiers versionnés** (format `SKILL.md` + front-matter YAML, ou JSONL adressable) — auditables par `git diff`, rollback triviaux. C'est le choix d'Hermes et de Letta-FS.
2. **Un seul écrivain, des deltas typés** (`ADD` / `UPDATE` / `TAG` / `REMOVE` sur des IDs stables), avec l'invariant vérifié **en code**, pas seulement demandé au prompt.
3. **Un plafond de taille par artefact** qui force la compression — c'est un mécanisme, pas une décoration.
4. **Juger par mesure, pas par le modèle** : A/B randomisé par bloc à la RBC. C'est le seul point où les chiffres publiés sont sans ambiguïté, et il contredit la pratique dominante.
5. **Validation humaine sur PR** pour tout ce qui touche au prompt système ou au code. Hermes a explicitement repoussé cette phase à plus tard, et ce n'est pas un hasard.
6. **Ne pas confondre les deux régimes** : GEPA/Hermes évoluent *hors ligne* et figent un meilleur artefact ; Letta/ACE évoluent *en ligne* dans la boucle. Le premier est mesurablement meilleur mais ne s'adapte pas ; le second s'adapte mais peut dégrader (jusqu'à −69,6 pts).

Une réserve honnête : je n'ai pas pu atteindre les textes intégraux des papiers ACE et GEPA dans ce run (quota), donc les prompts exacts du Curator ACE et les chiffres GEPA cités au tour précédent ne sont pas re-vérifiés ici. Les éléments Hermes, Letta et RBC ci-dessus le sont.
