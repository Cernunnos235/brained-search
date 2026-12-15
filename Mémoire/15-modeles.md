# 15 — Modèles utilisés par la mémoire (V1)

Source : `12.md` (feuille de route) et `13-avancement.md` (état du code),
2026-12-10. Aucun modèle nouveau n'est introduit par la fonctionnalité mémoire.

| Usage | Modèle | Pourquoi |
| :-- | :-- | :-- |
| Embeddings de la mémoire de recherche | **le modèle d'embedding par défaut du pool de l'app** : ONNX local `harrier-oss-v1-270m-ONNX` (640 d) | déjà chargé par l'app, local (pas d'appel réseau, pas de coût) ; `13-avancement.md` : « **jamais un second modèle** » — un second modèle = deuxième download, deuxième dimension, vecteurs incompatibles |
| Variante distante (si l'utilisateur a choisi un embedder OpenRouter dans le pool ktem) | celui du pool, tel quel | le pool est la source de vérité ; la mémoire suit le choix existant |
| Serveur MCP autonome (`local_rag.py`) | `BRAINED_EMBED_BASE_URL` / `BRAINED_EMBED_MODEL` — **optionnel** | cohérent avec le RAG autonome existant : hors-ligne ou sans clé → repli **100 % lexical FTS5/BM25**, aucun échec |
| Classement / synthèse (rappel, admission) | **aucun nouveau LLM** : `sum_LLM` et `sel_LLM` du pipeline existant | les souvenirs passent par les mêmes étapes que le web ; l'écriture ne fait que persister des passages déjà produits |
| Calcul de similarité | **NumPy** (dépendance désormais explicite) | scan cosinus des blobs `float32` en mémoire : bibliothèque de calcul, pas un modèle |

Deux règles qui découlent de ces choix :

1. **Embedding facultatif, jamais bloquant.** Pas d'embedder (ou hors-ligne) →
   la mémoire fonctionne en lexical seul dès la première minute ; les vecteurs
   sont rattrapables plus tard (`meta.embed_model` / `embed_dim` /
   `vector_version` tracent le modèle utilisé).
2. **Un seul modèle par base.** Changer d'embedder = changer de dimension :
   d'où le stockage explicite de `embed_model` + `embed_dim` dans la table
   `meta`, et l'absence totale de second modèle dédié à la mémoire.

## Vérifications du 2026-12-10 (variante et moteur d'exécution)

- **Une seule variante téléchargée** : `allow_patterns` ne demande plus
  `onnx/*` (≈2,4 Go, les 5 quantifications) mais `f"{onnx_file}*"` + les petits
  fichiers de jetonisation — variante par défaut **int8**
  (`onnx/model_quantized.onnx`, ~345 Mo).
- **Moteur d'exécution** : l'export harrier exige `onnxruntime>=1.22`
  (`com.microsoft:GatherBlockQuantized` pour int8/q4, `GroupQueryAttention`
  nouvelle signature pour fp32/fp16) ; **1.19.2 ne chargeait aucune variante**.
  Retenu : `onnxruntime>=1.22,<1.24` (1.23.2 = dernière avec roue cp310).
- **Sortie du graphe** : `sentence_embedding` `(batch, 640)` déjà poolé et
  normalisé → `pooling: lasttoken` ne s'applique pas ; `invoke` accepte les
  deux formes. Mesuré : 640 dim, norme 1,0.
