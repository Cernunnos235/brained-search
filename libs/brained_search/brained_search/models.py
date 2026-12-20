"""Contrat de données de la recherche unifiée (brained_search).

Entrée : :class:`SearchRequest` — brief + 1 à 10 ensembles de mots-clés.
Sortie : :class:`SearchResult` — réponse structurée, extraits sourcés,
citations vérifiées, contradictions, informations manquantes, erreurs
partielles et trace d'exécution.

Les limites de :class:`SearchOptions` valent ``None`` par défaut : elles sont
alors fournies par le **profil** choisi (voir ``config.PROFILES``). Une valeur
explicite (curseur de l'interface, appel MCP) l'emporte toujours sur le
profil — le profil n'est qu'un jeu de valeurs par défaut.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .categories import WebQuery

MAX_KEYWORD_SETS = 10
MAX_TERMS_PER_SET = 8
# SearXNG n'accepte qu'un seul code de langue par requête : une langue demandée
# devient donc une requête (fusionnée ensuite avec les autres). Au-delà de
# trois langues, le coût (requêtes x moteurs) dépasse le gain : la sélection est
# tronquée, et l'interface doit le dire au lieu de laisser croire qu'une
# quatrième langue est interrogée.
MAX_LANGUAGES = 3


def limit_languages(langs: list[str] | None) -> tuple[list[str], str | None]:
    """Tronque une sélection de langues à :data:`MAX_LANGUAGES`.

    Retourne la sélection retenue et, si des langues ont été écartées, le
    message à afficher à l'utilisateur.
    """
    requested = [lang for lang in (langs or []) if lang]
    if len(requested) <= MAX_LANGUAGES:
        return requested, None
    kept = requested[:MAX_LANGUAGES]
    dropped = requested[MAX_LANGUAGES:]
    return kept, (
        f"At most {MAX_LANGUAGES} search languages are used (one SearXNG "
        f"request per language); ignored: {', '.join(dropped)}."
    )


class SearchOptions(BaseModel):
    """Options avancées de recherche.

    Chaque limite à ``None`` prend la valeur du profil de la requête ; toute
    valeur explicite (curseur de l'interface, appel MCP) est prioritaire, y
    compris pour *augmenter* la limite au-delà du profil.
    """

    freshness: Optional[Literal["day", "week", "month", "year"]] = None
    lang: list[str] = Field(
        default_factory=lambda: ["en"],
        description=(
            f"Langues de recherche (défaut : en), au plus {MAX_LANGUAGES} : "
            "une requête SearXNG est émise par langue"
        ),
    )
    max_urls: Optional[int] = Field(
        None,
        ge=1,
        le=50,
        description=(
            "Nombre de pages Web attendues (défaut : profil) ; quelques URL de "
            "réserve sont tentées en plus pour remplacer celles qui échouent"
        ),
    )
    max_passages: Optional[int] = Field(
        None, ge=1, le=200, description="Plafond de passages envoyés à sum_LLM"
    )
    max_tokens: Optional[int] = Field(
        None, ge=1000, description="Plafond approximatif de tokens envoyés à sum_LLM"
    )
    deadline_s: Optional[float] = Field(
        None, gt=0, le=600, description="Délai global max"
    )
    # --- réglages figés jusqu'ici par le seul profil --------------------
    results_per_query: Optional[int] = Field(
        None, ge=1, le=100, description="Résultats demandés par requête SearXNG"
    )
    query_variants: Optional[int] = Field(
        None,
        ge=0,
        le=10,
        description="Nombre de variantes de requêtes générées par sel_LLM",
    )
    rag_top_k: Optional[int] = Field(
        None, ge=1, le=100, description="Passages récupérés par requête RAG"
    )
    second_pass: Optional[bool] = Field(
        None, description="Second tour Web ciblé sur les manques (profil long)"
    )
    # --- scraping / exécution ------------------------------------------
    page_timeout_s: Optional[float] = Field(
        None, gt=0, le=120, description="Délai par page scrapée"
    )
    max_page_bytes: Optional[int] = Field(
        None, ge=10_000, description="Taille max lue par page (octets)"
    )
    passage_chars: Optional[int] = Field(
        None, ge=200, le=8000, description="Longueur cible d'un passage"
    )
    use_jina_fallback: Optional[bool] = Field(
        None,
        description="Repli Jina Reader quand l'extraction locale d'une page "
        "échoue (envoie l'URL à un tiers : à désactiver pour la "
        "confidentialité) ; il ne s'applique qu'aux **pages Web**, jamais aux "
        "documents internes, qui ne passent pas par le scraping",
    )
    jina_api_key: Optional[str] = Field(
        None, description="Clé Jina Reader (défaut : env JINA_API_KEY)"
    )
    max_urls_per_domain: Optional[int] = Field(
        None, ge=1, le=20, description="URL max retenues par domaine"
    )
    max_passages_per_url: Optional[int] = Field(
        None, ge=1, le=50, description="Passages max issus d'une même URL"
    )
    max_passages_per_domain: Optional[int] = Field(
        None, ge=1, le=100, description="Passages max issus d'un même domaine"
    )
    llm1_timeout_s: Optional[float] = Field(None, gt=0, le=600)
    llm2_timeout_s: Optional[float] = Field(None, gt=0, le=600)
    # --- moteurs SearXNG ----------------------------------------------
    engines: Optional[list[str]] = Field(
        None, description="Moteurs SearXNG à interroger (None = réglage du service)"
    )
    categories: list[str] = Field(
        default_factory=list,
        description=(
            "Catégories SearXNG (general, news, science, it, files…). Vide = "
            "catégories par défaut du service ; la liste réelle est fournie "
            "par ``SearXNGProvider.fetch_categories()``."
        ),
    )
    safesearch: Optional[Literal["0", "1", "2"]] = None
    # --- LangSearch : second fournisseur Web, en parallèle de SearXNG ---
    # Ses résultats s'ajoutent à ceux de SearXNG et l'ensemble part en un seul
    # appel de présélection à sel_LLM. Les deux recherches démarrent ensemble :
    # LangSearch n'allonge pas la recherche, il l'élargit.
    langsearch_enabled: Optional[bool] = Field(
        None,
        description="Interroge l'API LangSearch en parallèle de SearXNG "
        "(None = réglage de l'environnement, BRAINED_LANGSEARCH_ENABLED). "
        "Sans clé API, cette recherche est ignorée.",
    )
    langsearch_api_key: Optional[str] = Field(
        None,
        description="Clé API LangSearch (défaut : LANGSEARCH_API_KEY de "
        "l'environnement). Créée sur https://langsearch.com/dashboard",
    )
    langsearch_count: Optional[int] = Field(
        None,
        ge=1,
        le=50,
        description="Résultats demandés par requête LangSearch (1–50, "
        "``count`` de l'API ; défaut : results_per_query)",
    )
    langsearch_freshness: Optional[
        Literal["noLimit", "oneDay", "oneWeek", "oneMonth", "oneYear"]
    ] = Field(
        None,
        description="Fraîcheur LangSearch (préréglage de l'API) ; None = "
        "celle de la requête (Recency)",
    )
    langsearch_text_max_chars: Optional[int] = Field(
        None,
        ge=0,
        le=20000,
        description="0 = extraits de l'API ; > 0 = texte des pages "
        "(``contents.text.maxCharacters``), tronqué avant sel_LLM",
    )
    langsearch_timeout_s: Optional[float] = Field(
        None,
        gt=0,
        le=120,
        description="Délai de l'appel LangSearch (défaut : "
        "BRAINED_LANGSEARCH_TIMEOUT_S, 10 s)",
    )
    # --- AnySearch : fournisseur Web à 17 domaines, quota gratuit illimité ---
    # Interrogé sur **tous** les ensembles de mots-clés : son quota gratuit
    # (1 000 recherches par jour) est traité comme illimité, comme LangSearch.
    # Le domaine interrogé suit la catégorie de recherche.
    anysearch_enabled: Optional[bool] = Field(
        None,
        description="Interroge l'API AnySearch pour chaque ensemble de "
        "mots-clés (None = réglage de l'environnement, "
        "BRAINED_ANYSEARCH_ENABLED). Sans clé, il est ignoré.",
    )
    anysearch_api_key: Optional[str] = Field(
        None,
        description="Clé API AnySearch (défaut : BRAINED_ANYSEARCH_API_KEY de "
        "l'environnement). Gratuite, 1 000 recherches par jour ; créée sur "
        "https://www.anysearch.com/console/api-keys",
    )
    parallel_enabled: Optional[bool] = Field(
        None,
        description="Interroge Parallel, l'index Web sans clé ni quota (MCP "
        "public `web_search`), en un appel par recherche : avec synthèse ses "
        "extraits sont des passages de sum_LLM (hors sel_LLM et hors scraping), "
        "sans synthèse ils sortent dans `parallel_results`. None = réglage de "
        "l'environnement, BRAINED_PARALLEL_ENABLED.",
    )
    anysearch_tag: Optional[str] = Field(
        None,
        description="Domaine AnySearch imposé pour cette recherche, sous la "
        "forme d'un tag ``domaine.sous_domaine`` (``code.qa``, "
        "``academic.paper``…). None = celui de la catégorie de recherche "
        "(``categories.ANYSEARCH_CATEGORY_TAGS``) ; ``general`` = recherche "
        "générale, sans tag.",
    )
    anysearch_params: Optional[dict] = Field(
        None,
        description="Paramètres obligatoires du tag AnySearch de cette "
        'recherche (``{"target": "198.51.100.7"}`` pour '
        "``cybersecurity.threat_intel``). None = ceux de la catégorie, remplis "
        "par les mots-clés (``categories.ANYSEARCH_CATEGORY_PARAMS``).",
    )
    anysearch_timeout_s: Optional[float] = Field(
        None,
        gt=0,
        le=120,
        description="Délai de l'appel AnySearch (défaut : "
        "BRAINED_ANYSEARCH_TIMEOUT_S, 10 s)",
    )
    # --- Usage des fournisseurs à quota (seul réglage du quota) ---
    # ``light`` : le quota du compte est loin d'être atteint, donc le
    # fournisseur à quota est sollicité sur toutes les recherches, tous les
    # ensembles de mots-clés compris. ``frequent`` : il n'est sollicité que sur
    # les recherches où il apporte ce que le reste n'apporte pas (vue
    # verticale, localisation, moteur gratuit muet ou faible), au plus un appel
    # par recherche.
    quota_mode: Optional[str] = Field(
        None,
        description="Usage des fournisseurs à quota : 'light' (défaut, sollicités "
        "sur toutes les recherches) ou 'frequent' (seulement quand ils sont "
        "très pertinents). None = réglage de l'environnement, "
        "BRAINED_QUOTA_MODE.",
    )
    # --- Registre d'autorité (sources officielles, par pays) ---
    # ``registry`` : les domaines officiels, institutionnels et de référence du
    # pays passent devant à qualité comparable ; ``weighted`` : quatre leviers
    # de classement les favorisent franchement ; ``off`` : rien n'est pondéré.
    authority_mode: Optional[str] = Field(
        None,
        description="Poids du registre d'autorité : 'registry' (défaut, "
        "favorise légèrement les sources officielles du pays), 'weighted' "
        "(quatre leviers de classement) ou 'off' (aucune pondération). None = "
        "réglage de l'environnement, BRAINED_AUTHORITY_MODE.",
    )
    authority_country: Optional[str] = Field(
        None,
        description="Pays du registre d'autorité (fr, be, ch, ca, uk, us, de, "
        "es, it, pt, nl) ; 'auto' (défaut) le déduit de la langue de la "
        "requête, puis du domaine de la page. L'entrée internationale s'applique "
        "toujours. None = BRAINED_AUTHORITY_COUNTRY.",
    )
    paid_web: Optional[bool] = Field(
        None,
        description="Autorise les fournisseurs Web à quota (Decodo, ReefAPI, "
        "brightdata/Baidu) pendant cette recherche : False = SearXNG et "
        "LangSearch seuls. None = selon le réglage d'usage (BRAINED_QUOTA_MODE). "
        "Le second tour du mode 'frequent' le met à False.",
    )
    # --- Bright Data SERP API : le canal chinois (Baidu, 4.md §4.26) ---
    # Il ne sert que l'ensemble de mots-clés en chinois d'une catégorie
    # technique ou scientifique ; le SERP Google du créneau est chez Decodo.
    brightdata_enabled: Optional[bool] = Field(
        None,
        description="Interroge le SERP Baidu de Bright Data pour l'ensemble de "
        "mots-clés en chinois d'une catégorie technique ou scientifique (None = "
        "réglage de l'environnement, BRAINED_BRIGHTDATA_ENABLED). Sans clé ni "
        "zone, cette recherche est ignorée.",
    )
    brightdata_api_key: Optional[str] = Field(
        None,
        description="Clé API Bright Data (défaut : BRAINED_BRIGHTDATA_API_KEY "
        "de l'environnement)",
    )
    brightdata_zone: Optional[str] = Field(
        None,
        description="Zone SERP ouverte dans la console Bright Data (elle ouvre "
        "le moteur Baidu ; défaut : BRAINED_BRIGHTDATA_ZONE)",
    )
    brightdata_timeout_s: Optional[float] = Field(
        None,
        gt=0,
        le=120,
        description="Délai de l'appel SERP (défaut : "
        "BRAINED_BRIGHTDATA_TIMEOUT_S, 8 s)",
    )
    # --- ReefAPI : second fournisseur Web à quota, même créneau ---
    # Il ne sert que si Bright Data n'est pas configuré (même ensemble de
    # mots-clés) et consomme le quota du compte de la même façon.
    reefapi_enabled: Optional[bool] = Field(
        None,
        description="Interroge ReefAPI pour le premier ensemble de mots-clés "
        "quand Bright Data n'est pas configuré (None = réglage de "
        "l'environnement, BRAINED_REEFAPI_ENABLED). Sans clé, cette recherche "
        "est ignorée.",
    )
    reefapi_api_key: Optional[str] = Field(
        None,
        description="Clé API ReefAPI (défaut : BRAINED_REEFAPI_API_KEY de "
        "l'environnement)",
    )
    reefapi_engine: Optional[str] = Field(
        None,
        description="Moteur ReefAPI : bing (défaut, 1 crédit) ou brave "
        "(2 crédits) ; None = BRAINED_REEFAPI_ENGINE",
    )
    reefapi_timeout_s: Optional[float] = Field(
        None,
        gt=0,
        le=120,
        description="Délai de l'appel ReefAPI (défaut : "
        "BRAINED_REEFAPI_TIMEOUT_S, 8 s)",
    )
    # --- Decodo « search » : le SERP Google en-US du créneau payant (§4.26) ---
    # Il remplace le SERP Google de Bright Data sur le **premier** ensemble de
    # mots-clés (ou tous, en usage ``light``) ; chaque appel réussi est facturé.
    decodo_enabled: Optional[bool] = Field(
        None,
        description="Interroge le SERP Google (américain, anglais) de Decodo "
        "pour le premier ensemble de mots-clés (None = réglage de "
        "l'environnement, BRAINED_DECODO_ENABLED). Sans clé API, cette "
        "recherche est ignorée.",
    )
    decodo_api_key: Optional[str] = Field(
        None,
        description="Clé API Decodo (défaut : DECODO_API_KEY ou DECODO de "
        "l'environnement)",
    )
    decodo_timeout_s: Optional[float] = Field(
        None,
        gt=0,
        le=120,
        description="Délai de l'appel Decodo (défaut : "
        "BRAINED_DECODO_TIMEOUT_S, 10 s)",
    )
    # --- Keenable : l'index Web du même créneau, gratuit sans clé (§4.39) ---
    # Il sert le premier ensemble (ou tous, en usage ``light``) et relaie les
    # pannes de Decodo et ReefAPI. Sans clé, l'appel est gratuit et limité par
    # adresse IP : c'est le fournisseur à quota qui fonctionne sans rien
    # configurer.
    keenable_enabled: Optional[bool] = Field(
        None,
        description="Interroge l'index Web de Keenable sur le créneau à quota "
        "(None = réglage de l'environnement, BRAINED_KEENABLE_ENABLED). Sans "
        "clé API, l'appel reste gratuit (limité par adresse IP).",
    )
    keenable_api_key: Optional[str] = Field(
        None,
        description="Clé API Keenable, facultative (défaut : KEENABLE_API_KEY "
        "ou KEENABLE de l'environnement) ; avec une clé, chaque appel réussi "
        "est facturé au crédit.",
    )
    keenable_timeout_s: Optional[float] = Field(
        None,
        gt=0,
        le=120,
        description="Délai de l'appel Keenable (défaut : "
        "BRAINED_KEENABLE_TIMEOUT_S, 10 s)",
    )
    # --- SerpApi : conservé mais hors routage (§4.26) ---
    # Il assurait le canal chinois ; Bright Data le remplace et SerpApi attend
    # son « autre chose ». Aucune catégorie ne le sollicite, et son activation
    # par défaut est passée à ``false``.
    serpapi_enabled: Optional[bool] = Field(
        None,
        description="Interroge SerpApi (désactivé par défaut depuis 4.md §4.26 : "
        "il est conservé pour un autre usage, plus aucun canal ne le sollicite). "
        "None = réglage de l'environnement, BRAINED_SERPAPI_ENABLED.",
    )
    serpapi_api_key: Optional[str] = Field(
        None,
        description="Clé API SerpApi (défaut : SERPAPI_API_KEY de " "l'environnement)",
    )
    serpapi_engine: Optional[str] = Field(
        None,
        description="Moteur SerpApi : baidu (défaut, canal chinois) ; "
        "None = BRAINED_SERPAPI_ENGINE",
    )
    serpapi_timeout_s: Optional[float] = Field(
        None,
        gt=0,
        le=120,
        description="Délai de l'appel SerpApi (défaut : "
        "BRAINED_SERPAPI_TIMEOUT_S, 15 s)",
    )
    # --- divers --------------------------------------------------------
    include_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)
    output: Literal["synthesis", "extracts"] = "synthesis"
    verify_citations: bool = Field(
        True,
        description="Vérifie lexicalement chaque affirmation dans les passages "
        "cités (gratuit, sans LLM)",
    )
    semantic_verify: bool = Field(
        False,
        description="Vérification sémantique par LLM juge (claim_verifier) des "
        "affirmations que le test lexical ne confirme pas — rattrape les "
        "paraphrases correctes que le mode strict aurait écartées "
        "(désactivé par défaut)",
    )
    strict_citations: bool = Field(
        False,
        description="En mode strict, une affirmation sans passage vérifié est "
        "déplacée dans 'missing' (désactivé par défaut)",
    )
    respect_robots: bool = True
    use_llm2: bool = Field(True, description="Active la présélection d'URL par sel_LLM")
    llm2_size: Optional[Literal["little", "medium"]] = Field(
        None,
        description=(
            "Taille du modèle de présélection : ``little`` (défaut) envoie "
            "4 × k candidats, ``medium`` 7 × k, où k = pages lues + réserve, et "
            "relève de moitié les plafonds par fournisseur du plan de la "
            "catégorie ``general`` (le nombre d'URL lues ne change pas)"
        ),
    )
    # --- réglages d'appel de sel_LLM (presets de l'onglet) --------------
    llm2_system_prompt: Optional[str] = Field(
        None,
        description=(
            "Instructions placées devant le prompt de présélection de "
            "sel_LLM (None : celles de la configuration). Elles ne remplacent "
            "pas le prompt : le modèle doit toujours rendre le JSON attendu"
        ),
    )
    llm2_reasoning: Optional[str] = Field(
        None,
        description=(
            "Niveau de raisonnement demandé à sel_LLM (``low``, ``medium``, "
            "``high``…), transmis tel quel au fournisseur ; None ou vide : "
            "aucun réglage de raisonnement n'est envoyé"
        ),
    )
    llm2_max_input_tokens: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "Plafond approximatif de tokens d'entrée du prompt de "
            "présélection : au-delà, les derniers candidats sont retirés du "
            "prompt (0 : aucun plafond)"
        ),
    )
    llm2_max_output_tokens: Optional[int] = Field(
        None,
        ge=0,
        description=(
            "Plafond de tokens de sortie de sel_LLM, envoyé au fournisseur à "
            "chaque appel (0 : valeur du modèle)"
        ),
    )
    llm2_temperature: Optional[float] = Field(
        None,
        ge=0,
        le=2,
        description=(
            "Température de l'appel de **présélection** de sel_LLM seulement, "
            "envoyée telles quelles au fournisseur ; None : aucun réglage "
            "envoyé, 0 : réponse déterministe"
        ),
    )
    use_cache: bool = Field(
        True, description="Réutilise les caches de recherche et de pages"
    )
    use_reranker: bool = Field(
        False,
        description="Active le reranking cross-encoder (désactivé par défaut : "
        "les passages restent triés par fusion RRF puis score BM25)",
    )
    reranker_name: Optional[str] = Field(
        None,
        description="Reranker à utiliser quand ``use_reranker`` est vrai "
        "(None = reranker par défaut de la configuration)",
    )

    @field_validator("categories")
    @classmethod
    def _normalize_categories(cls, v):
        """Normalise la sélection de catégories SearXNG.

        Tolère plusieurs valeurs dans une seule chaîne (``"news,science"``,
        utile depuis un appel MCP), la casse et les espaces superflus, et
        déduplique. Les noms à espace interne (``"social media"``) sont
        conservés.
        """
        out: list[str] = []
        for item in v or []:
            for part in str(item).split(","):
                part = " ".join(part.split()).lower()
                if part and part not in out:
                    out.append(part)
        return out


class LLMFallback(BaseModel):
    """Repli de LLM : fournisseur + nom précis du modèle.

    ``provider`` reste une chaîne libre : c'est l'application (ktem) qui sait
    construire un client pour chaque fournisseur (openrouter, llmgateway,
    ollama, openai…). Un modèle vide ne crée aucun repli.
    """

    provider: str = Field(
        "", description="Fournisseur du modèle de repli (openrouter, llmgateway…)"
    )
    model: str = Field("", description="Nom précis du modèle de repli")


def _default_sources() -> list[Literal["rag", "web"]]:
    """Sections interrogées par défaut : documents internes puis Web."""
    return ["rag", "web"]


class SearchRequest(BaseModel):
    """Demande de recherche unifiée."""

    brief: str = Field(
        ...,
        min_length=10,
        description=(
            "Brief en langage naturel : informations recherchées, usage prévu, "
            "critères de pertinence (actualité, fiabilité, détail, sources "
            "privilégiées, exclusions)"
        ),
    )
    # Structured groups are used by MCP web tools. Plain string lists remain
    # supported by the GUI/chat and by non-MCP integrations.
    web_queries: list[WebQuery] = Field(default_factory=list)
    keyword_sets: list[list[str]] = Field(
        ...,
        description=(
            "1 à 10 ensembles de mots-clés (aspects, synonymes, variantes "
            "linguistiques) utilisés pour la recherche Web et RAG. Un terme "
            "contenant une espace reste une expression, transmise telle quelle "
            "(sans guillemets ajoutés)."
        ),
    )
    collections: list[str] = Field(
        default_factory=list,
        description="Collections documentaires (index) autorisées ; vide = toutes",
    )
    sources: list[Literal["rag", "web"]] = Field(default_factory=_default_sources)
    # clé de ``config.PROFILES``, ou nom de l'outil MCP équivalent (cf.
    # ``config.PROFILE_TOOLS``) : l'interface envoie le nom de l'outil. Le
    # profil ``extended`` s'appelait ``deep`` puis ``long`` : les anciens noms
    # restent admis et sont traduits par ``config.resolve_profile`` (l'outil
    # ``deep_brained_search``, lui, garde son nom).
    profile: Literal[
        "fast",
        "balanced",
        "extended",
        "deep",
        "long",
        "fast_search",
        "brained_search",
        "deep_brained_search",
    ] = "balanced"
    # noms de LLM du pool ktem à utiliser pour cette requête (None = défaut
    # de l'orchestrateur / env BRAINED_LLM1_NAME, BRAINED_LLM2_NAME)
    llm1_name: Optional[str] = None
    llm2_name: Optional[str] = None
    # replis essayés dans l'ordre si le modèle demandé est en échec
    llm1_fallbacks: list[LLMFallback] = Field(default_factory=list)
    llm2_fallbacks: list[LLMFallback] = Field(default_factory=list)
    options: SearchOptions = Field(default_factory=SearchOptions)

    @field_validator("web_queries")
    @classmethod
    def _check_web_queries(cls, value):
        if len(value) > MAX_KEYWORD_SETS:
            raise ValueError(f"At most {MAX_KEYWORD_SETS} keyword sets are accepted")
        return value

    @field_validator("keyword_sets")
    @classmethod
    def _check_keyword_sets(cls, v):
        if not (1 <= len(v) <= MAX_KEYWORD_SETS):
            raise ValueError(
                f"keyword_sets: 1 à {MAX_KEYWORD_SETS} ensembles requis, reçu {len(v)}"
            )
        for i, terms in enumerate(v):
            terms = [t.strip() for t in terms if t and t.strip()]
            if not (1 <= len(terms) <= MAX_TERMS_PER_SET):
                raise ValueError(
                    f"keyword_sets[{i}]: 1 à {MAX_TERMS_PER_SET} termes requis"
                )
            v[i] = terms
        return v

    @field_validator("sources")
    @classmethod
    def _check_sources(cls, v):
        if not v:
            raise ValueError("sources: au moins 'rag' ou 'web' requis")
        return v

    def queries(self) -> list[str]:
        """Requêtes exécutées : un ensemble de mots-clés = une requête.

        Les termes partent tels quels : une expression de plusieurs mots n'est
        **plus** mise entre guillemets d'office. Les guillemets transforment la
        requête en correspondance exacte chez la plupart des moteurs, ce qui
        restreignait beaucoup les résultats ; seuls les guillemets saisis par
        l'appelant sont transmis.
        """
        if self.web_queries:
            return [item.query for item in self.web_queries]
        return [" ".join(terms) for terms in self.keyword_sets]

    def query_hint(self) -> str:
        """Texte servant de requête au reranking : brief + mots-clés.

        Le brief seul décrit l'*intention* mais pas le vocabulaire réellement
        présent dans les pages ; les mots-clés seuls perdent les critères.
        """
        keywords = " ".join(t for terms in self.keyword_sets for t in terms)
        return f"{self.brief}\n{keywords}".strip()


class Claim(BaseModel):
    """Une affirmation retenue, rattachée à ses passages sources."""

    text: str
    type: Literal["fact", "opinion", "contradiction"] = "fact"
    confidence: Literal["high", "medium", "low"] = "medium"
    evidence: list[str] = Field(
        default_factory=list, description="ids des passages qui étayent l'affirmation"
    )
    verified: bool = Field(
        False, description="au moins une citation vérifiée dans la source"
    )
    verification: Literal[
        "not_checked", "uncheckable", "unverified", "verified"
    ] = Field(
        "not_checked",
        description=(
            "not_checked = vérification non demandée ; uncheckable = aucune "
            "preuve citée exploitable ; unverified = contrôle effectué mais "
            "source insuffisante ; verified = toutes les phrases probantes "
            "sont étayées"
        ),
    )


class Passage(BaseModel):
    """Un extrait source (RAG, Web, ou contenu fourni par un plugin de pipeline).

    Un passage ``plugin`` est du **contenu externe non fiable** : il vient d'un
    plugin de pipeline (cible ``llm1``), n'a pas été sélectionné par sel_LLM ni
    scrapé par le pipeline, et son ``text`` est conservé en entier parce que la
    vérification des citations le relit. Il est confiné comme une source Web
    (balise ``<web_source plugin="…">``) et n'est jamais traité comme un
    document interne (``rag_source``).
    """

    id: str
    kind: Literal["rag", "web", "plugin"] = Field(
        description=(
            "origine du passage : ``rag`` (document interne), ``web`` (page "
            "publique scrapée) ou ``plugin`` (contenu externe non fiable fourni "
            "par un plugin de pipeline, gardé en texte complet pour la "
            "vérification des citations)"
        ),
    )
    text: str = Field(description="texte du passage (citation possible)")
    quote: str = Field(default="", description="extrait exact retenu pour citation")
    source: str = Field(description="fichier/page (RAG) ou URL (Web)")
    url: Optional[str] = None
    title: Optional[str] = None
    date: Optional[str] = None
    date_source: Optional[Literal["page", "engine", "none"]] = Field(
        None,
        description=(
            "origine de ``date`` pour une page Web : ``page`` (date lue par le "
            "scraper), ``engine`` (date du moteur de recherche seulement) ou "
            "``none`` (aucune date)"
        ),
    )
    page_label: Optional[str] = None
    score: float = 0.0
    rerank_score: float = 0.0
    verified: Optional[bool] = Field(
        None,
        description=(
            "``true`` : au moins une affirmation **vérifiée** s'appuie sur ce "
            "passage ; ``false`` : le contrôle a eu lieu et n'a retenu aucune "
            "affirmation vérifiée pour lui ; ``null`` : aucun contrôle n'a été "
            "demandé (recherche sans synthèse — ``fast_search``, "
            "``research_raw``), donc rien n'est affirmé sur ce passage"
        ),
    )
    metadata: dict = Field(default_factory=dict)


class Contradiction(BaseModel):
    claim: str
    for_ids: list[str] = Field(default_factory=list)
    against_ids: list[str] = Field(default_factory=list)


class PartialError(BaseModel):
    stage: str = Field(description="rag|web_search|url_select|scrape|synthesis")
    target: str = ""
    error: str
    code: Optional[str] = None


class Trace(BaseModel):
    queries: list[str] = Field(default_factory=list)
    providers: list[str] = Field(
        default_factory=list,
        description=(
            "fournisseurs Web réellement interrogés (searxng, langsearch, "
            "brightdata, reefapi, serpapi — ce dernier étant le canal chinois, "
            "seulement pour un ensemble en chinois d'une catégorie technique)"
        ),
    )
    urls_selected: list[str] = Field(default_factory=list)
    urls_reserve: list[str] = Field(
        default_factory=list,
        description="URL de réserve scrapées pour remplacer des pages en échec",
    )
    urls_rejected: list[dict] = Field(
        default_factory=list,
        description=(
            "URL écartées par la présélection, une entrée par URL "
            "(``{'url': …, 'reason': …}``) ; :func:`rejection_reasons` les "
            "regroupe par raison"
        ),
    )
    selection: dict = Field(
        default_factory=dict,
        description=(
            "route de la présélection — ``route`` : ``llm`` (sel_LLM a rempli "
            "le quota), ``llm+rules`` (complétée par les règles) ou ``rules`` "
            "(aucun modèle interrogé) ; ``used_fallback`` ; ``timeout_s`` : "
            "délai effectivement accordé à sel_LLM. Vide = présélection non "
            "exécutée (RAG seul, second tour)"
        ),
    )
    pages_failed: list[dict] = Field(default_factory=list)
    engines_failed: list[dict] = Field(
        default_factory=list,
        description=(
            "moteurs de la métarecherche que l'instance a signalés en échec "
            "(``{'engine': 'arxiv', 'reason': 'HTTP error 403 …'}``) ; une "
            "recherche peut revenir vide pour cette seule raison"
        ),
    )
    duration_s: float = 0.0
    tokens: dict = Field(default_factory=dict)
    stages: dict = Field(
        default_factory=dict, description="durée par étape en secondes"
    )
    memory: dict = Field(
        default_factory=dict,
        description=(
            "ce que la mémoire de recherche a apporté et coûté : rappel "
            "(``hits``, ``recall_ms``), court-circuit de scraping "
            "(``urls_from_memory``), impasses évitées (``impasses_skipped``) "
            "et écriture après réponse (``wrote``). Vide = mémoire désactivée "
            "ou silencieuse (fail-open)"
        ),
    )
    date_filter: dict = Field(
        default_factory=dict,
        description=(
            "filtre de période avant la fusion RRF : hits écartés "
            "(``dropped``), hits sans date gardés (``unknown_kept``) et "
            "détail par groupe (``by_group``). Vide = aucun filtrage"
        ),
    )


def rejection_reasons(rejected: list[dict]) -> dict[str, int]:
    """Histogramme des raisons de rejet d'une présélection (raison → nombre).

    ``Trace.urls_rejected`` garde une entrée **par URL** : lisible à l'écran
    pour trois rejets, illisible quand dix-huit URL tombent sur le même quota
    de domaine. Le regroupement par raison est ce qu'on lit réellement — dans
    la trace, dans le journal et dans l'onglet — et c'est lui qui dit *pourquoi*
    une recherche a retenu deux pages sur dix-neuf.
    """
    counts: dict[str, int] = {}
    for item in rejected or []:
        reason = " ".join(str((item or {}).get("reason") or "").split())
        key = reason or "sans raison"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


class SearchResult(BaseModel):
    """Réponse structurée de la recherche unifiée."""

    search_id: str = Field(
        "", description="identifiant de la recherche (sert à get_source, MCP)"
    )
    answer: str = ""
    claims: list[Claim] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    missing: list[str] = Field(
        default_factory=list,
        description="informations manquantes, incertaines ou non confirmées",
    )
    partial_errors: list[PartialError] = Field(default_factory=list)
    plugin_results: dict[str, dict] = Field(
        default_factory=dict,
        description=(
            "sortie brute des plugins de pipeline de cible ``output``, indexée "
            "par nom de plugin : données du plugin, **non synthétisées** et "
            "**sans citation vérifiée**. ``answer`` et ``claims`` ne les "
            "incorporent jamais ; c'est à l'appelant de les présenter comme "
            "telles"
        ),
    )
    parallel_results: dict = Field(
        default_factory=dict,
        description=(
            "extraits du fournisseur Parallel pour une recherche **sans "
            "synthèse** (profil ``fast``, sortie « extraits ») : "
            "``{title, summary, items}``, rendus **à côté** de la réponse, "
            "jamais mêlés aux passages ni filtrés par le plafond. Vide dès "
            "qu'une synthèse suit : les extraits sont alors des passages "
            "``web`` versés au corpus de sum_LLM (4.md §4.43)"
        ),
    )
    trace: Trace = Field(default_factory=Trace)
    request: Optional[dict] = Field(
        None, description="écho de la demande (sans le brief complet)"
    )
