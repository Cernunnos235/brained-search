"""brained_search : moteur de recherche unifié RAG + Web pour Kotaemon.

Paquet isolé du cœur de kotaemon (plus facile à maintenir/fusionner) :
- contrat Pydantic : SearchRequest / SearchResult ;
- orchestrateur async (RAG hybride + SearXNG + sel_LLM + scraping + sum_LLM) ;
- serveur MCP `brained_search` (voir mcp_server).
"""

from .config import BrainedSearchConfig, PROFILES
from .models import (
    Claim,
    Contradiction,
    PartialError,
    Passage,
    SearchOptions,
    SearchRequest,
    SearchResult,
    Trace,
)
from .orchestrator import UnifiedSearchOrchestrator
from .planner import ResearchPlan, plan_research

__all__ = [
    "BrainedSearchConfig",
    "PROFILES",
    "ResearchPlan",
    "plan_research",
    "SearchRequest",
    "SearchOptions",
    "SearchResult",
    "Passage",
    "Claim",
    "Contradiction",
    "PartialError",
    "Trace",
    "UnifiedSearchOrchestrator",
]

__version__ = "0.1.0"
