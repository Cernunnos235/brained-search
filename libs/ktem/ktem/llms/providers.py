"""Trois fournisseurs « OpenAI compatible API » nommés, pour Resources → LLMs.

Beaucoup de back-ends (vLLM, LiteLLM, LM Studio, gateway interne) exposent
``/v1/chat/completions`` sans être OpenAI. Le menu « LLM providers » n'en
proposait qu'un seul (« OpenAI (API compatible) ») : une installation qui veut
comparer trois back-ends devait réutiliser la même entrée de menu, donc la même
``base_url`` et la même clé, et ses entrées de pool devenaient indistinguables.

Ces trois classes ne changent **rien** au comportement (aucun paramètre ajouté,
même client OpenAI) : elles donnent seulement trois entrées de menu distinctes,
donc trois jeux de ``base_url`` / ``api_key`` / ``model`` dans le même pool.
Le libellé affiché vient de ``ktem.llms.manager.VENDOR_LABELS``.
"""

from kotaemon.llms import ChatOpenAI


class Provider1OpenAICompatibleAPI1(ChatOpenAI):
    """OpenAI-compatible chat model — provider 1."""


class Provider2OpenAICompatibleAPI2(ChatOpenAI):
    """OpenAI-compatible chat model — provider 2."""


class Provider3OpenAICompatibleAPI3(ChatOpenAI):
    """OpenAI-compatible chat model — provider 3."""
