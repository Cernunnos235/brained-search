"""Dependency-free policy shared by all pipeline-plugin execution paths."""

from __future__ import annotations

import threading
from typing import Any

PLUGIN_TOOL_PREFIX = "plugin_"
DEFAULT_PLUGIN_TIMEOUT_S = 10.0
MAX_PLUGIN_TIMEOUT_S = 60.0
MAX_PLUGIN_TOOL_TIMEOUT_S = 30.0
MAX_CONCURRENT_PLUGIN_CALLS = 2
MAX_TEST_DATA_CHARS = 100_000
# Shared across threads, callers, and event loops; never replace with an
# asyncio.Semaphore scoped to a particular loop.
PLUGIN_CALL_GATE = threading.BoundedSemaphore(MAX_CONCURRENT_PLUGIN_CALLS)


def clamp_timeout(value: Any, default: float, maximum: float) -> float:
    """Coerce a positive timeout, falling back to ``default`` and capping it."""
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        timeout = float(default)
    if not timeout > 0:
        timeout = float(default)
    return min(timeout, float(maximum))
