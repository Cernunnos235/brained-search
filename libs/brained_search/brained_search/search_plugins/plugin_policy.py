"""Small dependency-free policy helpers shared by plugin modules."""

from __future__ import annotations

from typing import Any

PLUGIN_TOOL_PREFIX = "plugin_"
MAX_TEST_DATA_CHARS = 100_000


def clamp_timeout(value: Any, default: float, maximum: float) -> float:
    """Coerce a positive timeout, falling back to ``default`` and capping it."""
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        timeout = float(default)
    if not timeout > 0:
        timeout = float(default)
    return min(timeout, float(maximum))
