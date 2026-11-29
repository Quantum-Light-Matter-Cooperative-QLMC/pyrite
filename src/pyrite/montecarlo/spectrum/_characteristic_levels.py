"""Resolve grouped xraydb level labels without loading atomic data."""

import re


def _expand_levels(level: str) -> tuple[str, ...]:
    """Split an xraydb grouped level such as ``M4,5`` into its subshells."""
    if "," not in level:
        return (level,)
    first, *rest = level.split(",")
    prefix_match = re.match(r"[A-Z]+", first)
    if prefix_match is None:
        return (level,)
    prefix = prefix_match.group(0)
    return (first, *(f"{prefix}{suffix}" for suffix in rest))
