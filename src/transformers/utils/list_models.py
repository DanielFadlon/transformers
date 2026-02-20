"""Utility to list all registered auto-model mappings."""

from __future__ import annotations

import re

from ..models.auto.modeling_auto import MODEL_MAPPING_NAMES


def list_registered_models(pattern: str | None = None) -> list[dict[str, str]]:
    """Return a list of dicts with ``model_type`` and ``class_name`` for every
    entry in ``MODEL_MAPPING_NAMES``.

    Args:
        pattern: Optional regex to filter model types (case-insensitive).
    """
    regex = re.compile(pattern, re.IGNORECASE) if pattern else None
    results = []
    for model_type, class_name in MODEL_MAPPING_NAMES.items():
        if regex and not regex.search(model_type):
            continue
        results.append({"model_type": model_type, "class_name": class_name})
    return results
