"""Serving package imported by the backend: `from ai_models.serving import load_quoter`."""
from __future__ import annotations


def load_quoter(model_dir, **kwargs):
    """Load an exported model directory (artifacts/models/<name>/) and return a ModelQuoter. Raises on any load problem
    (the backend then falls back to the rule quoter)."""
    from ai_models.serving.quoter import ModelQuoter
    return ModelQuoter(model_dir, **kwargs)


__all__ = ["load_quoter"]
