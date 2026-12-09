"""Baseline registry, classical human-crafted numerical baselines, and unified LadderGP evaluation."""

from .taxonomy import BASELINE_CATALOG, get_catalog_markdown
from .human_crafted import build_all_human_baselines

__all__ = ["BASELINE_CATALOG", "get_catalog_markdown", "build_all_human_baselines"]
