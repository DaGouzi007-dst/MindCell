"""MindCell v7.2 — Single-Sublayer Hyperspherical O(1)-Blackboard Language Model."""

from .model import MindCellBlockV72, MindCellV72Config, MindCellV72LM, build_mindcell_v72

__all__ = [
    "MindCellV72Config",
    "MindCellBlockV72",
    "MindCellV72LM",
    "build_mindcell_v72",
]

# Clean public alias (100% identical to MindCellV72LM)
MindCellLM = MindCellV72LM
