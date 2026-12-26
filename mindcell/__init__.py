"""MindCell — Single-Sublayer Hyperspherical O(1)-State Language Model."""

from .model import (
    MindCellBlockV72,
    MindCellV72Config,
    MindCellV72LM,
    build_mindcell_v72,
    load_mindcell_checkpoint,
)

# Clean public aliases (100% identical to internal implementation classes)
MindCellConfig = MindCellV72Config
MindCellBlock = MindCellBlockV72
MindCellLM = MindCellV72LM
build_mindcell = build_mindcell_v72

__all__ = [
    "MindCellConfig",
    "MindCellBlock",
    "MindCellLM",
    "build_mindcell",
    "load_mindcell_checkpoint",
    "MindCellV72Config",
    "MindCellBlockV72",
    "MindCellV72LM",
    "build_mindcell_v72",
]
