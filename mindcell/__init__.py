"""MindCell — Single-Sublayer Hyperspherical O(1)-State Language Model."""

from .model import (
    MindCellBlockV72,
    MindCellV72Config,
    MindCellV72LM,
    build_mindcell_v72,
    load_mindcell_checkpoint,
)
from .gdn_transfer import (
    GDN_TIER_BASE_CFG,
    GDN_VARIANT_SPECS,
    GDNTransferBlock,
    GDNTransferConfig,
    GDNTransferLM,
    build_gdn_transfer,
    measure_qk_cosine_layers,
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
    "GDNTransferConfig",
    "GDNTransferBlock",
    "GDNTransferLM",
    "GDN_VARIANT_SPECS",
    "GDN_TIER_BASE_CFG",
    "build_gdn_transfer",
    "measure_qk_cosine_layers",
]
