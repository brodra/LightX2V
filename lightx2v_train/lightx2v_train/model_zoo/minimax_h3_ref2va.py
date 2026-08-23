"""Alias model for Ref2VA experiments backed by the current H3 T2AV module."""

from lightx2v_train.utils.registry import MODEL_REGISTER

from .minimax_h3_t2av import MiniMaxH3T2AVModel


@MODEL_REGISTER("minimax_h3_ref2va")
class MiniMaxH3Ref2VAModel(MiniMaxH3T2AVModel):
    """Temporary Ref2VA alias that reuses the existing text-only T2AV model."""
    pass