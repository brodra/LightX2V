"""Alias trainer for Ref2VA prompt-cache experiments."""

from lightx2v_train.utils.registry import TRAINER_REGISTER

from .minimax_h3_trainer import MiniMaxH3T2AVDmdTrainer


@TRAINER_REGISTER("minimax_h3_ref2va_dmd")
class MiniMaxH3Ref2VADmdTrainer(MiniMaxH3T2AVDmdTrainer):
    """Temporary Ref2VA alias that reuses the current text-only H3 DMD trainer."""

    trainer_name = "minimax_h3_ref2va_dmd"
    allowed_model_names = {"minimax_h3_ref2va"}