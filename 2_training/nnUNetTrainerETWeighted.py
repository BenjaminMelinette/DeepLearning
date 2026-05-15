import torch
import numpy as np
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper


class nnUNetTrainerETWeighted(nnUNetTrainer):

    CE_CLASS_WEIGHTS = [0.5, 1.0, 1.0, 2.0]

    def _build_loss(self):
        weights = torch.tensor(
            self.CE_CLASS_WEIGHTS, dtype=torch.float32
        ).to(self.device)

        if self.label_manager.has_ignore_label:
            assert self.label_manager.ignore_label == 0
            ce_kwargs = {"ignore_index": 0}
            dc_kwargs = {
                "batch_dice": self.configuration_manager.batch_dice,
                "smooth":     1e-5,
                "do_bg":      False,
                "ddp":        self.is_ddp,
            }
        else:
            ce_kwargs = {}
            dc_kwargs = {
                "batch_dice": self.configuration_manager.batch_dice,
                "smooth":     1e-5,
                "do_bg":      False,
                "ddp":        self.is_ddp,
            }

        ce_kwargs["weight"] = weights

        loss = DC_and_CE_loss(
            dc_kwargs,
            ce_kwargs,
            weight_ce=1,
            weight_dice=1,
            ignore_label=self.label_manager.ignore_label
            if self.label_manager.has_ignore_label else None,
            dice_class=MemoryEfficientSoftDiceLoss,
        )

        deep_supervision_scales = self._get_deep_supervision_scales()
        weights_ds = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
        weights_ds = weights_ds / weights_ds.sum()

        return DeepSupervisionWrapper(loss, weights_ds)
