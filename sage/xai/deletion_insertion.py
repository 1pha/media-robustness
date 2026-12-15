import os
from pathlib import Path
from typing import Dict
import json

import numpy as np
import torch
from torch import nn
import omegaconf

import sage
from . import trainer

logger = sage.utils.get_logger(name=__name__)


class DeletionInsertion3D:
    def __init__(self, model, device=None, is_cls=False, compute_deletion=True, compute_insertion=True):
        if not (compute_deletion or compute_insertion):
            raise ValueError("At least one of compute_deletion or compute_insertion must be True.")
        self.model = model
        self.device = next(model.parameters()).device if device is None else device
        self.is_cls = is_cls
        self.compute_deletion = compute_deletion
        self.compute_insertion = compute_insertion

    def evaluate(self, volume: torch.Tensor, explanation: torch.Tensor, is_cls: bool = False,
                 save_memory: bool = True,
                 limit_samples: int = 20, batch_size: int = None):
        """
        Args:
            volume: np.ndarray, shape (1, 1, H, W, D)
            explanation: np.ndarray, shape (1, 1, H, W, D)
        """
        while explanation.ndim < 5:
            explanation = explanation.unsqueeze(dim=0)

        assert explanation.shape == volume.shape, "Explanation and volume spatial shape mismatch"
        if is_cls is None:
            is_cls = self.is_cls

        results = {}

        flat_expl = explanation.flatten()
        # From large to small (100 -> 0)
        percentiles = [torch.quantile(input=flat_expl, q=(1 - (1 / limit_samples) * i))\
            for i in range(limit_samples)]

        if self.compute_deletion:
            deletion_volumes = [volume.clone()]
            fudged = volume.clone()
            for p in percentiles:
                # starting from high explanation``
                mask = explanation > p
                temp = fudged.clone()
                temp[mask] = 0
                deletion_volumes.append(temp)
            deletion_batch = torch.concatenate(deletion_volumes, axis=0)  # shape (N, 1, H, W, D)
            results['deletion_images'] = deletion_batch
            results['deletion_score'], results['deletion_preds'] = self._compute_score(deletion_batch,
                                                                                       batch_size,
                                                                                       is_cls=is_cls,
                                                                                       mode='del')
            if save_memory:
                del results["deletion_images"]

        if self.compute_insertion:
            insertion_volumes = []
            fudged = torch.zeros_like(volume)
            for p in percentiles:
                mask = explanation > p
                temp = fudged.clone()
                temp[mask] = volume[mask]
                insertion_volumes.append(temp)
            insertion_volumes.append(volume.clone())  # final step: full image
            insertion_batch = torch.concatenate(insertion_volumes, axis=0)  # shape (N, 1, H, W, D)
            results['insertion_images'] = insertion_batch
            results['insertion_score'], results['insertion_preds'] = self._compute_score(insertion_batch,
                                                                                         batch_size,
                                                                                         is_cls=is_cls,
                                                                                         mode='ins')
            if save_memory:
                del results["insertion_images"]

        return results

    def _compute_score(self, batch, batch_size, is_cls, mode):
        """
        batch: torch.Tensor, shape (N, 1, H, W, D)
        """
        batch = batch.to(self.device)
        if batch_size is None:
            probas = self.model(batch)
        else:
            probas = []
            for i in range(0, batch.shape[0], batch_size):
                probas.append(self.model(batch[i:i + batch_size]))
            probas = torch.concatenate(probas, dim=0)
        
        if is_cls:
            probas = torch.nn.Sigmoid()(probas)
        baseline = probas[0 if mode == "del" else 1]
        diffs = torch.abs(probas - baseline).flatten()
        x = torch.linspace(0, 1, steps=len(diffs)).to(self.device)
        auc_score = torch.trapz(diffs, x)
        return auc_score, probas


class DIModule(trainer.XPLModule):
    def __init__(self,
                 model: nn.Module,
                 train_loader: torch.utils.data.DataLoader,
                 valid_loader: torch.utils.data.DataLoader,
                 optimizer: omegaconf.DictConfig,
                 metrics: dict,
                 ### Additional Arguments ###
                 target_layer_index: int = -2,
                 top_k_percentile: float = 0.95,
                 xai_method: str = "gbp",
                 baseline: bool = False,
                 atlas: str = "dkt",
                 xai_init_kwarg: dict = None,
                 xai_call_kwarg: dict = None,
                 is_cls: bool = False,
                 ############################
                 test_loader: torch.utils.data.DataLoader = None,
                 predict_loader: torch.utils.data.DataLoader = None,
                 log_train_metrics: bool = False,
                 manual_lr: bool = False,
                 augmentation: omegaconf.DictConfig = None,
                 scheduler: omegaconf.DictConfig = None,
                 load_model_ckpt: str = None,
                 load_from_checkpoint: str = None,
                 separate_lr: dict = None,
                 save_dir: Path = None):
        super().__init__(model=model,
                         train_loader=train_loader,
                         valid_loader=valid_loader,
                         optimizer=optimizer,
                         metrics=metrics,
                         target_layer_index=target_layer_index,
                         top_k_percentile=top_k_percentile,
                         xai_method=xai_method,
                         baseline=baseline,
                         atlas=atlas,
                         xai_init_kwarg=xai_init_kwarg,
                         xai_call_kwarg=xai_call_kwarg,
                         is_cls=is_cls,
                         test_loader=test_loader,
                         predict_loader=predict_loader,
                         log_train_metrics=log_train_metrics,
                         manual_lr=manual_lr,
                         augmentation=augmentation,
                         scheduler=scheduler,
                         load_model_ckpt=load_model_ckpt,
                         load_from_checkpoint=load_from_checkpoint,
                         separate_lr=separate_lr,
                         save_dir=save_dir)
        self.deletion_scores = []
        self.deletion_preds = []
        self.insertion_scores = []
        self.insertion_preds = []
        
        
    def forward(self, batch: dict, mode: str = "test") -> Dict[str, torch.Tensor | dict]:
        aug = getattr(self, f"{'train' if mode == 'train' else 'valid'}_transforms")
        brain = aug(batch["brain"]) # (B, C, H, W, D)

        pred_label = None
        attr: torch.Tensor = self.attribute(brain=brain, target=pred_label, apply_margin_mask=False,
                                            target_shape=(160, 192, 160)) # (B, H', W', D') or (H', W', D')
        
        # Calculate Deletion-Insertion score
        di = DeletionInsertion3D(model=self.model.backbone)
        di_score = di.evaluate(volume=brain, explanation=attr,
                               batch_size=1, save_memory=True, is_cls=self.is_cls)

        self.deletion_scores.append(float(di_score["deletion_score"].cpu()))
        self.deletion_preds.append(di_score["deletion_preds"].flatten().tolist())
        self.insertion_scores.append(float(di_score["insertion_score"].cpu()))
        self.insertion_preds.append(di_score["insertion_preds"].flatten().tolist())
        return None
    
    def on_predict_start(self) -> None:
        pass

    def predict_step(self,
                     batch: dict,
                     batch_idx: int,
                     dataloader_idx: int = 0) -> np.ndarray:
        self.forward(batch, mode="test")
        return torch.zeros(size=(1,), requires_grad=True)

    def on_predict_end(self) -> None:
        pass
    
    def save_result(self, root_dir: Path):
        logger.info("Start saving here: %s", root_dir)
        os.makedirs(name=root_dir, exist_ok=True)
        
        di_result = dict(
            deletion_scores=self.deletion_scores,
            deletion_preds=self.deletion_preds,
            insertion_scores=self.insertion_scores,
            insertion_preds=self.insertion_preds
        )
        with (root_dir / "di_results_dry.json").open(mode="w") as f:
            json.dump(obj=di_result, fp=f, indent="\t")

        di_score = dict(
            deletion_score=np.mean(self.deletion_scores),
            insertion_score=np.mean(self.insertion_scores),
        )
        with (root_dir / "di_score_dry.json").open(mode="w") as f:
            json.dump(obj=di_score, fp=f, indent="\t")