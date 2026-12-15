import os
from pathlib import Path
from typing import Dict
import json
from functools import partial

import numpy as np
import torch
from torch import nn
import omegaconf

import sage
from . import trainer
from sage.xai.deletion_insertion import DeletionInsertion3D


logger = sage.utils.get_logger(name=__name__)


class MetricModule(trainer.XPLModule):
    """XAI Module calculating all measurements
    1. Insertion score
    2. Deletion score
    3. Infidelity score
    4. Sensitivity score
    5. MoRF
    6. LeRF
    7. ABPC
    """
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
                 # For perturbation based measures
                 n_samples: int = 50,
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
        self.n_samples = n_samples
        self.AGE_MIN, self.AGE_MAX = 45, 82
        
        self.deletion_scores = []
        self.deletion_preds = []
        self.insertion_scores = []
        self.insertion_preds = []
        
        self.morf_scores = []
        self.morf_preds = []
        self.lerf_scores = []
        self.lerf_preds = []
        self.abpc_scores = []

        self.infidelity_scores = []
        self.sensitivity_scores = []

    def compute_infidelity(self, explanation, input_volume, baseline=None,
                           n_perturb=None, noise_scale=0.05):
        """
        Computes infidelity score for 3D input.
        
        Args:
            model: PyTorch model
            explanation_func: function that returns explanation given input
            input_volume: torch.Tensor of shape (1, 1, H, W, D)
            baseline: optional torch.Tensor of same shape (defaults to zero)
            n_perturb: number of perturbation samples
            noise_scale: std of Gaussian noise to apply

        Returns:
            infidelity_score: float
        """
        if n_perturb is None:
            n_perturb = self.n_samples
            
        if baseline is None:
            baseline = torch.zeros_like(input_volume)

        infidelity_list = []

        y_orig = self.model.backbone(input_volume)
        for _ in range(n_perturb):
            noise = (torch.randn_like(input_volume) * noise_scale).to(self.device)
            perturbed = input_volume - noise

            # scalar outputs
            y_pert = self.model.backbone(perturbed)

            # compute dot product I^T · explanation
            I = (input_volume - perturbed).view(-1)
            phi = explanation.view(-1).to(self.device).float()
            dot = torch.dot(I, phi)

            error = (dot - (y_orig - y_pert)) ** 2
            infidelity_list.append(error)

        infidelity_score = torch.stack(infidelity_list).mean().item()
        return infidelity_score
    
    def compute_sensitivity(self, explanation_orig, explanation_func, input_volume,
                            r=0.05, n_samples=None):
        """
        Computes max-sensitivity for 3D explanations.

        Args:
            explanation_func: function that returns explanation given input
            input_volume: torch.Tensor of shape (1, 1, H, W, D)
            r: L2 norm bound of input perturbation
            n_samples: number of samples

        Returns:
            max_sensitivity: float
        """
        if n_samples is None:
            n_samples = self.n_samples

        explanation_orig = explanation_orig.to(self.device)
        max_diff = 0.0
        for _ in range(n_samples):
            delta = torch.randn_like(input_volume).to(self.device)
            delta = r * delta / torch.norm(delta)
            perturbed = (input_volume + delta).detach()
            explanation_pert = explanation_func(perturbed).to(self.device)

            # Both on cpu?
            diff = torch.norm(explanation_pert - explanation_orig)
            max_diff = max(max_diff, diff.item())

        return max_diff
    
    def compute_m4(self, input_volume, explanation, steps=20):
        """Compute MoRF, LeRF & ABPC
        """
        explanation = explanation.flatten()
        # sort descending (largest first)
        morf_indices = torch.argsort(-explanation)
        # sort ascending (smallest first)
        lerf_indices = torch.argsort( explanation)

        volume_flat = input_volume.flatten()
        original_pred = self.model.backbone(input_volume)
        if self.is_cls:
            original_pred = torch.nn.functional.sigmoid(original_pred)

        morfs = [original_pred.item()]
        lerfs = [original_pred.item()]

        step_size = len(volume_flat) // steps
        for i in range(1, steps + 1):
            indices_to_mask = morf_indices[:i * step_size]
            masked_volume = volume_flat.clone()
            masked_volume[indices_to_mask] = 0
            pred = self.model.backbone(masked_volume.view_as(input_volume))
            if self.is_cls:
                pred = torch.nn.functional.sigmoid(pred)
            morfs.append(pred.item())

            indices_to_mask = lerf_indices[:i * step_size]
            masked_volume = volume_flat.clone()
            masked_volume[indices_to_mask] = 0
            pred = self.model.backbone(masked_volume.view_as(input_volume))
            if self.is_cls:
                pred = torch.nn.functional.sigmoid(pred)
            lerfs.append(pred.item())

        denom = steps + 1
        # Approximate AUCs using deltas because trapz formula behaved oddly
        morf_deltas = [morfs[0] - val for val in morfs[1:]]
        lerf_deltas = [lerfs[0] - val for val in lerfs[1:]]
        morf = torch.trapz(torch.tensor(morf_deltas)).item() / denom
        lerf = torch.trapz(torch.tensor(lerf_deltas)).item() / denom
        
        # Area Between Perturbation Curves
        abpc = torch.trapz(torch.tensor(lerfs[1:]) - torch.tensor(morfs[1:])).item() / denom
        return dict(morfs=morfs, morf_auc=morf,
                    lerfs=lerfs, lerf_auc=lerf, abpc=abpc)
        
    def forward(self, batch: dict, mode: str = "test") -> Dict[str, torch.Tensor | dict]:
        aug = getattr(self, f"{'train' if mode == 'train' else 'valid'}_transforms")
        brain = aug(batch["brain"]) # (B, C, H, W, D)

        pred_label = None
        attr: torch.Tensor = self.attribute(brain=brain, target=pred_label,
                                            apply_margin_mask=False,
                                            z_norm=False,
                                            upsample=True,
                                            target_shape=(160, 192, 160)) # (B, H', W', D') or (H', W', D')

        # Calculate Deletion-Insertion score
        di = DeletionInsertion3D(model=self.model.backbone)
        di_score = di.evaluate(volume=brain, explanation=attr,
                               batch_size=1, save_memory=True, is_cls=self.is_cls)

        self.deletion_scores.append(float(di_score["deletion_score"].cpu()))
        self.deletion_preds.append(di_score["deletion_preds"].flatten().tolist())
        self.insertion_scores.append(float(di_score["insertion_score"].cpu()))
        self.insertion_preds.append(di_score["insertion_preds"].flatten().tolist())

        inf = self.compute_infidelity(explanation=attr, input_volume=brain)
        
        exp_func = partial(self.attribute,
                           target=pred_label,
                           apply_margin_mask=False,
                           z_norm=False,
                           upsample=True,
                           target_shape=(160, 192, 160))
        sen = self.compute_sensitivity(explanation_orig=attr,
                                       explanation_func=exp_func,
                                       input_volume=brain)
        self.infidelity_scores.append(inf)
        self.sensitivity_scores.append(sen)
        
        m4_result = self.compute_m4(input_volume=brain, explanation=attr)
        self.morf_scores.append(m4_result["morf_auc"])
        self.morf_preds.append(m4_result["morfs"])
        self.lerf_scores.append(m4_result["lerf_auc"])
        self.lerf_preds.append(m4_result["lerfs"])
        self.abpc_scores.append(m4_result["abpc"])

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
        
        is_result = dict(
            deletion_scores=self.deletion_scores,
            deletion_score=np.mean(self.deletion_scores),
            deletion_preds=self.deletion_preds,
            insertion_scores=self.insertion_scores,
            insertion_score=np.mean(self.insertion_scores),
            insertion_preds=self.insertion_preds,

            infidelity_scores=self.infidelity_scores,
            infidelity_score=np.mean(self.infidelity_scores),
            sensitivity_scores=self.sensitivity_scores,
            sensitivity_score=np.mean(self.sensitivity_scores),
            
            morf_scores=self.morf_scores,
            morf_score=np.mean(self.morf_scores),
            morf_preds=self.morf_preds,
            
            lerf_scores=self.lerf_scores,
            lerf_score=np.mean(self.lerf_scores),
            lerf_preds=self.lerf_preds,
            
            abpc_scores=self.abpc_scores,
            abpc_score=np.mean(self.abpc_scores),
        )
        with (root_dir / f"evaluation_{self.n_samples}_dry.json").open(mode="w") as f:
            json.dump(obj=is_result, fp=f, indent="\t")
