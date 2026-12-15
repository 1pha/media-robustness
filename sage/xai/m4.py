import torch
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

# ----------------------------
# Infidelity
# ----------------------------
def compute_infidelity_3d(model, explanation_func, input_volume, baseline=None, n_perturb=50, noise_scale=0.05):
    device = input_volume.device
    input_volume = input_volume.detach()
    if baseline is None:
        baseline = torch.zeros_like(input_volume)

    explanation = explanation_func(input_volume)
    infidelity_list = []

    for _ in range(n_perturb):
        noise = (torch.randn_like(input_volume) * noise_scale).to(device)
        perturbed = input_volume - noise

        y_orig = model(input_volume)
        y_pert = model(perturbed)

        I = (input_volume - perturbed).view(-1)
        phi = explanation.view(-1)
        dot = torch.dot(I, phi)

        error = (dot - (y_orig - y_pert)) ** 2
        infidelity_list.append(error)

    infidelity_score = torch.stack(infidelity_list).mean().item()
    return infidelity_score

# ----------------------------
# Sensitivity
# ----------------------------
def compute_sensitivity_3d(explanation_func, input_volume, r=0.05, n_samples=50):
    device = input_volume.device
    explanation_orig = explanation_func(input_volume).detach()

    max_diff = 0.0
    for _ in range(n_samples):
        delta = torch.randn_like(input_volume).to(device)
        delta = r * delta / torch.norm(delta)
        perturbed = (input_volume + delta).detach()
        explanation_pert = explanation_func(perturbed)

        diff = torch.norm(explanation_pert - explanation_orig)
        max_diff = max(max_diff, diff.item())

    return max_diff

# ----------------------------
# MoRF
# ----------------------------
def compute_morf_3d(model, input_volume, explanation, steps=20):
    device = input_volume.device
    explanation = explanation.flatten()
    sorted_indices = torch.argsort(-explanation)

    volume_flat = input_volume.flatten()
    original_pred = model(input_volume).item()
    preds = [original_pred]

    step_size = len(volume_flat) // steps
    for i in range(1, steps + 1):
        indices_to_mask = sorted_indices[:i * step_size]
        masked_volume = volume_flat.clone()
        masked_volume[indices_to_mask] = 0
        pred = model(masked_volume.view_as(input_volume)).item()
        preds.append(pred)

    auc = torch.trapz(torch.tensor(preds)).item()
    return preds, auc

# ----------------------------
# LeRF
# ----------------------------
def compute_lerf_3d(model, input_volume, explanation, steps=20):
    device = input_volume.device
    explanation = explanation.flatten()
    sorted_indices = torch.argsort(explanation)

    volume_flat = input_volume.flatten()
    original_pred = model(input_volume).item()
    preds = [original_pred]

    step_size = len(volume_flat) // steps
    for i in range(1, steps + 1):
        indices_to_mask = sorted_indices[:i * step_size]
        masked_volume = volume_flat.clone()
        masked_volume[indices_to_mask] = 0
        pred = model(masked_volume.view_as(input_volume)).item()
        preds.append(pred)

    auc = torch.trapz(torch.tensor(preds)).item()
    return preds, auc

# ----------------------------
# ABPC (Area Between Perturbation Curves)
# ----------------------------
def compute_abpc_3d(morf_preds, lerf_preds):
    morf = torch.tensor(morf_preds)
    lerf = torch.tensor(lerf_preds)
    abpc = torch.trapz(lerf - morf).item()
    return abpc

# ----------------------------
# SynScore
# ----------------------------
def compute_synscore(explanation, gt_mask, metric="AP"):
    if isinstance(explanation, torch.Tensor):
        explanation = explanation.detach().cpu().numpy()
    if isinstance(gt_mask, torch.Tensor):
        gt_mask = gt_mask.detach().cpu().numpy()

    if explanation.ndim == 5:
        explanation = explanation[0, 0]
    if gt_mask.ndim == 5:
        gt_mask = gt_mask[0, 0]

    flat_pred = explanation.flatten()
    flat_true = gt_mask.flatten()

    if metric.upper() == "AP":
        score = average_precision_score(flat_true, flat_pred)
    elif metric.upper() == "AUC":
        score = roc_auc_score(flat_true, flat_pred)
    else:
        raise ValueError("metric should be 'AP' or 'AUC'")

    return score
