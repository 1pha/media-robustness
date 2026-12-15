from pathlib import Path

import seaborn as sns
import numpy as np
from nilearn.datasets import load_mni152_brain_mask


mni_template = load_mni152_brain_mask()
MNI_SHAPE = mni_template.get_fdata().shape
MNI_AFFINE = mni_template.affine

BIOBANK_AFFINE = np.array([[ -1.,  0.,  0.,   90.],
                           [  0.,  1.,  0., -126.],
                           [  0.,  0.,  1.,  -72.],
                           [  0.,  0.,  0.,    1.]], dtype=np.float32)


BASE = Path.home() / "codespace/brain-age-prediction"
MEDIA_ASSET_DIR = BASE / "RQ" / "media_assets"
ASSET_DIR = BASE / "RQ" / "assets"
BIOBANK = BASE / "biobank"
TESTFILE = BIOBANK / "ukb_test_age_exist240221.csv"
META_DIR = BASE / "meta_brain"

_WEIGHTS = BASE / "meta_brain" / "weights"
WEIGHT_DIR = _WEIGHTS / "default"
ADNI_WEIGHT_DIR = _WEIGHTS / "adni"

ANALYSIS_DIR = META_DIR / "analysis"
FS_DIR = ANALYSIS_DIR / "fastsurfer"
VBM_DIR = ANALYSIS_DIR / "vbm"
OCC_DIR = ANALYSIS_DIR / "occlusion"


MODEL_KEY = {"resnet10": "ResNet10",
             "resnet18": "ResNet18",
             "resnet34": "ResNet34",
             "convnext-tiny": "ConvNeXt-Tiny",
             "convnext-small": "ConvNeXt-Small",
             "convnext-base": "ConvNeXt-Base",
             "densenet121": "Densenet121",
             "densenet169": "Densenet169",
             "densenet264d": "Densenet264d"}

MODEL_ARCH_KEY = {"resnet10": "ResNet",
                  "resnet18": "ResNet",
                  "resnet34": "ResNet",
                  "convnext-tiny": "ConvNeXt",
                  "convnext-small": "ConvNeXt",
                  "convnext-base": "ConvNeXt",
                  "densenet121": "Densenet",
                  "densenet169": "Densenet",
                  "densenet264d": "Densenet"}

MODELS = ["resnet10", "resnet18", "resnet34",
          "convnext-tiny", "convnext-small", "convnext-base",
          "densenet121", "densenet169", "densenet264d"]
MODELS_SIZE = {
    "resnet10": "3.6M",
    "resnet18": "8.3M",
    "resnet34": "15.8M",
    "convnext-tiny": "3.3M",
    "convnext-small": "12.5M",
    "convnext-base": "31.3M",
    "densenet121": "11.2M",
    "densenet169": "18.5M",
    "densenet264d": "90.4M",
}

# Remove ggcam (naive, no average) for integration
XAI_METHODS = ["gradxinput", "gcam_avg", "gbp", "smooth_gbp", "smooth_grad",
               "ggcam_avg", "deeplift", "ig"]
_XAI_METHODS_MAPPER = {
    "gradxinput": "GradXInput",
    "gcam_avg": "LayerCAM",
    "gbp": "GuidedBackprop.",
    "smooth_gbp": "SmoothGBP",
    "smooth_grad": "SmoothGrad",
    "ggcam": "Guided-GCAM Last",
    "ggcam_avg": "Guided-GCAM",
    "deeplift": "DeepLIFT",
    "ig": "Integ. Gradients",
}
XAI_METHODS_MAPPER = {k: _XAI_METHODS_MAPPER[k] for k in XAI_METHODS}
nc = len(XAI_METHODS)
ukb_cmap, adni_cmap = sns.color_palette("rocket_r", n_colors=nc), sns.color_palette("crest", n_colors=nc)

SEEDS = range(42, 52)
NUM_TEST = 3029

# Constants for plottings
XCOL, YCOL, HUECOL = "XAI Method", "Similarity", "Similarity Method"

PERF_AVG = dict(mae=2.55094, r2=0.822, mse=10.3914)
PERF_AVG_ADNI = dict(acc=0.8437, f1=0.7759, auroc=0.91331)

UKB_FEW_THD = 4.950344
"""
from scipy.stats import t

# degrees of freedom
df = 197

# significance level (0.05)
alpha = 0.05

# two-tailed t threshold value
t_threshold_two_tailed = t.ppf(1 - alpha/2, df)

# one-tailed t threshold value
t_threshold_one_tailed = t.ppf(1 - alpha, df)

print("Two-tailed t-threshold:", t_threshold_two_tailed)
print("One-tailed t-threshold:", t_threshold_one_tailed)
"""
UKB_FEW_THD_TWO = 5.20
ADNI_FWE_THD = 5.071649

# 50 cases from UKB
UKB_SAMPLE_INDICES = [1207, 256, 2355, 175, 211, 411, 52, 266, 479, 1292, 2871, 1517, 299, 756,
                      44, 2947, 1366, 2550, 1791, 1651, 1777, 831, 2618, 2387, 670, 1078, 1407,
                      929, 2890, 528, 2106, 1375, 93, 1717, 1731, 192, 63, 1961, 2561, 1094, 1962,
                      2186, 2443, 1195, 1711, 2804, 2263, 2663, 2360, 650]

# 51 cases from ADNI
ADNI_SAMPLE_INDICES = [9, 11, 12, 13, 15, 16, 19, 20, 22, 28, 31, 39, 43, 46, 49, 51, 64, 68, 70,
                       71, 72, 75, 76, 77, 78, 81, 84, 92, 95, 102, 103, 114, 115, 122, 127, 135,
                       136, 138, 139, 142, 147, 148, 155, 156, 158, 161, 162, 163, 170, 178, 179]

ROI_COLUMNS = [
 '3rd-Ventricle',
 '4th-Ventricle',
 'Brain-Stem',
#  'CC_Anterior',
#  'CC_Central',
#  'CC_Mid_Anterior',
#  'CC_Mid_Posterior',
#  'CC_Posterior',
 'CSF',
 'Left-Accumbens-area',
 'Left-Amygdala',
 'Left-Caudate',
 'Left-Cerebellum-Cortex',
 'Left-Cerebellum-White-Matter',
 'Left-Cerebral-White-Matter',
 'Left-Hippocampus',
 'Left-Inf-Lat-Vent',
 'Left-Lateral-Ventricle',
 'Left-Pallidum',
 'Left-Putamen',
 'Left-Thalamus',
 'Left-VentralDC',
 'Left-choroid-plexus',
 'Right-Accumbens-area',
 'Right-Amygdala',
 'Right-Caudate',
 'Right-Cerebellum-Cortex',
 'Right-Cerebellum-White-Matter',
 'Right-Cerebral-White-Matter',
 'Right-Hippocampus',
 'Right-Inf-Lat-Vent',
 'Right-Lateral-Ventricle',
 'Right-Pallidum',
 'Right-Putamen',
 'Right-Thalamus',
 'Right-VentralDC',
 'Right-choroid-plexus',
 'WM-hypointensities',
 'ctx-lh-caudalanteriorcingulate',
 'ctx-lh-caudalmiddlefrontal',
 'ctx-lh-cuneus',
 'ctx-lh-entorhinal',
 'ctx-lh-fusiform',
 'ctx-lh-inferiorparietal',
 'ctx-lh-inferiortemporal',
 'ctx-lh-insula',
 'ctx-lh-isthmuscingulate',
 'ctx-lh-lateraloccipital',
 'ctx-lh-lateralorbitofrontal',
 'ctx-lh-lingual',
 'ctx-lh-medialorbitofrontal',
 'ctx-lh-middletemporal',
 'ctx-lh-paracentral',
 'ctx-lh-parahippocampal',
 'ctx-lh-parsopercularis',
 'ctx-lh-parsorbitalis',
 'ctx-lh-parstriangularis',
 'ctx-lh-pericalcarine',
 'ctx-lh-postcentral',
 'ctx-lh-posteriorcingulate',
 'ctx-lh-precentral',
 'ctx-lh-precuneus',
 'ctx-lh-rostralanteriorcingulate',
 'ctx-lh-rostralmiddlefrontal',
 'ctx-lh-superiorfrontal',
 'ctx-lh-superiorparietal',
 'ctx-lh-superiortemporal',
 'ctx-lh-supramarginal',
 'ctx-lh-transversetemporal',
 'ctx-rh-caudalanteriorcingulate',
 'ctx-rh-caudalmiddlefrontal',
 'ctx-rh-cuneus',
 'ctx-rh-entorhinal',
 'ctx-rh-fusiform',
 'ctx-rh-inferiorparietal',
 'ctx-rh-inferiortemporal',
 'ctx-rh-insula',
 'ctx-rh-isthmuscingulate',
 'ctx-rh-lateraloccipital',
 'ctx-rh-lateralorbitofrontal',
 'ctx-rh-lingual',
 'ctx-rh-medialorbitofrontal',
 'ctx-rh-middletemporal',
 'ctx-rh-paracentral',
 'ctx-rh-parahippocampal',
 'ctx-rh-parsopercularis',
 'ctx-rh-parsorbitalis',
 'ctx-rh-parstriangularis',
 'ctx-rh-pericalcarine',
 'ctx-rh-postcentral',
 'ctx-rh-posteriorcingulate',
 'ctx-rh-precentral',
 'ctx-rh-precuneus',
 'ctx-rh-rostralanteriorcingulate',
 'ctx-rh-rostralmiddlefrontal',
 'ctx-rh-superiorfrontal',
 'ctx-rh-superiorparietal',
 'ctx-rh-superiortemporal',
 'ctx-rh-supramarginal',
 'ctx-rh-transversetemporal'
]

ROI_MAPPER = {
    '3rd-Ventricle': '3rd Ventricle',
    '4th-Ventricle': '4th Ventricle',
    'Brain-Stem': 'Brain Stem',
    'CSF': 'Cerebrospinal Fluid',
    'Left-Accumbens-area': 'Left Accumbens Area',
    'Left-Amygdala': 'Left Amygdala',
    'Left-Caudate': 'Left Caudate',
    'Left-Cerebellum-Cortex': 'Left Cerebellum Cortex',
    'Left-Cerebellum-White-Matter': 'Left Cerebellum White Matter',
    'Left-Cerebral-White-Matter': 'Left Cerebral White Matter',
    'Left-Hippocampus': 'Left Hippocampus',
    'Left-Inf-Lat-Vent': 'Left Inferior Lateral Ventricle',
    'Left-Lateral-Ventricle': 'Left Lateral Ventricle',
    'Left-Pallidum': 'Left Pallidum',
    'Left-Putamen': 'Left Putamen',
    'Left-Thalamus': 'Left Thalamus',
    'Left-VentralDC': 'Left Ventral DC',
    'Left-choroid-plexus': 'Left Choroid Plexus',
    'Right-Accumbens-area': 'Right Accumbens Area',
    'Right-Amygdala': 'Right Amygdala',
    'Right-Caudate': 'Right Caudate',
    'Right-Cerebellum-Cortex': 'Right Cerebellum Cortex',
    'Right-Cerebellum-White-Matter': 'Right Cerebellum White Matter',
    'Right-Cerebral-White-Matter': 'Right Cerebral White Matter',
    'Right-Hippocampus': 'Right Hippocampus',
    'Right-Inf-Lat-Vent': 'Right Inferior Lateral Ventricle',
    'Right-Lateral-Ventricle': 'Right Lateral Ventricle',
    'Right-Pallidum': 'Right Pallidum',
    'Right-Putamen': 'Right Putamen',
    'Right-Thalamus': 'Right Thalamus',
    'Right-VentralDC': 'Right Ventral DC',
    'Right-choroid-plexus': 'Right Choroid Plexus',
    'WM-hypointensities': 'WM Hypointensities',
    'ctx-lh-caudalanteriorcingulate': 'Left Caudal Anterior Cingulate Cortex',
    'ctx-lh-caudalmiddlefrontal': 'Left Caudal Middle Frontal Cortex',
    'ctx-lh-cuneus': 'Left Cuneus Cortex',
    'ctx-lh-entorhinal': 'Left Entorhinal Cortex',
    'ctx-lh-fusiform': 'Left Fusiform Cortex',
    'ctx-lh-inferiorparietal': 'Left Inferior Parietal Cortex',
    'ctx-lh-inferiortemporal': 'Left Inferior Temporal Cortex',
    'ctx-lh-insula': 'Left Insula Cortex',
    'ctx-lh-isthmuscingulate': 'Left Isthmus Cingulate Cortex',
    'ctx-lh-lateraloccipital': 'Left Lateral Occipital Cortex',
    'ctx-lh-lateralorbitofrontal': 'Left Lateral Orbitofrontal Cortex',
    'ctx-lh-lingual': 'Left Lingual Cortex',
    'ctx-lh-medialorbitofrontal': 'Left Medial Orbitofrontal Cortex',
    'ctx-lh-middletemporal': 'Left Middle Temporal Cortex',
    'ctx-lh-paracentral': 'Left Paracentral Cortex',
    'ctx-lh-parahippocampal': 'Left Parahippocampal Cortex',
    'ctx-lh-parsopercularis': 'Left Pars Opercularis Cortex',
    'ctx-lh-parsorbitalis': 'Left Pars Orbitalis Cortex',
    'ctx-lh-parstriangularis': 'Left Pars Triangularis Cortex',
    'ctx-lh-pericalcarine': 'Left Pericalcarine Cortex',
    'ctx-lh-postcentral': 'Left Postcentral Cortex',
    'ctx-lh-posteriorcingulate': 'Left Posterior Cingulate Cortex',
    'ctx-lh-precentral': 'Left Precentral Cortex',
    'ctx-lh-precuneus': 'Left Precuneus Cortex',
    'ctx-lh-rostralanteriorcingulate': 'Left Rostral Anterior Cingulate Cortex',
    'ctx-lh-rostralmiddlefrontal': 'Left Rostral Middle Frontal Cortex',
    'ctx-lh-superiorfrontal': 'Left Superior Frontal Cortex',
    'ctx-lh-superiorparietal': 'Left Superior Parietal Cortex',
    'ctx-lh-superiortemporal': 'Left Superior Temporal Cortex',
    'ctx-lh-supramarginal': 'Left Supramarginal Cortex',
    'ctx-lh-transversetemporal': 'Left Transverse Temporal Cortex',
    'ctx-rh-caudalanteriorcingulate': 'Right Caudal Anterior Cingulate Cortex',
    'ctx-rh-caudalmiddlefrontal': 'Right Caudal Middle Frontal Cortex',
    'ctx-rh-cuneus': 'Right Cuneus Cortex',
    'ctx-rh-entorhinal': 'Right Entorhinal Cortex',
    'ctx-rh-fusiform': 'Right Fusiform Cortex',
    'ctx-rh-inferiorparietal': 'Right Inferior Parietal Cortex',
    'ctx-rh-inferiortemporal': 'Right Inferior Temporal Cortex',
    'ctx-rh-insula': 'Right Insula Cortex',
    'ctx-rh-isthmuscingulate': 'Right Isthmus Cingulate Cortex',
    'ctx-rh-lateraloccipital': 'Right Lateral Occipital Cortex',
    'ctx-rh-lateralorbitofrontal': 'Right Lateral Orbitofrontal Cortex',
    'ctx-rh-lingual': 'Right Lingual Cortex',
    'ctx-rh-medialorbitofrontal': 'Right Medial Orbitofrontal Cortex',
    'ctx-rh-middletemporal': 'Right Middle Temporal Cortex',
    'ctx-rh-paracentral': 'Right Paracentral Cortex',
    'ctx-rh-parahippocampal': 'Right Parahippocampal Cortex',
    'ctx-rh-parsopercularis': 'Right Pars Opercularis Cortex',
    'ctx-rh-parsorbitalis': 'Right Pars Orbitalis Cortex',
    'ctx-rh-parstriangularis': 'Right Pars Triangularis Cortex',
    'ctx-rh-pericalcarine': 'Right Pericalcarine Cortex',
    'ctx-rh-postcentral': 'Right Postcentral Cortex',
    'ctx-rh-posteriorcingulate': 'Right Posterior Cingulate Cortex',
    'ctx-rh-precentral': 'Right Precentral Cortex',
    'ctx-rh-precuneus': 'Right Precuneus Cortex',
    'ctx-rh-rostralanteriorcingulate': 'Right Rostral Anterior Cingulate Cortex',
    'ctx-rh-rostralmiddlefrontal': 'Right Rostral Middle Frontal Cortex',
    'ctx-rh-superiorfrontal': 'Right Superior Frontal Cortex',
    'ctx-rh-superiorparietal': 'Right Superior Parietal Cortex',
    'ctx-rh-superiortemporal': 'Right Superior Temporal Cortex',
    'ctx-rh-supramarginal': 'Right Supramarginal Cortex',
    'ctx-rh-transversetemporal': 'Right Transverse Temporal Cortex'
}