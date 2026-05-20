"""Image quality metrics for reconstruction evaluation."""

from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(reference: np.ndarray, recon: np.ndarray) -> float:
    data_range = reference.max() - reference.min()
    return float(peak_signal_noise_ratio(reference, recon, data_range=data_range))


def ssim(reference: np.ndarray, recon: np.ndarray) -> float:
    data_range = reference.max() - reference.min()
    return float(structural_similarity(reference, recon, data_range=data_range))
