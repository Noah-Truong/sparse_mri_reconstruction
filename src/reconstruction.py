"""Reconstruction algorithms for undersampled k-space MRI data.

Implements three baselines that build on each other:
    - zero_fill:   inverse FFT of zero-filled k-space (lower bound)
    - pocs:        iterative projection enforcing data consistency
    - ista:        compressed-sensing reconstruction with a sparsity prior
"""

from __future__ import annotations

import numpy as np

from .transforms import fftc, ifftc


def zero_fill(k_undersampled: np.ndarray) -> np.ndarray:
    return np.abs(ifftc(k_undersampled))


def pocs(k_measured: np.ndarray, mask: np.ndarray, n_iter: int = 50) -> np.ndarray:
    # Projection Onto Convex Sets: alternates between image-domain support and k-space data consistency.
    recon = ifftc(k_measured)
    for _ in range(n_iter):
        k_est = fftc(recon)
        k_est[mask] = k_measured[mask]
        recon = ifftc(k_est)
        recon = np.abs(recon)
    return recon


def soft_threshold(x: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)


def ista(
    k_measured: np.ndarray,
    mask: np.ndarray,
    n_iter: int = 100,
    step: float = 1.0,
    lam: float = 0.01,
) -> np.ndarray:
    # Iterative Shrinkage-Thresholding Algorithm with an image-domain L1 prior.
    # Swap soft_threshold for a wavelet-domain threshold to recover the Lustig et al. formulation.
    recon = ifftc(k_measured)
    for _ in range(n_iter):
        residual_k = (fftc(recon) - k_measured) * mask
        recon = recon - step * ifftc(residual_k)
        recon = soft_threshold(np.real(recon), lam) + 1j * soft_threshold(np.imag(recon), lam)
    return np.abs(recon)
