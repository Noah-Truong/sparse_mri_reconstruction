"""Centered FFT helpers and k-space sampling masks for MRI reconstruction."""

from __future__ import annotations

import numpy as np


def fftc(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x)))


def ifftc(X: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(X)))


def uniform_random_mask(shape: tuple[int, int], keep_fraction: float, seed: int | None = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(shape) < keep_fraction


def variable_density_mask(shape: tuple[int, int], keep_fraction: float, sigma: float = 0.25, seed: int | None = 0) -> np.ndarray:
    # Samples k-space with a Gaussian probability density centered at the DC component.
    rng = np.random.default_rng(seed)
    ny, nx = shape
    y = np.linspace(-1, 1, ny)[:, None]
    x = np.linspace(-1, 1, nx)[None, :]
    prob = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    prob *= keep_fraction / prob.mean()
    prob = np.clip(prob, 0, 1)
    return rng.random(shape) < prob
