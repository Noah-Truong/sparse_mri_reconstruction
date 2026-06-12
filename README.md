# MRI Reconstruction from Undersampled k-Space

Classical accelerated-MRI reconstruction on **real multi-coil k-space**, combining
parallel imaging (ESPIRiT sensitivity maps) with compressed sensing
(FISTA / L1-wavelet), reproducing the approach of Lustig, Donoho & Pauly (2007).
The project began as a UC Berkeley EE120 lab exercise and was rebuilt into a
self-contained notebook that runs the full pipeline end-to-end on a real
undersampled scan.

## Motivation

MRI is slow. Each k-space sample takes physical time to acquire, which means
long scans, patient discomfort, motion artifacts, and limited accessibility —
particularly for pediatric and claustrophobic patients. If we can reconstruct a
diagnostic-quality image from a fraction of the samples, we can scan faster.
Compressed sensing made this possible in 2007 and is still the interpretable
baseline against which modern learned methods (fastMRI, MoDL, etc.) are
measured.

## What's Implemented

Everything runs end-to-end in `mri_reconstruction.ipynb`:

| Stage             | Method                                                      | Status  |
| ----------------- | ----------------------------------------------------------- | ------- |
| Coil combination  | Root-sum-of-squares (RSS)                                   | done    |
| Sensitivity maps  | Calibration (ACS normalization)                             | done    |
| Sensitivity maps  | ESPIRiT (Hankel SVD + per-pixel eigen-decomposition)        | done    |
| Linear recon      | Zero-filled adjoint (`Aᴴk`)                                 | done    |
| Linear recon      | CG-SENSE (iterative least squares)                          | done    |
| Nonlinear recon   | FISTA + L1-wavelet (compressed sensing)                     | done    |
| Tuning            | Regularization (λ) sweep                                    | done    |
| Evaluation        | PSNR / SSIM (`src/metrics.py` ready, not yet wired in)      | roadmap |
| Output            | Pipeline figures in `results/figures/`                      | done    |

## Data

Real multi-coil k-space from an ISMRMRD raw file (mridata.org, Yu et al.).
`data/extract.py` parses the raw acquisition into `data/kspace_extracted.h5`:

- **64 coils**, 3-D encoding `[coil, kz=208, ky=240, kx=512]`, 2× readout oversampling.
- **Variable-density undersampled** in the ky–kz plane: 7722 of 49920 phase encodes (R ≈ 6.5).
- A separate **fully-sampled calibration (ACS)** region used for sensitivity estimation.

The notebook reconstructs a single `kz = 104` slice (≈ 85 of 240 ky lines sampled,
R ≈ 2.8 along ky for that slice), with a dense center and sparse, scattered outer lines.

## Pipeline

1. **Centered FFT helpers** (`fft2c` / `ifft2c`).

2. **RSS image** of the undersampled data — the zero-filled baseline.

   <img src="results/figures/RSS_undersampled.png" alt="RSS of undersampled k-space" width="190">

3. **Calibration sensitivity maps** `Sᴄ = m̃ᴄ / √(Σ|m̃ᴄ|²)` → SENSE coil combination.

   <img src="results/figures/sensitivity_combined.png" alt="Sensitivity-combined image" width="190">

4. **ESPIRiT maps**: block-Hankel calibration matrix → SVD → signal subspace →
   image-domain kernels → per-pixel `G = WWᴴ` eigen-decomposition → eigenvalue map
   with a **soft support taper**.

   <img src="results/figures/singular_vals_of_calibration_matrix.png" alt="Singular values of the calibration matrix" width="340">

5. **Zero-filled ESPIRiT recon** (`Aᴴk`) — aliased starting point.

   <img src="results/figures/ESPIRiT_recon.png" alt="Zero-filled ESPIRiT reconstruction" width="190">

6. **CG-SENSE** — solves `AᴴA m = Aᴴk` with conjugate gradient (de-aliased least squares).

   <img src="results/figures/CG_SENSE.png" alt="CG-SENSE reconstruction" width="190">

7. **Compressed sensing** — `min ½‖Am − k‖² + λ‖Ψm‖₁` via FISTA with `db4` wavelet
   soft-thresholding (the Lustig "Sparse MRI" formulation).

8. **λ sweep** — scans the data-consistency vs. sparsity trade-off to pick the regularization weight.

   <img src="results/figures/regularization_sweep.png" alt="FISTA reconstruction across regularization weights" width="100%">

## Repository Structure

```
MRI_reconstruction/
├── mri_reconstruction.ipynb   End-to-end reconstruction (RSS → SENSE → ESPIRiT → CG-SENSE → FISTA)
├── requirements.txt
├── data/
│   ├── extract.py             ISMRMRD raw → kspace_extracted.h5
│   └── kspace_extracted.h5    Extracted multi-coil k-space, calibration, and sampling mask
├── src/
│   └── metrics.py             PSNR / SSIM wrappers (for planned quantitative evaluation)
├── results/figures/           Pipeline figures (shown in this README)
└── coursework/                Original EE120 Lab 5 (course-provided, kept for context)
```

## Results

The reconstructions are produced inline in the notebook and show the expected
progression: RSS / zero-filled (aliased) → CG-SENSE (de-aliased but smooth at this
sampling) → FISTA L1-wavelet (sparsity prior recovers high-frequency detail from
the random outer k-space). Pipeline figures are shown above; quantitative
PSNR/SSIM is pending — see Roadmap.

## How to Run

```bash
python -m venv mri-env
source mri-env/bin/activate
pip install -r requirements.txt

# (optional) regenerate the extracted k-space from the raw ISMRMRD file:
python data/extract.py

jupyter notebook mri_reconstruction.ipynb
```

## Background

This project began as **EE120 Lab 5** at UC Berkeley (Spring 2024). The lab
notebook is preserved in `coursework/` with original authorship credits. The
root `mri_reconstruction.ipynb` extends those exercises into a full
parallel-imaging + compressed-sensing pipeline on real multi-coil data.

## References

- Lustig, Donoho, Pauly. *Sparse MRI: The Application of Compressed Sensing for Rapid MR Imaging.* Magnetic Resonance in Medicine, 2007.
- Uecker, Lai, Murphy, Virtue, Elad, Pauly, Vasanawala, Lustig. *ESPIRiT — An Eigenvalue Approach to Autocalibrating Parallel MRI: Where SENSE Meets GRAPPA.* Magnetic Resonance in Medicine, 2014.
- Beck & Teboulle. *A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems.* SIAM J. Imaging Sci., 2009.
- Data courtesy of Yu, Hilbert, Piredda, Joseph, Bonanno, Zenkhri, Omoumi et al. *Validation and Generalizability of Self-Supervised Image Reconstruction Methods for Undersampled MRI.*
