# Physical validation

This directory validates the local physical quantities needed by HARMONY and
writes both per-molecule CSV data and a provenance-rich JSON summary. Frequency
MAE/VDOS follow the conventional DetaNet sorted 5/6-mode truncation at
`scale=1.0`; imaginary-mode stability uses an independent mass-weighted
geometric projection of translations and rotations.

This diagnostic convention is intentionally separate from deployed spectrum
generation. Production inference and HarmoSpec derivative builds retain the
original DetaNet contract in `pred_spectrum.hessfreq`: discard the first 5/6
eigenmodes for linear/non-linear molecules and apply the 0.965 frequency
correction before rendering the 400--4000 cm^-1 spectrum.

## Hessian and harmonic-frequency fidelity

Run the Direct model on QM9S test. Keep
`--scale 1.0`: the usual empirical 0.965 spectroscopy correction is not part
of a model-versus-reference physical-fidelity comparison.
The resulting vibrational subspace is audited at four cutoffs: any negative
frequency and significant imaginary frequencies below -20, -50, and
-100 cm^-1. Thus the reported stability is not tied to one arbitrary numerical
threshold.

```bash
python -m physical_validation.physics_diag \
  --Hi-ckpt checkpoints/qm9s/Hi/equiformer_v3_l6_c128_d6/2026-06-29-09-42-fb81ea/epoch194.pth \
  --Hij-ckpt checkpoints/qm9s/Hij/equiformer_v3_l6_c128_d6/2026-06-29-09-42-4f25e3/epoch255.pth \
  --ds qm9s --split test --scale 1.0 \
  --batch-size 32 --device cuda:0 \
  --output-dir physical_validation/results/qm9s_direct
```

The separately trained blockwise gradient baseline is diagnostic/SI material,
not the default physical-validation figure. If needed, run it on the identical
QM9S split:

```bash
python -m physical_validation.physics_diag \
  --Hi-ckpt checkpoints/qm9s/Hi/equiformer_v3_l6_c128_d6_grad/2026-07-09-07-43-96c602/epoch237.pth \
  --Hij-ckpt checkpoints/qm9s/Hij/equiformer_v3_l6_c128_d6_grad/2026-07-09-07-35-493367/epoch32.pth \
  --ds qm9s --split test --scale 1.0 \
  --batch-size 1 --num-workers 0 --device cuda:0 \
  --output-dir physical_validation/results/qm9s_gradient
```

The gradient path computes second derivatives and is deliberately run with a
small batch. Both outputs contain `per_molecule.csv` and `summary.json`.

## Harmonic IR/Raman fidelity

Compare spectra rendered from predicted tensors against spectra rendered from
the DFT tensor labels using the same DetaNet convention. Keep `scale=1.0` for
model fidelity and use the original 12 cm^-1 Lorentzian width on both sides.

```bash
python pred_spectrum.py \
  --Hi-ckpt checkpoints/qm9s/Hi/equiformer_v3_l6_c128_d6/2026-06-29-09-42-fb81ea/epoch194.pth \
  --Hij-ckpt checkpoints/qm9s/Hij/equiformer_v3_l6_c128_d6/2026-06-29-09-42-4f25e3/epoch255.pth \
  --dd-ckpt checkpoints/qm9s/dedipole/equiformer_v3_l6_c128_d6/2026-06-26-14-17-77110d/epoch260.pth \
  --dp-ckpt checkpoints/qm9s/depolar/equiformer_v3_l6_c128_d6/2026-06-29-09-41-4a84c3/epoch290.pth \
  --ds qm9s --split test --scale 1.0 \
  --ir-sigma 12 --sigma 12 --raman-wavelength 532 \
  --batch-size 32 --device cuda:0 --compare \
  --compare-prefix qm9s_direct_tensor_vs_dft \
  --save-dir physical_validation/results/qm9s_harmonic_spectra
```

## Tensor equivariance

```bash
python -m physical_validation.run_tensor_equivariance \
  --checkpoint Hi=checkpoints/qm9s/Hi/equiformer_v3_l6_c128_d6/2026-06-29-09-42-fb81ea/epoch194.pth \
  --checkpoint Hij=checkpoints/qm9s/Hij/equiformer_v3_l6_c128_d6/2026-06-29-09-42-4f25e3/epoch255.pth \
  --checkpoint dedipole=checkpoints/qm9s/dedipole/equiformer_v3_l6_c128_d6/2026-06-26-14-17-77110d/epoch260.pth \
  --checkpoint depolar=checkpoints/qm9s/depolar/equiformer_v3_l6_c128_d6/2026-06-29-09-41-4a84c3/epoch290.pth \
  --ds qm9s --split test --samples 100 --rotations 3 --device cuda:0
```

The script loads one model at a time to limit GPU memory.

## Stability at deployed EqV3-relaxed geometries

This audit reuses the final coordinates in the production FullML cache. It
does not repeat optimization or rebuild a dataset; only the direct Hi/Hij
heads are evaluated before rigid-body projection.

```bash
python -m physical_validation.relaxed_stability \
  --dataset datasets/harmospec-v3 \
  --fullml-cache-dir datasets/harmospec-v3-eqv3-fullml-cache \
  --split test --batch-size 16 --device cuda:0 \
  --output-dir physical_validation/results/harmospec_v3_relaxed_stability
```

## Finite-difference vibration diagnostic

`run_vibration_analysis.py` is an SI diagnostic of the learned energy/force
surface. It requires convergence by default, supports ASE's valid `nfree=2/4`
settings, and preserves imaginary internal modes.

## Figure

After the Direct Hessian audit finishes:

```bash
python -m publication.plotting.figure_physical_validation
```

This writes PNG and CSV outputs under `publication/generated/`.

To generate the optional SI Direct/gradient comparison instead:

```bash
HARMONY_INCLUDE_GRADIENT=1 python -m publication.plotting.figure_physical_validation
```
