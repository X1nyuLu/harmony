#!/usr/bin/env bash
# Run only direct-force failures; do not accept unconverged geometries.
set -euo pipefail

python scripts/harmospec/build_full_ml_dataset.py \
  --ds vbmols-g16-legacy-both-clean-v1 --splits train val test \
  --output-ds vbmols-eqv3-fullml-legacy-both-clean-v1 \
  --cache-dir datasets/vbmols-eqv3-fullml-legacy-both-clean-v1-gradient-cache \
  --retry-missing-from-cache datasets/vbmols-eqv3-fullml-legacy-both-clean-v1-cache \
  --energy-forces-ckpt checkpoints/qme14s-sp/energy-forces/equiformer_v3_l6_c128_d6_grad/2026-07-29-09-36-799055/epoch197.pth \
  --Hi-ckpt checkpoints/qme14s-opt/Hi/equiformer_v3_l6_c128_d6/2026-07-31-08-11-5dfeca/epoch199.pth \
  --Hij-ckpt checkpoints/qme14s-opt/Hij/equiformer_v3_l6_c128_d6/2026-07-31-08-12-8652e3/epoch198.pth \
  --dd-ckpt checkpoints/qme14s-opt/dedipole/equiformer_v3_l6_c128_d6/2026-07-31-08-08-6c2d8d/epoch197.pth \
  --dp-ckpt checkpoints/qme14s-opt/depolar/equiformer_v3_l6_c128_d6/2026-07-31-08-10-713173/epoch91.pth \
  --fmax 0.02 --max-steps 300 --seed 624 --scale 0.965 \
  --raman-wavelength 532 --device cuda:0 --cache-only "$@"
