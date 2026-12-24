#!/usr/bin/env bash
# Run from the HARMONY root; separate caches for old NIST+SDBS holdouts.
set -euo pipefail

python scripts/harmospec/build_full_ml_dataset.py \
  --ds vbmols-g16-legacy-both-clean-v1 --splits train val test \
  --output-ds vbmols-eqv3-fullml-legacy-both-clean-v1 \
  --cache-dir datasets/vbmols-eqv3-fullml-legacy-both-clean-v1-cache \
  --energy-ckpt checkpoints/qme14s-sp/energy/equiformer_v3_l6_c128_d6/2026-07-05-06-56-ad9bf7/epoch151.pth \
  --force-ckpt checkpoints/qme14s-sp/forces/equiformer_v3_l6_c128_d6/2026-06-30-11-02-cbe253/epoch185.pth \
  --Hi-ckpt checkpoints/qme14s-opt/Hi/equiformer_v3_l6_c128_d6/2026-07-31-08-11-5dfeca/epoch199.pth \
  --Hij-ckpt checkpoints/qme14s-opt/Hij/equiformer_v3_l6_c128_d6/2026-07-31-08-12-8652e3/epoch198.pth \
  --dd-ckpt checkpoints/qme14s-opt/dedipole/equiformer_v3_l6_c128_d6/2026-07-31-08-08-6c2d8d/epoch197.pth \
  --dp-ckpt checkpoints/qme14s-opt/depolar/equiformer_v3_l6_c128_d6/2026-07-31-08-10-713173/epoch91.pth \
  --batched-opt --opt-batch-size 16 --batched-fire-steps 200 \
  --fmax 0.02 --max-steps 300 --seed 624 --scale 0.965 \
  --raman-wavelength 532 --device cuda:0 "$@"
