# VB-Mols pseudo spectra for old NIST and SDBS benchmarks

This route is separate from the SDBS-only experiment. It protects the union
of original Vib2Mol-v1 NIST and SDBS **eval and test** molecular identities,
using the first InChIKey block. Source LMDBs and existing pseudo datasets are
not modified. It uses the already trained, dual-holdout-clean HarmoNet:

`checkpoints/harmospec-legacy-nist-sdbs-joint-v1/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-24-06-34-2dbc61/epoch22.pth`

## 1. Filter and verify VB-Mols identities (CPU)

```bash
python scripts/harmospec/prepare_legacy_joint_vbmols.py --stage build
python scripts/harmospec/prepare_legacy_joint_vbmols.py --stage verify
```

The output is `datasets/vbmols-g16-legacy-both-clean-v1`. Its manifest stores
hashes of the four protected legacy LMDBs. The build refuses to overwrite an
existing output; run only `--stage verify` if it is already complete.

## 2. Reconstruct deployment-route harmonics (GPU)

The Gaussian spectra in the filtered source are **not** fed to HarmoNet.
This stage reconstructs EqV3 FullML harmonic spectra from each retained SMILES.
Use one GPU/shard; run shard indices 0–3 separately:

```bash
bash scripts/harmospec/build_vbmols_fullml_legacy_both_clean.sh \
  --cache-only --num-shards 4 --shard-index 0
```

After all direct shards, rescue only recorded failures with gradient forces:

```bash
bash scripts/harmospec/rescue_vbmols_fullml_legacy_both_gradient.sh \
  --num-shards 4 --shard-index 0
```

Repeat for shard indices 1–3. Then assemble once:

```bash
bash scripts/harmospec/build_vbmols_fullml_legacy_both_clean.sh \
  --assemble-only \
  --gradient-fallback-cache datasets/vbmols-eqv3-fullml-legacy-both-clean-v1-gradient-cache
```

Assembly must report zero missing caches. If no gradient rescues were needed,
omit `--gradient-fallback-cache`. Do not use `--allow-failures` for the final
dataset.

## 3. Generate pseudo experimental spectra (GPU)

```bash
python -u scripts/harmospec/build_pseudo_experimental.py \
  --source-kind fullml-vbmols \
  --source datasets/vbmols-eqv3-fullml-legacy-both-clean-v1 \
  --experiment datasets/harmospec-legacy-nist-sdbs-joint-v1 \
  --ckpt checkpoints/harmospec-legacy-nist-sdbs-joint-v1/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-24-06-34-2dbc61/epoch22.pth \
  --metadata-mode train-patterns --pattern-top-k 8 --pattern-min-count 20 \
  --metadata-seed 624 --sg-window 19 --sg-order 4 \
  --name-prefix vbmols --batch-size 32 --device cuda:0 \
  --output datasets/vbmols_pseudo_legacy_both_clean_v1
```

The exporter checks the FullML source, matching joint experiment, clean
checkpoint location and protected-cohort hashes. It writes paired harmonic
(`dft_*`, a Vib2Mol compatibility alias for EqV3 FullML) and pseudo IR/Raman
LMDBs. Molecules are repartitioned by connectivity hash, not original VB-Mols
source split. Its synthetic eval/test splits are **not** real experimental
evaluation. Compare NIST/SDBS inverse-prediction arms only on their untouched
legacy test cohorts, using the same Vib2Mol training and decoding protocol.
