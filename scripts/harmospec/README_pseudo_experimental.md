# QMe14S → pseudo-experimental spectra → Vib2Mol

## Updated production: sampled conditions and InChI exclusion

The generator now deduplicates and excludes HarmoSpec val/test with the first
InChIKey block. This supersedes the older canonical-SMILES exclusion described
below; old exports are not leakage-free under the new identity definition.
Synthetic splits are regenerated using this identity, so do not mix old/new
training and evaluation splits.

Regenerate from already rendered DFT spectra, without tensor diagonalization:

```bash
python -u scripts/harmospec/build_pseudo_experimental.py \
  --source datasets/qme14s_pseudo_full --source-kind paired-cache \
  --cache-prefix qme14s --name-prefix qme14s \
  --metadata-mode train-patterns --pattern-top-k 8 --pattern-min-count 20 \
  --metadata-seed 624 --batch-size 64 --device cuda:0 \
  --output datasets/qme14s_pseudo_patterns_v1
```

Patterns are whole phase/preparation/matrix/boundary tuples from **train only**,
ranked separately for IR/Raman. All-unknown tuples are excluded; partially
unknown observed tuples remain. Sampling is proportional to record frequency
among the top K eligible patterns (not uniform or molecule-weighted). One
condition per molecule per modality is selected using a deterministic hash of
InChIKey, modality and seed, independent of batch/order. Actual conditions are
saved in every record; `metadata_patterns.json` stores probabilities/counts.
These are synthetic condition assignments, not verified feasible sample states;
do not infer solubility, volatility or phase stability from them. IR and Raman
may receive different conditions and are not paired experimental measurements.
Vib2Mol's current spectral-only command does not consume these metadata fields.

The cached IR/Raman records are checked for alignment; preprocessing settings
must match the manifest. Reusing the spectra skips all tensor-to-spectrum work.
Graph features are constructed once per molecule for both modalities. Batch
size counts molecules (two spectra each); reduce it on GPU OOM. The manifest
records graph preparation and collate/transfer/forward wall timings. These are
throughput diagnostics, not isolated single-sample latency measurements. No GPU
speedup factor has yet been established. Old output directories are preserved.

For VB-Mols, use the same `--metadata-mode train-patterns` option with
`--source-kind g16-extracted`. Default `--metadata-mode fixed` remains available
for explicit-condition controls; it still defaults to unknown, for compatibility.

This is an augmentation experiment, not generation of experimentally measured
data. No source LMDB or sibling repository code is modified. Start in HARMONY.

## Fixed protocol

- Source: `datasets/qme14s-opt/{train,val,test}.lmdb`, 186,102 raw records.
- Reconstruct spectra from reference DFT Hii/Hij/dedipole/depolar (not ML
  tensors). Shared production renderer: scale .965, IR sigma20, Raman sigma12,
  Raman intensity at 532 nm; grid 400–4000 cm−1 / 1024. Nonpositive/nonfinite
  internal modes are omitted and their count retained, not claimed stable.
- Generator: audited **DFT-input** HarmoNet `harmospec-v3/.../68189c/epoch112`;
  checkpoint SHA256 recorded. Full-ML checkpoints are deliberately rejected.
- Both input and output are nonnegative and peak-normalized. Raw network output
  is retained. SG is off by default; `--sg-window 9 --sg-order 2` enables an
  explicitly recorded exploratory setting, not a claimed validated optimum.
- All metadata unknown by default. This is an unspecified-condition prediction,
  not a gas spectrum. Set a single condition per modality with `--metadata-json`;
  valid example: `'{"ir":{"sample_phase":"gas","preparation":"gas_cell","matrix_high":"none","matrix_low":"none"},"raman":{}}'`.
  Conditions should be chosen using the intended real training/validation task,
  not by looking at test performance. IR and Raman exports remain independent.
- HarmoSpec train/val/test connectivity-disjointness is checked. All real val/test
  connectivity identities (including stereoisomers) are excluded from the
  augmentation pool. Remaining QMe14S duplicates are removed, and a fixed hash
  creates 80/10/10 synthetic splits. This is molecule-disjoint, not scaffold-disjoint.
- This audit is only valid for the existing HarmoSpec downstream splits, not
  arbitrary NIST/SDBS splits in Vib2Mol. Its synthetic val/test metrics are not
  experimental performance. Use the separate real exports for final evaluation.

## Generate

```bash
python scripts/harmospec/build_pseudo_experimental.py \
  --output datasets/qme14s_pseudo_pilot --limit-molecules 1000 \
  --batch-size 32 --device cuda:0

# Full export, separate output; no source/cached experiment overwritten.
python scripts/harmospec/build_pseudo_experimental.py \
  --output datasets/qme14s_pseudo_full --batch-size 32 --device cuda:0

python scripts/harmospec/export_vib2mol_experiment.py \
  --output datasets/vib2mol_harmospec_real
```

Existing output directories are refused. Interrupted outputs without
`manifest.json` are incomplete, not training-ready; this first version does not
resume partial exports. Check `failures.jsonl`, `excluded.jsonl`, and manifest
counts before training. Real export rejects incomplete measured grids because
Vib2Mol currently ignores bin masks; `exclusions.json` documents this coverage
restriction. No imputation or interpolation across unobserved regions is used.

## Install dataset links (user-run, in Vib2Mol)

After full export completes, from `../vib2mol-v1`:

```bash
ln -s ../../../harmony/datasets/qme14s_pseudo_full/qme14s_pseudo_ir datasets/vibench/qme14s_pseudo_ir
ln -s ../../../harmony/datasets/qme14s_pseudo_full/qme14s_dft_ir datasets/vibench/qme14s_dft_ir
ln -s ../../../harmony/datasets/qme14s_pseudo_full/qme14s_pseudo_raman datasets/vibench/qme14s_pseudo_raman
ln -s ../../../harmony/datasets/qme14s_pseudo_full/qme14s_dft_raman datasets/vibench/qme14s_dft_raman
ln -s ../../../harmony/datasets/vib2mol_harmospec_real/harmospec_real_ir datasets/vibench/harmospec_real_ir
ln -s ../../../harmony/datasets/vib2mol_harmospec_real/harmospec_real_raman datasets/vibench/harmospec_real_raman
```

No `-f` option: existing datasets/links must not be overwritten. Each directory
contains `{dataset}_{train,eval,test}.lmdb`, `kekule_smiles`, `formula`, and one
1024-point spectral modality, with extra provenance ignored by the loader.

## Three matched inverse experiments

Use the same seed, model, real subset and training budget. For IR, example first
phase alignment commands (run inside Vib2Mol, using its environment):

```bash
# Real-only control
python main.py --train --model vib2mol_matching_shared --launch matching \
  --ds harmospec_real_ir --task ir-kekule_smiles --seed 624 --device cuda:0

# DFT-pretraining control
python main.py --train --model vib2mol_matching_shared --launch matching \
  --ds qme14s_dft_ir --task ir-kekule_smiles --seed 624 --device cuda:0

# Pseudo-experimental pretraining
python main.py --train --model vib2mol_matching_shared --launch matching \
  --ds qme14s_pseudo_ir --task ir-kekule_smiles --seed 624 --device cuda:0
```

For either pretrained arm, adapt on the same real training data, then use the
real-validation-selected alignment checkpoint to train the generation phase:

```bash
python main.py --train --model vib2mol_matching_shared --launch matching \
  --ds harmospec_real_ir --task ir-kekule_smiles --seed 624 --device cuda:0 \
  --base-model-path /absolute/path/to/selected_pretraining_checkpoint.pth

python main.py --train --model vib2mol_matching_shared --launch spt \
  --ds harmospec_real_ir --task ir-kekule_smiles --seed 624 --device cuda:0 \
  --base-model-path /absolute/path/to/selected_real_alignment_checkpoint.pth
```

Run generation for the real-only arm too. Keep corresponding stages' budgets
identical; the DFT-vs-pseudo comparison controls additional pretraining data and
compute. No optional formula input is used in these commands. Raman is a separate
experiment using `raman` in dataset/task names. Do not start paired IR+Raman
experimental training without genuine matched measurements.

Report real experimental molecule-level top-k and valid-SMILES rates; cluster
uncertainty by molecule when several measurements exist. Never use synthetic
test performance as evidence of real-world inverse accuracy. Small-data curves
must subsample real **molecules**, consistently across arms, not individual
records. Such curves and final evaluation are subsequent experiments, not run by
the export scripts.

Tests: `python scripts/diagnostics/test_pseudo_experimental.py`.
