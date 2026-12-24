# OpenMolSpec 1M → HarmoNet pseudo IR/Raman

Run from HARMONY. The source is read-only; the output is a new dataset.
The audited source release has 1,000,000 train and 10,390 eval records.

```bash
python -u scripts/harmospec/build_pseudo_experimental.py \
  --source ../openMolSpec/benchmark_data/release_v1_ks1000k_hc_nmr_minmax \
  --source-kind openmolspec --name-prefix openmolspec1m \
  --metadata-mode train-patterns --pattern-top-k 8 --pattern-min-count 20 \
  --metadata-seed 624 --batch-size 64 --device cuda:0 \
  --output datasets/openmolspec1m_pseudo_patterns_v1
```

For a pilot use a distinct output and `--limit-molecules 32`. Eval is processed
first, so a small pilot covers eval only. Remove the limit for production.

- Preserve source train/eval labels instead of making a new random split.
- Deduplicate using InChIKey block 1, with eval taking precedence over train.
- Exclude all HarmoSpec val/test identities and upstream OpenMolSpec test
  identities. No test spectra are generated. Counts therefore can decrease.
- Use the audited DFT-input HarmoNet checkpoint, not a FullML-input checkpoint.
- Undo recorded minmax normalization, then use nonnegative peak normalization.
  Reject missing/degenerate/clipped bounds rather than silently guessing.
- Reuse native 400–4000 / 1024-point spectra; do not multiply frequencies by
  0.965 again or rebroaden. The upstream parser defaults use 0.965, but individual
  stored records do not prove every rendering setting. The manifest consequently
  records native input and leaves unverified rendering parameters null.
- Native OpenMolSpec Raman broadens activity before converting it to intensity;
  QMe14S rendering converts mode activities first. This is a potential domain
  shift, not an exact preprocessing-equivalent replacement.
- Sample one common train-only metadata pattern per molecule and modality,
  deterministically (seed 624), using the same policy as QMe14S pseudo generation.
- No SG by default. Metadata conditions are synthetic, not verified real states.

Exports retain paired DFT/pseudo IR/Raman as four directories:
`openmolspec1m_{dft,pseudo}_{ir,raman}`. Each contains `_train.lmdb` and
`_eval.lmdb`; the generic writer also creates an empty `_test.lmdb` (not an
evaluation dataset). Use real HarmoSpec test for final experimental evaluation.
The final manifest contains retained counts and provenance. Inspect failures
and exclusions before training. The generator refuses existing output directories
and currently does not resume incomplete exports; keep pilots separate.

This produces spectra only and does not launch Vib2Mol training. Current
training and dataset integration belong to `../vib2mol-v1`; the former local
`vib2mol_harmony` training configs are archived. Pairing/config integration for
the new pretraining corpus is a subsequent step.
