# HarmoSpec test split

This directory contains the processed test split used for the final small-molecule forward accuracy in the abstract and Fig. 4D. It contains 3,595 measurements from 1,921 molecules. The input harmonic spectra were precomputed using the direct-force workflow. The [source-data notice](../DATA_NOTICE.md) applies to these files and any copies or exports.

| Source | IR | Raman |
| --- | ---: | ---: |
| NIST Chemistry WebBook | 1,376 | 0 |
| AIST SDBS | 1,967 | 252 |
| Total | 3,343 | 252 |

## Reproduce the means

The five files here and the three [metadata files](../metadata/) use ordinary Git in the GitHub checkout. Place the Hugging Face model checkout at `../harmony-hf/` or set `HARMONY_MODEL_DIR` to the directory containing `checkpoints/`. Activate the [scientific environment](../documentation/INSTALLATION.md) and run from the GitHub repository root.

```bash
python -m scripts.evaluation.harmospec_test
```

This offline CPU command uses only `checkpoints/harmonet.safetensors` (epoch 99) from Hugging Face, plus the three local metadata files and two test data files. It validates all six hashes before running. It writes per-record scores and `summary.json` to `results/harmospec-test/`. Use `--output` with a fresh directory for subsequent runs. The expected record-weighted mean cosines are **0.912481 IR** and **0.909501 Raman**. This test exercises Stage B. Geometry optimization, tensor inference, timing, inverse inference and peptide adaptation are outside its scope.

## File format

- `records.jsonl` stores one measurement per line. Each object has a zero-based `index` and a `record` with molecular identity, modality, measurement conditions and provenance. Unavailable numeric metadata are stored as JSON null.
- `spectra.npz` stores three arrays with shape (3595, 1024). Use `numpy.load(..., allow_pickle=False)`. Row `index` contains the float32 input `harmonic_spectrum`, float32 measured target `experimental_spectrum` and Boolean `valid_mask`. The grid spans 400–4,000 cm⁻¹. Ignore unmeasured points.
- `manifest.json` identifies this split and the two file hashes. The original LMDB hash records provenance. Reconstructing a database can change its byte layout. To verify the distributed files, run `shasum -a 256 -c SHA256SUMS` from this directory.

Run `python -m scripts.evaluation.harmospec_test --export-lmdb .` from the GitHub repository root to create a test LMDB and its metadata under `datasets/harmospec-v3-eqv3-fullml-direct-force/`. This export requires no weights. The destination dataset folder must be new.
