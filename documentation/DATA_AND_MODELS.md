# Forward model files and data

## Obtain and verify the model

The forward model has a separate checkout, `harmony-hf/`. The [pinned manifest](../models/release/manifest.json) in this source repository records each file's SHA-256, size and training identity. Run commands from `harmony/` in the [scientific environment](INSTALLATION.md).

With a full Git checkout, materialize the weights and verify their contents.

```bash
git -C ../harmony-hf lfs pull
python scripts/maintenance/verify_models.py
```

Offline snapshots with the actual weight files need only the second command. To use a different location, set `HARMONY_MODEL_DIR` to the absolute directory containing `checkpoints/` and `metadata/`. If you have a Hub repository ID, you can fetch just the forward files into a separate snapshot directory. Set `HARMONY_HF_REPO` to the model ID and `HARMONY_HF_REVISION` to its commit hash before running

```bash
python -m pip install huggingface_hub
export HARMONY_MODEL_DIR="$PWD/../harmony-model-snapshot"
python scripts/maintenance/verify_models.py \
  --repo-id "$HARMONY_HF_REPO" --revision "$HARMONY_HF_REVISION"
```

The default download selects inference assets. Add `--with-test` to the verifier command to also fetch and verify the two test files when you have access. The verifier reads the checksum list from the source checkout. It detects unresolved Git LFS pointers and mismatched files. Inference uses local files and performs no download.

| Component | Files | How they are used |
| --- | --- | --- |
| Geometry | `energy.safetensors`, `forces.safetensors` | Separate direct predictors trained on QMe14S single-point data |
| Harmonic spectra | `Hi.safetensors`, `Hij.safetensors`, `dedipole.safetensors`, `depolar.safetensors` | Hessian blocks and electrical derivatives trained on QMe14S optimized geometries |
| Experimental spectra | `harmonet.safetensors` | HarmoSpec v3, direct-force harmonic inputs, patch-boundary loss, epoch 99 |
| Conditioning | `metadata_schema.json`, `metadata_vocab.json`, `metadata_train_stats.json` | Encoding and numerical normalization for this exact HarmoNet training split |

The seven weight files total 1,033,734,678 bytes. They contain model tensors and registered buffers at their original precision. They omit optimizer and scheduler state. Keep the metadata files together with the selected HarmoNet. The retrieval verifier uses different normalization statistics, even where the vocabulary matches.

## Measurement conditions

The [ethanol example](../examples/ethanol.json) supplies a shared condition for IR and Raman. For distinct sample conditions, save a JSON file and pass its path to `--metadata-json`. For example, a solid measured as a KBr disc for IR and a powder for Raman could use

```json
{
  "ir": {
    "sample_phase": "solid",
    "preparation": "kbr_disc",
    "matrix_high": "kbr",
    "matrix_low": "kbr"
  },
  "raman": {
    "sample_phase": "solid",
    "preparation": "powder"
  }
}
```

- `sample_phase` accepts `gas`, `liquid`, `solid` and `unknown`.
- `preparation` and the two matrix fields use the categories in `metadata/metadata_vocab.json`. Only use `none` if an absent matrix is explicit. Omitted categorical values become `unknown`.
- `matrix_boundary_cm1` is the transition wavenumber between the two media. Supply a number in 400–4,000 cm⁻¹ or leave it out.
- To compare several conditions, supply an array of objects under either modality. Each produces its own output column. The CLI's `--list-metadata` option previews conditions without loading a model.
- The default prediction makes no assumption about missing conditions. The optional `--common-metadata` mode instead enumerates frequent training conditions, which requires a separate `--metadata-dataset-dir` with `train.lmdb` and its matching metadata.

## Fixed HarmoSpec test split

The companion model checkout stores `test/records.jsonl` and `test/spectra.npz` under Git LFS. They contain the molecular graphs' SMILES, measurement conditions, precomputed harmonic inputs, measured targets and masks. Review the model checkout's data notice before sharing these files. The [test manifest](../models/release/harmospec_test.json) pins the file sizes and SHA-256 hashes independently of the ten inference files.

```bash
python scripts/maintenance/verify_models.py --with-test
python -m scripts.evaluation.harmospec_test
python -m scripts.evaluation.check_harmospec_scores results/harmospec-test
```

The evaluation command alone needs only `checkpoints/harmonet.safetensors`, three metadata files and both test files. Use `--model-dir` or `HARMONY_MODEL_DIR` to select a different model directory. It builds a temporary LMDB, calls the same prediction and scoring functions as `regression_eval.py`, and checks the complete record order, 3,343 IR and 252 Raman scores, 1,921 molecules and 18 condition groups. Each mean must be within 0.00001 of the CPU reference and round to the reported three decimals. A new output directory is required for each run.

To use the original CLI with a persistent copy, run `python -m scripts.evaluation.harmospec_test --export-lmdb .` in the source checkout. This creates the dataset directory below only if it does not already exist. The exported LMDB retains the original records and may have a different binary hash because database page layout varies by platform.

## Training and evaluation assets

Training and validation splits must be prepared separately. [HarmoSpec preparation](../scripts/harmospec/README.md) describes processing independently obtained inputs. The source contains small evaluation panel manifests and published aggregate values. The source checkout contains no measured spectra. The companion test split is for the forward benchmark. Neither checkout includes inverse answer keys or agent transcripts.

| Workflow | Required files |
| --- | --- |
| Stage A | `datasets/qme14s-sp/` or `datasets/qme14s-opt/` with the corresponding LMDB splits |
| Stage B | `datasets/harmospec-v3-eqv3-fullml-direct-force/{train,val,test}.lmdb` with the three training metadata files in the same directory |
| Reference comparison | HarmoSpec v3 with the selected quantum-reference inputs |
| Structure proposals | A [separate Vib2Mol-v1 installation](INVERSE.md) |
| Figures | Experiment-specific predictions, masks, timings or aggregate tables required by each script |

Keep the split assignments, modality labels (IR 0, Raman 1) and measured-region masks intact. Unobserved regions carry no intensity target. The reported means use one cosine per spectrum. Smooth each raw model prediction once with SciPy's Savitzky–Golay filter (14 points, order 3, interpolation at the edges), clamp negative intensities and min–max normalize prediction and reference independently over valid measured points. Do not smooth the reference. The quick-start CSV contains already processed predictions.

The training code writes `checkpoints/<dataset>/<task>/<model>/<run>/`. Choose a validation-selected epoch checkpoint for evaluation and `latest.pth` for training resume. The released model state can initialize compatible models via `--base-model-path`. Use trusted sources for LMDB and legacy PyTorch checkpoints, which rely on Python serialization.

Original HARMONY software, separately supplied weights, and source datasets have distinct distribution terms. See [NOTICE](../NOTICE).
