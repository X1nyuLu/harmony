# Forward model files and data

## Obtain and verify the model

The GitHub checkout contains three [metadata files](../metadata/) and the [test split](../test/README.md) as ordinary Git files. The Hugging Face checkout, `harmony-hf/`, contains the seven weights under `checkpoints/`, the model card and Git configuration. The [forward manifest](../models/release/manifest.json) in GitHub pins the weights and metadata by size and SHA-256. Run commands from `harmony/` in the [scientific environment](INSTALLATION.md).

With a full Git checkout, materialize the weights and verify their contents.

```bash
git -C ../harmony-hf lfs pull
python scripts/maintenance/verify_models.py
```

For an offline snapshot with materialized weights, run only the verifier. To change the weights location, set `HARMONY_MODEL_DIR` to the directory containing `checkpoints/`. The verifier and benchmark also accept `--model-dir`. Both options leave `metadata/` and `test/` in the GitHub checkout.

To download only the seven weights from the Hub, set `HARMONY_HF_REPO` to the model ID and `HARMONY_HF_REVISION` to its commit hash. Use a separate snapshot directory.

```bash
python -m pip install huggingface_hub
export HARMONY_MODEL_DIR="$PWD/../harmony-model-snapshot"
python scripts/maintenance/verify_models.py \
  --repo-id "$HARMONY_HF_REPO" --revision "$HARMONY_HF_REVISION"
```

By default the verifier checks seven weights and three local metadata files. Add `--with-test` to check the two local test data files as well. The verifier catches unresolved Git LFS pointers and checksum mismatches. Only `--repo-id` triggers a download.

| Component | Files | How they are used |
| --- | --- | --- |
| Geometry | `energy.safetensors`, `forces.safetensors` | Separate direct predictors trained on QMe14S single-point data |
| Harmonic spectra | `Hi.safetensors`, `Hij.safetensors`, `dedipole.safetensors`, `depolar.safetensors` | Hessian blocks and electrical derivatives trained on QMe14S optimized geometries |
| Experimental spectra | `harmonet.safetensors` | HarmoSpec v3, direct-force harmonic inputs, patch-boundary loss, epoch 99 |
| Conditioning | `metadata_schema.json`, `metadata_vocab.json`, `metadata_train_stats.json` | Encoding and numerical normalization for this exact HarmoNet training split |

The seven weight files total 1,033,734,678 bytes. They contain model tensors and registered buffers at their original precision. They omit optimizer and scheduler state. Use the matching GitHub metadata for the selected HarmoNet. The retrieval verifier uses different normalization statistics, even where the vocabulary matches.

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
- `preparation` and the two matrix fields use the categories in the [metadata vocabulary](../metadata/metadata_vocab.json). Only use `none` if an absent matrix is explicit. Omitted categorical values become `unknown`.
- `matrix_boundary_cm1` is the transition wavenumber between the two media. Supply a number in 400–4,000 cm⁻¹ or leave it out.
- To compare several conditions, supply an array of objects under either modality. Each produces its own output column. The CLI's `--list-metadata` option previews conditions without loading a model.
- The default prediction makes no assumption about missing conditions. The optional `--common-metadata` mode instead enumerates frequent training conditions, which requires a separate `--metadata-dataset-dir` with `train.lmdb` and its matching metadata.

## Fixed HarmoSpec test split

The GitHub [test directory](../test/README.md) contains `records.jsonl` and `spectra.npz` with molecular SMILES, measurement conditions, precomputed harmonic inputs, measured targets and masks. The [test manifest](../models/release/harmospec_test.json) pins both files. Review the [data notice](../DATA_NOTICE.md) before sharing them.

```bash
python scripts/maintenance/verify_models.py --with-test
python -m scripts.evaluation.harmospec_test
python -m scripts.evaluation.check_harmospec_scores results/harmospec-test
```

The evaluation command alone requires only `checkpoints/harmonet.safetensors` from Hugging Face, plus the three metadata and two test data files from GitHub. It builds a temporary LMDB, calls the same prediction and scoring functions as `regression_eval.py`, and checks the complete record order, 3,343 IR and 252 Raman scores, 1,921 molecules and 18 condition groups. Each mean must be within 0.00001 of the CPU reference and round to the reported three decimals. A new output directory is required for each run.

To use `regression_eval.py` with a persistent copy, export the split from the GitHub checkout. This step requires no weights.

```bash
python -m scripts.evaluation.harmospec_test --export-lmdb .
```

This creates `datasets/harmospec-v3-eqv3-fullml-direct-force/test.lmdb` and copies the three metadata files alongside it. The destination dataset directory must be new. The exported records match the supplied split, though the database hash can vary with the platform's page layout.

## Training and evaluation assets

Prepare training and validation splits separately. [HarmoSpec preparation](../scripts/harmospec/README.md) describes processing independently obtained inputs. The bundled split covers the forward benchmark only. Neither checkout includes inverse answer keys or agent transcripts.

| Workflow | Required files |
| --- | --- |
| Stage A | `datasets/qme14s-sp/` or `datasets/qme14s-opt/` with the corresponding LMDB splits |
| Stage B | `datasets/harmospec-v3-eqv3-fullml-direct-force/{train,val,test}.lmdb` with the three training metadata files in the same directory |
| Reference comparison | HarmoSpec v3 with the selected quantum-reference inputs |
| Structure proposals | A [separate Vib2Mol-v1 installation](INVERSE.md) |
| Figures | Experiment-specific predictions, masks, timings or aggregate tables required by each script |

Keep the split assignments, modality labels (IR 0, Raman 1) and measured-region masks intact. Unobserved regions carry no intensity target. The reported means use one cosine per spectrum. Smooth each raw model prediction once with SciPy's Savitzky–Golay filter (14 points, order 3, interpolation at the edges), clamp negative intensities and min–max normalize prediction and reference independently over valid measured points. Do not smooth the reference. The quick-start CSV contains already processed predictions.

The training code writes `checkpoints/<dataset>/<task>/<model>/<run>/`. Choose a validation-selected epoch checkpoint for evaluation and `latest.pth` for training resume. The released model state can initialize compatible models via `--base-model-path`. Use trusted sources for LMDB and legacy PyTorch checkpoints, which rely on Python serialization.

See [NOTICE](../NOTICE) for software attribution and the [data notice](../DATA_NOTICE.md) for data and model terms.
