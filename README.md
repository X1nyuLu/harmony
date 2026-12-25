# HARMONY

**Predict infrared and Raman spectra from a molecular structure.** Give HARMONY a SMILES string and, when known, the sample conditions. It returns two normalized spectra on a common grid of 1,024 wavenumbers from 400 to 4,000 cm⁻¹, along with the optimized geometry and intermediate harmonic spectra.

[Installation](documentation/INSTALLATION.md) · [Model files](documentation/DATA_AND_MODELS.md) · [Test split](#reproduce-the-forward-benchmark) · [Training](#training-and-evaluation) · [MCP tools](harmony_mcp/README.md) · [Inverse integration](documentation/INVERSE.md) · [Citation](#citation)

![Harmonic inputs and HarmoNet predictions for neat liquid ethanol](examples/ethanol.png)

*Ethanol, SMILES `CCO`, neat liquid. Both curves in each panel are computed. The gray trace is the harmonic input and the colored trace is the predicted experimental spectrum.* [Download the plotted values](examples/ethanol.csv) · [Recreate the plot](examples/plot_ethanol.py)

## Run the ethanol example

Install the [scientific environment](documentation/INSTALLATION.md) and place the Hugging Face model checkout alongside this GitHub repository. GitHub supplies the code, [metadata](metadata/) and [HarmoSpec test split](test/README.md) through ordinary Git. Hugging Face supplies the seven Safetensors weights. No training dataset, API key or inverse model is needed for prediction.

```text
parent/
├── harmony/                 # GitHub
│   ├── metadata/            # schema, vocabulary and training statistics
│   └── test/                # fixed forward benchmark
└── harmony-hf/              # Hugging Face
    └── checkpoints/         # seven model weights
```

From `harmony/`, run these commands with the environment active.

```bash
python scripts/maintenance/verify_models.py
python -m scripts.harmospec.predict_smiles \
  --smiles CCO --molecule-id ethanol --device cpu \
  --metadata-json examples/ethanol.json
python examples/check_ethanol.py
```

Use `--device cuda:0` on a compatible GPU. If your weights live elsewhere, set `HARMONY_MODEL_DIR` to the directory containing `checkpoints/`. The [model guide](documentation/DATA_AND_MODELS.md) covers Hub downloads and Git LFS verification.

Open `results/smiles_predictions/ethanol/` to inspect the output.

| File | Contents |
| --- | --- |
| `spectra.csv` | Wavenumber, harmonic IR and Raman, then a prediction column for each condition and modality |
| `spectra.npz` | Raw and normalized predictions, harmonic spectra, atomic numbers and coordinates |
| `spectra.png` | Comparison plot for each condition |
| `optimized.xyz` | Relaxed geometry in ångströms |
| `report.json` | Measurement conditions, convergence, mode diagnostics and model settings |

Omitting `--metadata-json` marks conditions as unknown. To supply different conditions for IR and Raman, pass a JSON object with `ir` and `raman` keys. A missing matrix is different from a measured absence of matrix. Use `"unknown"` for the former and `"none"` for the latter. See [examples and vocabulary](documentation/DATA_AND_MODELS.md#measurement-conditions).

## How it works

1. RDKit proposes conformers. Separate EquiformerV3 models predict energies and direct forces for relaxation.
2. Four more EquiformerV3 models predict the diagonal and off-diagonal Hessian blocks and the dipole and polarizability derivatives. Normal-mode analysis converts those tensors into harmonic IR and Raman spectra.
3. HarmoNet combines the harmonic input with the heavy-atom graph and measurement metadata. The released model uses the SEAM checkpoint at epoch 99. A single Savitzky–Golay pass with a 14-point window and a cubic polynomial precedes clipping and normalization.

### Reproduce the forward benchmark

With the two checkouts above and the scientific environment activated, run

```bash
python -m scripts.evaluation.harmospec_test
```

This offline CPU command checks the epoch-99 HarmoNet weight and the local [test files and metadata](documentation/DATA_AND_MODELS.md#fixed-harmospec-test-split). It evaluates Stage B on precomputed harmonic inputs and writes two per-record tables and `summary.json` to `results/harmospec-test/`. Use `--output` with a new directory to repeat. The benchmark excludes Stage A timing, inverse inference and peptide adaptation.

The HARMONY manuscript reports the following results on the scaffold-disjoint HarmoSpec test split of 1,921 molecules. Each spectrum contributes one cosine score over its valid measured region after separate normalization. The two modalities have different record counts.

| Modality | Spectra | Mean cosine |
| --- | ---: | ---: |
| Infrared | 3,343 | 0.912481 |
| Raman | 252 | 0.909501 |

These are reported test-set means. The bundled ethanol example checks the software and model pairing. It contains no measured spectrum. Use caution with unusual chemistries, poorly constrained conformers, mixtures and missing measurement conditions. Inspect geometry convergence and imaginary modes before interpreting a prediction. Spectral similarity alone cannot establish molecular identity.

## Training and evaluation

Training requires independently prepared LMDB splits. See the [dataset workflow](scripts/harmospec/README.md) and [asset contracts](documentation/DATA_AND_MODELS.md#training-and-evaluation-assets). Run from the checkout root so `config.yaml` and `datasets/` resolve correctly.

Train one direct Stage-A head, here the dipole derivative. The bare `--grad-props` flag selects direct prediction.

```bash
python main.py --train --launch base \
  --model equiformer_v3_l6_c128_d6 --ds qme14s-opt \
  --task dedipole --grad-props --epoch 200 \
  --batch-size 128 --lr 5e-4 --seed 624 --device cuda:0
```

For Stage B training and the lower-level evaluation CLI, prepare the corresponding LMDB splits and metadata with the direct-force workflow. To run only the evaluation command below, [export the bundled test split](documentation/DATA_AND_MODELS.md#fixed-harmospec-test-split) first.

```bash
python main.py --train --launch regression \
  --model harmonet_graph_crossattn_all_heavy_nodes_seam \
  --ds harmospec-v3-eqv3-fullml-direct-force --task exp_ir-exp_raman \
  --epoch 150 --batch-size 64 --lr 1e-4 --seed 624 --device cuda:0

python regression_eval.py \
  --ckpt ../harmony-hf/checkpoints/harmonet.safetensors \
  --ds harmospec-v3-eqv3-fullml-direct-force --task exp_ir exp_raman \
  --split test --sg-window 14 --sg-order 3 \
  --device cuda:0 --save-dir results/harmonet-test
```

For a map of the research modules, including figure generation and optional molecular dynamics, see the [repository guide](documentation/REPOSITORY.md). Figure scripts need their own evaluation outputs. The [contribution guide](CONTRIBUTING.md) and [release checks](documentation/RELEASING.md) describe test coverage.

## Citation

Xinyu Lu, Bowen Li, Yi Rong, Qingling Zhou, Xingbo Tang, Menghan Li, Yuqiang Li, Guokun Liu, Tong Zhu, Bin Ren and Hao Ma. *HARMONY: an efficient and accurate deep learning framework for prediction of experimental vibrational spectra*. See [CITATION.cff](CITATION.cff) for the software citation.

## License

The [MIT license](LICENSE) covers original HARMONY code. [NOTICE](NOTICE) and [third-party texts](licenses/) describe upstream components. Separate terms apply to the weights, metadata and experimental spectra. Review the [data notice](DATA_NOTICE.md) before sharing this repository or its contents.
