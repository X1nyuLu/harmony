<h1 align="center">
  <img src="./documentation/assets/ethanol-ir.svg" alt="" width="18%">&nbsp;HARMONY&nbsp;<img src="./documentation/assets/ethanol-raman.svg" alt="" width="18%">
</h1>

<p align="center">
  <strong>An efficient and accurate deep learning framework for prediction of experimental vibrational spectra</strong>
</p>

<p align="center">
  <a href="./documentation/DATA_AND_MODELS.md"><img src="./documentation/assets/checkpoints.svg" alt="Hugging Face checkpoints"></a>&nbsp;
  <a href="./test/README.md"><img src="./documentation/assets/harmospec.svg" alt="HarmoSpec test set"></a>&nbsp;
  <a href="./LICENSE"><img src="./documentation/assets/license.svg" alt="MIT license for the code"></a>
</p>

## Overview

**HARMONY** predicts experimental **infrared (IR) and Raman spectra** from a SMILES string. Our [two-stage framework](documentation/assets/harmony.svg) uses six EquiformerV3 models to optimize the molecular geometry and predict the tensors needed for normal-mode analysis. **HarmoNet** combines the resulting harmonic spectra with the molecular graph and measurement conditions to predict the observed bands.

On the [HarmoSpec test set](#evaluation) of 1,921 molecules, mean cosine similarity is **0.912 for IR** and **0.910 for Raman**.

<p align="center">
  <picture>
    <source media="(max-width: 760px)" srcset="./documentation/assets/fig2-acd-mobile.svg">
    <img src="./documentation/assets/fig2-acd.svg" width="100%" alt="For 45 molecules with gas-phase IR spectra, HARMONY averages 0.915 cosine similarity and 2.09 s per molecule. The cosine similarities are 0.963 for 1-chloropropan-2-ol and 0.973 for quinolin-8-yl acetate.">
  </picture>
</p>

<p align="center"><em><a href="./documentation/assets/fig2-acd.svg">Fig. 2.</a> Gas-phase IR benchmark on 45 molecules. Predictions appear in color and measurements in gray.</em></p>

> [Vib2Mol](https://github.com/X1nyuLu/vib2mol) proposes molecular structures from spectra. HARMONY [verifies the candidates](documentation/INVERSE.md) by comparing predicted and measured spectra.

## Quick start

### Installation

Our reference environment uses Python 3.12, PyTorch 2.8.0 and CUDA 12.9 on Linux. Run all commands from the repository root.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements/pyg-cu129.txt
python -m pip install -r requirements.txt
```

For CPU inference or other CUDA versions, see the [installation guide](documentation/INSTALLATION.md) for the matching PyTorch and PyG packages.

### Datasets and checkpoints

* **GitHub** includes the [HarmoSpec test set](test/README.md) and the [metadata](metadata/) used by HarmoNet.
* **Hugging Face** provides the [pretrained checkpoints](documentation/DATA_AND_MODELS.md) for six EquiformerV3 models and HarmoNet.

Place the weights in `../harmony-hf/checkpoints/` or set `HARMONY_MODEL_DIR` to the directory containing `checkpoints/`.

For [HarmoSpec evaluation](#evaluation) you only need `harmonet.safetensors` (9.1 MB). For **prediction from SMILES**, download all seven checkpoints (1.03 GB) and verify them with the following command.

```bash
python scripts/maintenance/verify_models.py --with-test
```

### Run the ethanol example

For example, predict the IR and Raman spectra of [neat liquid ethanol](examples/ethanol.json) (`CCO`).

```bash
python -m scripts.harmospec.predict_smiles \
    --smiles CCO \
    --molecule-id ethanol \
    --metadata-json examples/ethanol.json \
    --device cpu
```

The optimized geometry, harmonic spectra and predicted spectra are saved in `results/smiles_predictions/ethanol/`. Run `python examples/check_ethanol.py` to compare your predictions with the [reference output](examples/ethanol.csv).

<details>
<summary><strong>IR and Raman spectra of ethanol</strong></summary>

<p align="center">
  <img src="./examples/ethanol.png" alt="Harmonic inputs and HarmoNet predictions for the IR and Raman spectra of neat liquid ethanol" width="100%">
</p>

The gray curves show the calculated harmonic spectra and the colored curves show the HarmoNet predictions. [Reproduce the plot](examples/plot_ethanol.py).

</details>

For your own molecule, change `--smiles` and `--molecule-id`. Omit `--metadata-json` if the conditions are unknown, or [specify different conditions for IR and Raman](documentation/DATA_AND_MODELS.md#measurement-conditions). Use `--device cuda:0` for GPU inference.

## Evaluation

We provide the harmonic inputs, experimental spectra and measurement conditions for all 3,595 test records. Run the following command on CPU to reproduce the **IR and Raman cosine similarities in Fig. 4D**.

```bash
python -m scripts.evaluation.harmospec_test
```

| HarmoSpec test set | Spectra | Mean cosine similarity |
| :--- | ---: | ---: |
| IR | 3,343 | 0.912481 |
| Raman | 252 | 0.909501 |

The script evaluates **HarmoNet** on precomputed harmonic spectra. It writes per-spectrum scores and `summary.json` to `results/harmospec-test/`. Use `--output` with a new directory for subsequent runs.

## Training

We train HARMONY in two stages. Prepare the [training and validation splits](documentation/DATA_AND_MODELS.md#training-and-evaluation-assets) separately using the [data preparation scripts](scripts/harmospec/README.md).

### Stage 1. Harmonic spectrum prediction on QMe14S

For example, train EquiformerV3 to predict dipole derivatives at optimized geometries.

```bash
python main.py --train \
    --launch base \
    --model equiformer_v3_l6_c128_d6 \
    --ds qme14s-opt \
    --task dedipole \
    --epoch 200
```

### Stage 2. Experimental spectrum prediction on HarmoSpec

Train HarmoNet jointly on IR and Raman spectra.

```bash
python main.py --train \
    --launch regression \
    --model harmonet_graph_crossattn_all_heavy_nodes_seam \
    --ds harmospec-v3-eqv3-fullml-direct-force \
    --task exp_ir-exp_raman
```

See [`config.yaml`](config.yaml) for the training hyperparameters.

<details>
<summary><strong>Repository structure</strong></summary>

| Path | Description |
| --- | --- |
| [`models/`](models/) | EquiformerV3, HarmoNet and baseline models |
| [`trainers/`](trainers/) | Training procedures for both stages |
| [`scripts/harmospec/`](scripts/harmospec/) | HarmoSpec preparation and prediction from SMILES |
| [`scripts/evaluation/`](scripts/evaluation/) | Test set evaluation and score verification |
| [`test/`](test/) | HarmoSpec test records, spectra and masks |
| [`metadata/`](metadata/) | Measurement vocabulary, schema and normalization statistics |
| [`harmony_mcp/`](harmony_mcp/README.md) | MCP tools for spectrum prediction and candidate verification |
| [`vib2mol_harmony/`](vib2mol_harmony/README.md) | Integration with Vib2Mol |

See the [repository guide](documentation/REPOSITORY.md) for additional experiments. To use [`regression_eval.py`](regression_eval.py), [export the test split to LMDB](documentation/DATA_AND_MODELS.md#fixed-harmospec-test-split) first.

</details>

## Citation

If you use HARMONY in your research, please cite our manuscript.

```bibtex
@unpublished{LuHARMONY,
    author = {Lu, Xinyu and Li, Bowen and Rong, Yi and Zhou, Qingling and
              Tang, Xingbo and Li, Menghan and Li, Yuqiang and Liu, Guokun and
              Zhu, Tong and Ren, Bin and Ma, Hao},
    title  = {{HARMONY}: an efficient and accurate deep learning framework
              for prediction of experimental vibrational spectra},
    note   = {Manuscript}
}
```

## Acknowledgements

This work was supported by the National Natural Science Foundation of China (Grant Nos. 22595412, 22474117, 92570205 and 92461313), the Fundamental Research Funds for the Central Universities (Grant No. 20720250080), the Chuangqi Program of the Shanghai Innovation Institute, and the Shanghai Municipal Education Commission.

## License

The [MIT license](LICENSE) covers our code. See [NOTICE](NOTICE) for third-party software and [DATA_NOTICE.md](DATA_NOTICE.md) for the terms governing model weights and experimental data.

## Contact

**Xinyu Lu**<br>
[xinyulu@stu.xmu.edu.cn](mailto:xinyulu@stu.xmu.edu.cn)
