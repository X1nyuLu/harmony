# Installation

## Scientific environment

Commands assume a Linux source checkout and Python 3.12. The development stack
uses PyTorch 2.8, CUDA 12.9, torch-geometric 2.6.1 and e3nn 0.5.7. Other
combinations require matching native-extension builds; they are not validated
by the lightweight source checks.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements/pyg-cu129.txt
python -m pip install -r requirements.txt
python -m pip check
```

For CPU or another CUDA version, choose PyTorch and wheels using the official
[PyTorch installer](https://pytorch.org/get-started/locally/) and
[PyG installation instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).
This checkout imports `torch_cluster` and `torch_scatter` directly, so they
are needed even when a newer PyG installation treats them as optional.
Do not silently upgrade the entire PyG stack to obtain a different ABI.

If the existing local `appendix/` wheelhouse is available, substitute
`requirements/pyg-local-cu129.txt` for `requirements/pyg-cu129.txt` above.
For a network-isolated machine, prepare a wheelhouse on a matching platform
and install using `pip --no-index --find-links /path/to/wheels`; local wheels
must match Python, PyTorch, CUDA and architecture.

Check the runtime without loading experimental data or checkpoints:

```bash
python -c "import torch, torch_cluster, torch_scatter, e3nn; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python main.py --help
python regression_eval.py --help
```

These are import checks, not a trained-model prediction test. Follow
[Data and models](DATA_AND_MODELS.md) for the required assets.

## CPU example environment

The bundled ethanol example was run on macOS arm64 with Python 3.12.11, PyTorch 2.14.1,
torchvision 0.29.1, PyG 2.6.1, e3nn 0.5.7, NumPy 1.26.4, SciPy 1.17.1, RDKit 2026.3.6,
ASE 3.29.0 and safetensors 0.8.0. Its native extensions were torch-cluster 1.6.3,
torch-scatter 2.1.2 and torch-sparse 0.6.18. These are observed versions for one
CPU environment. The CUDA wheel lists above are specific to Linux.

Choose the native builds for the installed PyTorch version. For CPU prediction
pass `--device cpu`. Setting `OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1` can
reduce overhead on small molecules. See the [ethanol example](../README.md#run-the-ethanol-example)
to compare a complete run with its saved prediction. The example check uses a
cosine threshold of 0.99 for each predicted channel to catch large regressions
while allowing differences between numerical libraries and conformer generation.

## Optional components

- **MCP:** install `harmony_mcp/requirements.txt` into the scientific environment;
  see [deployment](../harmony_mcp/DEPLOYMENT.md).
- **Vib2Mol:** use a separate environment with a compatible PyTorch installation
  and `harmony_mcp/requirements-inverse.txt`, plus the sibling Vib2Mol-v1 source
  and tokenizers. This preserves the native decoder's Transformers dependencies.
- **MD:** install `requirements/md.txt` only when using `md/`; then run
  `python -m pip check` and follow [the MD guide](../md/README.md).
- **Tests:** install `requirements/dev.txt`. Release-tool unit tests use only
  the standard library and do not require these packages.

The requirements specify the established scientific versions where known;
they are not a complete cross-platform lockfile. Save `pip freeze`, hardware
information, the code commit and checkpoint hashes with each new experiment.
