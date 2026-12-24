#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
venv_dir="${repo_root}/.venv-mace"
base_python="${PYTHON:-python}"

"${base_python}" -m venv --system-site-packages "${venv_dir}"
"${venv_dir}/bin/python" -m pip install --upgrade pip
"${venv_dir}/bin/python" -m pip install --upgrade-strategy only-if-needed \
    'ase==3.28.0' \
    configargparse \
    GitPython \
    h5py \
    lmdb \
    matplotlib \
    matscipy \
    opt_einsum \
    orjson \
    pandas \
    prettytable \
    python-hostlist \
    PyYAML \
    torch-ema \
    torchmetrics \
    tqdm
"${venv_dir}/bin/python" -m pip install 'e3nn==0.4.4'
"${venv_dir}/bin/python" -m pip install --no-deps --force-reinstall \
    'mace-torch==0.3.16'

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "${venv_dir}/bin/python" - <<'PY'
from importlib.metadata import version
import ase
import orjson
import e3nn
import torch
from mace.calculators import mace_off
from mace.calculators.mace import MACECalculator

assert e3nn.__version__ == "0.4.4", e3nn.__version__
assert version("mace-torch") == "0.3.16", version("mace-torch")
print({
    "torch": torch.__version__,
    "ase": ase.__version__,
    "e3nn": e3nn.__version__,
    "mace-torch": version("mace-torch"),
    "orjson": orjson.__version__,
    "cuda_available": torch.cuda.is_available(),
    "mace_off_import": mace_off is not None,
    "mace_calculator_import": MACECalculator is not None,
})
PY

echo "MACE MD environment ready: ${venv_dir}"
