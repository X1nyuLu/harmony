# MD module (SchNetPack / DetaNet-MD port)

Integrates the molecular-dynamics + vibrational-spectra workflow of
[WeiHuQLU/DetaNet-MD](https://github.com/WeiHuQLU/DetaNet-MD) into this
repository. Native HARMONY weights load through `models.build_model`; the
official upstream QMe14S `ef7.pth` and `dipole7.pth` use a separate, strict
adapter in `md/upstream_detanet.py`.

**Single backend:** SchNetPack (NHC thermostat, HDF5 trajectories). The former
ASE Langevin + NPZ path has been removed.

| Upstream DetaNet-MD | This package |
|---------------------|--------------|
| `md/DetaNetCalculator.py` | `md/DetaNetCalculator.py` |
| `md/DetaNetMD.py` | `md/DetaNetMD.py` |
| `md/models_load.py` | `md/models_load.py` + `md/model_wrappers.py` → `models.build_model` |
| `md/hdf5_property.py` | `md/hdf5_property.py` |
| `md/Spectrum.py` | `md/Spectrum.py` |

## Stack

- Integrator: **VelocityVerlet** (fs timestep)
- Thermostat: **NHC** (Nose–Hoover chain)
- Logging: **HDF5** (`simulation.hdf5`) via SchNetPack `FileLogger`
- Neighbor list: ASE neighbor list inside SchNetPack `NeighborListMD`
- IR/Raman: SchNetPack spectrum classes + optional RDKit plot panel

Requires: `schnetpack`, `ase`, `h5py`.

## Layout

| File | Role |
|------|------|
| `models_load.py` | Load energy / force / dipole / polar checkpoints |
| `model_wrappers.py` | PyG `Data` bridge for SchNetPack `(z, pos, batch)` API |
| `upstream_detanet.py` | Strict official QMe14S checkpoint adapter and provenance |
| `DetaNetCalculator.py` | SchNetPack calculator wrapping this repo's models |
| `DetaNetMD.py` | MD / RPMD runners + default params |
| `hdf5_property.py` | Read properties from `simulation.hdf5` |
| `Spectrum.py` | IR & Raman from dipole / polarizability |
| `export_traj.py` | HDF5 → extxyz / GIF / NPZ |
| `plot_spectrum_figure.py` | Molecule (RDKit) \| spectrum PNG |
| `run_md.py` | CLI for MD |
| `run_spectrum.py` | CLI for spectra |
| `run_animate.py` | CLI for trajectory animation |

## Quick start

### Official DetaNet-MD/QMe14S gas-phase IR

The local files are expected at
`checkpoints/external/detanet_md/qme14s/{ef7,dipole7}.pth`. Their expected
SHA256 values and upstream commit are recorded in the adjacent
`provenance.json`.

```bash
python -m md.run_md \
  --checkpoint-family detanet-md-qme14s \
  --atoms molecule.xyz \
  --workdir md_runs/detanet_md_demo \
  --n-steps 50000 --temperature 300 --time-step 0.5 \
  --device cuda:0
```

This path uses the official QMe14S energy/force and dipole weights. The active
adapter restores the training graph convention (`r_i-r_j`, 120 neighbours),
infers radial-basis size from the actual state dict, and requires a strict
parameter load. It does not import anything from `archive/` at runtime.

### 1. Run MD (recommended joint E/F + dipole)

```bash
python -m md.run_md \
  --atoms md_runs/qme14s_sp_test/mol0.xyz \
  --energy-forces-ckpt checkpoints/qme14s-sp/energy-forces/equiformer_v3_l6_c128_d6_grad/<run>/epoch197.pth \
  --dipole-ckpt checkpoints/qme14s-sp/dipole/detanet_direct/<run>/epoch168.pth \
  --workdir md_runs/spk_c4h6o3 \
  --n-steps 50000 \
  --temperature 300 --time-step 0.5 \
  --device cuda:0
```

The joint gradient checkpoint returns energy and forces from one forward, so
both are on the same learned PES. Legacy independent `--energy-ckpt` and
`--force-ckpt` arguments remain available for old runs.

Shell wrappers: `md/example/run_spk_ir.sh`, `md/example/run_spk_eqv3_ir.sh`.

### 2. IR / Raman from HDF5

```bash
python -m md.run_spectrum \
  --hdf5 md_runs/spk_c4h6o3/simulation.hdf5 \
  --mode ir --resolution 4096 --skip-initial 10000 \
  --out md_runs/spk_c4h6o3/ir.npz \
  --plot md_runs/spk_c4h6o3/ir.png
```

### 3. Trajectory animation

```bash
# → extxyz + GIF (coords nm→Å automatically)
python -m md.run_animate \
  --hdf5 md_runs/spk_c4h6o3/simulation.hdf5 \
  --out-dir md_runs/spk_c4h6o3/anim \
  --stride 100 --fps 12

# only extxyz for OVITO / VMD / ASE view
python -m md.run_animate \
  --hdf5 md_runs/spk_c4h6o3/simulation.hdf5 \
  --out-dir md_runs/spk_c4h6o3/anim \
  --stride 50 --no-gif
```

Outputs under `anim/`:

- `trajectory.extxyz` — open in OVITO / VMD / `ase gui`
- `trajectory.gif` — quick preview
- `trajectory_A.npz` — positions in Å for custom plots

## Python API

```python
from ase.io import read
from md import MolecularDynamics, default_md_params

atoms = read("mol.xyz")
params = default_md_params(
    n_steps=50000,
    separate_energy_force=True,
    required_properties=["energy", "forces", "dipole_moment"],
)
md = MolecularDynamics(
    atoms,
    model_files=[energy_ckpt, force_ckpt, dipole_ckpt],
    md_params=params,
    md_workdir="md_runs/spk_demo",
    md_device="cuda:0",
)
md.run()
```

## Fixed 45-molecule accuracy/runtime benchmark

Prepare the exact HarmoSpec-v3 gas-phase test cohort shared with the DFT and
HarmoNet comparisons:

```bash
python scripts/harmospec/prepare_gas_ir_ai2md.py \
  --ds harmospec-v3 --split test \
  --cohort-csv scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv \
  --output-dir md_runs/gas_ir_detanet_md_qme14s_benchmark \
  --n-samples 45 --seed 624 --overwrite
```

Run one or more zero-based manifest ordinals serially on one GPU:

```bash
python scripts/harmospec/run_gas_ir_ai2md.py \
  --backend detanet-md-qme14s \
  --benchmark-dir md_runs/gas_ir_detanet_md_qme14s_benchmark \
  --ordinal 0 --ordinal 9 --ordinal 18 --ordinal 27 --ordinal 36 \
  --device cuda:0 --defer-collect
```

After all 45 trajectories finish:

```bash
python scripts/harmospec/run_gas_ir_ai2md.py \
  --backend detanet-md-qme14s \
  --benchmark-dir md_runs/gas_ir_detanet_md_qme14s_benchmark \
  --collect-only
```

Production defaults are 50,000 steps at 0.5 fs, 300 K, a 10,000-step burn-in,
and a 4096-point autocorrelation window. Per-sample trajectory QC, cosine,
warm runtime, and full wall time are retained.

### MACE-OFF23 MLMD baseline

MACE-OFF23 supplies the energy and forces used for propagation but does not
provide molecular dipoles.  The IR benchmark therefore holds the released
QMe14S DetaNet dipole head fixed and reports the method explicitly as
**MACE-OFF23 MD + QMe14S dipole**.  The cohort, RDKit initialization, NVT
settings, trajectory QC, spectral estimator, and timing scope are identical to
the DetaNet-MD run above.

```bash
# MACE 0.3.16 checkpoints require e3nn==0.4.4, whereas HARMONY uses 0.5.7.
# A system-site venv reuses the existing CUDA Torch, PyG, and SchNetPack while
# shadowing only the incompatible Python packages. Do not downgrade the main
# HARMONY environment.
python -m venv --system-site-packages .venv-mace
.venv-mace/bin/python -m pip install e3nn==0.4.4
.venv-mace/bin/python -m pip install --no-deps mace-torch==0.3.16

.venv-mace/bin/python - <<'PY'
from importlib.metadata import version
import e3nn
assert e3nn.__version__ == "0.4.4", e3nn.__version__
assert version("mace-torch") == "0.3.16", version("mace-torch")
print("MACE environment ready")
PY
```

Or create and verify the pinned environment with one command:

```bash
bash scripts/harmospec/install_mace_md_env.sh
```

The benchmark launcher automatically re-executes itself with `.venv-mace`
when `--backend mace-off23-qme14s-dipole` is selected. Subsequent commands can
therefore use normal `python`; HARMONY's e3nn 0.5.7 and MACE's e3nn 0.4.4 never
share a process.

```bash

python scripts/harmospec/prepare_gas_ir_ai2md.py \
  --ds harmospec-v3 --split test \
  --cohort-csv scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv \
  --output-dir md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark \
  --n-samples 45 --seed 624 --overwrite

# Smoke test before launching the full panel.
python scripts/harmospec/run_gas_ir_ai2md.py \
  --backend mace-off23-qme14s-dipole \
  --benchmark-dir md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark \
  --ordinal 0 --device cuda:0 \
  --n-steps 2000 --skip-initial 400 --resolution 1024 --overwrite

# Production example: one of 15 size-balanced workers. Each receives three
# rows; launch shard-index 0,...,14 independently.
python scripts/harmospec/run_gas_ir_ai2md.py \
  --backend mace-off23-qme14s-dipole \
  --benchmark-dir md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark \
  --shard-index 0 --num-shards 15 \
  --device cuda:0 --defer-collect

# Run once after all workers finish.
python scripts/harmospec/run_gas_ir_ai2md.py \
  --backend mace-off23-qme14s-dipole \
  --benchmark-dir md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark \
  --collect-only
```

The default MACE model is the shared local checkpoint
`checkpoints/external/mace/MACE-OFF23_medium.model` in float32. This avoids
machine-local `~/.cache` paths and network downloads on compute nodes. Use
`--mace-model` with another local checkpoint path, and use
`--mace-default-dtype float64` only as an explicit precision ablation.

For protocol debugging, use the standalone official-component path below.
MACE-MDP's released IR tutorial is harmonic/Hessian based; this deliberately
tests the separate non-Hessian workflow recommended by the MACE developers:
MACE-OFF23 generates a trajectory and MACE-MDP evaluates the response after
the trajectory.  The script does not reuse the SchNetPack/DetaNet calculator
or HDF5 simulator.  It performs MACE-OFF23/ASE BFGS relaxation, ASE Langevin
equilibration, unthermostatted VelocityVerlet production, and batched MACE-MDP
response prediction.  A one-frame parity check against the public
`MACECalculator` interface is mandatory, and a separate comparison PNG is
written.

```bash
python scripts/harmospec/debug_mace_official_mlmd.py \
  --benchmark-dir md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark \
  --output-dir md_runs/gas_ir_mace_official_ase_debug \
  --ordinal 5 --device cuda:0 \
  --optimization-dtype float64 --md-dtype float32 --response-dtype float64 \
  --opt-fmax 0.002 --opt-steps 5000 \
  --equilibration-steps 2000 --n-steps 8000 \
  --skip-initial 0 --resolution 4096 --overwrite
```

## Notes

- Native mode uses this repo's trained checkpoints (PyG `Data` interface).
- `--checkpoint-family detanet-md-qme14s` is the only supported route for the
  official upstream `ef7.pth` and `dipole7.pth`; it requires both the pinned
  SHA256 digests and a strict state-dict load. The adapter uses the published
  E/F training configuration (`4 Angstrom`, 120 neighbours) and infers the
  dipole radial width from the released checkpoint. This intentionally avoids
  stale settings and a variable-name error in upstream `md/models_load.py`.
- RPMD: `RPMolecularDynamics` is available (fixed upstream `md_params` bug).
- EquiformerV3 MD needs `data.natoms` on the PyG batch (set automatically in wrappers).
- Not part of `main.py --launch`; SI / appendix only.
