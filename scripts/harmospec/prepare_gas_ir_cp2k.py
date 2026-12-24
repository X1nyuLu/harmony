#!/usr/bin/env python3
"""Generate portable CP2K inputs for the fixed v3 test-only gas-IR panel.

The input follows the working Multiwfn-style CP2K spectroscopy protocol where
it is appropriate for isolated molecules:

1. ``geo_opt.inp`` relaxes the from-SMILES force-field geometry.
2. ``nvt.inp`` performs 5 ps of canonical equilibration.
3. ``nve_ir.inp`` keeps the equilibrated NVT positions but deliberately
   reinitializes velocities at the requested temperature before a 20 ps NVE
   production trajectory.  This prevents a statistically hot/cold final NVT
   snapshot from setting the temperature of the entire microcanonical run.
   The non-periodic total dipole is printed directly with
   ``DFT/PRINT/MOMENTS`` every step.  The portable, detailed text format is
   used because some packaged CP2K builds do not yet expose the newer
   ``FORMAT TRAJECTORY`` keyword even when their version string is recent.
4. ``raman_reftraj.inp`` optionally replays the production trajectory and
   evaluates the static polarizability tensor with CP2K linear response.  The
   tensor autocorrelation is the Raman observable.

The periodic crystal cell, all-electron PBE0 setup, and inline polarizability
evaluation in the reference example are deliberately not copied: this panel
contains isolated gas-phase molecules, and evaluating linear-response
polarizabilities at all 40,000 production steps would be unnecessarily
expensive.  IR and Raman still use the exact same nuclear trajectory.

No experimental intensity is used to construct an input.  Experimental IDs
are consulted only to audit the fixed cohort's current HarmoSpec split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import lmdb
import numpy as np
import pandas as pd
from rdkit import Chem


DEFAULT_MANIFEST = Path("md_runs/gas_ir_v3_test_cp2k_45/manifest.csv")
DEFAULT_OUTPUT = Path("md_runs/gas_ir_v3_test_cp2k_inputs")
DEFAULT_COHORT = Path("scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv")
DEFAULT_HARMOSPEC = Path("datasets/harmospec-v3")
DEFAULT_CP2K_DATA = Path(__file__).resolve().parent / "assets" / "cp2k_2024.2"
EXPECTED_PANEL_SIZE = 45

GTH_VALENCE = {
    "H": 1,
    "C": 4,
    "N": 5,
    "O": 6,
    "F": 7,
    "P": 5,
    "S": 6,
    "Cl": 7,
    "Br": 7,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--cohort-csv", type=Path, default=DEFAULT_COHORT,
        help="Immutable 45-molecule cohort used to reject panel drift.",
    )
    parser.add_argument(
        "--harmospec-dir", type=Path, default=DEFAULT_HARMOSPEC,
        help="Dataset whose train/val/test membership is recorded in output.",
    )
    parser.add_argument(
        "--skip-harmospec-check", action="store_true",
        help="Allow input generation on a machine without the HarmoSpec LMDBs.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--cp2k-data-dir", type=Path, default=DEFAULT_CP2K_DATA,
        help="Pinned CP2K data files copied into the portable bundle.",
    )
    parser.add_argument("--geo-opt-steps", type=int, default=200)
    parser.add_argument("--equilibration-steps", type=int, default=10_000)
    parser.add_argument("--production-steps", type=int, default=40_000)
    parser.add_argument("--timestep-fs", type=float, default=0.5)
    parser.add_argument("--temperature-k", type=float, default=300.0)
    parser.add_argument(
        "--seed", type=int, default=624,
        help="Base seed for deterministic, sample-specific CP2K velocities.",
    )
    parser.add_argument("--raman-stride", type=int, default=8)
    parser.add_argument(
        "--vacuum-angstrom", type=float, default=4.0,
        help="Minimum vacuum padding on each side of the molecule.",
    )
    parser.add_argument(
        "--min-cell-angstrom", type=float, default=12.0,
        help="Lower bound for each side of the cubic non-periodic cell.",
    )
    parser.add_argument("--cutoff-ry", type=float, default=500.0)
    parser.add_argument("--rel-cutoff-ry", type=float, default=60.0)
    parser.add_argument("--scf-eps", type=float, default=1.0e-5)
    parser.add_argument("--scf-max", type=int, default=25)
    parser.add_argument("--outer-scf-max", type=int, default=10)
    parser.add_argument("--thermostat-timecon-fs", type=float, default=100.0)
    parser.add_argument("--restart-every", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def canonical_smiles(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return Chem.MolToSmiles(molecule, canonical=True)


def cp2k_seed(sample_id: str, stage: str, base_seed: int) -> int:
    """Return a stable positive CP2K seed for one sample and MD stage."""
    payload = f"{base_seed}:{sample_id}:{stage}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 2) + 1


def validate_fixed_panel(manifest: pd.DataFrame, cohort_path: Path) -> None:
    """Require exact identity with the immutable AI2MD/DFT common panel."""
    required = {
        "panel_index", "sample_id", "canonical_smiles", "experimental_id",
        "structure_path",
    }
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if len(manifest) != EXPECTED_PANEL_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_PANEL_SIZE} molecules, found {len(manifest)}"
        )
    for key in ("panel_index", "sample_id", "canonical_smiles", "experimental_id"):
        if manifest[key].duplicated().any():
            duplicates = manifest.loc[manifest[key].duplicated(False), key].tolist()
            raise ValueError(f"Duplicate {key} values: {duplicates}")

    with cohort_path.open(newline="", encoding="utf-8") as handle:
        cohort = list(csv.DictReader(handle))
    if len(cohort) != EXPECTED_PANEL_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_PANEL_SIZE} immutable cohort rows, "
            f"found {len(cohort)} in {cohort_path}"
        )
    expected = {
        (
            int(row["panel_index"]), str(row["sample_id"]),
            canonical_smiles(row["canonical_smiles"]),
        )
        for row in cohort
    }
    observed = {
        (
            int(row.panel_index), str(row.sample_id),
            canonical_smiles(row.canonical_smiles),
        )
        for row in manifest.itertuples(index=False)
    }
    if observed != expected:
        raise ValueError(
            "CP2K manifest has drifted from the immutable AI2MD/DFT cohort: "
            f"missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )


def audit_harmospec_membership(
        manifest: pd.DataFrame, dataset_dir: Path) -> dict[str, dict]:
    """Resolve every experimental ID against the current HarmoSpec split."""
    wanted = {
        str(row.experimental_id): {
            "sample_id": str(row.sample_id),
            "canonical_smiles": canonical_smiles(row.canonical_smiles),
        }
        for row in manifest.itertuples(index=False)
    }
    matches: dict[str, list[dict]] = defaultdict(list)
    for split in ("train", "val", "test"):
        path = dataset_dir / f"{split}.lmdb"
        if not path.is_file():
            raise FileNotFoundError(path)
        env = lmdb.open(
            str(path), subdir=False, readonly=True, lock=False,
            readahead=False, max_readers=1,
        )
        with env.begin() as transaction:
            length = pickle.loads(transaction.get(b"length"))
            for index in range(length):
                record = pickle.loads(transaction.get(str(index).encode("ascii")))
                experimental_id = str(record.get("experimental_id", ""))
                if experimental_id not in wanted:
                    continue
                record_smiles = canonical_smiles(
                    record.get("canonical_smiles") or record.get("smiles", "")
                )
                expected_smiles = wanted[experimental_id]["canonical_smiles"]
                if record_smiles != expected_smiles:
                    raise ValueError(
                        f"HarmoSpec identity mismatch for {experimental_id}: "
                        f"{record_smiles!r} != {expected_smiles!r}"
                    )
                if record.get("sample_phase") != "gas" or record.get("modality") != "ir":
                    raise ValueError(
                        f"{experimental_id} is no longer a gas-phase IR record"
                    )
                matches[experimental_id].append({
                    "split": split,
                    "record_index": index,
                    "source_record_id": str(record.get("source_record_id", "")),
                })
        env.close()

    membership = {}
    for experimental_id, identity in wanted.items():
        found = matches.get(experimental_id, [])
        if len(found) != 1:
            raise ValueError(
                f"Expected one HarmoSpec match for {experimental_id}, found {found}"
            )
        membership[identity["sample_id"]] = found[0]
    return membership


def read_xyz(path: Path):
    lines = path.read_text().splitlines()
    count = int(lines[0])
    atoms, coordinates = [], []
    for line in lines[2:2 + count]:
        fields = line.split()
        atoms.append(fields[0])
        coordinates.append([float(value) for value in fields[1:4]])
    if len(atoms) != count:
        raise ValueError(f"{path}: expected {count} atoms, read {len(atoms)}")
    return atoms, np.asarray(coordinates, dtype=np.float64)


def electronic_state(smiles: str, atoms: list[str]):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    charge = int(sum(atom.GetFormalCharge() for atom in molecule.GetAtoms()))
    electrons = sum(Chem.GetPeriodicTable().GetAtomicNumber(atom)
                    for atom in atoms) - charge
    multiplicity = 1 if electrons % 2 == 0 else 2
    return charge, multiplicity


def kind_blocks(elements: list[str]):
    blocks = []
    for element in sorted(elements, key=lambda value:
                          Chem.GetPeriodicTable().GetAtomicNumber(value)):
        if element not in GTH_VALENCE:
            raise KeyError(f"No GTH-PBE mapping for element {element}")
        blocks.append(f"""    &KIND {element}
      ELEMENT {element}
      BASIS_SET DZVP-MOLOPT-SR-GTH
      POTENTIAL GTH-PBE-q{GTH_VALENCE[element]}
    &END KIND""")
    return "\n".join(blocks)


def force_eval(project: str, structure_name: str, cell: float, elements,
               charge: int, multiplicity: int, cutoff: float,
               rel_cutoff: float, args, *, dipole: bool, polar: bool):
    dipole_block = ""
    if dipole:
        # For an isolated molecule, evaluate the ordinary position-operator
        # moment directly.  LOCALIZE/TOTAL_DIPOLE was removed after completed
        # trajectories showed repeated 2*cell/bohr localization-branch jumps
        # even with PERIODIC F.  Keep the long-supported detailed MOMENTS
        # format: FORMAT TRAJECTORY is absent from some packaged CP2K builds.
        # FILENAME beginning with '=' still gives one stable, exact output
        # path and COMMON_ITERATION_LEVELS keeps all MD steps in that file.
        dipole_block = """
    &PRINT
      &MOMENTS ON
        MAX_MOMENT 1
        FILENAME =dipole.dat
        COMMON_ITERATION_LEVELS 1
        ADD_LAST NO
        PERIODIC F
        REFERENCE COM
        &EACH
          MD 1
        &END EACH
      &END MOMENTS
    &END PRINT"""

    polar_block = ""
    if polar:
        polar_block = """
    &PROPERTIES
      &LINRES
        EPS {scf_eps:.1E}
        MAX_ITER 100
        PRECONDITIONER FULL_KINETIC
        &POLAR T
          DO_RAMAN T
          PERIODIC_DIPOLE_OPERATOR F
          &PRINT
            &POLAR_MATRIX ON
              FILENAME =polarizability.dat
              COMMON_ITERATION_LEVELS 1
              ADD_LAST NO
              &EACH
                MD 1
              &END EACH
            &END POLAR_MATRIX
          &END PRINT
        &END POLAR
      &END LINRES
    &END PROPERTIES""".format(scf_eps=args.scf_eps)

    return f"""&FORCE_EVAL
  METHOD Quickstep
  &DFT
    BASIS_SET_FILE_NAME ../cp2k_data/BASIS_MOLOPT
    POTENTIAL_FILE_NAME ../cp2k_data/GTH_POTENTIALS
    CHARGE {charge}
    MULTIPLICITY {multiplicity}
    UKS {'T' if multiplicity != 1 else 'F'}
    &QS
      METHOD GPW
      EPS_DEFAULT 1.0E-12
      EXTRAPOLATION ASPC
      EXTRAPOLATION_ORDER 3
    &END QS
    &MGRID
      NGRIDS 5
      CUTOFF {cutoff:.1f}
      REL_CUTOFF {rel_cutoff:.1f}
    &END MGRID
    &POISSON
      PERIODIC NONE
      POISSON_SOLVER MT
    &END POISSON
    &SCF
      SCF_GUESS ATOMIC
      EPS_SCF {args.scf_eps:.1E}
      MAX_SCF {args.scf_max}
      &OT
        MINIMIZER CG
        PRECONDITIONER FULL_ALL
        LINESEARCH 2PNT
        ENERGY_GAP 0.001
      &END OT
      &OUTER_SCF
        EPS_SCF {args.scf_eps:.1E}
        MAX_SCF {args.outer_scf_max}
      &END OUTER_SCF
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
      &VDW_POTENTIAL
        POTENTIAL_TYPE PAIR_POTENTIAL
        &PAIR_POTENTIAL
          TYPE DFTD3(BJ)
          PARAMETER_FILE_NAME ../cp2k_data/dftd3.dat
          REFERENCE_FUNCTIONAL PBE
        &END PAIR_POTENTIAL
      &END VDW_POTENTIAL
    &END XC
{dipole_block}
  &END DFT
  &SUBSYS
    &CELL
      ABC {cell:.3f} {cell:.3f} {cell:.3f}
      PERIODIC NONE
    &END CELL
    &TOPOLOGY
      COORD_FILE_FORMAT XYZ
      COORD_FILE_NAME {structure_name}
      &CENTER_COORDINATES T
      &END CENTER_COORDINATES
    &END TOPOLOGY
{kind_blocks(elements)}
  &END SUBSYS{polar_block}
&END FORCE_EVAL
"""


def external_restart(path: str, *, velocities: bool) -> str:
    return f"""&EXT_RESTART
  RESTART_FILE_NAME {path}
  RESTART_DEFAULT F
  RESTART_POS T
  RESTART_VEL {'T' if velocities else 'F'}
&END EXT_RESTART

"""


def geo_opt_input(sample_id, structure_name, cell, elements, charge,
                  multiplicity, args):
    return f"""&GLOBAL
  PROJECT {sample_id}_opt
  RUN_TYPE GEO_OPT
  PRINT_LEVEL LOW
&END GLOBAL

{force_eval(sample_id, structure_name, cell, elements, charge, multiplicity,
            args.cutoff_ry, args.rel_cutoff_ry, args,
            dipole=False, polar=False)}
&MOTION
  &GEO_OPT
    TYPE MINIMIZATION
    OPTIMIZER BFGS
    MAX_ITER {args.geo_opt_steps}
    MAX_FORCE 4.5E-4
    RMS_FORCE 3.0E-4
    MAX_DR 3.0E-3
    RMS_DR 1.5E-3
  &END GEO_OPT
  &PRINT
    &TRAJECTORY ON
      FORMAT XYZ
      FILENAME =geo_opt_trajectory.xyz
      COMMON_ITERATION_LEVELS 1
      ADD_LAST NO
      &EACH
        GEO_OPT 1
      &END EACH
    &END TRAJECTORY
    &RESTART ON
      FILENAME =geo_opt.restart
      BACKUP_COPIES 1
      ADD_LAST NO
      &EACH
        GEO_OPT 1
      &END EACH
    &END RESTART
  &END PRINT
&END MOTION
"""


def nvt_input(sample_id, structure_name, cell, elements, charge,
              multiplicity, args):
    seed = cp2k_seed(sample_id, "nvt", args.seed)
    return f"""&GLOBAL
  PROJECT {sample_id}_nvt
  RUN_TYPE MD
  PRINT_LEVEL LOW
  SEED {seed}
&END GLOBAL

{external_restart('geo_opt.restart', velocities=False)}{force_eval(
            sample_id, structure_name, cell, elements, charge, multiplicity,
            args.cutoff_ry, args.rel_cutoff_ry, args,
            dipole=False, polar=False)}
&MOTION
  &MD
    ENSEMBLE NVT
    STEPS {args.equilibration_steps}
    TIMESTEP {args.timestep_fs:.6f}
    TEMPERATURE {args.temperature_k:.3f}
    COMVEL_TOL 0
    &THERMOSTAT
      TYPE CSVR
      REGION GLOBAL
      &CSVR
        TIMECON {args.thermostat_timecon_fs:.3f}
      &END CSVR
    &END THERMOSTAT
    &PRINT
      &PROGRAM_RUN_INFO
        &EACH
          MD 1
        &END EACH
      &END PROGRAM_RUN_INFO
    &END PRINT
  &END MD
  &PRINT
    &TRAJECTORY ON
      FORMAT XYZ
      FILENAME =nvt_trajectory.xyz
      COMMON_ITERATION_LEVELS 1
      ADD_LAST NO
      &EACH
        MD 10
      &END EACH
    &END TRAJECTORY
    &RESTART ON
      FILENAME =nvt.restart
      BACKUP_COPIES 3
      ADD_LAST NO
      &EACH
        MD {args.restart_every}
      &END EACH
    &END RESTART
  &END PRINT
&END MOTION
"""


def nve_ir_input(sample_id, structure_name, cell, elements, charge,
                 multiplicity, args):
    seed = cp2k_seed(sample_id, "nve", args.seed)
    return f"""&GLOBAL
  PROJECT {sample_id}_nve
  RUN_TYPE MD
  PRINT_LEVEL LOW
  SEED {seed}
&END GLOBAL

{external_restart('nvt.restart', velocities=False)}{force_eval(
            sample_id, structure_name, cell, elements, charge, multiplicity,
            args.cutoff_ry, args.rel_cutoff_ry, args,
            dipole=True, polar=False)}
&MOTION
  &MD
    ENSEMBLE NVE
    STEPS {args.production_steps}
    TIMESTEP {args.timestep_fs:.6f}
    TEMPERATURE {args.temperature_k:.3f}
    INITIALIZATION_METHOD DEFAULT
    COMVEL_TOL 0
    &PRINT
      &PROGRAM_RUN_INFO
        &EACH
          MD 1
        &END EACH
      &END PROGRAM_RUN_INFO
    &END PRINT
  &END MD
  &PRINT
    &TRAJECTORY ON
      FORMAT XYZ
      FILENAME =nve_trajectory.xyz
      COMMON_ITERATION_LEVELS 1
      ADD_LAST NO
      &EACH
        MD 1
      &END EACH
    &END TRAJECTORY
    &RESTART ON
      FILENAME =nve.restart
      BACKUP_COPIES 3
      ADD_LAST NO
      &EACH
        MD {args.restart_every}
      &END EACH
    &END RESTART
  &END PRINT
&END MOTION
"""


def raman_input(sample_id, structure_name, cell, elements, charge,
                multiplicity, args):
    first = 1
    frames = (args.production_steps - first) // args.raman_stride + 1
    last = first + (frames - 1) * args.raman_stride
    return f"""&GLOBAL
  PROJECT {sample_id}_raman
  RUN_TYPE MD
  PRINT_LEVEL LOW
&END GLOBAL

{force_eval(sample_id, structure_name, cell, elements, charge, multiplicity,
            args.cutoff_ry, args.rel_cutoff_ry, args,
            dipole=False, polar=True)}
&MOTION
  &MD
    ENSEMBLE REFTRAJ
    STEPS {frames}
    TIMESTEP {args.timestep_fs * args.raman_stride:.6f}
    &REFTRAJ
      EVAL ENERGY_FORCES
      TRAJ_FILE_NAME nve_trajectory.xyz
      FIRST_SNAPSHOT {first}
      LAST_SNAPSHOT {last}
      STRIDE {args.raman_stride}
      WRAP NONE
    &END REFTRAJ
  &END MD
&END MOTION
""", first, last, frames


def write_portable_readme(output_dir: Path, payload: dict) -> None:
    split_counts = payload["harmospec_membership"]
    text = f"""# HarmoSpec-v3 test-only gas-phase CP2K AIMD panel

This is a portable 45-molecule, test-only CP2K input bundle.  Selection was
performed without experimental intensity or model scores.  Every molecule has
one and only one normally terminated, stable Gaussian opt+freq log, whose
timing is stored in the manifests.

## Identity contract

- Molecules: {payload['molecules']} (the frozen v3 CP2K-45 cohort)
- Starting geometry: deterministic ETKDGv3 + MMFF94/UFF from canonical SMILES
- HarmoSpec split audit: train={split_counts.get('train', 0)}, val={split_counts.get('val', 0)}, test={split_counts.get('test', 0)}
- `benchmark_manifest.csv` uses bundle-relative structure/reference paths.
- Every sample contains `reference.npz` with the experimental and harmonic IR.

## Three-stage IR workflow

1. `geo_opt.inp`: PBE-D3(BJ) fixed-cell molecular geometry optimization.
2. `nvt.inp`: {payload['equilibration_steps']} x {payload['timestep_fs']:.3f} fs = {payload['equilibration_ps']:.1f} ps NVT equilibration.
3. `nve_ir.inp`: {payload['production_steps']} x {payload['timestep_fs']:.3f} fs = {payload['production_ps']:.1f} ps NVE production with total dipole output.

All stages use non-periodic GPW/PBE-D3(BJ), Martyna--Tuckerman electrostatics,
ASPC wavefunction extrapolation, OT-CG/FULL_ALL SCF, and the same 500/60 Ry
grids.  The cubic cell is selected independently for each molecule as
`ceil(max({payload['minimum_cell_angstrom']:.1f}, molecular span + 2 x
{payload['vacuum_angstrom_per_side']:.1f}))` Angstrom.  NVT uses CSVR;
NVE restores only the equilibrated positions from `nvt.restart`.  It does not
inherit the statistically noisy final NVT velocities: CP2K initializes a fresh,
deterministic Maxwell velocity distribution at {payload['temperature_k']:.1f} K.
This prevents a hot/cold final snapshot from setting the temperature of the
entire microcanonical trajectory.  `DFT/PRINT/MOMENTS` writes the
non-periodic total-dipole report to `dipole.dat` every production step without
Wannier/localization branch jumps.  The portable detailed format is retained
because `FORMAT TRAJECTORY` is unavailable in some packaged CP2K builds.

Run one molecule from inside its directory:

```bash
export OMP_NUM_THREADS=1
MPI_RANKS=1 CP2K_CMD=cp2k.psmp ./run_ir.sh
```

For these small isolated-molecule grids, use one MPI rank per molecule and
spend additional CPU cores on independent molecules.  Multi-rank FFT
all-to-all communication can be substantially slower than the serial FFT.

The bundle pins the official CP2K 2024.2 `BASIS_MOLOPT`, `GTH_POTENTIALS`,
and `dftd3.dat` files under `cp2k_data/`; it does not depend on the CP2K
installation's data directory.
Before submitting the panel, shorten all three stages for one molecule and
confirm that `geo_opt.restart`, `nvt.restart`, `dipole.dat`, and
`nve_trajectory.xyz` are complete; that NVE starts near
{payload['temperature_k']:.1f} K; and that temperature, NVE energy drift, and
SCF convergence remain normal.  Total benchmark cost includes all three CP2K
stages.

## Optional Raman replay

`raman_reftraj.inp` reuses the NVE production trajectory and computes
linear-response polarizabilities every {payload['raman_stride']} trajectory
frames ({payload['raman_sampling_fs']:.1f} fs).  It deliberately does not put
the expensive polarizability calculation inside the propagation.  This panel
is designed for gas IR, so Raman is optional.

```bash
MPI_RANKS=1 CP2K_CMD=cp2k.psmp ./run_raman.sh
```
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def write_run_scripts(sample_dir: Path) -> None:
    ir_script = """#!/usr/bin/env bash
set -euo pipefail
CP2K_CMD="${CP2K_CMD:-cp2k.psmp}"
MPI_RANKS="${MPI_RANKS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# CP2K already provides MPI/OpenMP parallelism.  Prevent nested BLAS thread
# teams, which can oversubscribe small jobs and can deadlock some OpenBLAS
# builds when CP2K itself is OpenMP-enabled.
export OPENBLAS_NUM_THREADS=1
export GOTO_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export OMP_MAX_ACTIVE_LEVELS=1
# Containers commonly block cross-memory attach (CMA) through ptrace policy.
# Keep Open MPI's shared-memory transport, but use its portable copy path.
export OMPI_MCA_btl_vader_single_copy_mechanism="${OMPI_MCA_btl_vader_single_copy_mechanism:-none}"
MPI_ROOT_ARGS=()
if [[ "$(id -u)" -eq 0 ]]; then
  MPI_ROOT_ARGS+=(--allow-run-as-root)
fi

test -s ../cp2k_data/BASIS_MOLOPT
test -s ../cp2k_data/GTH_POTENTIALS
test -s ../cp2k_data/dftd3.dat

mpirun "${MPI_ROOT_ARGS[@]}" -np "${MPI_RANKS}" "${CP2K_CMD}" -i geo_opt.inp -o geo_opt.out
test -s geo_opt.restart
mpirun "${MPI_ROOT_ARGS[@]}" -np "${MPI_RANKS}" "${CP2K_CMD}" -i nvt.inp -o nvt.out
test -s nvt.restart
mpirun "${MPI_ROOT_ARGS[@]}" -np "${MPI_RANKS}" "${CP2K_CMD}" -i nve_ir.inp -o nve_ir.out
test -s dipole.dat
test -s nve_trajectory.xyz
"""
    raman_script = """#!/usr/bin/env bash
set -euo pipefail
CP2K_CMD="${CP2K_CMD:-cp2k.psmp}"
MPI_RANKS="${MPI_RANKS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS=1
export GOTO_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export OMP_MAX_ACTIVE_LEVELS=1
export OMPI_MCA_btl_vader_single_copy_mechanism="${OMPI_MCA_btl_vader_single_copy_mechanism:-none}"
MPI_ROOT_ARGS=()
if [[ "$(id -u)" -eq 0 ]]; then
  MPI_ROOT_ARGS+=(--allow-run-as-root)
fi

test -s nve_trajectory.xyz
test -s ../cp2k_data/BASIS_MOLOPT
test -s ../cp2k_data/GTH_POTENTIALS
test -s ../cp2k_data/dftd3.dat
mpirun "${MPI_ROOT_ARGS[@]}" -np "${MPI_RANKS}" "${CP2K_CMD}" -i raman_reftraj.inp -o raman_reftraj.out
test -s polarizability.dat
"""
    for filename, content in (
        ("run_ir.sh", ir_script), ("run_raman.sh", raman_script)
    ):
        path = sample_dir / filename
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)


def main():
    args = parse_args()
    if min(args.geo_opt_steps, args.equilibration_steps, args.production_steps) <= 0:
        raise ValueError("geometry optimization and MD step counts must be positive")
    if args.raman_stride < 1:
        raise ValueError("--raman-stride must be positive")
    if args.timestep_fs <= 0 or args.temperature_k <= 0:
        raise ValueError("time step and temperature must be positive")
    if args.scf_eps <= 0 or args.scf_max <= 0 or args.outer_scf_max <= 0:
        raise ValueError("SCF thresholds and iteration limits must be positive")
    if args.restart_every <= 0 or args.thermostat_timecon_fs <= 0:
        raise ValueError("restart interval and thermostat time constant must be positive")
    if args.seed <= 0:
        raise ValueError("CP2K base seed must be a positive integer")
    if args.vacuum_angstrom <= 0 or args.min_cell_angstrom <= 0:
        raise ValueError("vacuum padding and minimum cell size must be positive")

    manifest = pd.read_csv(args.manifest).sort_values("panel_index")
    validate_fixed_panel(manifest, args.cohort_csv)
    membership = (
        {} if args.skip_harmospec_check
        else audit_harmospec_membership(manifest, args.harmospec_dir)
    )
    if membership and any(item["split"] != "test" for item in membership.values()):
        raise ValueError("The production CP2K cohort must be HarmoSpec test-only")

    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{args.output_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)
    shutil.copy2(args.manifest, args.output_dir / "selection_manifest.csv")
    required_cp2k_data = ("BASIS_MOLOPT", "GTH_POTENTIALS", "dftd3.dat")
    pinned_data_dir = args.output_dir / "cp2k_data"
    pinned_data_dir.mkdir()
    for filename in required_cp2k_data:
        source = args.cp2k_data_dir / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, pinned_data_dir / filename)

    summary = []
    portable_rows = []
    for row in manifest.to_dict("records"):
        sample_id = str(row["sample_id"])
        source_xyz = Path(row["structure_path"])
        atoms, coordinates = read_xyz(source_xyz)
        span = float(np.ptp(coordinates, axis=0).max())
        cell = float(math.ceil(max(
            args.min_cell_angstrom,
            span + 2.0 * args.vacuum_angstrom,
        )))
        charge, multiplicity = electronic_state(
            str(row["canonical_smiles"]), atoms)
        sample_dir = args.output_dir / sample_id
        sample_dir.mkdir()
        structure_name = "structure.xyz"
        shutil.copy2(source_xyz, sample_dir / structure_name)
        structure_sha256 = hashlib.sha256(
            (sample_dir / structure_name).read_bytes()
        ).hexdigest()
        reference_source = Path(row["reference_path"])
        if not reference_source.is_file():
            raise FileNotFoundError(reference_source)
        shutil.copy2(reference_source, sample_dir / "reference.npz")
        (sample_dir / "geo_opt.inp").write_text(geo_opt_input(
            sample_id, structure_name, cell, sorted(set(atoms)), charge,
            multiplicity, args))
        (sample_dir / "nvt.inp").write_text(nvt_input(
            sample_id, structure_name, cell, sorted(set(atoms)), charge,
            multiplicity, args))
        (sample_dir / "nve_ir.inp").write_text(nve_ir_input(
            sample_id, structure_name, cell, sorted(set(atoms)), charge,
            multiplicity, args))
        raman_text, first, last, frames = raman_input(
            sample_id, structure_name, cell, sorted(set(atoms)), charge,
            multiplicity, args)
        (sample_dir / "raman_reftraj.inp").write_text(raman_text)
        write_run_scripts(sample_dir)
        portable = dict(row)
        portable["structure_path"] = f"{sample_id}/structure.xyz"
        portable["reference_path"] = f"{sample_id}/reference.npz"
        portable_rows.append(portable)
        summary.append({
            "panel_index": int(row["panel_index"]),
            "sample_id": sample_id,
            "canonical_smiles": str(row["canonical_smiles"]),
            "experimental_id": str(row["experimental_id"]),
            "source": str(row.get("source", "")),
            "source_record_index": int(row["record_index"]),
            "harmospec_split": membership.get(sample_id, {}).get(
                "split", "unverified"
            ),
            "harmospec_record_index": membership.get(sample_id, {}).get(
                "record_index"
            ),
            "structure_sha256": structure_sha256,
            "atoms": len(atoms),
            "elements": sorted(set(atoms)),
            "charge": charge,
            "multiplicity": multiplicity,
            "cell_angstrom": cell,
            "geo_opt_steps": args.geo_opt_steps,
            "equilibration_steps": args.equilibration_steps,
            "production_steps": args.production_steps,
            "timestep_fs": args.timestep_fs,
            "nvt_seed": cp2k_seed(sample_id, "nvt", args.seed),
            "nve_seed": cp2k_seed(sample_id, "nve", args.seed),
            "raman_first_snapshot": first,
            "raman_last_snapshot": last,
            "raman_stride": args.raman_stride,
            "raman_frames": frames,
            "dft_nist_index": int(row["dft_nist_index"]),
            "dft_log_path": str(row["dft_log_path"]),
            "dft_elapsed_seconds": float(row["dft_elapsed_seconds"]),
            "dft_opt_elapsed_seconds": float(row["dft_opt_elapsed_seconds"]),
            "dft_freq_elapsed_seconds": float(row["dft_freq_elapsed_seconds"]),
        })

    pd.DataFrame(portable_rows).to_csv(
        args.output_dir / "benchmark_manifest.csv", index=False
    )

    payload = {
        "protocol_version": "harmospec-gas-ir-cp2k-v2",
        "method": "gas-phase PBE-D3(BJ)/DZVP-MOLOPT-SR-GTH AIMD",
        "cp2k_data": {
            "release": "v2024.2",
            "source": "https://github.com/cp2k/cp2k/tree/v2024.2/data",
            "files": {
                filename: hashlib.sha256(
                    (pinned_data_dir / filename).read_bytes()
                ).hexdigest()
                for filename in required_cp2k_data
            },
        },
        "panel": "benchmark_manifest.csv",
        "panel_contract": "immutable HarmoSpec-v3 test-only CP2K-45 cohort",
        "molecules": len(summary),
        "temperature_k": args.temperature_k,
        "base_seed": args.seed,
        "geo_opt_steps": args.geo_opt_steps,
        "equilibration_steps": args.equilibration_steps,
        "production_steps": args.production_steps,
        "timestep_fs": args.timestep_fs,
        "equilibration_ps": args.equilibration_steps * args.timestep_fs / 1000.0,
        "production_ps": args.production_steps * args.timestep_fs / 1000.0,
        "total_md_ps": (
            args.equilibration_steps + args.production_steps
        ) * args.timestep_fs / 1000.0,
        "scf_eps": args.scf_eps,
        "scf_max": args.scf_max,
        "outer_scf_max": args.outer_scf_max,
        "scf_optimizer": {
            "minimizer": "CG",
            "preconditioner": "FULL_ALL",
            "linesearch": "2PNT",
            "energy_gap_hartree": 0.001,
        },
        "cell_policy": "ceil(max(minimum_cell, molecular_span + 2 * vacuum))",
        "minimum_cell_angstrom": args.min_cell_angstrom,
        "vacuum_angstrom_per_side": args.vacuum_angstrom,
        "wavefunction_extrapolation": "ASPC order 3",
        "recommended_parallelism": {
            "mpi_ranks_per_molecule": 1,
            "openmp_threads_per_rank": 1,
            "policy": "parallelize independent molecules",
        },
        "equilibration_ensemble": "NVT/CSVR",
        "production_ensemble": "NVE",
        "production_initialization": (
            "NVT positions only; deterministic fresh Maxwell velocities at "
            "temperature_k"
        ),
        "thermostat_timecon_fs": args.thermostat_timecon_fs,
        "minimum_cp2k_version": "2024.2",
        "dipole": (
            "DFT/PRINT/MOMENTS detailed text, PERIODIC F, REFERENCE COM, "
            "every MD step; avoids version-dependent FORMAT TRAJECTORY"
        ),
        "raman_sampling_fs": args.raman_stride * args.timestep_fs,
        "raman_stride": args.raman_stride,
        "harmospec_dataset": (
            None if args.skip_harmospec_check else str(args.harmospec_dir)
        ),
        "harmospec_membership": dict(Counter(
            item["harmospec_split"] for item in summary
        )),
        "dft_timing": {
            "assignment": "exact canonical graph with exactly one stable normal opt+freq log",
            "total_elapsed_seconds": float(sum(
                item["dft_elapsed_seconds"] for item in summary
            )),
            "mean_elapsed_seconds": float(np.mean([
                item["dft_elapsed_seconds"] for item in summary
            ])),
            "median_elapsed_seconds": float(np.median([
                item["dft_elapsed_seconds"] for item in summary
            ])),
        },
        "samples": summary,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(payload, indent=2) + "\n")
    write_portable_readme(args.output_dir, payload)
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "molecules": len(summary),
        "inputs_per_molecule": [
            "geo_opt.inp", "nvt.inp", "nve_ir.inp", "raman_reftraj.inp"
        ],
        "equilibration_ps": payload["equilibration_ps"],
        "production_ps": payload["production_ps"],
        "raman_frames_per_molecule": summary[0]["raman_frames"],
        "harmospec_membership": payload["harmospec_membership"],
    }, indent=2))


if __name__ == "__main__":
    main()
