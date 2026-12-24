#!/usr/bin/env python3
"""Generate an ensemble of HARMONY harmonic spectra from 2D molecules.

The script deliberately keeps conformers as a variable-length set.  For each
molecule it performs

    SMILES -> ETKDG -> MMFF/UFF -> optional HARMONY relaxation
           -> energy/RMSD selection -> Hi/Hij/dedipole/depolar -> spectra.

One compressed NPZ is written per molecule, plus ``manifest.jsonl``.  Existing
successful outputs are skipped by default, making long GPU jobs resumable.

Examples
--------
Single molecule, full IR/Raman generation::

    python scripts/conformers/generate.py \
      --smiles "CC(O)C(=O)O" --molecule-id lactic_acid \
      --energy-forces-ckpt checkpoints/qme14s-sp/energy-forces/equiformer_v3_l6_c128_d6_grad/<run>/latest.pth \
      --Hi-ckpt checkpoints/qme14s-opt/Hi/equiformer_v3_l6_c128_d6/<run>/latest.pth \
      --Hij-ckpt checkpoints/qme14s-opt/Hij/equiformer_v3_l6_c128_d6/<run>/latest.pth \
      --dedipole-ckpt checkpoints/qme14s-opt/dedipole/equiformer_v3_l6_c128_d6/<run>/latest.pth \
      --depolar-ckpt checkpoints/qme14s-opt/depolar/equiformer_v3_l6_c128_d6/<run>/latest.pth

CSV input must contain a ``smiles`` column and may contain an ``id`` column::

    python scripts/conformers/generate.py --input-csv molecules.csv ...

Use ``--prepare-only`` for a CPU-only ETKDG/MMFF smoke test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.optimize import FIRE, LBFGS
from rdkit import Chem
from rdkit.Chem import AllChem, rdCoordGen
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.constant import atom_masses  # noqa: E402
from models.equiformerV3 import Irreps2Cartesian  # noqa: E402
from physical_validation.harmony_calculator import HarmonyCalculator  # noqa: E402
from physical_validation.run_cross_dataset_ir import (  # noqa: E402
    atoms_to_pyg,
    hessian_diagnostics,
)
from physical_validation.utils import load_model  # noqa: E402
from pred_spectrum import (  # noqa: E402
    assemble_cartesian_hessian,
    chain_rule_ir,
    chain_rule_raman,
    get_raman_act,
    get_raman_intensity,
    hessfreq,
    lorenz_broadening,
)


@dataclass
class Candidate:
    positions: np.ndarray
    initial_energy: float
    energy: float = math.nan
    converged: bool = False
    final_fmax: float = math.nan
    n_steps: int = 0
    fire_steps: int = 0
    refinement_rounds: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2D molecule -> variable-length ensemble of harmonic spectra"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--smiles", help="A single SMILES string")
    source.add_argument("--input-csv", type=Path, help="CSV with smiles and optional id")
    parser.add_argument("--molecule-id", help="ID for --smiles input")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/conformer_spectra"))

    parser.add_argument("--num-conformers", type=int, default=50)
    parser.add_argument("--max-opt-conformers", type=int, default=20,
                        help="Maximum force-field candidates sent to ML relaxation")
    parser.add_argument("--max-conformers", type=int, default=10)
    parser.add_argument("--etkdg-prune-rms", type=float, default=0.25)
    parser.add_argument("--cluster-rms", type=float, default=0.75)
    parser.add_argument("--ff-energy-window", type=float, default=15.0,
                        help="Pre-relaxation force-field window in kcal/mol")
    parser.add_argument("--energy-window", type=float, default=0.43,
                        help="Final energy window in eV (0.43 eV ~= 10 kcal/mol)")
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--rdkit-max-iters", type=int, default=1000)
    parser.add_argument("--fire-fmax", type=float, default=0.03)
    parser.add_argument("--fire-steps", type=int, default=300)
    parser.add_argument("--fmax", type=float, default=0.005)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--soft-imag-threshold", type=float, default=50.0,
                        help="Refine imaginary modes in (-threshold, 0) cm^-1")
    parser.add_argument("--soft-mode-amplitude", type=float, default=0.10,
                        help="Maximum per-atom displacement along a soft mode (Å)")
    parser.add_argument("--soft-mode-rounds", type=int, default=2)
    parser.add_argument("--finite-difference-hessian", action="store_true",
                        help="Compare direct Hessian with force finite differences")
    parser.add_argument("--fd-step", type=float, default=0.01, help="FD displacement (Å)")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Stop after ETKDG/MMFF and write conformer coordinates")
    parser.add_argument("--skip-ml-opt", action="store_true",
                        help="Use force-field geometries/energies for selection")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")

    parser.add_argument("--energy-forces-ckpt")
    parser.add_argument("--Hi-ckpt")
    parser.add_argument("--Hij-ckpt")
    parser.add_argument("--dedipole-ckpt")
    parser.add_argument("--depolar-ckpt", help="Optional; omit for IR-only output")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--stage-a-cutoff", type=float, default=5.0,
        help="Radius cutoff matching the QMe14S training graph (Angstrom)")
    parser.add_argument("--scale", type=float, default=0.965)
    parser.add_argument("--ir-fwhm", type=float, default=20.0)
    parser.add_argument("--raman-fwhm", type=float, default=12.0)
    parser.add_argument("--temperature", type=float, default=298.0)
    parser.add_argument("--laser-wavelength", type=float, default=532.0)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if min(args.num_conformers, args.max_opt_conformers, args.max_conformers) < 1:
        raise ValueError("Conformer counts must be positive")
    if args.stage_a_cutoff <= 0:
        raise ValueError("--stage-a-cutoff must be positive")
    if args.prepare_only:
        return
    required = [args.Hi_ckpt, args.Hij_ckpt, args.dedipole_ckpt]
    if not args.skip_ml_opt:
        required.append(args.energy_forces_ckpt)
    missing = [str(path) for path in required if not path or not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required checkpoint(s): {missing}")
    if args.depolar_ckpt and not Path(args.depolar_ckpt).is_file():
        raise FileNotFoundError(args.depolar_ckpt)


def molecule_rows(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.smiles:
        digest = hashlib.sha1(args.smiles.encode()).hexdigest()[:12]
        return [(args.molecule_id or digest, args.smiles)]
    with args.input_csv.open(newline="", encoding="utf-8") as handle:
        rows = []
        for index, row in enumerate(csv.DictReader(handle)):
            smiles = (row.get(args.smiles_column) or "").strip()
            if not smiles:
                continue
            molecule_id = (row.get(args.id_column) or f"mol_{index:07d}").strip()
            rows.append((molecule_id, smiles))
    if not rows:
        raise ValueError("No non-empty SMILES were found")
    return rows


def safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned[:120] or hashlib.sha1(value.encode()).hexdigest()[:12]


def generate_candidates(smiles: str, args: argparse.Namespace):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    molecule = Chem.AddHs(molecule)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(args.seed)
    params.pruneRmsThresh = float(args.etkdg_prune_rms)
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    embedding_method = "ETKDG"
    embedding_invariant_failure = False
    conf_ids = []
    if not getattr(args, "force_coordgen_fallback", False):
        try:
            conf_ids = list(AllChem.EmbedMultipleConfs(
                molecule, numConfs=args.num_conformers, params=params
            ))
        except RuntimeError:
            # Some symmetric rings trigger an invariant violation in ETKDG's
            # internal bounds-embedding BFGS optimizer. Random-coordinate
            # ETKDG below bypasses that fragile initialization path.
            embedding_invariant_failure = True
    if not conf_ids and embedding_invariant_failure:
        params.useRandomCoords = True
        # RDKit 2026.03 can fail inside the small-ring torsion optimizer for
        # otherwise ordinary cyclopentanes. Disable that optional heuristic
        # only for this exception path and generate the full pool; RMS pruning
        # occurs explicitly before EqV3 optimization. A genuine empty ETKDG
        # result skips this potentially very slow retry and uses CoordGen.
        params.useSmallRingTorsions = False
        params.pruneRmsThresh = -1.0
        try:
            conf_ids = list(AllChem.EmbedMultipleConfs(
                molecule, numConfs=args.num_conformers, params=params
            ))
        except RuntimeError:
            conf_ids = []
    if not conf_ids:
        # A few chemically unusual molecules have no valid ETKDG distance-
        # geometry embedding at all.  CoordGen still supplies a deterministic
        # bonded layout.  A small seeded out-of-plane perturbation prevents a
        # planar stationary point, after which MMFF/UFF produces a regular 3D
        # geometry for the learned EqV3 optimizer.  This remains a fully
        # learned deployment path and is used only after both ETKDG attempts.
        heavy_molecule = Chem.RemoveHs(molecule)
        rdCoordGen.AddCoords(heavy_molecule)
        molecule = Chem.AddHs(heavy_molecule, addCoords=True)
        conformer = molecule.GetConformer()
        positions = np.asarray(
            conformer.GetPositions(), dtype=np.float64).copy()
        random = np.random.default_rng(int(args.seed))
        positions[:, :2] += random.normal(0.0, 0.03, positions[:, :2].shape)
        positions[:, 2] = random.normal(0.0, 0.35, len(positions))
        for atom_index, position in enumerate(positions):
            conformer.SetAtomPosition(atom_index, position)
        conf_ids = [conformer.GetId()]
        embedding_method = "CoordGen-jitter"

    # RDKit's batched MMFF/UFF helpers abort the complete molecule when the
    # internal BFGS line search fails for one conformer.  Optimize conformers
    # independently so one numerical failure only removes that conformer.
    # Preserve the original ETKDG coordinates for the UFF and no-force-field
    # fallbacks because a failed minimization may have partially moved atoms.
    original_positions = {
        conf_id: np.asarray(
            molecule.GetConformer(conf_id).GetPositions(),
            dtype=np.float64,
        ).copy()
        for conf_id in conf_ids
    }

    def restore_initial_coordinates():
        for conf_id, positions in original_positions.items():
            conformer = molecule.GetConformer(conf_id)
            for atom_index, position in enumerate(positions):
                conformer.SetAtomPosition(atom_index, position)

    def minimize_individually(force_field_name):
        minimized = []
        properties = None
        if force_field_name == "MMFF94":
            properties = AllChem.MMFFGetMoleculeProperties(
                molecule, mmffVariant="MMFF94")
        for conf_id in conf_ids:
            try:
                if force_field_name == "MMFF94":
                    force_field = AllChem.MMFFGetMoleculeForceField(
                        molecule, properties, confId=conf_id)
                else:
                    force_field = AllChem.UFFGetMoleculeForceField(
                        molecule, confId=conf_id)
                if force_field is None:
                    continue
                status = force_field.Minimize(maxIts=args.rdkit_max_iters)
                energy = float(force_field.CalcEnergy())
                positions = np.asarray(
                    molecule.GetConformer(conf_id).GetPositions(),
                    dtype=np.float64,
                )
                if np.isfinite(energy) and np.isfinite(positions).all():
                    minimized.append((conf_id, status, energy))
            except (RuntimeError, ValueError):
                # A valid ETKDG conformer remains usable by another force
                # field or directly by the learned EqV3 optimizer.
                continue
        return minimized

    optimized = []
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        ff_name = "MMFF94"
        optimized = minimize_individually(ff_name)
    if not optimized and AllChem.UFFHasAllMoleculeParams(molecule):
        restore_initial_coordinates()
        ff_name = "UFF"
        optimized = minimize_individually(ff_name)
    if not optimized:
        restore_initial_coordinates()
        ff_name = embedding_method
        optimized = [(conf_id, -1, 0.0) for conf_id in conf_ids]
    elif embedding_method != "ETKDG":
        ff_name = f"{embedding_method}+{ff_name}"

    numbers = np.asarray([atom.GetAtomicNum() for atom in molecule.GetAtoms()])
    candidates = []
    for conf_id, _, energy in optimized:
        positions = np.asarray(molecule.GetConformer(conf_id).GetPositions(), dtype=np.float64)
        candidates.append(Candidate(positions=positions, initial_energy=float(energy)))
    candidates.sort(key=lambda item: item.initial_energy)
    return canonical, numbers, ff_name, candidates


def aligned_rmsd(a: np.ndarray, b: np.ndarray, heavy_mask: np.ndarray) -> float:
    x = a[heavy_mask].astype(np.float64, copy=True)
    y = b[heavy_mask].astype(np.float64, copy=True)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    covariance = x.T @ y
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    difference = x @ rotation - y
    return float(np.sqrt(np.mean(np.sum(difference * difference, axis=1))))


def select_candidates(candidates: list[Candidate], numbers: np.ndarray,
                      args: argparse.Namespace) -> list[Candidate]:
    valid = [item for item in candidates if np.isfinite(item.energy)]
    if not valid:
        raise RuntimeError("No conformer has a finite selection energy")
    valid.sort(key=lambda item: item.energy)
    cutoff = valid[0].energy + args.energy_window
    heavy = numbers > 1
    selected = []
    for item in valid:
        if item.energy > cutoff:
            continue
        if all(aligned_rmsd(item.positions, kept.positions, heavy) >= args.cluster_rms
               for kept in selected):
            selected.append(item)
        if len(selected) >= args.max_conformers:
            break
    return selected


def preselect_force_field_candidates(candidates: list[Candidate], numbers: np.ndarray,
                                     args: argparse.Namespace) -> list[Candidate]:
    """Cheaply remove high-energy and duplicate structures before GPU work."""
    candidates = sorted(candidates, key=lambda item: item.initial_energy)
    cutoff = candidates[0].initial_energy + args.ff_energy_window
    heavy = numbers > 1
    selected = []
    for item in candidates:
        if item.initial_energy > cutoff:
            continue
        if all(aligned_rmsd(item.positions, kept.positions, heavy) >= args.etkdg_prune_rms
               for kept in selected):
            selected.append(item)
        if len(selected) >= args.max_opt_conformers:
            break
    return selected


def optimize_candidates(candidates: list[Candidate], numbers: np.ndarray,
                        calculator: HarmonyCalculator | None,
                        args: argparse.Namespace) -> None:
    for item in tqdm(candidates, desc="  conformer relaxation", leave=False):
        if calculator is None:
            # RDKit MMFF/UFF energies are reported in kcal/mol; all persisted
            # selection energies use eV so downstream weighting has one unit.
            item.energy = item.initial_energy / 23.0605478306
            item.converged = True
            continue
        try:
            optimize_candidate(item, numbers, calculator, args)
        except Exception:
            item.energy = math.nan


def optimize_candidate(item: Candidate, numbers: np.ndarray,
                       calculator: HarmonyCalculator,
                       args: argparse.Namespace) -> Candidate:
    """Relax one candidate with robust FIRE followed by precise LBFGS."""
    atoms = Atoms(numbers=numbers, positions=item.positions)
    atoms.calc = calculator
    fire = FIRE(atoms, logfile=None)
    fire.run(fmax=args.fire_fmax, steps=args.fire_steps)
    item.fire_steps = int(fire.get_number_of_steps())
    lbfgs = LBFGS(atoms, logfile=None)
    lbfgs.run(fmax=args.fmax, steps=args.max_steps)
    item.n_steps = int(lbfgs.get_number_of_steps())
    item.positions = atoms.positions.copy()
    item.energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    item.final_fmax = float(np.linalg.norm(forces, axis=1).max())
    item.converged = bool(item.final_fmax <= args.fmax)
    return item


def displaced_candidate(item: Candidate, mode: np.ndarray, sign: float,
                        amplitude: float) -> Candidate:
    per_atom_norm = np.linalg.norm(mode, axis=1)
    scale = amplitude / max(float(per_atom_norm.max()), 1e-12)
    return Candidate(
        positions=item.positions + sign * scale * mode,
        initial_energy=item.initial_energy,
        refinement_rounds=item.refinement_rounds + 1,
    )


def candidate_stability_key(item: Candidate, prediction: dict) -> tuple:
    diagnostics = prediction["diagnostics"]
    return (
        int(diagnostics["n_imaginary"]),
        -float(diagnostics["min_signed_frequency_cm-1"]),
        float(item.energy),
    )


class SpectrumPredictor:
    def __init__(self, args: argparse.Namespace, device: torch.device):
        self.device = device
        self.hi_model, _ = load_model(args.Hi_ckpt, task="Hi", device=device)
        self.hij_model, _ = load_model(args.Hij_ckpt, task="Hij", device=device)
        self.dd_model, _ = load_model(args.dedipole_ckpt, task="dedipole", device=device)
        self.dp_model = None
        if args.depolar_ckpt:
            self.dp_model, _ = load_model(args.depolar_ckpt, task="depolar", device=device)
        self.ir2cart = Irreps2Cartesian().to(device)
        self.x_axis = torch.linspace(400.0, 4000.0, 1024)
        self.args = args

    @torch.no_grad()
    def __call__(self, numbers: np.ndarray, positions: np.ndarray) -> dict:
        atoms = Atoms(numbers=numbers, positions=positions)
        data = atoms_to_pyg(
            atoms, self.device,
            graph_cutoff=getattr(self.args, "stage_a_cutoff", 5.0),
        )
        tensors = {}
        for task, model in (("Hi", self.hi_model), ("Hij", self.hij_model),
                            ("dedipole", self.dd_model), ("depolar", self.dp_model)):
            if model is None:
                continue
            gradient = bool(getattr(model, "grad_props", None)) or bool(
                getattr(model, "grad_type", None))
            # Isolate autograd graphs between independently trained properties.
            sample = data.clone()
            with torch.enable_grad() if gradient else torch.no_grad():
                sample.pos.requires_grad_(gradient)
                value = model(sample, return_loss=False)[task].detach()
            if gradient:
                if task == "depolar" and value.shape[-1] == 6:
                    from utils.dataloader import l3convert
                    value = l3convert(value)
            else:
                value = self.ir2cart(value, l=3 if task == "depolar" else 2,
                                     symmetric=task == "Hi")
            tensors[task] = value
        hi, hij, dd = (tensors[key] for key in ("Hi", "Hij", "dedipole"))
        dp = tensors.get("depolar")
        masses = atom_masses.to(self.device)[data.x.long()]
        centered = data.pos - data.pos.mean(dim=0)
        is_linear = int(torch.linalg.matrix_rank(centered).item()) <= 1
        frequencies, modes = hessfreq(
            hi, hij, data.edge_index, masses, linear=is_linear,
            scale=self.args.scale, positions=data.pos,
        )
        signed_frequencies = frequencies
        signed_modes = modes
        all_ir_intensity = chain_rule_ir(dd, signed_modes)
        keep = frequencies > 0
        frequencies = frequencies[keep]
        modes = modes[keep]
        ir_intensity = all_ir_intensity[keep]
        ir_spectrum = lorenz_broadening(
            frequencies.cpu(), ir_intensity.cpu(), self.x_axis,
            sigma=self.args.ir_fwhm,
        )
        result = {
            "frequency": signed_frequencies.cpu().numpy(),
            "signed_frequency": signed_frequencies.cpu().numpy(),
            "mode_valid": keep.cpu().numpy(),
            "soft_mode": signed_modes[torch.argmin(signed_frequencies)].cpu().numpy(),
            "mode_ir_intensity": all_ir_intensity.cpu().numpy(),
            "ir_spectrum": ir_spectrum.numpy(),
            "diagnostics": hessian_diagnostics(
                hi, hij, data.edge_index, masses, self.args.scale, data.pos
            ),
            "direct_hessian": assemble_cartesian_hessian(
                hi, hij, data.edge_index
            ).cpu().numpy(),
        }
        if dp is not None:
            all_activity = get_raman_act(chain_rule_raman(dp, signed_modes))
            activity = all_activity[keep]
            intensity = get_raman_intensity(
                frequencies, activity, temp=self.args.temperature,
                init_wl=self.args.laser_wavelength,
            )
            result["mode_raman_activity"] = all_activity.cpu().numpy()
            result["raman_spectrum"] = lorenz_broadening(
                frequencies.cpu(), intensity.cpu(), self.x_axis,
                sigma=self.args.raman_fwhm,
            ).numpy()
        return result


def refine_soft_modes(selected: list[Candidate], predictions: list[dict],
                      numbers: np.ndarray, calculator: HarmonyCalculator | None,
                      predictor: SpectrumPredictor, args: argparse.Namespace):
    """Escape shallow saddles by relaxing both signs of the softest mode."""
    if calculator is None or args.soft_mode_rounds <= 0:
        return selected, predictions
    refined_items = []
    refined_predictions = []
    for item, prediction in zip(selected, predictions):
        for _ in range(args.soft_mode_rounds):
            minimum = float(prediction["diagnostics"]["min_signed_frequency_cm-1"])
            if not (-args.soft_imag_threshold < minimum < 0.0):
                break
            trials = [(item, prediction)]
            for sign in (-1.0, 1.0):
                trial = displaced_candidate(
                    item, prediction["soft_mode"], sign, args.soft_mode_amplitude
                )
                try:
                    optimize_candidate(trial, numbers, calculator, args)
                    trial_prediction = predictor(numbers, trial.positions)
                    trials.append((trial, trial_prediction))
                except Exception:
                    continue
            best_item, best_prediction = min(
                trials, key=lambda pair: candidate_stability_key(*pair)
            )
            if best_item is item:
                break
            item, prediction = best_item, best_prediction
        refined_items.append(item)
        refined_predictions.append(prediction)
    return refined_items, refined_predictions


def finite_difference_hessian(numbers: np.ndarray, positions: np.ndarray,
                              calculator: HarmonyCalculator,
                              step: float) -> np.ndarray:
    """Central finite difference of model forces, H = -dF/dR."""
    n_coordinates = positions.size
    hessian = np.empty((n_coordinates, n_coordinates), dtype=np.float64)
    for coordinate in range(n_coordinates):
        atom_index, axis = divmod(coordinate, 3)
        plus = positions.copy()
        minus = positions.copy()
        plus[atom_index, axis] += step
        minus[atom_index, axis] -= step
        plus_atoms = Atoms(numbers=numbers, positions=plus)
        minus_atoms = Atoms(numbers=numbers, positions=minus)
        plus_atoms.calc = calculator
        minus_atoms.calc = calculator
        force_plus = plus_atoms.get_forces().reshape(-1)
        force_minus = minus_atoms.get_forces().reshape(-1)
        hessian[:, coordinate] = -(force_plus - force_minus) / (2.0 * step)
    return 0.5 * (hessian + hessian.T)


def add_hessian_consistency(predictions: list[dict], selected: list[Candidate],
                            numbers: np.ndarray, calculator: HarmonyCalculator | None,
                            args: argparse.Namespace) -> None:
    if not args.finite_difference_hessian:
        return
    if calculator is None:
        raise ValueError("--finite-difference-hessian requires ML optimization")
    for prediction, item in tqdm(
        zip(predictions, selected), total=len(selected),
        desc="  finite-difference Hessian", leave=False,
    ):
        finite_difference = finite_difference_hessian(
            numbers, item.positions, calculator, args.fd_step
        )
        direct = prediction["direct_hessian"].astype(np.float64)
        denominator = max(float(np.linalg.norm(finite_difference)), 1e-12)
        prediction["hessian_fd_relative_error"] = float(
            np.linalg.norm(direct - finite_difference) / denominator
        )
        prediction["hessian_fd_symmetry_error"] = float(
            np.linalg.norm(finite_difference - finite_difference.T) / denominator
        )


def deduplicate_refined(selected: list[Candidate], predictions: list[dict],
                        numbers: np.ndarray, args: argparse.Namespace):
    """Reapply energy/RMSD selection after saddle-escape refinement."""
    pairs = sorted(zip(selected, predictions), key=lambda pair: pair[0].energy)
    cutoff = pairs[0][0].energy + args.energy_window
    heavy = numbers > 1
    kept = []
    for pair in pairs:
        item, _ = pair
        if item.energy > cutoff:
            continue
        if all(aligned_rmsd(item.positions, other[0].positions, heavy) >= args.cluster_rms
               for other in kept):
            kept.append(pair)
        if len(kept) >= args.max_conformers:
            break
    return [pair[0] for pair in kept], [pair[1] for pair in kept]


def save_npz(path: Path, molecule_id: str, smiles: str, canonical: str,
             numbers: np.ndarray, force_field: str,
             selected: list[Candidate], predictions: list[dict] | None,
             args: argparse.Namespace) -> None:
    energies = np.asarray([item.energy for item in selected], dtype=np.float32)
    payload = {
        "schema_version": np.asarray("conformer_spectra_v2"),
        "molecule_id": np.asarray(molecule_id),
        "smiles": np.asarray(smiles),
        "canonical_smiles": np.asarray(canonical),
        "atomic_numbers": numbers.astype(np.int16),
        "positions": np.stack([item.positions for item in selected]).astype(np.float32),
        "energy": energies,
        "relative_energy": (energies - energies.min()).astype(np.float32),
        "optimization_converged": np.asarray(
            [item.converged for item in selected], dtype=np.bool_
        ),
        "final_fmax": np.asarray([item.final_fmax for item in selected], dtype=np.float32),
        "optimization_steps": np.asarray([item.n_steps for item in selected], dtype=np.int16),
        "fire_steps": np.asarray([item.fire_steps for item in selected], dtype=np.int16),
        "refinement_rounds": np.asarray(
            [item.refinement_rounds for item in selected], dtype=np.int8
        ),
        "force_field_energy_kcal_mol": np.asarray(
            [item.initial_energy for item in selected], dtype=np.float32
        ),
        "force_field": np.asarray(force_field),
    }
    if predictions:
        payload.update({
            "wavenumber": np.linspace(400.0, 4000.0, 1024, dtype=np.float32),
            "frequency": np.stack([item["frequency"] for item in predictions]).astype(np.float32),
            "mode_valid": np.stack([item["mode_valid"] for item in predictions]),
            "mode_ir_intensity": np.stack(
                [item["mode_ir_intensity"] for item in predictions]
            ).astype(np.float32),
            "ir_spectrum": np.stack(
                [item["ir_spectrum"] for item in predictions]
            ).astype(np.float32),
            "n_imaginary": np.asarray(
                [item["diagnostics"]["n_imaginary"] for item in predictions],
                dtype=np.int16,
            ),
            "min_signed_frequency_cm1": np.asarray(
                [item["diagnostics"]["min_signed_frequency_cm-1"] for item in predictions],
                dtype=np.float32,
            ),
            "stability_class": np.asarray([
                "stable" if item["diagnostics"]["n_imaginary"] == 0
                else "soft_unstable"
                if item["diagnostics"]["min_signed_frequency_cm-1"] > -args.soft_imag_threshold
                else "unstable"
                for item in predictions
            ]),
            "hessian_fd_relative_error": np.asarray([
                item.get("hessian_fd_relative_error", np.nan) for item in predictions
            ], dtype=np.float32),
            "hessian_fd_symmetry_error": np.asarray([
                item.get("hessian_fd_symmetry_error", np.nan) for item in predictions
            ], dtype=np.float32),
        })
        if "raman_spectrum" in predictions[0]:
            payload["mode_raman_activity"] = np.stack(
                [item["mode_raman_activity"] for item in predictions]
            ).astype(np.float32)
            payload["raman_spectrum"] = np.stack(
                [item["raman_spectrum"] for item in predictions]
            ).astype(np.float32)
    np.savez_compressed(path, **payload)


def append_manifest(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.output_dir / "manifest.jsonl"
    rows = molecule_rows(args)

    device = None
    calculator = None
    predictor = None
    if not args.prepare_only:
        if str(args.device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; pass --device cpu")
        device = torch.device(args.device)
        if not args.skip_ml_opt:
            calculator = HarmonyCalculator(
                checkpoint=args.energy_forces_ckpt,
                task="energy-forces",
                device=device,
                graph_cutoff=args.stage_a_cutoff,
            )
        predictor = SpectrumPredictor(args, device)

    succeeded = failed = skipped = 0
    for molecule_id, smiles in tqdm(rows, desc="molecules"):
        output_path = args.output_dir / f"{safe_id(molecule_id)}.npz"
        if output_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            canonical, numbers, force_field, generated = generate_candidates(smiles, args)
            candidates = preselect_force_field_candidates(generated, numbers, args)
            optimize_candidates(candidates, numbers, calculator, args)
            selected = select_candidates(candidates, numbers, args)
            predictions = None
            if predictor is not None:
                predictions = [predictor(numbers, item.positions) for item in selected]
                selected, predictions = refine_soft_modes(
                    selected, predictions, numbers, calculator, predictor, args
                )
                selected, predictions = deduplicate_refined(
                    selected, predictions, numbers, args
                )
                add_hessian_consistency(
                    predictions, selected, numbers, calculator, args
                )
            save_npz(
                output_path, molecule_id, smiles, canonical, numbers,
                force_field, selected, predictions, args,
            )
            append_manifest(manifest, {
                "id": molecule_id,
                "smiles": smiles,
                "canonical_smiles": canonical,
                "status": "ok",
                "path": str(output_path),
                "n_generated": len(generated),
                "n_preselected": len(candidates),
                "n_selected": len(selected),
                "n_converged": sum(item.converged for item in selected),
                "has_raman": bool(predictions and "raman_spectrum" in predictions[0]),
            })
            succeeded += 1
        except Exception as error:
            failed += 1
            append_manifest(manifest, {
                "id": molecule_id,
                "smiles": smiles,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            })
            if args.fail_fast:
                raise
            tqdm.write(f"FAILED {molecule_id}: {type(error).__name__}: {error}")
            if args.overwrite:
                traceback.print_exc()

    print(json.dumps({
        "succeeded": succeeded,
        "failed": failed,
        "skipped": skipped,
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
