#!/usr/bin/env python3
"""Package the fixed gas-phase IR benchmark structures and spectra."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = PROJECT_ROOT / "md_runs/gas_ir_mace_off23_qme14s_dipole_benchmark"
DEFAULT_COHORT = PROJECT_ROOT / "scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "md_runs/harmospec_v3_gas_ir_45_benchmark.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--cohort-csv", type=Path, default=DEFAULT_COHORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark_dir = args.benchmark_dir.resolve()
    cohort_csv = args.cohort_csv.resolve()
    output = args.output.resolve()
    manifest_path = benchmark_dir / "manifest.csv"
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    if not rows:
        raise RuntimeError(f"Empty benchmark manifest: {manifest_path}")

    prefix = output.stem
    sample_members: list[tuple[str, bytes]] = []
    checksums: list[str] = []
    seen: set[str] = set()
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise RuntimeError(f"Duplicate sample_id in manifest: {sample_id}")
        seen.add(sample_id)
        xyz_path = benchmark_dir / "runs" / sample_id / "rdkit_optimized.xyz"
        lines = xyz_path.read_text(encoding="utf-8").splitlines()
        observed_atoms = int(lines[0])
        expected_atoms = int(row["total_atom_count"])
        if observed_atoms != expected_atoms:
            raise RuntimeError(
                f"{sample_id}: XYZ has {observed_atoms} atoms, expected {expected_atoms}"
            )
        canonical_smiles = row["canonical_smiles"]
        if '"' in canonical_smiles:
            raise RuntimeError(f'{sample_id}: SMILES contains an unsupported double quote')
        # Make the identity self-contained even when an XYZ is distributed
        # without its manifest. Keep a valid extended-XYZ property header so
        # ASE and ordinary XYZ readers both continue to accept the file.
        lines[1] = (
            "Properties=species:S:1:pos:R:3 "
            f'sample_id="{sample_id}" canonical_smiles="{canonical_smiles}" '
            f'geometry_origin="{row["geometry_origin"]}" '
            f'force_field="{row["rdkit_force_field"]}" pbc="F F F"'
        )
        data = ("\n".join(lines) + "\n").encode("utf-8")
        structure_member = f"samples/{sample_id}/structure.xyz"
        sample_members.append((structure_member, data))
        checksums.append(
            f"{hashlib.sha256(data).hexdigest()}  {structure_member}"
        )

        reference_path = Path(row["reference_path"])
        if not reference_path.is_file():
            reference_path = benchmark_dir / "references" / f"{sample_id}.npz"
        with np.load(reference_path) as reference:
            frequency = np.asarray(reference["frequency_cm1"], dtype=np.float64)
            experiment = np.asarray(reference["experimental_ir"], dtype=np.float64)
            harmonic_dft = np.asarray(reference["harmonic_dft_ir"], dtype=np.float64)
            valid_mask = np.asarray(reference["mask"], dtype=bool)
            reference_smiles = str(reference["canonical_smiles"].item())
        if reference_smiles != canonical_smiles:
            raise RuntimeError(
                f"{sample_id}: reference SMILES {reference_smiles!r} does not match "
                f"manifest {canonical_smiles!r}"
            )
        if not (
            frequency.shape == experiment.shape == harmonic_dft.shape == valid_mask.shape
            == (1024,)
        ):
            raise RuntimeError(f"{sample_id}: unexpected spectrum array shapes")

        spectrum_buffer = io.StringIO(newline="")
        spectrum_writer = csv.writer(spectrum_buffer, lineterminator="\n")
        spectrum_writer.writerow(
            ["wavenumber_cm1", "experimental_ir", "harmonic_dft_ir", "valid_mask"]
        )
        for nu, exp_value, dft_value, is_valid in zip(
            frequency, experiment, harmonic_dft, valid_mask
        ):
            spectrum_writer.writerow(
                [
                    f"{nu:.10g}",
                    f"{exp_value:.10g}" if np.isfinite(exp_value) else "nan",
                    f"{dft_value:.10g}" if np.isfinite(dft_value) else "nan",
                    int(is_valid),
                ]
            )
        spectrum_data = spectrum_buffer.getvalue().encode("utf-8")
        spectrum_member = f"samples/{sample_id}/spectrum.csv"
        sample_members.append((spectrum_member, spectrum_data))
        checksums.append(
            f"{hashlib.sha256(spectrum_data).hexdigest()}  {spectrum_member}"
        )

        metadata = dict(row)
        metadata.pop("structure_path", None)
        metadata.pop("reference_path", None)
        metadata["structure_file"] = "structure.xyz"
        metadata["spectrum_file"] = "spectrum.csv"
        metadata_data = (
            json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        ).encode("utf-8")
        metadata_member = f"samples/{sample_id}/metadata.json"
        sample_members.append((metadata_member, metadata_data))
        checksums.append(
            f"{hashlib.sha256(metadata_data).hexdigest()}  {metadata_member}"
        )

    readme = (
        "HarmoSpec-v3 fixed 45-molecule gas-phase IR benchmark.\n\n"
        "Each samples/{sample_id}/ directory is self-contained:\n"
        "  structure.xyz  isolated, non-periodic RDKit starting structure\n"
        "  spectrum.csv   wavenumber, experimental IR, harmonic DFT IR, valid mask\n"
        "  metadata.json  molecule identity and experimental metadata\n\n"
        "Its second-line XYZ comment explicitly records sample_id and canonical_smiles.\n"
        "Coordinates were generated deterministically from canonical SMILES using\n"
        "RDKit ETKDGv3 followed by MMFF94 (UFF fallback when needed). They are the\n"
        "2D-to-3D starting structures, not DFT- or MACE-optimized geometries.\n\n"
        "manifest.csv records molecule identity, atom counts, source record, phase,\n"
        "and local benchmark paths. cohort.csv is the immutable selected cohort.\n"
        "Spectra use the HarmoSpec-v3 400-4000 cm^-1, 1024-point grid. Harmonic\n"
        "DFT spectra are the fixed inputs paired with these experimental records.\n"
        "SHA256SUMS covers every per-sample structure, spectrum, and metadata file.\n"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        archive.writestr(f"{prefix}/README.txt", readme)
        archive.write(manifest_path, f"{prefix}/manifest.csv")
        archive.write(cohort_csv, f"{prefix}/cohort.csv")
        for member, data in sample_members:
            archive.writestr(f"{prefix}/{member}", data)
        archive.writestr(
            f"{prefix}/SHA256SUMS", "\n".join(checksums) + "\n"
        )

    summary = {
        "output": str(output),
        "samples": len(rows),
        "xyz_files": len(rows),
        "spectrum_files": len(rows),
        "metadata_files": len(rows),
        "archive_members": len(zipfile.ZipFile(output).namelist()),
        "bytes": output.stat().st_size,
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
