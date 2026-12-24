"""Add aqueous Raman targets to the frozen powder folds, grouping by molecule."""
import fcntl
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.peptide.average_raman import weighted_average
from scripts.peptide.cross_validation import GRID, ROOT, copy_metadata, digest, json_write
from scripts.peptide.build_stage_a import write_lmdb
from scripts.peptide.export_vib2mol import read_records
from scripts.peptide.preprocess import process_spectrum
from scripts.plotting.plot_peptide_preprocessing import REFERENCE, load_parameters
from scripts.plotting.plot_peptide_raw_raman import read_spectrum

SOURCE = ROOT / "datasets/peptide-raman-cv5-v1"
OUTPUT = ROOT / "datasets/peptide-raman-powder-solution-cv5-v1"
ARCHIVE = ROOT / "液体拉曼2026.11.22(1).zip"


def read_droplets():
    groups = defaultdict(dict)
    with zipfile.ZipFile(ARCHIVE) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            m = re.fullmatch(r"(.+)-161\.2mW-LIQUID-60S-785-(?:(10|20|30)ul)?\(([123])\)\.txt",
                             Path(info.filename).name, flags=re.I)
            if m is None:
                raise ValueError(f"Unexpected acquisition: {info.filename}")
            seq, volume, rep = m.groups()
            if rep in groups[seq]:
                raise ValueError(f"Duplicate acquisition: {info.filename}")
            x, y = read_spectrum(archive.read(info))
            groups[seq][rep] = dict(x=x, y=y, member=info.filename, volume=volume)
    return groups


def liquid_target(seq, powder, group, grid, params):
    if set(group) != {"1", "2", "3"} or len({t["volume"] for t in group.values()}) != 1:
        raise ValueError(f"Inconsistent replicate set for {seq}")
    traces = [group[str(i)] for i in (1, 2, 3)]
    x, y, weights, *_ = weighted_average(traces, params.spike_threshold)
    target, mask, _, qc = process_spectrum(x, y, grid, params, spikes_already_removed=True)
    if not qc["signal_pass"] or not np.isfinite(target[mask]).all():
        raise ValueError(f"Failed solution Raman QC: {seq}")
    record = powder.copy()
    del record["source_npz"], record["source_index"]
    fields = dict(sample_phase="liquid", preparation="unknown", matrix_high="water",
                  matrix_low="water", matrix_boundary_cm1=None, laser_wavelength_nm=785.)
    observed = {k: v not in ("unknown", None) for k, v in fields.items()}
    volume = traces[0]["volume"]
    record.update(**fields, metadata_availability={**observed, "processing_flags": False},
                  metadata_inferred={k: False for k in (*fields, "processing_flags")},
                  source_batch="solution_20261122", experimental_id=f"solution:{seq}",
                  file_id=f"solution:{seq}", exp_raman=target, mask=mask,
                  target_processing="v7; repeat-weighted average; no local SG31",
                  source_archive=str(ARCHIVE), source_members=[t["member"] for t in traces],
                  replicate_weights=weights.tolist(), snr_db=qc["snr_db"],
                  acquisition=dict(solvent="ultrapure water", substrate="aluminum foil",
                                   dried=False, sample_mass_mg=1, solvent_volume_ul=int(volume or 10),
                                   volume_source="filename" if volume else "protocol_default",
                                   integration_seconds=60, accumulations=1, power_mw=161.2,
                                   spot_diameter_um=100, objective_magnification=20,
                                   instrument="i-Raman Plus BWS465-785S", software="BWSpec 4.11"))
    return record


def build():
    # Fold 0 contains every powder record once across its three splits.
    powder = {}
    for split in ("train", "val", "test"):
        for r in read_records(SOURCE.with_name(SOURCE.name + "-fold0") / f"{split}.lmdb"):
            if r["sequence"] in powder or not r["full_ml_valid"]:
                raise ValueError(f"Invalid powder record: {r['sequence']}")
            powder[r["sequence"]] = r
    plan = json.loads((SOURCE / "records.json").read_text())
    folds = json.loads((SOURCE / "folds.json").read_text())
    records = [powder[r["sequence"]] for r in plan]
    if len({r["identity"] for r in records}) != len(records):
        raise ValueError("Duplicate powder identities")
    grid, params = load_parameters(REFERENCE)
    np.testing.assert_allclose(grid, GRID, rtol=0, atol=.0002)
    groups = read_droplets()
    liquid_index = {}
    for i, ref in enumerate(records.copy()):
        seq = ref["sequence"]
        if seq in groups:
            liquid_index[i] = len(records)
            records.append(liquid_target(seq, ref, groups[seq], grid, params))

    build_info = json.loads((SOURCE / "build.json").read_text())
    build_info.update(parent_dataset=SOURCE.name, archive_sha256=digest(ARCHIVE),
                      powder_build=digest(SOURCE / "build.json"), parent_folds=digest(SOURCE / "folds.json"),
                      powder_inputs={s: digest(SOURCE.with_name(SOURCE.name+"-fold0") / f"{s}.lmdb")
                                     for s in ("train", "val", "test")},
                      target_processing="powder v7; solution weighted average and v7",
                      liquid_parameters=vars(params), liquid_builder_sha256=digest(Path(__file__)),
                      outside_folds=sorted(groups.keys()-powder.keys()))
    json_write(OUTPUT / "build.json", build_info, frozen=True)
    signature = digest(OUTPUT / "build.json")
    summaries = []
    expanded = []
    for fold, splits in enumerate(folds):
        folder = OUTPUT.with_name(f"{OUTPUT.name}-fold{fold}")
        copy_metadata(folder)
        split_indices = {}
        used = set()
        for split, indices in splits.items():
            idx = indices + [liquid_index[i] for i in indices if i in liquid_index]
            rows = [records[i] for i in idx]
            ids = {r["identity"] for r in rows}
            if used & ids or len(ids) != len(indices):
                raise ValueError(f"Overlapping identities in fold {fold}/{split}")
            used.update(ids)
            write_lmdb(folder / f"{split}.lmdb", rows, f"{signature}:{fold}:{split}")
            split_indices[split] = idx
        expanded.append(split_indices)
        counts = {s: len(v) for s,v in split_indices.items()}
        json_write(folder / "manifest.json", dict(status="ready", fold=fold, counts=counts,
                   sequences={s: [records[i]["sequence"] for i in v] for s,v in split_indices.items()}),
                   frozen=True)
        summaries.append(counts)
    json_write(OUTPUT / "records.json", [{k:r[k] for k in ("sequence","sequence_length","sample_phase","identity","experimental_id")} for r in records], frozen=True)
    json_write(OUTPUT / "folds.json", expanded, frozen=True)
    report = dict(status="ready", folds=summaries, powder=len(powder), solution=len(liquid_index),
                  outside_folds=build_info["outside_folds"])
    json_write(OUTPUT / "ready.json", report, frozen=True)
    print(json.dumps(report))


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build()
