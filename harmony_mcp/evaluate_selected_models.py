"""Audit frozen molecule selection: legacy inverse results and current Stage-B forward accuracy."""
import csv
import json
from pathlib import Path
import pickle

import lmdb
import numpy as np
import torch
from rdkit import Chem
from utils.spectral_postprocessing import smooth_prediction

from .configuration import ROOT, load_config
from .provenance import fingerprint


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cosine(a, b):
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-20))


def main():
    base = ROOT / "results/harmony_agent_sdbs_100molecules_v1"
    selected = json.loads((base / "evaluator_only/selected_molecules.json").read_text())
    by_index = {r["source_index"]: r for r in selected}
    out = base / "model_audit"
    out.mkdir(exist_ok=False)
    legacy = ROOT / "results/vib2mol_legacy_sdbs"
    inverse, inverse_rows = {}, []
    for mode, candidate_name in (("ir", "mask999_ir_only_b10_t35_k5"),
                                 ("raman", "mask999_raman_only_b10_t35_k5"),
                                 ("both", "mask999_test_b10_t35_k5")):
        suffix = "both" if mode == "both" else mode + "_only"
        rerank = legacy / f"clean_joint_epoch22_mask999_{suffix}_b10_t35_k5"
        candidates = legacy / candidate_name / "candidates.jsonl"
        manifest = json.loads((rerank / "manifest.json").read_text())
        assert fingerprint(candidates)["sha256"] == manifest["candidate_file_sha256"]
        scores = {r["index"]: r for r in read_jsonl(rerank / "per_record.jsonl")}
        matched = []
        for candidate in read_jsonl(candidates):
            index = candidate["source_index"]
            if index not in by_index:
                continue
            item = by_index[index]
            assert candidate["target_inchikey"] == item["inchikey"]
            assert str(candidate["filename"]) == item["filename"]
            score = scores[candidate["index"]]
            assert str(score["filename"]) == item["filename"]
            keys = candidate["prediction_inchikeys"]
            assert bool(keys and keys[0] == item["inchikey"]) == score["base_correct"]
            assert (item["inchikey"] in keys) == score["oracle_at_k"]
            row = {"selection_id": item["selection_id"], "source_index": index, "modality": mode,
                   "stratum": item["complexity_stratum"], **score}
            matched.append(row)
        assert len(matched) == 100
        inverse_rows += matched
        inverse[mode] = {"n": 100, "base_top1": np.mean([r["base_correct"] for r in matched]),
                         "harmony_top1": np.mean([r["harmony_correct"] for r in matched]),
                         "oracle_at_5": np.mean([r["oracle_at_k"] for r in matched]),
                         "complete_coverage": sum(r["complete_coverage"] for r in matched),
                         "manifest": manifest,
                         "candidate_manifest": json.loads((candidates.parent / "manifest.json").read_text())}
    (out / "inverse_per_sample.json").write_text(json.dumps(inverse_rows, indent=2))

    config = load_config()
    dataset = Path(config["metadata_dir"]) / "test.lmdb"
    samples = {}
    env = lmdb.open(str(dataset), readonly=True, subdir=False, lock=False)
    with env.begin() as txn:
        for i in range(pickle.loads(txn.get(b"length"))):
            row = pickle.loads(txn.get(str(i).encode()))
            index = row.get("legacy_record_index")
            if row.get("source") == "sdbs" and index in by_index:
                key = (index, row["modality"])
                assert key not in samples
                assert Chem.MolToInchiKey(Chem.MolFromSmiles(row["canonical_smiles"])) == by_index[index]["inchikey"]
                samples[key] = row
    env.close()
    assert len(samples) == 200
    from scripts.harmospec.predict_smiles import graph_sample, load_harmonet
    from utils.metadata import MetadataCollater
    collator = MetadataCollater(config["metadata_dir"])
    model = load_harmonet(config["checkpoints"]["harmonet"], torch.device("cpu")).eval()
    forward_rows = []
    with torch.inference_mode():
        for item in selected:
            index = item["source_index"]
            theory = {m: samples[index, m]["harmonic_spectrum"] for m in ("ir", "raman")}
            for mid, mod in enumerate(("ir", "raman")):
                row = samples[index, mod]
                sample = graph_sample(item["smiles"], theory, mid, row, collator)
                sample.metadata_record = row
                pred = model(collator([sample]), return_loss=False)["hidden_states"][0].cpu().numpy()
                smooth = smooth_prediction(pred, config["sg_window"], config["sg_order"])
                mask = np.asarray(row["valid_mask"], dtype=bool)
                target = np.asarray(row["experimental_spectrum"])[mask]
                forward_rows.append({"selection_id": item["selection_id"], "source_index": index,
                                     "modality": mod, "stratum": item["complexity_stratum"],
                                     "cosine": cosine(smooth[mask], target),
                                     "raw_cosine": cosine(np.maximum(pred, 0)[mask], target),
                                     "pearson": float(np.corrcoef(smooth[mask], target)[0, 1]),
                                     "force_source": row.get("eqv3_force_source")})
    with (out / "forward_per_sample.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(forward_rows[0]))
        writer.writeheader(); writer.writerows(forward_rows)
    forward = {}
    for mod in ("ir", "raman"):
        rows = [r for r in forward_rows if r["modality"] == mod]
        forward[mod] = {"n": len(rows), "mean_cosine": np.mean([r["cosine"] for r in rows]),
                        "median_cosine": np.median([r["cosine"] for r in rows]),
                        "minimum_cosine": min(r["cosine"] for r in rows),
                        "mean_pearson": np.mean([r["pearson"] for r in rows])}
    strata = {}
    for level in ("simple", "medium", "complex"):
        strata[level] = {m: {k: float(np.mean([r[k] for r in inverse_rows if r["stratum"] == level and r["modality"] == m]))
                            for k in ("base_correct", "harmony_correct", "oracle_at_k")}
                         for m in ("ir", "raman", "both")}
    summary = {"forward": forward, "inverse": inverse, "inverse_by_complexity": strata,
               "forward_config": config, "harmonet_fingerprint": fingerprint(config["checkpoints"]["harmonet"]),
               "selection_fingerprint": fingerprint(base / "evaluator_only/selected_molecules.json"),
               "forward_dataset_fingerprint": fingerprint(dataset),
               "scope": "Forward: cached dataset FullML harmonic inputs + current seam model + SG(19,4), NOT a fresh end-to-end geometry run. Inverse: historical beam10 temperature3.5 formula-filtered top5, full InChIKey; reranking SG(7,3). No agent evaluation."}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"forward": forward, "inverse": {m: {k: v for k, v in x.items() if 'manifest' not in k} for m, x in inverse.items()}, "strata": strata}, indent=2))


if __name__ == "__main__":
    main()
