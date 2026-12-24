"""Select 100 neutral, single-component SDBS molecules without model-performance inputs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import pickle

import lmdb
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import rankdata

from .build_benchmark import ROOT, sha, write_json, condition_text


FUNCTIONS = {
    "carbonyl": "[CX3]=[OX1]", "hydroxyl": "[OX2H]", "ether": "[OD2]([#6])[#6]",
    "amine": "[NX3;!$(N-C=O);!$(N=O)]", "amide": "[NX3][CX3](=[OX1])",
    "nitrile": "[CX2]#N", "nitro": "[N+](=O)[O-]", "halogen": "[F,Cl,Br,I]",
    "sulfur": "[#16]", "alkene": "[CX3]=[CX3]", "alkyne": "[CX2]#[CX2]",
}
WEIGHTS = {"heavy_atoms": .25, "rings": .15, "aromatic_rings": .10,
           "rotatable_bonds": .15, "functional_matches": .20,
           "functional_types": .10, "stereocenters": .05}


def pattern(metadata):
    return "|".join(str(metadata.get(k, "unknown")) for k in
                    ("sample_phase", "preparation", "matrix_high", "matrix_low", "matrix_boundary_cm1"))


def quotas(counts, total):
    """Proportional allocation; retain up to two examples of every available pattern."""
    keys = sorted(counts)
    target = {k: min(2, counts[k]) for k in keys}
    ideal = {k: total * counts[k] / sum(counts.values()) for k in keys}
    while sum(target.values()) < total:
        eligible = [k for k in keys if target[k] < counts[k]]
        key = max(eligible, key=lambda k: (ideal[k] - target[k], k))
        target[key] += 1
    return target


def audit(source, metadata, previous):
    sidecar = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
    old = json.loads(previous.read_text()) if previous.exists() else []
    old_keys = {a["inchikey"].split("-")[0] for a in old}
    queries = {k: Chem.MolFromSmarts(v) for k, v in FUNCTIONS.items()}
    pool, excluded, seen = [], [], set()
    fingerprints = []
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    env = lmdb.open(str(source), readonly=True, subdir=False, lock=False)
    with env.begin() as txn:
        count = pickle.loads(txn.get(b"length"))
        assert count == len(sidecar)
        for index in range(count):
            row = pickle.loads(txn.get(str(index).encode()))
            meta = sidecar[index]
            assert meta["index"] == index and str(meta["filename"]) == str(row["filename"])
            mol = Chem.MolFromSmiles(row["smiles"])
            reasons = []
            if mol is None:
                reasons.append("invalid_structure")
            else:
                if len(Chem.GetMolFrags(mol)) != 1:
                    reasons.append("multiple_components")
                if Chem.GetFormalCharge(mol) != 0:
                    reasons.append("net_charged_structure")
                if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
                    reasons.append("radical_structure")
                if rdMolDescriptors.CalcMolFormula(mol) != row["formula"]:
                    reasons.append("formula_mismatch")
            for mod in ("ir", "raman"):
                values = np.asarray(row.get(mod, []))
                if values.shape != (1024,) or not np.isfinite(values).all() or values.min() < 0 or values.max() <= 0:
                    reasons.append(f"invalid_{mod}")
                if meta[mod].get("match_status") != "image_provenance_unique":
                    reasons.append(f"unresolved_{mod}_metadata")
            key = Chem.MolToInchiKey(mol) if mol else ""
            if not key or key.split("-")[0] in seen:
                reasons.append("missing_or_duplicate_connectivity")
            if reasons:
                excluded.append({"source_index": index, "filename": str(row["filename"]),
                                 "smiles": row["smiles"], "reasons": reasons})
                continue
            seen.add(key.split("-")[0])
            groups = {k: len(mol.GetSubstructMatches(q)) for k, q in queries.items()}
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            item = {"source_index": index, "filename": str(row["filename"]),
                    "smiles": Chem.MolToSmiles(mol), "inchikey": key, "formula": row["formula"],
                    "heavy_atoms": mol.GetNumHeavyAtoms(), "rings": rdMolDescriptors.CalcNumRings(mol),
                    "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
                    "rotatable_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
                    "functional_matches": sum(groups.values()),
                    "functional_types": sum(v > 0 for v in groups.values()),
                    "functional_groups": [k for k, v in groups.items() if v],
                    "stereocenters": len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)),
                    "scaffold": scaffold or "ACYCLIC", "previous_pilot_member": key.split("-")[0] in old_keys,
                    "metadata": meta}
            for mod in ("ir", "raman"):
                item[f"{mod}_pattern"] = pattern(meta[mod]["selected_metadata"])
                item[f"{mod}_condition"] = condition_text(meta[mod])
            pool.append(item)
            fingerprints.append(generator.GetFingerprint(mol))
    env.close()
    return pool, excluded, fingerprints, count


def select(pool, fingerprints, seed):
    n = len(pool)
    score = sum(w * (rankdata([r[k] for r in pool], method="average") - 1) / (n - 1)
                for k, w in WEIGHTS.items())
    order = sorted(range(n), key=lambda i: (score[i], pool[i]["source_index"]))
    for label, group in zip(("simple", "medium", "complex"), np.array_split(order, 3)):
        for i in group:
            pool[i]["complexity_stratum"] = label
            pool[i]["complexity_score"] = float(score[i])
    constraints = {"complexity_stratum": {"simple": 30, "medium": 40, "complex": 30}}
    for mod in ("ir", "raman"):
        constraints[f"{mod}_pattern"] = quotas(Counter(r[f"{mod}_pattern"] for r in pool), 100)
    rows, targets = [], []
    for field, groups in constraints.items():
        for value, target in sorted(groups.items()):
            rows.append([int(r[field] == value) for r in pool])
            targets.append(target)
    rng = np.random.default_rng(seed)
    result = milp(c=rng.random(n), integrality=np.ones(n), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(np.asarray(rows), targets, targets),
                  options={"time_limit": 60})
    if not result.success:
        raise RuntimeError(f"Exact metadata/complexity quotas infeasible: {result.message}")
    chosen = set(np.flatnonzero(result.x > .5).tolist())
    distance = np.array([1 - np.array(DataStructs.BulkTanimotoSimilarity(fp, fingerprints)) for fp in fingerprints])
    def quality(indices):
        sub = distance[np.ix_(indices, indices)].copy()
        np.fill_diagonal(sub, np.inf)
        scaffold_count = len({pool[i]["scaffold"] for i in indices})
        function_count = len({g for i in indices for g in pool[i]["functional_groups"]})
        return scaffold_count + function_count + float(sub.min(axis=1).mean())
    def cell(i):
        return tuple(pool[i][k] for k in constraints)
    # Local diversity improvement; every swap preserves all exact marginal quotas.
    improvements = 0
    while True:
        current = quality(sorted(chosen))
        best = None
        for old in sorted(chosen):
            for new in sorted(set(range(n)) - chosen):
                if cell(old) != cell(new):
                    continue
                value = quality(sorted((chosen - {old}) | {new}))
                if value > current + 1e-10:
                    best, current = (old, new), value
        if best is None:
            break
        chosen.remove(best[0]); chosen.add(best[1])
        improvements += 1
    assert len(chosen) == 100
    for field, groups in constraints.items():
        assert Counter(pool[i][field] for i in chosen) == Counter(groups)
    for i, row in enumerate(pool):
        row["selected"] = i in chosen
        row["selection_reason"] = ("Exact complexity and metadata quotas; within-cell scaffold/function/fingerprint diversity"
                                   if i in chosen else "Eligible but not selected under frozen quotas/diversity policy")
    return constraints, improvements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "vib2mol-v1/datasets/vibench/sdbs/sdbs_test.lmdb")
    parser.add_argument("--metadata", type=Path, default=ROOT / "results/vib2mol_legacy_sdbs/image_provenance_v2/test.jsonl")
    parser.add_argument("--previous-pilot", type=Path, default=ROOT / "results/harmony_agent_sdbs_benchmark100_v1/evaluator_only/answers.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/harmony_agent_sdbs_100molecules_v1")
    parser.add_argument("--seed", type=int, default=624)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new output directory; existing selections are never overwritten")
    pool, excluded, fps, total = audit(args.source, args.metadata, args.previous_pilot)
    constraints, swaps = select(pool, fps, args.seed)
    selected = sorted([r for r in pool if r["selected"]], key=lambda r: (r["complexity_score"], r["source_index"]))
    for number, row in enumerate(selected, 1):
        row["selection_id"] = f"M{number:03d}"
    args.output.mkdir(parents=True)
    private = args.output / "evaluator_only"
    private.mkdir(mode=0o700)
    write_json(private / "selected_molecules.json", selected)
    write_json(private / "eligible_audit.json", pool)
    write_json(private / "excluded.json", excluded)
    manifest = {"source_records": total, "eligible": len(pool), "selected": len(selected),
                "planned_questions": 600, "questions_generated": False, "seed": args.seed,
                "quotas": constraints, "complexity_percentile_weights": WEIGHTS,
                "complexity_caveat": "Structural complexity proxy, NOT measured inverse difficulty; SMARTS groups can overlap. Ties split by source index.",
                "diversity": "Local within-cell swaps maximize scaffold count + functional-group coverage + mean nearest-selected Morgan radius2/2048 Tanimoto distance; not global optimum",
                "diversity_swaps": swaps, "unique_scaffolds_including_acyclic_bucket": len({r['scaffold'] for r in selected}),
                "previous_pilot_members": sum(r["previous_pilot_member"] for r in selected),
                "source_sha256": sha(args.source), "metadata_sha256": sha(args.metadata),
                "script_sha256": sha(Path(__file__)),
                "limitations": ["Neutral single-fragment stored structures only; upstream desalting and real sample purity are not certified.",
                                "Metadata is not inferred from preparation; unknown phase remains unknown.",
                                "No model predictions used for selection. Full legacy test has prior exploratory use."]}
    write_json(private / "manifest.json", manifest)
    fields = ["selection_id", "source_index", "filename", "smiles", "formula", "complexity_stratum", "complexity_score",
              *WEIGHTS, "functional_groups", "scaffold", "ir_condition", "raman_condition", "previous_pilot_member"]
    with (args.output / "selected_molecules.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in selected:
            writer.writerow({**row, "functional_groups": ";".join(row["functional_groups"])})
    lines = ["# SDBS 100分子候选名单（仅出题者使用）", "", "含反向题真实结构，严禁提供给被测agent。旧题库和源数据未改动。", "",
             f"源记录{total}条；严格过滤、去重后{len(pool)}个；选100个，规划600题，尚未生成题目。", "",
             "结构复杂度：简单30、中等40、复杂30；不是按模型表现或已测反解难度分层。",
             f"其中{manifest['previous_pilot_members']}个属于先前18分子pilot，已逐条标记。", "",
             "## Metadata配额", "", "| 模态 | 原样metadata组合（phase/preparation/high/low/boundary） | 可用 | 入选 |", "|---|---|---:|---:|"]
    for mod in ("ir", "raman"):
        counts = Counter(r[f"{mod}_pattern"] for r in pool)
        lines += [f"| {mod} | {key} | {counts[key]} | {value} |".replace(key, key.replace('|', ' / ')) for key, value in constraints[f"{mod}_pattern"].items()]
    lines += ["", "## 名单", "", "| ID | SDBS编号 | 分层 | 重原子 | IR条件 | Raman条件 | SMILES |", "|---|---|---|---:|---|---|---|"]
    lines += [f"| {r['selection_id']} | {r['filename']} | {r['complexity_stratum']} | {r['heavy_atoms']} | {r['ir_condition']} | {r['raman_condition']} | `{r['smiles']}` |" for r in selected]
    lines += ["", "## 审计口径", "", json.dumps(manifest, ensure_ascii=False, indent=2)]
    (args.output / "REVIEW.md").write_text("\n".join(lines))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
