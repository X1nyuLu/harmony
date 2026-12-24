"""Freeze all legacy NIST test records as IR+formula questions.

Only individual task directories are agent inputs. References, dataset indices,
cohort exclusions and provenance stay in evaluator_only. No LLM calls are made.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import pickle
import random

import lmdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .build_benchmark import sha, write_json
from .build_inverse_benchmark import frozen_selection
from .configuration import ROOT
from .guidance import INVERSE_SEARCH_GUIDANCE, SEARCH_GUIDANCE_VERSION
from scripts.evaluation.structure_identity import IDENTITY_POLICY, IDENTITY_DESCRIPTION


def task_identifier(seed, index):
    payload = f"nist-inverse-ir-v1:{seed}:{index}"
    return "Q" + hashlib.sha256(payload.encode()).hexdigest()[:12]


def question_text(formula):
    """Natural-language request only; no suggested model or search pipeline."""
    return (
        f"I have an IR spectrum of an unknown sample with the molecular formula {formula}. "
        "The spectrum is in `ir.txt`; no Raman spectrum is available. "
        "The measurement conditions are not provided.\n\n"
        "What is the most likely molecular structure? Please give your first choice as a SMILES string. "
        "If there are other plausible structures, include them as well (no more than five candidates in total), "
        "and explain which spectral features support your assessment. If the structure cannot be determined "
        "with confidence, explain why. For a structure containing disconnected components, "
        "use dot-separated SMILES to represent the complete structure.\n\n"
        "The file has two columns: wavenumber (cm⁻¹) followed by nonnegative normalized intensity, "
        "not raw transmittance. Do not assume any measurement conditions that have not been specified.\n"
    )


def read_records(path):
    environment = lmdb.open(str(path), readonly=True, lock=False, subdir=False)
    try:
        with environment.begin() as transaction:
            count = pickle.loads(transaction.get(b"length"))
            return [pickle.loads(transaction.get(str(index).encode())) for index in range(count)]
    finally:
        environment.close()


def audit_cohort(source, joint_test, cohort="full"):
    """Retain all records; use joint test membership only as a comparison stratum.

    Do not neutral-only filter or deduplicate: the final SDBS benchmark also
    uses record-level evaluation. Multi-component records are explicitly audited.
    """
    originals = read_records(source)
    protected = {}
    for row in read_records(joint_test):
        if row.get("source") != "nist":
            continue
        prefix = "legacy-nist:test:"
        identifier = row.get("source_record_id", "")
        if not identifier.startswith(prefix):
            raise ValueError(f"Unexpected NIST provenance: {identifier}")
        index = int(identifier.removeprefix(prefix))
        if index in protected or not 0 <= index < len(originals):
            raise ValueError(f"Invalid or repeated source index: {index}")
        protected[index] = row
    if not protected:
        raise ValueError("No NIST test records in the joint evaluation dataset")

    answers, exclusions = [], []
    for index, row in enumerate(originals):
        smiles = row["smiles"]
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid reference at NIST test index {index}")
        key = Chem.MolToInchiKey(molecule)
        if not key or rdMolDescriptors.CalcMolFormula(molecule) != row["formula"]:
            raise ValueError(f"Reference identity/formula audit failed at {index}")
        multiple = len(Chem.GetMolFrags(molecule)) != 1
        if cohort == "legacy-clean" and index not in protected:
            exclusions.append({"source_index": index, "filename": str(index), "smiles": smiles,
                               "reasons": ["multiple_components" if multiple else
                                           "not_in_frozen_joint_test"]})
            continue
        if index in protected:
            joint_smiles = protected[index].get("canonical_smiles") or protected[index].get("smiles")
            joint_molecule = Chem.MolFromSmiles(joint_smiles) if joint_smiles else None
            if joint_molecule is None or Chem.MolToInchiKey(joint_molecule) != key:
                raise ValueError(f"Joint/source identity differs at {index}")
        spectrum = np.asarray(row.get("ir", []))
        if (spectrum.shape != (1024,) or not np.isfinite(spectrum).all()
                or spectrum.min() < 0 or spectrum.max() <= 0):
            raise ValueError(f"Invalid IR at NIST test index {index}; no silent exclusion")
        answers.append({
            "source_index": index, "filename": str(index), "smiles": smiles,
            "inchikey": key, "formula": row["formula"],
            "formal_charge": Chem.GetFormalCharge(molecule),
            "component_count": len(Chem.GetMolFrags(molecule)),
            "legacy_clean_cohort": index in protected,
            "metadata": {"ir": {}}, "metadata_status": "unknown_no_image_id",
        })
    return originals, answers, exclusions


def make_selection(tasks, output, seed, answers, scope):
    selection = frozen_selection(tasks, output, seed, scope)
    selected_ids = {task["task_id"] for task in tasks}
    keys = [answer["inchikey"] for answer in answers if answer["tasks"][0] in selected_ids]
    selection.update(language="en", dataset="nist", records=len(tasks),
                     unique_molecules=len(set(keys)),
                     unique_connectivities=len({key.split("-")[0] for key in keys}),
                     identity_policy=IDENTITY_POLICY)
    return selection


def build(args):
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite benchmark: {args.output}")
    cohort = getattr(args, "cohort", "full")
    originals, answers, exclusions = audit_cohort(args.source, args.joint_test, cohort)
    args.output.mkdir(parents=True)
    public, private = args.output / "agent", args.output / "evaluator_only"
    public.mkdir()
    private.mkdir(mode=0o700)
    tasks = []
    grid = np.linspace(400, 4000, 1024)
    for position, answer in enumerate(answers):
        index = answer["source_index"]
        identifier = task_identifier(args.seed, index)
        folder = public / identifier
        folder.mkdir()
        np.savetxt(folder / "ir.txt", np.column_stack((grid, originals[index]["ir"])),
                   fmt="%.10g", header="wavenumber_cm-1 normalized_intensity")
        (folder / "question.md").write_text(question_text(answer["formula"]), encoding="utf-8")
        tasks.append({"task_id": identifier, "task_type": "structure_proposal", "modalities": ["ir"],
                      "formula": answer["formula"], "question": f"{identifier}/question.md"})
        answer.update(group_id=f"G{position + 1:04d}", tasks=[identifier],
                      input_sha256={"ir": sha(folder / "ir.txt")})
    random.Random(args.seed).shuffle(tasks)
    write_json(public / "questions.json", tasks)
    write_json(private / "answers.json", answers)
    write_json(private / "excluded.json", exclusions)
    by_index = {answer["source_index"]: answer for answer in answers}
    rejected = {row["source_index"]: row for row in exclusions}
    audit = [{"source_index": index, "included": index in by_index,
              "task_id": by_index[index]["tasks"][0] if index in by_index else "",
              "reason": "eligible" if index in by_index else ";".join(rejected[index]["reasons"]),
              "component_count": by_index[index]["component_count"] if index in by_index else "",
              "legacy_clean_cohort": by_index[index]["legacy_clean_cohort"] if index in by_index else False}
             for index in range(len(originals))]
    with (private / "source_audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    selected = [{**task, "question_path": str((public / task["question"]).resolve()),
                 "question_sha256": sha(public / task["question"]),
                 "input_sha256": {"ir": sha(public / task["task_id"] / "ir.txt")}} for task in tasks]
    write_json(args.output / "selection.json", make_selection(
        selected, args.output, args.seed, answers,
        f"Legacy NIST {cohort} record cohort; retain charged/repeated identities and, in full mode, "
        "all multi-component records; one IR+formula task per record; no performance-based selection"))
    write_json(args.output / "selection_smoke10.json", make_selection(
        selected[:10], args.output, args.seed, answers,
        "First ten tasks of seeded full-cohort order; engineering smoke, not an accuracy estimate"))
    manifest = {
        "schema": "nist-ir-inverse-benchmark-v2", "language": "en", "dataset": "nist", "cohort": cohort,
        "source": str(args.source.resolve()), "source_sha256": sha(args.source),
        "joint_test": str(args.joint_test.resolve()), "joint_test_sha256": sha(args.joint_test),
        "seed": args.seed, "source_records": len(originals), "questions": len(tasks),
        "unique_molecules": len({answer["inchikey"] for answer in answers}),
        "unique_connectivities": len({answer["inchikey"].split("-")[0] for answer in answers}),
        "excluded_count": len(exclusions),
        "component_counts": dict(Counter(answer["component_count"] for answer in answers)),
        "legacy_clean_cohort_records": sum(answer["legacy_clean_cohort"] for answer in answers),
        "exclusion_reasons": dict(Counter(reason for row in exclusions for reason in row["reasons"])),
        "task_types": {"structure_proposal": len(tasks), "forward_prediction": 0},
        "grid": [400, 4000, 1024], "spectra": "Original legacy arrays; no replacement, smoothing or renormalization",
        "metadata_policy": "Unknown; do not use target-spectrum-inferred metadata or assume gas phase",
        "identity_policy": IDENTITY_POLICY, "identity_description": IDENTITY_DESCRIPTION,
        "guidance_version": SEARCH_GUIDANCE_VERSION,
        "guidance_sha256": hashlib.sha256(INVERSE_SEARCH_GUIDANCE.encode()).hexdigest(),
        "script_sha256": sha(Path(__file__)),
        "agent_files": {str(path.relative_to(public)): sha(path)
                        for path in sorted(public.rglob("*")) if path.is_file()},
        "caveats": ["Record-level cohort; repeated molecular identities are retained and must not be treated as independent molecules.",
                    "The legacy test set has prior exploratory use; this is not a new untouched cohort.",
                    "Retained multi-component targets require complete dot-separated structure identities; do not strip components or score only the largest fragment.",
                    "Historical HARMONY reranking evaluated only 1198 single-component records; that score is not a full-1215 baseline.",
                    "Directory separation and mode 0700 are not access isolation for an agent using the same account.",
                    "No agent evaluation was launched. SDBS MCP generators must not be silently reused as NIST generators."],
    }
    write_json(private / "manifest.json", manifest)
    (private / "search_guidance.txt").write_text(INVERSE_SEARCH_GUIDANCE + "\n")
    review = ["# NIST IR + formula inverse questions — administrator review", "",
              f"{len(tasks)} record-level questions. Do not expose this booklet to evaluated agents.", ""]
    for task in tasks:
        review.extend([f"## {task['task_id']}", "", f"[Individual task](agent/{task['question']})", "",
                       (public / task["question"]).read_text(), ""])
    (args.output / "REVIEW.md").write_text("\n".join(review), encoding="utf-8")
    (args.output / "ADMIN.md").write_text(
        "# NIST benchmark administration\n\n"
        "Mount only agent/<task_id>/ in each fresh session; never expose evaluator_only, source LMDBs, "
        "other tasks, the review booklet or historical outputs. Use a container, separate account or access allowlist.\n\n"
        "Use selection.json for the full record cohort and selection_smoke10.json for engineering validation. "
        "Inputs are original IR + formula, with no Raman or known measurement metadata. Unrecorded metadata "
        "is unknown, not none or gas. Target-spectrum similarity assignments must not be supplied as measured conditions.\n\n"
        "Freeze inputs, model checkpoints, SG, guidance and budgets across comparison arms. Score primary "
        "reference-aware E/Z and secondary full InChIKey/connectivity; failures stay in the denominator. "
        "Retain repeated identities and all components; require complete dot-separated reference identities. "
        "Report the full denominator and single-/multi-component strata separately. Historical HARMONY "
        "reranking on 1198 records is not a complete 1215-record baseline; unsupported component inference "
        "must be reported as failure rather than silently removed. The optional legacy-clean cohort is "
        "available only for reproducing the historical comparison.\n\n"
        "The current default MCP deployment uses SDBS checkpoints. A NIST MCP run additionally needs "
        "NIST checkpoint configuration and validation of the IR-only native model contract; this builder "
        "does not modify deployment or launch an agent.\n", encoding="utf-8")
    result = {key: manifest[key] for key in ("source_records", "questions", "unique_molecules",
                                            "unique_connectivities", "excluded_count", "exclusion_reasons",
                                            "component_counts", "legacy_clean_cohort_records")}
    result.update(output=str(args.output.resolve()), language="en", no_llm_calls=True)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "vib2mol-v1/datasets/vibench/nist/nist_test.lmdb")
    parser.add_argument("--joint-test", type=Path, default=ROOT / "datasets/harmospec-legacy-nist-sdbs-joint-v1/test.lmdb")
    parser.add_argument("--output", type=Path, default=ROOT / "results/harmony_agent_nist_inverse1215_en_v1")
    parser.add_argument("--cohort", choices=("full", "legacy-clean"), default="full",
                        help="full retains every original record; legacy-clean reproduces the old subset only")
    parser.add_argument("--seed", type=int, default=624)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
