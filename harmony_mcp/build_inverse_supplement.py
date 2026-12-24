"""Build the 18 previously excluded SDBS records as a separate inverse cohort."""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import lmdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .build_benchmark import sha, write_json
from .build_inverse_benchmark import task_identifier, frozen_selection
from .configuration import ROOT
from .guidance import SEARCH_GUIDANCE_VERSION
from .translate_inverse_benchmark import english_condition, english_question


def build(source: Path, metadata: Path, main: Path, output: Path) -> dict:
    source, metadata, main, output = (p.resolve() for p in (source, metadata, main, output))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    main_manifest = json.loads((main / "evaluator_only/manifest.json").read_text())
    if sha(source) != main_manifest["source_sha256"] or sha(metadata) != main_manifest["metadata_sha256"]:
        raise ValueError("Original source or metadata no longer matches the 264-question audit")
    excluded = json.loads((main / "evaluator_only/excluded.json").read_text())
    if len(excluded) != 18 or Counter(x["reasons"][0] for x in excluded) != {
            "net_charged_structure": 17, "missing_or_duplicate_connectivity": 1}:
        raise ValueError("The frozen exclusion cohort is not the expected 17+1 records")
    sidecar = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
    output.mkdir(parents=True)
    public, private = output / "agent", output / "evaluator_only"
    public.mkdir()
    private.mkdir(mode=0o700)
    tasks, answers = [], []
    environment = lmdb.open(str(source), readonly=True, subdir=False, lock=False)
    with environment.begin() as transaction:
        for excluded_row in sorted(excluded, key=lambda x: x["source_index"]):
            index = excluded_row["source_index"]
            row = pickle.loads(transaction.get(str(index).encode()))
            match = sidecar[index]
            if match["index"] != index or str(match["filename"]) != str(row["filename"]):
                raise ValueError(f"Misaligned metadata at source index {index}")
            molecule = Chem.MolFromSmiles(row["smiles"])
            if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
                raise ValueError(f"Invalid supplemental structure at source index {index}")
            formula = rdMolDescriptors.CalcMolFormula(molecule)
            if formula != row["formula"]:
                raise ValueError(f"Formula mismatch at source index {index}")
            for modality in ("ir", "raman"):
                values = np.asarray(row[modality])
                if values.shape != (1024,) or not np.isfinite(values).all() or values.min() < 0:
                    raise ValueError(f"Invalid {modality} spectrum at source index {index}")
                english_condition(match[modality])
            identifier = task_identifier(main_manifest["seed"], index)
            folder = public / identifier
            folder.mkdir()
            for modality in ("ir", "raman"):
                np.savetxt(folder / f"{modality}.txt",
                           np.column_stack((np.linspace(400, 4000, 1024), row[modality])),
                           fmt="%.10g", header="wavenumber_cm-1 normalized_intensity")
            task = {"task_id": identifier, "task_type": "structure_proposal",
                    "modalities": ["ir", "raman"], "formula": formula,
                    "question": f"{identifier}/question.md"}
            answer = {"source_index": index, "filename": str(row["filename"]),
                      "smiles": Chem.MolToSmiles(molecule),
                      "inchikey": Chem.MolToInchiKey(molecule), "formula": formula,
                      "formal_charge": Chem.GetFormalCharge(molecule),
                      "reasons_excluded_from_main": excluded_row["reasons"],
                      "metadata": match, "tasks": [identifier]}
            question = english_question(answer)
            if answer["formal_charge"]:
                question = question.replace(
                    "The IR spectrum is in `ir.txt`",
                    "The charge indicated by the formula is part of the reported composition. "
                    "The IR spectrum is in `ir.txt`")
            (folder / "question.md").write_text(question)
            answers.append({**answer,
                            "input_sha256": {m: sha(folder / f"{m}.txt") for m in ("ir", "raman")}})
            tasks.append(task)
    environment.close()
    write_json(public / "questions.json", tasks)
    write_json(private / "answers.json", answers)
    selected = [{**task,
                 "question_path": str((public / task["question"]).resolve()),
                 "question_sha256": sha(public / task["question"]),
                 "input_sha256": answer["input_sha256"]}
                for task, answer in zip(tasks, answers)]
    selection = frozen_selection(selected, output, main_manifest["seed"],
                                 "All 18 exclusions from the frozen 264-question cohort; "
                                 "charged and duplicate-connectivity strata; no performance-based selection")
    selection.update(language="en", supplement_to=str(main),
                     guidance_version=SEARCH_GUIDANCE_VERSION)
    write_json(output / "selection.json", selection)
    manifest = {"schema": "sdbs-dual-inverse-supplement-v1", "language": "en",
                "source": str(source), "source_sha256": sha(source),
                "metadata_sha256": sha(metadata), "main_manifest_sha256": sha(main / "evaluator_only/manifest.json"),
                "excluded_sha256": sha(main / "evaluator_only/excluded.json"),
                "source_indices": [x["source_index"] for x in answers],
                "exclusion_reasons": dict(Counter(r for x in answers for r in x["reasons_excluded_from_main"])),
                "questions": len(tasks), "guidance_version": SEARCH_GUIDANCE_VERSION,
                "agent_files": {str(p.relative_to(public)): sha(p)
                                for p in sorted(public.rglob("*")) if p.is_file()},
                "caveats": ["17 stored reference structures have formal charge; they are retained exactly as recorded.",
                            "One record duplicates a main-cohort connectivity and is not an independent molecule.",
                            "Charge-bearing formulas may be outside the legacy generator's training distribution.",
                            "Historical SDBS test use remains; this is a separate record-level supplement."]}
    write_json(private / "manifest.json", manifest)
    (output / "ADMIN.md").write_text(
        "# SDBS 18-record supplement\n\nEach task has its own question.md, ir.txt and raman.txt. "
        "Mount only the individual task directory for an evaluated agent. "
        "Keep evaluator_only private. Use identical selection.json for both agent settings. "
        "These 18 records were excluded from the neutral, unique-connectivity main cohort; "
        "17 are formally charged and one repeats a main-cohort connectivity. "
        "The ionic formulas and source structures are preserved as stored. "
        "Report charged and duplicate strata separately. Combining 264+18 yields 282 records, "
        "not 282 independent molecular connectivities.\n")
    return {"output": str(output), "questions": len(tasks),
            "charged": sum(a["formal_charge"] != 0 for a in answers),
            "duplicate_connectivity": sum("missing_or_duplicate_connectivity" in a["reasons_excluded_from_main"]
                                          for a in answers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "vib2mol-v1/datasets/vibench/sdbs/sdbs_test.lmdb")
    parser.add_argument("--metadata", type=Path, default=ROOT / "results/vib2mol_legacy_sdbs/image_provenance_v2/test.jsonl")
    parser.add_argument("--main", type=Path, default=ROOT / "results/harmony_agent_sdbs_inverse264_en_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "results/harmony_agent_sdbs_inverse18_supplement_en_v1")
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.metadata, args.main, args.output), indent=2))


if __name__ == "__main__":
    main()
