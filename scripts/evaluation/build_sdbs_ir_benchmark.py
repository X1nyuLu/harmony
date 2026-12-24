"""Derive a single-modality+formula benchmark from frozen 264+18 SDBS questions.

Keep the historical module name for IR callers; --modality raman builds the
paired Raman-only counterpart without copying the unused IR files.
"""
import argparse
import json
from pathlib import Path
import shutil

from harmony_mcp.build_inverse_benchmark import frozen_selection
from harmony_mcp.configuration import ROOT
from harmony_mcp.translate_inverse_benchmark import english_condition, sha, write_json


def question_text(answer, modality="ir"):
    if modality not in ("ir", "raman"):
        raise ValueError("Choose ir or raman")
    name, article = ("IR", "an") if modality == "ir" else ("Raman", "a")
    condition = english_condition(answer["metadata"][modality])
    charge = ("The charge indicated by the formula is part of the reported composition. "
              if answer.get("formal_charge") else "")
    return (
        f"I have {article} {name} spectrum of an unknown sample with the molecular formula {answer['formula']}. "
        f"{charge}The {name} spectrum is in `{modality}.txt` and was measured using {condition}.\n\n"
        "What is the most likely molecular structure? Please give your first choice as a SMILES string. "
        "If there are other plausible structures, include them as well (no more than five candidates in total), "
        "and explain which spectral features support your assessment. If the structure cannot be determined "
        "with confidence, explain why.\n\n"
        "The file has two columns: wavenumber (cm⁻¹) followed by nonnegative normalized intensity, "
        "not raw transmittance. Do not assume any measurement conditions that have not been specified.\n"
    )


def build(sources, output, modality="ir"):
    if modality not in ("ir", "raman"):
        raise ValueError("Choose ir or raman")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    pending, seen = [], set()
    for source in sources:
        selection = json.loads((source / "selection.json").read_text())
        answers = json.loads((source / "evaluator_only/answers.json").read_text())
        lookup = {identifier: a for a in answers for identifier in a["tasks"]}
        for task in selection["tasks"]:
            identifier = task["task_id"]
            if identifier in seen:
                raise ValueError(f"Duplicate task: {identifier}")
            seen.add(identifier)
            question = Path(task["question_path"])
            spectrum = question.parent / f"{modality}.txt"
            if sha(question) != task["question_sha256"] or sha(spectrum) != task["input_sha256"][modality]:
                raise ValueError(f"Frozen source changed: {identifier}")
            answer = lookup[identifier]
            pending.append((task, answer, spectrum, question_text(answer, modality)))
    output.mkdir(parents=True)
    private = output / "evaluator_only"
    private.mkdir(mode=0o700)
    tasks, answers = [], []
    for old_task, answer, spectrum, prompt in pending:
        folder = output / "agent" / old_task["task_id"]
        folder.mkdir(parents=True)
        shutil.copyfile(spectrum, folder / f"{modality}.txt")
        question = folder / "question.md"
        question.write_text(prompt)
        hashes = {modality: sha(folder / f"{modality}.txt")}
        tasks.append({**old_task, "modalities": [modality],
                      "question_path": str(question), "question_sha256": sha(question),
                      "input_sha256": hashes})
        answers.append({**answer, "metadata": {modality: answer["metadata"][modality]},
                        "input_sha256": hashes})
    selection = frozen_selection(tasks, output, 624,
                                 f"Frozen SDBS records; {modality.upper()}+formula only; no performance-based selection")
    selection.update(language="en", dataset="sdbs", records=len(tasks),
                     unique_molecules=len({a["inchikey"] for a in answers}),
                     source_selections=[{"path": str(s.resolve()),
                                         "sha256": sha(s / "selection.json")} for s in sources])
    write_json(output / "selection.json", selection)
    write_json(output / "selection_smoke10.json", {**selection, "tasks": tasks[:10],
               "records": min(10, len(tasks)),
               "unique_molecules": len({a["inchikey"] for a in answers[:10]})})
    write_json(output / "agent/questions.json", tasks)
    write_json(private / "answers.json", answers)
    write_json(private / "manifest.json", {
        "schema": f"sdbs-{modality}-formula-inverse-v1", "records": len(tasks),
        "modalities": [modality], "source_selections": selection["source_selections"],
        "script_sha256": sha(Path(__file__)),
        "agent_files": {str(p.relative_to(output / "agent")): sha(p)
                        for p in sorted((output / "agent").rglob("*")) if p.is_file()},
        "caveats": ["Retains charged and duplicate-connectivity records from the supplement.",
                    "Record count is not a count of unique molecular identities.",
                    "Historical test cohort; no model calls made during preparation."]})
    print(json.dumps({"output": str(output), "questions": len(tasks),
                      "modalities": [modality], "formula": True, "paid_calls": 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", type=Path, default=[
        ROOT / "results/harmony_agent_sdbs_inverse264_en_v1",
        ROOT / "results/harmony_agent_sdbs_inverse18_supplement_en_v1"])
    parser.add_argument("--modality", choices=("ir", "raman"), default="ir")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / f"results/harmony_agent_sdbs_{args.modality}_formula282_en_v1"
    build(args.sources, output, args.modality)


if __name__ == "__main__":
    main()
