"""Add audited inferred conditions to a frozen NIST benchmark without changing spectra."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from harmony_mcp.build_nist_inverse_benchmark import read_records
from harmony_mcp.configuration import ROOT
from scripts.evaluation.nist_inferred_metadata import condition_text, file_sha256, load_conditions


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def build(source_benchmark, sidecar, output):
    source_benchmark, sidecar, output = [p.resolve() for p in (source_benchmark, sidecar, output)]
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest = json.loads((source_benchmark / "evaluator_only/manifest.json").read_text())
    source = Path(manifest["source"])
    if file_sha256(source) != manifest["source_sha256"]:
        raise ValueError("Original NIST source changed since benchmark creation")
    originals = read_records(source)
    conditions = load_conditions(sidecar, originals, source)
    answers = json.loads((source_benchmark / "evaluator_only/answers.json").read_text())
    mapping = {a["tasks"][0]: a for a in answers}
    selection = json.loads((source_benchmark / "selection.json").read_text())
    tasks, revised_answers, prepared = [], [], []
    for task in selection["tasks"]:
        answer = mapping[task["task_id"]]
        old_question = Path(task["question_path"])
        ir = old_question.parent / "ir.txt"
        if (file_sha256(old_question) != task["question_sha256"]
                or file_sha256(ir) != task["input_sha256"]["ir"]):
            raise ValueError(f"Frozen question/input changed: {task['task_id']}")
        index = answer["source_index"]
        if answer["smiles"] != originals[index]["smiles"]:
            raise ValueError(f"Benchmark/source identity differs at {index}")
        text = old_question.read_text()
        needle = "The measurement conditions are not provided."
        if text.count(needle) != 1:
            raise ValueError("Expected the original unknown-metadata NIST question wording")
        condition = conditions[index]
        text = text.replace(needle, condition_text(condition))
        prepared.append((task, answer, condition, text, ir))
    output.mkdir(parents=True)
    private = output / "evaluator_only"
    private.mkdir(mode=0o700)
    for task, answer, condition, text, ir in prepared:
        folder = output / "agent" / task["task_id"]
        folder.mkdir(parents=True)
        question = folder / "question.md"
        question.write_text(text)
        shutil.copyfile(ir, folder / "ir.txt")
        tasks.append({**task, "question_path": str(question),
                      "question_sha256": file_sha256(question)})
        revised_answers.append({**answer, "metadata": {"ir": condition["values"]},
                                "metadata_status": condition["match_status"],
                                "metadata_annotation_inferred": condition["inferred"]})
    counts = dict(Counter(c["match_status"] for _, _, c, _, _ in prepared))
    annotations = {"policy": "retrospective molecule-and-spectrum-inferred metadata; unresolved stays unknown",
                   "source_benchmark": str(source_benchmark), "sidecar": str(sidecar),
                   "sidecar_sha256": file_sha256(sidecar), "status_counts": counts,
                   "provenance_note": "Recovery used reference identities and spectral similarity; "
                                      "not independently verified metadata. No identities or scores are public."}
    selection.update(tasks=tasks, benchmark=str(output), metadata_annotation=annotations)
    write_json(output / "selection.json", selection)
    smoke = json.loads((source_benchmark / "selection_smoke10.json").read_text())
    lookup = {t["task_id"]: t for t in tasks}
    smoke.update(tasks=[lookup[t["task_id"]] for t in smoke["tasks"]],
                 benchmark=str(output), metadata_annotation=annotations)
    write_json(output / "selection_smoke10.json", smoke)
    write_json(output / "agent/questions.json", tasks)
    write_json(private / "answers.json", sorted(revised_answers, key=lambda a: a["source_index"]))
    for name in ("source_audit.csv", "excluded.json", "search_guidance.txt"):
        if (source_benchmark / "evaluator_only" / name).exists():
            shutil.copyfile(source_benchmark / "evaluator_only" / name, private / name)
    manifest.update(schema="nist-ir-inverse-inferred-metadata-v1", metadata_policy=annotations["policy"],
                    metadata_annotation=annotations, script_sha256=file_sha256(Path(__file__)),
                    agent_files={str(p.relative_to(output / "agent")): file_sha256(p)
                                 for p in sorted((output / "agent").rglob("*")) if p.is_file()})
    write_json(private / "manifest.json", manifest)
    (output / "ADMIN.md").write_text(
        "# NIST inferred-metadata benchmark\n\n"
        "One isolated task directory per agent. Never expose evaluator_only, source LMDBs, other tasks or runs.\n\n"
        "Task IDs, ordering, formulas, IR bytes and all original records (including mixtures) are unchanged. "
        "Use the same inferred conditions for no-MCP, MCP and fixed reranking; do not merge with unknown-only runs. "
        "Retrospective recovery used reference identity and spectral similarity. These are inferred annotations, "
        "not independent measured labels, and this limitation must be reported. Recovery scores and candidate "
        "identities remain private. Unresolved/unmatched records remain unknown.\n\n"
        "MCP accepts five scientific condition values, not an annotation-confidence flag. The inferred nature "
        "is recorded in the question and benchmark provenance; fixed reranking uses the same value-only payload. "
        "Report all-record and recovered/unresolved strata. Historical 1198-record fixed results exclude mixtures; "
        "compare on the explicit shared cohort, not against the full 1215 denominator. No paid calls launched.\n")
    result = {"output": str(output), "questions": len(tasks), "status_counts": counts,
              "inferred": sum(c["inferred"] for _, _, c, _, _ in prepared), "paid_calls": 0}
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-benchmark", type=Path,
                        default=ROOT / "results/harmony_agent_nist_inverse1215_en_v1")
    parser.add_argument("--sidecar", type=Path,
                        default=ROOT / "datasets/legacy-nist-vib2mol-v1/metadata/test.jsonl")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/harmony_agent_nist_inverse1215_inferred_en_v1")
    args = parser.parse_args()
    build(args.source_benchmark, args.sidecar, args.output)


if __name__ == "__main__":
    main()
