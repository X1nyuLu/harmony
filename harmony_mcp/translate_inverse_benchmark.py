"""Create an English counterpart of a frozen Chinese SDBS inverse benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from .configuration import ROOT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def english_condition(match):
    if match.get("match_status") != "image_provenance_unique":
        raise ValueError("Translation requires resolved measurement provenance")
    values = match["selected_metadata"]
    key = tuple(values.get(k, "unknown") for k in
                ("sample_phase", "preparation", "matrix_high", "matrix_low"))
    descriptions = {
        ("unknown", "film", "none", "none"): "a film sample",
        ("unknown", "kbr_disc", "kbr", "kbr"): "a KBr pellet",
        ("unknown", "nujol_mull", "nujol", "nujol"): "a Nujol mull",
        ("unknown", "solution_cell", "ccl4", "ccl4"): "a solution in carbon tetrachloride",
        ("unknown", "solution_cell", "water", "water"): "an aqueous solution",
        ("liquid", "neat", "none", "none"): "a neat liquid sample",
        ("solid", "powder", "none", "none"): "a solid powder",
    }
    if values.get("matrix_boundary_cm1") is not None or key not in descriptions:
        raise ValueError(f"Unreviewed measurement condition: {values}")
    return descriptions[key]


def english_question(answer):
    ir = english_condition(answer["metadata"]["ir"])
    raman = english_condition(answer["metadata"]["raman"])
    return (
        f"I have spectra of an unknown sample with the molecular formula {answer['formula']}. "
        "The IR spectrum is in `ir.txt`, and the Raman spectrum is in `raman.txt`. "
        f"The IR spectrum was measured using {ir}, and the Raman spectrum using {raman}.\n\n"
        "What is the most likely molecular structure? Please give your first choice as a SMILES string. "
        "If there are other plausible structures, include them as well (no more than five candidates in total), "
        "and explain which spectral features support your assessment. If the structure cannot be determined "
        "with confidence, explain why.\n\n"
        "Both files have two columns: wavenumber (cm⁻¹) followed by nonnegative normalized intensity, "
        "not raw transmittance. Use the measurement conditions given for each spectrum separately, "
        "and do not assume any conditions that have not been specified.\n"
    )


def translate(source, output):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    manifest = json.loads((source / "evaluator_only/manifest.json").read_text())
    for name, expected in manifest["agent_files"].items():
        if sha(source / "agent" / name) != expected:
            raise ValueError(f"Source benchmark changed: {name}")
    answers = json.loads((source / "evaluator_only/answers.json").read_text())
    tasks = json.loads((source / "agent/questions.json").read_text())
    mapping = {identifier: answer for answer in answers for identifier in answer["tasks"]}
    prompts = {t["task_id"]: english_question(mapping[t["task_id"]]) for t in tasks}
    output.mkdir(parents=True)
    shutil.copytree(source / "agent", output / "agent")
    shutil.copytree(source / "evaluator_only", output / "evaluator_only")
    (output / "evaluator_only").chmod(0o700)
    for task in tasks:
        (output / "agent" / task["question"]).write_text(prompts[task["task_id"]])
    for name in ("selection.json", "selection_smoke10.json"):
        selection = json.loads((source / name).read_text())
        for task in selection["tasks"]:
            question = output / "agent" / task["question"]
            task.update(question_path=str(question), question_sha256=sha(question))
            for modality, expected in task["input_sha256"].items():
                assert sha(question.parent / f"{modality}.txt") == expected
        selection.update(benchmark=str(output), language="en", translated_from=str(source),
                         source_selection_sha256=sha(source / name))
        write_json(output / name, selection)
    manifest.update(language="en", wording_version="natural-en-v1", translated_from=str(source),
                    source_manifest_sha256=sha(source / "evaluator_only/manifest.json"),
                    translation_script_sha256=sha(Path(__file__)),
                    agent_files={str(p.relative_to(output / "agent")): sha(p)
                                 for p in sorted((output / "agent").rglob("*")) if p.is_file()})
    write_json(output / "evaluator_only/manifest.json", manifest)
    review = ["# SDBS dual-spectrum inverse benchmark — English review copy", "",
              "For benchmark administrators only. Do not expose this booklet or other tasks to an evaluated agent.", "",
              "264 inverse questions. Task IDs, order, formulas, spectra, measurement conditions and reference answers "
              "are unchanged from the Chinese version. No pipeline or model choice is prescribed in the questions.", ""]
    for task in tasks:
        review += [f"## {task['task_id']}", "", f"[Individual question](agent/{task['question']})", "", prompts[task["task_id"]]]
    (output / "REVIEW.md").write_text("\n".join(review))
    (output / "ADMIN.md").write_text(
        "# Administrator notes\n\n"
        "Mount only agent/<task_id>/ in a fresh isolated session. Never expose evaluator_only, the source datasets, "
        "the full question collection, previous runs or model evaluation results. Directory separation and mode 0700 "
        "do not isolate an agent running under the same account; use a container, separate account or file-access allowlist.\n\n"
        "This is an English counterpart, not a new sample. All 264 eligible molecules and 18 exclusions are unchanged. "
        "See evaluator_only/source_audit.csv for the complete 282-record audit. Stored structures are neutral and "
        "single-component; original sample purity and upstream desalting history are not certified.\n\n"
        "selection.json runs the full cohort; selection_smoke10.json uses the same ten task IDs and order as the Chinese "
        "engineering smoke subset. These repeated-language tasks are paired, not independent molecules. Do not carry "
        "conversation history between languages.\n\n"
        "Use the same inputs, metadata and model settings across comparison arms. Report full-InChIKey and connectivity "
        "Top-1/Top-5 separately, validity, failures and cost; failed tasks stay in the denominator. "
        "Freeze the guidance version stored in evaluator_only/search_guidance.txt. Its search budgets are advisory, "
        "not server-enforced, so audit actual usage. Align legacy SG(7,3) and MCP SG(19,4) before a formal comparison. "
        "Disclose the local-shell permission difference between the no-MCP and MCP-only settings.\n\n"
        "The legacy SDBS test set has been used in earlier exploratory work. Translation does not create an untouched "
        "test set; do not select questions based on resulting performance. No agent evaluation is launched by this script.\n")
    print(json.dumps({"output": str(output), "questions": len(tasks), "language": "en", "spectra_unchanged": True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/harmony_agent_sdbs_inverse264_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "results/harmony_agent_sdbs_inverse264_en_v1")
    args = parser.parse_args()
    translate(args.source, args.output)


if __name__ == "__main__":
    main()
