"""Codex baselines for formula-constrained (C) and composition-constrained (D) sequencing."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from harmony_mcp.codex_mapping_smoke import checked_csv
from scripts.peptide.blind_peptide_codex import (
    DEFAULT_ARM, ARMS, CV, ROOT, benchmark_path, reference_instruction, run_path,
    frozen_selection, parse_ranking, read_records,
    save, sha, test_prompt,
)
from scripts.peptide.sequence_pools import make_pools


def question_text(record, task, prior, arm):
    intro, _ = test_prompt(record)
    if task == "C":
        constraint = f"The neutral molecular formula of the intact peptide is {prior}."
    else:
        composition = ", ".join(f"{aa} × {n}" for aa, n in sorted(Counter(prior).items()))
        constraint = f"I know the residue counts ({composition}), but not their order."
    question = (
        "Which N-to-C sequence best explains the spectrum? Rank the five most plausible distinct "
        "sequences consistent with the information above. If fewer than five are possible, list "
        "all of them. Use standard uppercase one-letter amino-acid codes. Briefly explain which "
        "observed bands support your ranking and how well you can distinguish different orders. "
        "If the prior determines the sequence, say so.\n\n"
        "You may use local Python to analyze the supplied files and enumerate possible sequences. "
        "Use only these files and your own knowledge, without web searches, external reference "
        "libraries, spectroscopy models, MCP tools, or other project files.\n\n"
        'Return one JSON object with "ranking" (an ordered array of sequences) and "evidence" '
        "(your brief explanation)."
    )
    paragraphs = [intro, constraint]
    if arm == "with_reference":
        paragraphs.append(reference_instruction())
    return "\n\n".join([*paragraphs, question]) + "\n"


def build(root, arm):
    base = benchmark_path("b", arm)
    source = json.loads((base / "selection.json").read_text())
    answers = json.loads((base / "evaluator_only/answers.json").read_text())
    baseline = {}
    for item in source["tasks"]:
        label = answers[item["task_id"]]
        if label["arm"] == arm:
            baseline[label["experimental_id"]] = item, label
    grouped = defaultdict(list)
    for f in range(5):
        for r in read_records(ROOT / "datasets" / f"{CV}-fold{f}" / "test.lmdb"):
            fields = ("sequence", "smiles", "experimental_id", "sample_phase", "preparation",
                      "matrix_high", "matrix_low", "metadata_inferred", "laser_wavelength_nm")
            grouped[len(r["sequence"])].append(dict(fold=f, acquisition=r.get("acquisition"), **{k: r[k] for k in fields}))

    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "benchmark"
        tasks, labels, libraries = [], {}, {}
        for length, records in sorted(grouped.items()):
            pools = make_pools(records, length, ["C", "D"])
            for record in records:
                item, label = baseline.pop(record["experimental_id"])
                if (label["sequence"], label["fold"], label["phase"]) != (
                        record["sequence"], record["fold"], record["sample_phase"]):
                    raise ValueError("Record differs from the frozen B benchmark")
                for task, prior in record["pool_keys"]:
                    ident = "Q" + hashlib.sha256(f"cd-v2/{task}/{item['task_id']}".encode()).hexdigest()[:12]
                    folder = stage / "agent" / ident
                    folder.mkdir(parents=True)
                    question = folder / "question.md"
                    question.write_text(question_text(record, task, prior, arm))
                    for name, digest in item["csv_sha256"].items():
                        data = checked_csv(Path(item["question_path"]), name, digest)
                        (folder / name).write_bytes(data)
                    pool_key = f"{task}/{length}/{prior}"
                    libraries[pool_key] = sorted(pools[task, prior])
                    labels[ident] = dict(**label, task=task, prior=prior, pool_key=pool_key,
                                         pool_size=len(libraries[pool_key]), b_task_id=item["task_id"])
                    tasks.append(dict(task_id=ident, question_path=str(root / question.relative_to(stage)),
                                      question_sha256=sha(question), csv_sha256=item["csv_sha256"]))
        if baseline or not tasks:
            raise ValueError("Test folds and frozen B selection differ")
        random.Random(624).shuffle(tasks)
        selection = frozen_selection(tasks, root, 624, f"Five test folds, tasks C and D, {arm}")
        selection["unique_molecules"] = len({label["sequence"] for label in labels.values()})
        save(stage / "selection.json", selection)
        save(stage / "evaluator_only/answers.json", labels)
        save(stage / "evaluator_only/pools.json", libraries)
        stage.rename(root)
    print(f"{len(tasks)} questions prepared in {root}")


def score(root, run):
    selection = json.loads((run / "selection.json").read_text())
    frozen = json.loads((root / "selection.json").read_text())
    for field in ("tasks", "model", "reasoning_effort", "mcp", "web_search"):
        if selection[field] != frozen[field]:
            raise ValueError(f"Run differs from benchmark in {field}")
    labels = json.loads((root / "evaluator_only/answers.json").read_text())
    pools = json.loads((root / "evaluator_only/pools.json").read_text())
    statuses = json.loads((run / "status.json").read_text())
    rows = []
    for ident, label in labels.items():
        row = dict(task_id=ident, **label, status=statuses[ident]["status"])
        if row["status"] == "completed":
            target = label["sequence"]
            try:
                ranks = parse_ranking((run / ident / "response.txt").read_text(),
                                      len(target), min(5, label["pool_size"]))
            except (ValueError, OSError) as exc:
                row.update(status="invalid_answer", error=str(exc))
            else:
                row.update(ranking=ranks, off_prior=[s for s in ranks if s not in pools[label["pool_key"]]],
                           sequence_top1=ranks[0] == target, sequence_top5=target in ranks,
                           composition_top1=sorted(ranks[0]) == sorted(target),
                           composition_top5=any(sorted(s) == sorted(target) for s in ranks))
        rows.append(row)
    summary = {}
    for task in ("C", "D"):
        records = [r for r in rows if r["task"] == task]
        groups = {"all": records, "non_singleton": [r for r in records if r["pool_size"] > 1]}
        for field in ("length", "phase"):
            for v in sorted({r[field] for r in records}):
                groups[f"{field}_{v}"] = [r for r in records if r[field] == v]
        metrics = ["sequence_top1", "sequence_top5"]
        if task == "C":
            metrics += ["composition_top1", "composition_top5"]
        summary[task] = {}
        for name, group in groups.items():
            done = [r for r in group if r["status"] in ("completed", "invalid_answer")]
            summary[task][name] = dict(planned=len(group), scored=len(done),
                invalid_answers=sum(r["status"] == "invalid_answer" for r in done),
                answers_with_off_prior=sum(bool(r.get("off_prior")) for r in done),
                hits={m: sum(bool(r.get(m)) for r in done) for m in metrics})
    save(run / "scores.json", dict(summary=summary, per_question=rows))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "score"])
    parser.add_argument("--arm", choices=ARMS, default=DEFAULT_ARM)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    root = (args.benchmark or benchmark_path("cd", args.arm)).resolve()
    if args.action == "build":
        build(root, args.arm)
    else:
        run = args.run or run_path("cd", args.arm)
        if args.run and not args.benchmark:
            root = Path(json.loads((run / "selection.json").read_text())["benchmark"])
        score(root, run.resolve())


if __name__ == "__main__":
    main()
