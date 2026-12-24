"""Prepare and evaluate autonomous Codex + Vib2Mol sequencing on five held-out folds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from harmony_mcp.codex_mapping_smoke import checked_csv
from scripts.peptide.blind_peptide_codex import (
    ROOT, benchmark_path, frozen_selection, parse_ranking, reference_instruction, save, sha,
)
from scripts.peptide.codex_vib2mol_rerank import source_records

BENCH = ROOT / "results/peptide_autonomous_vib2mol_abcd_v1"
RUN = ROOT / "results/codex_peptide_autonomous_vib2mol_abcd_v1"


def read(path):
    return json.loads(path.read_text())


def build():
    if BENCH.exists():
        raise FileExistsError(BENCH)
    baseline, _ = source_records()
    tasks, labels = [], {}
    with TemporaryDirectory(dir=BENCH.parent) as tmp:
        stage = Path(tmp) / "bench"
        for source in ("a", "b", "cd"):
            base = benchmark_path(source, "with_reference")
            answers = read(base / "evaluator_only/answers.json")
            for item in read(base / "selection.json")["tasks"]:
                label = answers[item["task_id"]]
                task = label.get("task", source.upper())
                fold, row, _ = baseline.pop((task, label["experimental_id"]))
                if (fold, row["sequence"], row["phase"]) != (label["fold"], label["sequence"], label["phase"]):
                    raise ValueError("Unmatched fold, sequence or phase")
                path = Path(item["question_path"])
                prompt = path.read_text()
                ref = reference_instruction()
                if sha(path) != item["question_sha256"] or prompt.count(ref) != 1:
                    raise ValueError("Original prompt changed")
                # The observation, prior and reference descriptions precede the baseline instructions.
                observation = prompt.split(ref)[0] + ref
                question = (observation + "\n\nWhich N-to-C sequence best explains this sample? "
                    "Give your five best distinct hypotheses consistent with the supplied information "
                    "(all possibilities if fewer than five). Use uppercase one-letter amino-acid codes, "
                    "one character per residue. Decide for yourself how to investigate. Give your best "
                    "ranking even when uncertain, and briefly explain the evidence and ambiguity. "
                    'Return JSON with "ranking" and "evidence".\n')
                ident = "Q" + hashlib.sha256(f"peptide-agent-v1/{item['task_id']}".encode()).hexdigest()[:12]
                folder = stage / "agent" / ident
                folder.mkdir(parents=True)
                public = folder / "question.md"
                public.write_text(question)
                for name, digest in item["csv_sha256"].items():
                    (folder / name).write_bytes(checked_csv(path, name, digest))
                tasks.append(dict(task_id=ident, fold=fold, question_path=str(BENCH / public.relative_to(stage)),
                                  question_sha256=sha(public), csv_sha256=item["csv_sha256"]))
                labels[ident] = {**label, "task":task, "baseline_rank":row["rank"], "source_task_id":item["task_id"]}
        if baseline or Counter(r["task"] for r in labels.values()) != {t:97 for t in "ABCD"}:
            raise ValueError("Incomplete five-fold paired cohort")
        random.Random(624).shuffle(tasks)
        frozen = frozen_selection(tasks, BENCH, 624, "Autonomous Vib2Mol peptide sequencing, A/B/C/D")
        frozen.update(peptide_agent=True, guidance_version="peptide-autonomous-v1",
                      unique_molecules=len({r["sequence"] for r in labels.values()}))
        save(stage / "selection.json", frozen)
        save(stage / "evaluator_only/answers.json", labels)
        stage.rename(BENCH)
    print(f"Prepared {len(tasks)} questions: {BENCH}")


def score(run):
    frozen, replay = read(BENCH / "selection.json"), read(run / "selection.json")
    if (any(replay[k] != frozen[k] for k in ("tasks","model","reasoning_effort","web_search","peptide_agent"))
            or not replay["mcp_only"]):
        raise ValueError("Different test protocol")
    statuses = read(run / "status.json")
    rows = []
    labels = read(BENCH / "evaluator_only/answers.json")
    for ident, label in labels.items():
        row = dict(**label, task_id=ident, status=statuses[ident]["status"])
        if row["status"] == "completed":
            size = min(5, label.get("pool_size",5))
            try:
                row["ranking"] = parse_ranking((run/ident/"response.txt").read_text(),
                                               None if label["task"]=="A" else label["length"], size)
            except (ValueError, OSError) as exc:
                row.update(status="invalid_answer", error=str(exc))
            row["tools"] = statuses[ident].get("execution_audit", {}).get("tool_names", [])
        rows.append(row)
    summary = {}
    for task in "ABCD":
        group = [r for r in rows if r["task"] == task]
        done = [r for r in group if r["status"] in ("completed","invalid_answer")]
        metrics = dict(planned=len(group), scored=len(done), invalid=sum(r["status"]=="invalid_answer" for r in done),
                       tool_calls=dict(Counter(name for r in done for name in r["tools"] if name)))
        for k in (1,5):
            before = [r["baseline_rank"] is not None and r["baseline_rank"]<=k for r in done]
            after = [r["sequence"] in r.get("ranking",[])[:k] for r in done]
            metrics[f"top{k}"] = dict(vib2mol_hits=sum(before), agent_hits=sum(after),
                                      gained=sum(a and not b for b,a in zip(before, after)),
                                      lost=sum(b and not a for b,a in zip(before, after)))
        metrics["agent_top1_outside_vib2mol_top10"] = sum(
            r.get("ranking",[])[:1]==[r["sequence"]] and (r["baseline_rank"] is None or r["baseline_rank"]>10)
            for r in done)
        summary[task] = metrics
    save(run / "scores.json", dict(summary=summary, per_question=rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build","score"])
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    if args.action == "build":
        build()
    else:
        score(args.run)
