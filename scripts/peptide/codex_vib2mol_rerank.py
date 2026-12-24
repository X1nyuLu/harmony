"""Freeze and score Codex reranking of held-out Vib2Mol peptide candidates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from rdkit import Chem

from harmony_mcp.codex_mapping_smoke import checked_csv
from scripts.peptide.blind_peptide_codex import (
    ROOT, benchmark_path, frozen_selection, reference_instruction, save, sha,
)

RESULTS = ROOT / "results"
BENCH = RESULTS / "peptide_vib2mol_codex_rerank_abcd_v1"
RUN = RESULTS / "codex_peptide_vib2mol_rerank_abcd_astra_xhigh_v1"
GEN = RESULTS / "peptide_vib2mol_generation_a_cv5_v1"
RET = RESULTS / "peptide_vib2mol_retrieval_bcd_cv5_v1/lengths_2_3_4"


def read(path):
    return json.loads(path.read_text())


def source_records():
    records, files = {}, {}
    for folder in (GEN, RET):
        for fold in range(5):
            path = folder / f"fold{fold}.json"
            files[str(path.relative_to(ROOT))] = sha(path)
            data = read(path)
            for row in data["results"]:
                key = (row.get("task", "A"), row["experimental_id"])
                if key in records:
                    raise ValueError(f"Duplicate Vib2Mol record: {key}")
                records[key] = (fold, row, data["checkpoint"])
    return records, files


def achiral_key(mol):
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToInchiKey(mol)


def candidates(task, row):
    if task == "A":
        items = row["candidates"]
        target = achiral_key(Chem.MolFromSequence(row["sequence"]))
        hits = [i for i, s in enumerate(items, 1)
                if s != "*" and achiral_key(Chem.MolFromSmiles(s)) == target]
        description = "Canonical SMILES in beam order. An asterisk denotes an invalid decoder output."
        display = items
    else:
        items = [c["sequence"] for c in row["top10"]]
        hits = [i for i, seq in enumerate(items, 1) if seq == row["sequence"]]
        description = "N-to-C sequences in retrieval order, with their Raman–structure embedding cosine."
        display = [f"{c['sequence']}  ({c['score']:.6f})" for c in row["top10"]]
        if len(items) != min(10, row["pool_size"]):
            raise ValueError("Incomplete retrieval shortlist")
    if not 1 <= len(items) <= 10 or len(set(items)) != len(items):
        raise ValueError("Invalid Vib2Mol shortlist")
    rank = row["rank"]
    expected = rank if rank is not None and rank <= len(items) else None
    if next(iter(hits), None) != expected:
        raise ValueError(f"Shortlist disagrees with native rank for {task}/{row['experimental_id']}")
    return description, display, hits


def write_questions(root, stage):
    records, files = source_records()
    labels, tasks = {}, []
    cohorts = {}
    for source in ("a", "b", "cd"):
        base = benchmark_path(source, "with_reference")
        answers = read(base / "evaluator_only/answers.json")
        for item in read(base / "selection.json")["tasks"]:
            label = answers[item["task_id"]]
            task = label.get("task", source.upper())
            record_id = label["experimental_id"]
            fold, row, checkpoint = records.pop((task, record_id))
            if (label["fold"], label["phase"], label["sequence"]) != (fold, row["phase"], row["sequence"]):
                raise ValueError(f"Fold or target mismatch: {task}/{record_id}")
            if "pool_size" in label and label["pool_size"] != row["pool_size"]:
                raise ValueError("Prior and retrieval pool sizes differ")
            path = Path(item["question_path"])
            if sha(path) != item["question_sha256"]:
                raise ValueError(f"Frozen prompt changed: {path}")
            prompt = path.read_text()
            ref = reference_instruction()
            if prompt.count(ref) != 1:
                raise ValueError("Expected one reference instruction in the source prompt")
            # Keep the original observation, task-specific prior and references.
            # Replace the free-generation request with a closed-list ranking.
            observation = prompt.split(ref)[0] + ref
            description, choices, hits = candidates(task, row)
            ids = [f"V{i:02d}" for i in range(1, len(choices) + 1)]
            listing = "\n".join(f"{key}  {value}" for key, value in zip(ids, choices, strict=True))
            question_text = (
                f"{observation}\n\nVib2Mol proposed the following candidates. {description}\n{listing}\n\n"
                "Use the measured Raman spectrum, references and measurement conditions to rank this list. "
                "When the spectrum does not distinguish candidates, preserve their relative Vib2Mol order. "
                "Give your best ranking even if confidence is low. Use only your knowledge and the supplied "
                "files. You may analyze them with local Python. Do not use external data, web search, MCP "
                "or spectroscopy models. Return a JSON object with ranking (all listed IDs exactly once, "
                "best first) and evidence (a brief explanation).\n"
            )
            ident = "Q" + hashlib.sha256(f"vib2mol-rerank-v1/{item['task_id']}".encode()).hexdigest()[:12]
            folder = stage / "agent" / ident
            folder.mkdir(parents=True)
            question = folder / "question.md"
            question.write_text(question_text)
            for name, digest in item["csv_sha256"].items():
                (folder / name).write_bytes(checked_csv(path, name, digest))
            tasks.append(dict(task_id=ident, question_path=str(root / question.relative_to(stage)),
                              question_sha256=sha(question), csv_sha256=item["csv_sha256"]))
            labels[ident] = dict(task=task, fold=fold, experimental_id=record_id, sequence=row["sequence"],
                                 phase=row["phase"], source_task_id=item["task_id"], checkpoint=checkpoint,
                                 ids=ids, correct_ids=[ids[i-1] for i in hits])
            cohorts.setdefault(task, set()).add(record_id)
    if records or set(cohorts) != set("ABCD") or any(c != cohorts["A"] for c in cohorts.values()):
        raise ValueError("Unmatched test spectra across tasks")
    random.Random(624).shuffle(tasks)
    selection = frozen_selection(tasks, root, 624, "OOF Vib2Mol shortlists; Codex reranks with amino-acid references")
    selection["unique_molecules"] = len({label["sequence"] for label in labels.values()})
    save(stage / "selection.json", selection)
    save(stage / "evaluator_only/answers.json", labels)
    save(stage / "evaluator_only/source_sha256.json", files)
    print(json.dumps(dict(Counter(label["task"] for label in labels.values()))))


def parse_response(text, ids):
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    reply = json.loads(fence[1] if fence else text)
    ranking = reply.get("ranking") if isinstance(reply, dict) else None
    if not isinstance(ranking, list) or not all(isinstance(x, str) for x in ranking) or sorted(ranking) != sorted(ids):
        raise ValueError("Expected a permutation of every supplied candidate ID")
    return ranking


def tally(rows):
    done = [r for r in rows if r["status"] in ("completed", "invalid_answer")]
    stats = dict(planned=len(rows), scored=len(done), invalid_answers=sum(r["status"] == "invalid_answer" for r in done),
                 pool_hits=sum(bool(r["correct_ids"]) for r in done))
    for k in (1, 5):
        baseline = [bool(set(r["ids"][:k]).intersection(r["correct_ids"])) for r in done]
        agent = [bool(set(r.get("ranking", [])[:k]).intersection(r["correct_ids"])) for r in done]
        stats[f"top{k}"] = dict(vib2mol_hits=sum(baseline), codex_reranked_hits=sum(agent),
                                gained=sum(y and not x for x, y in zip(baseline, agent)),
                                lost=sum(x and not y for x, y in zip(baseline, agent)))
    return stats


def score(root, run):
    frozen, replay = read(root / "selection.json"), read(run / "selection.json")
    for field in ("tasks", "model", "reasoning_effort", "web_search", "mcp"):
        if frozen[field] != replay[field]:
            raise ValueError(f"Run differs from benchmark: {field}")
    statuses = read(run / "status.json")
    labels = read(root / "evaluator_only/answers.json")
    if set(statuses) != set(labels):
        raise ValueError("Run status and labels differ")
    rows = []
    for ident, label in labels.items():
        row = dict(task_id=ident, **label, status=statuses[ident]["status"])
        if row["status"] == "completed":
            try:
                row["ranking"] = parse_response((run / ident / "response.txt").read_text(), label["ids"])
            except (ValueError, OSError) as exc:
                row.update(status="invalid_answer", error=str(exc))
        rows.append(row)
    summary = {t: tally([r for r in rows if r["task"] == t]) for t in "ABCD"}
    save(run / "scores.json", dict(summary=summary, per_question=rows))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "score"])
    parser.add_argument("--benchmark", type=Path, default=BENCH)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    root = args.benchmark.resolve()
    if args.action == "score":
        score(root, args.run)
        return
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "benchmark"
        write_questions(root, stage)
        stage.rename(root)


if __name__ == "__main__":
    main()
