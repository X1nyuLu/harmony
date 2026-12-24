"""Freeze all eligible SDBS test molecules as dual-spectrum inverse questions."""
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

from .build_benchmark import ROOT, question_text, sha, write_json
from .codex_mapping_smoke import agent_model
from .guidance import INVERSE_SEARCH_GUIDANCE, SEARCH_GUIDANCE_VERSION
from .select_benchmark_molecules import audit


def task_identifier(seed, index):
    return "Q" + hashlib.sha256(f"sdbs-inverse-dual-v1:{seed}:{index}".encode()).hexdigest()[:12]


def frozen_selection(tasks, output, seed, scope):
    return {"schema": "harmony-agent-selection-v1", "seed": seed, "tasks": tasks,
            "unique_molecules": len(tasks), "model": agent_model(required=False), "reasoning_effort": "xhigh",
            "mcp": False, "web_search": False, "local_python_and_files": True,
            "timeout_seconds_per_task": 1800, "benchmark": str(output.resolve()),
            "sampling": scope, "guidance_version": SEARCH_GUIDANCE_VERSION}


def build(args):
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing benchmark: {args.output}")
    pool, excluded, _, count = audit(args.source, args.metadata, args.previous_pilot)
    assert len(pool) + len(excluded) == count
    args.output.mkdir(parents=True)
    public, private = args.output / "agent", args.output / "evaluator_only"
    public.mkdir()
    private.mkdir(mode=0o700)
    tasks, answers = [], []
    environment = lmdb.open(str(args.source), readonly=True, subdir=False, lock=False)
    with environment.begin() as transaction:
        for item in pool:
            index = item["source_index"]
            row = pickle.loads(transaction.get(str(index).encode()))
            identifier = task_identifier(args.seed, index)
            folder = public / identifier
            folder.mkdir()
            for modality in ("ir", "raman"):
                np.savetxt(folder / f"{modality}.txt",
                           np.column_stack((np.linspace(400, 4000, 1024), row[modality])),
                           fmt="%.10g", header="wavenumber_cm-1 normalized_intensity")
            task = {"task_id": identifier, "task_type": "structure_proposal",
                    "modalities": ["ir", "raman"], "formula": item["formula"],
                    "question": f"{identifier}/question.md"}
            prompt = question_text(item, task).rstrip() + (
                "\n\n两份文件均为两列数据：第一列是波数（cm⁻¹），第二列是非负归一化强度，"
                "不是原始透过率。请分别使用各自的测量条件；未说明的条件不要自行补充。\n")
            (folder / "question.md").write_text(prompt)
            tasks.append(task)
            answers.append({**item, "group_id": f"G{len(answers)+1:03d}", "tasks": [identifier],
                            "input_sha256": {m: sha(folder / f"{m}.txt") for m in ("ir", "raman")}})
    environment.close()
    random.Random(args.seed).shuffle(tasks)
    write_json(public / "questions.json", tasks)
    write_json(private / "answers.json", answers)
    write_json(private / "excluded.json", excluded)
    included = {r["source_index"]: r for r in answers}
    rejected = {r["source_index"]: r for r in excluded}
    audit_rows = []
    for index in range(count):
        row = included.get(index) or rejected[index]
        audit_rows.append({"source_index": index, "filename": row["filename"],
                           "included": index in included,
                           "task_id": row["tasks"][0] if index in included else "",
                           "reason": "eligible" if index in included else ";".join(row["reasons"])})
    with (private / "source_audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]))
        writer.writeheader(); writer.writerows(audit_rows)
    selected = [{**t, "question_path": str((public / t["question"]).resolve()),
                 "question_sha256": sha(public / t["question"]),
                 "input_sha256": {m: sha(public / t["task_id"] / f"{m}.txt") for m in t["modalities"]}}
                for t in tasks]
    write_json(args.output / "selection.json", frozen_selection(selected, args.output, args.seed,
               "Complete eligible SDBS test cohort; one IR+Raman+formula inverse task per connectivity; no performance-based selection"))
    write_json(args.output / "selection_smoke10.json", frozen_selection(selected[:10], args.output, args.seed,
               "First ten tasks of seeded full-cohort ordering; engineering smoke subset, not representative accuracy estimate"))
    metadata_counts = {mod: dict(Counter(r[f"{mod}_pattern"] for r in pool)) for mod in ("ir", "raman")}
    manifest = {"schema": "sdbs-dual-inverse-benchmark-v1", "source": str(args.source.resolve()),
                "source_sha256": sha(args.source), "metadata_sha256": sha(args.metadata),
                "seed": args.seed, "source_records": count, "molecules": len(pool), "questions": len(tasks),
                "task_types": {"structure_proposal": len(tasks), "forward_prediction": 0},
                "excluded_count": len(excluded), "exclusion_reasons": dict(Counter(r for x in excluded for r in x["reasons"])),
                "metadata_counts": metadata_counts,
                "previous_pilot_members": sum(r["previous_pilot_member"] for r in pool),
                "guidance_version": SEARCH_GUIDANCE_VERSION,
                "guidance_sha256": hashlib.sha256(INVERSE_SEARCH_GUIDANCE.encode()).hexdigest(),
                "script_sha256": sha(Path(__file__)),
                "agent_files": {str(p.relative_to(public)): sha(p) for p in sorted(public.rglob("*")) if p.is_file()},
                "limits": ["Stored structures are neutral single components; original sample purity/desalting history not certified.",
                           "Legacy SDBS test has previous exploratory use; not a new untouched test cohort.",
                           "No model outputs or accuracy used for inclusion. No agent runs launched by builder."]}
    write_json(private / "manifest.json", manifest)
    (private / "search_guidance.txt").write_text(INVERSE_SEARCH_GUIDANCE + "\n")
    lines = ["# SDBS 双谱反解题库：出题者审阅", "", "不要将本文件或整个题库挂载给被测agent。", "",
             f"完整源记录{count}条；主评测{len(tasks)}题，每题一个独立分子，均提供IR＋Raman＋化学式。",
             "没有前向题；没有指定生成、扩池或重排流程。搜索指导由工具服务提供，不写入题干。", ""]
    for task in tasks:
        lines += [f"## {task['task_id']}", "", f"[独立题目](agent/{task['question']})", "",
                  (public / task["question"]).read_text().strip(), ""]
    (args.output / "REVIEW.md").write_text("\n".join(lines))
    (args.output / "ADMIN.md").write_text(
        "# 管理员说明\n\n每次仅挂载agent/<task_id>/，使用独立会话；不要暴露evaluator_only、源数据、"
        "其他任务、历史结果或模型评测结果。目录和0700权限不等于对同账户agent的访问隔离，"
        "需要容器/独立账户/访问白名单。\n\n主评测只包含中性单组分双谱有效分子；"
        "完整源记录的排除审计见evaluator_only/source_audit.csv。"
        "真实结构只在evaluator_only/answers.json，题目目录只包含question.md、ir.txt、raman.txt。\n\n"
        "selection.json为全量运行清单；selection_smoke10.json仅用于工程验收。"
        "两组必须使用相同清单、谱图与metadata；固定流程也应拿到相同条件。"
        "主指标为Top-1、Top-5、有效输出率和成本；完整InChIKey与第一段分别报告，失败计入分母。"
        "没有输出不能删除。每个分子仅一题。\n\n"
        "搜索guidance版本和原文已冻结在evaluator_only；当前服务须使用相同版本。"
        "预算是agent指导而非服务端硬限额，执行后审核实际次数。"
        "固定流程旧SG(7,3)与当前MCP SG(19,4)需统一后才可正式对比。"
        "纯Codex可用本地代码、MCP-only不可用shell的权限差异必须披露。\n\n"
        "该旧测试集已有探索历史；本次全量构建不构成全新未见评测集。不得根据本轮成绩再次删选题目。\n")
    print(json.dumps({"output": str(args.output.resolve()), "questions": len(tasks),
                      "excluded": len(excluded), "metadata_counts": metadata_counts}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "vib2mol-v1/datasets/vibench/sdbs/sdbs_test.lmdb")
    parser.add_argument("--metadata", type=Path, default=ROOT / "results/vib2mol_legacy_sdbs/image_provenance_v2/test.jsonl")
    parser.add_argument("--previous-pilot", type=Path, default=ROOT / "results/harmony_agent_sdbs_benchmark100_v1/evaluator_only/answers.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/harmony_agent_sdbs_inverse264_v1")
    parser.add_argument("--seed", type=int, default=624)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
