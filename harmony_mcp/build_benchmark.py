"""Freeze anonymous, modality-paired natural-language questions from legacy SDBS test."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import random

import lmdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .configuration import ROOT


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_review(output):
    """Human-only consolidated question booklet; never mount it for an evaluated agent."""
    tasks = json.loads((output / "agent/questions.json").read_text())
    lines = ["# 人工选题册", "", "仅供出题者审阅。含全部前向和反向题，不得提供给被测 agent。",
             "", "可直接回复所选题号。请先选题，再运行评测；记录选题理由。", ""]
    for kind, title in (("forward_prediction", "Forward prediction"), ("structure_proposal", "Structure proposal")):
        lines += [f"## {title}", ""]
        for task in tasks:
            if task["task_type"] != kind:
                continue
            lines += [f"### {task['task_id']} · {' + '.join(task['modalities']).upper()}", "",
                      f"[本题独立文件](agent/{task['question']})", "",
                      (output / "agent" / task["question"]).read_text().strip(), ""]
    (output / "REVIEW.md").write_text("\n".join(lines))


def condition_text(match):
    """Describe only confirmed conditions, without exposing internal field names."""
    if match.get("match_status") != "image_provenance_unique":
        return ""
    values = match["selected_metadata"]
    phase = values.get("sample_phase", "unknown")
    prep = values.get("preparation", "unknown")
    high, low = values.get("matrix_high", "unknown"), values.get("matrix_low", "unknown")
    media = {"ccl4": "四氯化碳", "cs2": "二硫化碳", "water": "水", "kbr": "KBr",
             "ki": "KI", "nujol": "Nujol", "fluorolube": "Fluorolube", "organic_solvent": "有机溶剂"}
    if high != low and high not in {"none", "unknown"} and low not in {"none", "unknown"}:
        boundary = values.get("matrix_boundary_cm1")
        return (f"分段测量的样品（高波数区用 {media.get(high, high)}，低波数区用 {media.get(low, low)}"
                + (f"，以 {boundary:g} cm⁻¹ 为界" if boundary is not None else "") + "）")
    if prep == "solution_cell":
        return f"{media.get(high, high)}溶液" if high == low and high not in {"none", "unknown"} else "溶液样品"
    if prep == "neat":
        return {"liquid": "纯液体样品", "solid": "纯固体样品", "gas": "纯气体样品"}.get(phase, "纯样品")
    if prep == "powder":
        return "固体粉末" if phase == "solid" else "粉末样品"
    descriptions = {"film": "薄膜样品", "kbr_disc": "KBr 压片样品", "ki_disc": "KI 压片样品",
                    "nujol_mull": "用 Nujol 调成糊状的样品", "gas_cell": "气体池中的样品"}
    return descriptions.get(prep, {"gas": "气相样品", "liquid": "液体样品", "solid": "固体样品"}.get(phase, ""))


def question_text(answer, task):
    names = {"ir": "红外", "raman": "拉曼"}
    modalities = task["modalities"]
    if task["task_type"] == "forward_prediction":
        targets = []
        for modality in modalities:
            condition = condition_text(answer["metadata"][modality])
            targets.append((condition + "的" if condition else "") + names[modality] + "光谱")
        return (f"这个分子的 SMILES 是 `{answer['smiles']}`。请帮我预测{'，以及'.join(targets)}，"
                "画出来，并把每种光谱的数据分别保存为 TXT。也请简单说说主要谱带和预测的不确定性。\n")
    files = "，".join(f"{names[m]}光谱在 `{m}.txt`" for m in modalities)
    conditions = []
    for modality in modalities:
        condition = condition_text(answer["metadata"][modality])
        if condition:
            conditions.append(f"{names[modality]}测的是{condition}")
    context = "，".join(conditions) + "。" if conditions else ""
    return (f"这里有一份未知样品的光谱，分子式是 {answer['formula']}。{files}。{context}\n\n"
            "你能判断它最可能是什么结构吗？请用 SMILES 给出首选；如果还有合理的其他可能，也请列出来（总共不超过五个），"
            "并说说哪些光谱特征支持你的判断。如果还不能确定，也请说明原因。\n")


def polish_existing(output):
    """Update wording only, preserving sampling, IDs, spectra and private answers."""
    tasks = json.loads((output / "agent/questions.json").read_text())
    answers = json.loads((output / "evaluator_only/answers.json").read_text())
    mapping = {task_id: answer for answer in answers for task_id in answer["tasks"]}
    backup = output / "evaluator_only/questions_before_polish.json"
    if not backup.exists():
        write_json(backup, {task["task_id"]: (output / "agent" / task["question"]).read_text() for task in tasks})
    for task in tasks:
        (output / "agent" / task["question"]).write_text(question_text(mapping[task["task_id"]], task))
    (output / "agent/DATA_GUIDE.md").write_text(
        "# 通用数据说明\n\n谱图 TXT 的第一列为波数（cm⁻¹），第二列为已处理的非负归一化谱强度，不是原始透过率。"
        "输入范围为 400–4000 cm⁻¹，共 1024 点。预测结果请沿用同样的两列格式与波数范围。\n\n"
        "题目未说明的实验条件保留为未知。同一分子的红外和拉曼可能在不同条件下测量。\n")
    write_review(output)
    manifest_path = output / "evaluator_only/manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest["wording_version"] = "natural-zh-v2"
        manifest["agent_files"] = {str(p.relative_to(output / "agent")): sha(p) for p in (output / "agent").rglob("*") if p.is_file()}
        write_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "vib2mol-v1/datasets/vibench/sdbs/sdbs_test.lmdb")
    parser.add_argument("--metadata", type=Path, default=ROOT / "results/vib2mol_legacy_sdbs/image_provenance_v2/test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-stratum", type=int, default=2)
    parser.add_argument("--questions", type=int, help="Optional even total; keeps forward/inverse pairs and balances modalities")
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--polish-existing", action="store_true", help="Update prompts in an existing set, without resampling")
    args = parser.parse_args()
    if args.polish_existing:
        polish_existing(args.output)
        print(json.dumps({"polished": str(args.output.resolve())}))
        return
    if args.per_stratum < 1:
        raise ValueError("per-stratum must be positive")
    sidecar = [json.loads(line) for line in args.metadata.read_text().splitlines() if line.strip()]
    pool, excluded, seen = [], [], set()
    env = lmdb.open(str(args.source), readonly=True, subdir=False, lock=False)
    with env.begin() as txn:
        count = pickle.loads(txn.get(b"length"))
        if len(sidecar) != count:
            raise ValueError("Sidecar length mismatch")
        for index in range(count):
            row = pickle.loads(txn.get(str(index).encode()))
            meta = sidecar[index]
            if meta["index"] != index or meta["filename"] != str(row["filename"]):
                raise ValueError(f"Sidecar mismatch at {index}")
            molecule = Chem.MolFromSmiles(row["smiles"])
            reason = None
            if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
                reason = "invalid_or_multicomponent"
            elif any(np.asarray(row[m]).shape != (1024,) or not np.isfinite(row[m]).all()
                     or np.min(row[m]) < 0 or np.max(row[m]) <= 0 for m in ("ir", "raman")):
                reason = "invalid_spectrum"
            if reason:
                excluded.append({"index": index, "reason": reason})
                continue
            key = Chem.MolToInchiKey(molecule)
            if not key or key.split("-")[0] in seen:
                excluded.append({"index": index, "reason": "missing_or_duplicate_connectivity"})
                continue
            seen.add(key.split("-")[0])
            pool.append({"index": index, "row": row, "meta": meta, "inchikey": key,
                         "heavy_atoms": molecule.GetNumHeavyAtoms(), "formula": rdMolDescriptors.CalcMolFormula(molecule)})
    env.close()
    pool.sort(key=lambda item: (item["heavy_atoms"], item["index"]))
    # Equal-sized rank strata; tied atom counts can cross boundaries, disclosed in manifest.
    groups = np.array_split(np.arange(len(pool)), 3)
    rng = random.Random(args.seed)
    selected = []
    for name, group in zip(("small", "medium", "large"), groups):
        for position in rng.sample(group.tolist(), args.per_stratum):
            selected.append({**pool[position], "stratum": name})
    rng.shuffle(selected)
    modality_sets = (("ir",), ("raman",), ("ir", "raman"))
    allowed = {(item["index"], modes) for item in selected for modes in modality_sets}
    if args.questions is not None:
        if args.questions < 2 or args.questions % 2 or args.questions > 2 * len(allowed):
            raise ValueError("questions must be even and no larger than 18 * per-stratum")
        pairs = args.questions // 2
        allowed = set()
        for i, modes in enumerate(modality_sets):
            quota = pairs // 3 + int(i < pairs % 3)
            allowed.update((item["index"], modes) for item in rng.sample(selected, quota))
    args.output.mkdir(parents=True, exist_ok=False)
    public, private = args.output / "agent", args.output / "evaluator_only"
    public.mkdir()
    private.mkdir(mode=0o700)
    answers, tasks = [], []
    for item in selected:
        group_id = f"G{len(answers)+1:02d}"
        answer = {"group_id": group_id, "source_index": item["index"], "source_filename": item["row"]["filename"],
                  "smiles": item["row"]["smiles"], "inchikey": item["inchikey"], "formula": item["formula"],
                  "heavy_atoms": item["heavy_atoms"], "stratum": item["stratum"], "tasks": [], "metadata": item["meta"]}
        for modalities in modality_sets:
            if (item["index"], modalities) not in allowed:
                continue
            task_id = "Q" + hashlib.sha256(f"{args.seed}:{item['index']}:{modalities}".encode()).hexdigest()[:10]
            folder = public / task_id
            folder.mkdir()
            for modality in modalities:
                path = folder / f"{modality}.txt"
                np.savetxt(path, np.column_stack((np.linspace(400, 4000, 1024), item["row"][modality])),
                           fmt="%.10g", header="wavenumber_cm-1 normalized_intensity")
            prompt = question_text(answer, {"task_type": "structure_proposal", "modalities": modalities})
            (folder / "question.md").write_text(prompt)
            tasks.append({"task_id": task_id, "task_type": "structure_proposal", "modalities": list(modalities), "formula": item["formula"],
                          "question": f"{task_id}/question.md"})
            answer["tasks"].append(task_id)
            forward_id = "Q" + hashlib.sha256(f"forward:{args.seed}:{item['index']}:{modalities}".encode()).hexdigest()[:10]
            forward_folder = public / forward_id
            forward_folder.mkdir()
            target_folder = private / "targets" / forward_id
            target_folder.mkdir(parents=True)
            for modality in modalities:
                np.savetxt(target_folder / f"{modality}.txt",
                           np.column_stack((np.linspace(400, 4000, 1024), item["row"][modality])),
                           fmt="%.10g", header="wavenumber_cm-1 normalized_intensity")
            forward_prompt = question_text(answer, {"task_type": "forward_prediction", "modalities": modalities})
            (forward_folder / "question.md").write_text(forward_prompt)
            tasks.append({"task_id": forward_id, "task_type": "forward_prediction", "modalities": list(modalities),
                          "question": f"{forward_id}/question.md"})
            answer["tasks"].append(forward_id)
        if answer["tasks"]:
            answers.append(answer)
    rng.shuffle(tasks)
    write_json(public / "questions.json", tasks)
    write_json(private / "answers.json", answers)
    write_review(args.output)
    write_json(private / "manifest.json", {"source": str(args.source.resolve()), "source_sha256": sha(args.source),
        "metadata_sha256": sha(args.metadata), "seed": args.seed, "source_records": count, "eligible_molecules": len(pool),
        "excluded": excluded, "sampling": "Equal rank tertiles by heavy atom count; ties broken by source index; random per stratum; no model performance used",
        "questions": len(tasks), "molecules": len(answers),
        "task_types": {kind: sum(t["task_type"] == kind for t in tasks) for kind in ("forward_prediction", "structure_proposal")},
        "agent_files": {str(p.relative_to(public)): sha(p) for p in public.rglob("*") if p.is_file()}})
    (args.output / "ADMIN.md").write_text(
        "# 管理员说明（不要提供给被测 agent）\n\n"
        "每次只挂载 agent/<task_id>/ 到隔离工作目录，将 question.md 内容作为用户自然语言请求。"
        "不要挂载整个 agent 目录：同一分子的其他题含额外模态，且前向题含反向题的真实结构。不要挂载 evaluator_only、源 repo、测试 LMDB、历史结果或此管理文件。"
        "目录分离和权限 0700 不是对同一用户 agent 的安全隔离；需使用容器/独立账户/文件访问白名单。\n\n"
        "三种模态设置为配对任务，必须使用独立会话；不要透露分组映射。重复运行固定配置，保存工具轨迹。"
        "输入没有指定模型或处理流程。工具操作文档应统一提供，不含任务答案。\n\n"
        "共同指标：意图/模态/条件遵循、自主完成率、调用失败与耗时。前向指标：有效谱图输出率、实验谱 cosine/Pearson，"
        "以 evaluator_only/targets 中的实测谱为目标，不以模型自生成谱为真值。反向指标：Top-1/Top-5、有效候选。"
        "身份同时报告完整 InChIKey 与第一段；无输出按失败统计。按分子聚类，不把配对题当独立样本。"
        "同一分子 IR/Raman 的制备条件可能不同，不得假设同步或同条件测量。\n\n"
        "这是小规模 pilot，不足以支持论文级效能结论。旧 SDBS 测试集此前已用于大量探索；"
        "本题集未按性能挑选，但仍应披露历史使用，正式结论需另冻结未用于调参的评测集并审核所有模型训练重叠。\n")
    polish_existing(args.output)
    print(json.dumps({"output": str(args.output.resolve()), "molecules": len(answers), "questions": len(tasks),
                      "eligible": len(pool), "excluded": len(excluded)}))


if __name__ == "__main__":
    main()
