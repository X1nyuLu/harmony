"""Render saved public agent events as an auditable, readable Markdown transcript."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def block(value, language="json"):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    fence = "`" * max(3, max((len(s) for s in text.split() if set(s) == {"`"}), default=0) + 1)
    return f"\n{fence}{language}\n{text}\n{fence}\n"


def result_value(item):
    result = item.get("result") or {}
    structured = result.get("structured_content") or result.get("structuredContent")
    if structured is not None:
        return structured
    content = result.get("content", [])
    if len(content) == 1 and content[0].get("type") == "text":
        text = content[0]["text"]
        try:
            return json.loads(text)
        except ValueError:
            return text
    return result


def render(run, output):
    run = run.resolve()
    source = run / "events.jsonl"
    events = [(n, json.loads(line)) for n, line in enumerate(source.read_text().splitlines(), 1) if line.strip()]
    completed = [(n, e["item"]) for n, e in events if e.get("type") == "item.completed"]
    counts = Counter(i.get("tool", i.get("type")) for _, i in completed)
    lines = [f"# Codex 可见执行记录：{run.name}", "",
             f"来源：[{run.parent.name}]({run})", "",
             "按原始事件顺序整理；不补写内部思考，不改写原始回答。started/completed 配对事件仅展示 completed；原始文件保留全部事件。",
             "", f"原始日志 SHA256：`{hashlib.sha256(source.read_bytes()).hexdigest()}`", "",
             "## 输入题目与执行约束", "", block((run / "prompt.txt").read_text(), "text"),
             "## 调用计数", "", "| 类型 / 工具 | 次数 |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in counts.items()]
    lines += ["", "## 完整时间线（按事件顺序；日志未逐条提供时间戳）", ""]
    for index, (number, item) in enumerate(completed, 1):
        kind = item.get("type")
        title = item.get("tool", kind)
        lines += [f"### {index:02d}. {title} · {item.get('id', '')} · 原始第 {number} 行", ""]
        if kind == "agent_message":
            lines += [item.get("text", ""), ""]
        elif kind == "mcp_tool_call":
            lines += [f"调用状态：`{item.get('status')}`", "", "参数：", block(item.get("arguments"))]
            value = result_value(item)
            if isinstance(value, dict):
                summary = {k: value[k] for k in ("job_id", "status", "points", "cosine", "reference_coverage") if k in value}
                if summary:
                    lines += ["返回摘要：", block(summary)]
                report = value.get("report", {})
                if report.get("candidates"):
                    lines += ["生成的有效候选：", "", "| Beam rank | SMILES | 分子式 |", "|---:|---|---|"]
                    lines += [f"| {c['beam_rank']} | `{c['smiles']}` | {c['formula']} |" for c in report["candidates"]]
                    lines += [""]
                if report.get("ranking"):
                    lines += ["重排结果（不是正确概率）：", "", "| 排名 | 候选 | SMILES | 分数 |", "|---:|---|---|---:|"]
                    lines += [f"| {c['rank']} | {c['id']} | `{c['smiles']}` | {c['score']:.6f} |" for c in report["ranking"]]
                    lines += [""]
            else:
                lines += ["工具返回：", block(value, "text")]
            lines += ["<details>", "<summary>展开完整返回（包括日志、路径、报告与溯源字段）</summary>", "", block(value), "</details>", ""]
            if item.get("error"):
                lines += ["传输错误：", block(item["error"])]
        else:
            lines += [block(item), ""]
    lines += ["## 保存的最终回答（原文）", "", (run / "response.txt").read_text(), "",
              "## 执行配置", "", block(json.loads((run / "run_config.json").read_text()))]
    for name in ("execution_audit.json", "stderr.log"):
        path = run / name
        if path.exists():
            lines += [f"## {name}", "", block(path.read_text(), "text")]
    lines += ["## 原始事件（全部保留，包含 started 与 turn 事件）", "",
              f"[原始 JSONL]({source})", "", "<details>", "<summary>展开全部原始事件</summary>", "",
              block(source.read_text(), "jsonl"), "</details>"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    print(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(args.run, args.output)


if __name__ == "__main__":
    main()
