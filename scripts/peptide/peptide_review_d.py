"""Freeze paired Codex reviews of the same independent Task D answers and score paired changes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from harmony_mcp.codex_mapping_smoke import checked_csv
from scripts.peptide.agent_models import ROOT
from scripts.peptide.blind_peptide_codex import parse_ranking, run_path, save
from scripts.peptide.harmony_agent_d import BENCH as FORWARD, SOURCE, digest, read

BENCH = ROOT / "results/peptide_paired_review_d_v2"
RUN = ROOT / "results/codex_peptide_paired_review_d_v2"
ARMS = ("control", "harmony")
REVIEW = """Review the preliminary independent interpretation below. It may be right or wrong.
Decide which orderings are difficult to distinguish. Use the available tools at your discretion.
Identify an observed band that helps distinguish competing orderings if you find one.
If the spectral evidence is too similar or ambiguous to resolve order, say so; still give
your best ranking. You may retain the preliminary ranking or revise it.

Preliminary interpretation:
{initial}

Give up to five distinct sequences consistent with the supplied residue counts (all if fewer
than five), ordered N-to-C in uppercase one-letter codes. Return JSON with "ranking",
"order_evidence" ("distinguishing", "unresolved", or "determined_by_prior"), and "evidence"
(a brief explanation, including the relevant Raman shift in cm^-1 if applicable).
"""


def response_json(text):
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.S | re.I)
    return json.loads(fence[1] if fence else text)


def protocol(selection):
    groups = defaultdict(dict)
    for item in selection["tasks"]:
        arm = item["arm"]
        if arm not in ARMS or arm in groups[item["pair_id"]]:
            raise ValueError("Unexpected or duplicate review arm")
        if arm == "harmony":
            if digest(Path(item["prediction_bank"])) != item["prediction_sha256"]:
                raise ValueError("Changed peptide predictions")
        elif "prediction_bank" in item or "prediction_sha256" in item:
            raise ValueError("Control received predictions")
        groups[item["pair_id"]][arm] = item
    for group in groups.values():
        if set(group) != set(ARMS) or any(group["control"][k] != group["harmony"][k]
                for k in ("fold", "question_sha256", "csv_sha256", "initial_sha256")):
            raise ValueError("Unpaired review inputs")
    return {name: digest(Path(__file__).with_name(name + ".py"))
            for name in ("peptide_review_server", "agent_server", "harmony_agent_server")}


def prepare():
    source = read(FORWARD / "selection.json")
    labels = read(SOURCE / "evaluator_only/answers.json")
    baseline = run_path("cd", "with_reference")
    config = read(baseline / "selection.json")
    if config["mcp"] or any(config[k] != source[k] for k in ("model", "reasoning_effort", "web_search")):
        raise ValueError("Incompatible independent first pass")
    scores = {r["task_id"]: r for r in read(baseline / "scores.json")["per_question"]}
    items = []
    key = {}
    rng = random.Random(624)
    with TemporaryDirectory(dir=BENCH.parent) as tmp:
        stage = Path(tmp) / "benchmark"
        for item in source["tasks"]:
            pair = item["task_id"]
            label = labels[pair]
            initial_id = label["source_task_id"]
            first = scores[initial_id]
            if (label["task"] != "D" or first["status"] != "completed" or first["fold"] != item["fold"]
                    or any(first[k] != label[k] for k in ("task", "sequence", "phase", "experimental_id", "arm"))):
                raise ValueError(f"Unpaired independent answer: {pair}")
            response = baseline / initial_id / "response.txt"
            initial = response_json(response.read_text())
            if initial["ranking"] != first["ranking"] or not isinstance(initial["evidence"], str):
                raise ValueError(f"Independent answer changed: {pair}")
            original = Path(item["question_path"])
            if digest(original) != item["question_sha256"]:
                raise ValueError(f"Changed question: {pair}")
            observation, separator, _ = original.read_text().partition("\n\nWhich N-to-C sequence")
            if not separator:
                raise ValueError(f"Unrecognized original prompt: {pair}")
            folder = stage / "agent" / pair
            folder.mkdir(parents=True)
            snippet = json.dumps({k: initial[k] for k in ("ranking", "evidence")}, ensure_ascii=False)
            question = folder / "question.md"
            question.write_text(observation + "\n\n" + REVIEW.format(initial=snippet))
            for name, sha in item["csv_sha256"].items():
                (folder / name).write_bytes(checked_csv(original, name, sha))
            arms = list(ARMS)
            rng.shuffle(arms)
            for arm in arms:
                task = dict(task_id=f"{pair}-{arm}", pair_id=pair, arm=arm, fold=item["fold"],
                            question_path=str(BENCH / question.relative_to(stage)),
                            question_sha256=digest(question), csv_sha256=item["csv_sha256"],
                            initial_sha256=digest(response))
                if arm == "harmony":
                    task.update(prediction_bank=item["prediction_bank"], prediction_sha256=item["prediction_sha256"])
                items.append(task)
            key[pair] = dict(target=label["sequence"], pool_size=label["pool_size"],
                             initial=initial["ranking"], experimental_id=label["experimental_id"])
        if len(key) != 97 or len(items) != 194:
            raise ValueError("Expected 97 paired reviews")
        selection = dict(source, tasks=items, benchmark=str(BENCH), sampling="Paired independent-answer reviews, task D",
                         peptide_backend="paired_review", guidance_version="peptide-paired-review-d-v2")
        protocol(selection)
        save(stage / "selection.json", selection)
        save(stage / "evaluator_only/answers.json", key)
        if BENCH.exists():
            for path in stage.rglob("*"):
                if path.is_file() and digest(path) != digest(BENCH / path.relative_to(stage)):
                    raise ValueError("Existing review benchmark differs from the current inputs")
        else:
            stage.rename(BENCH)
    print(f"Ready: {len(key)} matched pairs, {len(items)} sessions: {BENCH / 'selection.json'}")


def transition(before, after):
    return dict(hits=sum(after), gained=sum(a and not b for b, a in zip(before, after, strict=True)),
                lost=sum(b and not a for b, a in zip(before, after, strict=True)))


def score(run):
    frozen = read(BENCH / "selection.json")
    selection = read(run / "selection.json")
    for k in ("tasks", "model", "reasoning_effort", "peptide_backend", "web_search", "guidance_version"):
        if selection[k] != frozen[k]:
            raise ValueError(f"Run differs from frozen review protocol: {k}")
    if not selection["mcp_only"] or selection["backend_protocol"] != protocol(selection):
        raise ValueError("Review tools differ from the frozen run")
    statuses = read(run / "status.json")
    labels = read(BENCH / "evaluator_only/answers.json")
    results = defaultdict(dict)
    fixed = {}
    for n in (2, 3, 4):
        fixed.update(read(FORWARD / f"length{n}/manifest.json"))
    for item in selection["tasks"]:
        ident, pair, arm = item["task_id"], item["pair_id"], item["arm"]
        status = statuses[ident]
        if status["status"] != "completed":
            continue
        label = labels[pair]
        try:
            text = (run / ident / "response.txt").read_text()
            ranking = parse_ranking(text, len(label["target"]), min(5, label["pool_size"]))
            answer = response_json(text)
            decision = answer.get("order_evidence")
            evidence = answer.get("evidence")
            error = None
        except (OSError, ValueError) as exc:
            ranking, decision, evidence, error = [], None, None, str(exc)
        results[pair][arm] = dict(ranking=ranking, order_evidence=decision, evidence=evidence, error=error,
                                  tools=status.get("execution_audit", {}).get("tool_names", []))
    pairs = [dict(pair_id=p, **labels[p], fixed_top1=fixed[p]["fixed_top1"], **answers)
             for p, answers in results.items() if set(answers) == set(ARMS)]
    summary = dict(planned_pairs=len(labels), completed_pairs=len(pairs),
                   session_status=dict(Counter(v["status"] for v in statuses.values())))
    for k in (1, 5):
        initial = [p["target"] in p["initial"][:k] for p in pairs]
        hits = {arm: [p["target"] in p[arm]["ranking"][:k] for p in pairs] for arm in ARMS}
        summary[f"top{k}"] = dict(initial_hits=sum(initial),
                                  control_vs_initial=transition(initial, hits["control"]),
                                  harmony_vs_initial=transition(initial, hits["harmony"]),
                                  harmony_vs_control=transition(hits["control"], hits["harmony"]))
    for arm in ARMS:
        summary[arm] = dict(invalid=sum(p[arm]["error"] is not None for p in pairs),
                            revised_first=sum(bool(p[arm]["ranking"]) and
                                              p[arm]["ranking"][0] != p["initial"][0] for p in pairs),
                            unresolved=sum(p[arm]["order_evidence"] == "unresolved" for p in pairs),
                            agreed_fixed=sum(p[arm]["ranking"][:1] == [p["fixed_top1"]] for p in pairs))
    summary["harmony"]["attempted_local_comparison"] = sum(
        "compare_predictions" in p["harmony"]["tools"] for p in pairs)
    summary["harmony"]["requested_global_cosine"] = sum(
        "prediction_cosines" in p["harmony"]["tools"] for p in pairs)
    save(run / "paired_scores.json", dict(summary=summary, pairs=pairs))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        score(args.run)
