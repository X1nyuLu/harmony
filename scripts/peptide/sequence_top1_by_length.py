"""Stratify exact N-to-C peptide sequencing by length on the Fig. 6 cohort."""
import csv
import json
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "publication/generated/peptide_sequencing_abcd"


def read(run, file="scores.json", key="per_question"):
    return json.loads((RESULTS / run / file).read_text())[key]


def observations(expected_cohort=None):
    controls = {}
    for part in ("a", "b", "cd"):
        for row in read(f"codex_peptide_cv5_{part}_with_reference_astra_xhigh_v2"):
            controls[row["task_id"]] = row
    fixed = {r["experimental_id"]: r for r in read("codex_peptide_autonomous_harmony_d_v1")}
    review = {r["experimental_id"]: r for r in read(
        "codex_peptide_paired_review_d_v2", "paired_scores.json", "pairs")}
    if expected_cohort is None:
        with (ROOT / "publication/generated/fig06_peptide_raman_preview_measurements.csv").open() as f:
            cohort = {(r["sequence"], r["phase"], int(r["fold"])) for r in csv.DictReader(f)}
    else:
        cohort = set(expected_cohort.values())
    rows = []
    for agent in read("codex_peptide_autonomous_vib2mol_abcd_v1"):
        ctrl = controls.pop(agent["source_task_id"])
        task, seq, ident = agent["task"], agent["sequence"], agent["experimental_id"]
        if expected_cohort is not None and expected_cohort.get(ident) != (seq, agent["phase"], agent["fold"]):
            raise ValueError(f"Sequencing and forward cohorts differ for {ident}")
        if (ctrl.get("task", "B") != task or agent["arm"] != "with_reference" or
                any(agent[k] != ctrl[k] for k in ("sequence", "fold", "phase", "experimental_id", "arm"))):
            raise ValueError(f"Question mismatch for {ident}")
        if any(r["status"] not in {"completed", "invalid_answer"} for r in (ctrl, agent)):
            raise ValueError(f"Incomplete answer for {ident}")
        hits = {"Vib2Mol": agent["baseline_rank"] == 1,
                "Codex": ctrl.get("ranking", [])[:1] == [seq],
                "Vib2Mol + Codex": agent.get("ranking", [])[:1] == [seq]}
        pool = {"A": None, "B": 20**len(seq)}.get(task, ctrl.get("pool_size"))
        if task == "D":
            fixed_row, paired = fixed.pop(ident), review.pop(ident)
            if (seq != fixed_row["target"] or seq != paired["target"] or
                    ctrl.get("ranking", []) != fixed_row["codex_ranking"] or pool != paired["pool_size"] or
                    paired["fixed_top1"] != fixed_row["fixed_top1"]):
                raise ValueError(f"Inconsistent composition controls for {ident}")
            hits.update({"HARMONY": fixed_row["fixed_rank"] == 1,
                         "Codex + HARMONY": fixed_row["agent_ranking"][:1] == [seq],
                         "Codex + HARMONY review": paired["harmony"]["ranking"][:1] == [seq]})
        for name, hit in hits.items():
            invalid = ((name == "Codex" and ctrl["status"] == "invalid_answer") or
                       (name == "Vib2Mol + Codex" and agent["status"] == "invalid_answer"))
            # Only the fixed HARMONY permutation ranking is complete for all D queries.
            outranked = None
            if name == "HARMONY" and pool > 1:
                rank = fixed_row["fixed_rank"]
                if not 1 <= rank <= pool:
                    raise ValueError(f"Invalid permutation rank for {ident}")
                outranked = (pool - rank) / (pool - 1)
            rows.append(dict(task=task, method=name, sequence=seq, phase=agent["phase"], invalid=int(invalid),
                             fold=agent["fold"], length=len(seq), pool=pool, correct=int(hit),
                             fraction_outranked=outranked))
    if controls or fixed or review or len(cohort) != 97:
        raise ValueError("Incomplete source data")
    for key in {(r["task"], r["method"]) for r in rows}:
        ids = [(r["sequence"], r["phase"], r["fold"]) for r in rows if (r["task"], r["method"]) == key]
        if len(ids) != len(cohort) or set(ids) != cohort:
            raise ValueError(f"Cohort mismatch for {key}")
    return rows


def main():
    rows = observations()
    summary = []
    for task, method, length in sorted({(r["task"], r["method"], r["length"]) for r in rows}):
        sample = [r for r in rows if (r["task"], r["method"], r["length"]) == (task, method, length)]
        pools = [r["pool"] for r in sample if r["pool"] is not None]
        fractions = [r["fraction_outranked"] for r in sample if r["fraction_outranked"] is not None]
        summary.append(dict(task=task, method=method, length=length, records=len(sample),
                            correct=sum(r["correct"] for r in sample), invalid=sum(r["invalid"] for r in sample),
                            top1_percent=100 * mean(r["correct"] for r in sample),
                            median_pool=median(pools) if pools else None,
                            outranked_n=len(fractions) if fractions else None,
                            outranked_percent=100 * mean(fractions) if fractions else None,
                            random_percent=100 * mean(1 / n for n in pools) if pools else None))
    with (OUTPUT / "top1.csv").open() as f:
        for row in csv.DictReader(f):
            subset = [s for s in summary if (s["task"], s["method"]) == (row["task"], row["method"])]
            if sum(s["correct"] for s in subset) != int(row["correct"]):
                raise ValueError(f"Mismatch with published aggregate for {row}")
    for name, table in (("top1_by_length", summary), ("top1_by_record", rows)):
        with (OUTPUT / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print((OUTPUT / "top1_by_length.csv").read_text())


if __name__ == "__main__":
    main()
