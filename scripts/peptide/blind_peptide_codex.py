"""Build and score paired Codex-only Raman sequencing questions from five peptide test folds."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re

import numpy as np

from harmony_mcp.build_inverse_benchmark import frozen_selection
from harmony_mcp.codex_mapping_smoke import agent_model
from scripts.peptide.export_vib2mol import ROOT, read_records

BENCH = ROOT / "results/dipeptide_blind_liquid13_en_v1"
RUN = ROOT / "results/codex_dipeptide_liquid13_paired_astra_xhigh_v1"
DEFAULT_ARM = "with_reference"


def benchmark_path(task, arm):
    return ROOT / f"results/peptide_blind_cv5_{task}_{arm}_en_v2"


def run_path(task, arm):
    return ROOT / f"results/codex_peptide_cv5_{task}_{arm}_astra_xhigh_v2"

CV = "peptide-raman-powder-solution-cv5-v1"
AA = "ACDEFGHIKLMNPQRSTVWY"
GRID = np.linspace(400, 4000, 1024, dtype=np.float32)
ARMS = ("no_reference", "with_reference")
INTRO = ("I measured the Raman spectrum of a dipeptide in aqueous solution using 785 nm excitation. "
         "The file raman.csv contains the Raman shift in cm⁻¹ and normalized intensity. The sample "
         "is a linear, unmodified dipeptide with free termini, drawn from the 20 standard amino acids.")
REF = ("The file amino_acid_references.csv contains experimental powder Raman spectra of 19 free "
       "amino acids, labeled by their one-letter codes. Each spectrum was normalized separately. "
       "Blank cells indicate unmeasured regions. Histidine has no reference spectrum but is still a possible residue.")
QUESTION = ("What sequence best explains the dipeptide spectrum? Rank five distinct candidates from most to "
            "least plausible. Use two-letter sequences in N-to-C order. Briefly identify the observed bands "
            "that favor your top candidate over its closest alternative, and whether they distinguish it "
            "from its reverse. If the composition is better supported than the order, say so and still rank "
            "the candidates. You may plot or numerically analyze the supplied files. Use only these files "
            "and your own knowledge, without web searches, external reference libraries, spectroscopy "
            "models, MCP tools, or other project files.\n\n"
            'Return one JSON object with "ranking" (an array of exactly five sequences) and "evidence" '
            '(your brief explanation).')


def reference_instruction():
    return REF + " Compare relevant reference bands with the measured peptide spectrum when ranking your candidates."


def spectrum(row):
    mask = np.asarray(row["mask"], bool).reshape(-1)
    y = np.asarray(row["exp_raman"]).reshape(-1)
    if mask.shape != GRID.shape or y.shape != GRID.shape or not np.isfinite(y[mask]).all() or y[mask].max() <= 0:
        raise ValueError("Invalid measured Raman spectrum")
    return mask, y


def reference_csv(fold):
    refs = {}
    for row in read_records(fold / "train.lmdb"):
        aa = row["sequence"]
        if len(aa) == 1 and row["sample_phase"] == "solid":
            if aa in refs:
                raise ValueError(f"Duplicate reference for {aa}")
            mask, y = spectrum(row)
            y = y.astype(float)
            refs[aa] = np.where(mask, y/y[mask].max(), np.nan)
    letters = sorted(refs)
    if "".join(letters) != AA.replace("H", ""):
        raise ValueError("Unexpected reference coverage")
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["raman_shift_cm-1", *letters])
    for i, x in enumerate(GRID):
        writer.writerow([f"{x:.4f}", *[f"{refs[a][i]:.8f}" if np.isfinite(refs[a][i]) else "" for a in letters]])
    return text.getvalue()


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def measurement_text(row):
    phase, prep = row["sample_phase"], row["preparation"]
    high, low = row["matrix_high"], row["matrix_low"]
    inferred = row["metadata_inferred"]
    if phase == "solid" and prep == "powder":
        if inferred["sample_phase"] and inferred["preparation"]:
            sample = "The sample was classified as a solid powder from the available records."
        else:
            sample = "The sample was measured as a solid powder."
        if high == low == "none":
            medium = "No matrix was used."
        elif high == low == "unknown":
            medium = "The matrix was not recorded."
        else:
            raise ValueError(f"Unexpected powder matrix: {high}, {low}")
    elif phase == "liquid" and prep == "unknown" and high == low == "water":
        sample = "The sample was measured in aqueous solution."
        medium = "Water was the medium across the measured range."
    else:
        raise ValueError(f"Unexpected measurement conditions: {phase}, {prep}, {high}, {low}")
    laser = float(row["laser_wavelength_nm"])
    parts = [sample, medium]
    if np.isfinite(laser) and laser > 0:
        parts.append(f"The Raman excitation wavelength was {laser:g} nm.")
    a = row.get("acquisition")
    if a and phase == "liquid":
        state = "without drying" if not a["dried"] else "after drying"
        parts.append(
            f'{a["sample_mass_mg"]:g} mg of peptide in {a["solvent_volume_ul"]:g} µL of '
            f'{a["solvent"]} was measured on {a["substrate"]} {state}. '
            f'The {a["instrument"]} used a {a["objective_magnification"]}× objective, '
            f'{a["power_mw"]:g} mW laser power and a {a["spot_diameter_um"]:g} µm spot. '
            f'Each acquisition used {a["accumulations"]} accumulation with a '
            f'{a["integration_seconds"]} s integration time.'
        )
    return " ".join(parts)


def test_prompt(row):
    names = {2: "dipeptide", 3: "tripeptide", 4: "tetrapeptide"}
    n = len(row["sequence"])
    intro = (f"I measured the Raman spectrum of a {names[n]}. {measurement_text(row)} "
             "The file raman.csv gives the Raman shift in cm⁻¹ and normalized intensity. "
             "The peptide is linear and unmodified, with free termini and standard amino acids.")
    question = QUESTION.replace("dipeptide", names[n]).replace("two-letter", f"{n}-letter")
    return intro, question


def unknown_length_prompt(row):
    intro = (f"I measured the Raman spectrum of a peptide. {measurement_text(row)} "
             "The file raman.csv contains Raman shifts in cm⁻¹ and normalized intensities. "
             "The peptide is linear and unmodified, with free termini and standard amino acids.")
    question = ("Which N-to-C sequence best explains this spectrum? Infer the sequence length as well "
                "as the identities and order of the residues. Rank five distinct sequences. Encode each "
                "as one continuous string of uppercase one-letter amino-acid codes, one character per "
                "residue. Briefly explain which bands support your choices and what remains uncertain. "
                "You may use local Python to analyze the supplied files. Use only these files and your "
                "own knowledge, without web searches, external libraries of spectra, spectroscopy models, "
                "MCP tools, or other project files.\n\n"
                'Return one JSON object with "ranking" (an ordered array of five sequences) and "evidence".')
    return intro, question


def build(root, *, all_test=False, arm=DEFAULT_ARM, task="b"):
    arms = (arm,) if all_test else ARMS
    root.mkdir(parents=True, exist_ok=False)
    tasks, labels = [], {}
    seen = set()
    for f in range(5):
        fold = ROOT / "datasets" / f"{CV}-fold{f}"
        references = reference_csv(fold)
        for i, row in enumerate(read_records(fold / "test.lmdb")):
            if not all_test and (len(row["sequence"]) != 2 or row["sample_phase"] != "liquid"):
                continue
            record_id = row["experimental_id"]
            if record_id in seen:
                raise ValueError(f"Test spectrum repeated across folds: {record_id}")
            seen.add(record_id)
            if task == "a":
                intro, question_body = unknown_length_prompt(row)
            else:
                intro, question_body = test_prompt(row) if all_test else (INTRO, QUESTION)
            mask, y = spectrum(row)
            for arm in arms:
                namespace = f"peptide-cv5-{task}-v2" if all_test else "liquid-pair-v1"
                ident = "Q" + hashlib.sha256(f"{namespace}:{f}:{i}:{arm}".encode()).hexdigest()[:12]
                folder = root / "agent" / ident
                folder.mkdir(parents=True)
                question = folder / "question.md"
                sections = [intro]
                if arm == "with_reference":
                    sections.append(reference_instruction() if all_test else REF)
                    (folder / "amino_acid_references.csv").write_text(references)
                question.write_text("\n\n".join([*sections, question_body]) + "\n")
                np.savetxt(folder / "raman.csv", np.column_stack((GRID[mask], y[mask]/y[mask].max())),
                           delimiter=",", fmt=("%.4f","%.8f"), header="raman_shift_cm-1,normalized_intensity", comments="")
                tasks.append(dict(task_id=ident, question_path=str(question.resolve()), question_sha256=sha(question),
                                  csv_sha256={p.name:sha(p) for p in sorted(folder.glob("*.csv"))}))
                labels[ident] = dict(sequence=row["sequence"], fold=f, arm=arm, experimental_id=row["experimental_id"])
                if all_test:
                    labels[ident].update(phase=row["sample_phase"], length=len(row["sequence"]))
                if task == "a":
                    labels[ident]["task"] = "A"
    if not seen or len(labels) != len(arms) * len(seen):
        raise ValueError("Incomplete test spectrum pairs")
    if not all_test and (len({r["sequence"] for r in labels.values()}) != 13 or len(tasks) != 26):
        raise ValueError("Expected 13 different dipeptides paired across two conditions")
    random.Random(624).shuffle(tasks)
    scope = f"All five test folds, known length, recorded measurement conditions, {arm}" if all_test else "All 13 held-out aqueous dipeptides; paired independent sessions"
    if task == "a":
        scope = f"All five test folds, unknown length, recorded measurement conditions, {arm}"
    selection = frozen_selection(tasks, root, 624, scope)
    selection["unique_molecules"] = len({r["sequence"] for r in labels.values()})
    save(root/"evaluator_only"/"answers.json", labels)
    save(root/"selection.json", selection)
    print(f"{len(tasks)} questions prepared: {root/'selection.json'}")


def parse_ranking(text, length=2, size=5):
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S | re.I)
    result = json.loads(fence[1] if fence else text)
    ranking = result.get("ranking") if isinstance(result, dict) else None
    pattern = f"[{AA}]+" if length is None else f"[{AA}]{{{length}}}"
    if (not isinstance(ranking, list) or len(ranking) != size or
            not all(isinstance(s, str) and re.fullmatch(pattern, s) for s in ranking) or
            len(set(ranking)) != size):
        raise ValueError(f"Expected {size} distinct N-to-C sequences of length {length}")
    return ranking


def score(root, run):
    labels = json.loads((root/"evaluator_only"/"answers.json").read_text())
    selection = json.loads((run/"selection.json").read_text())
    if (selection["tasks"] != json.loads((root/"selection.json").read_text())["tasks"]
            or selection["mcp"] or selection["model"] != agent_model() or selection["reasoning_effort"] != "xhigh"):
        raise ValueError("Run and paired benchmark protocol differ")
    statuses = json.loads((run/"status.json").read_text())
    rows = []
    for ident, label in labels.items():
        row = dict(task_id=ident, **label, status=statuses[ident]["status"])
        if row["status"] == "completed":
            try:
                length = None if label.get("task") == "A" else len(label["sequence"])
                ranks = parse_ranking((run/ident/"response.txt").read_text(), length)
            except (ValueError, OSError) as exc:
                row.update(status="invalid_answer", error=str(exc))
            else:
                target = row["sequence"]
                row.update(ranking=ranks, sequence_top1=ranks[0]==target, sequence_top5=target in ranks,
                           composition_top1=sorted(target)==sorted(ranks[0]),
                           composition_top5=any(sorted(target)==sorted(s) for s in ranks))
        rows.append(row)
    summary = {}
    if "phase" in rows[0]:
        subsets = {"all": rows}
        for field in ("length", "phase"):
            for value in sorted({row[field] for row in rows}):
                subsets[f"{field}_{value}"] = [r for r in rows if r[field] == value]
        subsets["excluding_manual_liquid_MN"] = [
            r for r in rows if (r["phase"], r["sequence"]) != ("liquid", "MN")]
    else:
        subsets = {"all13": rows, "excluding_manual_MN": [r for r in rows if r["sequence"] != "MN"]}
    arms = sorted({r["arm"] for r in rows})
    for subset, records in subsets.items():
        # Compare only pairs with completed runs. Malformed final answers count as misses.
        paired = [s for s,count in Counter(r["experimental_id"] for r in records
                  if r["status"] in ("completed","invalid_answer")).items() if count == len(arms)]
        arm_scores = {}
        for arm in arms:
            rr = [r for r in records if r["arm"] == arm and r["experimental_id"] in paired]
            arm_scores[arm] = {m: dict(hits=sum(bool(r.get(m)) for r in rr), total=len(rr))
                               for m in ("sequence_top1","sequence_top5","composition_top1","composition_top5")}
        if len(arms) == 1:
            summary[subset] = dict(planned_spectra=len(records), scored_spectra=len(paired), scores=arm_scores)
        else:
            summary[subset] = dict(planned_pairs=len(records)//2, completed_pairs=len(paired), scores=arm_scores)
    summary["status_counts"] = dict(Counter(r["status"] for r in rows))
    save(run/"scores.json", dict(summary=summary, per_question=rows))
    print(json.dumps(summary, indent=2))


def main(*, all_test=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "score"))
    if all_test:
        parser.add_argument("--task", choices=("a", "b"), default="b")
        parser.add_argument("--arm", choices=ARMS, default=DEFAULT_ARM)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    arm = args.arm if all_test else None
    task = args.task if all_test else "b"
    root = args.benchmark or (benchmark_path(task, arm) if all_test else BENCH)
    if args.action == "build":
        build(root.resolve(), all_test=all_test, arm=arm, task=task)
    else:
        run = args.run or (run_path(task, arm) if all_test else RUN)
        if args.run and not args.benchmark:
            root = Path(json.loads((run / "selection.json").read_text())["benchmark"])
        score(root.resolve(), run.resolve())


if __name__ == "__main__":
    main()
