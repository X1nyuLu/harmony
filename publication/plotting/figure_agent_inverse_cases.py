"""Two audited SDBS inverse-inference demos selected after evaluation.

A: observed agent actions, including beam expansion. B/C: saved HARMONY
predictions versus experimental IR/Raman. D: correct and incorrect structures.
These are selected successes, not an unbiased estimate of agent performance.
No inference, additional smoothing, frequency shifts, or local normalization.
"""

from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw

from publication.plotting.style import apply_manuscript_style, HARMONET_COLOR
from scripts.evaluation.evaluate_codex_sdbs_inverse import first_smiles


# Configuration -------------------------------------------------------
RESULTS = ROOT / "results"
BENCHMARK = RESULTS / "harmony_agent_sdbs_inverse264_en_v1"
AGENT_RUN = RESULTS / "codex_sdbs_inverse_en_full264_fallback_v4_w2"
CODEX_RUN = RESULTS / "codex_sdbs_inverse_en_full264_no_mcp_v1_w4"
PIPELINE = RESULTS / "vib2mol_legacy_sdbs"
PIPELINE_RESULTS = PIPELINE / "clean_joint_epoch22_shared999_mask999_b10_t35_k5/per_record.jsonl"
PIPELINE_POOL = PIPELINE / "merged_shared999_mask999_b10_t35_k5/candidates.jsonl"
OUTPUT = ROOT / "publication/generated/agent_inverse_cases"
FIGSIZE = (13.2, 9.0)
DPI = 300
COLORS = {"agent": HARMONET_COLOR, "codex": "#387DA3", "fixed": "#BD8B3A"}
CASES = [
    {"task": "Qef1dc5723cd0", "filename": "4592",
     "title": "3-Methylpentane-1,3,5-triol", "stem": "agent_demo_sdbs_4592",
     "conditions": "IR: film; Raman: neat liquid",
     "short_names": ["3-Methylpentane-1,3,5-triol", "Trimethylolpropane", "Hydroxyether alternative"]},
    {"task": "Q18dfcc6fc0c2", "filename": "21774",
     "title": "1,2-Bis(dichloromethyl)benzene", "stem": "agent_demo_sdbs_21774",
     "conditions": "IR: KBr pellet; Raman: solid powder",
     "short_names": ["1,2-Bis(dichloromethyl)benzene", "1,3-Bis(dichloromethyl)benzene", "Chloromethyl / CCl3 isomer"]},
]


# Utilities -----------------------------------------------------------
def read_json(path):
    return json.loads(path.read_text())


def identity(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid structure: {smiles}")
    return Chem.MolToInchiKey(molecule)


def panel_label(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", pad=10, fontweight="bold")


def checked_prediction(provenance):
    path = Path(provenance["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != provenance["sha256"]:
        raise ValueError(f"Prediction fingerprint mismatch: {path}")
    array = np.loadtxt(path, delimiter=",", skiprows=1)
    values = array[:, [0, provenance["column"]]]
    if not np.isfinite(values).all() or not np.all(np.diff(values[:, 0]) > 0):
        raise ValueError(f"Invalid spectrum: {path}")
    return values


def spectrum_cosine(observed, predicted):
    grid = observed[:, 0]
    if grid.min() < predicted[0, 0] - 1e-3 or grid.max() > predicted[-1, 0] + 1e-3:
        raise ValueError("Predicted spectrum does not cover the observed grid")
    values = np.interp(grid, predicted[:, 0], predicted[:, 1])
    denominator = np.linalg.norm(observed[:, 1]) * np.linalg.norm(values)
    if denominator <= 0:
        raise ValueError("Empty spectrum")
    return float(np.dot(observed[:, 1], values) / denominator)


# Loading and validation ---------------------------------------------
def load_case_inputs(case):
    answers = read_json(BENCHMARK / "evaluator_only/answers.json")
    answer = next(item for item in answers if item["tasks"] == [case["task"]])
    if str(answer["filename"]) != case["filename"]:
        raise ValueError("Task / SDBS source mismatch")
    status = read_json(AGENT_RUN / "status.json")
    if status[case["task"]]["status"] != "completed":
        raise ValueError("Case is incomplete")
    agent_smiles, _ = first_smiles((AGENT_RUN / case["task"] / "response.txt").read_text())
    codex_smiles, _ = first_smiles((CODEX_RUN / case["task"] / "response.txt").read_text())
    target = answer["inchikey"]
    if identity(agent_smiles) != target or identity(codex_smiles) == target:
        raise ValueError("Case no longer satisfies agent-correct / Codex-wrong selection")
    pipeline = {str(row["filename"]): row for row in map(json.loads, PIPELINE_RESULTS.open())}
    pools = {str(row["filename"]): row for row in map(json.loads, PIPELINE_POOL.open())}
    reference = pipeline[case["filename"]]
    pool = pools[case["filename"]]
    if pool["target_inchikey"] != target or pool["source_index"] != answer["source_index"]:
        raise ValueError("Fixed-pipeline cohort mismatch")
    if reference["harmony_correct"] or reference["oracle_at_k"]:
        raise ValueError("Expected fixed-pipeline failure with target outside its pool")
    fixed_smiles = pool["predictions"][reference["selected_original_rank"] - 1]

    generated = []
    verified = {}
    protocols = []
    for line in (AGENT_RUN / case["task"] / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        item = event.get("item", {})
        if event["type"] != "item.completed" or item.get("type") != "mcp_tool_call":
            continue
        if item.get("error"):
            raise ValueError(f"Tool failure in selected trace: {item['error']}")
        for block in (item.get("result") or {}).get("content", []):
            if block.get("type") != "text":
                continue
            try:
                result = json.loads(block["text"])
            except json.JSONDecodeError:
                continue
            report = result.get("report", result)
            if "candidate_count" in report and "request" in report:
                request = report["request"]
                entry = {"beam": request["beam_size"], "temperature": request["temperature"],
                         "count": report["candidate_count"], "target_beam_rank": None,
                         "candidates": report["candidates"]}
                for candidate in report["candidates"]:
                    if candidate["inchikey"] == target:
                        entry["target_beam_rank"] = candidate["beam_rank"]
                if entry not in generated:
                    generated.append(entry)
            if report.get("deployment"):
                deployment = report["deployment"]
                protocol = {"device": deployment["device"],
                            "sg_window": deployment["sg_window"],
                            "sg_order": deployment["sg_order"],
                            "checkpoint": deployment["checkpoints"]["harmonet"],
                            "metadata": report.get("metadata")}
                if protocol not in protocols:
                    protocols.append(protocol)
            for candidate in report.get("ranking", []):
                key = identity(candidate["smiles"])
                if key in verified and not np.isclose(verified[key]["score"], candidate["score"]):
                    raise ValueError("Inconsistent scores for the same structure")
                verified[key] = candidate
    initial = next(item for item in generated if item["beam"] == 10)
    expanded = next(item for item in generated if item["target_beam_rank"] is not None)
    if initial["target_beam_rank"] is not None or expanded["beam"] != 40:
        raise ValueError("Expected rescue through beam expansion")
    if not protocols or any(p["sg_window"] != 19 or p["sg_order"] != 4 for p in protocols):
        raise ValueError("Expected saved seam + SG(19,4) predictions")

    observed = {}
    for modality in ("ir", "raman"):
        array = np.loadtxt(BENCHMARK / "agent" / case["task"] / f"{modality}.txt")
        if not np.isfinite(array).all() or not np.all(np.diff(array[:, 0]) > 0):
            raise ValueError("Invalid observed data")
        observed[modality] = array
    candidates = []
    for role, smiles, name in zip(("agent", "codex", "fixed"),
                                  (agent_smiles, codex_smiles, fixed_smiles), case["short_names"]):
        report = verified[identity(smiles)]
        spectra = {m: checked_prediction(report["provenance"][m]) for m in ("ir", "raman")}
        metrics = {m: spectrum_cosine(observed[m], spectra[m]) for m in spectra}
        for modality, cosine in metrics.items():
            if not np.isclose(cosine, report["channels"][modality]["cosine"], atol=2e-5):
                raise ValueError("Recomputed cosine differs from recorded metric")
        if not np.isclose(np.mean(list(metrics.values())), report["score"], atol=2e-5):
            raise ValueError("Combined score differs from equal-modality mean")
        candidates.append({"role": role, "name": name, "smiles": smiles,
                           "score": report["score"], "metrics": metrics, "spectra": spectra})
    return {"case": case, "answer": answer, "observed": observed,
            "candidates": candidates, "initial": initial, "expanded": expanded,
            "protocols": protocols, "verified_count": len(verified),
            "fixed_correct": False, "fixed_pool_target_present": False}


# Panel rendering -----------------------------------------------------
def plot_workflow(ax, data):
    panel_label(ax, "A", "Observed search and verification")
    ax.set_axis_off()
    initial, expanded = data["initial"], data["expanded"]
    formula = data["answer"]["formula"]
    count = data["verified_count"]
    cards = [
        ("Natural-language request", f"{formula} + IR + Raman\n{data['case']['conditions']}\nInfer the most likely structure"),
        ("Initial proposal", f"Vib2Mol: beam {initial['beam']}\n{initial['count']} eligible candidates\nCorrect structure absent"),
        ("Expand and verify", f"Vib2Mol: beam {expanded['beam']}\nTarget enters at beam rank {expanded['target_beam_rank']}\n{count} unique candidates verified*"),
        ("Evidence-based first choice", "HARMONY compares IR + Raman\nEvaluator: full InChIKey correct\nAssignment remains tentative"),
    ]
    for index, (title, text) in enumerate(cards):
        x = index * 0.253
        ax.add_patch(FancyBboxPatch((x, 0.08), 0.238, 0.78, boxstyle="round,pad=0.006,rounding_size=0.025",
                                   facecolor="#FAFAFA", edgecolor="#D5D5D5", transform=ax.transAxes))
        ax.text(x + 0.012, 0.75, title, transform=ax.transAxes, fontsize=11.2, fontweight="bold", va="top")
        ax.text(x + 0.012, 0.56, text, transform=ax.transAxes, fontsize=10.5, va="top", linespacing=1.7)
        if index < 3:
            ax.annotate("", xy=(x + 0.251, 0.46), xytext=(x + 0.238, 0.46),
                        xycoords="axes fraction", arrowprops={"arrowstyle": "->", "color": "#555555"})
    ax.text(0, -0.03, "*Includes additional isomers proposed by the agent and checked for formula consistency.",
            fontsize=9.5, transform=ax.transAxes, color="#666666")


def plot_spectra(ax, data, modality, letter):
    panel_label(ax, letter, f"{modality.upper()} forward verification")
    observed = data["observed"][modality]
    roles = {"agent": "Agent first choice", "codex": "Codex-only first choice", "fixed": "Fixed-pipeline first choice"}
    for index, candidate in enumerate(data["candidates"]):
        offset = (2 - index) * 1.10
        prediction = candidate["spectra"][modality]
        # Normalize only for display, over the full common spectral range.
        target_y = observed[:, 1] / observed[:, 1].max() * 0.76
        pred_y = prediction[:, 1] / prediction[:, 1].max() * 0.76
        ax.fill_between(observed[:, 0], offset, offset + target_y, color="#CFCFCF", alpha=0.65, linewidth=0)
        ax.plot(prediction[:, 0], offset + pred_y, color=COLORS[candidate["role"]], linewidth=1.4)
        ax.text(0.015, (offset + 0.88) / 3.23,
                f"{roles[candidate['role']]}    cosine = {candidate['metrics'][modality]:.3f}",
                transform=ax.transAxes, fontsize=10.2, va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xlim(400, 4000)
    ax.set_ylim(-0.03, 3.20)
    ax.set_yticks([])
    ax.set_ylabel("Normalized intensity (offset)")
    ax.set_xticks([500, 1000, 1500, 2000, 2500, 3000, 3500, 4000])
    if modality == "raman":
        ax.set_xlabel(r"Wavenumber (cm$^{-1}$)")
    ax.legend(handles=[Line2D([], [], color="#BBBBBB", linewidth=7, alpha=0.7, label="Experiment"),
                       Line2D([], [], color="#555555", linewidth=1.5, label="HARMONY prediction")],
              loc="lower right", bbox_to_anchor=(1, 1.025), frameon=False, ncol=2, fontsize=9,
              borderaxespad=0)


def plot_candidates(ax, data):
    panel_label(ax, "D", "Structures and combined agreement")
    ax.set_axis_off()
    role_labels = {"agent": "Agent: correct", "codex": "Codex only: incorrect", "fixed": "Fixed pipeline: incorrect"}
    for index, candidate in enumerate(data["candidates"]):
        top = 0.99 - index * 0.327
        role = candidate["role"]
        ax.text(0.02, top, role_labels[role], transform=ax.transAxes,
                fontsize=12, fontweight="bold", color=COLORS[role], va="top")
        ax.text(0.02, top - 0.045, candidate["name"], transform=ax.transAxes, fontsize=10.1, va="top")
        inset = ax.inset_axes([0.0, top - 0.245, 0.98, 0.155])
        molecule = Chem.MolFromSmiles(candidate["smiles"])
        image = Draw.MolToImage(molecule, size=(620, 210))
        inset.imshow(image)
        inset.set_axis_off()
        ax.text(0.02, top - 0.269,
                f"Mean IR/Raman cosine = {candidate['score']:.4f}",
                transform=ax.transAxes, fontsize=11, color=COLORS[role], va="top")


# Final layout and provenance ----------------------------------------
def create_case_figure(data):
    fig = plt.figure(figsize=FIGSIZE)
    grid = fig.add_gridspec(3, 2, height_ratios=[1.02, 1.5, 1.5], width_ratios=[2.25, 1],
                           left=0.07, right=0.98, bottom=0.11, top=0.90, hspace=0.40, wspace=0.23)
    fig.suptitle(f"{data['case']['title']}  |  SDBS {data['case']['filename']}",
                 x=0.07, ha="left", y=0.98, fontsize=17, fontweight="bold")
    fig.text(0.07, 0.935, "Codex-only and fixed-pipeline failure rescued by adaptive proposal and forward verification", fontsize=11.5)
    plot_workflow(fig.add_subplot(grid[0, :]), data)
    plot_spectra(fig.add_subplot(grid[1, 0]), data, "ir", "B")
    plot_spectra(fig.add_subplot(grid[2, 0]), data, "raman", "C")
    plot_candidates(fig.add_subplot(grid[1:, 1]), data)
    fig.text(0.07, 0.041, "Selected success case, chosen after evaluation. Scores are not identification probabilities; small gaps do not establish a unique structure.", fontsize=9.4)
    fig.text(0.07, 0.019, "Saved seam + SG(19, 4) predictions; no additional smoothing or shifts. Scores shown use the agent-run conditions, not the fixed-run scores.", fontsize=9.4)
    return fig


def main():
    apply_manuscript_style(ROOT)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12.5, "xtick.labelsize": 9.5})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        data = load_case_inputs(case)
        figure = create_case_figure(data)
        path = OUTPUT / f"{case['stem']}.png"
        figure.savefig(path, dpi=DPI)
        plt.close(figure)
        audit = {key: value for key, value in data.items() if key not in ("observed", "candidates")}
        audit["candidates"] = [{key: value for key, value in candidate.items() if key != "spectra"}
                               for candidate in data["candidates"]]
        audit["selection_policy"] = "Post hoc illustrative agent-correct, Codex-wrong, fixed-wrong successes; fixed pool lacks target"
        audit["identity_policy"] = "Exact full InChIKey"
        audit["run_path"] = str(AGENT_RUN)
        audit["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (OUTPUT / f"{case['stem']}_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(path)


if __name__ == "__main__":
    main()
