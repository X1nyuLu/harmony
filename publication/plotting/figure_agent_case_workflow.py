"""Audited full tool workflow for SDBS 21774, grouped from 20 real calls.

Branches preserve overlapping job submissions; call numbers retain chronology.
Visible interpretation is summarized, not presented as hidden chain-of-thought.
Ground truth is used only for a disconnected post-run evaluation box.
"""

from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from rdkit import Chem
from rdkit.Chem import Draw

from publication.plotting.figure_agent_inverse_cases import (
    CASES, OUTPUT, CODEX_RUN, PIPELINE_POOL, load_case_inputs, identity,
)
from publication.plotting.style import apply_manuscript_style


# Configuration -------------------------------------------------------
CASE = CASES[1]
OUTPUT_NAME = "agent_workflow_sdbs_21774"
FIGSIZE = (12.0, 13.3)
DPI = 300
COLORS = {
    "agent": ("#F4F4F4", "#686868"),
    "proposal": ("#EEF4F9", "#387DA3"),
    "verification": ("#FBF1F2", "#C4475D"),
    "evaluation": ("#F2F6F0", "#5D8154"),
}


# Utilities -----------------------------------------------------------
def draw_node(ax, bounds, title, lines, kind="agent", body_size=11.5):
    x, y, width, height = bounds
    face, edge = COLORS[kind]
    ax.add_patch(FancyBboxPatch((x, y), width, height,
                              boxstyle="round,pad=0.008,rounding_size=0.012",
                              facecolor=face, edgecolor=edge, linewidth=1.1))
    ax.text(x + 0.018, y + height - 0.012, title, fontsize=12.2,
            fontweight="bold", va="top", color=edge)
    ax.text(x + 0.018, y + height - 0.037, "\n".join(lines), fontsize=body_size,
            va="top", linespacing=1.3)


def arrow(ax, start, end, bend=False):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "color": "#686868", "lw": 1.2,
                            "connectionstyle": "angle,angleA=-90,angleB=0,rad=5" if bend else "arc3"})


# Loading and validation ---------------------------------------------
def load_workflow_inputs():
    data = load_case_inputs(CASE)
    path = ROOT / "results/codex_sdbs_inverse_en_full264_fallback_v4_w2" / CASE["task"] / "events.jsonl"
    calls = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        item = event.get("item", {})
        if event["type"] == "item.completed" and item.get("type") == "mcp_tool_call":
            calls.append({"number": len(calls) + 1, "tool": item["tool"], "arguments": item["arguments"]})
    expected = ["inspect_spectrum", "inspect_spectrum", "extract_spectral_peaks", "extract_spectral_peaks",
                "propose_structures", "get_job_status", "submit_candidate_verification", "propose_structures",
                "get_job_status", "get_job_status", "submit_candidate_verification", "validate_structures",
                "submit_candidate_verification", "get_job_status", "get_job_status", "propose_structures",
                "extract_spectral_peaks", "extract_spectral_peaks", "get_job_status", "rank_candidate_spectra"]
    if [call["tool"] for call in calls] != expected:
        raise ValueError("Workflow annotation no longer matches the source trace")
    if calls[15]["arguments"]["temperature"] != 5:
        raise ValueError("Expected temperature-5 follow-up")
    data["calls"] = calls
    pure_events = [json.loads(line) for line in
                   (CODEX_RUN / CASE["task"] / "events.jsonl").read_text().splitlines()]
    commands = [event["item"] for event in pure_events
                if event["type"] == "item.completed"
                and event.get("item", {}).get("type") == "command_execution"]
    if not any("find_peaks" in item["command"] for item in commands):
        raise ValueError("Expected local spectral analysis in the Codex-only trace")
    if not any("urllib" in item["command"] and "Operation not permitted" in item.get("aggregated_output", "")
               for item in commands):
        raise ValueError("Expected a blocked external lookup, not successful reference retrieval")
    if any(event.get("item", {}).get("type") == "mcp_tool_call" for event in pure_events):
        raise ValueError("Codex-only trace unexpectedly contains MCP calls")
    manifest = json.loads(PIPELINE_POOL.with_name("manifest.json").read_text())
    sources = manifest["source_pools"]
    if len(sources) != 2 or any(s["beam_size"] != 10 or s["temperature"] != 3.5 for s in sources):
        raise ValueError("Expected the frozen two-generator beam-10 fixed pool")
    if any("epoch999.pth" not in s["generator_checkpoint"] for s in sources):
        raise ValueError("Expected frozen epoch999 generator checkpoints")
    data["fixed_pool_sources"] = sources
    return data


# Rendering -----------------------------------------------------------
def plot_workflow(ax, data):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    full_x, full_w = 0.04, 0.92
    left_x, right_x, half_w = 0.04, 0.53, 0.43
    draw_node(ax, (full_x, 0.910, full_w, 0.076), "User request: infer an unknown molecular structure", [
        "Formula C8H6Cl4; observed IR + Raman; return a first-choice SMILES and plausible alternatives.",
        "IR: KBr pellet. Raman: solid powder. No unreported experimental conditions assumed."])
    draw_node(ax, (full_x, 0.812, full_w, 0.076), "1–4  Inspect the two spectra and extract observed peaks", [
        "inspect_spectrum / extract_spectral_peaks",
        "Visible assessment: four degrees of unsaturation; aromatic and chlorinated features."])
    draw_node(ax, (full_x, 0.719, full_w, 0.069), "5–6  Initial Vib2Mol proposal", [
        "propose_structures: beam = 10, temperature = 3.5; formula filtering and deduplication.",
        "Two eligible structures returned; neither is the reference structure."], "proposal")

    draw_node(ax, (left_x, 0.600, half_w, 0.094), "7, 9  Verify the initial two structures", [
        "HARMONY: submit_candidate_verification",
        "Mean IR/Raman cosine: 0.7111, 0.6862.",
        "Result collected after expansion was launched."], "verification", 10.8)
    draw_node(ax, (right_x, 0.600, half_w, 0.094), "8, 10  Expand the proposal pool", [
        "Vib2Mol: beam = 40, temperature = 3.5.",
        "Five eligible structures; three are new.",
        "1,2-isomer enters at original beam rank 5."], "proposal", 10.8)

    draw_node(ax, (left_x, 0.475, half_w, 0.096), "11, 14  Verify the three new candidates", [
        "HARMONY compares both observed channels.",
        "1,2-isomer: 0.8036; 1,3-isomer: 0.7602.",
        "Other new chlorinated candidate: 0.6910."], "verification", 10.8)
    draw_node(ax, (right_x, 0.475, half_w, 0.096), "12–13, 15  Check agent-proposed alternatives", [
        "Agent proposes two additional para isomers.",
        "validate_structures: both match the formula.",
        "HARMONY scores: 0.7361 and 0.6722."], "verification", 10.8)

    draw_node(ax, (left_x, 0.350, half_w, 0.096), "16, 19  Broaden search once more", [
        "Vib2Mol: beam = 40, temperature = 5.0.",
        "Four eligible structures returned.",
        "No additional unique structure discovered."], "proposal", 10.8)
    draw_node(ax, (right_x, 0.350, half_w, 0.096), "17–18  Inspect predicted diagnostic peaks", [
        "extract_spectral_peaks on the leading structure.",
        "Compare predicted IR/Raman fingerprints",
        "with observations; retain residual uncertainty."], "agent", 10.8)

    draw_node(ax, (full_x, 0.247, full_w, 0.075), "20  Combine and rank all seven unique candidates", [
        "rank_candidate_spectra: equal-weight mean of observed-versus-predicted IR and Raman cosine.",
        "1,2-isomer 0.8036  >  1,3-isomer 0.7602  >  1,4-isomer 0.7361."], "verification")

    draw_node(ax, (full_x, 0.090, full_w, 0.128), "Final agent answer: tentative first choice", [
        "1,2-Bis(dichloromethyl)benzene",
        "SMILES: ClC(Cl)c1ccccc1C(Cl)Cl",
        "IR cosine = 0.8953; Raman cosine = 0.7118.",
        "Not a unique identification; NMR suggested for confirmation."], "agent")
    image_ax = ax.inset_axes([0.705, 0.106, 0.23, 0.080])
    image_ax.imshow(Draw.MolToImage(Chem.MolFromSmiles(data["answer"]["smiles"]), size=(460, 230)))
    image_ax.set_axis_off()

    # Ground-truth correctness is evaluator-only: intentionally disconnected.
    draw_node(ax, (full_x, 0.003, full_w, 0.060), "Post-run evaluation only — not available to the agent", [
        "Full InChIKey matches the reference. Codex-only and the fixed pool fail; the fixed pool lacks the target."],
        "evaluation", 10.6)

    for start, end in [((0.5, 0.910), (0.5, 0.888)), ((0.5, 0.812), (0.5, 0.788)),
                       ((0.5, 0.719), (0.255, 0.694)), ((0.5, 0.719), (0.745, 0.694)),
                       ((0.745, 0.600), (0.255, 0.571)), ((0.745, 0.600), (0.745, 0.571)),
                       ((0.255, 0.475), (0.255, 0.446)), ((0.745, 0.475), (0.745, 0.446)),
                       ((0.255, 0.350), (0.5, 0.322)), ((0.745, 0.350), (0.5, 0.322)),
                       ((0.5, 0.247), (0.5, 0.218))]:
        arrow(ax, start, end)
    # Earlier scores contribute to the final union without fabricating a decision gate.
    ax.plot([0.025, 0.025], [0.643, 0.285], color=COLORS["verification"][1], lw=1, linestyle="--")
    ax.plot([0.04, 0.025], [0.643, 0.643], color=COLORS["verification"][1], lw=1, linestyle="--")
    arrow(ax, (0.025, 0.285), (0.04, 0.285))


def create_workflow_figure(data):
    fig = plt.figure(figsize=FIGSIZE)
    fig.suptitle("Codex + scientific tools: full observed workflow", x=0.05, ha="left", y=0.982,
                 fontsize=19, fontweight="bold")
    fig.text(0.05, 0.951, "SDBS 21774 | 20 tool calls | 3 generation attempts | 7 unique candidates verified", fontsize=12)
    fig.text(0.05, 0.928, "Grey: agent / spectrum inspection    Blue: Vib2Mol proposal    Red: HARMONY verification", fontsize=10.8)
    ax = fig.add_axes([0.04, 0.078, 0.93, 0.835])
    plot_workflow(ax, data)
    fig.text(0.05, 0.048, "Numbers preserve actual tool-call order; submission and status polling are grouped. Branches show overlapping jobs, not multiple agents.", fontsize=9.3)
    fig.text(0.05, 0.029, "Selected success case. Visible statements and tool results are summarized; no hidden reasoning or calibrated confidence is implied.", fontsize=9.3)
    fig.text(0.05, 0.010, "Saved seam + SG(19, 4) predictions. Correctness labels are retrospective evaluation, not inputs or decisions supplied to the agent.", fontsize=9.3)
    return fig


def plot_comparison_lane(ax, method, data):
    """Render an observed pathway; arrows indicate sequence, not hidden reasoning."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    x, width = 0.025, 0.95
    if method == "codex":
        blocks = [
            (0.735, 0.105, "Inspect the local inputs", ["Read IR / Raman files with local Python.", "Check grid, intensity format and conditions."], "agent"),
            (0.599, 0.105, "Extract peaks and plot spectra", ["NumPy / SciPy / Matplotlib analysis.", "No learned forward or inverse model."], "agent"),
            (0.449, 0.119, "Interpret spectral features", ["Aromatic ring and chlorinated side chains.", "717 / 794 / 868 cm-1 bands interpreted", "as suggestive of meta substitution."], "agent"),
            (0.337, 0.080, "External lookup attempted, but blocked", ["NIST request: Operation not permitted.", "No external reference spectrum obtained."], "agent"),
            (0.212, 0.094, "Check a structural shortlist", ["RDKit validates formula-consistent structures.", "No predicted-versus-observed verification."], "agent"),
        ]
        heading, subtitle = "A  Codex only", "Local coding tools; no scientific models"
        choice = data["candidates"][1]
    elif method == "fixed":
        blocks = [
            (0.721, 0.119, "Vib2Mol proposal ensemble", ["Shared + shared-mask, both epoch999.", "Beam = 10; temperature = 3.5.", "No adaptive change to generation settings."], "proposal"),
            (0.574, 0.112, "Formula filtering and pool merging", ["Full-InChIKey deduplication; round-robin union.", "Two eligible structures for this sample.", "Reference structure absent (post-run audit)."], "proposal"),
            (0.424, 0.115, "HARMONY forward verification", ["Predict IR + Raman with recovered metadata.", "Compare each candidate to observed spectra.", "Use equal modality weights."], "verification"),
            (0.241, 0.146, "Rank only the fixed pool", ["Select the highest spectral similarity.", "Cannot recover an absent structure.", "No beam expansion, added hypotheses", "or evidence-dependent follow-up."], "verification"),
        ]
        heading, subtitle = "B  Fixed Vib2Mol + HARMONY", "Predefined two-generator candidate pool"
        choice = data["candidates"][2]
    else:
        blocks = [
            (0.735, 0.105, "1-4  Inspect spectra and conditions", ["MCP tools inspect IR / Raman and extract peaks.", "Keep each channel's conditions separate."], "agent"),
            (0.599, 0.105, "5-7, 9  Initial proposal + verification", ["Mask Vib2Mol: beam 10, temperature 3.5.", "Two candidates; HARMONY compares both."], "proposal"),
            (0.449, 0.119, "8, 10-11, 14  Expand and verify", ["Beam 40 yields five eligible candidates.", "1,2-isomer enters at original beam rank 5.", "HARMONY verifies the three new structures."], "proposal"),
            (0.324, 0.093, "12-13, 15  Add alternative hypotheses", ["Agent proposes two additional para isomers.", "Formula validation + HARMONY verification."], "verification"),
            (0.194, 0.098, "16-19  Follow up on the evidence", ["Temperature 5 search: no new unique structure.", "Inspect the leading prediction's spectral peaks."], "agent"),
        ]
        heading, subtitle = "C  Codex + scientific tools", "Adaptive proposals and forward verification"
        choice = data["candidates"][0]
    ax.text(0.025, 0.965, heading, va="top", fontweight="bold", fontsize=17)
    ax.text(0.025, 0.922, subtitle, va="top", fontsize=11.5, color="#666666")
    for y, height, title, lines, kind in blocks:
        draw_node(ax, (x, y, width, height), title, lines, kind, body_size=11.4)
    for upper, lower in zip(blocks, blocks[1:]):
        arrow(ax, (0.5, upper[0]), (0.5, lower[0] + lower[1]))

    # Three final answers are displayed on the same level. Correctness is
    # marked in a separate footer, never supplied to an agent's decision.
    draw_node(ax, (x, 0.012, width, 0.156),
              "20  Rank 7 candidates; tentative first choice" if method == "agent" else (
                  "Top-ranked candidate" if method == "fixed" else "Tentative first choice"),
              [choice["name"]], "verification" if method == "agent" else "agent", body_size=11.5)
    image_ax = ax.inset_axes([0.13, 0.025, 0.74, 0.088])
    image_ax.imshow(Draw.MolToImage(Chem.MolFromSmiles(choice["smiles"]), size=(520, 215)))
    image_ax.set_axis_off()
    arrow(ax, (0.5, blocks[-1][0]), (0.5, 0.168))
    return identity(choice["smiles"]) == data["answer"]["inchikey"]


def create_comparison_figure(data):
    fig = plt.figure(figsize=(18.5, 11.7))
    fig.suptitle("Same spectroscopy task, three observed routes", x=0.035, y=0.98,
                 ha="left", fontsize=21, fontweight="bold")
    fig.text(0.035, 0.941, "SDBS 21774 | C8H6Cl4 | IR: KBr pellet | Raman: solid powder | identify the most likely structure", fontsize=13)
    fig.text(0.035, 0.911, "Offline task: no successful external retrieval. Codex arms use GPT-6 Astra (xhigh); candidate-pool protocols differ.", fontsize=11.5)
    grid = fig.add_gridspec(1, 3, left=0.035, right=0.985, top=0.880, bottom=0.145, wspace=0.08)
    for index, method in enumerate(("codex", "fixed", "agent")):
        ax = fig.add_subplot(grid[0, index])
        correct = plot_comparison_lane(ax, method, data)
        bounds = ax.get_position()
        fig.text(bounds.x0 + 0.01, 0.119,
                 "Evaluator: full InChIKey correct" if correct else "Evaluator: full InChIKey incorrect",
                 fontsize=12.5, fontweight="bold", color="#5D8154" if correct else "#9E5C45")
    fig.text(0.035, 0.077, "Observed mechanism: the correct structure is missing from the fixed pool, enters the expanded search, and is selected after forward verification.", fontsize=11.5)
    fig.text(0.035, 0.048, "Post hoc illustrative success, not a same-pool reranking ablation or proof that an agent is necessary. Agent assignments remain tentative.", fontsize=10.5)
    fig.text(0.035, 0.022, "Grey: agent / local analysis. Blue: Vib2Mol proposal. Red: HARMONY verification. Numerical call IDs preserve the detailed agent trace; polling is grouped.", fontsize=10.2)
    return fig


def main():
    apply_manuscript_style(ROOT)
    data = load_workflow_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig = create_workflow_figure(data)
    path = OUTPUT / f"{OUTPUT_NAME}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    (OUTPUT / f"{OUTPUT_NAME}_calls.json").write_text(json.dumps(data["calls"], indent=2) + "\n")
    print(path)
    comparison = create_comparison_figure(data)
    comparison_path = OUTPUT / f"{OUTPUT_NAME}_comparison.png"
    comparison.savefig(comparison_path, dpi=DPI)
    plt.close(comparison)
    print(comparison_path)


if __name__ == "__main__":
    main()
