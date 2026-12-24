"""Scientific assets for fold-isolated peptide sequencing agents."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT.parent / "vib2mol-v1"
LIBRARY = ROOT / "datasets/peptide-bleu/standard_2to4.jsonl"
TOOLS = ("inspect_raman", "generate_peptides", "retrieve_peptides", "score_sequences")


def checkpoints(fold):
    if fold not in range(5):
        raise ValueError("Unknown fold")
    work = ROOT / "datasets/vib2mol-peptide-pseudo-mixed-cv5" / f"fold{fold}"
    generation = json.loads((work / "raman-only/selected.json").read_text())
    retrieval = json.loads((work / "retrieval" / f"peptide_retrieval_real_powder_solution_cv5_v1_fold{fold}.best.json").read_text())
    if generation["split"] != "eval" or generation["conditioning"] != "raman-only":
        raise ValueError("Expected validation-selected Raman-only generator")
    result = {}
    for name, sel, prefix in (("generation", generation, "peptide_real_after_pseudo"),
                              ("retrieval", retrieval, "peptide_retrieval_real")):
        path = Path(sel["checkpoint"]).resolve()
        ds = f"{prefix}_powder_solution_cv5_v1_fold{fold}"
        if not path.is_file() or not path.is_relative_to(V1 / "checkpoints" / ds / "raman-kekule_smiles"):
            raise ValueError(f"Incorrect {name} checkpoint for fold {fold}")
        result[name] = path
    return result


def protocol():
    from harmony_mcp.provenance import fingerprint
    files = {f"{i}/{name}": path for i in range(5) for name, path in checkpoints(i).items()}
    files["library"] = LIBRARY
    files["inference"] = V1 / "scripts/infer_lm.py"
    for p in (V1 / "models").rglob("*"):
        if p.is_file() and p.suffix in {".py", ".json", ".txt"}:
            files[str(p.relative_to(V1))] = p
    for name in ("agent_server", "agent_inference", "agent_models"):
        files[name] = Path(__file__).with_name(name + ".py")
    return {k: fingerprint(p)["sha256"] for k,p in files.items()}
