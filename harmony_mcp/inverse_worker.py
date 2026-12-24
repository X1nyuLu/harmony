"""Isolated legacy Vib2Mol inference. Never opens an evaluation dataset or target structure."""
import importlib.util
import json
import os
from pathlib import Path
import sys


def run(directory, runtime=None):
    if runtime is None:
        runtime = {}
    request = json.loads((directory / "request.json").read_text())
    legacy = Path(request["legacy_repo"])
    os.chdir(legacy)
    if str(legacy) not in sys.path:
        sys.path.insert(0, str(legacy))
    # Import only reusable checkpoint/decoding helpers, never molecular_generation().
    if "module" not in runtime:
        specification = importlib.util.spec_from_file_location("legacy_inference", legacy / "scripts/infer_lm.py")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        runtime["module"] = module
    module = runtime["module"]
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    module.seed_everything(request["seed"])
    device = torch.device(request["device"])
    model_key = (str(Path(request["checkpoint"]).resolve()), str(device))
    if "model" in runtime and runtime.get("model_key") != model_key:
        raise RuntimeError("Resident generator changed; use a separate checkpoint worker pool")
    if "model" not in runtime:
        checkpoint = module.load_checkpoint(request["checkpoint"], device)
        model = module.build_model("vib2mol_matching_shared_mask", spectral_channel=2,
                                   vocab_size=module.infer_vocab_size(checkpoint)).to(device)
        model.load_state_dict(checkpoint, strict=True)
        runtime["model"] = model.eval()
        runtime["model_key"] = model_key
        runtime["tokenizer"] = AutoTokenizer.from_pretrained(str(legacy / "models/MolTokenizer"), local_files_only=True)
    model, tokenizer = runtime["model"], runtime["tokenizer"]
    inputs = {}
    grid = np.linspace(400, 4000, 1024)
    for modality in ("ir", "raman"):
        spec = request["observed"].get(modality)
        values = np.zeros(1024, dtype=np.float32)
        if spec:
            data = np.loadtxt(spec["path"])
            if request.get('peptide_profile'):
                # Preserve missing grid points as zeros, as in native real-peptide input.
                indices = np.rint((data[:,0]-400)/(3600/1023)).astype(int)
                if (np.any(indices < 0) or np.any(indices > 1023)
                        or np.any(np.abs(grid[indices]-data[:,0]) > .002)
                        or len(set(indices)) != len(indices)):
                    raise ValueError('Peptide spectrum must use measured points of the 1024-point grid')
                values[indices] = data[:,1]
            else:
                values = np.interp(grid, data[:, 0], data[:, 1]).astype(np.float32)
            values /= values.max()
        inputs[modality] = torch.tensor(values, device=device).reshape(1, 1, -1)
    if request["formula"]:
        if "formula_tokenizer" not in runtime:
            runtime["formula_tokenizer"] = AutoTokenizer.from_pretrained(str(legacy / "models/FormulaTokenizer"), local_files_only=True)
        formula_tokenizer = runtime["formula_tokenizer"]
        inputs["formula"] = {k: v.to(device) for k, v in formula_tokenizer(
            [request["formula"]], return_tensors="pt").items()}
    with torch.no_grad():
        ids = model.beam_infer_lm(inputs, max_len=request["max_length"], beam_size=request["beam_size"],
                                  temperature=request["temperature"], ir_only="raman" not in request["observed"],
                                  raman_only="ir" not in request["observed"])["pred_ids"][0]
    decoded = module.decode_token_sequences(ids, tokenizer, use_selfies=False)
    corrections = []
    if request.get('peptide_profile'):
        if 'peptide_projector' not in runtime:
            path = Path(__file__).resolve().parents[1]/'scripts/peptide/bleu_projection.py'
            spec = importlib.util.spec_from_file_location('harmony_bleu_projection', path)
            projection = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(projection)
            runtime['peptide_projector'] = projection.Projector(Path(request['peptide_profile']['library']))
        corrections = [runtime['peptide_projector'].project(smiles) for smiles in decoded]
        decoded = [r['smiles'] or '' for r in corrections]
    candidates, rejected, seen = [], [], set()
    for position, smiles in enumerate(decoded):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0 or any(a.GetAtomicNum() == 0 for a in molecule.GetAtoms()):
            rejected.append({"beam_rank": position + 1, "reason": "invalid_structure", "decoded": smiles})
            continue
        formula = rdMolDescriptors.CalcMolFormula(molecule)
        if request["formula"] and formula != request["formula"]:
            rejected.append({"beam_rank": position + 1, "reason": "formula_mismatch", "formula": formula})
            continue
        key = Chem.MolToInchiKey(molecule)
        if not key or key in seen:
            continue
        seen.add(key)
        candidates.append({"id": f"candidate_{len(candidates):03d}", "smiles": Chem.MolToSmiles(molecule),
                           "generator": request.get("generator", "best"),
                           "inchikey": key, "formula": formula, "beam_rank": position + 1})
    from harmony_mcp.provenance import fingerprint
    digest = fingerprint(request["checkpoint"])["sha256"]
    output = directory / "proposal"
    output.mkdir()
    report = {"candidates": candidates, "rejected": rejected, "request": request,
              "bleu_projection": corrections,
              "checkpoint_sha256": digest, "generator": request.get("generator", "best"),
              "candidate_count": len(candidates),
              "protocol": "400–4000 cm^-1, 1024 points, linear interpolation, per-channel peak normalization; missing channel learned mask; full InChIKey deduplication",
              "limitations": ["Beam order is not calibrated molecular confidence.",
                              "No true structure or target-dependent decoding length was supplied.",
                              ("Peptide checkpoint; no L/D discrimination; BLEU projection is lexical."
                               if request.get('peptide_profile') else
                               "Small-molecule checkpoint; peptide sequence generation is not validated."),
                              "Experimental metadata is not consumed by this legacy generator."]}
    (output / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
