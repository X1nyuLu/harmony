# Connecting Vib2Mol for inverse inference

The seven forward models support verification of supplied SMILES against IR or Raman. They also support ranking supplied spectral predictions. Generating candidate structures requires a separate Vib2Mol-v1 runtime, tokenizers and trained generators. No inverse weights are part of the forward model release.

## Use a supplied candidate list

With the [forward MCP server](../harmony_mcp/README.md) running, call `submit_candidate_verification` with an observed spectrum and a fixed set of candidates. For example

```json
{
  "observed": {"ir": {"path": "/absolute/path/ir.txt", "column": 1}},
  "candidates": ["CCO", "COC"],
  "metadata": {"sample_phase": "gas", "preparation": "gas_cell"},
  "device": "cpu"
}
```

Use one wavenumber in cm⁻¹ and a nonnegative absorbance or Raman intensity per row. Supply only the measured channels. The tool interpolates onto the common observed region and reports coverage. Dual-channel comparisons weight the two cosines equally. Poll `get_job_status` with the returned job ID. Inspect failures and per-modality scores alongside the ranking.

## Add a native generator

1. Provide a compatible Vib2Mol-v1 checkout with `scripts/infer_lm.py` and the local `models/MolTokenizer/` and `models/FormulaTokenizer/` directories. Both tokenizers need their configuration and vocabulary.
2. Create a separate Python environment for the decoder and install a compatible PyTorch build. From `harmony/` install `harmony_mcp/requirements-inverse.txt` into that environment.
3. Set the following variables in the environment used by the MCP client. Point both weight variables to trusted native Vib2Mol checkpoints.

```bash
export HARMONY_VIB2MOL_REPO="/absolute/path/to/vib2mol-v1"
export HARMONY_VIB2MOL_PYTHON="/absolute/path/to/inverse-env/bin/python"
export HARMONY_VIB2MOL_CKPT="/absolute/path/to/epoch590_acc76.pth"
export HARMONY_VIB2MOL_FINAL_CKPT="/absolute/path/to/epoch999.pth"
export HARMONY_TOOL_SETTING=both
python -c 'from harmony_mcp.configuration import load_config, validate_vib2mol_assets; validate_vib2mol_assets(load_config())'
python -m harmony_mcp.smoke
```

The asset check validates paths. The smoke test checks tool schemas and numerical utilities. Actual generation requires the trained models and a complete observed grid spanning 400–4,000 cm⁻¹. The decoder takes spectra and an optional molecular formula. Measurement conditions are used during forward verification.

For `propose_structures`, `generator="best"` selects the validation-selected checkpoint and `generator="final"` selects the last checkpoint from the same run. The reference settings use beam size 10, temperature 3.5 and seed 624. Keep the candidate origin and original rank, deduplicate by full InChIKey and report an empty filtered set explicitly. Cosine scores and beam ranks are not probabilities of identity.

## Reproducing historical retrieval experiments

The manuscript's retrieval runs used a separately fine-tuned verifier with test molecules excluded from its training pool. The general epoch-99 forward model cannot substitute for that verifier in a benchmark claim. If you have the matching legacy model and statistics, set `HARMONY_HARMONET_CKPT` and `HARMONY_METADATA_DIR` together. In a separate deployment JSON, use SG(14,3) for NIST and single-channel SDBS or the frozen SG(7,3) protocol for joint SDBS IR and Raman. Do not tune conditions or smoothing per candidate.

The [bridge modules](../vib2mol_harmony/README.md) implement candidate export, pool merging, scoring and cohort checks. The inverse training code and benchmark assets are maintained separately.
