"""Run with python -m harmony_mcp.server; stdout is reserved for MCP."""
from mcp.server.fastmcp import FastMCP
import os

from . import backend
from .analysis import rank_candidate_spectra
from .verification import submit_candidate_verification
from .proposal import propose_structures
from .chemistry import extract_spectral_peaks, validate_structures
from .guidance import (SEARCH_GUIDANCE_VERSION, EXECUTION_GUIDANCE,
                       METADATA_GUIDANCE, guidance_for_version)

inverse_guidance = guidance_for_version(
    os.environ.get("HARMONY_SEARCH_GUIDANCE_VERSION", SEARCH_GUIDANCE_VERSION)
)
from .configuration import load_config
deployment = load_config()
profile = deployment.get('profile')
if profile == 'peptide':
    inverse_guidance = (
        'Peptide experiment: only Raman and no molecular formula. The host uses real-peptide '
        'fine-tuned checkpoints, 785 nm, SG(14,3). propose_structures automatically preserves '
        'standard linear peptides and BLEU-projects other outputs onto the full independent '
        '20-amino-acid 2–4-mer library. No L/D discrimination. Partial measured grid points '
        'are supported and unmeasured points are zero-filled for native generation only. '
        'Start with generator=best (validation-selected epoch85), beam_size=10, temperature=3.5. '
        'Use generator=final (epoch199 of the same real fine-tuning run), or beam up to40, '
        'to expand an inadequate pool. max_length is not target-dependent. You may propose '
        'additional peptides from spectral evidence; label their source and verify validity. '
        'Use supplied solid/powder/no-matrix metadata for verification and Raman only. '
        'Advisory budget: up to3 proposal calls and20 distinct verified candidates. '
        'Cosine ranking can favor incorrect peptides; combine spectral evidence with the '
        'tool results, explain ambiguity, and give a best-effort first candidate. '
    )
    propose_structures.__doc__ = (
        'Propose peptides from observed={raman:{path,column}}; no formula. Partial measured '
        '1024-grid Raman points are accepted. Automatic BLEU projection to standard linear '
        '2–4-mers; existing standard peptides preserved. generator=best is real-finetuned '
        'epoch85; final is real-finetuned epoch199. beam_size1–40, temperature(0,10], '
        'max_length8–256. Seed624; repeated identical calls repeat pools. Returns job_id; '
        'poll get_job_status. No L/D inference. Metadata is used by forward verification.'
    )
    if deployment.get('peptide_formula'):
        inverse_guidance = inverse_guidance.replace('only Raman and no molecular formula',
            'Raman and supplied molecular formula').replace('epoch85', 'epoch155')
        inverse_guidance += (
            'Supply the exact user formula to every proposal call. Formula filtering occurs '
            'after BLEU projection. Validate all agent-proposed candidates against this formula '
            'using validate_structures before forward verification. Do not invent a new formula. ')
        propose_structures.__doc__ = propose_structures.__doc__.replace(
            'no formula.', 'formula is required and candidates are filtered after BLEU projection.').replace(
            'epoch85', 'epoch155')

setting = os.environ.get("HARMONY_TOOL_SETTING", "forward")
if setting not in {"none", "forward", "inverse", "both"}:
    raise ValueError("HARMONY_TOOL_SETTING must be none, forward, inverse, or both")

mcp = FastMCP("harmony-local", instructions=(
    "Inspect numeric spectra before comparing. Wavenumbers must be cm^-1. "
    "Missing experimental metadata means unknown. Predict returns a job_id; "
    "poll status to obtain artifacts. Cosine is a similarity, not identity confidence. "
    "Select tools according to the user intent; do not run inverse generation for a supplied candidate list. "
    "Use only supplied experimental modalities to rank candidates. Never infer missing metadata from the target. "
    "Inspect failures and coverage before interpreting ranks; report uncertainty rather than asserting identity. "
    + ("For inverse requests use propose_structures; use forward verification when available for structure elucidation. "
    "The legacy generator consumes spectra and optional formula, not metadata; verification uses metadata. "
    "Do not claim validated peptide sequence generation or infer confidence from cosine. "
    + inverse_guidance if setting in {"both", "inverse"} else "")
    + EXECUTION_GUIDANCE + METADATA_GUIDANCE
))

mcp.tool()(backend.inspect_spectrum)
mcp.tool()(backend.compare_spectra)
mcp.tool()(backend.get_job_status)
if setting in {"forward", "both"}:
    mcp.tool()(backend.submit_prediction)
    mcp.tool()(rank_candidate_spectra)
    mcp.tool()(submit_candidate_verification)
if setting in {"inverse", "both"}:
    mcp.tool()(propose_structures)
    mcp.tool()(extract_spectral_peaks)
    mcp.tool()(validate_structures)


if __name__ == "__main__":
    mcp.run(transport="stdio")
