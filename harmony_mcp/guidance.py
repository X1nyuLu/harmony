"""Versioned agent-facing search policy; guidance, not a server-enforced quota."""

SEARCH_GUIDANCE_VERSION = "inverse-search-v5"

METADATA_GUIDANCE_VERSION = "metadata-semantics-v1"
METADATA_GUIDANCE = (
    "Metadata semantics (metadata-semantics-v1): unknown means unreported or unspecified; "
    "none means explicitly no matrix/medium. These are distinct model inputs, not synonyms. "
    "Use none only for matrix_high/matrix_low, never for sample_phase or preparation. "
    "An omitted categorical field remains unknown; do not replace missing values with none. "
    "Examples: 'solid powder' -> sample_phase=solid, preparation=powder, both matrices=unknown. "
    "'solid powder with no added matrix' -> sample_phase=solid, preparation=powder, "
    "both matrices=none. 'film' alone -> preparation=film, phase and matrices=unknown. "
    "'KBr pellet' -> preparation=kbr_disc, both matrices=kbr, phase=unknown unless stated. "
    "'solution in CCl4' -> preparation=solution_cell, both matrices=ccl4; "
    "leave sample_phase unknown unless explicitly supplied. matrix_boundary_cm1 remains null "
    "unless a frequency-dependent medium boundary is supplied. Apply conditions separately "
    "to IR and Raman; never copy one modality's conditions to the other without evidence. "
    "Do not infer metadata from hidden dataset conventions or change unknown to none to "
    "improve spectral similarity. If conditions conflict, ask for clarification; if unavailable, "
    "leave disputed fields unknown and disclose the ambiguity. Report the actual conditions used. "
)

EXECUTION_GUIDANCE = (
    "Execution guidance (runtime-v2): Use get_job_status(wait_seconds=20, compact=True) "
    "for pending jobs instead of rapid repeated polls. Reuse returned artifacts and scores; "
    "submit only newly added candidates for verification in later search rounds, then merge "
    "scores only when observed spectra, metadata and scoring protocol are identical. "
    "Metadata is optionally keyed by ir/raman, with separate objects for each modality. "
    "sample_phase: unknown, gas, liquid, solid (solution is not a phase label). "
    "preparation: unknown, neat, gas_cell, film, powder, kbr_disc, ki_disc, nujol_mull, "
    "split_mull, solution_cell. Translate KBr pellet to kbr_disc, thin film to film, "
    "and solution cell to solution_cell. Do not infer sample_phase from preparation. "
    "matrix_high/matrix_low: unknown, none, kbr, ki, nujol, fluorolube, ccl4, cs2, "
    "water, organic_solvent, n2, other. For one explicitly supplied medium use the same "
    "value for both matrix fields; matrix_boundary_cm1 is null unless a split is supplied. "
    "none means explicitly no medium; unknown means unrecorded. Do not invent missing conditions. "
)

INVERSE_SEARCH_GUIDANCE_V2 = (
    "Inverse search guidance (inverse-search-v2): For open-ended structure elucidation, "
    "start with the supplied spectra and formula, using beam_size=10 and temperature=3.5. "
    "When forward tools are available, verify plausible candidates against all supplied modalities "
    "using each modality's actual metadata. Do not treat generation order as verification. "
    "If there are zero or very few valid candidates, or forward evidence does not distinguish "
    "the leading candidates, consider expanding the pool: increase beam_size up to 40 or change "
    "temperature within (0,10]. max_length is limited to 8–256; change it for truncation, "
    "not using knowledge of the true target. The generator uses fixed seed 624; identical "
    "successful requests generally repeat candidates, and changing temperature is not random sampling. "
    "Merge candidates across calls, deduplicating by full InChIKey when returned; preserve the "
    "originating job, beam rank and search settings. Do not claim SMILES-string deduplication "
    "is chemical identity deduplication. You may propose chemically plausible alternatives "
    "yourself; clearly label them agent-proposed rather than Vib2Mol-generated. "
    "Generator outputs are formula-filtered when a formula is supplied, but candidate verification "
    "does NOT check molecular formula. Independently verify "
    "agent-proposed candidates' validity and formula using validate_structures with the supplied formula; "
    "if unavailable, mark formula/identity as unverified and exclude them from the final "
    "formula-confirmed candidate list. Never claim a formula check merely from spectral agreement. "
    "Keep observed spectra, modality selection, metadata and scoring protocol fixed across all "
    "candidates and rounds. Reuse existing predictions; verification accepts 1–20 SMILES per call, "
    "which is a per-call limit, not a search budget. Follow any explicit user/benchmark budget. "
    "If none is supplied, use conservative advisory limits of three generation attempts and "
    "20 total distinct candidates submitted for forward verification, including agent-proposed ones. "
    "These are agent-side limits, not server-enforced. Count rejected generation calls too. "
    "Stop at the budget, after two successive changed-setting rounds add no new valid candidates, "
    "or when further search is not justified by the evidence; do not exhaust the budget mechanically. "
    "Report effective candidate count, sources, attempts, failures, score gaps and unresolved "
    "ambiguity. Neither stable ranking nor a cosine threshold certifies molecular identity. "
    "For a user-supplied fixed candidate comparison, do not enlarge the pool unless authorized. "
    "Before abstaining because generation found no valid candidates, use extract_spectral_peaks "
    "on each supplied modality and reason independently from the formula, unsaturation and "
    "measured features. Propose up to five chemically plausible alternatives within the remaining "
    "20 total distinct candidate budget; validate_structures must confirm their eligibility "
    "before forward verification. A generator failure is not a failure of all structure inference. "
    "Use the same fallback for inadequate candidate coverage when justified, not merely to fill "
    "the budget. Label independently proposed candidates and preserve their source. "
    "Do not treat missing peaks in the truncated peak list as proof of absent functional groups. "
    "With valid plausible candidates and weak evidence, report a tentative first choice with "
    "uncertainty; if no defensible candidate remains, abstention is still allowed. Never invent "
    "a structure solely to avoid abstaining or override the supplied formula. "
)

INVERSE_SEARCH_GUIDANCE_V3 = (
    INVERSE_SEARCH_GUIDANCE_V2.replace("inverse-search-v2", "inverse-search-v3", 1)
    + "For explicitly charged formulas, retain the charge suffix in generation and "
    "validation. A charged candidate is eligible only when validate_structures "
    "confirms the exact supplied formula including charge. The legacy generator "
    "may return no charged candidates; use the same independent proposal fallback "
    "and disclose its source rather than silently neutralizing the formula. "
)

INVERSE_SEARCH_GUIDANCE_V4 = (
    INVERSE_SEARCH_GUIDANCE_V3.replace("inverse-search-v3", "inverse-search-v4", 1)
    .replace("using beam_size=10 and temperature=3.5.",
             'using generator="best", beam_size=10 and temperature=3.5.')
    .replace("consider expanding the pool: increase beam_size up to 40 or change ",
             'consider expanding the pool: first call generator="final" with the same '
             'observations, formula, beam_size and temperature; then consider increasing '
             'beam_size up to 40 or changing ')
    + 'Generator guidance: best is the validation-selected pseudo-pretrained epoch590; '
    'final is epoch999 from the same training run. These are two checkpoint snapshots, '
    'not independently trained models. Changing generator counts as a generation attempt '
    'within the existing three-attempt budget. Do not automatically ensemble for a fixed '
    'candidate request or exhaust the budget. Merge the full InChIKeys from both jobs, '
    'preserve generator, checkpoint hash and beam provenance, and verify only new candidates '
    'under identical metadata and measured modalities. Forward outputs use SG(window=7, '
    'order=3); observed spectra are not SG-smoothed. Do not change SG or metadata to improve ranks. '
)


INVERSE_SEARCH_GUIDANCE = INVERSE_SEARCH_GUIDANCE_V4.replace(
    "inverse-search-v4", SEARCH_GUIDANCE_VERSION, 1).replace("SG(window=7,", "SG(window=14,")


def guidance_for_version(version):
    if version == "inverse-search-v2":
        return INVERSE_SEARCH_GUIDANCE_V2
    if version == "inverse-search-v3":
        return INVERSE_SEARCH_GUIDANCE_V3
    if version == "inverse-search-v4":
        return INVERSE_SEARCH_GUIDANCE_V4
    if version == SEARCH_GUIDANCE_VERSION:
        return INVERSE_SEARCH_GUIDANCE
    raise ValueError(f"Unsupported inverse search guidance version: {version}")
