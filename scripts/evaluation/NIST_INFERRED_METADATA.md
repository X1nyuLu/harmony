# NIST: IR + formula + inferred measurement conditions

Run these examples from the repository root in the scientific environment.
They depend on the original benchmark inputs, model checkpoints and previous
results. The two Codex batch commands send task inputs to the configured model
service and may incur charges. Set `HARMONY_AGENT_MODEL` to the exact model ID
for the run. The model must match the value stored in the selection for resume.

The frozen benchmark is
`results/harmony_agent_nist_inverse1215_inferred_en_v1`.
It retains all 1,215 original records, including 17 multi-component records.
Exactly 891 questions receive inferred conditions; 324 retain the original
unknown-condition wording. Task IDs/order, formulas, IR bytes and reference
structures do not change. No inference/retraining or paid agent calls are
needed to prepare it.

Recovery used reference molecular identities and experimental spectral
similarity. These are **retrospective inferred annotations**, not independently
verified acquisition labels. Do not describe this as a prospective blind
metadata-recovery experiment, or as equivalent provenance quality to SDBS.
All compared methods must receive the same annotations. Agent inputs contain
only natural-language condition descriptions, never the recovery candidate
structures, IDs, cosine scores or private reference answers.

The MCP API takes the five scientific condition values. Its current model-side
inference-confidence flags are not configurable: inferred annotation provenance
is recorded in the question/manifests. Fixed reranking deliberately uses the
same value-only payload instead of introducing different model-side flags.

## Mandatory consistency audit

Before launching or comparing runs, execute:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.evaluation.audit_nist_metadata
```

This checks all 1,215 frozen question/input hashes and condition descriptions,
both run selections, and the actual fixed-model inputs on 1,198 shared records.
For completed MCP tasks it also checks each forward tool's submitted arguments
and the saved worker request, including the observed IR hash. Wrong phase,
unknown/none substitutions, swapped high/low media and altered boundaries fail
the audit. Pending tasks and not-yet-produced fixed results are explicitly
reported, not claimed to have passed end-to-end evaluation.

Before publishing a complete three-way comparison, require completion and the
new inferred-condition fixed outputs:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m scripts.evaluation.audit_nist_metadata \
  --require-fixed-results --require-complete
```

The audit writes `results/nist_metadata_consistency_v1/report.json` and exits
nonzero on any inconsistency. It launches no model/paid calls and never changes
the task statuses. It verifies supplied conditions and actual scientific tool
parameters, not an LLM's inaccessible internal interpretation. A metadata
protocol violation must not silently be combined with compliant results.

## Prepared runs and preservation

New run folders:

- `results/codex_nist_inverse_en_full1215_inferred_no_mcp_v1`
- `results/codex_nist_inverse_en_full1215_inferred_mcp_v1`

Completed answers were reused only where question and spectrum hashes were
identical. All 891 revised prompts must be answered again. Unfinished or failed
tasks were not copied as completed. Old run folders remain intact. Reused
statuses include `reused_from`; do not count their historical token/time costs
as new paid calls.

Use a separate output directory for each experiment. Do not launch concurrent
copies of the same output run.

## Pure Codex (CPU/network host)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m harmony_mcp.codex_batch \
  --resume --workers 4 \
  --output results/codex_nist_inverse_en_full1215_inferred_no_mcp_v1
```

## Codex + MCP (GPU/network host)

Do not inherit SDBS/peptide generators. Explicitly select the same NIST
epoch805/epoch999 pair and joint Stage-B checkpoint as the unknown-only run.

```bash
export HARMONY_DEPLOYMENT_CONFIG="$PWD/harmony_mcp/deployment.json"
NIST_GENERATOR_RUN="$PWD/../vib2mol-v1/checkpoints/nist/ir-kekule_smiles-formula/vib2mol_matching_shared_mask/2026-10-02-11-30-1fb47f"
export HARMONY_VIB2MOL_CKPT="$NIST_GENERATOR_RUN/epoch805_acc68.pth"
export HARMONY_VIB2MOL_FINAL_CKPT="$NIST_GENERATOR_RUN/epoch999.pth"
export HARMONY_HARMONET_CKPT="$PWD/checkpoints/harmospec-legacy-nist-sdbs-joint-v1/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-24-06-34-2dbc61/epoch22.pth"
export HARMONY_METADATA_DIR="$PWD/datasets/harmospec-legacy-nist-sdbs-joint-v1"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m harmony_mcp.codex_batch \
  --resume --mcp-only --workers 2 \
  --output results/codex_nist_inverse_en_full1215_inferred_mcp_v1
```

Add `--check-only` for configuration validation without starting tasks.

## Fixed reranking (GPU host)

Candidate generation and formula filtering do not depend on metadata, so reuse
the existing best805 pool and best805/final999 merged pool. Recompute Stage-B
spectra/ranks in **new output directories** using SG(14,3). Reuse only signed
Stage-A harmonic caches, never old unknown-conditioned predicted spectra or
record ranking caches.

```bash
NIST_BASE="results/vib2mol_legacy_nist/pseudo805_b10_t35_k5_v1"
NIST_HARMONET="checkpoints/harmospec-legacy-nist-sdbs-joint-v1/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-24-06-34-2dbc61/epoch22.pth"

for POOL in candidates ensemble/candidates_merged; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "${HARMONY_VIB2MOL_PYTHON:-.venv-vib2mol-v1/bin/python}" -m vib2mol_harmony.legacy_clean_rerank \
    --dataset nist \
    --candidates-dir "$NIST_BASE/$POOL" \
    --nist-metadata-sidecar datasets/legacy-nist-vib2mol-v1/metadata/test.jsonl \
    --harmonet-ckpt "$NIST_HARMONET" \
    --harmonic-cache-dir results/vib2mol_legacy_nist/clean_joint_stage_a_cache \
    --sg-window 14 --sg-order 3 --device cuda:0 \
    --output-dir "$NIST_BASE/$POOL/harmony_inferred_sg14_v1" || break
done
```

The legacy fixed evaluator still covers only the 1,198 single-component
records. Report that denominator, compare agent results on the same cohort,
and separately report full-1,215 agent performance. Inferred annotations do
not solve the fixed pipeline's multi-component support limitation.

## Reproduce preparation (new output directories only)

```bash
python -m scripts.evaluation.build_nist_metadata_benchmark

python -m scripts.evaluation.expand_codex_batch \
  --source-run results/codex_nist_inverse_en_full1215_no_mcp_v1 \
  --selection results/harmony_agent_nist_inverse1215_inferred_en_v1/selection.json \
  --reuse-unchanged-only \
  --output results/codex_nist_inverse_en_full1215_inferred_no_mcp_v1

python -m scripts.evaluation.expand_codex_batch \
  --source-run results/codex_nist_inverse_en_full1215_mcp_v1 \
  --selection results/harmony_agent_nist_inverse1215_inferred_en_v1/selection.json \
  --reuse-unchanged-only \
  --output results/codex_nist_inverse_en_full1215_inferred_mcp_v1
```

These commands refuse existing output directories. After preparation, use
`codex_batch --resume`, not the preparation commands again. For future audits,
break down results by recovered vs unresolved conditions as well as the
unchanged primary reference-aware E/Z and secondary full-InChIKey identities.
