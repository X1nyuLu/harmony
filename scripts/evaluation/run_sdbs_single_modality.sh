#!/usr/bin/env bash
# Fixed IR/Raman + formula generation, optional pool enlargement, HARMONY reranking.
set -euo pipefail

if [[ "${1:-}" != "ir" && "${1:-}" != "raman" ]]; then
    echo "Usage: bash scripts/evaluation/run_sdbs_single_modality.sh {ir|raman}"
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
MODALITY="$1"
PYTHON="${HARMONY_VIB2MOL_PYTHON:-.venv-vib2mol-v1/bin/python}"
TEST_ROOT="results/vib2mol_legacy_sdbs/pseudo590_999_${MODALITY}_only_sg14_v1"
GENERATOR_RUN="$PWD/../vib2mol-v1/checkpoints/sdbs/ir-raman-kekule_smiles-formula/vib2mol_matching_shared_mask/2026-10-02-04-52-530e83"
HARMONET="checkpoints/harmospec-legacy-nist-sdbs-joint-v1/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-24-06-34-2dbc61/epoch22.pth"
CACHE="results/vib2mol_legacy_sdbs/harmony_rerank_epoch68/harmonic_cache"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

for CHECKPOINT in epoch590_acc76 epoch999; do
    CANDIDATES="$TEST_ROOT/$CHECKPOINT/candidates"
    if [[ -f "$CANDIDATES/manifest.json" ]]; then
        "$PYTHON" - "$CANDIDATES/manifest.json" "$MODALITY" "$GENERATOR_RUN/$CHECKPOINT.pth" <<'PY'
import json
from pathlib import Path
import sys
manifest = json.loads(Path(sys.argv[1]).read_text())
expected = {"input_modality": sys.argv[2], "beam_size": 10, "batch_size": 32,
            "temperature": 3.5, "rerank_topk": 5, "full_cohort": True,
            "generator_model": "vib2mol_matching_shared_mask"}
if any(manifest.get(k) != v for k,v in expected.items()):
    raise ValueError("Existing candidate export uses different settings; use a new directory")
if Path(manifest["generator_checkpoint"]).resolve() != Path(sys.argv[3]).resolve():
    raise ValueError("Existing export uses a different generator")
print(f"Reuse completed candidate export: {Path(sys.argv[1]).parent}")
PY
    else
        "$PYTHON" -m vib2mol_harmony.legacy_sdbs_rerank export \
            --generator-model vib2mol_matching_shared_mask \
            --generator "$GENERATOR_RUN/$CHECKPOINT.pth" \
            --split test --input-modality "$MODALITY" \
            --beam-size 10 --temperature 3.5 --batch-size 32 --topk 5 \
            --skip-matching --device cuda:0 --output-dir "$CANDIDATES"
    fi
done

if [[ ! -f "$TEST_ROOT/ensemble/candidates/manifest.json" ]]; then
    "$PYTHON" -m vib2mol_harmony.legacy_sdbs_rerank merge \
        --candidates-dir "$TEST_ROOT/epoch590_acc76/candidates" "$TEST_ROOT/epoch999/candidates" \
        --output-dir "$TEST_ROOT/ensemble/candidates"
fi

for ARM in epoch590_acc76 ensemble; do
    # The native command validates manifests and reuses per-record scores on
    # reruns, so completed IR results do not require new forward predictions.
    "$PYTHON" -m vib2mol_harmony.legacy_clean_rerank \
        --dataset sdbs --input-modality "$MODALITY" \
        --candidates-dir "$TEST_ROOT/$ARM/candidates" \
        --harmonet-ckpt "$HARMONET" --harmonic-cache-dir "$CACHE" \
        --sg-window 14 --sg-order 3 --device cuda:0 \
        --output-dir "$TEST_ROOT/$ARM/harmony"
done
