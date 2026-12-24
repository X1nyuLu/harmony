#!/usr/bin/env bash
# Freeze one NIST pseudo-generator pool; optionally enlarge with epoch999.
set -euo pipefail

task_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$task_repo_root"

device="cuda:0"
stage="all"
batch_size=128
output_dir="results/vib2mol_legacy_nist/pseudo805_native_cli_b10_t35_k5_v2"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device) device="$2"; shift 2 ;;
        --stage) stage="$2"; shift 2 ;;
        --batch-size) batch_size="$2"; shift 2 ;;
        --output-dir) output_dir="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash $0 [--stage all|candidates|harmony|specgnn|retrieval|ensemble|epoch999|merge|ensemble-harmony] [--device cuda:0] [--batch-size 128] [--output-dir PATH]"
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
case "$stage" in
    all|candidates|harmony|specgnn|retrieval|ensemble|epoch999|merge|ensemble-harmony) ;;
    *) echo "Invalid stage: $stage" >&2; exit 2 ;;
esac

python_bin="${HARMONY_VIB2MOL_PYTHON:-$task_repo_root/.venv-vib2mol-v1/bin/python}"
legacy_repo="$task_repo_root/../vib2mol-v1"
generator="$legacy_repo/checkpoints/nist/ir-kekule_smiles-formula/vib2mol_matching_shared_mask/2026-10-02-11-30-1fb47f/epoch805_acc68.pth"
final_generator="$legacy_repo/checkpoints/nist/ir-kekule_smiles-formula/vib2mol_matching_shared_mask/2026-10-02-11-30-1fb47f/epoch999.pth"
matcher="$legacy_repo/checkpoints/nist/ir-kekule_smiles/vib2mol_matching_shared_mask/2026-10-02-11-30-3fc87b/epoch750_recall85.pth"
harmonet="checkpoints/harmospec-legacy-nist-sdbs-joint-v1/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-24-06-34-2dbc61/epoch22.pth"
specgnn="checkpoints/harmospec-legacy-nist-sdbs-joint-v1/exp_ir-exp_raman/specgnn_original/2026-09-25-08-46-f3feea/epoch53.pth"

if [[ "$stage" == "all" || "$stage" == "candidates" ]]; then
    "$python_bin" -m vib2mol_harmony.legacy_nist_export \
        --generator-model vib2mol_matching_shared_mask \
        --generator "$generator" \
        --matcher-model vib2mol_matching_shared_mask --matcher "$matcher" \
        --split test --beam-size 10 --temperature 3.5 --topk 5 \
        --batch-size "$batch_size" \
        --device "$device" --output-dir "$output_dir/candidates"
fi

if [[ "$stage" == "all" || "$stage" == "harmony" ]]; then
    # NIST is intrinsically IR-only. The legacy clean adapter requires its
    # historical default modality flag; build_cohort removes Raman explicitly.
    "$python_bin" -m vib2mol_harmony.legacy_clean_rerank \
        --dataset nist --candidates-dir "$output_dir/candidates" \
        --harmonet-ckpt "$harmonet" \
        --harmonic-cache-dir results/vib2mol_legacy_nist/clean_joint_stage_a_cache \
        --device "$device" --output-dir "$output_dir/harmony"
fi

if [[ "$stage" == "all" || "$stage" == "specgnn" ]]; then
    "$python_bin" -m vib2mol_harmony.legacy_specgnn_rerank \
        --dataset nist --input-modality ir \
        --candidates-dir "$output_dir/candidates" \
        --specgnn-ckpt "$specgnn" --checkpoint-scope clean-heldout \
        --harmony-dir "$output_dir/harmony" \
        --batch-size 64 --device "$device" --output-dir "$output_dir/specgnn"
fi

if [[ "$stage" == "retrieval" ]]; then
    cd "$legacy_repo"
    "$python_bin" scripts/infer_retrieval.py \
        --model vib2mol_matching_shared_mask --ds nist --spectral-types ir \
        --test-model-path "$matcher" --use-formula --rerank --topk 5 \
        --rank-model-path "$matcher" --device "$device"
fi

# Ensemble is a separate stage, to retain the frozen single-checkpoint control.
# Each generator keeps at most five formula-filtered candidates; the union
# keeps all unique candidates (at most ten), without changing beam/temperature.
if [[ "$stage" == "ensemble" || "$stage" == "epoch999" ]]; then
    "$python_bin" -m vib2mol_harmony.legacy_nist_export \
        --generator-model vib2mol_matching_shared_mask \
        --generator "$final_generator" \
        --split test --beam-size 10 --temperature 3.5 --topk 5 \
        --batch-size "$batch_size" --device "$device" \
        --output-dir "$output_dir/candidates_epoch999"
fi

if [[ "$stage" == "ensemble" || "$stage" == "merge" ]]; then
    "$python_bin" -m vib2mol_harmony.legacy_sdbs_rerank merge \
        --candidates-dir "$output_dir/candidates" "$output_dir/candidates_epoch999" \
        --output-dir "$output_dir/ensemble/candidates_merged"
fi

if [[ "$stage" == "ensemble" || "$stage" == "ensemble-harmony" ]]; then
    "$python_bin" -m vib2mol_harmony.legacy_clean_rerank \
        --dataset nist --candidates-dir "$output_dir/ensemble/candidates_merged" \
        --harmonet-ckpt "$harmonet" \
        --harmonic-cache-dir results/vib2mol_legacy_nist/clean_joint_stage_a_cache \
        --device "$device" --output-dir "$output_dir/ensemble/harmony"
fi
