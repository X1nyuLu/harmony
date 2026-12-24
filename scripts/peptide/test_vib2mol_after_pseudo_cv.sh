#!/usr/bin/env bash
# Five-fold out-of-fold Raman + formula generation with native Vib2Mol-v1.
set -euo pipefail

harmony=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$harmony/../vib2mol-v1"
python="${HARMONY_VIB2MOL_PYTHON:-$harmony/.venv-vib2mol-v1/bin/python}"
out="$harmony/results/peptide_cv5_raman_formula_after_pseudo_b10"
mkdir -p "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for fold in 0 1 2 3 4; do
    ds="peptide_real_after_pseudo_cv5_v1_fold$fold"
    marker="$harmony/datasets/vib2mol-peptide-pseudo-cv5/fold$fold/$ds.best.json"
    ckpt=$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$marker")
    "$python" -u scripts/infer_lm.py \
        --model vib2mol_matching_shared_mask --ds "$ds" --split test \
        --spectral-types raman --use-formula --test-model-path "$ckpt" \
        --beam-size 10 --batch-size 4 --device "${1:-cuda:0}" | tee "$out/fold$fold.log"
done

# Each of the five frozen test splits contains 12 sequences.
awk '/^Formula Reject Sampling/ {
    folds++
    for (i = 4; i <= 7; i++) hits[i] += int(12 * $i + 0.5)
}
END {
    if (folds != 5) exit 1
    split("1 3 5 10", k)
    for (i = 1; i <= 4; i++)
        printf "Recall@%d: %d/60 (%.2f%%)\n", k[i], hits[i+3], 100 * hits[i+3] / 60
}' "$out"/fold{0,1,2,3,4}.log | tee "$out/summary.txt"
