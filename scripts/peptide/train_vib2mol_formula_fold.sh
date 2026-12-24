#!/usr/bin/env bash
# Run one experimental Raman + formula fold with the native Vib2Mol-v1 trainer.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[0-4]$ ]]; then
  echo "Usage: bash $0 FOLD [DEVICE]  (FOLD: 0–4, default DEVICE: cuda:0)" >&2
  exit 2
fi

harmony=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$harmony/../vib2mol-v1"
ds="peptide_raman_cv5_v1_fold$1"
device=${2:-cuda:0}
source_dir="$harmony/datasets/vib2mol-peptide-cv5/$ds"
dest="datasets/vibench/$ds"
model=vib2mol_matching_shared_mask
task=raman-kekule_smiles-formula
base="checkpoints/vbmols_pseudo_both/ir-raman-kekule_smiles-formula/$model/2026-09-28-02-36-8b58e2/epoch965_acc85.pth"
for path in "$base" "$source_dir/${ds}_train.lmdb" "$source_dir/${ds}_eval.lmdb"; do
  [[ -r "$path" ]] || { echo "Missing training input: $path" >&2; exit 1; }
done
if [[ ! -e "$dest" && ! -L "$dest" ]]; then
  ln -s "$source_dir" "$dest"
fi
[[ "$dest" -ef "$source_dir" ]] || { echo "Unexpected dataset at $dest" >&2; exit 1; }

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
# The native CLI can catch training exceptions and still exit with status zero.
run_dir="checkpoints/$ds/$task/$model"
marker=$(mktemp)
trap 'rm -f "$marker"' EXIT
"${HARMONY_VIB2MOL_PYTHON:-$harmony/.venv-vib2mol-v1/bin/python}" -u main.py \
  --train --launch spt --model "$model" --ds "$ds" --task "$task" \
  --base-model-path "$base" --epoch 200 --batch-size 8 --lr 5e-6 \
  --mask-prob 0.45 --smiles-augment --num-workers 0 --seed 624 --device "$device"
final=$(find "$run_dir" -name epoch199.pth -newer "$marker" -print -quit)
[[ -n "$final" ]] || { echo "Fold $1 did not produce its final checkpoint" >&2; exit 1; }
echo "Completed fold $1: $final"
