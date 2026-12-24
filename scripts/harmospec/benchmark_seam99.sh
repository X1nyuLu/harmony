#!/usr/bin/env bash
# Serial, warm H100 measurements. Preserve the original epoch77 experiments.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON:-python}
out=results/benchmark_seam99_sg14
mkdir -p "$out"
# Use the compact model checkout and retain support for historical experiment runs.
weights="${HARMONY_MODEL_DIR:-../harmony-hf}/checkpoints"
if [[ -f "$weights/harmonet.safetensors" ]]; then
    "$py" scripts/maintenance/verify_models.py
    common=(
      --device "${DEVICE:-cuda:0}" --ds harmospec-v3
      --harmonet-ckpt "$weights/harmonet.safetensors"
      --energy-ckpt "$weights/energy.safetensors" --force-ckpt "$weights/forces.safetensors"
      --Hi-ckpt "$weights/Hi.safetensors" --Hij-ckpt "$weights/Hij.safetensors"
    )
    dd="$weights/dedipole.safetensors"
    dp="$weights/depolar.safetensors"
else
    common=(
      --device "${DEVICE:-cuda:0}" --ds harmospec-v3
      --harmonet-ckpt checkpoints/harmospec-v3-eqv3-fullml-direct-force/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-18-06-17-36396b/epoch99.pth
      --energy-ckpt checkpoints/qme14s-sp/energy/equiformer_v3_l6_c128_d6/2026-07-05-06-56-ad9bf7/epoch151.pth
      --force-ckpt checkpoints/qme14s-sp/forces/equiformer_v3_l6_c128_d6/2026-06-30-11-02-cbe253/epoch185.pth
      --Hi-ckpt checkpoints/qme14s-opt/Hi/equiformer_v3_l6_c128_d6/2026-07-31-08-11-5dfeca/epoch199.pth
      --Hij-ckpt checkpoints/qme14s-opt/Hij/equiformer_v3_l6_c128_d6/2026-07-31-08-12-8652e3/epoch198.pth
    )
    dd=checkpoints/qme14s-opt/dedipole/equiformer_v3_l6_c128_d6/2026-07-31-08-08-6c2d8d/epoch197.pth
    dp=checkpoints/qme14s-opt/depolar/equiformer_v3_l6_c128_d6/2026-07-31-08-10-713173/epoch91.pth
fi
if [[ ! -e "$out/panel45/summary.json" ]]; then
    "$py" -u -m scripts.harmospec.benchmark_harmony_workflow "${common[@]}" \
        --dedipole-ckpt "$dd" --depolar-ckpt "$dp" --fail-fast \
        --timing-csv scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv \
        --sg-window 14 --sg-order 3 --output-dir "$out/panel45"
fi
"$py" -c 'from scripts.evaluation.forward_sg14 import get_timing; print("Panel seconds per molecule", get_timing(True, for_figure=False))'
if [[ ! -e "$out/full.json" ]]; then
    "$py" -u -m scripts.harmospec.build_full_ml_dataset "${common[@]}" \
        --dd-ckpt "$dd" --dp-ckpt "$dp" --batched-opt --opt-batch-size 1 \
        --benchmark-warm --benchmark-stage-b-batch-size 1 --benchmark-split test \
        --benchmark-sg-window 14 --benchmark-sg-order 3 \
        --benchmark-molecule-csv results/figure4_efficiency/stage_replacement/dft_timing_per_molecule.csv \
        --benchmark-output "$out/full.json"
fi
"$py" -c 'from scripts.evaluation.forward_sg14 import get_timing; print("Full-test seconds per molecule", get_timing(False, for_figure=False))'
"$py" -m scripts.evaluation.forward_sg14
