#!/usr/bin/env bash
# SchNetPack MD (DetaNet-MD style) + IR for one molecule.
# Usage from repo root:
#   nohup bash md/example/run_spk_ir.sh > md_runs/spk_c4h6o3/job.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

ATOMS="${ATOMS:-md_runs/qme14s_sp_test/mol0.xyz}"
WORKDIR="${WORKDIR:-md_runs/spk_c4h6o3}"
DEVICE="${DEVICE:-cuda:0}"
N_STEPS="${N_STEPS:-50000}"

E_CKPT="${E_CKPT:-checkpoints/qme14s-sp/energy/detanet_direct/2026-07-17-04-22-8ad29f/epoch163.pth}"
F_CKPT="${F_CKPT:-checkpoints/qme14s-sp/forces/detanet_direct/2026-06-30-10-15-0f9b20/epoch197.pth}"
D_CKPT="${D_CKPT:-checkpoints/qme14s-sp/dipole/detanet_direct/2026-07-17-04-25-31a5f0/epoch168.pth}"

mkdir -p "${WORKDIR}"

echo "[md-job] workdir=${WORKDIR} steps=${N_STEPS} device=${DEVICE}"

python -m md.run_md \
  --atoms "${ATOMS}" \
  --energy-ckpt "${E_CKPT}" \
  --force-ckpt  "${F_CKPT}" \
  --dipole-ckpt "${D_CKPT}" \
  --workdir "${WORKDIR}" \
  --n-steps "${N_STEPS}" \
  --temperature 300 \
  --time-step 0.5 \
  --device "${DEVICE}"

python -m md.run_spectrum \
  --hdf5 "${WORKDIR}/simulation.hdf5" \
  --mode ir \
  --resolution 4096 \
  --skip-initial 10000 \
  --molecule-idx 1 \
  --out  "${WORKDIR}/ir.npz" \
  --plot "${WORKDIR}/ir.png" \
  --xlim 500 4000

echo "[md-job] done → ${WORKDIR}/simulation.hdf5  ${WORKDIR}/ir.png"
