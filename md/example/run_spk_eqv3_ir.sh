#!/usr/bin/env bash
# SchNetPack MD + IR with EquiformerV3 (qme14s-sp) as the potential / property models.
# Same molecule as detanet run: md_runs/qme14s_sp_test/mol0.xyz (C4H6O3)
#
# Usage (repo root):
#   nohup bash md/example/run_spk_eqv3_ir.sh > md_runs/spk_eqv3_c4h6o3/job.log 2>&1 &
#
# Note: EqV3 is much slower than DetaNet per step; 50k steps may take many hours on 1 GPU.

set -euo pipefail
cd "$(dirname "$0")/../.."

ATOMS="${ATOMS:-md_runs/qme14s_sp_test/mol0.xyz}"
WORKDIR="${WORKDIR:-md_runs/spk_eqv3_c4h6o3}"
DEVICE="${DEVICE:-cuda:0}"
N_STEPS="${N_STEPS:-50000}"

# Best checkpoints from training logs (val best epochs)
E_CKPT="${E_CKPT:-checkpoints/qme14s-sp/energy/equiformer_v3_l6_c128_d6/2026-07-05-06-56-ad9bf7/epoch151.pth}"
# force via autograd (closer to a true potential); swap to force_direct if preferred
F_CKPT="${F_CKPT:-checkpoints/qme14s-sp/forces/equiformer_v3_l6_c128_d6_grad/2026-07-02-08-57-20a4b3/epoch199.pth}"
D_CKPT="${D_CKPT:-checkpoints/qme14s-sp/dipole/equiformer_v3_l6_c128_d6/2026-07-03-09-41-f8f65c/epoch195.pth}"

mkdir -p "${WORKDIR}"

echo "[eqv3-md] atoms=${ATOMS}"
echo "[eqv3-md] workdir=${WORKDIR}  device=${DEVICE}  n_steps=${N_STEPS}"
echo "[eqv3-md] energy=${E_CKPT}"
echo "[eqv3-md] force =${F_CKPT}"
echo "[eqv3-md] dipole=${D_CKPT}"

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
  --frame mid \
  --out  "${WORKDIR}/ir.npz" \
  --plot "${WORKDIR}/ir.png" \
  --xlim 500 4000

echo "[eqv3-md] done → ${WORKDIR}/simulation.hdf5  ${WORKDIR}/ir.png"
