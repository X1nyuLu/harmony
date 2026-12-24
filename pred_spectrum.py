#!/usr/bin/env python3
"""
pred_spectrum.py
================
Load trained EquiformerV3 checkpoints for Hi, Hij, dedipole, depolar,
predict harmonic IR/Raman spectra for molecules in a dataset.

Pipeline (per molecule):
  Hi/Hij (irreps) → Irreps2Cartesian → (N,3,3) / (E,3,3)
  dedipole (irreps) → Irreps2Cartesian → (N,3,3)
  depolar (irreps) → Irreps2Cartesian → (N,3,3,3)

  Hi + Hij + masses → hessfreq → frequencies, normal modes
  dedipole + modes → chain_rule_ir → IR intensities
  depolar + modes → chain_rule_raman → raman tensor → raman activity
  raman activity + freq → get_raman_intensity → Raman intensities
  Lorenz_broadening → smooth IR / Raman stick spectra

Usage:
    python pred_spectrum.py \
        --Hi-ckpt   checkpoints/qme14s-sp/Hi/equiformer_v3_l6_c128_d6/.../latest.pth \
        --Hij-ckpt  checkpoints/qme14s-sp/Hij/equiformer_v3_l6_c128_d6/.../latest.pth \
        --dd-ckpt   checkpoints/qme14s-sp/dedipole/equiformer_v3_l6_c128_d6/.../latest.pth \
        --dp-ckpt   checkpoints/qme14s-sp/depolar/equiformer_v3_l6_c128_d6/.../latest.pth \
        --ds qme14s-sp --split test --batch-size 16 --save-dir results/

    python pred_spectrum.py \
        --Hi-ckpt   .../Hi/.../epoch194.pth \
        --Hij-ckpt  .../Hij/.../epoch255.pth \
        --dd-ckpt   .../dedipole/.../epoch260.pth \
        --dp-ckpt   .../depolar/.../epoch290.pth \
        --ds qm9s --split test --batch-size 64 --save-dir results/
"""

import argparse, json, os, sys, torch
import numpy as np
from tqdm import tqdm
from torch_geometric.loader import DataLoader
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import cosine

sys.path.insert(0, os.path.dirname(__file__))

import models
from utils.dataloader import QM9SDataset, QMe14SDataset
from models.constant import atom_masses

from e3nn.io import CartesianTensor
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════
#  Physical constants  (from models.constant + hand‑verified values)
# ═══════════════════════════════════════════════════════════════════

cm_hz   = 2.99792458e10          # cm⁻¹ → Hz
hp      = 6.62607015e-34         # Planck constant (J·s)
c       = 2.99792458e10          # speed of light (cm/s)
Kb      = 1.380649e-23           # Boltzmann constant (J/K)
A_m     = 1e-10                  # Å → m
ev_joule = 1.6021766208e-19
amu_kg  = 1.660539040e-27
hess_t  = ev_joule / ((A_m**2) * amu_kg)   # eV/(amu·Å²) → SI
ir_coff = 42.2561                           # (D²/Å²·Amu → KM/Mol)
raman_coff = 0.021958718449                 # (Bohr⁶/Å²/Amu → Å⁴/Amu)


# ═══════════════════════════════════════════════════════════════════
#  Irreps → Cartesian converter
# ═══════════════════════════════════════════════════════════════════

class Irreps2Cartesian(nn.Module):
    """SO(3) irreps → Cartesian tensor converter (rank ≤ 3)."""

    def __init__(self):
        super().__init__()
        for key, formula in [
            ("l2",  "ij"),              # 1×0e+1×1o+1×2e → 3×3
            ("l2s", "ij=ji"),           # 1×0e+1×2e       → 3×3 sym
            ("l3",  "ijk=ikj"),         # 2×1o+1×2e+1×3o → 3×3×3  j↔k
            ("l3s", "ijk=jik=ikj"),     # 1×1o+1×2e+1×3o → 3×3×3 fully sym
        ]:
            ct = CartesianTensor(formula)
            self.register_buffer(f"cob_{key}", ct.reduced_tensor_products().change_of_basis)

    def forward(self, irreps, l, symmetric=True):
        if l <= 1:
            return irreps
        if l == 2:
            cob = self.cob_l2s if symmetric else self.cob_l2
            if symmetric:
                irreps = torch.cat([irreps.narrow(1, 0, 1),
                                    irreps.narrow(1, 4, 5)], dim=1)
            return torch.einsum("ni,ijk->njk", irreps, cob)
        if l == 3:
            cob = self.cob_l3s if symmetric else self.cob_l3
            if symmetric:
                irreps = torch.cat([irreps.narrow(1, 0, 3),
                                    irreps.narrow(1, 11, 7)], dim=1)
            return torch.einsum("ni,ijkl->njkl", irreps, cob)
        raise ValueError(f"Unsupported l={l}")


# ═══════════════════════════════════════════════════════════════════
#  Physics pipeline  (hand‑verified from reference notebook)
# ═══════════════════════════════════════════════════════════════════

def l3convert(x: torch.Tensor) -> torch.Tensor:
    """(N, 3, 6) upper‑triangular packed → (N, 3, 3, 3) full Cartesian."""
    if x.shape[-1] == 6:
        res = torch.zeros(len(x), 3, 3, 3, dtype=x.dtype, device=x.device)
        row_id, col_id = torch.tril_indices(3, 3)
        res[:, :, row_id, col_id] = x
        res = res + torch.triu(res.permute(0, 1, 3, 2), diagonal=1)
        return res
    elif x.shape[-1] == 3:
        return x
    raise ValueError(f"invalid last dim for l3 tensor: {x.shape[-1]}")


def assemble_cartesian_hessian(Hi, Hij, edge_index):
    """Assemble and symmetrize a dense Cartesian Hessian from atom/edge blocks."""
    n_atoms = Hi.shape[0]
    source, target = edge_index
    diagonal = torch.arange(n_atoms, device=Hi.device)
    hessian = torch.zeros(
        n_atoms, 3, n_atoms, 3, dtype=Hi.dtype, device=Hi.device
    )
    hessian[target, :, source, :] = Hij
    hessian[diagonal, :, diagonal, :] = Hi
    hessian = hessian.reshape(3 * n_atoms, 3 * n_atoms)
    return 0.5 * (hessian + hessian.T)


def hessfreq(Hi, Hij, edge_index, masses, positions=None, normal=False,
             linear=False, scale=0.965):
    """DetaNet-compatible Hessian-to-normal-mode conversion.

    Returns
    -------
    freq  : (K,)        frequencies in cm⁻¹
    modes : (K, N, 3)   normal mode displacement vectors

    Notes
    -----
    This is the production/data-generation convention used by the original
    DetaNet spectrum simulator: diagonalise the complete mass-weighted
    Hessian, discard the first five modes for a linear molecule or the first
    six otherwise, and then apply the frequency scale (0.965 by default).

    ``positions`` is accepted so all spectrum-generation call sites share one
    interface, but it is intentionally unused here.  Physical Hessian
    validation must instead call ``physical_validation.hessian_utils`` where
    translations/rotations are projected geometrically and no empirical
    frequency scale is applied.
    """
    hessian = assemble_cartesian_hessian(Hi, Hij, edge_index)

    inv_sqrt_mass = masses.to(
        device=hessian.device, dtype=hessian.dtype
    ).pow(-0.5).repeat_interleave(3)
    mass_weighted = hessian * (
        inv_sqrt_mass[:, None] * inv_sqrt_mass[None, :]
    )
    eigenvalues, eigenvectors = torch.linalg.eigh(mass_weighted)
    eigenvalues = eigenvalues * hess_t
    freq = torch.sqrt(eigenvalues) / (2 * torch.pi * cm_hz)
    p = -eigenvectors.T * inv_sqrt_mass
    if normal and len(p):
        p = p / torch.linalg.vector_norm(p, dim=1)[:, None]
    p = p.reshape(len(freq), -1, 3)
    if scale is not None:
        freq = freq * scale
    rigid_modes = 5 if linear else 6
    return freq[rigid_modes:], p[rigid_modes:]


def chain_rule_ir(dd, modes):
    """IR intensities via chain rule.

    Parameters
    ----------
    dd    : (N, 3, 3)   dipole derivative ∂μ/∂R  (Cartesian)
    modes : (K, N, 3)   normal modes

    Returns
    -------
    ir_int : (K,)    IR intensities (KM/Mol)
    """
    irs = (modes[..., None] * dd[None, :, :, :]).reshape(modes.shape[0], -1, 3)
    irxyz = irs.sum(dim=1)
    return (irxyz.norm(dim=-1) ** 2) * ir_coff


def chain_rule_raman(dp, modes):
    """Raman tensor via chain rule.

    Parameters
    ----------
    dp    : (N, 3, 3, 3)   polarisability derivative ∂α/∂R  (Cartesian)
    modes : (K, N, 3)      normal modes

    Returns
    -------
    raman_tensor : (K, 3, 3)   Raman tensor per mode
    """
    return torch.einsum('mak,akij->mij', modes, dp)


def get_raman_act(raman_tensor):
    """Raman activity from Raman tensor: 45·α² + 7·γ²

    Parameters
    ----------
    raman_tensor : (K, 3, 3)

    Returns
    -------
    activity : (K,)   Raman activity  (Å⁴/amu)
    """
    trace = torch.einsum('mii->m', raman_tensor)
    alpha = trace / 3.0
    trace_sq = torch.einsum('mij,mji->m', raman_tensor, raman_tensor)
    gamma_sq = 1.5 * trace_sq - 0.5 * (trace ** 2)
    return (45 * (alpha ** 2) + 7 * gamma_sq) * raman_coff


def get_raman_intensity(freq, raman_act, temp=298, init_wl=532):
    """Raman intensity from activity, frequency, temperature, incident laser wavelength.

    Uses float64 internally for numerical stability.
    """
    init_freq_si = cm_hz / (init_wl * 1e-7)
    freq_si = freq.to(torch.float64) * cm_hz
    act_si = raman_act.to(torch.float64) * (A_m ** 4) / 45
    last = 1 / (1 - torch.exp(-hp * c * freq_si / (Kb * temp)))
    dv = ((init_freq_si - freq_si) ** 4) / freq_si
    return (act_si * dv * last).float()


def lorenz_broadening(freqs, intensities, x_axis, sigma=12.0):
    """Lorentzian broadening.

    Parameters
    ----------
    freqs       : (K,)    stick positions (cm⁻¹)
    intensities : (K,)    stick intensities
    x_axis      : (M,)    output frequency axis
    sigma       : float   FWHM (cm⁻¹)

    Returns
    -------
    spectrum : (M,)
    """
    lx = freqs[:, None] - x_axis[None, :]
    ly = (sigma / (2 * torch.pi)) / (lx ** 2 + 0.25 * (sigma ** 2))
    return (intensities[:, None] * ly).sum(dim=0)


# ═══════════════════════════════════════════════════════════════════
#  Spectrum comparison metrics
# ═══════════════════════════════════════════════════════════════════

def compute_spectrum_from_tensors(Hi_cart, Hij_cart, dd_cart, dp_cart,
                                    edge_index, masses, x_axis,
                                    scale=0.965, ir_sigma=20.0, sigma=12.0,
                                    positions=None, raman_wavelength=532.0):
    """Run the full physics pipeline on Cartesian tensors → broadened spectra.

    Returns dict with keys: ir_spectrum, raman_activity_spectrum,
    raman_intensity_spectrum, freq (or None if failed).
    """
    try:
        freq, modes = hessfreq(
            Hi_cart, Hij_cart, edge_index, masses,
            positions=positions, scale=scale,
        )
        valid = freq > 0
        freq = freq[valid]
        modes = modes[valid]
        if len(freq) == 0:
            return None
        ir_int = chain_rule_ir(dd_cart, modes)
        ir_spec = lorenz_broadening(freq.cpu(), ir_int.cpu(), x_axis, sigma=ir_sigma)
        result = {'freq': freq.cpu(), 'ir_spectrum': ir_spec}

        if dp_cart is not None:
            raman_tensor = chain_rule_raman(dp_cart, modes)
            raman_act = get_raman_act(raman_tensor)
            ra_spec = lorenz_broadening(freq.cpu(), raman_act.cpu(), x_axis, sigma=sigma)
            raman_int = get_raman_intensity(
                freq, raman_act, init_wl=raman_wavelength)
            ri_spec = lorenz_broadening(freq.cpu(), raman_int.cpu(), x_axis, sigma=sigma)
            result['raman_activity_spectrum'] = ra_spec
            result['raman_intensity_spectrum'] = ri_spec
        return result
    except Exception:
        return None


def spectrum_similarity_metrics(spec_a, spec_b):
    """Compute similarity metrics between two broadened spectra.

    Parameters
    ----------
    spec_a, spec_b : (M,) numpy arrays

    Returns
    -------
    dict with cosine, pearson_r, pearson_p, rmse, sid
    """
    a = np.asarray(spec_a, dtype=np.float64)
    b = np.asarray(spec_b, dtype=np.float64)

    # Handle zero vectors to avoid division by zero
    anorm = np.linalg.norm(a)
    bnorm = np.linalg.norm(b)

    if anorm < 1e-12 and bnorm < 1e-12:
        cos_sim = 1.0   # both zero → perfect match
    elif anorm < 1e-12 or bnorm < 1e-12:
        cos_sim = 0.0   # one zero, one not → completely different
    else:
        cos_sim = 1.0 - cosine(a, b)

    # Pearson
    if np.std(a) < 1e-12 and np.std(b) < 1e-12:
        pear_r, pear_p = 1.0, 0.0
    elif np.std(a) < 1e-12 or np.std(b) < 1e-12:
        pear_r, pear_p = 0.0, 1.0
    else:
        pear_r, pear_p = pearsonr(a, b)

    # RMSE
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))

    # SID (Spectral Information Divergence)
    eps = 1e-10
    p = (a + eps) / (a.sum() + eps * len(a))
    q = (b + eps) / (b.sum() + eps * len(b))
    sid = float(np.sum(p * np.log(p / q) + q * np.log(q / p)))

    return {
        'cosine': float(cos_sim),
        'pearson_r': float(pear_r),
        'pearson_p': float(pear_p),
        'rmse': rmse,
        'sid': sid,
    }


# ═══════════════════════════════════════════════════════════════════

def load_model(ckpt_path, task, device):
    """Load EquiformerV3 checkpoint, return eval‑mode model."""
    from utils.checkpoints import checkpoint_info, load_weights
    info = checkpoint_info(ckpt_path)
    model_name = info.get("model_name") or str(ckpt_path).split("/")[-3]
    model = models.build_model(model_name, task=task).to(device)
    state = load_weights(ckpt_path, device, task=task, model_name=model_name)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=bool(info))
    if missing:
        print(f"  ⚠ missing keys ({len(missing)}): {missing[:4]}")
    if unexpected:
        print(f"  ⚠ unexpected keys ({len(unexpected)}): {unexpected[:4]}")
    model.eval()
    return model


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser("Predict harmonic spectra from EquiformerV3")
    parser.add_argument("--Hi-ckpt",  required=True, help="Checkpoint for Hi")
    parser.add_argument("--Hij-ckpt", required=True, help="Checkpoint for Hij")
    parser.add_argument("--dd-ckpt",  required=True, help="Checkpoint for dedipole")
    parser.add_argument("--dp-ckpt",  default=None, help="Checkpoint for depolar (optional ⇒ Raman)")
    parser.add_argument("--ds",       default="qme14s-sp", help="Dataset name")
    parser.add_argument("--split",    default="test", help="Split: train / val / test")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Inference batch size (may need to reduce for depolar / large molecules)")
    parser.add_argument("--device",   default="cuda:0")
    parser.add_argument("--scale",    type=float, default=0.965,
                        help="Frequency scaling factor (default 0.965)")
    parser.add_argument("--sigma",    type=float, default=12.0,
                        help="Lorentzian FWHM in cm⁻¹ (default 12)")
    parser.add_argument("--ir-sigma", type=float, default=20.0,
                        help="IR broadening sigma (default 20, wider than Raman)")
    parser.add_argument("--raman-wavelength", type=float, default=532.0,
                        help="Raman excitation wavelength in nm (default 532)")
    parser.add_argument("--save-dir", default="results")
    parser.add_argument("--compare", action="store_true",
                        help="Also compute spectra from DFT labels and compare (cosine, Pearson, RMSE, SID)")
    parser.add_argument("--compare-prefix", default="dft_vs_pred",
                        help="Prefix for comparison output files")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    # ── Load models ────────────────────────────────────────────────
    print("Loading models…")
    models_dict = {
        'Hi':       load_model(args.Hi_ckpt,  'Hi',       device),
        'Hij':      load_model(args.Hij_ckpt, 'Hij',      device),
        'dedipole': load_model(args.dd_ckpt,  'dedipole', device),
    }
    if args.dp_ckpt:
        models_dict['depolar'] = load_model(args.dp_ckpt, 'depolar', device)
    has_raman = 'depolar' in models_dict
    print(f"  → {len(models_dict)} model(s) on {device}"
          f"{' (Raman ON)' if has_raman else ' (IR only)'}")

    ir2cart = Irreps2Cartesian().to(device)

    # ── Dataset ────────────────────────────────────────────────────
    DatasetClass = QMe14SDataset if 'qme14s' in args.ds else QM9SDataset
    lmdb_path = f"datasets/{args.ds}/{args.split}.lmdb"
    dataset = DatasetClass(lmdb_path)
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=4)
    print(f"Dataset: {lmdb_path}  ({len(dataset)} samples)")

    # ── Inference loop ─────────────────────────────────────────────
    x_axis = torch.linspace(400, 4000, 1024)
    pred_ir = []
    pred_ra = []   # raman activity
    pred_ri = []   # raman intensity

    # Detect grad-based models (DetaNet, *_grad) — they need autograd
    # and output Cartesian tensors (no Irreps2Cartesian conversion)
    is_grad = any(
        getattr(m, 'grad_props', None) is not None or
        getattr(m, 'grad_type', None) is not None
        for m in models_dict.values()
    )

    # For comparison mode
    if args.compare:
        dft_ir = []
        dft_ra = []
        dft_ri = []
        gt_has_depolar_ever = False

    for batch in tqdm(loader, desc="Inference"):
        batch = batch.to(device)
        B = batch.batch.max().item() + 1
        n_total = batch.x.shape[0]

        # ---- 1) Forward all models ----
        # Grad-based models require pos to have gradients for autograd
        if is_grad:
            batch.pos.requires_grad_(True)
            fwd_ctx = torch.enable_grad()
        else:
            fwd_ctx = torch.no_grad()

        with fwd_ctx:
            outs = {}
            for task, model in models_dict.items():
                outs[task] = model(batch, return_loss=False)[task]

        # ---- 2) Convert to Cartesian tensors ----
        # Grad models output Cartesian directly; direct models output irreps
        if is_grad:
            Hi_pred   = outs['Hi']                                   # (N_total, 3, 3)
            Hij_pred  = outs['Hij']                                  # (E_total, 3, 3)
            dd_pred   = outs['dedipole']                             # (N_total, 3, 3)
            if has_raman:
                dp = outs['depolar']                                 # (N_total, 3, 6) or (N_total, 3, 3, 3)
                dp_pred = l3convert(dp) if dp.shape[-1] == 6 else dp # (N_total, 3, 3, 3)
        else:
            Hi_pred   = ir2cart(outs['Hi'],       l=2, symmetric=True)   # (N_total, 3, 3)
            Hij_pred  = ir2cart(outs['Hij'],      l=2, symmetric=False)  # (E_total, 3, 3)
            dd_pred   = ir2cart(outs['dedipole'], l=2, symmetric=False)  # (N_total, 3, 3)
            if has_raman:
                dp_pred = ir2cart(outs['depolar'], l=3, symmetric=False)  # (N_total, 3, 3, 3)

        # ---- 2b) Ground truth Cartesian tensors (comparison) ----
        if args.compare:
            Hi_gt   = batch['Hi']                                      # (N_total, 3, 3)
            Hij_gt  = batch['Hij']                                     # (E_total, 3, 3)
            dd_gt   = batch['dedipole']                                # (N_total, 3, 3)
            gt_has_depolar = 'depolar' in batch.keys()
            if gt_has_depolar:
                gt_has_depolar_ever = True
                dp_gt = l3convert(batch['depolar'].cpu()).to(device)   # (N_total, 3, 3, 3)

        # ---- 3) Per‑molecule physics pipeline ----
        for b in range(B):
            mask = batch.batch == b
            node_idx = mask.nonzero(as_tuple=True)[0]
            edge_mask = mask[batch.edge_index[0]] & mask[batch.edge_index[1]]

            z = batch.x[mask].long().squeeze()
            masses = atom_masses.to(device)[z]

            edge_local = batch.edge_index[:, edge_mask]
            remap = torch.zeros(n_total, dtype=torch.long, device=device)
            remap[node_idx] = torch.arange(len(node_idx), device=device)
            edge_local = remap[edge_local]

            # ── Predicted spectra ──
            pred_result = compute_spectrum_from_tensors(
                Hi_pred[mask], Hij_pred[edge_mask], dd_pred[mask],
                dp_pred[mask] if has_raman else None,
                edge_local, masses, x_axis,
                scale=args.scale, ir_sigma=args.ir_sigma, sigma=args.sigma,
                positions=batch.pos[mask],
                raman_wavelength=args.raman_wavelength)

            if pred_result is not None:
                pred_ir.append(pred_result['ir_spectrum'].numpy())
                if has_raman:
                    pred_ra.append(pred_result['raman_activity_spectrum'].numpy())
                    pred_ri.append(pred_result['raman_intensity_spectrum'].numpy())
            else:
                pred_ir.append(np.zeros(1024))
                if has_raman:
                    pred_ra.append(np.zeros(1024))
                    pred_ri.append(np.zeros(1024))

            # ── DFT ground truth spectra ──
            if args.compare:
                dp_here = dp_gt[mask] if gt_has_depolar else None
                dft_result = compute_spectrum_from_tensors(
                    Hi_gt[mask], Hij_gt[edge_mask], dd_gt[mask],
                    dp_here, edge_local, masses, x_axis,
                    scale=args.scale, ir_sigma=args.ir_sigma, sigma=args.sigma,
                    positions=batch.pos[mask],
                    raman_wavelength=args.raman_wavelength)

                if dft_result is not None:
                    dft_ir.append(dft_result['ir_spectrum'].numpy())
                    if 'raman_activity_spectrum' in dft_result:
                        dft_ra.append(dft_result['raman_activity_spectrum'].numpy())
                        dft_ri.append(dft_result['raman_intensity_spectrum'].numpy())
                    else:
                        dft_ra.append(np.zeros(1024))
                        dft_ri.append(np.zeros(1024))
                else:
                    dft_ir.append(np.zeros(1024))
                    dft_ra.append(np.zeros(1024))
                    dft_ri.append(np.zeros(1024))

    # ── Save prediction spectra ──────────────────────────────────────
    save_dict = {
        'x_axis':      x_axis.numpy(),
        'ir_spectra':  np.stack(pred_ir),
        'n_molecules': len(pred_ir),
    }
    if has_raman:
        save_dict['raman_activity_spectra'] = np.stack(pred_ra)
        save_dict['raman_intensity_spectra'] = np.stack(pred_ri)

    out_path = os.path.join(args.save_dir, "harmonic_spectra.npz")
    np.savez(out_path, **save_dict)

    print(f"\nPrediction spectra saved to {out_path}")
    print(f"  Molecules:  {len(pred_ir)}")
    print(f"  IR:         {np.stack(pred_ir).shape}")
    if has_raman:
        print(f"  Raman act:  {len(pred_ra)}")
        print(f"  Raman int:  {len(pred_ri)}")

    # ── Comparison metrics ────────────────────────────────────────────
    if args.compare:
        n = min(len(pred_ir), len(dft_ir))
        print(f"\n{'=' * 60}")
        print(f"  Comparing predicted vs DFT spectra  ({n} molecules)")
        print(f"{'=' * 60}")

        # Per-molecule metrics for IR
        all_ir_metrics = []
        for i in range(n):
            m = spectrum_similarity_metrics(pred_ir[i], dft_ir[i])
            m['idx'] = i
            all_ir_metrics.append(m)

        # Aggregated IR metrics
        print("\n── IR ──")
        for key in ['cosine', 'pearson_r', 'rmse', 'sid']:
            vals = [m[key] for m in all_ir_metrics]
            if key == 'rmse':
                print(f"  {key:>12s}:  mean={np.mean(vals):.6f}  "
                      f"median={np.median(vals):.6f}  "
                      f"p5={np.percentile(vals, 5):.6f}  "
                      f"p95={np.percentile(vals, 95):.6f}")
            else:
                print(f"  {key:>12s}:  mean={np.mean(vals):.6f}  "
                      f"median={np.median(vals):.6f}  "
                      f"p5={np.percentile(vals, 5):.6f}  "
                      f"p95={np.percentile(vals, 95):.6f}")

        # Save IR metrics per molecule
        ir_metric_keys = ['cosine', 'pearson_r', 'pearson_p', 'rmse', 'sid']
        ir_metrics_arr = np.zeros((n, len(ir_metric_keys)))
        for i, m in enumerate(all_ir_metrics):
            for j, k in enumerate(ir_metric_keys):
                ir_metrics_arr[i, j] = m[k]

        # Raman comparison (if ground truth has depolar)
        has_raman_compare = gt_has_depolar_ever
        if has_raman_compare:
            all_ra_metrics = []
            all_ri_metrics = []
            for i in range(n):
                m = spectrum_similarity_metrics(pred_ra[i], dft_ra[i])
                m['idx'] = i
                all_ra_metrics.append(m)
                m = spectrum_similarity_metrics(pred_ri[i], dft_ri[i])
                m['idx'] = i
                all_ri_metrics.append(m)

            print("\n── Raman activity ──")
            for key in ['cosine', 'pearson_r', 'rmse', 'sid']:
                vals = [m[key] for m in all_ra_metrics]
                if key == 'rmse':
                    print(f"  {key:>12s}:  mean={np.mean(vals):.6f}  "
                          f"median={np.median(vals):.6f}  "
                          f"p5={np.percentile(vals, 5):.6f}  "
                          f"p95={np.percentile(vals, 95):.6f}")
                else:
                    print(f"  {key:>12s}:  mean={np.mean(vals):.6f}  "
                          f"median={np.median(vals):.6f}  "
                          f"p5={np.percentile(vals, 5):.6f}  "
                          f"p95={np.percentile(vals, 95):.6f}")

            ra_metrics_arr = np.zeros((n, len(ir_metric_keys)))
            for i, m in enumerate(all_ra_metrics):
                for j, k in enumerate(ir_metric_keys):
                    ra_metrics_arr[i, j] = m[k]

            print("\n── Raman intensity ──")
            for key in ['cosine', 'pearson_r', 'rmse', 'sid']:
                vals = [m[key] for m in all_ri_metrics]
                print(f"  {key:>12s}:  mean={np.mean(vals):.6f}  "
                      f"median={np.median(vals):.6f}  "
                      f"p5={np.percentile(vals, 5):.6f}  "
                      f"p95={np.percentile(vals, 95):.6f}")

            ri_metrics_arr = np.zeros((n, len(ir_metric_keys)))
            for i, m in enumerate(all_ri_metrics):
                for j, k in enumerate(ir_metric_keys):
                    ri_metrics_arr[i, j] = m[k]

        # ── Save comparison results ──
        compare_dict = {
            'x_axis':            x_axis.numpy(),
            'dft_ir_spectra':    np.stack(dft_ir),
            'pred_ir_spectra':   np.stack(pred_ir),
            'ir_metrics':        ir_metrics_arr,
            'ir_metric_names':   ir_metric_keys,
        }
        if has_raman_compare:
            # ``raman_metrics`` remains a compatibility alias for activity.
            compare_dict['dft_raman_activity_spectra'] = np.stack(dft_ra)
            compare_dict['pred_raman_activity_spectra'] = np.stack(pred_ra)
            compare_dict['raman_metrics'] = ra_metrics_arr
            compare_dict['raman_metric_names'] = ir_metric_keys
            compare_dict['raman_activity_metrics'] = ra_metrics_arr
            compare_dict['raman_intensity_metrics'] = ri_metrics_arr
            compare_dict['dft_raman_intensity_spectra'] = np.stack(dft_ri)
            compare_dict['pred_raman_intensity_spectra'] = np.stack(pred_ri)

        compare_path = os.path.join(args.save_dir, f"{args.compare_prefix}.npz")
        np.savez(compare_path, **compare_dict)
        print(f"\nComparison saved to {compare_path}")

        metric_groups = {"ir": all_ir_metrics}
        if has_raman_compare:
            metric_groups["raman_activity"] = all_ra_metrics
            metric_groups["raman_intensity"] = all_ri_metrics
        summary = {
            "schema_version": "stage-a-harmonic-spectrum-fidelity-v1",
            "dataset": args.ds,
            "split": args.split,
            "n_molecules": n,
            "frequency_scale": args.scale,
            "grid_cm1": [400.0, 4000.0, 1024],
            "ir_lorentzian_fwhm_cm1": args.ir_sigma,
            "raman_lorentzian_fwhm_cm1": args.sigma,
            "raman_wavelength_nm": args.raman_wavelength,
            "metrics": {},
        }
        for group, values in metric_groups.items():
            summary["metrics"][group] = {}
            for key in ('cosine', 'pearson_r', 'rmse', 'sid'):
                array = np.asarray([item[key] for item in values])
                summary["metrics"][group][key] = {
                    "mean": float(array.mean()),
                    "std": float(array.std()),
                    "median": float(np.median(array)),
                    "p5": float(np.percentile(array, 5)),
                    "p95": float(np.percentile(array, 95)),
                }
        summary_path = os.path.join(
            args.save_dir, f"{args.compare_prefix}_summary.json")
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")
        print(f"Summary saved to {summary_path}")

        # Worst-5 samples (lowest cosine)
        worst_5 = sorted(all_ir_metrics, key=lambda m: m['cosine'])[:5]
        print("\n── Worst 5 molecules (IR cosine) ──")
        for m in worst_5:
            idx = int(m['idx'])
            print(f"  idx={idx:5d}  cosine={m['cosine']:.4f}  "
                  f"pearson={m['pearson_r']:.4f}  rmse={m['rmse']:.4f}")


if __name__ == "__main__":
    main()
