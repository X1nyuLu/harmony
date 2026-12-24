#!/usr/bin/env python3
"""IR / Raman from SchNetPack HDF5 trajectory (DetaNet-MD Spectrum path)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/harmony-matplotlib")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True, help="simulation.hdf5 from md.run_md")
    p.add_argument("--mode", choices=["ir", "raman"], default="ir")
    p.add_argument("--resolution", type=int, default=4096)
    p.add_argument("--skip-initial", type=int, default=0)
    p.add_argument(
        "--molecule-idx",
        type=int,
        default=1,
        help="Molecule index for Property.get_property "
        "(DetaNet-MD convention: first molecule is 1, not 0)",
    )
    p.add_argument("--incident-frequency", type=float, default=19455.25)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--averaged", action="store_true", default=True)
    p.add_argument("--out", default=None)
    p.add_argument("--timing-json", default=None)
    p.add_argument("--plot", default=None, help="PNG: left molecule, right spectrum")
    p.add_argument("--xlim", type=float, nargs=2, default=[500, 4000])
    p.add_argument(
        "--frame",
        default="mid",
        help="Structure panel frame: first|mid|last|<int> (default mid)",
    )
    p.add_argument(
        "--length-scale",
        type=float,
        default=10.0,
        help="HDF5 length → Å (SPK nm→Å default 10)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    import numpy as np
    from md import Property, IR_Spectrum, Raman_Spectrum

    analysis_start = time.perf_counter()
    data = Property(args.hdf5, skip_initial=args.skip_initial)

    if args.mode == "ir":
        spec = IR_Spectrum(data, resolution=args.resolution)
        spec.compute_spectrum(molecule_idx=args.molecule_idx)
        freqs, inten = spec.get_spectrum()
        if isinstance(freqs, (list, tuple)):
            freqs = freqs[0] if len(freqs) else freqs
        if isinstance(inten, (list, tuple)):
            inten = inten[0] if len(inten) else inten
        extra = {}
    else:
        spec = Raman_Spectrum(
            data,
            incident_frequency=args.incident_frequency,
            temperature=args.temperature,
            averaged=args.averaged,
            resolution=args.resolution,
        )
        spec.compute_spectrum(molecule_idx=args.molecule_idx)
        out = spec.get_spectrum()
        if isinstance(out, (list, tuple)) and len(out) == 2:
            (freqs, inten), (freqs2, inten2) = out[0], out[1]
            extra = {"orthogonal_frequencies_cm": freqs2, "orthogonal": inten2}
        else:
            freqs, inten = out
            extra = {}

    freqs = np.asarray(freqs)
    inten = np.asarray(inten)
    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(args.hdf5)), f"{args.mode}_spectrum.npz"
    )
    np.savez(out_path, frequencies_cm=freqs, intensities=inten, **extra)
    analysis_seconds = time.perf_counter() - analysis_start
    timing_path = args.timing_json or os.path.join(
        os.path.dirname(os.path.abspath(args.hdf5)),
        f"{args.mode}_spectrum_timing.json",
    )
    with open(timing_path, "w", encoding="utf-8") as handle:
        json.dump({
            "spectrum_analysis_seconds": analysis_seconds,
            "mode": args.mode,
            "resolution": args.resolution,
            "skip_initial": args.skip_initial,
            "engine": "schnetpack.md.data.IRSpectrum/RamanSpectrum",
            "timing_scope": (
                "HDF5 load + autocorrelation/FFT + NPZ write; excludes Python "
                "startup, imports, and optional plotting"
            ),
        }, handle, indent=2, sort_keys=True)
    print(f"saved → {out_path}  n={len(freqs)} maxI={inten.max():.4g}")

    if args.plot:
        from md.plot_spectrum_figure import (
            atoms_from_spk_hdf5,
            plot_molecule_and_spectrum,
        )

        try:
            atoms = atoms_from_spk_hdf5(
                args.hdf5, frame=args.frame, length_scale=args.length_scale
            )
            plot_molecule_and_spectrum(
                atoms,
                freqs,
                inten,
                args.plot,
                xlim=args.xlim,
                mode=args.mode,
            )
            print(f"plot → {args.plot}  (molecule | spectrum)")
        except Exception as error:
            logging.warning(
                "Optional molecule/spectrum PNG failed after the numerical "
                "spectrum was saved: %s: %s",
                type(error).__name__, error,
            )


if __name__ == "__main__":
    main()
