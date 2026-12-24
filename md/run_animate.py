#!/usr/bin/env python3
"""Export SchNetPack simulation.hdf5 → extxyz + GIF animation.

Example::

    python -m md.run_animate \\
      --hdf5 md_runs/spk_c4h6o3/simulation.hdf5 \\
      --out-dir md_runs/spk_c4h6o3/anim \\
      --stride 100 --gif
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser(description="Animate / export SPK MD HDF5 trajectory")
    p.add_argument("--hdf5", required=True, help="Path to simulation.hdf5")
    p.add_argument("--out-dir", default=None, help="Output directory (default: <hdf5_dir>/anim)")
    p.add_argument("--skip-initial", type=int, default=0)
    p.add_argument("--stride", type=int, default=50, help="Keep every N-th frame (default 50)")
    p.add_argument("--length-scale", type=float, default=10.0,
                   help="Raw coord × scale → Å (SPK default nm→Å: 10)")
    p.add_argument("--gif", action="store_true", default=True, help="Write trajectory.gif")
    p.add_argument("--no-gif", action="store_true", help="Skip GIF")
    p.add_argument("--no-extxyz", action="store_true", help="Skip extxyz")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--gif-max-frames", type=int, default=250)
    return p.parse_args()


def main():
    args = parse_args()
    from md.export_traj import export_hdf5_trajectory

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(args.hdf5)), "anim")

    result = export_hdf5_trajectory(
        args.hdf5,
        out_dir,
        skip_initial=args.skip_initial,
        stride=args.stride,
        make_gif=(args.gif and not args.no_gif),
        make_extxyz=not args.no_extxyz,
        fps=args.fps,
        length_scale=args.length_scale,
        gif_max_frames=args.gif_max_frames,
    )
    print("[animate] done:")
    for k, v in result.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
