#!/usr/bin/env python3
"""Fixed-test, nested-support peptide learning curves; no test-based selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def support_plan(rows, split, seed):
    import numpy as np
    if split.sequence.duplicated().any():
        raise ValueError("Split contains duplicate sequences")
    indices = {r["sequence"]: i for i, r in enumerate(rows)}
    if len(indices) != len(rows) or set(indices) != set(split.sequence):
        raise ValueError("Prepared sequences must match the fixed split exactly")
    controls, pool, test = [], [], []
    for entry in split.to_dict("records"):
        i = indices[entry["sequence"]]
        if entry["sample_class"] != rows[i]["sample_class"]:
            raise ValueError("Sample class mismatch")
        if entry["split"] == "test":
            if rows[i]["sample_class"] != "peptide":
                raise ValueError("Test set must contain peptides only")
            test.append(i)
        elif entry["split"] == "train":
            (controls if rows[i]["sample_class"] == "amino_acid_control" else pool).append(i)
        else:
            raise ValueError("Expected train/test split labels")
    if not controls or not pool or not test:
        raise ValueError("Controls, support pool and test must all be nonempty")
    order = np.random.default_rng(seed).permutation(pool).tolist()
    return controls, order, test


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--chemprop-manifest", type=Path,
                   help="Pretraining dataset external_baseline_manifest.json (required for Chemprop)")
    p.add_argument("--prepared-dir", type=Path, default=Path("datasets/peptide-raman-finetune-v1"))
    p.add_argument("--split-csv", type=Path, default=Path("results/peptide_finetune_10shot_q_full_200ep/split.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("results/peptide_data_efficiency"))
    p.add_argument("--shots", nargs="+", type=int, default=[0, 1, 2, 4, 6, 8, 10])
    p.add_argument("--seeds", nargs="+", type=int, default=[624, 625, 626])
    p.add_argument("--initializations", nargs="+", choices=["pretrained", "scratch"], default=["pretrained", "scratch"])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--scratch-lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--collect-only", action="store_true", help="Collect completed runs without loading models")
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or min(a.lr, a.scratch_lr) <= 0:
        p.error("Epochs, batch size and learning rates must be positive")
    import numpy as np
    import pandas as pd
    if a.collect_only:
        reports = [json.loads(f.read_text()) for f in sorted(a.output_dir.glob("seed*/*/shots*/summary.json"))]
        if not reports:
            raise ValueError("No completed runs found")
        frame = pd.DataFrame(reports)
        frame.to_csv(a.output_dir / "learning_curve_runs.csv", index=False)
        summary = frame.groupby(["initialization", "shots"]).cosine_after.agg(["count", "mean", "std", "min", "max"])
        summary.to_csv(a.output_dir / "learning_curve_summary.csv")
        print(summary)
        return
    split = pd.read_csv(a.split_csv)
    # Plan-only has no Torch/CUDA/LMDB dependency.
    plan_rows = split[["sequence", "sample_class"]].to_dict("records")
    plans = {}
    for seed in a.seeds:
        controls, order, test = support_plan(plan_rows, split, seed)
        if any(k < 0 or k > len(order) for k in a.shots):
            p.error(f"Shots must be between 0 and {len(order)}")
        plans[str(seed)] = {"controls": [plan_rows[i]["sequence"] for i in controls],
                            "support_order": [plan_rows[i]["sequence"] for i in order],
                            "test": [plan_rows[i]["sequence"] for i in test]}
    print(json.dumps(plans, indent=2))
    if a.plan_only:
        return

    import torch
    from models import build_model
    from regression_eval import load_model
    from scripts.peptide.finetune import load_prepared_data, predict, train, metric_frame, seed_everything
    from utils.metadata import MetadataCollater

    grid, samples, rows, _ = load_prepared_data(a.prepared_dir)
    collater = MetadataCollater(a.prepared_dir)
    device = torch.device(a.device)
    template = load_model(a.ckpt, "cpu")
    state = template.state_dict()
    feature_provenance = {}
    if "specgnn_metadata_version" in state:
        model_name = "specgnn_metadata"
        architecture = dict(zip(("output_size", "num_atom_features", "num_bond_features",
                                 "num_hidden_features", "num_layers"),
                                map(int, state["specgnn_metadata_config"].tolist())))
    elif "chemprop_joint_version" in state:
        model_name = "chemprop_ir_raman"
        architecture = dict(zip(("output_size", "atom_dim", "bond_dim", "hidden_size",
                                 "depth", "ffn_hidden_size", "ffn_num_layers"),
                                map(int, state["chemprop_ir_config"].tolist())))
        if a.chemprop_manifest is None:
            p.error("Chemprop requires --chemprop-manifest from its pretraining dataset")
        import lmdb
        import pickle
        from utils.external_baseline_features import chemprop_ir_features
        stats = json.loads(a.chemprop_manifest.read_text())["chemprop_phase_scaler"]
        if stats.get("fit_split") != "train":
            raise ValueError("Expected train-fitted phase scaler")
        mean, std = np.asarray(stats["mean"]), np.asarray(stats["std"])
        if mean.shape != (5,) or std.shape != (5,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Invalid Chemprop phase scaler")
        env = lmdb.open(str(a.prepared_dir / "all.lmdb"), subdir=False, readonly=True, lock=False)
        try:
            with env.begin() as txn:
                for i, sample in enumerate(samples):
                    record = pickle.loads(txn.get(str(i).encode()))
                    features = chemprop_ir_features(rows[i]["smiles"], record, mean, std)
                    for key, value in features.items():
                        sample[key] = torch.as_tensor(value, dtype=(torch.float32 if value.dtype.kind == "f" else torch.long))
        finally:
            env.close()
        feature_provenance = {"chemprop_manifest": str(a.chemprop_manifest.resolve()),
                              "chemprop_manifest_sha256": hashlib.sha256(a.chemprop_manifest.read_bytes()).hexdigest(),
                              "chemprop_phase_scaler": stats}
    elif "harmonet_variant_code" in state and int(state["harmonet_variant_code"]) == 23:
        model_name = "harmonet_graph_crossattn_all_heavy_nodes"
        patch = state["patch_projection.weight"].shape[1]
        architecture = dict(seq_len=state["position_embedding"].shape[1] * patch,
                        patch_size=patch, d_model=state["patch_projection.weight"].shape[0],
                        num_layers=len(template.blocks), num_heads=int(state["num_heads_config"]),
                            ffn_dim=state["blocks.0.ffn.0.weight"].shape[0])
    else:
        raise ValueError("Supported: all-heavy HarmoNet, SpecGNN metadata, joint Chemprop IR/Raman")
    ckpt_hash = hashlib.sha256(a.ckpt.read_bytes()).hexdigest()
    split_hash = hashlib.sha256(a.split_csv.read_bytes()).hexdigest()
    for seed in a.seeds:
        controls, order, test = support_plan(rows, split, seed)
        test_rows = [rows[i] for i in test]
        test_samples = [samples[i] for i in test]
        for init in a.initializations:
            for k in sorted(set(a.shots)):
                dest = a.output_dir / f"seed{seed}" / init / f"shots{k:02d}"
                # Never silently reuse or overwrite an incompatible/partial experiment.
                if dest.exists():
                    raise FileExistsError(f"Output exists: {dest}; choose another output-dir or only request missing runs")
                dest.mkdir(parents=True)
                chosen = controls + order[:k]
                config = {"seed": seed, "initialization": init, "shots": k,
                          "model": model_name, **feature_provenance,
                          "controls": len(controls), "epochs": a.epochs,
                          "batch_size": a.batch_size, "lr": a.lr if init == "pretrained" else a.scratch_lr,
                          "weight_decay": 1e-4, "grad_clip": 1.0,
                          "checkpoint": str(a.ckpt.resolve()), "checkpoint_sha256": ckpt_hash,
                          "split_sha256": split_hash, "prepared_dir": str(a.prepared_dir.resolve()),
                          "train_sequences": [rows[i]["sequence"] for i in chosen],
                          "heldout_sequences": [r["sequence"] for r in test_rows],
                          "support_order": [rows[i]["sequence"] for i in order],
                          "selection": "final epoch; fixed test; no early stopping",
                          "optimizer": "AdamW", "scheduler": "cosine", "tune": "full"}
                (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
                seed_everything(seed)
                model = build_model(model_name, **architecture)
                if init == "pretrained":
                    model.load_state_dict(state, strict=True)
                # Scratch uses the factory initializer, never reset a loaded checkpoint.
                model = model.to(device)
                before = predict(model, test_samples, collater, device, a.batch_size)
                args = SimpleNamespace(seed=seed, batch_size=a.batch_size, lr=config["lr"],
                                       weight_decay=1e-4, epochs=a.epochs, grad_clip=1.0, device=device)
                print(f"RUN seed={seed} init={init} shots={k}", flush=True)
                history = train(model, [samples[i] for i in chosen], collater, args)
                after = predict(model, test_samples, collater, device, a.batch_size)
                frame, _ = metric_frame(test_rows, before, after)
                frame.to_csv(dest / "heldout_metrics.csv", index=False)
                history.to_csv(dest / "training_history.csv", index=False)
                np.savez_compressed(dest / "heldout_predictions.npz", grid=grid,
                                    before=before, after=after,
                                    experiment=np.stack([r["experiment"] for r in test_rows]),
                                    mask=np.stack([r["mask"] for r in test_rows]),
                                    sequence=np.array(config["heldout_sequences"]))
                torch.save({"model": model.state_dict(), "config": config}, dest / "final.pth")
                summary = {**config, "heldout": len(test),
                           "optimizer_steps": a.epochs * int(np.ceil(len(chosen) / a.batch_size)),
                           "cosine_before": float(frame.before_cosine.mean()),
                           "cosine_after": float(frame.after_cosine.mean()),
                           "dft_cosine": float(frame.dft_cosine.mean())}
                (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                print(json.dumps(summary), flush=True)
                del model
    print(f"Completed. Per-run summaries: {a.output_dir}/seed*/ */shots*/summary.json")


if __name__ == "__main__":
    main()
