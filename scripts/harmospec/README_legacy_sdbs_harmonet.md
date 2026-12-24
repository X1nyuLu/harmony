# Legacy SDBS → HarmoNet fine-tuning dataset

`build_legacy_sdbs_harmonet.py` creates a new, split-preserving dataset at
`datasets/harmospec-legacy-sdbs-fullml-v1/`. It does not alter the old Vib2Mol
LMDBs, the HarmoSpec dataset, or the production FullML cache.
The three original LMDBs were copied byte-for-byte into the ignored directory
`datasets/legacy-sdbs-vib2mol-v1/`; the builder reads that local snapshot by
default. Its SHA-256 hashes are recorded in the source and final build
manifests. The image-provenance sidecars are copied alongside the LMDBs.

Each old paired SDBS record becomes one IR and one Raman HarmoSpec-v3 record.
The 1024-point **experimental arrays are copied exactly** from the old LMDB.
Scientific metadata comes from the exact NIDA/RM image selected by the old
scraper, via `datasets/legacy-sdbs-vib2mol-v1/provenance/`. Harmonic inputs
use the direct-force FullML Stage-A protocol and the same checkpoints as the
existing production cache. Only molecules with a recorded failed strict
direct-force attempt may use the validated gradient-force FullML fallback.
Both routes require `fmax <= 0.02 eV/A`; every new record carries
`eqv3_force_source` (`direct` or `gradient_fallback`) and, for fallback records,
the direct-failure reason. Frozen HarmoSpec-v3 metadata vocabulary and
normalization files are copied so the current HarmoNet checkpoint remains
compatible.

From the HARMONY repository root:

```bash
python scripts/harmospec/build_legacy_sdbs_harmonet.py --stage audit
python scripts/harmospec/build_legacy_sdbs_harmonet.py --stage generate --device cuda:0
# If the direct run was interrupted, complete only untouched molecules:
python scripts/harmospec/build_legacy_sdbs_harmonet.py --stage generate --device cuda:0 --skip-recorded-failures
python scripts/harmospec/build_legacy_sdbs_harmonet.py --stage generate-gradient --device cuda:0
python scripts/harmospec/build_legacy_sdbs_harmonet.py --stage audit
python scripts/harmospec/build_legacy_sdbs_harmonet.py --stage assemble
```

Direct generation is resumable and writes only missing molecules to
`datasets/harmospec-legacy-sdbs-fullml-v1-cache/`. If a molecule fails, inspect
its `<molecule-key>.failure.json`. Rerunning `generate` retries failures;
`--skip-recorded-failures` instead leaves them for the gradient step while
finishing molecules that were never attempted. `generate-gradient` refuses to
start until every molecule has either a direct result or a recorded direct
failure. It reuses compatible existing gradient caches, generating only the
remaining fallback molecules in
`datasets/harmospec-legacy-sdbs-gradient-fallback-v1-cache/`. Four independent
shards can be run on four GPUs by giving each
process a different `--shard-index 0`, `1`, `2`, or `3` with `--num-shards 4`.
Shard assignment is stable across retries. `assemble` refuses to create the
production dataset until every molecule has a valid, converged harmonic
spectrum. The build manifest records route counts and every fallback molecule.

Before fine-tuning, the existing seam checkpoint was evaluated on the retained
old SDBS test records (282 molecules, one IR and one Raman each). Mean cosine
is **0.9027 IR / 0.7771 Raman**, without SG postprocessing; the saved
per-record baseline is under `results/legacy_sdbs_harmonet/zero_shot_seam/`.
This provides the within-dataset reference for the fine-tuned run. SG is an
inference-time output filter and is deliberately not applied to training
targets or validation checkpoint selection.

The current seam-regularized HarmoNet can then be fine-tuned on one GPU,
without resetting its weights. Here `--batch-size 64` is the actual
single-GPU batch size, matching the HarmoNet training convention:

```bash
python main.py --train --launch regression \
  --model harmonet_graph_crossattn_all_heavy_nodes_seam \
  --ds harmospec-legacy-sdbs-fullml-v1 --task exp_ir-exp_raman \
  --base-model-path checkpoints/harmospec-v3-eqv3-fullml-direct-force/exp_ir-exp_raman/harmonet_graph_crossattn_all_heavy_nodes_seam/2026-09-18-06-17-36396b/epoch99.pth \
  --base-model-strict --batch-size 64 --epoch 80 --lr 2e-5 --device cuda:0
```

Use the best validation checkpoint for the old test split:

```bash
python regression_eval.py --ckpt <fine-tuned-epoch-checkpoint.pth> \
  --ds harmospec-legacy-sdbs-fullml-v1 --task exp_ir exp_raman \
  --split test --device cuda:0
```

The legacy split is retained for reproduction, **not** as an independent
molecule-disjoint benchmark: three molecules overlap train/validation, four
train/test, and one validation/test. The existing HarmoNet pretraining data
also overlap the old SDBS test. Results on this split must disclose that
overlap. There are 491 molecules above QMe14S's 14-heavy-atom training range;
the manifest flags those records, but their harmonic quality needs separate
validation. The old SDBS spectra have different preprocessing from HarmoSpec;
that domain shift is the point of this fine-tuning experiment.

This dataset supports the **HARMONY-assisted reranking** experiment on the
legacy Vib2Mol SDBS benchmark. It is separate from the **HARMONY-generated
pseudo-spectrum pretraining** experiment; evaluate those two interventions
individually before testing their combination. For any reported workflow
latency, a gradient fallback must include the failed direct-force attempt.

For the reranking control, export candidates with the dedicated legacy-v1
environment: `../vib2mol-v1/requirements.txt` pins Transformers 4.44.2,
whereas `.venv-spec2spec-features` uses a newer Transformers release. The
reference environment `.venv-vib2mol-v1` uses Transformers 4.44.2 and
its compatible Hub/Tokenizer dependencies. The original generation model,
beam size 10, formula filtering, and top-5 candidate pool are retained; only
the final matching score is replaced. The legacy reader traverses LMDB keys
in cursor order (`0, 1, 10, 100, ...`), so candidate exports preserve that
order and save each numeric source key to align spectra and metadata. On a
GPU host, from the HARMONY root:

```bash
"${HARMONY_VIB2MOL_PYTHON:-.venv-vib2mol-v1/bin/python}" -m vib2mol_harmony.legacy_sdbs_rerank export \
  --device cuda:0 --beam-size 10 --topk 5 \
  --output-dir results/vib2mol_legacy_sdbs/candidates_beam10_formula_full

python -m vib2mol_harmony.legacy_sdbs_rerank rerank \
  --candidates-dir results/vib2mol_legacy_sdbs/candidates_beam10_formula_full \
  --metadata-dir datasets/legacy-sdbs-vib2mol-v1/provenance \
  --metadata-mode provenance --device cuda:0 \
  --acknowledge-training-overlap \
  --output-dir results/vib2mol_legacy_sdbs/harmony_rerank_epoch68
```

The rerank command defaults to the SDBS-fine-tuned HarmoNet epoch 68 and
retries strict direct-force optimization failures with the gradient-force
checkpoint. Inspect `summary.json` for `comparison_status`, scoring coverage,
force-route counts, and the matched-cohort top-1 difference. The old test set
overlaps HARMONY pretraining/fine-tuning, so this is exploratory only.
