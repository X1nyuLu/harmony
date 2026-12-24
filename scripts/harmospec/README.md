# HarmoSpec dataset pipeline

HarmoSpec-v3 is the release-oriented schema. It removes disconnected
multi-component records, performs quality-ranked near-duplicate removal before
a fresh scaffold split, rejects exact target copies assigned to different
molecules, fixes SDBS Raman phase parsing, and applies an
experimental-only adaptive Zhang cascade before one final robust
normalization. Raw provenance and detailed QC live in sidecar Parquet files;
the split LMDBs contain only model inputs, targets, scientific metadata, and
compact quality fields.

Theory calculations containing any imaginary frequency are excluded. For each
molecule, content-identical calculations are collapsed and one stable
theory-only medoid is selected. Candidate similarity is the average harmonic
IR/Raman cosine, and the medoid maximizes its mean similarity to every other
candidate. Selection never reads experimental intensities or metadata. The
same fixed calculation supplies the IR and Raman anchor for all experimental
records of that molecule, so every deduplicated experiment appears exactly
once and graph-only and theory-conditioned models receive identical sample
weights.

Near-duplicate comparison does not require identical validity masks. Two
records may match when at least 512 grid points and 98% of the smaller measured
region overlap; cosine/RMSE are evaluated only on that shared region. This
prevents small NIST coverage differences from preserving duplicate gas-phase
spectra. Exact experimental targets associated with multiple molecule IDs are
treated as source-association conflicts and every member is rejected rather
than guessing which molecule owns the target.

The public pipeline command runs the three reproducible build stages. Existing
outputs are never overwritten implicitly:

```bash
python scripts/harmospec/pipeline.py --workers 8
python scripts/harmospec/validate_dataset.py --dataset datasets/harmospec-v3
```

Use `--stages preprocess build`, for example, to run only part of the build.
The preprocessed source cache is `datasets/harmospec-raw-v3`; the publishable
dataset is `datasets/harmospec-v3`. The individual stage modules remain
callable for debugging and recovery:

```bash
python scripts/harmospec/preprocess_raw.py \
  --source all --output-dir datasets/harmospec-raw-v3 --workers 8
python scripts/harmospec/build_v3.py \
  --raw-dir datasets/harmospec-raw-v3 \
  --theory-lmdb datasets/expspec/staging/records.lmdb \
  --output datasets/harmospec-v3 --seed 624
```

The builder writes `train/val/test.lmdb`, an optional content-keyed
`theory_records.lmdb`, `theory_selection_report.parquet`, `record_schema.json`,
frozen metadata contracts, split/dataset manifests,
QC/dedup/rejection/provenance sidecars, and SHA-256 checksums. LMDB lock and
`.incomplete` files are rejected by release validation.

Metadata values and observed/inferred status remain separate. The v3 builder
fits continuous statistics on deduplicated training experiments before theory
pair expansion, preventing molecules with several theories from biasing the
normalization. `MetadataCollater` maps the minimal v3 schema into the stable
model-facing tensor order, so v2 checkpoints remain readable without retaining
legacy aliases in v3 records.

The active Stage-B factories are intentionally narrow. Data ablations progress
from `harmonet_theory` through phase, preparation, and matrix metadata. Fusion
compares `harmonet_graph` with layer-wise
`harmonet_graph_crossattn_tokens4`; production
uses `harmonet_graph_crossattn_all_heavy_nodes`. Historical metadata-v2 search
factories and their artifacts are archived and unregistered.

The matched input-complementarity control
`harmonet_graph_crossattn_all_heavy_nodes_no_metadata` retains the final
harmonic-spectrum and all-heavy-node graph paths while removing only the
phase/preparation/matrix metadata condition.

Three graph-representation ablations keep that selected model fixed and alter
one molecular-encoder component at a time:

- `harmonet_graph_crossattn_all_heavy_nodes_topology` adds 20-step random-walk
  structural encodings (RWSE) and one shortest-path-biased global heavy-atom
  attention block.
- `harmonet_graph_crossattn_all_heavy_nodes_rich_features` concatenates
  SpecGNN's 99-D atom contract with MolSpectra's 62-D physicochemical atom
  descriptors, then injects their joint representation through a
  zero-initialized fusion residual.
- `harmonet_graph_crossattn_all_heavy_nodes_gine6` changes only the GINE depth
  from three to six layers.
- `harmonet_graph_crossattn_all_heavy_nodes_topology_rich_gine6` combines the
  three changes as the candidate model; the three preceding factories remain
  the matched attribution controls.

The first two require a lightweight, split-preserving derived dataset. It
omits MolSpectra's unused HDSE and bond contract, so no Girvan--Newman pass is
performed:

```bash
python scripts/harmospec/build_external_baselines.py \
  --source-ds harmospec-v2 \
  --output-ds harmospec-v2-graph-features \
  --baselines harmonet_graph \
  --workers 12 \
  --overwrite
```

`specgnn_metadata` is the complementary 2D-only control. It keeps
`specgnn_original`'s three-layer GINE, mean readout, raw masked MSE, and
clamped evaluation output, then injects the same phase/preparation/matrix
condition as a zero-initialized late residual immediately before its spectrum
head. It receives no harmonic spectrum.

`build_external_baselines.py` derives one split-preserving dataset for the
three active external baselines: Chemprop-IR, Graphormer-IR, and PASGeN. Every
output record keeps the original HarmoSpec-v2 target, metadata, and scaffold
assignment while adding all three graph contracts. PASGeN's downloaded
MatScholar vectors are stored under the gitignored
`datasets/external_resources/` directory; the builder reads that local file
and verifies its checksum before feature generation:

```bash
python scripts/harmospec/build_external_baselines.py \
  --source-ds harmospec-v2 \
  --output-ds harmospec-v2-external-baselines \
  --workers 12 \
  --overwrite
```

Graphormer-IR receives its 45-D atoms, phase node, official 96-class bond hash,
Floyd-Warshall paths, collator index offsets, and multi-hop edge features. Its
four-layer 2100-D encoder uses the published FP16 Adam/SID setup and update-wise
polynomial schedule. The published adaptations remain IR-only and use their
native loss; the experimental targets remain on HarmoSpec's 1024-point grid.

Chemprop-IR receives explicit-H graphs with the published 133-D atom features,
14-D bond features, paired directed-bond topology, and five standardized
phase/solvent indicators (`gas`, `liquid`, `KBr`, `nujol mull`, `CCl4`). The
phase scaler is fit on the HarmoSpec training split only. Its D-MPNN uses the
native SID objective and linear-warmup/exponential-decay Noam schedule. This is
the single-model from-scratch architecture baseline; the paper's optional
computed-spectrum pretraining and ensembling are separate strategies.

PASGeN receives explicit-H graphs with the published 200-D MatScholar element
vectors, five hybridization flags, nine formal-charge flags, aromaticity,
degree, hydrogen count, and 23 bond/self-loop classes. Its phase embedding is
injected into NNConv edge features and atom attention before the published
local-window Transformer decoder. The native objective is `MSE - Pearson`.
HarmoSpec adds only an unknown phase index and adapts the decoder's final local
window count from the original 3001-point grid to the common 1024-point grid.

For a HarmoNet-style mixed IR/Raman loader, use the explicit minimal extensions
`graphormer_ir_raman`, `pasgen_ir_raman`, and `chemprop_ir_raman`. They retain
each baseline's shared spectrum head and native loss, and add only a
zero-initialized modality condition. All three commands below read the same
`harmospec-v2-external-baselines` LMDB.

```bash
python main.py --train --launch regression \
  --model graphormer_ir_raman \
  --ds harmospec-v2-external-baselines --task exp_ir-exp_raman \
  --epoch 250 --batch-size 32 --lr 3e-5 --grad-clip 5 --seed 23 \
  --device cuda:0

python main.py --train --launch regression \
  --model pasgen_ir_raman \
  --ds harmospec-v2-external-baselines --task exp_ir-exp_raman \
  --epoch 500 --batch-size 32 --lr 5e-4 --grad-clip 0 --seed 0 \
  --device cuda:0

python main.py --train --launch regression \
  --model chemprop_ir_raman \
  --ds harmospec-v2-external-baselines --task exp_ir-exp_raman \
  --epoch 100 --batch-size 50 --device cuda:0
```

`build_predicted_dataset.py` replaces the harmonic inputs with cached Stage-A
predictions and writes a new LMDB dataset. Train that dataset through
`main.py --launch regression`; this script intentionally contains no separate
training loop.

For the fully learned deployment ablation, use
`build_full_ml_dataset.py`. It starts from canonical SMILES, generates an
ETKDG/MMFF or UFF geometry, relaxes it with EqV3 energy/forces, predicts the
four frequency tensors with EqV3, and preserves the original HarmoSpec split,
experimental target, and metadata. Per-molecule caches support resumable and
multi-GPU sharded preparation. The output records explicitly flag molecules
outside the QMe14S 14-heavy-atom training domain.

Pass `--batched-opt --opt-batch-size 16 --batched-fire-steps 200` to replace
the serial ASE FIRE+LBFGS relaxation with GPU-batched FIRE. Molecules retain
independent optimizer state and leave the active batch as soon as they reach
`--fmax`; rare molecules still above the threshold after the FIRE budget are
queued and finished by serial LBFGS only after all regular FIRE batches. The
command prints separate preparation,
optimization, and frequency timings plus fallback counts. The default path
remains ASE so both optimizers can be compared using separate cache directories.

Dataset preparation and single-SMILES deployment share the versioned
`fullml-geometry-strict-v1` policy. The normal path is deterministic ETKDGv3,
MMFF94/UFF, batched EqV3 FIRE, and deferred LBFGS at `fmax=0.02 eV/A`. An
ETKDG invariant error uses random-coordinate ETKDG; a genuine empty ETKDG
result uses deterministic CoordGen plus a seeded out-of-plane perturbation.
Only when the primary force-field conformer remains unconverged are up to
three alternate conformers optimized. No DFT geometry and no unconverged
geometry is accepted implicitly. `predict_smiles.py` records every activated
fallback in `report.json` under `optimization`.
For a known molecule that stalls inside RDKit rather than returning an ETKDG
failure, pass `--force-coordgen` to enter the same deterministic rescue path
immediately.

```bash
python scripts/harmospec/predict_smiles.py \
  --smiles "CCO" \
  --device cuda:0
```

The geometry-relaxation benchmark evaluates those exact cached production
geometries against the fixed DFT-optimized structures in HarmoSpec's theory
sidecar. It reconstructs the corresponding force-field starting conformer and
handles rotation, translation, atom-order differences, and symmetry-equivalent
heavy atoms. The primary local metric is heavy-atom bond-length MAE; aligned
RMSD and all-pair distance MAE additionally reflect conformer/basin changes.

```bash
python scripts/harmospec/benchmark_geometry_relaxation.py \
  --dataset datasets/harmospec-v3 \
  --fullml-cache-dir datasets/harmospec-v3-eqv3-fullml-cache \
  --split test \
  --output-dir results/geometry_relaxation/harmospec-v3-test
```

Use `--num-molecules 100` for a deterministic smoke/sample benchmark; omitting
it (or passing zero) evaluates every unique molecule in the split. Outputs are
`per_molecule.csv`, `by_heavy_atom_count.csv`, `failures.csv`, and
`summary.json`.

The within-HARMONY efficiency ablation uses the full v3 test split rather than
the 45-molecule MD cohort. First resolve the exact Gaussian calculation behind
each molecule-level theory medoid and collect its separate optimization and
frequency elapsed times:

```bash
python scripts/harmospec/collect_stage_replacement_dft_timing.py \
  --dataset datasets/harmospec-v3 --split test
```

Then run the size-stratified single-molecule benchmark. Its `usable` column
selects exactly the molecules with auditable DFT stage timings, so DFT and EqV3
statistics use the same molecule cohort. The wrapper fixes both the
cross-molecule EqV3 optimization batch and the HarmoNet batch to one, divides
the test cohort into `<=8`, `9--14`, `15--22`, and `>=23` heavy-atom strata,
and writes both the aggregate timing JSON and the per-stratum table consumed by
Figure 4:

```bash
python scripts/harmospec/benchmark_stage_replacement_scaling.py \
  --device cuda:0
```

The output reports conformer generation, EqV3 optimization and fallback,
frequency/physics, and HarmoNet time separately. The three pipeline totals are
formed by adding the relevant measured stages. Re-running the same command
reuses completed strata; pass `--overwrite` only when intentionally replacing
all measurements. Cross-molecule batching is disallowed in this manuscript
benchmark because the matched Gaussian timings are single-molecule jobs.

For separate deployment-throughput timing,
`build_full_ml_dataset.py --benchmark-warm` runs an uncached in-memory path
from canonical SMILES through ETKDG/MMFF, optionally batched EqV3
optimization, 5-Angstrom EqV3 frequency prediction, and HarmoNet. All models
are loaded and warmed before timing; checkpoint startup and intermediate
NPZ/LMDB writes are deliberately excluded. Each molecule emits both predicted
experimental IR and Raman spectra. The command writes a JSON report containing
per-stage times, throughput, failures, configuration, and hardware metadata.
This batched result is supplementary and must not replace the serial Figure 4
latency measurement.

## Gas-phase AI2MD IR benchmark

`prepare_gas_ir_ai2md.py` builds the paired gas-phase panel used to compare
MLMD, harmonic DFT, graph baselines, and HarmoNet on the same experimental IR
targets. The release benchmark is the exact HarmoSpec-v3 45-molecule cohort
with matched Gaussian timing. Molecules span 4--14 heavy atoms. Every starting
structure is rebuilt from its canonical SMILES with ETKDGv3 and the lowest
converged MMFF94 (UFF fallback) conformer; HarmoSpec's DFT coordinates are not
read.

```bash
python scripts/harmospec/prepare_gas_ir_ai2md.py \
  --ds harmospec-v3 --split test \
  --cohort-csv scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv \
  --output-dir md_runs/gas_ir_detanet_md_qme14s_benchmark \
  --n-samples 45 --num-conformers 8 --seed 624 --overwrite

# One short smoke test: print the exact maintained md.run_md/run_spectrum calls.
python scripts/harmospec/run_gas_ir_ai2md.py \
  --backend detanet-md-qme14s \
  --benchmark-dir md_runs/gas_ir_detanet_md_qme14s_benchmark \
  --ordinal 0 --device cuda:0 --dry-run

# Production on one GPU (50,000 x 0.5 fs; discard the first 5 ps).
python scripts/harmospec/run_gas_ir_ai2md.py \
  --backend detanet-md-qme14s \
  --benchmark-dir md_runs/gas_ir_detanet_md_qme14s_benchmark \
  --all --device cuda:0

# Scheduler arrays use contiguous manifest ordinals 0--44. Panel indices keep
# historical gaps at 16, 24, and 28, so do not use those as array positions.
python scripts/harmospec/run_gas_ir_ai2md.py \
  --backend detanet-md-qme14s \
  --benchmark-dir md_runs/gas_ir_detanet_md_qme14s_benchmark \
  --ordinal "${SLURM_ARRAY_TASK_ID}" --device cuda:0 --defer-collect

# Rebuild the aggregate table after interrupted or distributed runs.
python scripts/harmospec/run_gas_ir_ai2md.py \
  --backend detanet-md-qme14s \
  --benchmark-dir md_runs/gas_ir_detanet_md_qme14s_benchmark --collect-only
```

`select_gas_ir_cp2k_v3.py` creates the final CP2K-45 accuracy/runtime panel
strictly from HarmoSpec-v3 test.  Candidates are neutral, closed-shell,
single-component gas IR molecules with 4--14 heavy atoms and at least 95%
measured-grid coverage.  Each must have exactly one normally terminated,
imaginary-frequency-free Gaussian `opt freq` log for the exact canonical
graph, making the historical DFT timing assignment unambiguous.  Fixed quotas
over six heavy-atom strata are filled with Morgan-MaxMin structural diversity;
experimental intensities and model scores never enter selection.

```bash
python scripts/harmospec/select_gas_ir_cp2k_v3.py \
  --dataset-dir datasets/harmospec-v3 \
  --output-dir md_runs/gas_ir_v3_test_cp2k_45 \
  --freeze-csv scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv \
  --seed 624 --min-coverage 0.95 --overwrite

python scripts/harmospec/prepare_gas_ir_cp2k.py \
  --manifest md_runs/gas_ir_v3_test_cp2k_45/manifest.csv \
  --cohort-csv scripts/harmospec/assets/gas_ir_v3_test_cp2k_45.csv \
  --harmospec-dir datasets/harmospec-v3 \
  --output-dir md_runs/gas_ir_v3_test_cp2k_inputs \
  --geo-opt-steps 200 --equilibration-steps 10000 \
  --production-steps 40000 --timestep-fs 0.5 \
  --raman-stride 8 --overwrite
```

The CP2K workflow is `GEO_OPT -> 5 ps NVT/CSVR -> 20 ps NVE+dipole`.  It adapts
the working Multiwfn protocol to isolated molecules: GPW/PBE-D3(BJ),
non-periodic Martyna--Tuckerman electrostatics, ASPC extrapolation, and
non-periodic `LOCALIZE/TOTAL_DIPOLE`.  A separate strided `REFTRAJ` can compute
Raman polarizabilities from the NVE trajectory, but is optional for the gas-IR
benchmark.  Every molecule contains stage inputs, run scripts, starting XYZ,
and a reference NPZ.  CP2K is unavailable in this environment, so run a short
three-stage parser/SCF/restart/dipole smoke test before production.

The MD engine is SchNetPack throughout: ``System`` + ``VelocityVerlet`` + NHC,
HDF5 property logging, and SchNetPack IR autocorrelation/FFT. A single joint
EqV3 energy--forces checkpoint supplies a consistent PES in one backbone
forward per step; a separate dipole checkpoint supplies the IR observable.
Each completed molecule contains the HDF5 trajectory, trajectory-QC report,
raw AI2MD IR spectrum,
the common 400--4000 cm^-1/1024-point representation, logs, and paired
AI2MD--experiment/DFT--experiment cosine scores. `summary.csv` aggregates the
panel. Report ``from_2d_model_warm_seconds`` for the Pareto coordinate: it sums
RDKit ETKDG/MMFF, model-warm SchNetPack propagation, and spectrum FFT while
excluding checkpoint loading and CUDA first use.

The historical NIST Gaussian calculations provide the matched DFT timing
coordinate. `collect_gas_ir_dft_timing.py` resolves duplicate SMILES by matching
the raw HarmoSpec normal-mode frequencies to each candidate log. It accepts
only exact molecular-graph matches and normally terminated combined `opt freq`
jobs. Gaussian's internal Link1 frequency step supplies a second timing entry,
so the output table records optimization, frequency, and end-to-end wall times
separately.

```bash
python scripts/harmospec/collect_gas_ir_dft_timing.py \
  --manifest md_runs/gas_ir_ai2md_benchmark/manifest.csv \
  --ds harmospec-v2 --split test \
  --nist-dir datasets/gaussian/nist_ir \
  --output-dir md_runs/gas_ir_ai2md_benchmark

# Compare every DL model on the fixed v3 cohort. Supply the v3 per-sample CSVs
# written by regression_eval.py through repeated --method LABEL=CSV arguments.
python scripts/harmospec/summarize_gas_ir_accuracy.py \
  --timing-csv md_runs/gas_ir_v3_test_cp2k_45/manifest.csv \
  --ds harmospec-v3 --split test \
  --method 'SpecGNN + Metadata=<specgnn-v3-per-sample.csv>' \
  --method 'HarmoNet=<harmonet-v3-per-sample.csv>' \
  --reference-method HarmoNet \
  --output-dir results/gas_phase_benchmark/v3_common_45

# Warm single-molecule E2E latency. This intentionally performs no batching.
python scripts/harmospec/benchmark_specgnn_metadata_latency.py \
  --device cuda:0 --warmup 50 --repeats 100

# Warm, uncached full HARMONY workflow on the identical 45-molecule cohort.
# This starts from one in-memory canonical SMILES at a time and reports paired
# EqV3-prior/final-output cosine plus per-stage and end-to-end latency.
python scripts/harmospec/benchmark_harmony_workflow.py --device cuda:0

# Assemble only exactly paired, completed v3 methods. Missing MLMD/HARMONY
# outputs remain explicitly pending; no v2 value is substituted.
python scripts/harmospec/summarize_gas_ir_pareto.py --require-complete
python scripts/harmospec/benchmark_harmony_workflow.py \
  --device cuda:0
```

`benchmark_harmony_workflow.py` excludes checkpoint loading, source LMDB I/O,
and CUDA first-use initialization, but includes ETKDG and force-field
preselection, single-molecule EqV3 FIRE, deferred LBFGS when needed, all four
EqV3 frequency heads and spectrum physics, graph/metadata construction,
host-to-device transfer, one HarmoNet IR forward, device-to-host transfer, and
the production Savitzky--Golay post-processing. It writes `per_sample.csv`,
`spectra.npz`, and `summary.json` under
`results/gas_phase_benchmark/common_45/harmony_full_workflow/`. The raw
HarmoNet cosine is the evaluation-aligned accuracy; the SG cosine describes
the actual deployment output. Do not compare this strict batch-size-one
latency with the batched throughput reported by `--benchmark-warm`.

## Raw Source Contract

The Git-ignored `datasets/expspec/raw_sources/` directory contains upstream
inputs and must not be redistributed without reviewing their source terms:

- `nist/nist_IR.zip`, `nist_inchi.csv`, and `nist_IR_manifest.csv`
- `sdbs/images.tar`, `en-database-sdbs.jsonl`, and `inchis.txt`

The preprocessor streams archive members directly instead of extracting large
numbers of small files. NIST transmittance is converted to absorbance from its
declared JCAMP units. SDBS images use layout-specific crops, frame suppression,
sub-pixel trace extraction, smoothing, baseline correction, and explicit edge
masking. Frequencies outside measured support remain `NaN` with `mask=False`.

QC records extraction success, trace confidence, coverage, discontinuities,
edge amplitude, dynamic range, and signal quality. DFT similarity remains a
downstream diagnostic rather than a cleaning criterion.
