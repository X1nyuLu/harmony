# Repository map

| Layer | Directory / entry point | Status |
|---|---|---|
| Model metadata | [`metadata/`](../metadata/) | Three JSON files tracked in GitHub |
| Forward benchmark | [`test/`](../test/README.md), `scripts/evaluation/harmospec_test.py` | Five files tracked in GitHub, including processed spectra. See the [data notice](../DATA_NOTICE.md) |
| Forward weights | `../harmony-hf/checkpoints/` | Seven Safetensors files in the companion Hugging Face checkout |
| Model training | `main.py`, `config.yaml`, `models/`, `trainers/`, `utils/` | Core |
| Spectral/tensor evaluation | `regression_eval.py`, `mlip_metrics.py`, `pred_spectrum.py`, `mlip_latency.py` | Core |
| Dataset construction | `scripts/harmospec/` | Reusable workflows; some benchmark defaults refer to local source collections |
| Physical diagnostics | `physical_validation/` | Requires scientific datasets/checkpoints |
| Native inverse-model bridge | `vib2mol_harmony/` | Inference only; Vib2Mol training is maintained separately |
| Scientific tool interface | `harmony_mcp/` | Local STDIO; forward/inverse assets configured externally |
| Peptide adaptation | `scripts/peptide/` | Optional experiment workflows |
| Molecular dynamics | `md/` | Optional dependencies and upstream attribution |
| Figures | `publication/plotting/`, `scripts/plotting/` | Require stored evaluation outputs |
| Release tools | `scripts/maintenance/` | Standard-library audit, source export and tests |
| Historical experiments | `archive/` | Kept locally/in history; excluded from the clean source export |
| Local artifacts | `datasets/`, `checkpoints/`, `results/`, `runs/`, `logs/`, `docs/` | Ignored, not source-release content |
| Manuscript | `harmony-manuscript/` | Independent Git repository, excluded from the parent release |

`documentation/` contains public usage documentation; `docs/` remains the ignored
local notebook/experiment-note area. Historical paths and command entry points
are retained to keep existing experiments reproducible. No mass module rename
is needed to use or distribute the active source tree.
