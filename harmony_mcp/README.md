# HARMONY local MCP server

Run a local STDIO server with the [scientific environment](../documentation/INSTALLATION.md) and the [seven forward weights](../documentation/DATA_AND_MODELS.md). The default profile enables six tools and uses HarmoNet SEAM epoch 99 with SG(14,3). The server requires no LLM credentials.

```bash
python -m pip install -r harmony_mcp/requirements.txt
python scripts/maintenance/verify_models.py
python -m harmony_mcp.smoke
python -m harmony_mcp.resident_smoke --device cpu
```

The first smoke test checks STDIO, tool schemas, comparison and ranking without loading weights. The second submits two real ethanol predictions and checks worker reuse and agreement.

## Configure a client

Set the command to your scientific Python executable and pass the absolute path of `harmony_mcp/launch.py` as its only argument. [Example TOML](codex.example.toml) uses CPU inference. For GPUs, set `HARMONY_DEVICE=cuda:0`. Use `HARMONY_MODEL_DIR` when the model checkout is outside its default sibling location. An explicit `HARMONY_DEPLOYMENT_CONFIG` selects a custom JSON configuration. Resolve paths relative to its `base_dir`.

| Tool | Use |
| --- | --- |
| `inspect_spectrum` | Check grid, intensity range and point count |
| `compare_spectra` | Compare two numeric spectral files over shared coverage |
| `submit_prediction` | Predict IR and Raman from SMILES and optional measurement conditions |
| `get_job_status` | Poll a job and retrieve output paths |
| `rank_candidate_spectra` | Rank spectra that have already been computed |
| `submit_candidate_verification` | Predict and score a specified candidate list |

Use `get_job_status` with `wait_seconds=20` and `compact=true` to poll submitted jobs. Outputs are under `results/harmony_mcp/`. Device and model configuration determine worker reuse. Workers exit after 600 idle seconds by default. Set `HARMONY_WORKER_IDLE_SECONDS` to override this interval.

The [optional inverse profile](../documentation/INVERSE.md) adds `propose_structures`, `extract_spectral_peaks` and `validate_structures`. Only enable it after configuring the separate generator. The optional agent evaluation scripts require `HARMONY_AGENT_MODEL` and a configured external harness. These scripts are independent of local inference.

See [deployment](DEPLOYMENT.md) for packaging and [the distribution notice](DISTRIBUTION_NOTICE.md) for file access and licensing. Only connect trusted clients. This server reads user-supplied local paths and writes prediction files.
