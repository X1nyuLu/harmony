# Local deployment and packaging

For a source checkout use `python harmony_mcp/launch.py` as the local STDIO server. The default profile reads three JSON files from the GitHub checkout’s `metadata/` and seven weights from `../harmony-hf/checkpoints/`. To relocate only the weights, set `HARMONY_MODEL_DIR` to the directory containing `checkpoints/`. Run `python scripts/maintenance/verify_models.py` to check the pairing. The CLI and MCP use the same SEAM epoch 99 model and single SG(14,3) pass. Default outputs go to `results/harmony_mcp/`.

## Relocatable forward bundle

From a configured source checkout, select a new output directory and run

```bash
python -m harmony_mcp.deploy pack --output dist/harmony-forward
python -m harmony_mcp.deploy verify --bundle dist/harmony-forward
```

This copies inference code, metadata, notices and seven checkpoints. It records SHA-256 hashes and a relative deployment configuration. Recreate the scientific Python environment on the target system. The bundle excludes Python environments and training datasets. Run `python -m harmony_mcp.smoke` from its root after installation. Unset environment overrides pointing to old assets before testing the relocated configuration.

## Optional forward and inverse bundle

For systems with the [separate Vib2Mol runtime](../documentation/INVERSE.md), the following exports code, tokenizers and metadata. The default archive omits weights. The `--include-weights` option copies configured forward and inverse files verbatim, including any optimizer state in legacy checkpoints. Check permissions and contents before sharing.

```bash
python -m harmony_mcp.distribution build --output dist/harmony-mcp-source.tar.gz
```

After extraction, check the archive manifest from the extracted root with `python -m harmony_mcp.distribution verify --bundle .`. Supply missing weights at the paths in `manifest.json`. The generated client configuration for this combined bundle selects both tool groups.

The launcher enables offline model loading. STDIO clients still have access to local files under the process account. Deployment is intended for trusted local use. See `DISTRIBUTION_NOTICE.md`.
