# Preparing a source release

The source exporter creates a snapshot of current tracked and nonignored
untracked working-tree files. It does not modify the repository, publish it,
include Git history, or claim that the working tree is a clean commit.

```bash
python -m unittest discover -s scripts/maintenance/tests -v
python scripts/maintenance/release.py audit --strict
python scripts/maintenance/release.py export --output dist/harmony-source.tar.gz
```

Verify the archive checksum from its containing directory:

```bash
(cd dist && sha256sum -c harmony-source.tar.gz.sha256)
```

Use a new output filename for each export. Existing archives are never
overwritten. The archive includes `harmony/SOURCE_MANIFEST.json` with per-file
SHA-256 hashes and the source Git revision. No files are extracted by the tool.
The reserved `models/equiformerV3_modules/Jd.pt` basis data is retained because
the model imports it. The archive includes all three JSON files in `metadata/`
and all five files in `test/`, including the processed experimental spectra.
These eight files use ordinary Git in the GitHub checkout. Review the
[data notice](../DATA_NOTICE.md) before sharing the archive or repository history.

The exporter excludes learned weights, training and validation datasets,
evaluation outputs, transcripts, virtual environments, manuscript files,
historical archives and copied CP2K assets. Some experiments also need
upstream CP2K assets or a sibling Vib2Mol checkout.

The audit parses Python sources, rejects symlinks and checks a limited set of
credential patterns. Findings contain file/line references, never matched
credential values. Machine-specific paths are warnings for review. This is a
source-packaging check, not a general secret scanner or a scientific validation.

## Before publishing

- Review `NOTICE` and resolve the remaining third-party provenance items.
  MIT covers original contributions, not every external asset automatically.
- Run `python scripts/maintenance/verify_models.py --with-test` to check seven
  Hugging Face weights, three GitHub metadata files and both GitHub test data
  files. Run `git lfs fsck` in the model checkout. Confirm distribution
  permissions for the weights and test spectra, including any Git history.
  The model checkout contains only the seven weights in `checkpoints/`,
  the model card and Git configuration.
- Test installation and a small prediction in a fresh environment using the
  distributed assets. Local source tests do not establish a clean installation.
- If publishing the existing Git repository, review its **history** as well as
  the current files. The source exporter intentionally omits history.

CI runs only the lightweight source checks; it requires neither GPUs nor access
to private assets or an LLM API. Scientific contract tests are described in
[Contributing](../CONTRIBUTING.md).

## Inference bundles

The source release is distinct from the deployable MCP bundle. For a configured
machine with the required metadata, sibling inverse runtime and checkpoint files,
use [MCP deployment](../harmony_mcp/DEPLOYMENT.md). Both inference packaging paths
now retain the root license, notices and upstream texts under `licenses/`.
