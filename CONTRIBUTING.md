# Contributing

Please keep changes focused and describe the behavior changed, the relevant
scientific protocol and how you validated it. Do not commit datasets, model
weights, credentials, agent transcripts or local manuscript files.

## Lightweight checks

These need Python 3.12 and Git, but no GPU, checkpoints or network:

```bash
python -m unittest discover -s scripts/maintenance/tests -v
python scripts/maintenance/release.py audit --strict
```

## Scientific changes

Install the scientific, MCP and development dependencies, then run
`python -m pytest -q`. Tests needing separate archives, experiment caches,
peptide runs or the Vib2Mol sibling checkout are conditional. For prediction
changes also run the [ethanol example](README.md#run-the-ethanol-example) and
`python -m harmony_mcp.resident_smoke --device cpu`.

Use the scientific environment described in
[Installation](documentation/INSTALLATION.md). Existing contract tests live in
`harmony_mcp/test_*.py`, `vib2mol_harmony/tests/`, and task-specific
`scripts/` directories. Some require local fixtures or a sibling Vib2Mol checkout;
run the suite relevant to the change instead of assuming every test is asset-free.

For model changes, verify checkpoint loading and run the relevant evaluation or
short debug training on a small local dataset. Record model/data identities,
preprocessing, seed and metric definitions. A passing source audit does not
establish scientific equivalence or reproduce paper metrics.

Retain existing copyright notices and document third-party code in `NOTICE`.
Original contributions are submitted under the repository MIT license. Do not
change published experiment results solely to satisfy a formatting check.
