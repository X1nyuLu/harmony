# Distribution and trust notice

This is a working-tree snapshot of HARMONY inference code and a separately
namespaced Vib2Mol-v1 inference runtime. The native Vib2Mol Apache-2.0 license
is preserved at `vib2mol_runtime/LICENSE`. Original HARMONY code is MIT-licensed; see the root `LICENSE` and `NOTICE`.
Checkpoints, datasets and third-party components retain their separate terms.
The root `NOTICE` lists remaining upstream provenance checks before public release. Model weights are only included when explicitly requested.

No experiment datasets, evaluation answers, private client settings, API keys,
virtual environments or benchmark session transcripts are intentionally shipped.
Full distributions preserve the original checkpoint files, including any saved
optimizer state and provenance inside them. Review checkpoint contents before
public release. Only load checkpoints obtained from a trusted distributor;
PyTorch deserialization may execute code.

This is a local STDIO server, not an authenticated remote service. Its tools can
read supplied local spectrum paths and write inference artifacts. Connect only
trusted harnesses under an appropriately restricted OS account. Offline model
loading is enabled by the launcher, but this is not a network sandbox and does
not prohibit the harness itself from using the network. No API credit or LLM
provider credentials are required by the MCP server itself.

Generation checkpoints target small molecules. Peptide sequence inference is
not validated; spectral cosine and beam rank are not calibrated identity
probabilities. Missing metadata means unknown, not explicitly no matrix.
