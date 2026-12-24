"""Export one illustrative ablation case using the plotted checkpoints."""
from pathlib import Path
import sys
import pickle
import json
import argparse
import lmdb
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from regression_eval import load_model
from utils.functions import smile2graph
from utils.metadata import MetadataCollater

torch.set_num_threads(4)
parser = argparse.ArgumentParser()
parser.add_argument('--index', type=int, default=1015)
args = parser.parse_args()
ds = root / 'datasets/harmospec-v3'
with lmdb.open(str(ds / 'test.lmdb'), readonly=True, lock=False, subdir=False) as env:
    with env.begin() as txn:
        record = pickle.loads(txn.get(str(args.index).encode()))
node, edges, attr = smile2graph(record['canonical_smiles'])
harmonic = torch.as_tensor(np.asarray(record['harmonic_spectrum']), dtype=torch.float32).reshape(1, -1)
sample = Data(x=node, edge_index=edges, edge_attr=attr,
    graph_atomic_numbers=node[:, :54].argmax(dim=-1).long()+1,
    ir=harmonic, raman=harmonic, modality=torch.tensor(0), metadata_record=record)
batch = MetadataCollater(ds)([sample])
manifest = pd.read_csv(root / 'publication/generated/figure3_ablation_inputs.csv').set_index('model_key')
payload = dict(target=record['experimental_spectrum'], mask=record['valid_mask'],
               harmonic=record['harmonic_spectrum'], sample_index=args.index)
provenance = dict(record_id=record['record_id'], smiles=record['canonical_smiles'], checkpoints={})
for key in ['all_heavy', 'matrix', 'graph_no_metadata', 'graph_no_theory']:
    table = pd.read_csv(manifest.loc[key, 'path'])
    ckpt = table.checkpoint.iloc[0]
    model = load_model(ckpt, torch.device('cpu')).eval()
    with torch.inference_mode():
        payload[key] = model(batch, return_loss=False)['hidden_states'].numpy()[0]
    provenance['checkpoints'][key] = ckpt
    del model
with np.load(root / 'results/harmonet_seam_final/predictions_exp_ir_epoch99.npz') as seam:
    pos = int(np.flatnonzero(seam['sample_index'] == args.index)[0])
    assert np.allclose(payload['target'], seam['target'][pos], equal_nan=True)
    assert np.array_equal(payload['mask'], seam['mask'][pos])
    payload['seam'] = seam['pred'][pos]
provenance['seam_source'] = 'results/harmonet_seam_final/predictions_exp_ir_epoch99.npz'
provenance['comparison_scope'] = 'Seam uses direct-force FullML; ablations use DFT inputs and no seam loss. Not a matched-loss or matched-route ablation.'
out = root / 'publication/generated/figure3_case' / str(args.index)
out.mkdir(exist_ok=True, parents=True)
np.savez_compressed(out / 'ablation_case.npz', **payload)
(out / 'provenance.json').write_text(json.dumps(provenance, indent=2))
print(out)
