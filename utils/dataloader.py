import os
import glob
import lmdb
import pickle

from functools import lru_cache

import numpy as np
import torch
import torch_geometric

from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader

from torch_cluster import radius_graph
from e3nn.io import CartesianTensor

from .functions import smile2graph
from .metadata import metadata_collater_for_lmdb


# ── Categorical metadata vocabularies ───────────────────────────────
# 0 = unknown / missing (used for NaN-padded rows in mixed batches and
# for the few empty strings in the data, e.g. phase='').
# 1..N = the actual categories seen in NIST.
SPECTROMETER_VOCAB = {
    'UNKNOWN': 0,
    'GC_IR':   1,
    'HYBRID':  2,
    'GRATING': 3,
    'FTIR':    4,
    'PRISM':   5,
}
NUM_SPECTROMETERS = 6  # vocab size = max+1

PHASE_VOCAB = {
    'gas':      1,
    'solution': 2,
    'liquid':   3,
    'solid':    4,
    'film':     5,
}
NUM_PHASES = 6  # index 0 reserved for unknown/empty

PHYSICAL_STATE_VOCAB = {
    'unknown': 0,
    'gas': 1,
    'liquid': 2,
    'solution': 3,
    'solid': 4,
    'film': 5,
    'mull': 6,
}
NUM_PHYSICAL_STATES = 7

PREPARATION_VOCAB = {
    'unknown': 0,
    'kbr_disc': 1,
    'nujol_mull': 2,
    'powder': 3,
    'liquid_film': 4,
    'ccl4_solution': 5,
    'neat': 6,
    'solution_cell': 7,
    'gas_cell': 8,
}
NUM_PREPARATIONS = 9

MATRIX_VOCAB = {
    'unknown': 0, 'none': 1, 'kbr': 2, 'mineral_oil': 3,
    'water': 4, 'ccl4': 5, 'organic_solvent': 6,
}
NUM_MATRICES = len(MATRIX_VOCAB)
INSTRUMENT_FAMILY_VOCAB = {
    'unknown': 0, 'ftir': 1, 'grating': 2, 'prism': 3,
    'hybrid': 4, 'gc_ir': 5,
}
NUM_INSTRUMENT_FAMILIES = len(INSTRUMENT_FAMILY_VOCAB)
RESOLUTION_BIN_VOCAB = {
    'unknown': 0, 'le_0p5': 1, '0p5_1': 2, '1_2': 3,
    '2_4': 4, 'gt_4': 5,
}
NUM_RESOLUTION_BINS = len(RESOLUTION_BIN_VOCAB)
PROCESSING_ORIGIN_VOCAB = {
    'unknown': 0, 'digitized_hardcopy': 1,
    'coblentz_digitized': 2, 'apodized': 3,
}
NUM_PROCESSING_ORIGINS = len(PROCESSING_ORIGIN_VOCAB)
LASER_BIN_VOCAB = {
    'unknown': 0, 'not_applicable': 1, '488_nm': 2,
    '514_532_nm': 3, '633_nm': 4, '785_nm': 5, 'other': 6,
}
NUM_LASER_BINS = len(LASER_BIN_VOCAB)
METADATA_SOURCE_VOCAB = {'unknown': 0, 'nist': 1, 'sdbs': 2}
NUM_METADATA_SOURCES = len(METADATA_SOURCE_VOCAB)

_PHASE_TO_STATE = {
    'gas': 'gas',
    'liquid': 'liquid',
    'solution': 'solution',
    'solid': 'solid',
    'solidified': 'solid',
    'semi-solid': 'solid',
    'film': 'film',
}

_CONDITION_TO_METADATA = {
    'KBR DISC': ('solid', 'kbr_disc'),
    'NUJOL MULL': ('mull', 'nujol_mull'),
    'POWDER': ('solid', 'powder'),
    'LIQUID FILM': ('film', 'liquid_film'),
    'LIQUID': ('liquid', 'unknown'),
    'CCL4 SOLUTION': ('solution', 'ccl4_solution'),
}


l2_tensor = CartesianTensor('ij')
l3_tensor = CartesianTensor("ijk=ikj")     # 2×1o+1×2e+1×3o → 3×3×3  j↔k sym

l2_rtp = l2_tensor.reduced_tensor_products()
l3_rtp = l3_tensor.reduced_tensor_products()


def l2convert(x):
    if x.shape[-1] == 6: # xx, xy, yy, zx, zy, zz
        # x shape: (N, 6) -> (N, 3, 3)
        res = torch.zeros((x.shape[0], 3, 3), device=x.device)
        res[:, 0, 0] = x[:, 0] # xx
        res[:, 0, 1] = res[:, 1, 0] = x[:, 1] # xy
        res[:, 1, 1] = x[:, 2] # yy
        res[:, 0, 2] = res[:, 2, 0] = x[:, 3] # xz
        res[:, 1, 2] = res[:, 2, 1] = x[:, 4] # yz
        res[:, 2, 2] = x[:, 5] # zz
        return res

    elif x.shape[-1] == 3:
        return x

    else:
        raise ValueError('invalid shape of l2 tensor')

def l3convert(x):
    assert isinstance(x, torch.Tensor), "Input must be a torch.Tensor"
    if x.shape[-1] == 6:
        # x shape: (N, 3, 6) -> (N, 3, 3, 3)
        res = torch.zeros(len(x), 3, 3, 3, dtype=x.dtype, device=x.device)
        row_id, col_id = torch.tril_indices(3, 3)
        res[:, :, row_id, col_id] = x
        res += torch.triu(res.tril_().permute(0, 1, -1, -2), diagonal=1)
        return res

    elif x.shape[-1] == 3:
        return x

    else:
        raise ValueError(f'invalid shape of l3 tensor, shape is {x.shape}')


class LmdbDataset(Dataset):
    def __init__(self, lmdb_path):
        self.lmdb_path = lmdb_path
        assert os.path.isfile(self.lmdb_path), "{} not found".format(self.lmdb_path)

        env = self._connect_db()
        with env.begin() as txn:
            length_data = txn.get(b"length")
            if length_data:
                self.num_samples = pickle.loads(length_data)
            else:
                print('length has not been pre-calculated, it may take a time to prepare')
                self.num_samples = txn.stat()['entries']

        env.close()
        self.env = None

    def _connect_db(self):
        return lmdb.open(
            self.lmdb_path,
            subdir=False, readonly=True,
            lock=False, readahead=False,
            meminit=False, max_readers=256
        )

    def __len__(self):
        return self.num_samples

class PeptideStageADataset(LmdbDataset):
    """Peptide Gaussian tensors / energy-force traces without synthetic labels."""

    @lru_cache(maxsize=64)
    def __getitem__(self, idx):
        from .graph import radius_directed_edges
        if self.env is None:
            self.env = self._connect_db()
        with self.env.begin() as transaction:
            raw = transaction.get(str(idx).encode())
        if raw is None:
            raise IndexError(idx)
        record = pickle.loads(raw)
        pos = torch.as_tensor(record['pos'], dtype=torch.float32)
        edge_index = radius_directed_edges(pos, cutoff=5.0)
        data = dict(pos=pos, x=torch.as_tensor(record['z'], dtype=torch.long),
                    edge_index=edge_index, natoms=len(pos))
        for source, target in (('energy', 'energy'), ('force', 'forces'), ('dipole', 'dipole')):
            if source in record:
                data[target] = torch.as_tensor(record[source], dtype=torch.float32)
        if 'energy' in data:
            data['energy'] = data['energy'].reshape(1, 1)
        if 'hessian' in record:
            n = len(pos)
            hessian = torch.as_tensor(record['hessian'], dtype=torch.float32).reshape(n, 3, n, 3)
            diagonal = torch.arange(n)
            data['Hi'] = hessian[diagonal, :, diagonal, :]
            source, target = edge_index
            data['Hij'] = hessian[target, :, source, :]
        for item in ('Hi', 'Hij', 'dedipole'):
            if item in record:
                data[item] = torch.as_tensor(record[item], dtype=torch.float32)
            if item in data:
                data[f'{item}_irreps'] = l2_tensor.from_cartesian(data[item], rtp=l2_rtp)
        if 'depolar' in record:
            data['depolar'] = torch.as_tensor(record['depolar'], dtype=torch.float32)
            data['depolar_irreps'] = l3_tensor.from_cartesian(data['depolar'], rtp=l3_rtp)
        return Data(**data)


class QMe14SDataset(LmdbDataset):
    def __init__(self, lmdb_path):
        super().__init__(lmdb_path)

    @lru_cache(maxsize=512)
    def __getitem__(self, idx):
        if self.env is None:
            self.env = self._connect_db()

        with self.env.begin() as txn:

            key = f"{idx}".encode("ascii")
            pickled_data = txn.get(key)

            if pickled_data is None:
                raise IndexError(f"Index {idx} not found in LMDB")

            data = pickle.loads(pickled_data)

        if torch_geometric.__version__ < "2.0":
            raise ImportError(f'noly support torch_geometric >= 2.0, your are using {torch_geometric.__version__}')

        data_dict = {
            'pos': torch.as_tensor(data.pos, dtype=torch.float32).reshape(-1, 3),
            'x': torch.as_tensor(data.z, dtype=torch.long),
            'dipole': torch.as_tensor(data.dipole, dtype=torch.float32).reshape(-1, 3),
            'edge_index': torch.as_tensor(data.edge_index, dtype=torch.long),
            'natoms': len(data.pos),
            }

        if 'atomization_energy' in data:
            data_dict['energy'] = torch.as_tensor(data.atomization_energy, dtype=torch.float32).reshape(-1, 1)
        if 'force' in data:
            data_dict['forces'] = torch.as_tensor(data.force, dtype=torch.float32).reshape(-1, 3)

        if 'Hii' in data:
            data['Hi'] = data['Hii']

        for item in ['polar', 'Hi', 'Hij', 'dedipole']:
            if item in data:
                cartesian_tensor = l2convert(data[item])
                data_dict[f'{item}_irreps'] = l2_tensor.from_cartesian(cartesian_tensor, rtp=l2_rtp)
                data_dict[item] = torch.as_tensor(data[item], dtype=torch.float32)

        for item in ['depolar']:
            if item in data:
                cartesian_tensor = l3convert(data[item])
                data_dict[f'{item}_irreps'] = l3_tensor.from_cartesian(cartesian_tensor, rtp=l3_rtp)
                data_dict[item] = torch.as_tensor(data[item], dtype=torch.float32)

        return Data(**data_dict)


class QM9SDataset(LmdbDataset):
    def __init__(self, lmdb_path):
        super().__init__(lmdb_path)

    @lru_cache(maxsize=512)
    def __getitem__(self, idx):
        if self.env is None:
            self.env = self._connect_db()

        with self.env.begin() as txn:

            key = f"{idx}".encode("ascii")
            pickled_data = txn.get(key)

            if pickled_data is None:
                raise IndexError(f"Index {idx} not found in LMDB")

            data = pickle.loads(pickled_data)

        if torch_geometric.__version__ < "2.0":
            raise ImportError(f'noly support torch_geometric >= 2.0, your are using {torch_geometric.__version__}')

        data_dict = {
            'pos': torch.as_tensor(data.pos, dtype=torch.float32).reshape(-1, 3),
            'x': torch.as_tensor(data.z, dtype=torch.long),
            'dipole': torch.as_tensor(data.dipole, dtype=torch.float32).reshape(-1, 3),
            'energy': torch.as_tensor(data.energy, dtype=torch.float32).reshape(-1, 1),
            'natoms': len(data.pos),
            'edge_index': torch.as_tensor(data.edge_index, dtype=torch.long),
            }

        for item in ['polar', 'Hi', 'Hij', 'dedipole', 'quadrupole']:
            if item in data:
                cartesian_tensor = l2convert(data[item])
                data_dict[f'{item}_irreps'] = l2_tensor.from_cartesian(cartesian_tensor, rtp=l2_rtp)
                data_dict[item] = torch.as_tensor(data[item], dtype=torch.float32)

        for item in ['depolar', 'octapole', 'hyperpolar']:
            if item in data:
                cartesian_tensor = l3convert(data[item])
                data_dict[f'{item}_irreps'] = l3_tensor.from_cartesian(cartesian_tensor, rtp=l3_rtp)
                data_dict[item] = torch.as_tensor(data[item], dtype=torch.float32)

        return Data(**data_dict)


def _encode_categorical(value, vocab, default=0):
    """Look up a string value in a vocab dict; default to 0 on miss/None/empty."""
    if value is None or value == '':
        return default
    return vocab.get(value, default)


def _encode_experimental_metadata(record):
    """Unify NIST phase and SDBS condition without modifying source LMDBs."""
    has_canonical = ('physical_state_canonical' in record or
                     'preparation_canonical' in record)
    state = record.get('physical_state_canonical', 'unknown')
    preparation = record.get('preparation_canonical', 'unknown')
    if (has_canonical and state in PHYSICAL_STATE_VOCAB and
            preparation in PREPARATION_VOCAB):
        return PHYSICAL_STATE_VOCAB[state], PREPARATION_VOCAB[preparation]
    state = 'unknown'
    preparation = 'unknown'
    phase = record.get('phase')
    if isinstance(phase, str):
        state = _PHASE_TO_STATE.get(phase.strip().lower(), 'unknown')
    condition = record.get('condition')
    if isinstance(condition, str):
        condition_metadata = _CONDITION_TO_METADATA.get(
            condition.strip().upper())
        if condition_metadata is not None:
            state, preparation = condition_metadata
    return PHYSICAL_STATE_VOCAB[state], PREPARATION_VOCAB[preparation]


class ExpSpecDataset(LmdbDataset):
    """
    Dataset for molecular-to-spectrum regression.
    """

    def __init__(self, lmdb_path):
        super().__init__(lmdb_path)

        if ('expspec' in lmdb_path or 'harmospec' in lmdb_path
                or 'peptide-raman' in lmdb_path):
            target_keys = ('ir', 'raman', 'exp_ir', 'exp_raman')
        elif 'nist' in lmdb_path:
            target_keys = ('ir', 'exp_ir')
        elif 'wiley' in lmdb_path:
            target_keys = ('raman', 'exp_raman')
        else:
            raise ValueError(f"Cannot infer target_keys from {lmdb_path}")
        self.target_keys = target_keys

    @lru_cache(maxsize=512)
    def __getitem__(self, idx):
        if self.env is None:
            self.env = self._connect_db()

        with self.env.begin() as txn:
            key = f"{idx}".encode("ascii")
            pickled_data = txn.get(key)
            if pickled_data is None:
                raise IndexError(f"Index {idx} not found in LMDB")
            data = pickle.loads(pickled_data)

        is_harmospec_v3 = str(
            data.get('schema_version', '')).startswith('harmospec-v3.')
        smiles = data.get('canonical_smiles') if is_harmospec_v3 else data.get('smiles')
        if not smiles:
            raise KeyError(f"Entry {idx} has no molecular SMILES")

        node_attr, edge_index, edge_attr = smile2graph(smiles)

        data_dict = {
            'x': node_attr,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            # The first 54 atom features are the atomic-number one-hot used by
            # smile2graph.  Keep graph atom identity aligned with RDKit node
            # order instead of assuming equilibrium-geometry atom order.
            'graph_atomic_numbers': node_attr[:, :54].argmax(dim=-1).long() + 1,
            'mask': torch.as_tensor(
                data['valid_mask'] if is_harmospec_v3 else data['mask'],
                dtype=torch.bool).unsqueeze(0),
            }

        # Peak-set HarmoNet schema.  Arrays stay ragged in each PyG Data
        # object and are concatenated by the batch collator; ``num_modes``
        # allows the model to reconstruct a dense padded token batch.
        peak_keys = (
            'mode_frequency', 'mode_ir_intensity', 'mode_raman_activity',
        )
        present_peak_keys = [key for key in peak_keys if key in data]
        if present_peak_keys:
            if len(present_peak_keys) != len(peak_keys):
                missing = sorted(set(peak_keys) - set(present_peak_keys))
                raise KeyError(f"Entry {idx} has incomplete peak schema; missing {missing}")
            frequency = np.asarray(data['mode_frequency'], dtype=np.float32).reshape(-1)
            ir_intensity = np.asarray(data['mode_ir_intensity'], dtype=np.float32).reshape(-1)
            raman_activity = np.asarray(data['mode_raman_activity'], dtype=np.float32).reshape(-1)
            if not (len(frequency) == len(ir_intensity) == len(raman_activity)):
                raise ValueError(f"Entry {idx} peak arrays have inconsistent lengths")
            mode_id = np.asarray(data.get('mode_id', np.arange(len(frequency))), dtype=np.int64).reshape(-1)
            if len(mode_id) != len(frequency):
                raise ValueError(f"Entry {idx} mode_id has inconsistent length")
            valid = (
                np.isfinite(frequency) & np.isfinite(ir_intensity) & np.isfinite(raman_activity)
                & (frequency >= 200.0) & (frequency <= 4200.0)
            )
            if not np.any(valid):
                raise ValueError(f"Entry {idx} has no valid harmonic modes in [200, 4200] cm^-1")
            data_dict.update({
                'mode_frequency': torch.from_numpy(frequency[valid, None]),
                'mode_ir_intensity': torch.from_numpy(np.clip(ir_intensity[valid, None], 0, None)),
                'mode_raman_activity': torch.from_numpy(np.clip(raman_activity[valid, None], 0, None)),
                'mode_id': torch.from_numpy(mode_id[valid, None]),
                'num_modes': torch.tensor([int(valid.sum())], dtype=torch.long),
            })
            if all(key in data for key in ('atomic_numbers', 'coordinates')):
                atomic_numbers = np.asarray(data['atomic_numbers'], dtype=np.int64).reshape(-1)
                coordinates = np.asarray(data['coordinates'], dtype=np.float32).reshape(-1, 3)
                if coordinates.shape != (len(atomic_numbers), 3):
                    raise ValueError(
                        f"Entry {idx} has invalid equilibrium geometry: "
                        f"coordinates={coordinates.shape}, atoms={len(atomic_numbers)}"
                    )
                data_dict.update({
                    'vibration_atomic_numbers': torch.from_numpy(atomic_numbers),
                    'vibration_coordinates': torch.from_numpy(coordinates),
                    'vibration_num_atoms': torch.tensor([len(atomic_numbers)], dtype=torch.long),
                })
                if 'atomic_masses' in data and 'mode_displacements_normalized' in data:
                    masses = np.asarray(data['atomic_masses'], dtype=np.float32).reshape(-1)
                    normalized = np.asarray(
                        data['mode_displacements_normalized'], dtype=np.float32)
                    expected = (len(frequency), len(atomic_numbers), 3)
                    if len(masses) != len(atomic_numbers) or normalized.shape != expected:
                        raise ValueError(
                            f"Entry {idx} has inconsistent vibration-mode geometry")
                    data_dict['vibration_atomic_masses'] = torch.from_numpy(masses)
                    data_dict['mode_displacements_normalized'] = torch.from_numpy(
                        normalized[valid].reshape(-1, 3))

        # Expose requested keys; pad missing ones with NaN so mixed batches
        # (e.g. NIST IR + Wiley Raman) can be collated by PyG.
        if is_harmospec_v3:
            modality_name = data.get('modality')
            if modality_name not in {'ir', 'raman'}:
                raise ValueError(
                    f"Entry {idx} has invalid v3 modality {modality_name!r}")
            harmonic = torch.as_tensor(
                data['harmonic_spectrum'], dtype=torch.float32).reshape(1, 1024)
            experimental = torch.as_tensor(
                data['experimental_spectrum'], dtype=torch.float32).reshape(1, 1024)
            for key in self.target_keys:
                expected = key.removeprefix('exp_')
                if expected != modality_name:
                    value = torch.full((1, 1024), float('nan'), dtype=torch.float32)
                else:
                    value = experimental if key.startswith('exp_') else harmonic
                data_dict[key] = value
        else:
            for key in self.target_keys:
                if key in data:
                    data_dict[key] = torch.as_tensor(
                        data[key], dtype=torch.float32).unsqueeze(0)
                else:
                    data_dict[key] = torch.full(
                        (1, 1024), float('nan'), dtype=torch.float32)

        # Per-sample modality flag for models to select IR/Raman branch.
        # 0 = IR, 1 = Raman; inferred from which experimental target exists.
        if is_harmospec_v3:
            data_dict['modality'] = torch.tensor(
                0 if data['modality'] == 'ir' else 1, dtype=torch.long)
        elif 'exp_ir' in data:
            data_dict['modality'] = torch.tensor(0, dtype=torch.long)
        elif 'exp_raman' in data:
            data_dict['modality'] = torch.tensor(1, dtype=torch.long)
        else:
            raise KeyError(f"Entry {idx} has neither 'exp_ir' nor 'exp_raman'")

        # Categorical metadata (NIST only). 0 = unknown, so the embedding
        # learns an "ignore" default for samples that don't carry this info
        # (e.g. all Wiley samples in expspec).
        instrument_id = _encode_categorical(
            data.get('instrument_family'), INSTRUMENT_FAMILY_VOCAB)
        spec_id = instrument_id or _encode_categorical(
            data.get('spectrometer'), SPECTROMETER_VOCAB)
        phase_id = _encode_categorical(data.get('phase'), PHASE_VOCAB)
        state_id, preparation_id = _encode_experimental_metadata(data)
        data_dict['spectrometer'] = torch.tensor(spec_id,  dtype=torch.long)
        data_dict['phase'] = torch.tensor(phase_id, dtype=torch.long)
        data_dict['physical_state'] = torch.tensor(state_id, dtype=torch.long)
        data_dict['preparation'] = torch.tensor(preparation_id, dtype=torch.long)
        data_dict['matrix'] = torch.tensor(_encode_categorical(
            data.get('matrix_canonical'), MATRIX_VOCAB), dtype=torch.long)
        data_dict['instrument_family'] = torch.tensor(
            instrument_id, dtype=torch.long)
        data_dict['resolution_bin'] = torch.tensor(_encode_categorical(
            data.get('resolution_bin'), RESOLUTION_BIN_VOCAB), dtype=torch.long)
        data_dict['processing_origin'] = torch.tensor(_encode_categorical(
            data.get('processing_origin'), PROCESSING_ORIGIN_VOCAB), dtype=torch.long)
        data_dict['laser_bin'] = torch.tensor(_encode_categorical(
            data.get('laser_bin'), LASER_BIN_VOCAB), dtype=torch.long)
        data_dict['metadata_source'] = torch.tensor(_encode_categorical(
            data.get('metadata_source'), METADATA_SOURCE_VOCAB), dtype=torch.long)

        # Metadata-v2 remains semantic in LMDB and is tensorized only by the
        # shared collater. Legacy scalar aliases above keep v1 checkpoints
        # loadable while the new factory series is introduced.
        if data.get('metadata_version') in {
                'harmospec-metadata-v2', 'harmospec-metadata-v3'}:
            metadata_fields = (
                'sample_phase', 'preparation', 'matrix_high', 'matrix_low',
                'matrix_boundary_cm1', 'measurement_mode',
                'instrument_architecture', 'coupled_technique',
                'apodization_type', 'signal_origin', 'collection',
                'resolution_cm1', 'sampling_interval_high_cm1',
                'sampling_interval_low_cm1', 'sampling_boundary_cm1',
                'laser_wavelength_nm', 'concentration_value', 'temperature_k',
                'concentration_unit', 'pressure_mmhg', 'flow_rate_l_min',
                'processing_flags',
                'metadata_availability', 'metadata_inferred',
                'metadata_available',
            )
            data_dict['metadata_record'] = {
                field: data.get(field) for field in metadata_fields}

        # External IR baselines use their official graph contracts,
        # precomputed offline by build_external_baselines.py.  The
        # generic ``edges`` name intentionally avoids PyG's automatic
        # edge-index offsetting; each model rebuilds offsets from num_nodes.
        external_float_fields = (
            'spec2spec_embedding',
            'molspectra_x', 'molspectra_edge_attr', 'molspectra_rwse',
            'graphormer_x', 'pasgen_x', 'pasgen_edge_attr',
            'chemprop_x', 'chemprop_bond_x', 'chemprop_phase_features',
        )
        external_long_fields = (
            'spec2spec_num_atoms',
            'molspectra_edges', 'molspectra_spd_flat',
            'molspectra_hdse_flat', 'molspectra_num_nodes',
            'molspectra_num_edges', 'molspectra_atomic_numbers',
            'graphormer_in_degree',
            'graphormer_out_degree', 'graphormer_spatial_flat',
            'graphormer_edge_path_flat', 'graphormer_num_nodes',
            'graphormer_max_hops', 'graphormer_phase_code',
            'graphormer_feature_version',
            'pasgen_edges', 'pasgen_num_nodes', 'pasgen_num_edges',
            'pasgen_feature_version',
            'chemprop_edges', 'chemprop_reverse', 'chemprop_num_nodes',
            'chemprop_num_edges', 'chemprop_feature_version',
        )
        for field in external_float_fields:
            if field in data:
                data_dict[field] = torch.as_tensor(data[field], dtype=torch.float32)
        for field in external_long_fields:
            if field in data:
                data_dict[field] = torch.as_tensor(data[field], dtype=torch.long)

        return Data(**data_dict)


class Dataloader:
    def __init__(self,
                 ds,
                 data_dir='',
                 target_keys=None,
                 device='cpu',
                 ):

        self.ds = ds
        self.target_keys = target_keys
        self.data_dir = data_dir
        self.device = device
        self.mode = 'train'  # default; overwritten by generate_dataloader()

    def generate_dataset(self, verbose=False):
        if verbose:
            print(f'[train set] = {self.ds} | [target keys] = {self.target_keys}')

        if self.ds.startswith('peptide-stage-a-'):
            self.dataset = PeptideStageADataset(f'{self.data_dir}/{self.ds}/{self.mode}.lmdb')
        elif self.ds.startswith('qme14s'):
            self.dataset = QMe14SDataset(f'{self.data_dir}/{self.ds}/{self.mode}.lmdb')
        elif self.ds.startswith('qm9s'):
            self.dataset = QM9SDataset(f'{self.data_dir}/{self.ds}/{self.mode}.lmdb')
        elif (self.ds in ('wiley', 'nist', 'expspec', 'expspec-scaffold')
              or self.ds.startswith('harmospec')
              or self.ds.startswith('peptide-raman')
              or self.ds.endswith(('-predicted', '-predict'))):
            self.dataset = ExpSpecDataset(
                lmdb_path=f'{self.data_dir}/{self.ds}/{self.mode}.lmdb')
        else:
            raise KeyError(f'Unknown dataset: {self.ds}')

    def generate_dataloader(self,
                            mode='train',
                            batch_size=16,
                            num_workers=8,
                            ddp=False):

        self.mode = mode
        self.generate_dataset()
        shuffle = True if mode == 'train' else False

        collater = metadata_collater_for_lmdb(self.dataset.lmdb_path)
        loader_class = TorchDataLoader if collater is not None else DataLoader
        collate_kwargs = {'collate_fn': collater} if collater is not None else {}

        if ddp:
            data_sampler = DistributedSampler(self.dataset, shuffle=shuffle)
            dataloader = loader_class(
                self.dataset, batch_size=batch_size, sampler=data_sampler,
                num_workers=num_workers, pin_memory=True,
                persistent_workers=(num_workers > 0), **collate_kwargs)

            if self.mode == 'train':
                return dataloader, data_sampler
            else:
                return dataloader
        else:
            dataloader = loader_class(
                self.dataset, batch_size=batch_size, num_workers=num_workers,
                shuffle=shuffle, pin_memory=True, **collate_kwargs)
            return dataloader
