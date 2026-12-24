"""Clean-room feature adapters for external spectrum baselines.

The feature contracts follow the public reference implementations at
https://github.com/lzjforyou/MolSpectra and
https://github.com/HopkinsLaboratory/Graphormer-IR,
https://github.com/ngs00/PASGeN, and
https://github.com/gfm-collab/chemprop-IR.  This module deliberately does not
import those projects, DGL, fairseq, or their training code.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import networkx as nx
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Lipinski, rdMolDescriptors


MOLSPECTRA_ATOM_DIM = 62
MOLSPECTRA_BOND_DIM = 21
GRAPHORMER_ATOM_DIM = 45
PASGEN_ATOM_DIM = 217
PASGEN_BOND_DIM = 23
CHEMPROP_ATOM_DIM = 133
CHEMPROP_BOND_DIM = 14
CHEMPROP_DIRECTED_BOND_DIM = CHEMPROP_ATOM_DIM + CHEMPROP_BOND_DIM

_MS_ELEMENTS = (
    "F", "Hg", "Cl", "Pt", "As", "I", "Co", "C", "Se", "Gd", "Au",
    "Si", "H", "P", "V", "O", "T", "Sb", "Cu", "Sn", "Ag", "N",
    "Cr", "S", "B", "Fe", "Br",
)
_GRAPHORMER_ELEMENTS = ("H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I")
_PASGEN_HYBRIDIZATIONS = ("SP", "SP2", "SP3", "SP3D", "SP3D2")
_PASGEN_FORMAL_CHARGES = tuple(str(value) for value in range(-4, 5))
_PASGEN_BOND_TYPES = (
    "UNSPECIFIED", "SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE",
    "QUINTUPLE", "HEXTUPLE", "ONEANDAHALF", "TWOANDAHALF",
    "THREEANDAHALF", "FOURANDAHALF", "FIVEANDAHALF", "AROMATIC",
    "IONIC", "HYDROGEN", "THREECENTER", "DATIVEONE", "DATIVE",
    "DATIVEL", "DATIVER", "OTHER", "ZERO", "SELF",
)
_CHEMPROP_ATOMIC_NUMBERS = tuple(range(100))
_CHEMPROP_DEGREES = tuple(range(6))
_CHEMPROP_FORMAL_CHARGES = (-1, -2, 1, 2, 0)
_CHEMPROP_CHIRAL_TAGS = tuple(range(4))
_CHEMPROP_HYDROGENS = tuple(range(5))
_CHEMPROP_HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)


def _one_hot(value, choices):
    return [float(value == choice) for choice in choices]


def _one_hot_unknown(value, choices):
    """Chemprop's one-hot encoding with a final out-of-vocabulary slot."""
    encoded = [0.0] * (len(choices) + 1)
    try:
        index = choices.index(value)
    except ValueError:
        index = -1
    encoded[index] = 1.0
    return encoded


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if np.isfinite(value) else 0.0


def _ring_size_one_hot(item):
    size = 0
    for candidate in (10, 9, 8, 7, 6, 5, 4, 3):
        if item.IsInRingSize(candidate):
            size = candidate
            break
    return _one_hot(size, (0, 3, 4, 5, 6, 7, 8, 9, 10))


def _molspectra_atom_features(mol):
    AllChem.ComputeGasteigerCharges(mol)
    crippen = Crippen._GetAtomContribs(mol)
    tpsa = rdMolDescriptors._CalcTPSAContribs(mol)
    labute = rdMolDescriptors._CalcLabuteASAContribs(mol)[0]
    acceptors = {index for index, *_ in Lipinski._HAcceptors(mol)}
    donors = {index for index, *_ in Lipinski._HDonors(mol)}
    hetero = {index for index, *_ in Lipinski._Heteroatoms(mol)}
    rows = []
    for atom in mol.GetAtoms():
        index = atom.GetIdx()
        row = [float(atom.HasProp("_ChiralityPossible"))]
        row += _one_hot(atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else None, ("R", "S"))
        row += [_finite(crippen[index][0]), _finite(crippen[index][1])]
        row += _one_hot(atom.GetDegree(), (1, 2, 3, 4))
        row += _one_hot(atom.GetSymbol(), _MS_ELEMENTS)
        row += _one_hot(atom.GetFormalCharge(), (-1, 0, 1))
        row += [_finite(atom.GetProp("_GasteigerCharge"))]
        row += _one_hot(atom.GetHybridization(), (
            Chem.rdchem.HybridizationType.S,
            Chem.rdchem.HybridizationType.SP,
            Chem.rdchem.HybridizationType.SP2,
            Chem.rdchem.HybridizationType.SP3,
        ))
        row += [float(atom.GetIsAromatic()), float(index in acceptors),
                float(index in donors), float(index in hetero),
                _finite(labute[index]), atom.GetMass() / 100.0]
        row += _one_hot(atom.GetTotalNumHs(), (0, 1, 2, 3))
        row += _one_hot(atom.GetTotalValence(), (1, 2, 3, 4, 5, 6))
        row += [_finite(tpsa[index]), float(atom.IsInRing())]
        if len(row) != MOLSPECTRA_ATOM_DIM:
            raise RuntimeError(f"MolSpectra atom feature width is {len(row)}, expected 62")
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def _molspectra_bond_features(bond):
    rotatable = tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))) in {
        tuple(sorted(pair)) for pair in Lipinski._RotatableBonds(bond.GetOwningMol())
    }
    row = _one_hot(bond.GetStereo(), (
        Chem.rdchem.BondStereo.STEREONONE,
        Chem.rdchem.BondStereo.STEREOZ,
        Chem.rdchem.BondStereo.STEREOE,
    ))
    row += _one_hot(bond.GetBondType(), (
        Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC,
    ))
    row += [float(bond.GetIsConjugated()), float(rotatable)]
    row += _one_hot(bond.GetBondDir(), (
        Chem.rdchem.BondDir.NONE, Chem.rdchem.BondDir.ENDUPRIGHT,
        Chem.rdchem.BondDir.ENDDOWNRIGHT,
    ))
    row += _ring_size_one_hot(bond)
    if len(row) != MOLSPECTRA_BOND_DIM:
        raise RuntimeError(f"MolSpectra bond feature width is {len(row)}, expected 21")
    return row


def _directed_bonds(mol, feature_fn):
    edges, features = [], []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feature = feature_fn(bond)
        edges.extend(((begin, end), (end, begin)))
        features.extend((feature, feature))
    return np.asarray(edges, dtype=np.int64).reshape(-1, 2), np.asarray(features, dtype=np.float32)


def _shortest_path_matrix(mol):
    graph = nx.Graph()
    graph.add_nodes_from(range(mol.GetNumAtoms()))
    graph.add_edges_from((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds())
    n = mol.GetNumAtoms()
    spd = np.full((n, n), 30, dtype=np.int64)
    for source, distances in nx.all_pairs_shortest_path_length(graph):
        for target, distance in distances.items():
            spd[source, target] = min(distance, 30)
    return graph, spd


def _distance_matrices(mol):
    graph, spd = _shortest_path_matrix(mol)
    n = mol.GetNumAtoms()

    # MolSpectra calls communities.algorithms.girvan_newman on the dense
    # adjacency matrix and uses the modularity-optimal partition returned by
    # that implementation.  communities 3.0.0 still calls the NetworkX 2.x
    # spelling internally; provide only that compatibility alias rather than
    # changing its algorithm under NetworkX 3.x.
    if not hasattr(nx, "from_numpy_matrix"):
        nx.from_numpy_matrix = nx.from_numpy_array
    try:
        from communities.algorithms import girvan_newman
    except ImportError as error:
        raise ImportError(
            "MolSpectra HDSE requires communities==3.0.0; install the "
            "repository requirements before building baseline features"
        ) from error
    communities, _ = girvan_newman(nx.to_numpy_array(graph))
    assignment = {}
    for community, nodes in enumerate(communities):
        assignment.update({node: community for node in nodes})
    quotient = nx.quotient_graph(graph, communities, relabel=True)
    qdist = dict(nx.all_pairs_shortest_path_length(quotient))
    hdse = np.full((n, n), 10, dtype=np.int64)
    for source in range(n):
        for target in range(n):
            hdse[source, target] = min(
                qdist.get(assignment[source], {}).get(assignment[target], 10), 10)
    return spd, hdse


def _rwse(num_nodes, edges, steps=20):
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    if len(edges):
        adjacency[edges[:, 0], edges[:, 1]] = 1.0
    degree = adjacency.sum(axis=1, keepdims=True)
    transition = np.divide(adjacency, degree, out=np.zeros_like(adjacency), where=degree > 0)
    power = transition.copy()
    values = []
    for _ in range(steps):
        values.append(np.diag(power))
        power = power @ transition
    return np.stack(values, axis=1).astype(np.float32)


def molspectra_features(smiles):
    """Return the official MolSpectra-IR graph/structural feature contract."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    x = _molspectra_atom_features(mol)
    edges, edge_attr = _directed_bonds(mol, _molspectra_bond_features)
    if not len(edges):
        edge_attr = np.empty((0, MOLSPECTRA_BOND_DIM), dtype=np.float32)
    spd, hdse = _distance_matrices(mol)
    return {
        "molspectra_x": x,
        "molspectra_edges": edges,
        "molspectra_edge_attr": edge_attr,
        "molspectra_rwse": _rwse(len(x), edges),
        "molspectra_spd_flat": spd.reshape(-1),
        "molspectra_hdse_flat": hdse.reshape(-1),
        # Keep atom identity explicit so downstream models can safely align
        # the implicit-H MolSpectra graph with HarmoNet's explicit-H graph.
        # RDKit preserves the original atom order when Chem.AddHs is used,
        # but validating the atomic-number sequence avoids silently relying
        # on that implementation detail for unusual explicit-H SMILES.
        "molspectra_atomic_numbers": np.asarray(
            [atom.GetAtomicNum() for atom in mol.GetAtoms()],
            dtype=np.int64),
        "molspectra_num_nodes": np.asarray([len(x)], dtype=np.int64),
        "molspectra_num_edges": np.asarray([len(edges)], dtype=np.int64),
    }


def harmonet_graph_features(smiles):
    """Return only the MolSpectra-derived features used by HarmoNet.

    Unlike the faithful MolSpectra contract above, this internal ablation
    contract deliberately skips bond HDSE/Girvan--Newman because HarmoNet
    consumes only physicochemical atom descriptors, RWSE, and shortest-path
    distance bias.  This keeps full-dataset preparation lightweight and does
    not alter the published MolSpectra baseline.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    x = _molspectra_atom_features(mol)
    edges, _ = _directed_bonds(mol, _molspectra_bond_features)
    _, spd = _shortest_path_matrix(mol)
    return {
        "molspectra_x": x,
        "molspectra_rwse": _rwse(len(x), edges),
        "molspectra_spd_flat": spd.reshape(-1),
        "molspectra_atomic_numbers": np.asarray(
            [atom.GetAtomicNum() for atom in mol.GetAtoms()],
            dtype=np.int64),
        "molspectra_num_nodes": np.asarray([len(x)], dtype=np.int64),
    }


@lru_cache(maxsize=4)
def _pasgen_element_embeddings(path):
    """Load PASGeN's published 200-D MatScholar element vectors."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"PASGeN MatScholar embeddings not found: {path}. "
            "Use the repository resource under "
            "datasets/external_resources/PASGeN/ or pass --pasgen-embedding.")
    payload = json.loads(path.read_text())
    periodic_table = Chem.GetPeriodicTable()
    rows = []
    for atomic_number in range(1, 101):
        symbol = periodic_table.GetElementSymbol(atomic_number)
        if symbol not in payload:
            raise KeyError(
                f"PASGeN embedding file has no vector for element {symbol}")
        vector = np.asarray(payload[symbol], dtype=np.float32)
        if vector.shape != (200,):
            raise ValueError(
                f"PASGeN element {symbol} has shape {vector.shape}, expected (200,)")
        rows.append(vector)
    return np.stack(rows)


def pasgen_features(smiles, element_embedding_path):
    """Return the explicit-H graph contract used by the public PASGeN code."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    embeddings = _pasgen_element_embeddings(str(element_embedding_path))

    atom_features = []
    for atom in mol.GetAtoms():
        atomic_number = atom.GetAtomicNum()
        if not 1 <= atomic_number <= len(embeddings):
            raise ValueError(
                f"PASGeN supports atomic numbers 1-{len(embeddings)}, got "
                f"{atomic_number} in {smiles!r}")
        row = embeddings[atomic_number - 1].tolist()
        row += _one_hot(str(atom.GetHybridization()), _PASGEN_HYBRIDIZATIONS)
        row += _one_hot(str(atom.GetFormalCharge()), _PASGEN_FORMAL_CHARGES)
        row += [float(atom.GetIsAromatic()), float(atom.GetDegree()),
                float(atom.GetTotalNumHs())]
        if len(row) != PASGEN_ATOM_DIM:
            raise RuntimeError(
                f"PASGeN atom feature width is {len(row)}, expected "
                f"{PASGEN_ATOM_DIM}")
        atom_features.append(row)

    edges, edge_features = [], []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feature = _one_hot(str(bond.GetBondType()), _PASGEN_BOND_TYPES)
        edges.extend(((begin, end), (end, begin)))
        edge_features.extend((feature, feature))
    # The reference drops bondless records before adding loops.  HarmoSpec has
    # nine such train records, so retain the fixed split by representing them
    # with the same SELF edge used for every other PASGeN atom.
    for index in range(mol.GetNumAtoms()):
        edges.append((index, index))
        edge_features.append(_one_hot("SELF", _PASGEN_BOND_TYPES))

    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    edge_features = np.asarray(edge_features, dtype=np.float32)
    return {
        "pasgen_x": np.asarray(atom_features, dtype=np.float32),
        "pasgen_edges": edges,
        "pasgen_edge_attr": edge_features,
        "pasgen_num_nodes": np.asarray([len(atom_features)], dtype=np.int64),
        "pasgen_num_edges": np.asarray([len(edges)], dtype=np.int64),
        "pasgen_feature_version": np.asarray([1], dtype=np.int64),
    }


def _graphormer_atom_features(mol):
    AllChem.ComputeGasteigerCharges(mol)
    rows = []
    for atom in mol.GetAtoms():
        row = _one_hot(atom.GetSymbol(), _GRAPHORMER_ELEMENTS)
        row += _one_hot(atom.GetFormalCharge(), tuple(range(-2, 4)))
        row += _one_hot(atom.GetHybridization(), (
            Chem.rdchem.HybridizationType.S, Chem.rdchem.HybridizationType.SP,
            Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3,
            Chem.rdchem.HybridizationType.SP3D, Chem.rdchem.HybridizationType.SP3D2,
        ))
        # Preserve the reference implementation's single binary aromatic scalar.
        row += [float(not atom.GetIsAromatic())]
        row += _one_hot(atom.GetTotalNumHs(), tuple(range(5)))
        row += _one_hot(
            int(atom.GetValence(Chem.ValenceType.EXPLICIT)), tuple(range(7)))
        row += _one_hot(atom.GetDegree(), tuple(range(7)))
        row += [_finite(atom.GetProp("_GasteigerCharge")), atom.GetMass() * 100.0]
        if len(row) != GRAPHORMER_ATOM_DIM:
            raise RuntimeError(f"Graphormer atom feature width is {len(row)}, expected 45")
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def graphormer_phase_code(record):
    """Map HarmoSpec-v2 semantics to Graphormer-IR's five phase-node codes."""
    phase = str(record.get("sample_phase") or record.get("phase") or "").lower()
    preparation = str(record.get("preparation") or "").lower()
    matrix = " ".join(str(record.get(key) or "").lower()
                      for key in ("matrix_high", "matrix_low", "matrix_canonical"))
    if phase == "gas":
        return 104
    if "mull" in preparation or "nujol" in matrix:
        return 100
    if "ccl4" in matrix or "solution" in preparation:
        return 101
    if "film" in preparation or phase == "liquid":
        return 102
    if any(token in preparation + " " + matrix for token in ("kbr", "kcl", "pellet", "disc")):
        return 103
    return 0


def chemprop_phase_features(record):
    """Return Chemprop-IR's published five phase/solvent indicators.

    The column order is exactly ``gas, liquid, KBr, nujol mull, CCl4``.
    HarmoSpec records outside these five classes receive the all-zero unknown
    vector instead of being discarded.
    """
    code_to_index = {104: 0, 102: 1, 103: 2, 100: 3, 101: 4}
    encoded = np.zeros(5, dtype=np.float32)
    index = code_to_index.get(graphormer_phase_code(record))
    if index is not None:
        encoded[index] = 1.0
    return encoded


def _chemprop_atom_features(atom):
    row = _one_hot_unknown(
        atom.GetAtomicNum() - 1, _CHEMPROP_ATOMIC_NUMBERS)
    row += _one_hot_unknown(atom.GetTotalDegree(), _CHEMPROP_DEGREES)
    row += _one_hot_unknown(
        atom.GetFormalCharge(), _CHEMPROP_FORMAL_CHARGES)
    row += _one_hot_unknown(
        int(atom.GetChiralTag()), _CHEMPROP_CHIRAL_TAGS)
    row += _one_hot_unknown(
        int(atom.GetTotalNumHs()), _CHEMPROP_HYDROGENS)
    row += _one_hot_unknown(
        atom.GetHybridization(), _CHEMPROP_HYBRIDIZATIONS)
    row += [float(atom.GetIsAromatic()), atom.GetMass() * 0.01]
    if len(row) != CHEMPROP_ATOM_DIM:
        raise RuntimeError(
            f"Chemprop atom feature width is {len(row)}, expected "
            f"{CHEMPROP_ATOM_DIM}")
    return row


def _chemprop_bond_features(bond):
    bond_type = bond.GetBondType()
    row = [
        0.0,
        float(bond_type == Chem.rdchem.BondType.SINGLE),
        float(bond_type == Chem.rdchem.BondType.DOUBLE),
        float(bond_type == Chem.rdchem.BondType.TRIPLE),
        float(bond_type == Chem.rdchem.BondType.AROMATIC),
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]
    row += _one_hot_unknown(int(bond.GetStereo()), tuple(range(6)))
    if len(row) != CHEMPROP_BOND_DIM:
        raise RuntimeError(
            f"Chemprop bond feature width is {len(row)}, expected "
            f"{CHEMPROP_BOND_DIM}")
    return row


def chemprop_ir_features(smiles, record, phase_mean=None, phase_std=None):
    """Return the public Chemprop-IR D-MPNN feature contract.

    The reference IR fork explicitly adds hydrogens and initializes every
    directed bond message from ``concat(source_atom, bond)``.  Reverse-edge
    indices are stored explicitly so the model can reproduce Chemprop's
    non-backtracking message update without reconstructing graph topology.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    atoms = np.asarray([
        _chemprop_atom_features(atom) for atom in mol.GetAtoms()
    ], dtype=np.float32)

    edges, bond_inputs, reverse = [], [], []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_feature = _chemprop_bond_features(bond)
        first = len(edges)
        edges.extend(((begin, end), (end, begin)))
        bond_inputs.extend((
            atoms[begin].tolist() + bond_feature,
            atoms[end].tolist() + bond_feature,
        ))
        reverse.extend((first + 1, first))

    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    bond_inputs = np.asarray(
        bond_inputs, dtype=np.float32).reshape(
            -1, CHEMPROP_DIRECTED_BOND_DIM)
    reverse = np.asarray(reverse, dtype=np.int64)
    phase = chemprop_phase_features(record)
    if phase_mean is not None or phase_std is not None:
        if phase_mean is None or phase_std is None:
            raise ValueError("phase_mean and phase_std must be provided together")
        mean = np.asarray(phase_mean, dtype=np.float32)
        std = np.asarray(phase_std, dtype=np.float32)
        if mean.shape != (5,) or std.shape != (5,):
            raise ValueError("Chemprop phase statistics must have shape (5,)")
        phase = (phase - mean) / std

    return {
        "chemprop_x": atoms,
        "chemprop_bond_x": bond_inputs,
        "chemprop_edges": edges,
        "chemprop_reverse": reverse,
        "chemprop_num_nodes": np.asarray([len(atoms)], dtype=np.int64),
        "chemprop_num_edges": np.asarray([len(edges)], dtype=np.int64),
        "chemprop_phase_features": phase.astype(np.float32),
        "chemprop_feature_version": np.asarray([1], dtype=np.int64),
    }


_GRAPHORMER_BOND_TYPES = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)
_GRAPHORMER_BOND_STEREO = (
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOCIS,
    Chem.rdchem.BondStereo.STEREOTRANS,
)


def _graphormer_bond_hash(bond, is_global=False):
    """Reproduce Graphormer-IR's 96-class one-hot-to-integer hash.

    The reference enumerates bond type (4), ring membership (2), a reversed
    list of the six DGL-LifeSci stereo basis vectors, and the global-edge flag
    (2), in that order.  It then adds one before handing the graph to the DGL
    adapter.  Returning that post-hash value here keeps the offline contract
    identical to the reference graph object.
    """
    if is_global:
        bond_type = 0
        in_ring = 0
        stereo = 0
    else:
        try:
            bond_type = _GRAPHORMER_BOND_TYPES.index(bond.GetBondType())
        except ValueError:
            bond_type = 0
        in_ring = int(bond.IsInRing())
        try:
            stereo = _GRAPHORMER_BOND_STEREO.index(bond.GetStereo())
        except ValueError:
            stereo = 0

    reversed_stereo_basis = len(_GRAPHORMER_BOND_STEREO) - 1 - stereo
    hashed = (((bond_type * 2 + in_ring) * 6 + reversed_stereo_basis) * 2
              + int(is_global))
    return hashed + 1


def _floyd_warshall(adjacency):
    """Match the reference Cython Floyd-Warshall distances and split points."""
    num_nodes = adjacency.shape[0]
    distance = adjacency.astype(np.int64, copy=True)
    path = np.full((num_nodes, num_nodes), -1, dtype=np.int64)
    distance[~np.eye(num_nodes, dtype=bool) & (distance == 0)] = 510
    np.fill_diagonal(distance, 0)
    for middle in range(num_nodes):
        candidate = (distance[:, middle].copy()[:, None]
                     + distance[middle, :].copy()[None, :])
        improved = distance > candidate
        distance[improved] = candidate[improved]
        path[improved] = middle
    unreachable = distance >= 510
    distance[unreachable] = 510
    path[unreachable] = 510
    return distance, path


def _path_nodes(path, source, target):
    middle = int(path[source, target])
    if middle == -1:
        return []
    return (_path_nodes(path, source, middle) + [middle]
            + _path_nodes(path, middle, target))


def _graphormer_paths(adjacency, edge_codes, max_hops):
    """Reproduce ``algos.gen_edge_input`` truncated to used hop count.

    The public code allocates up to the maximum all-pairs distance (often 510
    because the phase edges are directed), but its collator immediately keeps
    only ``multi_hop_max_dist``.  Building only that prefix is exactly
    equivalent and avoids a large transient allocation.
    """
    spatial, path = _floyd_warshall(adjacency)
    num_nodes = adjacency.shape[0]
    edge_input = np.full(
        (num_nodes, num_nodes, max_hops), -1, dtype=np.int64)
    for source in range(num_nodes):
        for target in range(num_nodes):
            if source == target or path[source, target] == 510:
                continue
            route = [source] + _path_nodes(path, source, target) + [target]
            for hop, (begin, end) in enumerate(zip(route[:-1], route[1:])):
                if hop >= max_hops:
                    break
                edge_input[source, target, hop] = edge_codes[begin, end]
    return spatial, edge_input


def graphormer_ir_features(smiles, record, max_hops=5):
    """Return Graphormer-IR node, degree, distance, and multi-hop features."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    atom_x = _graphormer_atom_features(mol)
    phase = np.zeros((1, GRAPHORMER_ATOM_DIM), dtype=np.float32)
    phase[0, 0] = graphormer_phase_code(record)
    x = np.concatenate((atom_x, phase), axis=0)
    phase_index = len(atom_x)
    adjacency = np.zeros((len(x), len(x)), dtype=np.int64)
    # GraphormerDGLDataset applies convert_to_single_emb (+1 for the sole edge
    # field) before Floyd-Warshall.  Store that exact pre-collator value.
    edge_codes = np.zeros((len(x), len(x)), dtype=np.int64)
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        code = _graphormer_bond_hash(bond) + 1
        for source, target in ((begin, end), (end, begin)):
            adjacency[source, target] = 1
            edge_codes[source, target] = code
    # The official implementation adds directed phase-node -> atom edges.
    global_code = _graphormer_bond_hash(None, is_global=True) + 1
    for target in range(len(atom_x)):
        adjacency[phase_index, target] = 1
        edge_codes[phase_index, target] = global_code
    # The reference DGL adapter uses adjacency row sums for both degree fields,
    # even though the phase edges are directed.
    degree = adjacency.sum(axis=1, dtype=np.int64)
    spatial, paths = _graphormer_paths(adjacency, edge_codes, max_hops)
    return {
        "graphormer_x": x,
        "graphormer_in_degree": degree,
        "graphormer_out_degree": degree.copy(),
        "graphormer_spatial_flat": spatial.reshape(-1),
        "graphormer_edge_path_flat": paths.reshape(-1),
        "graphormer_num_nodes": np.asarray([len(x)], dtype=np.int64),
        "graphormer_max_hops": np.asarray([max_hops], dtype=np.int64),
        "graphormer_phase_code": np.asarray([graphormer_phase_code(record)], dtype=np.int64),
        "graphormer_feature_version": np.asarray([2], dtype=np.int64),
    }


def external_baseline_features(
        record, max_hops=5, pasgen_embedding_path=None,
        chemprop_phase_mean=None, chemprop_phase_std=None):
    smiles = record.get("smiles")
    if not smiles:
        raise KeyError("Record has no SMILES")
    features = molspectra_features(smiles)
    features.update(graphormer_ir_features(smiles, record, max_hops=max_hops))
    if pasgen_embedding_path is not None:
        features.update(pasgen_features(smiles, pasgen_embedding_path))
    features.update(chemprop_ir_features(
        smiles, record, phase_mean=chemprop_phase_mean,
        phase_std=chemprop_phase_std))
    features["external_baseline_version"] = (
        "chemprop-graphormer-ir-pasgen-v6")
    return features
