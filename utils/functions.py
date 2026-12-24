import torch
from rdkit import Chem

def one_hot_encoding(number,size):
    assert number <= size-1
    encode_list=list(0 for _ in range(size))
    encode_list[number] = 1
    return encode_list

def get_bond_features(bond):
    if bond is not None:
        bt = bond.GetBondType()
        fbond = [
            0,  # bond is not None
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            (bond.IsInRingSize(3) if bt is not None else 0),
            (bond.IsInRingSize(4) if bt is not None else 0),
            (bond.IsInRingSize(5) if bt is not None else 0),
            (bond.IsInRingSize(6) if bt is not None else 0),
            (bond.IsInRingSize(7) if bt is not None else 0),
            (bond.IsInRingSize(8) if bt is not None else 0),
            (bond.IsInRingSize(9) if bt is not None else 0),
            (bond.IsInRingSize(10) if bt is not None else 0),
        ]
        fbond.extend(one_hot_encoding(int(bond.IsInRing()), 2))
        fbond.extend(one_hot_encoding(int(bond.GetIsConjugated()), 2))
        fbond.extend(one_hot_encoding(int(bond.GetStereo()),7))
    else:
        fbond=None
        AssertionError('bond is none')
    return fbond


def get_atom_features(atom):
    chi=int(atom.GetChiralTag())
    atomic_number=int(atom.GetAtomicNum())
    hyh=int(atom.GetHybridization())
#     print(hyh)
    fatom=[]
    fatom.extend(one_hot_encoding(atomic_number-1,54))
    fatom.extend(one_hot_encoding(chi,4))
    fatom.extend(one_hot_encoding(atom.GetTotalDegree()-1, 6))
    fatom.extend(one_hot_encoding(atom.GetFormalCharge()+3, 7))
    fatom.extend(one_hot_encoding(hyh, 8))
    fatom.extend(one_hot_encoding(int(atom.GetIsAromatic()),2))
    fatom.extend(one_hot_encoding(atom.GetTotalValence()-1, 8))
    fatom.extend(one_hot_encoding(int(atom.IsInRing()), 2))
    for cy in range(3,11):
        fatom.append(1 if atom.IsInRingSize(cy) else 0)
    return fatom


def smile2graph(smile):
    edge_index=[[],[]]
    node_attr=[]
    edge_attr=[]
    mol=Chem.MolFromSmiles(smile)
    if mol is not None:
        mol=Chem.AddHs(mol)
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        atoms=mol.GetAtoms()
        for atom in atoms:
            node_attr.append(get_atom_features(atom))
            bonds=atom.GetBonds()
            atomid = atom.GetIdx()
            for bond in bonds:
                bids=bond.GetBeginAtomIdx()
                eids=bond.GetEndAtomIdx()
                if bids==atomid:
                    edge_index[0].append(bids)
                    edge_index[1].append(eids)
                elif eids==atomid:
                    edge_index[0].append(eids)
                    edge_index[1].append(bids)
                else:
                    AssertionError('edge not in atoms')
                edge_attr.append(get_bond_features(bond))
        return torch.FloatTensor(node_attr),torch.LongTensor(edge_index),torch.FloatTensor(edge_attr)
    else:
        return None
