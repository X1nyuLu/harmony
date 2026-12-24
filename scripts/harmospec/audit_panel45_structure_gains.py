"""Exploratory structure/gain associations on the fixed gas-IR panel only."""
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Lipinski
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "publication/generated/previews/panel45_structure_gains"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(ROOT / "publication/generated/panel45_cases_metrics.csv")
    assert len(data) == data.record_index.nunique() == 45
    patterns = {
        "carbonyl": "[CX3]=[OX1]", "hydroxyl": "[OX2H]",
        "ether": "[OD2]([#6])[#6]", "nitrile": "[CX2]#[NX1]",
        "halogen": "[F,Cl,Br,I]", "aromatic": "a",
    }
    patterns = {k: Chem.MolFromSmarts(v) for k, v in patterns.items()}
    features = []
    for smi in data.smiles:
        mol = Chem.MolFromSmiles(smi)
        features.append(dict(
            heavy_atoms=mol.GetNumHeavyAtoms(),
            all_atoms=Chem.AddHs(mol).GetNumAtoms(),
            rotatable_bonds=Lipinski.NumRotatableBonds(mol),
            rings=mol.GetRingInfo().NumRings(),
            **{k: mol.HasSubstructMatch(v) for k, v in patterns.items()},
        ))
    data = pd.concat([data, pd.DataFrame(features)], axis=1)
    data["size_bin"] = pd.cut(data.heavy_atoms, [3, 7, 11, 14], labels=["4-7", "8-11", "12-14"])
    rng = np.random.default_rng(624)
    correlations, groups = [], []
    for method in ["Gaussian16", "MACE4IR", "Chemprop-IR"]:
        gain = data.HARMONY - data[method]
        data[f"gain_vs_{method}"] = gain
        for feature in ["heavy_atoms", "all_atoms", "rotatable_bonds", "rings"]:
            rho, p = spearmanr(data[feature], gain)
            correlations.append(dict(comparator=method, feature=feature, rho=rho, p=p))
        for feature in ["size_bin", *patterns]:
            for value, part in data.groupby(feature, observed=True):
                values = part.HARMONY.to_numpy() - part[method].to_numpy()
                boot = values[rng.integers(len(values), size=(10000, len(values)))].mean(axis=1)
                lo, hi = np.quantile(boot, [.025, .975])
                groups.append(dict(comparator=method, feature=feature, value=value,
                    n=len(values), harmony_mean=part.HARMONY.mean(), comparator_mean=part[method].mean(),
                    mean_gain=values.mean(), median_gain=np.median(values), wins=int((values>0).sum()),
                    bootstrap_low=lo, bootstrap_high=hi))
    corr = pd.DataFrame(correlations)
    order = np.argsort(corr.p.to_numpy())
    adjusted = np.minimum.accumulate((corr.p.to_numpy()[order] * len(corr) / np.arange(1, len(corr)+1))[::-1])[::-1]
    corr.loc[order, "bh_q"] = np.minimum(adjusted, 1)
    data.to_csv(OUT / "per_molecule.csv", index=False)
    corr.to_csv(OUT / "correlations.csv", index=False)
    groups = pd.DataFrame(groups)
    groups.to_csv(OUT / "subgroups.csv", index=False)
    print(corr.to_string(index=False))
    print(groups[groups.feature == "size_bin"].to_string(index=False))
    print(groups[(groups.feature != "size_bin") & (groups.n >= 5)].to_string(index=False))
    print("Exploratory, overlapping groups; CIs describe resampling this selected panel, not population inference.")


if __name__ == "__main__":
    main()
