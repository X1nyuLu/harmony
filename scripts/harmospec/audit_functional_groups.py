"""Exploratory, overlapping functional-group strata on the fixed v3 test set.

Uses saved whole-spectrum HarmoNet scores, not new inference. DFT shape
cosines reproduce regression_eval's nonnegative whole-mask min-max protocol.
"""
from pathlib import Path
import json
import pickle
import sys
import lmdb
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Fragments
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'publication/generated/functional_group_audit'
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = {
    'Ester': 'fr_ester', 'Amide': 'fr_amide', 'Carboxylic acid': 'fr_COO',
    'Ketone': 'fr_ketone', 'Aldehyde': 'fr_aldehyde',
    'Alcohol (aliphatic OH)': 'fr_Al_OH', 'Phenol': 'fr_Ar_OH',
    'Ether': 'fr_ether', 'Primary amine': 'fr_NH2',
    'Secondary amine': 'fr_NH1', 'Tertiary amine': 'fr_NH0',
    'Nitrile': 'fr_nitrile', 'Nitro': 'fr_nitro',
    'Halogen': 'fr_halogen', 'Thiol': 'fr_SH', 'Sulfone': 'fr_sulfone',
}
SMARTS = {
    'Primary amine': '[NX3;H2;!$(N-C=O);!$(N-S(=O)=O)]',
    'Secondary amine': '[NX3;H1;!$(N-C=O);!$(N-S(=O)=O)]',
    'Tertiary amine': '[NX3;H0;!$(N-C=O);!$(N-S(=O)=O)]',
    'Ether': '[OX2]([CX4,c])[CX4,c]',
}


def shape_cosine(a, b, mask):
    mask = mask & np.isfinite(a) & np.isfinite(b)
    a, b = np.maximum(a[mask], 0).astype(float), np.maximum(b[mask], 0).astype(float)
    if len(a) < 2:
        return np.nan
    a -= a.min(); b -= b.min()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 1e-12 else np.nan


def summarize(frame, modality, scope, group, rng):
    # Equal-molecule means: average repeated measurements within molecule.
    molecule = frame.groupby('molecule_id')[['harmonet', 'dft', 'gain']].mean()
    values = molecule.gain.to_numpy()
    boot = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(2000)])
    return dict(modality=modality, scope=scope, group=group,
                records=len(frame), molecules=len(molecule),
                harmonet=molecule.harmonet.mean(), dft=molecule.dft.mean(),
                gain=values.mean(), ci_low=np.quantile(boot,.025), ci_high=np.quantile(boot,.975),
                improved_fraction=np.mean(values>0),
                record_weighted_harmonet=frame.harmonet.mean(),
                record_weighted_dft=frame.dft.mean(),
                median_heavy_atoms=frame.drop_duplicates('molecule_id').heavy_atoms.median(),
                gas_fraction=(frame.phase=='gas').mean(), unknown_fraction=(frame.phase=='unknown').mean())


def main():
    env = lmdb.open(str(ROOT / 'datasets/harmospec-v3/test.lmdb'),subdir=False,readonly=True,lock=False)
    run = '2026-08-31-11-36-68189c'
    base = ROOT / f'results/harmospec-v3/final/harmospec-v3/test/harmonet_graph_crossattn_all_heavy_nodes/{run}'
    all_rows = []
    membership = []
    for modality in ['ir','raman']:
        metrics = pd.read_csv(base / f'epoch112_exp_{modality}_per_sample.csv')
        with env.begin() as txn:
            for _, row in metrics.iterrows():
                i = int(row.sample_index)
                record = pickle.loads(txn.get(str(i).encode()))
                assert record['record_id'] == row.record_id
                assert record['theory_id'] == row.theory_id
                assert record['modality'] == modality
                mol = Chem.MolFromSmiles(record['canonical_smiles'])
                flags = {label: bool(getattr(Fragments, fn)(mol)) for label,fn in GROUPS.items()}
                for label, smarts in SMARTS.items():
                    flags[label] = mol.HasSubstructMatch(Chem.MolFromSmarts(smarts))
                flags['Aromatic ring'] = any(a.GetIsAromatic() for a in mol.GetAtoms())
                flags['No listed motif'] = not any(flags.values())
                dft = shape_cosine(record['harmonic_spectrum'],record['experimental_spectrum'],np.asarray(record['valid_mask'],bool))
                r = dict(index=i, record_id=record['record_id'], molecule_id=record['molecule_id'],
                         smiles=record['canonical_smiles'], modality=modality, phase=record['sample_phase'],
                         source=record['source'], heavy_atoms=mol.GetNumHeavyAtoms(),
                         harmonet=float(row.cosine), dft=dft, gain=float(row.cosine)-dft)
                all_rows.append(r)
                membership.append(dict(index=i,**flags))
    env.close()
    data = pd.DataFrame(all_rows).merge(pd.DataFrame(membership),on='index',validate='one_to_one')
    data.to_csv(OUT / 'per_record.csv',index=False)
    valid = data[np.isfinite(data.harmonet)&np.isfinite(data.dft)].copy()
    rng = np.random.default_rng(624)
    summaries = []
    for modality in ['ir','raman']:
        for scope in ['all','gas','liquid','solid','unknown']:
            subset = valid[valid.modality==modality]
            if scope!='all': subset=subset[subset.phase==scope]
            for group in ['All records',*GROUPS,'Aromatic ring','No listed motif']:
                frame = subset if group=='All records' else subset[subset[group]]
                if len(frame): summaries.append(summarize(frame,modality,scope,group,rng))
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / 'summary.csv',index=False)
    for modality in ['ir','raman']:
        view=summary[(summary.modality==modality)&(summary.scope=='all')&(summary.molecules>=10)&(summary.group!='All records')].sort_values('harmonet')
        fig,axes=plt.subplots(1,2,figsize=(14,max(5,len(view)*.39)),constrained_layout=True,sharey=True)
        y=np.arange(len(view))
        axes[0].scatter(view.dft*100,y,color='#858585',label='DFT x0.965',s=35)
        axes[0].scatter(view.harmonet*100,y,color='#C73535',label='HarmoNet',s=45)
        axes[0].set_yticks(y,[f'{r.group} (m={r.molecules})' for r in view.itertuples()])
        axes[0].set_xlabel('Whole-spectrum cosine (%) | equal molecule weight')
        axes[0].legend()
        axes[1].errorbar(view.gain*100,y,xerr=np.array([view.gain-view.ci_low,view.ci_high-view.gain])*100,fmt='o',color='#C73535',capsize=3)
        axes[1].axvline(0,color='.6',ls='--')
        axes[1].set_xlabel('Paired gain (percentage points), bootstrap 95% CI')
        for ax in axes:
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='x',alpha=.2)
        fig.suptitle(f'{modality.upper()} functional-group audit | overlapping groups | m >= 10 molecules\nWhole-spectrum performance, NOT isolated functional-group band accuracy',fontsize=12)
        fig.savefig(OUT / f'functional_groups_{modality}.png',dpi=180)
        plt.close(fig)
    counts=data.groupby(['modality','phase']).size().unstack(fill_value=0)
    counts.to_csv(OUT / 'phase_counts.csv')
    # Composition audit exposes phase differences between structural groups.
    ir=data[data.modality=='ir']
    groups=summary[(summary.modality=='ir')&(summary.scope=='all')&(summary.molecules>=10)&(summary.group!='All records')].group.tolist()
    composition=pd.DataFrame({g:ir[ir[g]].phase.value_counts(normalize=True) for g in groups}).T.fillna(0)
    composition.to_csv(OUT / 'ir_phase_composition.csv')
    ax=composition.reindex(columns=['gas','liquid','solid','unknown'],fill_value=0).plot.barh(stacked=True,figsize=(10,8),color=['#82B0CF','#8CBB9B','#CFAC89','#CCCCCC'])
    ax.set_xlabel('Fraction of experimental records');ax.set_title('IR group composition (overlapping groups)')
    ax.legend(title='Phase',bbox_to_anchor=(1,1))
    ax.figure.savefig(OUT / 'ir_phase_composition.png',dpi=180,bbox_inches='tight');plt.close(ax.figure)
    (OUT / 'protocol.json').write_text(json.dumps(dict(
        dataset='harmospec-v3/test',checkpoint=f'{run}/epoch112.pth',
        scope='Whole-spectrum saved shape cosine. No new inference, no peak matching, no local-band analysis yet.',
        groups=GROUPS,smarts_overrides=SMARTS,rdkit_version=__import__('rdkit').__version__,
        weighting='Average measurements within each molecule, then equal molecule mean within modality/group/phase.',
        bootstrap='2000 resamples of molecule-averaged paired gains; seed624; exploratory marginal 95% intervals, not multiplicity corrected.',
        limitations=['Groups overlap; counts cannot be summed.', 'RDKit fragment labels are operational definitions, not exhaustive chemical ontology.', 'Small groups retained in CSV, only >=10 molecules plotted.', 'Phase, size, source and co-occurring motifs confound group comparisons.', 'No causal attribution or OOD claim.', 'Original paper record-weighted means also provided separately.'],
        invalid_records=len(data)-len(valid)),indent=2))
    print(summary[(summary.scope=='all')&(summary.molecules>=10)].to_string(index=False))


if __name__=='__main__': main()
