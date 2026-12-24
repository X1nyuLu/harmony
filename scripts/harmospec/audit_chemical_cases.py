"""Build outcome-stratified IR case previews; not a population benchmark.

Run from the repository root. Uses the frozen epoch112 DFT-input model and
the exact selected theory sidecar, never the 45-panel FullML predictions.
"""
from pathlib import Path
import argparse
import json
import pickle
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import lmdb
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def cosine(a, b, mask):
    a, b = np.asarray(a)[mask], np.asarray(b)[mask]
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 0 else np.nan


def normalize(y, mask):
    y = np.maximum(np.asarray(y, dtype=float), 0)
    y = y - y[mask].min()
    return np.where(mask, y / max(y[mask].max(), 1e-12), np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='publication/generated/chemical_cases_audit')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    ds = ROOT / 'datasets/harmospec-v3'
    run = '2026-08-31-11-36-68189c'
    factory = 'harmonet_graph_crossattn_all_heavy_nodes'
    metrics_path = ROOT / f'results/harmospec-v3/final/harmospec-v3/test/{factory}/{run}/epoch112_exp_ir_per_sample.csv'
    ckpt = ROOT / f'checkpoints/harmospec-v3/exp_ir-exp_raman/{factory}/{run}/epoch112.pth'
    metrics = pd.read_csv(metrics_path).set_index('sample_index')
    env = lmdb.open(str(ds / 'test.lmdb'), subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        records = {int(i): pickle.loads(txn.get(str(i).encode())) for i in metrics.index}
    env.close()
    env = lmdb.open(str(ds / 'theory_records.lmdb'), subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        theories = {}
        for key, value in txn.cursor():
            if not key.startswith(b'__'):
                theory = pickle.loads(value)
                if isinstance(theory, dict) and 'theory_id' in theory:
                    theories[theory['theory_id']] = theory
    env.close()
    carbonyl = Chem.MolFromSmarts('[CX3]=[OX1]')
    donor = Chem.MolFromSmarts('[O,N;!H0]')
    x = np.linspace(400, 4000, 1024)
    pool = []
    for i, r in records.items():
        assert r['record_id'] == metrics.loc[i, 'record_id']
        assert r['theory_id'] == metrics.loc[i, 'theory_id']
        mol = Chem.MolFromSmiles(r['canonical_smiles'])
        t = theories[r['theory_id']]
        assert t['molecule_id'] == r['molecule_id']
        assert np.allclose(t['ir'], r['harmonic_spectrum'], equal_nan=True)
        if not 4 <= mol.GetNumHeavyAtoms() <= 14:
            continue
        if r['sample_phase'] == 'unknown' or r['grid_coverage'] < .9:
            continue
        mask = np.asarray(r['valid_mask'], bool)
        # Many genuine gas spectra end below 4000; require useful windows
        # rather than excluding them solely for their full-grid coverage.
        if any(mask[(x >= lo) & (x <= hi)].mean() < .95
               for lo, hi in [(600,1850), (2800,3600)]):
            continue
        if not np.isfinite(r['experimental_spectrum'][mask]).all():
            continue
        nco = len(mol.GetSubstructMatches(carbonyl))
        ndonor = len(mol.GetSubstructMatches(donor))
        group = 'carbonyl' if nco == 1 else 'OH_NH' if nco == 0 and ndonor else 'fingerprint' if nco == 0 else None
        if group is None or 'mode_displacements_normalized' not in t:
            continue
        dft = cosine(normalize(r['harmonic_spectrum'], mask), normalize(r['experimental_spectrum'], mask), mask)
        score = float(metrics.loc[i, 'cosine'])
        pool.append(dict(index=i, group=group, smiles=r['canonical_smiles'],
                         molecule_id=r['molecule_id'], theory_id=r['theory_id'],
                         record_id=r['record_id'], phase=r['sample_phase'],
                         preparation=r['preparation'], matrix=r['matrix_high'],
                         snr_db=r['snr_db'], dft_cosine=dft,
                         harmonet_cosine=score, gain=score-dft))
    pool = pd.DataFrame(pool)
    pool.to_csv(out / 'eligible_candidates.csv', index=False)
    selected = []
    seen = set()
    # Four gain quantiles per chemical group, not four largest improvements.
    for group in ['carbonyl', 'OH_NH', 'fingerprint']:
        candidates = pool[pool.group == group].sort_values(['gain', 'index']).drop_duplicates('molecule_id')
        for quantile in [0.1, 0.4, 0.7, 0.9]:
            target = candidates.gain.quantile(quantile)
            ranked = candidates.assign(distance=abs(candidates.gain-target)).sort_values(['distance', 'index'])
            available = ranked[~ranked.molecule_id.isin(seen)]
            if available.empty:
                break
            row = available.iloc[0]
            seen.add(row.molecule_id)
            selected.append({**row.drop('distance').to_dict(), 'selection': f'gain quantile {quantile}'})
    if 268 in pool['index'].values and 268 not in [r['index'] for r in selected]:
        selected.append({**pool.set_index('index').loc[268].to_dict(), 'index': 268, 'selection': 'previously discussed example'})
    # A deliberately adverse fingerprint example, explicitly disclosed.
    boundary = pool[pool.group == 'fingerprint'].sort_values(['gain', 'index']).iloc[0]
    if boundary.molecule_id not in seen:
        selected.append({**boundary.to_dict(), 'selection': 'largest decline in eligible fingerprint pool'})
    chosen = pd.DataFrame(selected)
    import torch
    torch.set_num_threads(4)
    from regression_eval import load_model
    from utils.dataloader import ExpSpecDataset
    from utils.metadata import metadata_collater_for_lmdb
    model = load_model(str(ckpt), torch.device(args.device))
    model.eval()
    dataset = ExpSpecDataset(str(ds / 'test.lmdb'))
    collate = metadata_collater_for_lmdb(str(ds / 'test.lmdb'))
    local_rows = []
    for entry in selected:
        i = int(entry['index'])
        r = records[i]
        t = theories[r['theory_id']]
        with torch.no_grad():
            pred = model(collate([dataset[i]]).to(args.device), return_loss=False)['exp_ir'].cpu().numpy().reshape(-1)
        pred = np.maximum(pred, 0)
        ys = [np.asarray(r['experimental_spectrum']), np.asarray(r['harmonic_spectrum']), pred]
        mask = np.asarray(r['valid_mask'], bool) & np.isfinite(np.stack(ys)).all(axis=0)
        curves = [normalize(y, mask) for y in ys]
        score = cosine(curves[2], curves[0], mask)
        assert abs(score-entry['harmonet_cosine']) < 1e-4, (i, score, entry['harmonet_cosine'])
        windows = [(1550,1850), (2800,3700)] if entry['group'] == 'carbonyl' else [(2800,3800),(900,1500)] if entry['group'] == 'OH_NH' else [(600,1100),(1100,1600)]
        fig, axes = plt.subplots(2, 2, figsize=(13,8), constrained_layout=True)
        mol = Chem.MolFromSmiles(r['canonical_smiles'])
        pattern = carbonyl if entry['group'] == 'carbonyl' else donor
        highlight = sorted({a for match in mol.GetSubstructMatches(pattern) for a in match}) if entry['group'] != 'fingerprint' else []
        axes[0,0].imshow(Draw.MolToImage(mol, size=(700,330), highlightAtoms=highlight))
        axes[0,0].axis('off')
        axes[0,0].set_title(f"Test {i} | {entry['group']} | {r['canonical_smiles']}\n{r['sample_phase']} / {r['preparation']} / {r['matrix_high']}", fontsize=11)
        for ax, bounds in zip([axes[0,1], axes[1,0], axes[1,1]], [(400,4000), *windows]):
            local = mask & (x >= bounds[0]) & (x <= bounds[1])
            for y, color, label in zip(curves, ['#222222','#2475B5','#CB3335'], ['Experiment','DFT harmonic','HarmoNet raw']):
                ax.plot(x, y, color=color, label=label, lw=1.4)
            a, b = cosine(curves[1],curves[0],local), cosine(curves[2],curves[0],local)
            ax.set(xlim=bounds, ylim=(-.03,1.08), xlabel='Wavenumber (cm$^{-1}$)', ylabel='Whole-spectrum normalized intensity', title=f'Cosine: DFT {a:.1%} | HarmoNet {b:.1%}')
            ax.spines[['top','right']].set_visible(False)
            local_rows.append(dict(index=i, lower=bounds[0], upper=bounds[1], dft_cosine=a, harmonet_cosine=b))
        axes[0,1].legend(fontsize=9, loc='upper right')
        fig.suptitle(f"Candidate audit — {entry['selection']} | no SG | mode assignment pending", fontsize=12)
        fig.savefig(out / f"candidate_{i}_{entry['group']}.png", dpi=160)
        plt.close(fig)
        # Exact medoid modes exported for subsequent assignment, not interpreted
        # as one-to-one experimental peaks in these initial previews.
        np.savez_compressed(out / f'candidate_{i}_evidence.npz', wavenumber=x,
                            experiment=ys[0], harmonic=ys[1], prediction=pred, mask=mask,
                            **{k:t[k] for k in ['atomic_numbers','coordinates','mode_frequency','mode_ir_intensity','mode_displacements_normalized']})
        print(f'Wrote candidate {i}', flush=True)
    chosen.to_csv(out / 'selected_candidates.csv', index=False)
    pd.DataFrame(local_rows).to_csv(out / 'window_metrics.csv', index=False)
    (out / 'protocol.json').write_text(json.dumps(dict(dataset=str(ds), split='test', checkpoint=str(ckpt), metrics=str(metrics_path),
        selection='Known phase, >=90% whole-grid coverage and >=95% coverage in 600-1850 and 2800-3600; 4-14 heavy atoms; gain quantiles .1/.4/.7/.9 within each chemical group, unique molecules; optional 268 and largest fingerprint decline',
        caveats=['Qualitative outcome-stratified selection, not representative statistics.', 'Baseline quality and chemical assignments require human review.', 'Whole-spectrum nonnegative min-max normalization matches regression_eval shape cosine; local windows are not renormalized.', 'No SG. Stored mode frequencies already include the 0.965 scale; plotted harmonic is the stored production rendering.', 'Local cosine alone does not establish peak correspondence or a physical mechanism.']), indent=2))
    # Contact sheets retain readable full spectra; individual previews have zooms.
    for group in chosen.group.unique():
        rows = chosen[chosen.group == group]
        fig, axes = plt.subplots(len(rows), 1, figsize=(12, 3*len(rows)), squeeze=False, constrained_layout=True)
        for ax, (_, row) in zip(axes[:,0], rows.iterrows()):
            data = np.load(out / f'candidate_{int(row["index"])}_evidence.npz')
            mask = data['mask']
            for key,color in [('experiment','#222222'),('harmonic','#2475B5'),('prediction','#CB3335')]:
                y=data[key]; ax.plot(x,normalize(y,mask),label=key,color=color,lw=1.2)
            ax.set_title(f"Test {int(row['index'])}: {row.smiles} | {row.phase} | DFT {row.dft_cosine:.1%} -> HarmoNet {row.harmonet_cosine:.1%}")
            ax.set_xlim(400,4000)
            ax.legend(fontsize=8)
        fig.savefig(out / f'overview_{group}.png', dpi=160)
        plt.close(fig)
    lines = ['# 化学案例候选审计', '',
             '黑：实验；蓝：DFT harmonic；红：HarmoNet raw。无 SG。整谱截负后 min–max，窗口不重新归一化。', '',
             '这是按结果分位选取的定性案例，不是随机统计样本。模式位移已导出，但尚未完成化学归属；高信噪比和覆盖率不能替代人工基线审查。', '',
             '| 测试索引 | 类别 | phase | DFT cosine | HarmoNet cosine | 预览 |',
             '| --- | --- | --- | --- | --- | --- |']
    for row in selected:
        i = int(row['index'])
        lines.append(f"| {i} | {row['group']} | {row['phase']} | {row['dft_cosine']:.2%} | {row['harmonet_cosine']:.2%} | [PNG](candidate_{i}_{row['group']}.png) |")
    (out / 'README.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
