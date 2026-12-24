"""Fixed-window spectral audit; whole-mask normalization, no local rescaling."""
from pathlib import Path
import argparse
import json
import pickle
import sys
import lmdb
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
WINDOWS = [(400,800),(800,1200),(1200,1500),(1500,1800),(1800,2500),(2500,2800),(2800,3200),(3200,4000)]


def normalize(y, mask):
    y=np.maximum(np.asarray(y,dtype=float),0)
    y-=y[mask].min()
    return y/max(y[mask].max(),1e-12)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    out=ROOT/'publication/generated/spectral_region_audit'
    out.mkdir(parents=True,exist_ok=True)
    ds=ROOT/'datasets/harmospec-v3/test.lmdb'
    factory='harmonet_graph_crossattn_all_heavy_nodes'
    run='2026-08-31-11-36-68189c'
    ckpt=ROOT/f'checkpoints/harmospec-v3/exp_ir-exp_raman/{factory}/{run}/epoch112.pth'
    import torch
    from torch.utils.data import DataLoader
    from regression_eval import load_model
    from utils.dataloader import ExpSpecDataset
    from utils.metadata import metadata_collater_for_lmdb
    torch.set_num_threads(4)
    # Cache is tied to this explicit checkpoint and fixed dataset by IDs;
    # regenerate if the weights or dataset change.
    cache=out/'predictions_epoch112.npz'
    if not cache.exists():
        dataset=ExpSpecDataset(str(ds))
        loader=DataLoader(dataset,batch_size=32,collate_fn=metadata_collater_for_lmdb(str(ds)),num_workers=0)
        model=load_model(str(ckpt),torch.device(args.device));model.eval()
        predictions=[]
        with torch.no_grad():
            for step,batch in enumerate(loader):
                batch=batch.to(args.device)
                output=model(batch,return_loss=False)
                a=output['exp_ir'].reshape(batch.num_graphs,-1)
                b=output['exp_raman'].reshape(batch.num_graphs,-1)
                pred=torch.where(batch.modality.reshape(-1,1)==0,a,b)
                predictions.append(pred.cpu().numpy())
                if step%20==0: print(f'Inference {step+1}/{len(loader)}',flush=True)
        np.savez_compressed(cache,prediction=np.concatenate(predictions),checkpoint=str(ckpt))
    saved=np.load(cache)
    assert str(saved['checkpoint'])==str(ckpt)
    prediction=saved['prediction']
    membership=pd.read_csv(ROOT/'publication/generated/functional_group_audit/per_record.csv').set_index('index')
    env=lmdb.open(str(ds),subdir=False,readonly=True,lock=False)
    rows=[];checks=[]
    x=np.linspace(400,4000,1024)
    with env.begin() as txn:
        for i in range(len(prediction)):
            r=pickle.loads(txn.get(str(i).encode()))
            assert r['record_id']==membership.loc[i,'record_id']
            mask=np.asarray(r['valid_mask'],bool)
            raw=[r['experimental_spectrum'],r['harmonic_spectrum'],prediction[i]]
            mask &= np.isfinite(np.stack(raw)).all(axis=0)
            curves=[normalize(y,mask) for y in raw]
            norm=np.linalg.norm(curves[0][mask])*np.linalg.norm(curves[2][mask])
            full=float(curves[0][mask]@curves[2][mask]/norm)
            checks.append(abs(full-membership.loc[i,'harmonet']))
            for lo,hi in WINDOWS:
                window=(x>=lo)&((x<hi) if hi<4000 else (x<=hi))
                valid=mask&window
                coverage=valid.sum()/window.sum()
                row=dict(index=i,molecule_id=r['molecule_id'],modality=r['modality'],phase=r['sample_phase'],
                         band=f'{lo}-{hi}',coverage=coverage)
                if coverage<.9:
                    row['status']='low_coverage';rows.append(row);continue
                target=curves[0][valid]
                # Low-signal windows retained for RMSE/area, not stable cosine.
                active=np.max(target)>=.05
                row.update(status='active' if active else 'low_signal',target_peak=target.max())
                for name,y in zip(['dft','harmonet'],curves[1:]):
                    den=np.linalg.norm(y[valid])*np.linalg.norm(target)
                    row[name+'_cosine']=float(y[valid]@target/den) if active and den>1e-12 else np.nan
                    row[name+'_rmse']=np.sqrt(np.mean((y[valid]-target)**2))
                    target_fraction=target.sum()/max(curves[0][mask].sum(),1e-12)
                    row[name+'_area_error']=abs(y[valid].sum()/max(y[mask].sum(),1e-12)-target_fraction)
                rows.append(row)
    env.close()
    # Do not silently present fresh CPU inference as bitwise reproduction of
    # historical GPU evaluation. Keep discrepancies visible for later audit.
    print(f'Historical-score absolute difference: mean={np.mean(checks):.6g}, max={max(checks):.6g}',flush=True)
    data=pd.DataFrame(rows)
    data.to_csv(out/'per_record_windows.csv',index=False)
    motif_columns=['Ester','Amide','Carboxylic acid','Ketone','Alcohol (aliphatic OH)','Phenol','Nitrile','Aromatic ring']
    data=data.merge(membership[motif_columns],left_on='index',right_index=True,validate='many_to_one')
    summaries=[]
    for modality in ['ir','raman']:
        for group in ['All',*motif_columns]:
            subset=data[data.modality==modality]
            if group!='All': subset=subset[subset[group]]
            for band,frame in subset.groupby('band',sort=False):
                row=dict(modality=modality,group=group,band=band,records=len(frame),
                         active_records=(frame.status=='active').sum(),low_signal=(frame.status=='low_signal').sum(),low_coverage=(frame.status=='low_coverage').sum())
                for metric in ['cosine','rmse','area_error']:
                    cols=[f'dft_{metric}',f'harmonet_{metric}']
                    paired=frame.dropna(subset=cols).groupby('molecule_id')[cols].mean()
                    row['molecules_'+metric]=len(paired)
                    for name in ['dft','harmonet']: row[name+'_'+metric]=paired[name+'_'+metric].mean()
                summaries.append(row)
    summary=pd.DataFrame(summaries);summary.to_csv(out/'summary.csv',index=False)
    for modality in ['ir','raman']:
        s=summary[(summary.modality==modality)&(summary.group=='All')]
        fig,axes=plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
        for ax,metric,title in zip(axes,['cosine','rmse','area_error'],['Active-window cosine (%)','Window RMSE (whole-spectrum scale)','Absolute band-area fraction error']):
            for name,color in [('dft','#888888'),('harmonet','#CA3638')]:
                ax.plot(np.arange(len(s)),s[name+'_'+metric]*(100 if metric=='cosine' else 1),marker='o',label=name,color=color)
            ax.set_xticks(np.arange(len(s)),s.band,rotation=55,ha='right')
            ax.set_title(title);ax.set_xlabel('Wavenumber interval (cm$^{-1}$)');ax.legend()
            ax.spines[['top','right']].set_visible(False)
        fig.suptitle(f'{modality.upper()} fixed-window audit | equal molecule weight | no window renormalization',fontsize=12)
        fig.savefig(out/f'regions_{modality}.png',dpi=180);plt.close(fig)
    (out/'protocol.json').write_text(json.dumps(dict(checkpoint=str(ckpt),windows=WINDOWS,
        normalization='Clip negative and min-max once over common full mask, never per window.',
        coverage='Require 90% window coverage. Same valid points for all methods.',
        cosine='Only experimental window peak >=0.05 of normalized whole-spectrum peak; exploratory threshold.',
        rmse_and_area='All coverage-qualified windows, including low-signal windows.',
        aggregation='Mean repeats within molecule, then mean molecules, separately for each metric.',
        limits='No peak assignment; window cosine does not assess amplitude. Different windows may include different molecules. No inferential significance claim.',
        inference_device=args.device, batch_size=32,
        mean_saved_score_difference=float(np.mean(checks)),
        max_saved_score_difference=max(checks),
        reproducibility_note='Fresh inference differs slightly from historical scores; source of differences not yet diagnosed. These figures use only fresh predictions.'),indent=2))
    print(summary[summary.group=='All'].to_string(index=False))


if __name__=='__main__': main()
