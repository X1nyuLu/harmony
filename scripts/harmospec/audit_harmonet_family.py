"""Paired 2x2 information-source audit of four frozen HarmoNet checkpoints.

Recomputes all four predictions with identical batching. No training, SG,
baseline selection, or manuscript modification. Run after functional-group
audit; its per-record membership table supplies explicit structural strata.
"""
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import sys

import lmdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PREFIX = 'harmonet_graph_crossattn_all_heavy_nodes'
RUNS = {
    'G': ('_no_theory_no_metadata', '2026-09-02-07-34-065328', 80),
    'GM': ('_no_theory', '2026-09-02-02-54-1d7725', 109),
    'GT': ('_no_metadata', '2026-09-01-07-19-07b8e5', 84),
    'GTM': ('', '2026-08-31-11-36-68189c', 112),
}
WINDOWS = [(400,4000),(400,800),(800,1200),(1200,1500),(1500,1800),
           (1800,2500),(2500,2800),(2800,3200),(3200,4000)]
CONTRASTS = {
    'theory_with_metadata': {'GTM':1,'GM':-1},
    'theory_without_metadata': {'GT':1,'G':-1},
    'metadata_with_theory': {'GTM':1,'GT':-1},
    'metadata_without_theory': {'GM':1,'G':-1},
    'interaction': {'GTM':1,'GM':-1,'GT':-1,'G':1},
}


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as handle:
        for block in iter(lambda: handle.read(2**20),b''): h.update(block)
    return h.hexdigest()


def norm(y,mask):
    y=np.maximum(np.asarray(y,dtype=float),0)
    y-=y[mask].min()
    return y/max(y[mask].max(),1e-12)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--bootstrap',type=int,default=1000)
    args=parser.parse_args()
    out=ROOT/'publication/generated/harmonet_family_audit'
    out.mkdir(parents=True,exist_ok=True)
    ds=ROOT/'datasets/harmospec-v3/test.lmdb'
    membership_path=ROOT/'publication/generated/functional_group_audit/per_record.csv'
    members=pd.read_csv(membership_path).sort_values('index').set_index('index')
    groups=list(members.columns[members.columns.get_loc('Ester'):])
    env=lmdb.open(str(ds),subdir=False,readonly=True,lock=False)
    with env.begin() as txn:
        records=[pickle.loads(txn.get(str(i).encode())) for i in range(len(members))]
    env.close()
    for i,r in enumerate(records):
        assert members.loc[i,'record_id']==r['record_id']
        assert members.loc[i,'molecule_id']==r['molecule_id']
    dataset_hash=digest(ds)
    import torch
    from torch.utils.data import DataLoader
    from regression_eval import load_model,compute_metrics
    from utils.dataloader import ExpSpecDataset
    from utils.metadata import metadata_collater_for_lmdb
    torch.set_num_threads(4)
    dataset=ExpSpecDataset(str(ds))
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=0,
                      collate_fn=metadata_collater_for_lmdb(str(ds)))
    predictions={};inputs={};historical=[]
    for name,(suffix,run,epoch) in RUNS.items():
        factory=PREFIX+suffix
        checkpoint=ROOT/f'checkpoints/harmospec-v3/exp_ir-exp_raman/{factory}/{run}/epoch{epoch}.pth'
        model_hash=digest(checkpoint)
        cache=out/f'{name}_predictions.npz'
        signature=json.dumps(dict(checkpoint=model_hash,dataset=dataset_hash,batch=args.batch_size,
                                  device=args.device,torch=torch.__version__,model_code=digest(ROOT/'models/harmonet.py')),
                             sort_keys=True)
        if cache.exists():
            saved=np.load(cache)
            if str(saved['signature'])!=signature:
                raise ValueError(f'Stale cache: {cache}; choose a separate audit output or explicitly remove stale cache.')
            prediction=saved['prediction']
        else:
            model=load_model(str(checkpoint),torch.device(args.device));model.eval()
            assert model.use_harmonic_input==(name in ['GT','GTM'])
            chunks=[]
            with torch.no_grad():
                for step,batch in enumerate(loader):
                    batch=batch.to(args.device)
                    pred=model(batch,return_loss=False)['exp_ir'].reshape(batch.num_graphs,-1)
                    chunks.append(pred.cpu().numpy())
                    if step%25==0: print(f'{name}: {step+1}/{len(loader)}',flush=True)
            prediction=np.concatenate(chunks)
            np.savez_compressed(cache,prediction=prediction,signature=signature,
                                record_id=np.array([r['record_id'] for r in records]))
            del model
        assert prediction.shape==(len(records),1024) and np.isfinite(prediction).all()
        predictions[name]=prediction
        if name=='G': base=ROOT/'results/figure3_ablation/no_theory_no_metadata/harmospec-v3/test'
        elif name=='GTM': base=ROOT/'results/harmospec-v3/final/harmospec-v3/test'
        else: base=ROOT/'results/harmospec-v3/figure3_ablation/harmospec-v3/test'
        for modality in ['ir','raman']:
            path=base/factory/run/f'epoch{epoch}_exp_{modality}_per_sample.csv'
            old=pd.read_csv(path).set_index('sample_index').sort_index()
            ids=[i for i,r in enumerate(records) if r['modality']==modality]
            assert old.index.tolist()==ids
            assert old.record_id.tolist()==[records[i]['record_id'] for i in ids]
            assert old.theory_id.tolist()==[records[i]['theory_id'] for i in ids]
            current=compute_metrics(prediction[ids],np.stack([records[i]['experimental_spectrum'] for i in ids]),
                                    np.stack([records[i]['valid_mask'] for i in ids]))['cosine']
            for i,value,previous in zip(ids,current,old.cosine):
                historical.append(dict(model=name,index=i,modality=modality,current=value,historical=previous,
                                       difference=value-previous))
        inputs[name]=dict(checkpoint=str(checkpoint),sha256=model_hash,run=run,epoch=epoch)
    pd.DataFrame(historical).to_csv(out/'historical_score_check.csv',index=False)
    x=np.linspace(400,4000,1024);rows=[]
    for i,r in enumerate(records):
        mask=np.asarray(r['valid_mask'],bool)&np.isfinite(r['experimental_spectrum'])
        target=norm(r['experimental_spectrum'],mask)
        curves={name:norm(predictions[name][i],mask) for name in RUNS}
        for lo,hi in WINDOWS:
            band='Full' if (lo,hi)==(400,4000) else f'{lo}-{hi}'
            window=(x>=lo)&((x<=hi) if hi==4000 else (x<hi))
            valid=mask&window
            coverage=valid.sum()/window.sum()
            status='active'
            if band!='Full' and coverage<.9: status='low_coverage'
            elif band!='Full' and target[valid].max()<.05: status='low_signal'
            row=dict(index=i,molecule_id=r['molecule_id'],modality=r['modality'],phase=r['sample_phase'],
                     band=band,status=status,coverage=coverage)
            for name,y in curves.items():
                if status=='low_coverage': continue
                denominator=np.linalg.norm(y[valid])*np.linalg.norm(target[valid])
                row[name+'_cosine']=float(y[valid]@target[valid]/denominator) if status=='active' and denominator>1e-12 else np.nan
                row[name+'_rmse']=float(np.sqrt(np.mean((y[valid]-target[valid])**2)))
                row[name+'_area_error']=abs(y[valid].sum()/max(y[mask].sum(),1e-12)-target[valid].sum()/max(target[mask].sum(),1e-12))
            rows.append(row)
    data=pd.DataFrame(rows).merge(members[groups],left_on='index',right_index=True,validate='many_to_one')
    data.to_csv(out/'per_record_windows.csv',index=False)
    rng=np.random.default_rng(624);means=[];effects=[];counts=[]
    for modality in ['ir','raman']:
        for scope in ['all','gas','liquid','solid','unknown']:
            scope_data=data[data.modality==modality]
            if scope!='all': scope_data=scope_data[scope_data.phase==scope]
            for group in ['All',*groups]:
                frame=scope_data if group=='All' else scope_data[scope_data[group]]
                for band,part in frame.groupby('band',sort=False):
                    # Phase-conditioned evidence: full-spectrum only.
                    if scope!='all' and band!='Full': continue
                    key=dict(modality=modality,scope=scope,group=group,band=band)
                    counts.append(dict(**key,records=len(part),molecules=part.molecule_id.nunique(),
                                       low_coverage=(part.status=='low_coverage').sum(),low_signal=(part.status=='low_signal').sum()))
                    for metric in ['cosine','rmse','area_error']:
                        if band=='Full' and metric=='area_error': continue
                        cols=[n+'_'+metric for n in RUNS]
                        paired=part.dropna(subset=cols)
                        mol=paired.groupby('molecule_id')[cols].mean()
                        if mol.empty: continue
                        for name in RUNS:
                            means.append(dict(**key,metric=metric,model=name,mean=mol[name+'_'+metric].mean(),
                                              molecules=len(mol),records=len(paired)))
                        for contrast,weights in CONTRASTS.items():
                            values=sum(w*mol[n+'_'+metric].to_numpy() for n,w in weights.items())
                            # Positive always denotes performance benefit.
                            if metric!='cosine': values=-values
                            # CI on headline / stratified whole-spectrum and
                            # overall windows only; avoid thousands of nominal tests.
                            lo=hi=np.nan
                            if (band=='Full' or group=='All') and len(values)>=10:
                                boot=np.array([rng.choice(values,len(values),replace=True).mean() for _ in range(args.bootstrap)])
                                lo,hi=np.quantile(boot,[.025,.975])
                            effects.append(dict(**key,metric=metric,contrast=contrast,mean=values.mean(),
                                                ci_low=lo,ci_high=hi,molecules=len(mol),records=len(paired),
                                                positive_fraction=np.mean(values>0)))
    pd.DataFrame(means).to_csv(out/'model_means.csv',index=False)
    pd.DataFrame(effects).to_csv(out/'paired_effects.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'eligibility_counts.csv',index=False)
    protocol=dict(models=inputs,dataset_sha256=dataset_hash,groups_source=str(membership_path),
                  device=args.device,batch_size=args.batch_size,windows=WINDOWS,
                  weighting='Measurements averaged within molecule, then molecules equally weighted; all four models use paired valid records.',
                  normalization='Nonnegative full-valid-mask min-max once; no local renormalization; no SG.',
                  window_filters='>=90% coverage; cosine requires experimental normalized window peak >=0.05. RMSE and area retain low-signal windows.',
                  contrasts=CONTRASTS,sign='Positive is beneficial: cosine difference; negative error difference.',
                  interaction='(GTM-GM)-(GT-G); conditional difference of theory gains, not a causal or mechanistic claim.',
                  bootstrap=f'{args.bootstrap} molecule-level resamples, seed624; exploratory pointwise 95% CI, no multiplicity correction; does not cover training seed variation.',
                  limitations=['Overlapping functional groups; no isolated mode attribution.','Cross-group phase/size/source confounding remains.','All current statistics use fresh uniformly batched inference. Historical discrepancies exported separately.'])
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(out,flush=True)


if __name__=='__main__': main()
