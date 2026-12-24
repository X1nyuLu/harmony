"""Preview glycerol and dibenzothiophene as alternatives to Figure 3C.

Saved seam-epoch99 predictions, SG(19,4) once; unsmoothed experiments and
identical per-molecule harmonic inputs. Exploratory selected cases only.
No inference, manuscript edits or replacement of the active main figure.
"""
from pathlib import Path
import hashlib
import json
import pickle
import sys

import lmdb
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rdkit import Chem
from rdkit.Chem import Draw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from publication.plotting.style import (
    apply_manuscript_style, HARMONET_COLOR, IR_COLOR, EXPERIMENT_COLOR,
)

DATASET = ROOT / "datasets/harmospec-v3-eqv3-fullml-direct-force/test.lmdb"
PREDICTIONS = ROOT / "results/harmonet_seam_final/predictions_exp_ir_epoch99.npz"
OUTPUT = ROOT / "publication/generated/metadata_cases/triplet_candidates"
CASES = [
    dict(key="glycerol", name="Glycerol", smiles="OCC(O)CO", ids=[943,944,2325],
         labels=["Gas · gas cell · no matrix", "Liquid · neat · no matrix", "Unknown phase · film · no matrix"],
         short=["Gas", "Liquid/neat", "Film"]),
    dict(key="dibenzothiophene", name="Dibenzothiophene", smiles="c1ccc2c(c1)sc1ccccc12", ids=[280,2674,2675],
         labels=["Gas · gas cell · no matrix", "Unknown phase · Nujol mull", "Unknown phase · KBr disc"],
         short=["Gas", "Nujol", "KBr"]),
]
WAVE = np.linspace(400,4000,1024)


def normalize(y, mask):
    y = np.asarray(y, dtype=float)
    assert np.isfinite(y[mask]).all() and np.ptp(y[mask]) > 0
    return np.where(mask, (y-y[mask].min())/np.ptp(y[mask]), np.nan)


def load_data():
    data, metrics, pair_rows = {}, [], []
    with lmdb.open(str(DATASET), readonly=True, lock=False, subdir=False) as env, env.begin() as txn, np.load(PREDICTIONS) as p:
        for case in CASES:
            records = [pickle.loads(txn.get(str(i).encode())) for i in case["ids"]]
            mask = np.logical_and.reduce([np.asarray(r["valid_mask"], bool) for r in records])
            assert mask.sum() >= 900
            curves = []
            for idx, r in zip(case["ids"], records):
                assert r["canonical_smiles"] == case["smiles"] and r["modality"] == "ir"
                assert r["full_ml_valid"] and r["eqv3_optimization_converged"]
                np.testing.assert_allclose(r["harmonic_spectrum"], records[0]["harmonic_spectrum"])
                hits = np.flatnonzero(p["sample_index"] == idx)
                assert len(hits) == 1
                j = hits[0]
                np.testing.assert_allclose(r["experimental_spectrum"], p["target"][j])
                assert np.array_equal(r["valid_mask"], p["mask"][j])
                pred = np.maximum(savgol_filter(p["pred"][j].astype(float),19,4),0)
                target, harmonic, pred = [normalize(y,mask) for y in
                                          [r["experimental_spectrum"], r["harmonic_spectrum"], pred]]
                score = float(pred[mask] @ target[mask]/(np.linalg.norm(pred[mask])*np.linalg.norm(target[mask])))
                curves.append(dict(target=target, harmonic=harmonic, pred=pred, score=score))
                metrics.append(dict(molecule=case["name"],record_index=idx,record_id=r["record_id"],
                    source=r["source"], **{k:r[k] for k in ["sample_phase","preparation","matrix_high","matrix_low"]},
                    common_valid_points=int(mask.sum()),cosine=score,postprocessing="sg19_4"))
            vectors = np.stack([d["target"][mask]/np.linalg.norm(d["target"][mask]) for d in curves])
            pairs = vectors @ vectors.T
            for i,a in enumerate(case["ids"]):
                for j,b in enumerate(case["ids"]):
                    pair_rows.append(dict(molecule=case["name"],record_a=a,record_b=b,cosine=pairs[i,j]))
            data[case["key"]] = dict(curves=curves,pairs=pairs,common_valid_points=int(mask.sum()))
    return data, metrics, pair_rows


def plot_candidates(cases, data, path):
    fig = plt.figure(figsize=(7*len(cases),10))
    gs = fig.add_gridspec(3,len(cases),height_ratios=[.8,5.1,1.7],
                         left=.095 if len(cases)==1 else .065,right=.97,bottom=.10,top=.92,
                         hspace=.33,wspace=.32)
    for col,case in enumerate(cases):
        d = data[case["key"]]
        structure = fig.add_subplot(gs[0,col])
        structure.imshow(Draw.MolToImage(Chem.MolFromSmiles(case["smiles"]),size=(650,160)))
        structure.set_axis_off()
        structure.set_title(case["name"],fontsize=14)
        ax = fig.add_subplot(gs[1,col])
        for row,(curve,label,idx) in enumerate(zip(d["curves"],case["labels"],case["ids"])):
            offset = (2-row)*1.5
            ax.fill_between(WAVE,offset,curve["target"]+offset,color=EXPERIMENT_COLOR,lw=0)
            ax.plot(WAVE,curve["harmonic"]+offset,color=IR_COLOR,ls="--",lw=1.1)
            ax.plot(WAVE,curve["pred"]+offset,color=HARMONET_COLOR,lw=1.4)
            ax.text(.01,offset+1.15,label,transform=ax.get_yaxis_transform(),fontsize=10,va="bottom")
            ax.text(.99,offset+1.03,f"#{idx} · cos = {curve['score']:.3f}",
                    transform=ax.get_yaxis_transform(),ha="right",fontsize=9,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.85,pad=.3))
        ax.set(xlim=(400,4000),ylim=(0,4.5),yticks=[],xticks=[1000,2000,3000,4000],
               xlabel=r"Wavenumber (cm$^{-1}$)",ylabel="Normalized intensity + offset")
        ax.spines[["top","right"]].set_visible(False)
        matrix = fig.add_subplot(gs[2,col])
        matrix.imshow(d["pairs"],cmap="Blues",vmin=0,vmax=1,aspect="auto")
        matrix.set_xticks(range(3),case["short"],fontsize=10)
        matrix.set_yticks(range(3),case["short"],fontsize=10)
        matrix.set_title("Experimental-spectrum pairwise cosine",fontsize=11)
        for (i,j),value in np.ndenumerate(d["pairs"]):
            matrix.text(j,i,f"{value:.3f}",ha="center",va="center",fontsize=11,
                        color="white" if value>.65 else "black")
    fig.legend(handles=[Patch(facecolor=EXPERIMENT_COLOR,label="Experimental"),
                        Line2D([],[],color=IR_COLOR,ls="--",label="EqV3 harmonic"),
                        Line2D([],[],color=HARMONET_COLOR,label="HarmoNet seam + SG(19,4)")],
               loc="upper center",ncol=3,frameon=False,fontsize=10)
    fig.text(.5,.025,"Common valid full-spectrum mask within each molecule; each curve min–max normalized.\n"
             "Only predictions are smoothed. Selected cases; metadata and source effects are not isolated.",
             ha="center",fontsize=9)
    fig.savefig(path,dpi=180,bbox_inches=None)
    plt.close(fig)


def main():
    apply_manuscript_style(ROOT)
    plt.rcParams.update({"savefig.bbox":None})
    data, metrics, pair_rows = load_data()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    plot_candidates(CASES,data,OUTPUT/"comparison.png")
    for case in CASES:
        plot_candidates([case],data,OUTPUT/f"{case['key']}.png")
    pd.DataFrame(metrics).to_csv(OUTPUT/"metrics.csv",index=False)
    pd.DataFrame(pair_rows).to_csv(OUTPUT/"experimental_pair_cosines.csv",index=False)
    (OUTPUT/"provenance.json").write_text(json.dumps(dict(dataset=str(DATASET),predictions=str(PREDICTIONS),
        predictions_sha256=hashlib.sha256(PREDICTIONS.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cases=CASES,
        sg=dict(window=19,order=4,mode="interp",clamp_nonnegative=True),
        normalization="Per-curve min-max on common valid full spectrum within each molecule",
        selection="Exploratory candidates selected for metadata diversity, spectral separation and native prediction quality"),indent=2)+"\n")
    print(pd.DataFrame(metrics).to_string(index=False))
    print(OUTPUT)


if __name__ == "__main__":
    main()
