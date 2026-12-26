"""Generate reproducible publication figures from measured result JSON."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"
def main():
    external=json.loads((RESULTS/"external-rapid-experiment.json").read_text())["cord"]["summary"]
    robust=json.loads((RESULTS/"external-robustness-experiment.json").read_text())["summary"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":11,
                         "axes.labelsize":9,"figure.dpi":150,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),layout="constrained")
    names=list(external)
    x=np.arange(len(names))
    axes[0,0].bar(x-0.18,[external[k]["exact_match"]*100 for k in names],width=.36,label="Exact match",color="#276789")
    axes[0,0].bar(x+0.18,[external[k]["coverage"]*100 for k in names],width=.36,label="Coverage",color="#a9c8d8")
    axes[0,0].set(xticks=x,xticklabels=names,ylim=(0,110),ylabel="Test receipts (%)",
                  title="A. Matched receipt ablation (n = 12)")
    axes[0,0].legend(frameon=False,loc="upper left",fontsize=8)
    axes[0,1].bar(names,[external[k]["mean_component_seconds"] for k in names],color="#527e75")
    axes[0,1].set(ylabel="Seconds per receipt",title="B. Mean component latency")
    axes[1,0].bar(names,[external[k]["unsupported_rate"]*100 for k in names],color="#c27e5e")
    axes[1,0].set(ylabel="Unsupported accepted values (%)",ylim=(0,35),title="C. Literal evidence check")
    labels=["Clean","Blur","Noise","Low res.","Rotation"]
    axes[1,1].bar(labels,[r["exact_match"]*100 for r in robust.values()],color="#276789")
    axes[1,1].set(ylabel="Exact total (%)",ylim=(0,110),title="D. Frozen ranker robustness")
    for ax in axes.flat:
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(RESULTS/"final-ablation.png",dpi=220,bbox_inches="tight")
    plt.close(fig)
    print("Saved measured ablation and robustness figure.")
if __name__=="__main__":
    main()
