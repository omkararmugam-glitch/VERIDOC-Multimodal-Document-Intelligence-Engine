"""Matched real receipt perturbation robustness evaluation."""
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image,ImageFilter
from .core import ROOT
from .external_experiment import ReceiptModel,receipt_rows,normalized_amount,detect


def run(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    model=ReceiptModel(json.loads((ROOT/"models/receipt-total-rapid-v1.json").read_text()))
    rng=np.random.default_rng(2026)
    rows=[]
    for ident,image,total,_ in receipt_rows("test",12):
        gold=normalized_amount(total)
        noise=Image.fromarray(np.clip(np.asarray(image,dtype=float)+rng.normal(0,25,(image.height,image.width,3)),0,255).astype("uint8"))
        low=image.resize((max(1,image.width//3),max(1,image.height//3)),Image.Resampling.BILINEAR)
        for name,view in [("clean",image),("blur",image.filter(ImageFilter.GaussianBlur(2))),
                          ("noise",noise),("low_resolution",low),("rotation",image.rotate(7,fillcolor="white"))]:
            candidates,elapsed=detect(view,"raw","rapid")
            ranked=model.rank(candidates)
            predicted=ranked["value"] if ranked else None
            accepted=ranked and ranked["confidence"]>=model.threshold
            rows.append({"id":ident,"condition":name,"prediction":predicted,"gold":gold,
                         "correct":predicted==gold,"accepted":bool(accepted),"seconds":elapsed})
    summary={}
    for condition in ("clean","blur","noise","low_resolution","rotation"):
        matches=[r for r in rows if r["condition"]==condition]
        summary[condition]={"exact_match":sum(r["correct"] for r in matches)/len(matches),
                            "selective_correct":sum(r["correct"] and r["accepted"] for r in matches)/len(matches),
                            "coverage":sum(r["accepted"] for r in matches)/len(matches),
                            "mean_seconds":sum(r["seconds"] for r in matches)/len(matches)}
    report={"summary":summary,"rows":rows,"protocol":"Frozen RapidOCR receipt ranker, 12 CORD test documents, deterministic distortions"}
    (output/"external-robustness-experiment.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return summary
