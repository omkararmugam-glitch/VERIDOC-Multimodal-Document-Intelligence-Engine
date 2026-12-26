"""Compare constrained handwritten digit lines on unused held-out glyphs."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image,ImageFilter
from sklearn.datasets import load_digits

from .core import ROOT
from .benchmark import distance
from .digits import recognize_digit_line
from .handwriting import HandwritingModel


def run(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    directory=ROOT/"datasets"/"digit-lines-followup-v1"
    directory.mkdir(parents=True,exist_ok=True)
    original=json.loads((ROOT/"models/handwritten-digit-evaluation.json").read_text())
    indices=original["test_indices"][24:184]
    dataset=load_digits()
    rng=random.Random(2026)
    model=HandwritingModel(ROOT/"models/pretrained/trocr-small-handwritten")
    rows=[]
    for index in range(len(indices)//4):
        chosen=indices[index*4:index*4+4]
        image=Image.new("L",(390,100),255)
        x=16
        truth=""
        for ident in chosen:
            tile=Image.fromarray((255-dataset.images[ident]*255/16).astype("uint8")).resize((60,60),Image.Resampling.BICUBIC)
            image.paste(tile,(x,18+rng.randrange(0,5)))
            x+=60+rng.randrange(13,25)
            truth+=str(dataset.target[ident])
        if index%2:
            image=image.filter(ImageFilter.GaussianBlur(.4))
        path=directory/f"line-{index:02}.png"
        image.save(path)
        raw=model.read(image.convert("RGB"))["text"].replace(" ","")
        specialized=recognize_digit_line(image,ROOT/"models/handwritten-digit-v1.json")
        rows.append({"path":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"truth":truth,"indices":chosen,
                     "trocr":raw,"digit_model":specialized["candidate"],"review":specialized["review"],
                     "evidence":specialized["digits"]})
    summary={}
    for key in ("trocr","digit_model"):
        summary[key]={"samples":len(rows),"exact_accuracy":sum(r[key]==r["truth"] for r in rows)/len(rows),
                      "mean_cer":sum(distance(r["truth"],r[key])/len(r["truth"]) for r in rows)/len(rows)}
    accepted=[r for r in rows if not r["review"]]
    summary["digit_model"]["coverage"]=len(accepted)/len(rows)
    summary["digit_model"]["accepted_accuracy"]=sum(r["digit_model"]==r["truth"] for r in accepted)/len(accepted) if accepted else None
    manifest={"provenance":"Composited previously unused held-out UCI handwritten digit images; disjoint from original line pilot",
              "records":[{key:r[key] for key in ("path","sha256","truth","indices")} for r in rows]}
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (output/"digit-line-followup-experiment.json").write_text(json.dumps({"summary":summary,"rows":rows},indent=2),encoding="utf-8")
    return summary
