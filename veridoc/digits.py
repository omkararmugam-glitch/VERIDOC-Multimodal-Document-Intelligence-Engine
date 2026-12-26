"""Local isolated handwritten-digit recognition baseline using bundled sklearn data."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.special import softmax

from .core import ROOT
from .security import bounded_file,load_json


def train(output):
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    data = load_digits()
    vectors = data.data/16
    train_idx, test_idx = train_test_split(np.arange(len(data.target)), test_size=0.25, random_state=2026,
                                           stratify=data.target)
    start = time.perf_counter()
    estimator = LogisticRegression(max_iter=500, random_state=2026).fit(vectors[train_idx],data.target[train_idx])
    elapsed = time.perf_counter()-start
    prediction = estimator.predict(vectors[test_idx])
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    artifact = {"classes":estimator.classes_.tolist(),"weights":estimator.coef_.tolist(),
                "intercept":estimator.intercept_.tolist(),"input_size":[8,8]}
    (output/"handwritten-digit-v1.json").write_text(json.dumps(artifact),encoding="utf-8")
    sample_dir = ROOT/"datasets"/"digits-local-v1"
    sample_dir.mkdir(parents=True,exist_ok=True)
    Image.fromarray((255-data.images[test_idx[0]]*255/16).astype("uint8")).save(sample_dir/"sample.png")
    report = {"source":"scikit-learn bundled load_digits (see bundled dataset description)",
              "dataset_sha256":hashlib.sha256(data.data.tobytes()+data.target.tobytes()).hexdigest(),
              "train_indices":train_idx.tolist(),"test_indices":test_idx.tolist(),
              "accuracy":float(accuracy_score(data.target[test_idx],prediction)),
              "classification_report":classification_report(data.target[test_idx],prediction,output_dict=True),
              "train_samples":len(train_idx),"test_samples":len(test_idx),"training_seconds":elapsed,
              "sample_truth":int(data.target[test_idx[0]]),"limitations":"Random stratified sample split; writer IDs unavailable in bundled data. Isolated 8x8 digit images only."}
    (sample_dir/"description.txt").write_text(data.DESCR,encoding="utf-8")
    (output/"handwritten-digit-evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {key:value for key,value in report.items() if key not in {"train_indices","test_indices","classification_report"}}


def recognize(path, model_path):
    artifact = load_json(model_path)
    with Image.open(bounded_file(path,20_000_000)) as source:
        if source.width*source.height > 4_000_000:
            raise ValueError("Digit image too large")
        image = ImageOps.invert(source.convert("L")).resize((8,8),Image.Resampling.LANCZOS)
    vector = np.asarray(image,dtype=float).reshape(-1)/255
    logits = np.asarray(artifact["weights"])@vector + np.asarray(artifact["intercept"])
    probabilities = softmax(logits)
    index = int(probabilities.argmax())
    score = float(probabilities[index])
    return {"digit": artifact["classes"][index] if score >= 0.5 else None,
            "candidate": artifact["classes"][index], "score": score,
            "scope": "isolated handwritten digit", "review": score < 0.5}

def recognize_digit_line(image, model_path):
    """Recognize separated handwritten digits; retain per-digit source boxes."""
    from scipy import ndimage
    artifact=load_json(model_path)
    gray=np.asarray(image.convert("L"))
    ink=gray<200
    active=ndimage.binary_closing(ink.any(axis=0),structure=np.ones(3,dtype=bool))
    labels,count=ndimage.label(active)
    digits=[]
    weights=np.asarray(artifact["weights"],dtype=float)
    intercept=np.asarray(artifact["intercept"],dtype=float)
    for index in range(1,count+1):
        xs=np.flatnonzero(labels==index)
        x0,x1=int(xs[0]),int(xs[-1])+1
        ys=np.flatnonzero(ink[:,x0:x1].any(axis=1))
        if len(ys)<3 or x1-x0<2:
            continue
        y0,y1=int(ys[0]),int(ys[-1])+1
        glyph=image.convert("L").crop((x0,y0,x1,y1))
        side=max(glyph.size)
        square=Image.new("L",(side,side),255)
        square.paste(glyph,((side-glyph.width)//2,(side-glyph.height)//2))
        vector=np.asarray(ImageOps.invert(square).resize((8,8),Image.Resampling.LANCZOS),dtype=float).reshape(-1)/255
        probabilities=softmax(weights@vector+intercept)
        best=int(probabilities.argmax())
        digits.append({"digit":str(artifact["classes"][best]),"score":float(probabilities[best]),"bbox":[x0,y0,x1,y1]})
    candidate="".join(digit["digit"] for digit in digits)
    review=not digits or any(digit["score"]<0.5 for digit in digits)
    return {"text":None if review else candidate,"candidate":candidate,"digits":digits,"review":review,
            "scope":"separated handwritten digits"}
