"""Controlled real-receipt tamper localization pilot, with train/calibration isolation."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from .external_experiment import receipt_rows
from .core import ROOT


def blocks(image):
    gray=image.convert("L")
    gray.thumbnail((512,512))
    data=np.asarray(gray,dtype=np.float32)/255
    features=[]
    bounds=[]
    for y in range(0,data.shape[0]-31,16):
        for x in range(0,data.shape[1]-31,16):
            patch=data[y:y+32,x:x+32]
            diff=np.concatenate([np.abs(np.diff(patch,axis=0)).ravel(),np.abs(np.diff(patch,axis=1)).ravel()])
            features.append([float(patch.std()),float(np.mean(diff)),float(np.median(diff)),
                             float(np.mean(diff>0.15)),float(np.mean((patch>0.12)&(patch<0.88))),
                             float(np.mean(np.abs(patch[1:-1,1:-1]-(patch[:-2,1:-1]+patch[2:,1:-1]+patch[1:-1,:-2]+patch[1:-1,2:])/4)))])
            bounds.append([x,y,x+32,y+32])
    return np.asarray(features),bounds,(gray.width,gray.height)


def inject(image,rng):
    from PIL import Image
    gray=image.convert("L")
    gray.thumbnail((512,512))
    data=np.asarray(gray).copy()
    y,x=data.shape[0]//2-16,data.shape[1]//2-16
    data[y:y+48,x:x+48]=rng.integers(0,256,(48,48),dtype=np.uint8)
    return Image.fromarray(data),[x,y,x+48,y+48]


def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/1024


def run(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261226)
    train_x=[]
    train_y=[]
    calibration=[]
    for index,(ident,image,_,_) in enumerate(receipt_rows("validation",16)):
        altered,patch=inject(image,rng)
        for condition,view in (("original",image),("altered",altered)):
            xs,bounds,_=blocks(view)
            labels=[int(condition=="altered" and overlap(box,patch)>=0.7) for box in bounds]
            if index<12:
                train_x.extend(xs)
                train_y.extend(labels)
            else:
                calibration.append((condition,xs,bounds,patch))
    classifier=LogisticRegression(max_iter=300,class_weight="balanced",random_state=2026).fit(train_x,train_y)
    weights=classifier.coef_[0]
    intercept=float(classifier.intercept_[0])
    score=lambda xs:expit(xs@weights+intercept)
    choices=[]
    for t in np.linspace(.5,.999,100):
        clean=sum(bool(np.any(score(xs)>=t)) for kind,xs,_,_ in calibration if kind=="original")
        detected=sum(any(p>=t and overlap(b,patch)>=.5 for p,b in zip(score(xs),bounds))
                     for kind,xs,bounds,patch in calibration if kind=="altered")
        choices.append((clean,-detected,float(t)))
    threshold=min(choices)[2]
    artifact={"weights":weights.tolist(),"intercept":intercept,"threshold":threshold,
              "scope":"Synthetic high-frequency noise patch indicator"}
    (ROOT/"models/texture-anomaly-v1.json").write_text(json.dumps(artifact),encoding="utf-8")
    rows=[]
    for ident,image,_,_ in receipt_rows("test",12):
        altered,patch=inject(image,rng)
        for condition,view in (("original",image),("altered",altered)):
            xs,bounds,shape=blocks(view)
            alerts=[{"bbox":box,"score":float(s)} for s,box in zip(score(xs),bounds) if s>=threshold]
            rows.append({"id":ident,"condition":condition,"alerts":alerts,"sample_size":shape,
                         "patch":patch if condition=="altered" else None,
                         "localized":condition=="altered" and any(overlap(a["bbox"],patch)>=.5 for a in alerts)})
    report={"train_receipts":12,"calibration_receipts":4,"test_receipts":12,"threshold":threshold,
            "original_alerts":sum(bool(r["alerts"]) for r in rows if r["condition"]=="original"),
            "altered_alerts":sum(bool(r["alerts"]) for r in rows if r["condition"]=="altered"),
            "localized":sum(r["localized"] for r in rows),"rows":rows,
            "limitations":"Learned detector for artificial high-frequency patches; not a general authenticity classifier."}
    (output/"texture-anomaly-experiment.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {k:v for k,v in report.items() if k!="rows"}


def predict(image,model_path):
    artifact=json.loads(Path(model_path).read_text())
    xs,bounds,shape=blocks(image)
    scores=expit(xs@np.asarray(artifact["weights"])+artifact["intercept"])
    return [{"kind":"learned_texture_indicator","sample_bbox":box,"sample_size":shape,"score":float(score),
             "interpretation":"Potential artificial high-frequency texture; not proof of manipulation"}
            for score,box in zip(scores,bounds) if score>=artifact["threshold"]]
