"""Extend document classification with licensed real receipt and chart data."""
import io
import json
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
from PIL import Image

from .core import ROOT
from .rapid_ocr import recognize
from .layout import reading_order
from .document_model import DocumentModel,document_features
from .train_multidomain import fit
from .external_experiment import receipt_rows


def document(image):
    lines=recognize(image)
    lines,columns=reading_order(lines,image.width)
    return {"pages":[{"page":1,"width":image.width,"height":image.height,"columns":columns,"lines":lines}]}


def chart_rows(split,count):
    path=next((ROOT/"datasets/chartqa-external/data").glob(f"{split}-*.parquet"))
    hashes=set()
    import hashlib
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
        row=batch.to_pylist()[0]
        data=row["image"]["bytes"]
        digest=hashlib.sha256(data).hexdigest()
        if digest in hashes:
            continue
        hashes.add(digest)
        with Image.open(io.BytesIO(data)) as im:
            yield digest,im.convert("RGB")
        if len(hashes)>=count:
            break


def run(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    root=ROOT/"datasets/multidomain-v1"
    manifest=json.loads((root/"manifest.json").read_text())["records"]
    groups={k:[] for k in ("train","calibration","test")}
    for record in manifest:
        if record["split"]=="train":
            doc={"pages":[{"page":1,"width":1000,"height":420,"columns":1,"lines":record["lines"]}]}
        else:
            with Image.open(root/record["path"]) as image:
                doc=document(image)
        groups[record["split"]].append((record["domain"],record["path"],doc))
    for idx,(ident,image,total,_) in enumerate(receipt_rows("validation",20)):
        groups["train" if idx<16 else "calibration"].append(("receipt",f"cord-validation-{ident}",document(image)))
    for idx,(ident,image) in enumerate(chart_rows("val",20)):
        groups["train" if idx<16 else "calibration"].append(("chart",f"chart-val-{ident}",document(image)))
    for ident,image,total,_ in receipt_rows("test",12):
        groups["test"].append(("receipt",f"cord-test-{ident}",document(image)))
    for ident,image in chart_rows("test",12):
        groups["test"].append(("chart",f"chart-test-{ident}",document(image)))
    train,cal,test=(groups[k] for k in ("train","calibration","test"))
    artifact=fit([document_features(d) for _,_,d in train],[label for label,_,_ in train],
                 [document_features(d) for _,_,d in cal],[label for label,_,_ in cal],True)
    (ROOT/"models/document-model-v2.json").write_text(json.dumps(artifact),encoding="utf-8")
    model=DocumentModel(artifact)
    rows=[{"truth":label,"id":ident,"prediction":model.predict(doc)} for label,ident,doc in test]
    by_class={}
    for label in sorted({row["truth"] for row in rows}):
        matches=[r for r in rows if r["truth"]==label]
        by_class[label]={"samples":len(matches),"accuracy":sum(r["truth"]==r["prediction"]["label"] for r in matches)/len(matches)}
    report={"train_documents":len(train),"calibration_documents":len(cal),"test_documents":len(test),
            "accuracy":sum(r["truth"]==r["prediction"]["label"] for r in rows)/len(rows),
            "real_accuracy":sum(r["truth"]==r["prediction"]["label"] for r in rows if r["truth"] in {"receipt","chart"})/24,
            "coverage":sum(not r["prediction"]["abstained"] for r in rows)/len(rows),"per_class":by_class,"rows":rows,
            "partitions":{key:[ident for _,ident,_ in value] for key,value in groups.items()}}
    (output/"real-classification-experiment.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {k:v for k,v in report.items() if k not in {"rows","partitions"}}
