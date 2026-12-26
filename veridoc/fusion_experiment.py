"""Matched recognition-view agreement evaluation on frozen held-out invoices."""
import json
import time
from pathlib import Path
from .core import ROOT, process, profile
from .field_model import FieldModel


def run(output):
    directory = ROOT / "datasets/field-model-v1"
    records = json.loads((directory/"manifest.json").read_text())["records"]
    model = FieldModel.load(ROOT/"models/field-model-v1.json")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in records:
        if record["split"] != "test":
            continue
        truth = {(f["key"],f["value"]) for f in record["fields"] if f["key"]!="other"}
        for fused in (False,True):
            start = time.perf_counter()
            doc = process(directory/record["path"], profile("smoke"), mode="raw", field_model=model, fuse=fused)
            accepted = {(f["key"],f["value"]) for f in doc["fields"]}
            rows.append({"sample":record["path"],"fused":fused,"tp":len(accepted&truth),"fp":len(accepted-truth),
                         "fn":len(truth-accepted),"review":len(doc["review"]),"seconds":time.perf_counter()-start,
                         "predictions":doc["fields"],"review_items":doc["review"]})
    summary = {}
    for fused in (False,True):
        selected = [r for r in rows if r["fused"]==fused]
        tp,fp,fn = [sum(r[k] for r in selected) for k in ("tp","fp","fn")]
        summary["agreement" if fused else "single"] = {"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
            "f1":2*tp/max(1,2*tp+fp+fn),"tp":tp,"fp":fp,"fn":fn,
            "mean_seconds":sum(r["seconds"] for r in selected)/len(selected),
            "review":sum(r["review"] for r in selected)}
    (output/"fusion-experiment.json").write_text(json.dumps({"summary":summary,"rows":rows},indent=2),encoding="utf-8")
    return summary
