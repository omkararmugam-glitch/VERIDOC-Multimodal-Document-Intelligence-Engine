"""Domain-gated field extraction, calibrated separately on the validation partition."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from scipy.special import softmax
from .core import ROOT, process, profile
from .document_model import DocumentModel
from .field_model import FieldModel, candidate


def run(output):
    directory = ROOT/"datasets/multidomain-v1"
    records = json.loads((directory/"manifest.json").read_text())["records"]
    artifact = json.loads((ROOT/"models/field-model-v2.json").read_text())
    keys = {}
    for record in records:
        if record["split"]=="train":
            keys.setdefault(record["domain"],set()).update(field["key"] for field in record["fields"])
    artifact["domain_keys"] = {domain:sorted(fields) for domain,fields in keys.items()}
    model = FieldModel(artifact)
    classifier = DocumentModel.load(ROOT/"models/document-model-v1.json")
    logits,targets = [],[]
    for record in records:
        if record["split"]!="calibration":
            continue
        doc = process(directory/record["path"],profile("smoke"),mode="raw",document_model=classifier)
        domain = doc["classification"] if not doc["classification_prediction"]["abstained"] else None
        for line in doc["pages"][0]["lines"]:
            parsed = candidate(line["text"])
            if parsed:
                key = next((f["key"] for f in record["fields"] if f["value"]==parsed[1]),"other")
                logits.append(model.logits(*parsed,domain))
                targets.append(model.classes.index(key))
    logits = np.asarray(logits)
    targets = np.asarray(targets)
    def loss(temperature):
        return float(-np.log(softmax(logits/temperature,axis=1)[np.arange(len(targets)),targets].clip(1e-12)).mean())
    artifact["domain_temperature"] = float(minimize_scalar(loss,bounds=(0.2,10),method="bounded").x)
    probabilities = softmax(logits/artifact["domain_temperature"],axis=1)
    artifact["domain_threshold"] = 1.0
    for threshold in np.linspace(0.2,0.99,80):
        accepted = probabilities.max(axis=1)>=threshold
        if accepted.any() and np.mean(probabilities.argmax(axis=1)[accepted]==targets[accepted])>=0.9:
            artifact["domain_threshold"] = float(threshold)
            break
    model = FieldModel(artifact)
    (ROOT/"models/field-model-domain-v2.json").write_text(json.dumps(artifact),encoding="utf-8")
    original = json.loads((ROOT/"models/multidomain-evaluation.json").read_text())
    counts = Counter()
    rows = []
    paired_counts = []
    for record in original["predictions"]:
        prediction = record["models"]["document-model-v1"]
        domain = prediction["label"] if not prediction["abstained"] else None
        fields,review = model.extract({"page":1,"lines":record["ocr"]},domain)
        truth = {(f["key"],f["value"]) for f in record["truth_fields"] if f["key"]!="other"}
        observed = {(f["key"],f["value"]) for f in fields}
        counts.update({"tp":len(observed&truth),"fp":len(observed-truth),"fn":len(truth-observed),"review":len(review)})
        baseline = {(f["key"],f["value"]) for f in record["fields"]}
        paired_counts.append([[len(baseline&truth),len(baseline-truth),len(truth-baseline)],
                              [len(observed&truth),len(observed-truth),len(truth-observed)]])
        rows.append({"path":record["path"],"domain":domain,"fields":fields,"review":review})
    tp,fp,fn = [counts[k] for k in ("tp","fp","fn")]
    metrics={"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),"f1":2*tp/max(1,2*tp+fp+fn),
             "tp":tp,"fp":fp,"fn":fn,"review":counts["review"]}
    report={"baseline":original["fields"],"domain_gated":metrics,"calibration_candidates":len(targets),
            "temperature":artifact["domain_temperature"],"threshold":artifact["domain_threshold"],"rows":rows}
    counts_by_document = np.asarray(paired_counts)
    rng = np.random.default_rng(2026)
    boot = counts_by_document[rng.integers(len(counts_by_document),size=(5000,len(counts_by_document)))].sum(axis=1)
    f1 = 2*boot[:,:,0]/np.maximum(1,2*boot[:,:,0]+boot[:,:,1]+boot[:,:,2])
    wins = sum(r["rule"]!=r["truth"] and r["models"]["document-model-v1"]["label"]==r["truth"] for r in original["predictions"])
    losses = sum(r["rule"]==r["truth"] and r["models"]["document-model-v1"]["label"]!=r["truth"] for r in original["predictions"])
    report["paired_statistics"] = {"bootstrap_resamples":5000,
        "f1_delta_95_ci":np.quantile(f1[:,1]-f1[:,0],[0.025,0.975]).tolist(),
        "classification_wins":wins,"classification_losses":losses,
        "classification_exact_p":float(binomtest(wins,wins+losses,0.5).pvalue) if wins+losses else 1.0}
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    (output/"domain-experiment.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {key:value for key,value in report.items() if key!="rows"}
