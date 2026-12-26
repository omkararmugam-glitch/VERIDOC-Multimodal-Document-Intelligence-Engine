"""Local artifact registry and integrity checks."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .core import ROOT
from .security import contained_path, load_json

MODEL_RUNS = {
    "field-model-v1.json": "models/field-model-evaluation.json",
    "field-model-v2.json": "models/multidomain-evaluation.json",
    "field-model-domain-v2.json":"results/domain-experiment.json",
    "document-model-v1.json":"models/multidomain-evaluation.json",
    "document-text-v1.json":"models/multidomain-evaluation.json",
    "handwritten-digit-v1.json":"models/handwritten-digit-evaluation.json",
    "receipt-total-v1.json":"results/external-experiment.json",
    "receipt-total-rapid-v1.json":"results/external-rapid-experiment.json",
    "document-model-v2.json":"results/real-classification-experiment.json",
    "texture-anomaly-v1.json":"results/texture-anomaly-experiment.json",
}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def register():
    models=[]
    for filename,run in MODEL_RUNS.items():
        path=ROOT/"models"/filename
        report=ROOT/run
        if path.is_file() and report.is_file():
            models.append({"name":filename,"artifact":str(path.relative_to(ROOT).as_posix()),
                           "sha256":digest(path),"bytes":path.stat().st_size,
                           "evaluation":run,"evaluation_sha256":digest(report)})
    manifests=[{"path":str(path.relative_to(ROOT).as_posix()),"sha256":digest(path)}
               for path in sorted((ROOT/"datasets").rglob("manifest.json"))]
    registry={"created_utc":datetime.now(timezone.utc).isoformat(),"models":models,"manifests":manifests}
    (ROOT/"models/registry.json").write_text(json.dumps(registry,indent=2),encoding="utf-8")
    return registry


def verify():
    registry=load_json(ROOT/"models/registry.json")
    checks=[]
    for model in registry["models"]:
        for path,expected in [(model["artifact"],model["sha256"]),(model["evaluation"],model["evaluation_sha256"])]:
            try:
                file=contained_path(ROOT,path)
                valid=file.is_file() and digest(file)==expected
            except (ValueError,OSError):
                valid=False
            checks.append({"path":path,"valid":valid})
    for record in registry["manifests"]:
        try:
            file=contained_path(ROOT,record["path"])
            valid=file.is_file() and digest(file)==record["sha256"]
        except (ValueError,OSError):
            valid=False
        checks.append({"path":record["path"],"valid":valid})
    return {"all_valid":all(item["valid"] for item in checks),"checks":checks}
