"""Verify all provisioned dataset, checkpoint and registered artifact digests."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from veridoc.security import verify_manifest,contained_path
from veridoc.registry import verify,digest


def main():
    dataset_manifests=sorted((ROOT/"datasets").rglob("manifest.json"))
    checkpoints=sorted((ROOT/"models/pretrained").rglob("manifest.json"))
    dataset_files=sum(len(verify_manifest(path.parent)["records"]) for path in dataset_manifests)
    checkpoint_files=sum(len(verify_manifest(path.parent)["records"]) for path in checkpoints)
    bench=json.loads((ROOT/"datasets/VERIDOC-Bench.json").read_text())
    for item in bench["components"]:
        path=contained_path(ROOT/"datasets",item["manifest"])
        if digest(path)!=item["sha256"]:
            raise RuntimeError("Benchmark component manifest checksum mismatch")
    result=verify()
    if not result["all_valid"]:
        raise RuntimeError("Model registry verification failed")
    from mlflow import MlflowClient
    summary=json.loads((ROOT/"tracking/summary.json").read_text())
    client=MlflowClient(tracking_uri=summary["tracking_uri"],registry_uri=summary["tracking_uri"])
    if not all(client.get_model_version(item["name"],item["version"]).run_id==item["run_id"] for item in summary["registered_models"]):
        raise RuntimeError("MLflow model version/run association mismatch")
    report={"dataset_manifests":len(dataset_manifests),"dataset_files":dataset_files,
            "pretrained_manifests":len(checkpoints),"pretrained_files":checkpoint_files,
            "registry_checks":len(result["checks"]),"mlflow_runs":len(client.search_runs([summary["experiment_id"]])),
            "registered_models":len(client.search_registered_models()),"verified":True}
    path=ROOT/"results/security/integrity.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
