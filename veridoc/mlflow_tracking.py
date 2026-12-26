"""Offline MLflow tracking and SQLite registry for measured VERIDOC runs."""
import json
import math
from pathlib import Path

from .core import ROOT
from .registry import register, digest


def numeric_metrics(data, prefix=""):
    for key,value in data.items():
        name = prefix+key
        if isinstance(value,dict):
            yield from numeric_metrics(value,name+".")
        elif isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):
            yield name,float(value)


def sync():
    import mlflow
    from mlflow import MlflowClient
    tracking = ROOT/"tracking"
    tracking.mkdir(parents=True,exist_ok=True)
    artifacts = tracking/"artifacts"
    artifacts.mkdir(exist_ok=True)
    uri = "sqlite:///"+(tracking/"mlflow.db").as_posix()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name("VERIDOC measured experiments")
    if experiment is None:
        experiment_id = client.create_experiment("VERIDOC measured experiments",artifact_location=artifacts.as_uri())
    else:
        experiment_id = experiment.experiment_id
    registry = register()
    runs = []
    existing_runs = client.search_runs([experiment_id])
    by_hash = {run.data.tags.get("veridoc.sha256"):run for run in existing_runs}
    for model in registry["models"]:
        path=ROOT/model["artifact"]
        evaluation=ROOT/model["evaluation"]
        name=Path(model["name"]).stem
        tag = model["sha256"]+":"+model["evaluation_sha256"]
        # Import the observed measurements; avoid implying that training is being rerun.
        previous = by_hash.get(tag)
        if previous is None:
            with mlflow.start_run(experiment_id=experiment_id,run_name=name,tags={"veridoc.sha256":tag,"source":"recorded local evaluation"}) as active:
                report=json.loads(evaluation.read_text())
                mlflow.log_params({"model":name,"evaluation":model["evaluation"],"weights_sha256":model["sha256"]})
                metrics=dict(numeric_metrics(report))
                mlflow.log_metrics(metrics)
                mlflow.log_artifact(str(path),artifact_path="model")
                mlflow.log_artifact(str(evaluation),artifact_path="evaluation")
                run_id=active.info.run_id
        else:
            run_id=previous.info.run_id
        try:
            client.get_registered_model(name)
        except mlflow.exceptions.MlflowException:
            client.create_registered_model(name)
        versions=client.search_model_versions(f"name = '{name}'")
        version=next((v for v in versions if v.run_id==run_id),None)
        if version is None:
            source=client.get_run(run_id).info.artifact_uri+"/model/"+path.name
            version=client.create_model_version(name,source,run_id)
            client.set_model_version_tag(name,version.version,"sha256",model["sha256"])
            client.set_model_version_tag(name,version.version,"format","veridoc-json")
        runs.append({"name":name,"run_id":run_id,"version":version.version,
                     "sha256":model["sha256"],"metrics":len(client.get_run(run_id).data.metrics)})
    # Pretrained checkpoints remain in their verified local directories instead of duplicating weights.
    for name,relative,evaluation in [
        ("smolvlm-256m","models/pretrained/smolvlm-256m","results/external-experiment.json"),
        ("trocr-small-handwritten","models/pretrained/trocr-small-handwritten","results/handwriting-experiment.json"),
        ("table-transformer","models/pretrained/table-transformer","results/table-transformer-experiment.json")]:
        directory=ROOT/relative
        manifest=directory/"manifest.json"
        report=ROOT/evaluation
        if not manifest.is_file() or not report.is_file():
            continue
        tag=digest(manifest)+":"+digest(report)
        previous=by_hash.get(tag)
        if previous is None:
            with mlflow.start_run(experiment_id=experiment_id,run_name=name,tags={"veridoc.sha256":tag,"source":"pretrained local checkpoint evaluation"}) as active:
                mlflow.log_params({"checkpoint":relative,"manifest_sha256":digest(manifest)})
                mlflow.log_metrics(dict(numeric_metrics(json.loads(report.read_text(encoding="utf-8")))))
                mlflow.log_artifact(str(manifest),artifact_path="checkpoint")
                mlflow.log_artifact(str(report),artifact_path="evaluation")
                run_id=active.info.run_id
        else:
            run_id=previous.info.run_id
        try:
            client.get_registered_model(name)
        except mlflow.exceptions.MlflowException:
            client.create_registered_model(name)
        versions=client.search_model_versions(f"name = '{name}'")
        version=next((v for v in versions if v.run_id==run_id),None)
        if version is None:
            version=client.create_model_version(name,directory.as_uri(),run_id)
            client.set_model_version_tag(name,version.version,"manifest_sha256",digest(manifest))
            client.set_model_version_tag(name,version.version,"format","transformers-local")
        runs.append({"name":name,"run_id":run_id,"version":version.version,
                     "sha256":digest(manifest),"metrics":len(client.get_run(run_id).data.metrics)})
    # Track non-model experiments as well.
    for path in sorted((ROOT/"results").glob("*.json")):
        if not any(word in path.stem for word in ("experiment","benchmark","audit")):
            continue
        tag=digest(path)
        if tag in by_hash:
            continue
        with mlflow.start_run(experiment_id=experiment_id,run_name=path.stem,tags={"veridoc.sha256":tag,"source":"recorded local evaluation"}):
            mlflow.log_metrics(dict(numeric_metrics(json.loads(path.read_text()))))
            mlflow.log_artifact(str(path),artifact_path="evaluation")
    result={"tracking_uri":uri,"experiment_id":experiment_id,"mlflow_version":mlflow.__version__,
            "run_count":len(client.search_runs([experiment_id])),"registered_models":runs}
    (tracking/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
