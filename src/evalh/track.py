import os
from pathlib import Path

from evalh.runner.run import Summary


def track(backend: str, summary: Summary, directory: Path) -> None:
    if backend == "local":
        return
    params = dict(summary)
    for key in ("metrics", "dataset", "generation"):
        params.pop(key)
    params.update({f"dataset.{key}": val for key, val in summary["dataset"].items()})
    params.update({f"generation.{key}": val for key, val in summary["generation"].items()})
    metrics: dict[str, float] = {}
    for metric, estimate in summary["metrics"].items():
        metrics[f"{metric}.value"] = estimate["value"]
        metrics[f"{metric}.low"] = estimate["low"]
        metrics[f"{metric}.high"] = estimate["high"]
    files = ("summary.json", "predictions.jsonl")
    if backend == "mlflow":
        import mlflow

        uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not uri:
            raise ValueError("set MLFLOW_TRACKING_URI before using MLflow")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "evalh"))
        with mlflow.start_run(run_name=summary["run_id"]):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            for name in files:
                mlflow.log_artifact(str(directory / name))
    elif backend == "wandb":
        import wandb

        with wandb.init(
            project=os.environ.get("WANDB_PROJECT", "evalh"),
            id=summary["run_id"],
            resume="allow",
            config=params,
        ) as run:
            run.log(metrics)
            artifact = wandb.Artifact(f"evalh-{summary['run_id']}", type="evaluation")
            for name in files:
                artifact.add_file(str(directory / name))
            run.log_artifact(artifact)
    else:
        raise ValueError(f"unknown tracking backend {backend!r}")
