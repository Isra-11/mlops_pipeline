"""Déploiement et planification des flows Prefect."""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)


def build_deployments():
    """Décrit les déploiements. Le flow all tourne chaque jour à 02:00."""
    return [
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone="Africa/Tunis"),
            tags=["mlops", "full-pipeline"],
        ),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["mlops"]),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["mlops"]),
        train_flow.to_deployment(name="ml-pipeline-train", tags=["mlops"]),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", tags=["mlops"]),
        predict_flow.to_deployment(name="ml-pipeline-predict", tags=["mlops"]),
    ]


if __name__ == "__main__":
    serve(*build_deployments())
