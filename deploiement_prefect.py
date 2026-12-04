"""Déploiement et planification des flows Prefect."""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

TIMEZONE = "Africa/Tunis"


def build_deployments():
    """Décrit les déploiements et leur planification (heure de Tunis)."""
    return [
        # Chaque nuit à 02:00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone=TIMEZONE),
            tags=["mlops", "full-pipeline"],
        ),
        # Chaque lundi à 03:00
        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedule=Cron("0 3 * * 1", timezone=TIMEZONE),
            tags=["mlops", "training"],
        ),
        # Toutes les heures
        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedule=Cron("0 * * * *", timezone=TIMEZONE),
            tags=["mlops", "prediction"],
        ),
        # Sans planification : lancés à la demande
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", tags=["mlops"]),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["mlops"]),
        clean_flow.to_deployment(name="ml-pipeline-clean", tags=["maintenance"]),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["mlops"]),
    ]


if __name__ == "__main__":
    serve(*build_deployments())
