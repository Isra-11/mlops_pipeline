"""Orchestration du pipeline Machine Learning avec Prefect."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

import main

# Seuls ces fichiers sont analysés (remarque du sujet)
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
TEST_FILE = "test_model_pipeline.py"


def run_command(command):
    """Exécute une commande système et échoue si elle échoue."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    output = (result.stdout + result.stderr).strip()
    if output:
        logger.info(output)
    if result.returncode != 0:
        raise RuntimeError(f"Échec de la commande : {' '.join(command)}")


# ---------- Tâches liées au projet et au code ----------


@task(name="Récupérer le projet", cache_policy=NO_CACHE)
def get_project():
    """Met à jour le projet depuis le dépôt Git distant."""
    logger = get_run_logger()
    if not Path(".git").exists():
        logger.warning("Aucun dépôt Git ici : étape ignorée.")
        return
    remote = subprocess.run(["git", "remote"], capture_output=True, text=True)
    if not remote.stdout.strip():
        logger.warning("Aucun dépôt distant configuré : étape ignorée.")
        return
    run_command(["git", "pull", "--ff-only"])


@task(name="Installer les dépendances", cache_policy=NO_CACHE)
def install_dependencies():
    """Installe les bibliothèques de requirements.txt."""
    run_command(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    )


@task(name="Formatage du code", cache_policy=NO_CACHE)
def format_code():
    """Met le code en forme avec black."""
    run_command([sys.executable, "-m", "black", *CODE_FILES])


@task(name="Qualité du code", cache_policy=NO_CACHE)
def check_quality():
    """Vérifie la qualité du code avec flake8."""
    run_command([sys.executable, "-m", "flake8", "--max-line-length=88", *CODE_FILES])


@task(name="Sécurité du code", cache_policy=NO_CACHE)
def check_security():
    """Cherche les failles avec bandit (gravité moyenne et haute)."""
    run_command([sys.executable, "-m", "bandit", "-ll", *CODE_FILES])


@task(name="Tests unitaires", cache_policy=NO_CACHE)
def run_tests():
    """Exécute les tests unitaires avec pytest."""
    run_command([sys.executable, "-m", "pytest", TEST_FILE, "-v"])


@task(name="Nettoyage", cache_policy=NO_CACHE)
def clean_files():
    """Supprime les fichiers générés (modèle, scaler, caches)."""
    logger = get_run_logger()
    for name in ["model.joblib", "scaler.joblib"]:
        path = Path(name)
        if path.exists():
            path.unlink()
            logger.info("Supprimé : %s", name)
    for name in ["__pycache__", ".pytest_cache"]:
        if Path(name).exists():
            shutil.rmtree(name)
            logger.info("Supprimé : %s", name)


# ---------- Tâches liées aux données et au modèle ----------


@task(name="Préparation des données", cache_policy=NO_CACHE, log_prints=True)
def prepare_data_task():
    """Prépare les données."""
    data = main.prepare_data()
    print("Data prepared.")
    return data


@task(name="Entraînement du modèle", cache_policy=NO_CACHE, log_prints=True)
def train_model_task(x_train, y_train):
    """Entraîne le modèle."""
    model = main.train_model(x_train, y_train)
    print("Model trained.")
    return model


@task(name="Sauvegarde du modèle", cache_policy=NO_CACHE, log_prints=True)
def save_model_task(model):
    """Sauvegarde le modèle."""
    main.save_model(model)


@task(name="Chargement du modèle", cache_policy=NO_CACHE, log_prints=True)
def load_model_task():
    """Charge le modèle sauvegardé."""
    return main.load_model()


@task(name="Évaluation du modèle", cache_policy=NO_CACHE, log_prints=True)
def evaluate_model_task(model, x_test, y_test):
    """Évalue le modèle."""
    return main.evaluate_model(model, x_test, y_test)


@task(name="Prédiction", cache_policy=NO_CACHE, log_prints=True)
def predict_task():
    """Prédit sur les données de test."""
    main.run_predict()


# ---------- Flows ----------


@flow(name="install")
def install_flow():
    """Récupère le projet et installe les dépendances."""
    get_project()
    install_dependencies()


@flow(name="code")
def code_flow():
    """Formatage, qualité, sécurité et tests."""
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="clean")
def clean_flow():
    """Supprime les fichiers générés."""
    clean_files()


@flow(name="train")
def train_flow():
    """Préparation, entraînement et sauvegarde."""
    x_train, _, y_train, _ = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Chargement et évaluation du modèle."""
    _, x_test, _, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="predict")
def predict_flow():
    """Prédiction avec le modèle sauvegardé."""
    predict_task()


@flow(name="all")
def all_flow():
    """Pipeline complet."""
    get_project()
    install_dependencies()
    code_flow()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


FLOWS = {
    "all": all_flow,
    "install": install_flow,
    "code": code_flow,
    "clean": clean_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
}


def cli():
    """Lance le flow demandé en ligne de commande."""
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS, default="all", help="Flow à lancer")
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    cli()
