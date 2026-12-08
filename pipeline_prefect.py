"""
pipeline_prefect.py : orchestration du pipeline ML avec Prefect.

Lancement :
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train        (alias : entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow predict
    python pipeline_prefect.py --flow all
"""

import argparse
import os
import subprocess  # nosec B404
import sys

import pandas as pd
from prefect import flow, get_run_logger, task

from model_pipeline import (
    evaluate_model,
    load_model,
    mlflow_run,
    predict_patient,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "diabetic_data.csv"
MODEL_PATH = "models/discharge_model.joblib"
# On ne cible que nos 3 fichiers (sinon flake8/bandit scannent le venv : tres long)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = 8000
MLFLOW_PORT = 5000
# A personnaliser (ou via les variables d'environnement DOCKER_IMAGE / DOCKER_USER)
DOCKER_IMAGE = os.getenv("DOCKER_IMAGE", "prenom_nom_classe_mlops")
DOCKER_USER = os.getenv("DOCKER_USER", "votre_user_dockerhub")
CONTAINER_NAME = "mlops-api"


def run_command(cmd, allow_failure=False):
    """Execute une commande shell, journalise la sortie et verifie le code retour."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(  # nosec B603
        cmd, capture_output=True, text=True, check=False
    )
    if result.stdout:
        logger.info("\n%s", result.stdout)
    if result.stderr:
        logger.info("\n%s", result.stderr)
    if result.returncode != 0:
        if allow_failure:
            logger.warning("Code retour %s (non bloquant)", result.returncode)
        else:
            raise RuntimeError(f"Echec ({result.returncode}) : {' '.join(cmd)}")
    return result.returncode


# ----------------------------- TASKS : code ------------------------------
@task(name="Installer les dependances")
def install_dependencies():
    return run_command(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"]
    )


@task(name="Formatage du code (black)")
def format_code():
    return run_command([sys.executable, "-m", "black", *PROJECT_FILES])


@task(name="Qualite du code (flake8)")
def check_quality():
    return run_command(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=100",
            "--extend-ignore=E203,W503,E402",
            *PROJECT_FILES,
        ],
        allow_failure=True,
    )


@task(name="Securite du code (bandit)")
def check_security():
    return run_command(
        [sys.executable, "-m", "bandit", "-q", "-ll", *PROJECT_FILES],
        allow_failure=True,
    )


@task(name="Tests unitaires (pytest)")
def run_tests():
    return run_command([sys.executable, "-m", "pytest", "tests", "-q"])


# ----------------------------- TASKS : ML --------------------------------
@task(name="Preparation des donnees")
def prepare_data_task(path):
    return prepare_data(path)


@task(name="Entrainement du modele")
def train_model_task(X_train, y_train, g_train, tune=False):
    return train_model(X_train, y_train, g_train, tune=tune)


@task(name="Sauvegarder le modele")
def save_model_task(model, path):
    save_model(model, path)


@task(name="Charger le modele")
def load_model_task(path):
    return load_model(path)


@task(name="Evaluer le modele")
def evaluate_model_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


@task(name="Prediction")
def predict_task(model, data_path):
    sample = pd.read_csv(data_path, na_values=["?", "Unknown/Invalid"]).head(5)
    result = predict_patient(model, sample)
    get_run_logger().info("\n%s", result.to_string())
    return result


@task(name="Lancer l'API FastAPI")
def start_api_task(model_path, host, port):
    """Demarre uvicorn (bloquant : Ctrl+C pour arreter l'API)."""
    logger = get_run_logger()
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} absent : lancer d'abord --flow train")
    logger.info("API sur http://127.0.0.1:%s/docs (Ctrl+C pour arreter)", port)
    cmd = [sys.executable, "-m", "uvicorn", "app:app", "--host", host]
    cmd += ["--port", str(port)]
    return subprocess.run(cmd, check=False).returncode  # nosec B603


@task(name="Lancer l'interface MLflow")
def start_mlflow_ui_task(host, port):
    """Demarre mlflow ui (bloquant : Ctrl+C pour arreter)."""
    logger = get_run_logger()
    logger.info("MLflow UI sur http://127.0.0.1:%s (Ctrl+C pour arreter)", port)
    cmd = [sys.executable, "-m", "mlflow", "ui", "--host", host, "--port", str(port)]
    cmd += ["--backend-store-uri", "sqlite:///mlflow.db"]
    return subprocess.run(cmd, check=False).returncode  # nosec B603


@task(name="Docker : construire l'image")
def docker_build_task(image, model_path):
    """Construit l'image Docker de l'API (le modele doit exister)."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} absent : lancer d'abord --flow train")
    return run_command(["docker", "build", "-t", image, "."])


@task(name="Docker : pousser l'image sur Docker Hub")
def docker_push_task(image, hub_user):
    """Tague l'image puis la pousse sur Docker Hub (docker login deja fait)."""
    remote = f"{hub_user}/{image}:latest"
    run_command(["docker", "tag", image, remote])
    return run_command(["docker", "push", remote])


@task(name="Docker : lancer le conteneur")
def docker_run_task(image, port):
    """Relance le conteneur de l'API sur le port indique."""
    run_command(["docker", "rm", "-f", CONTAINER_NAME], allow_failure=True)
    cmd = ["docker", "run", "-d", "--name", CONTAINER_NAME]
    cmd += ["-p", f"{port}:8000", image]
    return run_command(cmd)


# ----------------------------- FLOWS -------------------------------------
@flow(name="code")
def code_flow():
    """Dependances, formatage, qualite, securite, tests unitaires."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow(data_path=DATA_PATH, model_path=MODEL_PATH, tune=False):
    """Preparation des donnees, entrainement et sauvegarde du modele."""
    X_train, X_test, y_train, y_test, g_train = prepare_data_task(data_path)
    model = train_model_task(X_train, y_train, g_train, tune)
    save_model_task(model, model_path)


@flow(name="evaluate")
def evaluate_flow(data_path=DATA_PATH, model_path=MODEL_PATH):
    """Chargement du modele sauvegarde et evaluation."""
    _, X_test, _, y_test, _ = prepare_data_task(data_path)
    model = load_model_task(model_path)
    return evaluate_model_task(model, X_test, y_test)


@flow(name="predict")
def predict_flow(data_path=DATA_PATH, model_path=MODEL_PATH):
    """Chargement du modele et prediction sur 5 patients."""
    model = load_model_task(model_path)
    return predict_task(model, data_path)


@flow(name="all")
def all_flow(data_path=DATA_PATH, model_path=MODEL_PATH, tune=False):
    """Pipeline complet : code, donnees, entrainement, sauvegarde, evaluation."""
    code_flow()
    X_train, X_test, y_train, y_test, g_train = prepare_data_task(data_path)
    # Un seul run MLflow pour l'entrainement et l'evaluation
    with mlflow_run("pipeline_all"):
        model = train_model_task(X_train, y_train, g_train, tune)
        save_model_task(model, model_path)
        evaluate_model_task(model, X_test, y_test)
    predict_task(model, data_path)


@flow(name="api")
def api_flow(model_path=MODEL_PATH, host=API_HOST, port=API_PORT):
    """Lancement de l'API FastAPI (/predict)."""
    start_api_task(model_path, host, port)


@flow(name="mlflow")
def mlflow_flow(host=API_HOST, port=MLFLOW_PORT):
    """Lancement de l'interface MLflow."""
    start_mlflow_ui_task(host, port)


@flow(name="cd")
def cd_flow(
    image=DOCKER_IMAGE,
    hub_user=DOCKER_USER,
    model_path=MODEL_PATH,
    port=API_PORT,
    push=True,
):
    """CD : construction de l'image, lancement du conteneur, publication."""
    docker_build_task(image, model_path)
    docker_run_task(image, port)
    if push:
        docker_push_task(image, hub_user)


def main():
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument(
        "--flow",
        required=True,
        choices=[
            "cd",
            "all",
            "train",
            "entrainement",
            "evaluate",
            "predict",
            "code",
            "api",
            "mlflow",
        ],
    )
    parser.add_argument("--data", default=DATA_PATH)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--port", type=int, default=API_PORT)
    parser.add_argument("--image", default=DOCKER_IMAGE)
    parser.add_argument("--hub-user", default=DOCKER_USER)
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()

    if args.flow == "code":
        code_flow()
    elif args.flow in ("train", "entrainement"):
        train_flow(args.data, args.model, args.tune)
    elif args.flow == "evaluate":
        evaluate_flow(args.data, args.model)
    elif args.flow == "predict":
        predict_flow(args.data, args.model)
    elif args.flow == "all":
        all_flow(args.data, args.model, args.tune)
    elif args.flow == "api":
        api_flow(args.model, API_HOST, args.port)
    elif args.flow == "mlflow":
        mlflow_flow(API_HOST, MLFLOW_PORT)
    elif args.flow == "cd":
        cd_flow(args.image, args.hub_user, args.model, args.port, not args.no_push)


if __name__ == "__main__":
    main()
