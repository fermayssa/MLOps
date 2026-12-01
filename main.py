"""
main.py : execute les etapes du pipeline via la ligne de commande.

Exemples :
    python main.py --step prepare
    python main.py --step train
    python main.py --step train --tune
    python main.py --step evaluate
    python main.py --step predict
    python main.py --step all
"""

import argparse

import pandas as pd

from model_pipeline import (
    evaluate_model,
    load_model,
    mlflow_run,
    predict_patient,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - destination de sortie")
    parser.add_argument(
        "--step",
        required=True,
        choices=["prepare", "train", "evaluate", "predict", "all"],
    )
    parser.add_argument("--data", default="diabetic_data.csv", help="Chemin du CSV")
    parser.add_argument(
        "--model", default="models/discharge_model.joblib", help="Chemin du modele"
    )
    parser.add_argument(
        "--tune", action="store_true", help="Optimiser les hyperparametres (plus long)"
    )
    args = parser.parse_args()

    if args.step == "prepare":
        print("\n>>> ETAPE : PREPARATION DES DONNEES")
        X_train, X_test, y_train, y_test, _ = prepare_data(args.data)
        print(f"  Train : {X_train.shape[0]} lignes, {X_train.shape[1]} variables")
        print(f"  Test  : {X_test.shape[0]} lignes")
        print(f"  Part 'domicile' dans le train : {y_train.mean():.1%}")

    elif args.step == "train":
        print("\n>>> ETAPE : ENTRAINEMENT")
        X_train, X_test, y_train, y_test, g_train = prepare_data(args.data)
        model = train_model(X_train, y_train, g_train, tune=args.tune)
        save_model(model, args.model)

    elif args.step == "evaluate":
        print("\n>>> ETAPE : EVALUATION")
        _, X_test, _, y_test, _ = prepare_data(args.data)
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)

    elif args.step == "predict":
        print("\n>>> ETAPE : PREDICTION")
        model = load_model(args.model)
        sample = pd.read_csv(args.data, na_values=["?", "Unknown/Invalid"]).head(5)
        print(predict_patient(model, sample))

    elif args.step == "all":
        print("\n>>> PIPELINE COMPLET")

        print("\n[1/6] Preparation des donnees")
        X_train, X_test, y_train, y_test, g_train = prepare_data(args.data)
        print(f"  Train : {X_train.shape[0]} lignes | Test : {X_test.shape[0]} lignes")

        # Un seul run MLflow pour l'entrainement et l'evaluation
        with mlflow_run("pipeline_all"):
            print("\n[2/6] Entrainement du modele")
            model = train_model(X_train, y_train, g_train, tune=args.tune)

            print("\n[3/6] Sauvegarde du modele")
            save_model(model, args.model)

            print("\n[4/6] Chargement du modele depuis le disque")
            model = load_model(args.model)

            print("\n[5/6] Evaluation")
            evaluate_model(model, X_test, y_test)

        print("\n[6/6] Prediction sur 5 patients")
        sample = pd.read_csv(args.data, na_values=["?", "Unknown/Invalid"]).head(5)
        print(predict_patient(model, sample))

        print("\n>>> PIPELINE TERMINE")


if __name__ == "__main__":
    main()
