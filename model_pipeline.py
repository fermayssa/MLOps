"""
model_pipeline.py
Pipeline ML modulaire : prediction de la destination de sortie d'un patient diabetique
(domicile = 1, autre = 0) avec LightGBM. Dataset : Diabetes 130-US Hospitals.
Suivi des experiences et des modeles avec MLflow.
"""

import json
import os
import warnings
from contextlib import contextmanager
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # figures sans interface graphique
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
EXCLUDED_DISCHARGE_IDS = [11, 13, 14, 19, 20, 21]  # deces / hospice

# ----------------------------- Configuration MLflow ----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MLFLOW_TRACKING_URI = "sqlite:///" + os.path.join(BASE_DIR, "mlflow.db")
MLFLOW_ARTIFACT_ROOT = Path(BASE_DIR, "mlruns").as_uri()
MLFLOW_EXPERIMENT = "diabetes_discharge_destination"
REGISTERED_MODEL_NAME = "diabetes_discharge_lgbm"

DRUG_COLS = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]


def setup_mlflow():
    """Configure MLflow : backend SQLite, experience et dossier des artefacts."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(
            MLFLOW_EXPERIMENT, artifact_location=MLFLOW_ARTIFACT_ROOT
        )
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


@contextmanager
def mlflow_run(run_name):
    """Ouvre un run MLflow, ou reutilise le run deja actif (pipeline complet)."""
    setup_mlflow()
    if mlflow.active_run() is not None:
        yield mlflow.active_run()
    else:
        with mlflow.start_run(run_name=run_name) as run:
            yield run


def icd_group(code):
    """Regroupe un code diagnostic ICD-9 en grande categorie."""
    if pd.isna(code):
        return "Missing"
    c = str(code)
    if c[0] in "VE":
        return "External_V"
    n = float(c)
    if 390 <= n <= 459 or n == 785:
        return "Circulatory"
    if 460 <= n <= 519 or n == 786:
        return "Respiratory"
    if 520 <= n <= 579 or n == 787:
        return "Digestive"
    if int(n) == 250:
        return "Diabetes"
    if 800 <= n <= 999:
        return "Injury"
    if 710 <= n <= 739:
        return "Musculoskeletal"
    if 580 <= n <= 629 or n == 788:
        return "Genitourinary"
    if 140 <= n <= 239:
        return "Neoplasms"
    return "Other"


def build_features(df):
    """Cree les variables du modele a partir des colonnes brutes (sans la cible)."""
    d = df.copy()
    for c in ["diag_1", "diag_2", "diag_3"]:
        d[c] = d[c].apply(icd_group)
    age_map = {f"[{i}-{i + 10})": i + 5 for i in range(0, 100, 10)}
    d["age_mid"] = d["age"].map(age_map)
    d["n_drugs_active"] = (d[DRUG_COLS] != "No").sum(axis=1)
    d["n_drugs_changed"] = d[DRUG_COLS].isin(["Up", "Down"]).sum(axis=1)
    d["total_prior_visits"] = (
        d["number_outpatient"] + d["number_emergency"] + d["number_inpatient"]
    )
    d["meds_per_day"] = d["num_medications"] / d["time_in_hospital"].clip(lower=1)
    for c in ["admission_type_id", "admission_source_id"]:
        d[c] = d[c].astype(str)
    drop = [
        "encounter_id",
        "patient_nbr",
        "discharge_disposition_id",
        "readmitted",
        "weight",
        "age",
        "examide",
        "citoglipton",
        "payer_code",
        "target_home",
    ]
    return d.drop(columns=[c for c in drop if c in d.columns])


def prepare_data(path, test_size=0.2):
    """
    Charge et pretraite les donnees.

    Args:
        path (str): chemin du fichier diabetic_data.csv.
        test_size (float): part du jeu de test.
    Returns:
        X_train, X_test, y_train, y_test, g_train
        (g_train = identifiants patients, utiles pour la CV groupee).
    """
    df = pd.read_csv(path, na_values=["?", "Unknown/Invalid"])
    df = df[~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)].copy()
    df["target_home"] = (df["discharge_disposition_id"] == 1).astype(int)

    y = df["target_home"]
    groups = df["patient_nbr"]
    X = build_features(df)

    # Split par patient : un meme patient n'est jamais dans train ET test
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups))
    return (
        X.iloc[train_idx],
        X.iloc[test_idx],
        y.iloc[train_idx],
        y.iloc[test_idx],
        groups.iloc[train_idx],
    )


def build_pipeline(X):
    """Construit le Pipeline sklearn (pretraitement + LightGBM)."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    prep = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        (
                            "imp",
                            SimpleImputer(strategy="constant", fill_value="Unknown"),
                        ),
                        (
                            "ohe",
                            OneHotEncoder(handle_unknown="ignore", min_frequency=0.01),
                        ),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    clf = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    return Pipeline([("prep", prep), ("clf", clf)])


def train_model(X_train, y_train, g_train=None, tune=False):
    """
    Entraine le modele LightGBM et le suit avec MLflow (parametres + modele).

    Args:
        tune (bool): si True, optimise les hyperparametres (RandomizedSearchCV groupee).
    Returns:
        Pipeline entraine.
    """
    with mlflow_run("train"):
        mlflow.log_params(
            {
                "model_type": "LightGBM",
                "tune": tune,
                "n_train": len(X_train),
                "n_features": X_train.shape[1],
                "split": "GroupShuffleSplit_by_patient",
            }
        )
        pipe = build_pipeline(X_train)
        if not tune:
            model = pipe.fit(X_train, y_train)
        else:
            param_dist = {
                "clf__n_estimators": [200, 400],
                "clf__learning_rate": [0.02, 0.05, 0.1],
                "clf__num_leaves": [15, 31, 63],
                "clf__min_child_samples": [20, 50, 100],
                "clf__subsample": [0.7, 0.9, 1.0],
                "clf__colsample_bytree": [0.6, 0.8, 1.0],
                "clf__reg_lambda": [0, 1, 5],
            }
            search = RandomizedSearchCV(
                pipe,
                param_dist,
                n_iter=8,
                scoring="roc_auc",
                cv=GroupKFold(n_splits=3),
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            search.fit(X_train, y_train, groups=g_train)
            print("Meilleurs hyperparametres :", search.best_params_)
            model = search.best_estimator_
            mlflow.log_metric("cv_best_roc_auc", float(search.best_score_))

        # Hyperparametres reels du classifieur LightGBM
        clf_params = model.named_steps["clf"].get_params()
        keep = [
            "n_estimators",
            "learning_rate",
            "num_leaves",
            "min_child_samples",
            "subsample",
            "colsample_bytree",
            "reg_lambda",
            "class_weight",
        ]
        mlflow.log_params({f"lgbm_{k}": clf_params[k] for k in keep})

        # Enregistrement du modele (Model Registry)
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle",
            registered_model_name=REGISTERED_MODEL_NAME,
        )
    return model


def evaluate_model(model, X_test, y_test, threshold=0.5, save_dir="reports"):
    """
    Evalue le modele, affiche un resume lisible, sauvegarde les resultats
    (metrics.json, confusion_matrix.png, roc_curve.png) et les envoie a MLflow.
    """
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "accuracy": float((pred == y_test).mean()),
        "f1": f1_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
    }

    # --- Affichage terminal ---
    line = "=" * 58
    print(f"\n{line}\n  RESULTATS DU MODELE (seuil = {threshold})\n{line}")
    print(f"  Taille du jeu de test : {len(y_test)} patients\n")
    for name, value in metrics.items():
        print(f"  {name:<12}: {value:.4f}")

    cm = confusion_matrix(y_test, pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Reel : Autre", "Reel : Domicile"],
        columns=["Predit : Autre", "Predit : Domicile"],
    )
    print(f"\n{line}\n  MATRICE DE CONFUSION\n{line}")
    print(cm_df.to_string())

    print(f"\n{line}\n  RAPPORT PAR CLASSE\n{line}")
    print(
        classification_report(
            y_test, pred, target_names=["Autre destination", "Domicile"], digits=3
        )
    )

    # --- Sauvegarde des resultats ---
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump({k: round(v, 4) for k, v in metrics.items()}, f, indent=2)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Autre", "Domicile"]).plot(
        ax=ax, cmap="Blues", values_format="d"
    )
    ax.set_title("Matrice de confusion")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(
        y_test, proba, ax=ax, name=f"LightGBM (AUC = {metrics['roc_auc']:.3f})"
    )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title("Courbe ROC")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "roc_curve.png"), dpi=150)
    plt.close(fig)

    print(f"  Fichiers sauvegardes dans le dossier : {save_dir}/\n")

    # --- Suivi MLflow : metriques + artefacts ---
    with mlflow_run("evaluate"):
        mlflow.log_param("threshold", threshold)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.log_artifacts(save_dir, artifact_path="reports")
    return metrics


def save_model(model, path="models/discharge_model.joblib"):
    """Sauvegarde le modele entraine avec joblib."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(model, path)
    print(f"Modele sauvegarde : {path}")


def load_model(path="models/discharge_model.joblib"):
    """Charge un modele sauvegarde."""
    model = joblib.load(path)
    print(f"Modele charge : {path}")
    return model


def predict_patient(model, raw_df):
    """Predit la destination pour des lignes brutes (format diabetic_data.csv)."""
    feats = build_features(raw_df)
    p = model.predict_proba(feats)[:, 1]
    return pd.DataFrame(
        {
            "proba_domicile": p,
            "prediction": np.where(p >= 0.5, "Domicile", "Autre destination"),
        }
    )
