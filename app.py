"""
app.py : API REST (FastAPI) exposant la fonction predict().

Lancement :
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
Documentation interactive : http://127.0.0.1:8000/docs
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Dict, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from model_pipeline import DRUG_COLS, load_model, predict_patient

logger = logging.getLogger("uvicorn.error")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.getenv(
    "MODEL_PATH", os.path.join(BASE_DIR, "models", "discharge_model.joblib")
)
THRESHOLD = 0.5
state = {"model": None}

AgeBand = Literal[
    "[0-10)",
    "[10-20)",
    "[20-30)",
    "[30-40)",
    "[40-50)",
    "[50-60)",
    "[60-70)",
    "[70-80)",
    "[80-90)",
    "[90-100)",
]
DRUG_VALUES = {"No", "Steady", "Up", "Down"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modele depuis le disque au demarrage de l'API."""
    try:
        state["model"] = load_model(MODEL_PATH)
        logger.info("Modele charge : %s", MODEL_PATH)
    except Exception as exc:  # modele absent ou illisible
        logger.error("Impossible de charger le modele (%s) : %s", MODEL_PATH, exc)
    yield
    state["model"] = None


app = FastAPI(
    title="API - Destination de sortie d'un patient diabetique",
    description="Predit si un patient sort a domicile ou vers une autre prise en charge.",
    version="1.0.0",
    lifespan=lifespan,
)


class Patient(BaseModel):
    """Donnees d'un sejour (colonnes brutes de diabetic_data.csv)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": "[70-80)",
                "race": "Caucasian",
                "gender": "Female",
                "admission_type_id": 1,
                "admission_source_id": 7,
                "time_in_hospital": 5,
                "medical_specialty": "InternalMedicine",
                "num_lab_procedures": 45,
                "num_procedures": 1,
                "num_medications": 15,
                "number_outpatient": 0,
                "number_emergency": 0,
                "number_inpatient": 1,
                "diag_1": "428",
                "diag_2": "250.01",
                "diag_3": "401",
                "number_diagnoses": 8,
                "max_glu_serum": "None",
                "A1Cresult": ">8",
                "change": "Ch",
                "diabetesMed": "Yes",
                "medications": {"insulin": "Up", "metformin": "Steady"},
            }
        }
    )

    age: AgeBand
    race: Optional[str] = None
    gender: Optional[str] = None
    admission_type_id: int = Field(..., ge=1)
    admission_source_id: int = Field(..., ge=1)
    time_in_hospital: int = Field(..., ge=1, le=14)
    medical_specialty: Optional[str] = None
    num_lab_procedures: int = Field(..., ge=0)
    num_procedures: int = Field(..., ge=0)
    num_medications: int = Field(..., ge=0)
    number_outpatient: int = Field(0, ge=0)
    number_emergency: int = Field(0, ge=0)
    number_inpatient: int = Field(0, ge=0)
    diag_1: Optional[str] = None
    diag_2: Optional[str] = None
    diag_3: Optional[str] = None
    number_diagnoses: int = Field(..., ge=1)
    max_glu_serum: str = "None"
    A1Cresult: str = "None"
    change: Literal["No", "Ch"] = "No"
    diabetesMed: Literal["Yes", "No"] = "No"
    # Medicaments : seuls ceux fournis sont modifies, les autres valent "No"
    medications: Dict[str, str] = {}

    @field_validator("medications")
    @classmethod
    def check_medications(cls, value):
        for drug, dose in value.items():
            if drug not in DRUG_COLS:
                raise ValueError(f"Medicament inconnu : {drug}")
            if dose not in DRUG_VALUES:
                raise ValueError(f"Valeur invalide pour {drug} : {dose}")
        return value


class PredictionResponse(BaseModel):
    proba_domicile: float
    prediction: str
    threshold: float


def to_dataframe(patient: Patient) -> pd.DataFrame:
    """Convertit la requete en une ligne au format diabetic_data.csv."""
    row = {drug: "No" for drug in DRUG_COLS}
    row.update(patient.medications)
    row.update(patient.model_dump(exclude={"medications"}))
    row = {k: (np.nan if v is None else v) for k, v in row.items()}
    return pd.DataFrame([row])


@app.get("/")
def root():
    return {"message": "API de prediction - voir /docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: Patient):
    """Predit la destination de sortie (Domicile / Autre destination)."""
    model = state["model"]
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modele non charge. Verifier MODEL_PATH : {MODEL_PATH}",
        )
    try:
        result = predict_patient(model, to_dataframe(patient)).iloc[0]
    except Exception as exc:
        logger.exception("Erreur de prediction")
        raise HTTPException(
            status_code=500, detail=f"Erreur lors de la prediction : {exc}"
        ) from exc
    return PredictionResponse(
        proba_domicile=round(float(result["proba_domicile"]), 4),
        prediction=str(result["prediction"]),
        threshold=THRESHOLD,
    )
