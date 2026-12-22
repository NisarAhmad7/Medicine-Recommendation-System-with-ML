
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field



# Paths and Logging


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"
LOG_FILE = BASE_DIR / "log.txt"

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    encoding="utf-8",
)

logger = logging.getLogger("MedicineAPI")



# FastAPI Application


app = FastAPI(
    title="SmartMed AI API",
    description="Machine Learning Based Medicine Recommendation System",
    version="1.0.0",
)



# Load Model and Datasets


try:
    with open(DATA_DIR / "svc.pkl", "rb") as f:
        model = pickle.load(f)

    dataset = pd.read_csv(DATA_DIR / "Training.csv")

    description = pd.read_csv(DATA_DIR / "description.csv")
    precautions = pd.read_csv(DATA_DIR / "precautions_df.csv")
    medications = pd.read_csv(DATA_DIR / "medications.csv")
    diets = pd.read_csv(DATA_DIR / "diets.csv")
    workout = pd.read_csv(DATA_DIR / "workout_df.csv")

    symptoms = list(dataset.drop("prognosis", axis=1).columns)

    symptoms_dict = {
        symptom: index
        for index, symptom in enumerate(symptoms)
    }

    diseases = sorted(dataset["prognosis"].unique())

    disease_mapping = {
        index: disease
        for index, disease in enumerate(diseases)
    }

    logger.info("Medicine API initialized successfully")

except Exception:
    logger.exception("Failed to initialize Medicine API")
    raise



# Request Schema


class PredictionRequest(BaseModel):
    symptoms: list[str] = Field(
        min_length=1,
        description="List of symptoms selected by the user"
    )



# Helper Functions


def clean_value(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def predict_disease(selected_symptoms):

    input_vector = np.zeros(len(symptoms_dict), dtype=int)

    for symptom in selected_symptoms:
        if symptom not in symptoms_dict:
            raise ValueError(f"Unknown symptom: {symptom}")

        input_vector[symptoms_dict[symptom]] = 1

    encoded_prediction = int(model.predict([input_vector])[0])

    return disease_mapping[encoded_prediction]


def get_recommendations(disease):

    # Description
    desc_rows = description[
        description["Disease"].astype(str).str.strip() == disease
    ]

    desc = ""
    if not desc_rows.empty and "Description" in desc_rows.columns:
        desc = clean_value(desc_rows.iloc[0]["Description"])

    # Precautions
    pre_rows = precautions[
        precautions["Disease"].astype(str).str.strip() == disease
    ]

    precaution_list = []

    if not pre_rows.empty:
        for col in [
            "Precaution_1",
            "Precaution_2",
            "Precaution_3",
            "Precaution_4",
        ]:
            if col in pre_rows.columns:
                value = clean_value(pre_rows.iloc[0][col])
                if value:
                    precaution_list.append(value)

    # Medications
    med_rows = medications[
        medications["Disease"].astype(str).str.strip() == disease
    ]

    medication_list = []

    if not med_rows.empty and "Medication" in med_rows.columns:
        for value in med_rows["Medication"].tolist():
            value = clean_value(value)
            if value:
                medication_list.append(value)

    # Diet
    diet_rows = diets[
        diets["Disease"].astype(str).str.strip() == disease
    ]

    diet_list = []

    if not diet_rows.empty and "Diet" in diet_rows.columns:
        for value in diet_rows["Diet"].tolist():
            value = clean_value(value)
            if value:
                diet_list.append(value)

    # Workout
    workout_disease_column = (
        "disease" if "disease" in workout.columns else "Disease"
    )

    workout_rows = workout[
        workout[workout_disease_column].astype(str).str.strip() == disease
    ]

    workout_list = []

    workout_column = "workout" if "workout" in workout.columns else None

    if not workout_rows.empty and workout_column:
        for value in workout_rows[workout_column].tolist():
            value = clean_value(value)
            if value:
                workout_list.append(value)

    return {
        "description": desc,
        "precautions": precaution_list,
        "medications": medication_list,
        "diet": diet_list,
        "workout": workout_list,
    }



# API Endpoints


@app.get("/")
def home():

    return {
        "message": "SmartMed AI API is running",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
    }


@app.get("/symptoms")
def get_symptoms():

    return {
        "total_symptoms": len(symptoms),
        "symptoms": symptoms,
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        selected_symptoms = request.symptoms

        logger.info(
            "Prediction request received with %s symptoms",
            len(selected_symptoms),
        )

        predicted_disease = predict_disease(selected_symptoms)

        recommendations = get_recommendations(predicted_disease)

        logger.info("Prediction completed successfully")

        return {
            "predicted_disease": predicted_disease,
            "selected_symptoms": selected_symptoms,
            "recommendations": recommendations,
        }

    except ValueError as e:

        logger.warning("Invalid prediction request: %s", e)

        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    except Exception:

        logger.exception("Prediction API failed")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during prediction.",
        )
