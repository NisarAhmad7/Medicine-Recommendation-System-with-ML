
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import clean_value, predict_disease, get_recommendations


# Test1: Clean values


def test_clean_value():
    assert clean_value(" Fever ") == "Fever"
    assert clean_value("Headache") == "Headache"
    assert clean_value(np.nan) == ""


# Test 2: Disease prediction
def test_predict_disease():

    class FakeModel:
        def predict(self, X):
            assert len(X) == 1
            assert list(X[0]) == [1, 1, 0]
            return [0]

    symptoms_dict = {
        "itching": 0,
        "skin_rash": 1,
        "fever": 2,
    }

    disease_mapping = {
        0: "Fungal infection"
    }

    result = predict_disease(
        FakeModel(),
        ["itching", "skin_rash"],
        symptoms_dict,
        disease_mapping,
    )

    assert result == "Fungal infection"


# Test3: Recommendations

def test_get_recommendations():

    description = pd.DataFrame({
        "Disease": ["Fungal infection"],
        "Description": ["A fungal skin condition."]
    })

    precautions = pd.DataFrame({
        "Disease": ["Fungal infection"],
        "Precaution_1": ["Keep skin clean"],
        "Precaution_2": ["Keep skin dry"],
        "Precaution_3": ["Use clean clothes"],
        "Precaution_4": ["Consult a doctor"],
    })

    medications = pd.DataFrame({
        "Disease": ["Fungal infection"],
        "Medication": ["Example medication"]
    })

    diets = pd.DataFrame({
        "Disease": ["Fungal infection"],
        "Diet": ["Balanced diet"]
    })

    workout = pd.DataFrame({
        "disease": ["Fungal infection"],
        "workout": ["Light activity"]
    })

    desc, pre, med, die, wrkout = get_recommendations(
        "Fungal infection",
        description,
        precautions,
        medications,
        diets,
        workout,
    )

    assert desc == "A fungal skin condition."

    assert pre == [
        "Keep skin clean",
        "Keep skin dry",
        "Use clean clothes",
        "Consult a doctor",
    ]

    assert med == ["Example medication"]
    assert die == ["Balanced diet"]
    assert wrkout == ["Light activity"]