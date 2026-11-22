
from pathlib import Path

import joblib
from sklearn.datasets import load_iris

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "model.joblib"

model = joblib.load(MODEL_PATH)
iris = load_iris()


def predict(features):
    predicted_label = model.predict([features])[0]
    return iris.target_names[predicted_label]
