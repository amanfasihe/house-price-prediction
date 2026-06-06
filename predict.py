import joblib
import pandas as pd

model = joblib.load("model.pkl")

sample = pd.DataFrame([{
    "area": 1500,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 1,
    "mainroad": 1,
    "guestroom": 0,
    "basement": 0,
    "hotwaterheating": 0,
    "airconditioning": 1,
    "parking": 1,
    "prefarea": 0,
    "furnishingstatus": 2
}])

print("🏠 Predicted Price:", model.predict(sample)[0])