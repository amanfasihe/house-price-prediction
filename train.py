import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# load data
df = pd.read_csv("data/housing.csv")

# convert YES/NO columns into 0/1
binary_cols = [
    "mainroad", "guestroom", "basement",
    "hotwaterheating", "airconditioning", "prefarea"
]

for col in binary_cols:
    df[col] = df[col].map({"yes": 1, "no": 0})

# encode furnishingstatus
df["furnishingstatus"] = df["furnishingstatus"].map({
    "furnished": 2,
    "semi-furnished": 1,
    "unfurnished": 0
})

# split
X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# model
model = RandomForestRegressor(n_estimators=200, random_state=42)

# train
model.fit(X_train, y_train)

# score
score = model.score(X_test, y_test)
print("🔥 R2 Score:", score)

# save model
joblib.dump(model, "model.pkl")

print("✅ Model saved successfully!")