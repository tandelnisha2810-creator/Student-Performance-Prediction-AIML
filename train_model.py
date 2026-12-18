
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# 1. LOAD DATASET
# ==========================================

data = pd.read_csv("dataset/student-mat.csv", sep=";")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)
print(data.head())

# ==========================================
# 2. SELECT INPUT FEATURES
# ==========================================

features = [
    "studytime",
    "absences",
    "failures",
    "G1",
    "G2"
]

X = data[features]

# ==========================================
# 3. SELECT TARGET COLUMN
# ==========================================

y = data["G3"]

# ==========================================
# 4. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# 5. CREATE ML MODELS
# ==========================================

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

best_model = None
best_name = ""
best_mae = float("inf")
best_r2 = 0

# ==========================================
# 6. TRAIN AND EVALUATE MODELS
# ==========================================

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\nModel:", name)
    print("MAE:", round(mae, 2))
    print("R2 Score:", round(r2, 2))

    if mae < best_mae:

        best_mae = mae
        best_r2 = r2
        best_model = model
        best_name = name

# ==========================================
# 7. SAVE BEST MODEL
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/model.pkl")

# ==========================================
# 8. SAVE MODEL METRICS
# ==========================================

metrics = {
    "model_name": best_name,
    "mae": round(best_mae, 2),
    "r2_score": round(best_r2, 2)
}

joblib.dump(metrics, "models/metrics.pkl")

# ==========================================
# 9. FINAL OUTPUT
# ==========================================

print("\n================================")
print("BEST MODEL:", best_name)
print("MAE:", round(best_mae, 2))
print("R2 Score:", round(best_r2, 2))
print("Model saved successfully!")
print("Metrics saved successfully!")
print("================================")
