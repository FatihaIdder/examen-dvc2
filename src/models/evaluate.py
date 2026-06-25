import pandas as pd
import pickle
from sklearn.metrics import mean_squared_error, r2_score
import json
import os

# Charger le modèle et les données
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

X_test_scaled = pd.read_csv("data/processed/X_test_scaled.csv")
y_test = pd.read_csv("data/processed/y_test.csv")

# Prédire sur X_test
y_pred = model.predict(X_test_scaled)

# Calculer les métriques
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Sauvegarder les métriques
os.makedirs("metrics", exist_ok=True)
metrics = {"MSE": mse, "R2": r2}
with open("metrics/scores.json", "w") as f:
    json.dump(metrics, f)

# Afficher les résultats
print(f"MSE (XGBoost) : {mse}")
print(f"R² Score (XGBoost) : {r2}")
print("Évaluation terminée.")
