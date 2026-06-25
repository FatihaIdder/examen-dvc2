import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import pickle
import os

# Charger les données
X_train_scaled = pd.read_csv("data/processed/X_train_scaled.csv")
y_train = pd.read_csv("data/processed/y_train.csv")

# Initialiser et entraîner le modèle Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train.values.ravel())

# Sauvegarder le modèle
os.makedirs("models", exist_ok=True)
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Modèle Random Forest entraîné et sauvegardé dans models/model.pkl")
