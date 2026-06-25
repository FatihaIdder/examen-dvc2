import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
import pickle
import os

# Charger les données
X_train_scaled = pd.read_csv("data/processed/X_train_scaled.csv")
y_train = pd.read_csv("data/processed/y_train.csv")

# Définir le modèle et les paramètres pour GridSearchCV
model = RandomForestRegressor(random_state=42)
params = {
    'n_estimators': [50, 100],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5]
}

# Effectuer la recherche des meilleurs paramètres
grid_search = GridSearchCV(estimator=model, param_grid=params, cv=3, 
scoring='neg_mean_squared_error', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train.values.ravel())

# Sauvegarder les meilleurs paramètres
os.makedirs("models", exist_ok=True)
with open("models/best_params.pkl", "wb") as f:
    pickle.dump(grid_search.best_params_, f)

print(f"Meilleurs paramètres trouvés : {grid_search.best_params_}")
