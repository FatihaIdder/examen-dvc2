import pandas as pd
from sklearn.model_selection import train_test_split

# Charger les données
data = pd.read_csv("data/raw/raw.csv")

# Supprimer la colonne 'date' si elle existe
if 'date' in data.columns:
    data = data.drop(columns=['date'])

# Séparer les features (X) et la target (y)
X = data.drop(columns=['silica_concentrate'])
y = data['silica_concentrate']

# Diviser en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Sauvegarder les fichiers
X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

print("Split terminé. Fichiers sauvegardés dans data/processed/")
