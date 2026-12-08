"""Treina os modelos vencedores das T1/T2 (redes neurais) e salva nos caminhos que o main.py usa."""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VITAIS = ["idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim"]

# Base de treino das T1/T2, passada como argumento
treino = pd.read_csv(sys.argv[1])

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(hidden_layer_sizes=(18, 19), activation="relu", solver="adam",
                          learning_rate_init=0.001, alpha=0.001, max_iter=500, random_state=42)),
])
reg = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPRegressor(hidden_layer_sizes=(18, 18, 20, 20, 20, 20), activation="relu", solver="adam",
                         learning_rate_init=0.010, alpha=0.001, max_iter=1000, random_state=42)),
])

print("Treinando classificador...")
clf.fit(treino[VITAIS], treino["tri"])
print("Treinando regressor...")
reg.fit(treino[VITAIS], treino["sobr"])

pasta_c = os.path.join(RAIZ, "Classificacao", "modelos_classificacao")
pasta_r = os.path.join(RAIZ, "Regressao", "modelos_regressao")
os.makedirs(pasta_c, exist_ok=True)
os.makedirs(pasta_r, exist_ok=True)
joblib.dump(clf, os.path.join(pasta_c, "melhor_rn.joblib"))
joblib.dump(reg, os.path.join(pasta_r, "melhor_rn.joblib"))
joblib.dump(reg.named_steps["scaler"], os.path.join(pasta_r, "scaler.joblib"))

# Conferência no cenário 410v (o gabarito só mede, não entra no treino)
gab = pd.read_csv(os.path.join(RAIZ, "datasets", "vict", "410v", "data.csv"))
acc = (clf.predict(gab[VITAIS]) == gab["tri"]).mean()
p = np.clip(reg.predict(gab[VITAIS]), 0, 1)
print(f"410v: acurácia tri {acc:.3f} | RMSE sobr {np.sqrt(((p - gab['sobr']) ** 2).mean()):.4f}")
