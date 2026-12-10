"""Clusterização: K-Means com 5 grupos na posição (x, y) das vítimas encontradas, um grupo por socorrista."""
import glob
import os

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------- PARÂMETROS ----------------
ARQ_MAPA = "map.csv"          # gerado pelo main.py, já com tri e sobr
PASTA_SAIDA = "clusters"
K = 5                         # um grupo por socorrista
SEMENTE = 0


def ler_vitimas(arq):
    """Linhas do mapa que têm vítima, ordenadas pelo id."""
    df = pd.read_csv(arq)
    return df[df["id"] != -1].sort_values("id").reset_index(drop=True)


def main():
    vit = ler_vitimas(ARQ_MAPA)
    k = min(K, len(vit))
    X = StandardScaler().fit_transform(vit[["x_rel", "y_rel"]])
    vit["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=SEMENTE).fit_predict(X) + 1

    os.makedirs(PASTA_SAIDA, exist_ok=True)
    for arq in glob.glob(os.path.join(PASTA_SAIDA, "*.txt")):
        os.remove(arq)
    for c, g in vit.groupby("cluster"):
        with open(os.path.join(PASTA_SAIDA, f"cluster_{c}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(str(i) for i in g["id"]) + "\n")
        print(f"cluster_{c}: {len(g)} vítimas ({(g['idade'] <= 12).sum()} crianças)")


if __name__ == "__main__":
    main()
