# leitura dos dados e funcoes de distancia usadas por todos os scripts
import csv
import math
import os

import pandas as pd

PASTA_T03 = "entrada/clusters_t03"
ARQ_MAPA = "data/map_preenchido.csv"
ARQ_SEQS = "saida/sequencias.csv"
BASE = (0, 0)  # base em coordenadas relativas

COR = {0: "verde", 1: "amarelo", 2: "vermelho", 3: "preto"}
ORDEM_COR = [2, 1, 0, 3]  # vermelho, amarelo, verde, preto
IDADE_CRIANCA = 12


def ler_vitimas():
    # id da vitima e os dados dela
    df = pd.read_csv(ARQ_MAPA)
    df = df[df["id"] >= 0]
    vit = {}
    for _, r in df.iterrows():
        vit[int(r["id"])] = {
            "x": int(r["x_rel"]), "y": int(r["y_rel"]),
            "idade": int(r["idade"]), "tri": int(r["tri"]),
            "sobr": float(r["sobr"]),
        }
    return vit


def ler_ids(arq):
    with open(arq) as f:
        return [int(l) for l in f if l.strip()]


def ler_clusters_t03():
    clusters = {}
    for nome in os.listdir(PASTA_T03):
        if nome.startswith("cluster_"):
            num = int(nome[len("cluster_"):-4])
            clusters[num] = ler_ids(os.path.join(PASTA_T03, nome))
    ruido = ler_ids(os.path.join(PASTA_T03, "ruido.txt"))
    return clusters, ruido


def ler_sequencias(arq=ARQ_SEQS):
    # sequencias na ordem do arquivo, que e a ordem da fila de cada agente
    seqs, idx = [], {}
    with open(arq) as f:
        for r in csv.DictReader(f):
            s = int(r["seq"])
            if s not in idx:
                idx[s] = len(seqs)
                seqs.append({"seq": s, "agente": int(r["agente"]), "ids": []})
            seqs[idx[s]]["ids"].append(int(r["id"]))
    return seqs


def ids_do_agente(seqs, ag):
    return [i for s in seqs if s["agente"] == ag for i in s["ids"]]


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def pos(vit, i):
    return (vit[i]["x"], vit[i]["y"])


def eh_crianca(vit, i):
    return vit[i]["idade"] <= IDADE_CRIANCA


def percorrer(vit, ids, inicio=BASE, volta=True):
    # anda pelas vitimas na ordem somando as distancias
    # devolve o total e a distancia ja andada ao chegar em cada vitima
    d, atual, chegada = 0.0, inicio, {}
    for i in ids:
        d += dist(atual, pos(vit, i))
        atual = pos(vit, i)
        chegada[i] = d
    if volta:
        d += dist(atual, BASE)
    return d, chegada


def rota_vizinho_mais_proximo(vit, ids, inicio=BASE):
    resto = list(ids)
    atual = inicio
    rota = []
    while resto:
        prox = min(resto, key=lambda i: dist(atual, pos(vit, i)))
        rota.append(prox)
        resto.remove(prox)
        atual = pos(vit, prox)
    return rota


def escrever_ids(arq, ids):
    with open(arq, "w") as f:
        for i in ids:
            f.write(f"{i}\n")
