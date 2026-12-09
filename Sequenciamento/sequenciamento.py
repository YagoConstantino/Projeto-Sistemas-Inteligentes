"""
Atribuição dos clusters aos socorristas e ordem de socorro de cada um.
Ordem: têmpera simulada com o custo da T4 (distância + λ · atraso ponderado pelo sobr) sobre o custo real do mapa.
"""
import csv
import glob
import heapq
import itertools
import math
import os
import random
import re

import numpy as np
import pandas as pd

# ---------------- PARÂMETROS ----------------
ARQ_MAPA = os.path.join("..", "Cluster", "out", "map_com_tri_sobr.csv")
PASTA_CLUSTERS = os.path.join("..", "Cluster", "clusters")
CFG_SOC = os.path.join("..", "sma", "2026_1", "cfg", "soc_1.txt")
PASTA_SAIDA = "clusters_ordenados"
ARQ_CSV = "resultados_sequencias.csv"

AGENTES = [1, 2, 3, 4, 5]
SALVAM_CRIANCA = [1, 2]       # 3, 4 e 5 só socorrem maiores de 12 anos
IDADE_CRIANCA = 12
PRETO = 3
WALL = 100
LAMBDA = 1.0
LIMITE_SOBR = 0.044           # rmse do regressor da T2: abaixo disso a diferença de sobr é ruído
SEMENTE = 42


# ---------------- LEITURA ----------------
def ler_mapa():
    """Mapa (x, y) -> dificuldade e vítimas indexadas pelo id."""
    df = pd.read_csv(ARQ_MAPA)
    mapa = {(int(r.x_rel), int(r.y_rel)): float(r.obst) for r in df.itertuples()}
    vit = df[df["id"] != -1].sort_values("id").set_index("id")
    vit["crianca"] = vit["idade"] <= IDADE_CRIANCA
    return mapa, vit


def ler_clusters():
    """Lista de clusters (listas de ids) na ordem cluster_1, cluster_2, ..."""
    arqs = glob.glob(os.path.join(PASTA_CLUSTERS, "cluster_*.txt"))
    arqs.sort(key=lambda a: int(re.findall(r"\d+", os.path.basename(a))[0]))
    clusters = []
    for arq in arqs:
        with open(arq, encoding="utf-8") as f:
            clusters.append([int(t) for t in f.read().split()])
    return clusters


def ler_custos():
    """COST_LINE e COST_DIAG do cfg do socorrista."""
    cfg = {}
    with open(CFG_SOC, encoding="utf-8") as f:
        for linha in f:
            partes = linha.split()
            if len(partes) == 2:
                cfg[partes[0]] = partes[1]
    return float(cfg["COST_LINE"]), float(cfg["COST_DIAG"])


# ---------------- CUSTO REAL ENTRE VÍTIMAS ----------------
def matriz_custos(mapa, vit):
    """Dijkstra da base e de cada vítima (mesmos movimentos e custos do A* do soc.py)."""
    c_linha, c_diag = ler_custos()
    pos = {i: (int(vit.at[i, "x_rel"]), int(vit.at[i, "y_rel"])) for i in vit.index}
    pos["base"] = (0, 0)
    alvo = {p: i for i, p in pos.items()}
    passos = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]

    M = {}
    for origem, p0 in pos.items():
        dist = {p0: 0.0}
        heap = [(0.0, p0)]
        while heap:
            d, (x, y) = heapq.heappop(heap)
            if d > dist[(x, y)]:
                continue
            for dx, dy in passos:
                nb = (x + dx, y + dy)
                if mapa.get(nb, WALL) >= WALL:
                    continue
                nd = d + (c_linha if dx == 0 or dy == 0 else c_diag) * mapa[nb]
                if nd < dist.get(nb, math.inf):
                    dist[nb] = nd
                    heapq.heappush(heap, (nd, nb))
        M[origem] = {i: dist.get(p, math.inf) for p, i in alvo.items()}
    return M


def vizinho_mais_proximo(M, inicio, ids):
    """Rota do vizinho mais próximo saindo de inicio; devolve (rota, custo)."""
    resto, atual, rota, custo = set(ids), inicio, [], 0.0
    while resto:
        prox = min(resto, key=lambda i: (M[atual][i], i))
        custo += M[atual][prox]
        rota.append(prox)
        resto.remove(prox)
        atual = prox
    return rota, custo


def percorrer(M, inicio, ordem, volta):
    """Custo total e momento de chegada em cada vítima."""
    acum, atual, chegada = 0.0, inicio, []
    for i in ordem:
        acum += M[atual][i]
        chegada.append(acum)
        atual = i
    return acum + (M[atual]["base"] if volta else 0.0), chegada


# ---------------- ATRIBUIÇÃO ----------------
def atribuir(vit, clusters):
    """Os 2 clusters com mais crianças vão para o 1 e o 2; as crianças dos outros vão para o mais perto deles."""
    clusters = sorted(clusters, key=lambda g: -vit.loc[g, "crianca"].sum())
    grupos = {a: [] for a in AGENTES}
    for a, g in zip(AGENTES, clusters):
        grupos[a].append(g if a in SALVAM_CRIANCA else [i for i in g if not vit.at[i, "crianca"]])

    centros = {a: vit.loc[grupos[a][0], ["x_rel", "y_rel"]].mean().values for a in SALVAM_CRIANCA}
    extra = {a: [] for a in SALVAM_CRIANCA}
    for a, g in zip(AGENTES, clusters):
        if a in SALVAM_CRIANCA:
            continue
        for i in g:
            if vit.at[i, "crianca"]:
                p = vit.loc[i, ["x_rel", "y_rel"]].values
                dono = min(SALVAM_CRIANCA, key=lambda b: np.hypot(*(p - centros[b])))
                extra[dono].append(i)
    for a in SALVAM_CRIANCA:
        if extra[a]:
            grupos[a].append(extra[a])
    return grupos


# ---------------- SEQUENCIAMENTO ----------------
def custo_t4(vit, ids, M, inicio, volta):
    """f(ordem) = D/D_ref + λ·P/P_ref, P = chegada ponderada por (sobr_max − sobr)/(sobr_max − sobr_min)."""
    sobr = {i: vit.at[i, "sobr"] for i in ids}
    mx, mn = max(sobr.values()), min(sobr.values())
    w = {i: (mx - s) / (mx - mn) if mx > mn else 0.0 for i, s in sobr.items()}
    todos_pretos = all(vit.at[i, "tri"] == PRETO for i in ids)
    lam = 0.0 if todos_pretos or mx - mn < LIMITE_SOBR else LAMBDA

    # Rota do vizinho mais próximo como referência, para os dois termos ficarem na mesma escala
    ref, _ = vizinho_mais_proximo(M, inicio, ids)
    D_ref, c_ref = percorrer(M, inicio, ref, volta)
    P_ref = sum(w[i] * t for i, t in zip(ref, c_ref)) or 1.0

    def f(o):
        D, c = percorrer(M, inicio, o, volta)
        return D / D_ref + lam * sum(w[i] * t for i, t in zip(o, c)) / P_ref
    return f


def tempera(ordem, f, rng, iters):
    """Têmpera simulada com 2-opt (inversão de trecho) e realocação de uma vítima."""
    n = len(ordem)
    if n <= 6:
        return list(min(itertools.permutations(ordem), key=f))
    atual, fa = list(ordem), f(ordem)
    melhor, fm = list(atual), fa
    T0 = 0.02 * fa if fa > 0 else 1.0
    Tf = T0 * 1e-3
    for k in range(iters):
        T = T0 * (Tf / T0) ** (k / iters)
        i, j = sorted(rng.sample(range(n), 2))
        if rng.random() < 0.5:
            nova = atual[:i] + atual[i:j + 1][::-1] + atual[j + 1:]
        else:
            nova = list(atual)
            nova.insert(j, nova.pop(i))
        fn = f(nova)
        if fn <= fa or rng.random() < math.exp(-(fn - fa) / T):
            atual, fa = nova, fn
            if fa < fm:
                melhor, fm = list(atual), fa
    return melhor


def sequenciar(vit, grupos, M):
    """Ordena cada grupo; o socorrista vai de um grupo para o outro e só volta à base no fim."""
    rng = random.Random(SEMENTE)
    saida = {a: [] for a in AGENTES}
    for a in AGENTES:
        inicio = "base"
        gs = [g for g in grupos[a] if g]
        for k, g in enumerate(gs):
            volta = k == len(gs) - 1
            nn, _ = vizinho_mais_proximo(M, inicio, g)
            f = custo_t4(vit, g, M, inicio, volta)
            ordem = tempera(nn, f, rng, min(30000, 400 * len(g)))
            saida[a].append(ordem)
            inicio = ordem[-1]
    return saida


# ---------------- SAÍDA ----------------
def gravar(vit, saida, M):
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    for arq in glob.glob(os.path.join(PASTA_SAIDA, "*.txt")):
        os.remove(arq)

    linhas, num = [], 1
    for a in AGENTES:
        inicio = "base"
        for k, ordem in enumerate(saida[a], start=1):
            nome = f"seq_{num}"
            with open(os.path.join(PASTA_SAIDA, f"{nome}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(str(i) for i in ordem) + "\n")
            cores = vit.loc[ordem, "tri"].value_counts()
            custo, _ = percorrer(M, inicio, ordem, k == len(saida[a]))
            linhas.append({"agente": a, "ordem": k, "arquivo": nome, "vitimas": len(ordem),
                           "VD": cores.get(0, 0), "AM": cores.get(1, 0), "VM": cores.get(2, 0),
                           "PR": cores.get(3, 0), "custo": round(custo, 1)})
            inicio = ordem[-1]
            num += 1

    with open(ARQ_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["agente", "ordem", "arquivo", "vitimas",
                                          "VD", "AM", "VM", "PR", "custo"])
        w.writeheader()
        w.writerows(linhas)
    for l in linhas:
        print(f"SOC_{l['agente']} {l['arquivo']}: {l['vitimas']} vítimas "
              f"(VM {l['VM']}, AM {l['AM']}, VD {l['VD']}, PR {l['PR']}), custo {l['custo']}")


def main():
    mapa, vit = ler_mapa()
    clusters = ler_clusters()
    M = matriz_custos(mapa, vit)
    grupos = atribuir(vit, clusters)
    gravar(vit, sequenciar(vit, grupos, M), M)


if __name__ == "__main__":
    main()
