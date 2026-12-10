"""
Estratégias testadas.

Atribuição (quais grupos cada socorrista pega, e em que ordem):
    t3t4  - DBSCAN em (x, y, tri) da T3 + fila por cor e distância com repasse de crianças da T4
    km5   - K-Means com 5 grupos, um por socorrista; crianças dos grupos do 3, 4 e 5 vão para o 1 ou o 2
    idade - K-Means com 2 grupos nas crianças (1 e 2) e 3 nos adultos (3, 4 e 5)
    fila  - K-Means com 6 grupos divididos em lotes de crianças e de adultos; quem fica livre
            primeiro pega o lote mais grave que pode atender
    yago  - DBSCAN em (x, y, tri) com MinMax; clusters com mais crianças vão inteiros para o 1 e o 2,
            os outros para o 3, 4 e 5 só com adultos, e as crianças retiradas formam grupos de ~60

Sequenciamento (o socorrista segue de um grupo para o outro e só volta para a base no fim):
    dist     - só distância
    cor      - cor rígida (VM, AM, VD, PR) e menor distância dentro de cada cor
    lat_tri  - D + 2·L, L = chegada média ponderada pela cor (4, 2, 1, 0,25)
    lat_sobr - D + L, L = chegada média ponderada por (1 − sobr)
    t4       - custo da T4: D/D_ref + λ·P/P_ref com peso "norm" do sobr
    lat_yago - D + L, L = chegada média ponderada pela cor (VM 4, AM 3, VD 2, PR 1)
    ag_t4    - AG da T4 sem mudanças (distância euclidiana)

Menos o ag_t4, todos usam a mesma têmpera simulada sobre o custo real, para comparar só os critérios.
"""
import itertools
import math
import os
import random
import sys

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from comum import AGENTES, SALVAM_CRIANCA

# Código da T4 (atribuição e AG), copiado sem alteração
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "t4"))
import atribuicao as t4_atrib
import ag as t4_ag

RANK_COR = {2: 0, 1: 1, 0: 2, 3: 3}          # VM, AM, VD, PR
PESO_COR = {2: 4.0, 1: 2.0, 0: 1.0, 3: 0.25}
RANK_YAGO = {2: 0, 1: 1, 3: 2, 0: 3}          # VM, AM, PR, VD
PESO_YAGO = {2: 4.0, 1: 3.0, 0: 2.0, 3: 1.0}
SEMENTE_KMEANS = 0                            # trocada no teste de robustez


# ---------------- ATRIBUIÇÃO: {agente: [grupo, ...]}, grupo = lista de ids ----------------

def _vit_t4(vit):
    """Formato de vítimas usado pelo código da T4."""
    return {int(i): {"x": int(r.x), "y": int(r.y), "idade": int(r.idade),
                     "tri": int(r.tri), "sobr": float(r.sobr)} for i, r in vit.iterrows()}


def atrib_t3t4(vit, M):
    """DBSCAN da T3 (eps 0,46, min_samples 6) e atribuição da T4."""
    X = StandardScaler().fit_transform(vit[["x", "y", "tri"]])
    labels = DBSCAN(eps=0.46, min_samples=6).fit_predict(X)
    ids = list(vit.index)
    clusters = {n: [ids[k] for k in range(len(ids)) if labels[k] == c]
                for n, c in enumerate(sorted(set(labels) - {-1}), start=1)}
    ruido = [ids[k] for k in range(len(ids)) if labels[k] == -1]

    # Cor sem nenhum cluster (acontece na restrita): o ruído dela vira um cluster próprio
    cores = {vit.at[c[0], "tri"] for c in clusters.values()}
    for t in sorted({vit.at[i, "tri"] for i in ruido} - cores):
        clusters[max(clusters, default=0) + 1] = [i for i in ruido if vit.at[i, "tri"] == t]
    ruido = [i for i in ruido if vit.at[i, "tri"] in cores]

    v4 = _vit_t4(vit)
    clusters = t4_atrib.juntar_ruido(v4, clusters, ruido)
    seqs, _media, _div = t4_atrib.atribuir(v4, clusters)
    grupos = {a: [] for a in AGENTES}
    for s in seqs:
        grupos[s["agente"]].append(list(s["ids"]))
    return grupos


def _kmeans(vit, ids, k):
    """K-Means em (x, y) padronizados; devolve lista de grupos (listas de ids)."""
    ids = list(ids)
    k = min(k, len(ids))
    if k <= 1:
        return [ids] if ids else []
    X = StandardScaler().fit_transform(vit.loc[ids, ["x", "y"]])
    lab = KMeans(n_clusters=k, n_init=10, random_state=SEMENTE_KMEANS).fit_predict(X)
    return [[ids[j] for j in range(len(ids)) if lab[j] == c] for c in range(k)]


def _centro(vit, ids):
    return vit.loc[ids, ["x", "y"]].mean().values


def atrib_km5(vit, M):
    """K=5, um grupo por socorrista; crianças dos grupos do 3, 4 e 5 vão para o 1 ou o 2 (o mais perto)."""
    grupos_km = _kmeans(vit, vit.index, 5)
    grupos_km.sort(key=lambda g: -vit.loc[g, "crianca"].sum())   # mais crianças primeiro
    grupos = {a: [] for a in AGENTES}
    for a, g in zip(AGENTES, grupos_km):
        grupos[a].append(g if a in SALVAM_CRIANCA else [i for i in g if not vit.at[i, "crianca"]])
    centros = {a: _centro(vit, grupos[a][0]) for a in SALVAM_CRIANCA}
    extra = {a: [] for a in SALVAM_CRIANCA}
    for a, g in zip(AGENTES, grupos_km):
        if a in SALVAM_CRIANCA:
            continue
        for i in g:
            if vit.at[i, "crianca"]:
                p = vit.loc[i, ["x", "y"]].values
                dono = min(SALVAM_CRIANCA, key=lambda b: np.hypot(*(p - centros[b])))
                extra[dono].append(i)
    for a in SALVAM_CRIANCA:
        if extra[a]:
            grupos[a].append(extra[a])
    return grupos


def atrib_idade(vit, M):
    """Separa por idade antes do K-Means: crianças em 2 grupos (1 e 2), adultos em 3 (3, 4 e 5)."""
    cri = [i for i in vit.index if vit.at[i, "crianca"]]
    adu = [i for i in vit.index if not vit.at[i, "crianca"]]
    grupos = {a: [] for a in AGENTES}
    for a, g in zip(SALVAM_CRIANCA, _kmeans(vit, cri, 2)):
        grupos[a].append(g)
    for a, g in zip([3, 4, 5], _kmeans(vit, adu, 3)):
        grupos[a].append(g)
    return grupos


def _custo_vizinho(M, inicio, ids):
    """Rota do vizinho mais próximo (custo real) saindo de inicio; devolve (rota, custo)."""
    resto, atual, rota, custo = set(ids), inicio, [], 0.0
    while resto:
        prox = min(resto, key=lambda i: (M[atual][i], i))
        custo += M[atual][prox]
        rota.append(prox)
        resto.remove(prox)
        atual = prox
    return rota, custo


def atrib_fila(vit, M):
    """K=6, lotes por idade; quem fica livre primeiro pega o lote elegível mais prioritário."""
    lotes = []
    for g in _kmeans(vit, vit.index, 6):
        for cri in (True, False):
            lote = [i for i in g if bool(vit.at[i, "crianca"]) == cri]
            if lote:
                lotes.append({"ids": lote, "crianca": cri})

    def prioridade(lote):
        # Vítima mais grave, depois a mais perto da base, depois o menor id
        return (min(RANK_COR[vit.at[i, "tri"]] for i in lote["ids"]),
                min(M["base"][i] for i in lote["ids"]), min(lote["ids"]))

    livre = {a: 0.0 for a in AGENTES}
    onde = {a: "base" for a in AGENTES}
    grupos = {a: [] for a in AGENTES}
    ativos = set(AGENTES)
    while lotes and ativos:
        a = min(ativos, key=lambda b: (livre[b], b))
        eleg = [l for l in lotes if a in SALVAM_CRIANCA or not l["crianca"]]
        if a in SALVAM_CRIANCA and any(l["crianca"] for l in eleg):
            eleg = [l for l in eleg if l["crianca"]]   # 1 e 2 priorizam crianças
        if not eleg:
            ativos.discard(a)
            continue
        lote = min(eleg, key=prioridade)
        lotes.remove(lote)
        rota, custo = _custo_vizinho(M, onde[a], lote["ids"])
        grupos[a].append(rota)
        livre[a] += custo
        onde[a] = rota[-1]
    return grupos


def atrib_yago(vit, M):
    """DBSCAN com MinMax e fila por cor; 1 e 2 ficam com ~40% das vítimas, incluindo as crianças repassadas."""
    X = MinMaxScaler().fit_transform(vit[["x", "y", "tri"]])
    labels = DBSCAN(eps=0.08, min_samples=3).fit_predict(X)
    ids = list(vit.index)
    clusters = [[ids[k] for k in range(len(ids)) if labels[k] == c] for c in sorted(set(labels) - {-1})]
    ruido = [ids[k] for k in range(len(ids)) if labels[k] == -1]

    # Fila por cor e distância do centro à base; o ruído entra no fim
    def chave(g):
        cor = vit.loc[g, "tri"].mode().iloc[0]
        return (RANK_YAGO[cor], np.hypot(*_centro(vit, g)))
    fila = sorted(clusters, key=chave) + ([ruido] if ruido else [])

    # Etapa 1: clusters com maior proporção de crianças vão inteiros para o 1 e o 2
    meta = 0.4 * len(vit)
    por_cri = sorted(range(len(fila)), key=lambda k: -vit.loc[fila[k], "crianca"].mean())
    escolhidos = set()
    for k in por_cri:
        resto_cri = sum(vit.loc[fila[j], "crianca"].sum() for j in range(len(fila))
                        if j not in escolhidos | {k})
        if sum(len(fila[j]) for j in escolhidos | {k}) + resto_cri > meta:
            break
        escolhidos.add(k)

    grupos = {a: [] for a in AGENTES}
    carga = {a: 0.0 for a in AGENTES}
    onde = {a: "base" for a in AGENTES}

    def dar(agentes, g):
        a = min(agentes, key=lambda b: (carga[b], b))   # o menos carregado
        rota, custo = _custo_vizinho(M, onde[a], g)
        grupos[a].append(rota)
        carga[a] += custo
        onde[a] = rota[-1]

    for k, g in enumerate(fila):
        if k in escolhidos:
            dar(SALVAM_CRIANCA, g)
    # Etapa 2: os outros clusters vão para o 3, 4 e 5 sem as crianças
    criancas = []
    for k, g in enumerate(fila):
        if k not in escolhidos:
            adultos = [i for i in g if not vit.at[i, "crianca"]]
            criancas += [i for i in g if vit.at[i, "crianca"]]
            if adultos:
                dar([3, 4, 5], adultos)
    # Etapa 3: crianças retiradas em grupos de ~60 para o 1 e o 2
    if criancas:
        for g in _kmeans(vit, criancas, math.ceil(len(criancas) / 60)):
            dar(SALVAM_CRIANCA, g)
    return grupos


ATRIBUICOES = {"t3t4": atrib_t3t4, "km5": atrib_km5, "idade": atrib_idade, "fila": atrib_fila,
               "yago": atrib_yago}


# ---------------- SEQUENCIAMENTO: {agente: [ids na ordem de socorro]} ----------------

def _percorrer(M, inicio, ordem, volta):
    """Custo total e momento de chegada em cada vítima (custo real)."""
    acum, atual, chegada = 0.0, inicio, []
    for i in ordem:
        acum += M[atual][i]
        chegada.append(acum)
        atual = i
    return acum + (M[atual]["base"] if volta else 0.0), chegada


def _objetivo(nome, vit, ids, M, inicio, volta):
    """Monta a função de custo f(ordem) de cada critério."""
    if nome == "dist":
        return lambda o: _percorrer(M, inicio, o, volta)[0]

    if nome == "lat_tri":
        w = {i: PESO_COR[vit.at[i, "tri"]] for i in ids}
        def f(o):
            D, c = _percorrer(M, inicio, o, volta)
            return D + 2.0 * sum(w[i] * t for i, t in zip(o, c)) / sum(w.values())
        return f

    if nome == "lat_yago":
        w = {i: PESO_YAGO[vit.at[i, "tri"]] for i in ids}
        def f(o):
            D, c = _percorrer(M, inicio, o, volta)
            return D + sum(w[i] * t for i, t in zip(o, c)) / sum(w.values())
        return f

    if nome == "lat_sobr":
        w = {i: 1.0 - vit.at[i, "sobr"] for i in ids}
        tot = sum(w.values()) or 1.0
        def f(o):
            D, c = _percorrer(M, inicio, o, volta)
            return D + sum(w[i] * t for i, t in zip(o, c)) / tot
        return f

    if nome == "t4":
        sobr = {i: vit.at[i, "sobr"] for i in ids}
        mx, mn = max(sobr.values()), min(sobr.values())
        w = {i: (mx - s) / (mx - mn) if mx > mn else 0.0 for i, s in sobr.items()}
        todos_pretos = all(vit.at[i, "tri"] == 3 for i in ids)
        lam = 0.0 if todos_pretos or mx - mn < t4_ag.LIMITE_SOBR else t4_ag.LAMBDA
        ref, _ = _custo_vizinho(M, inicio, ids)
        D_ref, c_ref = _percorrer(M, inicio, ref, volta)
        P_ref = sum(w[i] * t for i, t in zip(ref, c_ref)) or 1.0
        def f(o):
            D, c = _percorrer(M, inicio, o, volta)
            return D / D_ref + lam * sum(w[i] * t for i, t in zip(o, c)) / P_ref
        return f

    raise ValueError(nome)


def _tempera(ordem, f, rng, iters):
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


def sequenciar(nome, vit, grupos, M, semente=42):
    rng = random.Random(semente)
    saida = {}
    for a in AGENTES:
        ordem, inicio = [], "base"
        gs = [g for g in grupos[a] if g]
        for k, g in enumerate(gs):
            volta = k == len(gs) - 1
            if nome == "cor":
                # Blocos por cor (VM, AM, VD, PR), menor distância dentro de cada um
                blocos = [[i for i in g if vit.at[i, "tri"] == t] for t in (2, 1, 0, 3)]
                blocos = [b for b in blocos if b]
                for kb, b in enumerate(blocos):
                    vb = volta and kb == len(blocos) - 1
                    nn, _ = _custo_vizinho(M, inicio, b)
                    f = _objetivo("dist", vit, b, M, inicio, vb)
                    b_ord = _tempera(nn, f, rng, min(30000, 400 * len(b)))
                    ordem += b_ord
                    inicio = b_ord[-1]
                continue
            nn, _ = _custo_vizinho(M, inicio, g)
            f = _objetivo(nome, vit, g, M, inicio, volta)
            g_ord = _tempera(nn, f, rng, min(30000, 400 * len(g)))
            ordem += g_ord
            inicio = g_ord[-1]
        saida[a] = ordem
    return saida


def sequenciar_ag_t4(vit, grupos):
    """AG da T4 como foi entregue (distância euclidiana, semente 42)."""
    v4 = _vit_t4(vit)
    seqs, num = [], 1
    for a in AGENTES:
        for g in grupos[a]:
            if g:
                seqs.append({"seq": num, "agente": a, "ids": list(g)})
                num += 1
    res = t4_ag.sequenciar(v4, seqs, t4_ag.LAMBDA)
    return {a: [i for r in res if r["agente"] == a for i in r["ids"]] for a in AGENTES}


SEQUENCIAMENTOS = ["dist", "cor", "lat_tri", "lat_sobr", "t4", "lat_yago"]
