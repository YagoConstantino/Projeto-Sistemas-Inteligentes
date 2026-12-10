"""Funções comuns dos testes: carga da exploração, custos reais e socorro simulado com o soc.py."""
import contextlib
import heapq
import io
import os
import pickle
import sys

import joblib
import pandas as pd

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(EXP_DIR, ".."))
SMA_DIR = os.path.join(ROOT_DIR, "sma", "2026_1")
sys.path.insert(0, SMA_DIR)

from vs.constants import VS
from vs.abstract_agent import AbstAgent
from map import Map
from soc import Rescuer

VITAIS = ["idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim"]
MODELO_TRI = os.path.join(ROOT_DIR, "Classificacao", "modelos_classificacao", "melhor_rn.joblib")
MODELO_SOBR = os.path.join(ROOT_DIR, "Regressao", "modelos_regressao", "melhor_rn.joblib")
GABARITO = os.path.join(ROOT_DIR, "datasets", "vict", "410v", "data.csv")
BASE = (0, 0)
AGENTES = [1, 2, 3, 4, 5]
SALVAM_CRIANCA = [1, 2]
IDADE_CRIANCA = 12


def carregar(config):
    """Lê a exploração salva por explorar.py e devolve (map_data, vítimas com tri/sobr previstos)."""
    with open(os.path.join(EXP_DIR, "saida", config, "exploracao.pkl"), "rb") as f:
        exp = pickle.load(f)

    linhas = []
    for vid, (coord, sinais) in exp["victims"].items():
        row = {"id": vid, "x": coord[0], "y": coord[1]}
        row.update(zip(VITAIS, sinais[1:1 + len(VITAIS)]))   # sinais[0] é o id
        linhas.append(row)
    vit = pd.DataFrame(linhas).sort_values("id").reset_index(drop=True)

    # Os modelos são Pipelines (StandardScaler + MLP), então não precisam do scaler externo
    vit["tri"] = joblib.load(MODELO_TRI).predict(vit[VITAIS]).astype(int)
    vit["sobr"] = joblib.load(MODELO_SOBR).predict(vit[VITAIS]).clip(0, 1).round(3)
    vit["crianca"] = vit["idade"] <= IDADE_CRIANCA
    return exp["map_data"], vit.set_index("id"), exp["tlim_soc"]


def ler_cfg_soc():
    """Custos do socorrista lidos do cfg da equipe (soc_1.txt)."""
    cfg = {}
    with open(os.path.join(SMA_DIR, "cfg", "soc_1.txt"), encoding="utf-8") as f:
        for linha in f:
            partes = linha.split()
            if len(partes) == 2:
                cfg[partes[0]] = partes[1]
    return {k: float(cfg[k]) for k in ("COST_LINE", "COST_DIAG", "COST_FIRST_AID")}


def novo_socorrista(map_data, tlim, nome="SOC"):
    """Cria um Rescuer do soc.py sem o simulador, só para usar o planejamento (A* e plan_rescue)."""
    r = Rescuer.__new__(Rescuer)
    r.NAME = nome
    r.TLIM = tlim
    for k, v in ler_cfg_soc().items():
        setattr(r, k, v)
    r.map = Map()
    r.map.map_data = map_data
    r.get_rtime = lambda: tlim
    r.dmin = min((d for d, _, _ in map_data.values() if 0 < d < VS.OBST_WALL), default=1.0)
    return r


def matriz_custos(map_data, vit):
    """Custo mínimo (Dijkstra com os vizinhos do soc.py) entre a base ('base') e as vítimas."""
    r = novo_socorrista(map_data, 0)
    pos = {i: (int(vit.at[i, "x"]), int(vit.at[i, "y"])) for i in vit.index}
    pos["base"] = BASE
    alvo = {p: i for i, p in pos.items()}
    custos = {}
    for origem, p0 in pos.items():
        dist = {p0: 0.0}
        heap = [(0.0, p0)]
        while heap:
            d, c = heapq.heappop(heap)
            if d > dist[c]:
                continue
            for nb, _dx, _dy, custo in r._neighbors(c):
                if d + custo < dist.get(nb, float("inf")):
                    dist[nb] = d + custo
                    heapq.heappush(heap, (d + custo, nb))
        custos[origem] = {i: dist.get(p, float("inf")) for p, i in alvo.items()}
    return custos


def simular_socorro(map_data, tlim, sequencia, nome="SOC"):
    """Planeja com o plan_rescue do soc.py e percorre o plano: devolve (ids salvos, tempo gasto)."""
    r = novo_socorrista(map_data, tlim, nome)
    with contextlib.redirect_stdout(io.StringIO()):
        r.plan_rescue(sequencia)
    x, y = BASE
    salvos = []
    for dx, dy, tem_vitima in r.plan:
        x, y = x + dx, y + dy
        if tem_vitima:
            salvos.append(map_data[(x, y)][1])
    assert (x, y) == BASE or not r.plan, "o plano não termina na base"
    assert r.plan_rtime >= 0, "o plano passa do tempo"
    return salvos, tlim - r.plan_rtime


def ler_gabarito():
    return pd.read_csv(GABARITO)


def medir(gab, vit, salvos_por_agente, custo_por_agente):
    """Métricas do enunciado e do simulador, com o tri/sobr reais do gabarito (como o VictimSim faz)."""
    tri_tot = gab["tri"].value_counts().reindex(range(4), fill_value=0)

    def contar(ids):
        return gab.loc[list(ids), "tri"].value_counts().reindex(range(4), fill_value=0)

    salvos = [i for ids in salvos_por_agente.values() for i in ids]
    ve, vs = contar(vit.index), contar(salvos)
    peso = [3, 3, 3, 1]
    vg = sum(p * vs[t] for t, p in enumerate(peso)) / sum(p * tri_tot[t] for t, p in enumerate(peso))
    proibidas = sum(bool(vit.at[i, "crianca"]) for ag, ids in salvos_por_agente.items()
                    if ag not in SALVAM_CRIANCA for i in ids)
    return {
        "Ve": len(vit), "Vs": len(salvos), "Vs/Ve": len(salvos) / len(vit),
        "VD": vs[0], "AM": vs[1], "VM": vs[2], "PR": vs[3],
        "Vg": vg, "sobr_salvo": gab.loc[salvos, "sobr"].sum() / gab["sobr"].sum(),
        "custo_total": sum(custo_por_agente.values()), "custo_max": max(custo_por_agente.values()),
        "repetidas": len(salvos) - len(set(salvos)), "criancas_3a5": proibidas,
        "VeD": ve[0], "VeA": ve[1], "VeM": ve[2], "VeP": ve[3],
    }
