"""Repete os testes da config restrita com 10 sementes do K-Means e 5 da têmpera (saida/restrita/robustez.csv)."""
import os

import pandas as pd

import comum as c
import estrategias as e

config = "restrita"
gab = c.ler_gabarito()
map_data, vit, tlim = c.carregar(config)
M = c.matriz_custos(map_data, vit)

linhas = []
for sk in range(10):
    e.SEMENTE_KMEANS = sk
    for nome_a in e.ATRIBUICOES:
        if nome_a == "t3t4" and sk > 0:
            continue   # o DBSCAN não depende da semente
        grupos = e.ATRIBUICOES[nome_a](vit, M)
        for nome_s in e.SEQUENCIAMENTOS:
            for ss in range(5):
                ordem = e.sequenciar(nome_s, vit, grupos, M, semente=ss)
                salvos, custo = {}, {}
                for a in c.AGENTES:
                    salvos[a], custo[a] = c.simular_socorro(map_data, tlim, ordem[a])
                r = c.medir(gab, vit, salvos, custo)
                r.update({"atribuicao": nome_a, "sequenciamento": nome_s,
                          "semente_kmeans": sk, "semente_ts": ss})
                linhas.append(r)

df = pd.DataFrame(linhas)
df.to_csv(os.path.join(c.EXP_DIR, "saida", config, "robustez.csv"), index=False)
res = (df.groupby(["atribuicao", "sequenciamento"])
         .agg(Vg_media=("Vg", "mean"), Vg_min=("Vg", "min"), Vs_media=("Vs", "mean"),
              Vs_min=("Vs", "min"), Vs_max=("Vs", "max"), VM_media=("VM", "mean"),
              AM_media=("AM", "mean"), custo_medio=("custo_total", "mean"), n=("Vs", "size"))
         .sort_values(["Vg_media", "Vs_media", "custo_medio"], ascending=[False, False, True]))
print(res.round(3).to_string())
