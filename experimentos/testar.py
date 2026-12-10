"""
Roda todas as combinações de atribuição x sequenciamento e grava saida/<config>/resultados.csv,
ordenado por Vg, Vs e menor custo total.
Uso: python experimentos/testar.py [relaxada|restrita ...]
"""
import os
import sys
import time

import pandas as pd

import comum as c
import estrategias as e

configs = sys.argv[1:] or ["restrita", "relaxada"]
gab = c.ler_gabarito()

for config in configs:
    map_data, vit, tlim = c.carregar(config)
    M = c.matriz_custos(map_data, vit)
    print(f"\n===== {config}: {len(vit)} vítimas encontradas, socorro TLIM {tlim} =====")

    combinacoes = [(a, s) for a in e.ATRIBUICOES for s in e.SEQUENCIAMENTOS] + [("t3t4", "ag_t4")]
    linhas = []
    for nome_a, nome_s in combinacoes:
        t0 = time.time()
        grupos = e.ATRIBUICOES[nome_a](vit, M)
        if nome_s == "ag_t4":
            ordem = e.sequenciar_ag_t4(vit, grupos)
        else:
            ordem = e.sequenciar(nome_s, vit, grupos, M)

        # Cada vítima encontrada tem que ser atribuída uma vez só
        todas = [i for a in c.AGENTES for i in ordem[a]]
        assert sorted(todas) == sorted(vit.index), f"{nome_a}: vítima faltando ou repetida"

        salvos, custo = {}, {}
        for a in c.AGENTES:
            salvos[a], custo[a] = c.simular_socorro(map_data, tlim, ordem[a], f"SOC_{a}")
        r = c.medir(gab, vit, salvos, custo)
        r.update({"atribuicao": nome_a, "sequenciamento": nome_s,
                  "Vs_por_agente": "/".join(str(len(salvos[a])) for a in c.AGENTES),
                  "atribuidas_por_agente": "/".join(str(len(ordem[a])) for a in c.AGENTES),
                  "segundos": round(time.time() - t0, 1)})
        linhas.append(r)
        print(f"{nome_a:>6} + {nome_s:<8} Vs {r['Vs']:3d}  Vg {r['Vg']:.3f}  "
              f"VM {r['VM']:3d} AM {r['AM']:3d} VD {r['VD']:3d} PR {r['PR']:3d}  "
              f"custo {r['custo_total']:7.1f}  ({r['segundos']}s)")

    df = pd.DataFrame(linhas)
    cols = ["atribuicao", "sequenciamento", "Ve", "Vs", "Vs/Ve", "Vg", "VD", "AM", "VM", "PR",
            "sobr_salvo", "custo_total", "custo_max", "Vs_por_agente", "atribuidas_por_agente",
            "repetidas", "criancas_3a5", "VeD", "VeA", "VeM", "VeP", "segundos"]
    df = df[cols].sort_values(["Vg", "Vs", "custo_total"], ascending=[False, False, True])
    df.to_csv(os.path.join(c.EXP_DIR, "saida", config, "resultados.csv"), index=False)
