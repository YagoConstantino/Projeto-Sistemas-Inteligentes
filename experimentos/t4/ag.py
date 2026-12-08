# ordem de socorro dentro de cada sequencia com algoritmo genetico
# grava os cluster_i.txt na ordem de socorro
import csv
import os
import random

from dados import (ler_vitimas, ler_sequencias, ids_do_agente, percorrer, dist, pos, BASE,
                   rota_vizinho_mais_proximo, escrever_ids)

POP = 100
P_CROSS = 0.8
P_MUT = 0.2  # chance de mutar cada filho, 0.05 explorava pouco
MAX_GER = 500
ESTAGNACAO = 100  # para se ficar isso de geracoes sem melhorar
PRETO = 3
SEMENTE = 42
PESO = "norm"
LAMBDA = 1.0
LIMITE_SOBR = 0.044  # rmse do regressor da t2
ARQ_INFO = "saida/sequencias_ag.csv"
PASTA_SAIDA = "saida/clusters"


class Problema:
    # guarda as distancias pra nao recalcular toda hora
    def __init__(self, vit, ids, inicio, volta, peso=PESO):
        self.n = len(ids)
        p = [pos(vit, i) for i in ids]
        self.d = [[dist(a, b) for b in p] for a in p]
        self.d_ini = [dist(inicio, a) for a in p]
        self.d_base = [dist(a, BASE) if volta else 0.0 for a in p]
        sobr = [vit[i]["sobr"] for i in ids]
        if peso == "norm":
            mx, mn = max(sobr), min(sobr)
            self.peso = [(mx - x) / (mx - mn) if mx > mn else 0.0 for x in sobr]
        else:
            self.peso = [1 - x for x in sobr]

    def avaliar(self, ordem):
        # distancia e penalidade de prioridade
        acum = self.d_ini[ordem[0]]
        P = acum * self.peso[ordem[0]]
        for a, b in zip(ordem, ordem[1:]):
            acum += self.d[a][b]
            P += acum * self.peso[b]
        return acum + self.d_base[ordem[-1]], P


def pmx(p1, p2, rng):
    # pmx: copia um pedaco do pai 1 e completa com o pai 2 sem repetir
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    filho = [None] * n
    filho[a:b + 1] = p1[a:b + 1]
    lugar = {g: k for k, g in enumerate(p2)}
    for k in range(a, b + 1):
        g = p2[k]
        if g in filho[a:b + 1]:
            continue
        j = k
        while a <= j <= b:
            j = lugar[p1[j]]
        filho[j] = g
    for k in range(n):
        if filho[k] is None:
            filho[k] = p2[k]
    return filho


def mutar(ind, rng):
    i, j = rng.sample(range(len(ind)), 2)
    if rng.random() < 0.5:
        ind[i], ind[j] = ind[j], ind[i]  # troca
    else:
        ind.insert(j, ind.pop(i))  # insercao


def rodar_ag(prob, lam, rng, pop_tam=POP, p_cross=P_CROSS, p_mut=P_MUT,
             max_ger=MAX_GER, estagnacao=ESTAGNACAO):
    n = prob.n
    nn = list(range(n))  # os ids ja vem na ordem do vizinho mais proximo
    D_ref, P_ref = prob.avaliar(nn)
    P_ref = P_ref or 1.0

    def custo(ind):
        D, P = prob.avaliar(ind)
        return D / D_ref + lam * P / P_ref

    if n <= 2:
        return min([nn, nn[::-1]], key=custo), 0

    pop = [nn] + [rng.sample(nn, n) for _ in range(pop_tam - 1)]
    custos = [custo(i) for i in pop]
    melhor_c, sem_melhora, ger = min(custos), 0, 0
    for ger in range(1, max_ger + 1):
        pesos = [1 / c for c in custos]  # roleta
        filhos = []
        while len(filhos) < pop_tam:
            p1, p2 = rng.choices(pop, weights=pesos, k=2)
            if rng.random() < p_cross:
                f1, f2 = pmx(p1, p2, rng), pmx(p2, p1, rng)
            else:
                f1, f2 = list(p1), list(p2)
            for f in (f1, f2):
                if rng.random() < p_mut:
                    mutar(f, rng)
                filhos.append(f)
        # ficam os melhores entre pais e filhos
        todos = pop + filhos
        tc = custos + [custo(f) for f in filhos]
        ordem = sorted(range(len(todos)), key=lambda k: tc[k])[:pop_tam]
        pop = [todos[k] for k in ordem]
        custos = [tc[k] for k in ordem]
        if custos[0] < melhor_c - 1e-12:
            melhor_c, sem_melhora = custos[0], 0
        else:
            sem_melhora += 1
            if sem_melhora >= estagnacao:
                break
    return pop[0], ger


def lambda_da_seq(vit, ids, lam, limite_sobr):
    if vit[ids[0]]["tri"] == PRETO:
        return 0.0, "preto"
    sobr = [vit[i]["sobr"] for i in ids]
    if max(sobr) - min(sobr) < limite_sobr:
        return 0.0, "sobr"  # diferenca menor que o erro do regressor
    return lam, ""


def sequenciar(vit, seqs, lam, semente=SEMENTE, peso=PESO, limite_sobr=LIMITE_SOBR, **kw):
    # cada seq parte de onde o agente parou, so a ultima dele volta pra base
    rng = random.Random(semente)
    ultima = {s["agente"]: s["seq"] for s in seqs}
    onde = {}
    saida = []
    for s in seqs:
        ag, ids = s["agente"], s["ids"]
        inicio = onde.get(ag, BASE)
        ids_nn = rota_vizinho_mais_proximo(vit, ids, inicio)
        prob = Problema(vit, ids_nn, inicio, volta=(ultima[ag] == s["seq"]), peso=peso)
        l, motivo = lambda_da_seq(vit, ids, lam, limite_sobr)
        melhor, ger = rodar_ag(prob, l, rng, **kw)
        ordem = [ids_nn[k] for k in melhor]
        saida.append({"seq": s["seq"], "agente": ag, "ids": ordem, "ger": ger,
                      "lambda": l, "motivo": motivo, "dist": prob.avaliar(melhor)[0]})
        onde[ag] = pos(vit, ordem[-1])
    return saida


def gravar_clusters(res):
    pasta = PASTA_SAIDA
    os.makedirs(pasta, exist_ok=True)
    for nome in os.listdir(pasta):
        if nome.startswith("cluster"):
            os.remove(os.path.join(pasta, nome))
    for r in res:
        escrever_ids(os.path.join(pasta, f"cluster_{r['seq']}.txt"), r["ids"])


def gravar_info(vit, res):
    # lambda usado em cada sequencia e o motivo
    with open(ARQ_INFO, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "agente", "cor", "n", "sobr_min", "sobr_max", "amplitude",
                    "lambda", "motivo", "dist_trecho", "geracoes"])
        for r in res:
            sobr = [vit[i]["sobr"] for i in r["ids"]]
            w.writerow([r["seq"], r["agente"], vit[r["ids"][0]]["tri"], len(r["ids"]),
                        round(min(sobr), 4), round(max(sobr), 4), round(max(sobr) - min(sobr), 4),
                        r["lambda"], r["motivo"], round(r["dist"], 1), r["ger"]])


if __name__ == "__main__":
    vit = ler_vitimas()
    res = sequenciar(vit, ler_sequencias(), LAMBDA)
    gravar_clusters(res)
    gravar_info(vit, res)
    print("lambda 0 pelo limite de sobr:", [r["seq"] for r in res if r["motivo"] == "sobr"])
    dists = [percorrer(vit, ids_do_agente(res, a))[0] for a in range(1, 6)]
    for a, d in enumerate(dists, 1):
        print(f"agente {a}: {d:.1f}")
    print(f"total: {sum(dists):.1f}")
