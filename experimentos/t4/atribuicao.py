# junta o ruido aos clusters e atribui as sequencias aos 5 socorristas
# fila por cor e distancia a base, quem fica livre primeiro pega a proxima
import csv
import math
import os

from dados import (ler_vitimas, ler_clusters_t03, dist, pos, eh_crianca, percorrer,
                   rota_vizinho_mais_proximo, COR, ORDEM_COR, BASE, ARQ_SEQS)

AGENTES = [1, 2, 3, 4, 5]
SALVAM_CRIANCA = [1, 2]
LIMITE_DIVISAO = 1.5  # divide a extra se passar de 1.5 vez a media dos clusters
ARQ_RESUMO = "saida/atribuicao.csv"


def cor_de(vit, clusters, c):
    return vit[clusters[c][0]]["tri"]


def dist_ao_cluster(vit, v, ids):
    return min(dist(pos(vit, v), pos(vit, i)) for i in ids if i != v)


def centro(vit, ids):
    return (sum(vit[i]["x"] for i in ids) / len(ids), sum(vit[i]["y"] for i in ids) / len(ids))


def juntar_ruido(vit, clusters, ruido):
    # cada vitima do ruido vai pro cluster da mesma cor com a vitima mais perto
    novos = {c: list(ids) for c, ids in clusters.items()}
    for v in ruido:
        mesma_cor = [c for c in clusters if cor_de(vit, clusters, c) == vit[v]["tri"]]
        perto = min(mesma_cor, key=lambda c: dist_ao_cluster(vit, v, clusters[c]))
        novos[perto].append(v)
    return novos


def clusters_por_cor(vit, clusters):
    # em cada cor, do cluster mais perto da base pro mais longe
    por_cor = {}
    for t in ORDEM_COR:
        da_cor = [c for c in clusters if cor_de(vit, clusters, c) == t]
        da_cor.sort(key=lambda c: dist(BASE, centro(vit, clusters[c])))
        por_cor[t] = da_cor
    return por_cor


def trecho(vit, ids, onde):
    # carga estimada pela rota do vizinho mais proximo saindo de onde o agente esta
    rota = rota_vizinho_mais_proximo(vit, ids, onde)
    return rota, percorrer(vit, rota, onde, volta=False)[0]


def dividir_por_angulo(vit, ids):
    # ordena pelo angulo em volta da base e corta no meio, comecando no maior buraco
    ang = sorted(ids, key=lambda i: math.atan2(vit[i]["y"], vit[i]["x"]))
    a = [math.atan2(vit[i]["y"], vit[i]["x"]) for i in ang]
    gaps = [(a[(k + 1) % len(a)] - a[k]) % (2 * math.pi) for k in range(len(a))]
    ini = (gaps.index(max(gaps)) + 1) % len(a)
    ang = ang[ini:] + ang[:ini]
    meio = len(ang) // 2
    return ang[:meio], ang[meio:]


def novo_estado():
    # distancia ja andada e posicao de cada agente
    return {"livre": {a: 0.0 for a in AGENTES}, "onde": {a: BASE for a in AGENTES}, "seqs": []}


def livre_primeiro(est, agentes):
    return min(agentes, key=lambda a: est["livre"][a])  # empate fica com o menor numero


def dar(vit, est, num, ag, cor, tipo, ids):
    livre, onde = est["livre"], est["onde"]
    rota, c = trecho(vit, ids, onde[ag])
    est["seqs"].append({"num": num, "agente": ag, "cor": cor, "tipo": tipo, "ids": rota,
                        "carga": c, "inicio": livre[ag], "fim": livre[ag] + c})
    livre[ag] += c
    onde[ag] = pos(vit, rota[-1])  # nao volta pra base, segue dali


def dar_extra(vit, est, num, cor, cri, dividir):
    # criancas repassadas vao so pro 1 e pro 2
    if cor in dividir:
        primeiro = livre_primeiro(est, SALVAM_CRIANCA)
        outro = [a for a in SALVAM_CRIANCA if a != primeiro][0]
        for ag, parte in zip([primeiro, outro], dividir_por_angulo(vit, cri)):
            dar(vit, est, num, ag, cor, "criancas", parte)
            num += 1
    else:
        dar(vit, est, num, livre_primeiro(est, SALVAM_CRIANCA), cor, "criancas", cri)
        num += 1
    return num


def simular(vit, clusters, dividir):
    est = novo_estado()
    dono = {}
    num = max(clusters) + 1  # as extras sao numeradas depois dos clusters
    for cor, da_cor in clusters_por_cor(vit, clusters).items():
        for c in da_cor:
            ag = livre_primeiro(est, AGENTES)
            dono[c] = ag
            ids = clusters[c]
            if ag not in SALVAM_CRIANCA:
                ids = [i for i in ids if not eh_crianca(vit, i)]
            dar(vit, est, c, ag, cor, "cluster", ids)
        # a extra da cor entra depois do ultimo cluster dela
        cri = [i for c in da_cor if dono[c] not in SALVAM_CRIANCA
               for i in clusters[c] if eh_crianca(vit, i)]
        if cri:
            num = dar_extra(vit, est, num, cor, cri, dividir)
    return est["seqs"]


def atribuir(vit, clusters, simular=simular):
    # dividir uma extra muda as cargas, entao roda de novo ate nao aparecer outra longa
    dividir = set()
    while True:
        seqs = simular(vit, clusters, dividir)
        media = sum(s["carga"] for s in seqs if s["tipo"] == "cluster") / len(clusters)
        longas = {s["cor"] for s in seqs if s["tipo"] == "criancas"
                  and s["carga"] > LIMITE_DIVISAO * media}
        if longas <= dividir:
            return seqs, media, dividir
        dividir |= longas


def carga_agente(vit, seqs, ag):
    minhas = [s for s in seqs if s["agente"] == ag]
    if not minhas:
        return 0.0
    return minhas[-1]["fim"] + dist(pos(vit, minhas[-1]["ids"][-1]), BASE)


def conferir(vit, seqs):
    todos = [i for s in seqs for i in s["ids"]]
    assert sorted(todos) == sorted(vit), "vitima faltando ou repetida"
    assert not any(eh_crianca(vit, i) for s in seqs if s["agente"] not in SALVAM_CRIANCA
                   for i in s["ids"]), "crianca com socorrista 3, 4 ou 5"


def salvar(seqs):
    os.makedirs("saida", exist_ok=True)
    with open(ARQ_SEQS, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "agente", "id"])
        for s in seqs:
            for i in s["ids"]:
                w.writerow([s["num"], s["agente"], i])
    with open(ARQ_RESUMO, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "agente", "cor", "tipo", "n_vitimas", "carga_estimada", "inicio", "fim"])
        for s in seqs:
            w.writerow([s["num"], s["agente"], COR[s["cor"]], s["tipo"], len(s["ids"]),
                        round(s["carga"], 1), round(s["inicio"], 1), round(s["fim"], 1)])


def mostrar(vit, seqs, media, dividir):
    print(f"media das cargas dos clusters: {media:.1f}, extras divididas: {[COR[t] for t in dividir]}\n")
    print(f"{'seq':>4} {'ag':>3} {'cor':<9} {'tipo':<9} {'n':>3} {'cri':>4} {'carga':>7} {'inicio':>7} {'fim':>7}")
    for s in seqs:
        ncri = sum(eh_crianca(vit, i) for i in s["ids"])
        print(f"{s['num']:>4} {s['agente']:>3} {COR[s['cor']]:<9} {s['tipo']:<9} {len(s['ids']):>3} "
              f"{ncri:>4} {s['carga']:>7.1f} {s['inicio']:>7.1f} {s['fim']:>7.1f}")
    print("\ncarga de cada agente, saindo e voltando pra base:")
    for a in AGENTES:
        minhas = [s["num"] for s in seqs if s["agente"] == a]
        print(f"  agente {a}: {carga_agente(vit, seqs, a):7.1f}  seqs {minhas}")


if __name__ == "__main__":
    vit = ler_vitimas()
    clusters, ruido = ler_clusters_t03()
    clusters = juntar_ruido(vit, clusters, ruido)
    seqs, media, dividir = atribuir(vit, clusters)
    conferir(vit, seqs)
    mostrar(vit, seqs, media, dividir)
    salvar(seqs)
