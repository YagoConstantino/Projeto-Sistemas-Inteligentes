# Como rodar o sistema completo (exploração → classificação → regressão → clusterização → sequenciamento → socorro)

Este guia explica como organizar as pastas de **Classificação, Regressão, Clusterização e Sequenciamento** para o `main.py` rodar de ponta a ponta, e como rodar salvando os logs.

Tudo é executado a partir de `sma/2026_1/`.

---

## 1. Como o fluxo funciona

```
5 exploradores (vs/exploration)  ──►  SOC_1 recebe os 5 mapas (merge_maps)
                                              │
                                              ▼   (função executar_pipeline do main.py)
   1. exporta mapa + vítimas encontradas  ──►  Cluster/map.csv
   2. Classificação (tri) e Regressão (sobr)  ──►  Cluster/map.csv  e  Cluster/out/map_com_tri_sobr.csv
   3. python Cluster/cluster.py            ──►  Cluster/clusters/cluster_*.txt
   4. python Sequenciamento/sequenciamento.py ──►  Sequenciamento/clusters_ordenados/*.txt
                                                    Sequenciamento/resultados_sequencias.csv
                                              │
                                              ▼
   SOC_1 lê os .txt ordenados, distribui para os 5 socorristas (do_rescue),
   cada um planeja o trajeto com A* e executa o socorro
```

O `main.py` chama o `cluster.py` e o `sequenciamento.py` como subprocessos, **usando a pasta de cada um como diretório de trabalho**. Por isso os caminhos relativos dentro desses scripts (`./out`, `./clusters` etc.) são relativos à pasta deles.

---

## 2. Estrutura de pastas esperada

As pastas ficam na **raiz do repositório** (`ROOT_DIR` do `main.py` é `sma/2026_1/../..`):

```
Projeto-Sistemas-Inteligentes/
├── Classificacao/
│   └── modelos_classificacao/
│       └── melhor_rn.joblib            <- modelo de tri (alternativa: melhor_cart.joblib)
├── Regressao/
│   └── modelos_regressao/
│       ├── melhor_rn.joblib            <- modelo de sobr (alternativa: melhor_cart.joblib)
│       └── scaler.joblib               <- scaler usado no treino da regressão
├── Cluster/
│   ├── cluster.py                      <- seu script de clusterização
│   ├── map.csv                         (GERADO pelo main a cada execução)
│   ├── out/map_com_tri_sobr.csv        (GERADO)
│   └── clusters/cluster_*.txt          (GERADO; apagado e recriado a cada execução)
├── Sequenciamento/
│   ├── sequenciamento.py               <- seu script de sequenciamento
│   ├── clusters_ordenados/*.txt        (GERADO; apagado e recriado a cada execução)
│   └── resultados_sequencias.csv       (GERADO)
├── datasets/
│   ├── env/75x75_410v/                 (env_config.txt, env_obst.txt, env_victims.txt)
│   └── vict/410v/data.csv
└── sma/2026_1/
    ├── main.py
    ├── soc.py
    ├── map.py
    ├── rodar.sh                        <- script para rodar salvando log (seção 5)
    ├── cfg/                            (exp_1..5.txt e soc_1..5.txt)
    └── vs/
        ├── environment.py, abstract_agent.py, physical_agent.py, constants.py
        └── exploration/                (exp.py, coordinator.py, map.py, energy_manager.py,
                                         path_planner.py, sector_manager.py, __init__.py)
```

**Você só precisa versionar o que não é "GERADO".** As pastas `Cluster/clusters/` e `Sequenciamento/clusters_ordenados/` têm os `.txt` apagados no início de cada execução (função `_limpar_txt`), então não guarde nada manual nelas.

Os caminhos estão definidos no topo do `main.py` (`MODELO_TRI`, `MODELO_SOBR`, `SCALER_SOBR`, `SCRIPT_CLUSTER`, `SCRIPT_SEQ`, ...). Se uma pasta mudar de lugar, é lá que se ajusta.

### Contratos entre as etapas

| Etapa | Lê | Escreve |
|---|---|---|
| `main.py` (exportação) | mapa unificado + vítimas dos exploradores | `Cluster/map.csv` com colunas `x_rel,y_rel,obst,id,idade,fc,fr,pas,spo2,temp,pr,sg,fx,queim,tri,sobr` |
| Classificação / Regressão (dentro do `main.py`) | as 10 colunas vitais, **nesta ordem**: `idade, fc, fr, pas, spo2, temp, pr, sg, fx, queim` | preenche `tri` (0=VD, 1=AM, 2=VM, 3=PR) e `sobr` (0 a 1) |
| `Cluster/cluster.py` | `map.csv` (com `tri` e `sobr`) | `Cluster/clusters/cluster_*.txt` (e `Cluster/out/`) |
| `Sequenciamento/sequenciamento.py` | os clusters gerados | `clusters_ordenados/*.txt` (um id de vítima por linha, na ordem de socorro) e `resultados_sequencias.csv` |
| `soc.py` (SOC_1) | `resultados_sequencias.csv` (colunas `agente, ordem, arquivo`); se não existir, `soc_N.txt`/`agente_N.txt`; senão todos os `.txt` em ordem alfabética | envia a sequência de cada agente via `do_rescue` |

Os ids nos `.txt` são os ids 0-based das vítimas (os mesmos de `check_for_victim`).

Se você retreinar um modelo, ele **precisa usar as mesmas 10 colunas na mesma ordem**. Se o modelo de classificação passar a precisar de scaler, defina `SCALER_TRI` no `main.py` (hoje é `None`).

---

## 3. Instalação

```bash
cd ~/Projeto-Sistemas-Inteligentes
python3 -m venv venv                  # só na primeira vez
source venv/bin/activate
pip install pygame joblib numpy pandas scikit-learn
```

Sempre ative o venv antes de rodar (o prompt deve mostrar `(venv)`). O `python3` do sistema não tem as bibliotecas.

> Se aparecer `InconsistentVersionWarning` do scikit-learn no log, os modelos foram salvos com outra versão. Funciona, mas o ideal é instalar a mesma versão usada no treino (`pip install scikit-learn==X.Y.Z`).

---

## 4. Preparação (uma vez)

### 4.1 Dados do cenário

O `main.py` procura `sma/2026_1/datasets/vict/410v`; se não existir, usa `datasets/` da raiz. O cenário de referência é `75x75_410v`.

**Corrija a base do ambiente.** O `env_config.txt` do `75x75_410v` vem com `BASE 30, 40` (espaço depois da vírgula) e o `Env` quebra com `ValueError`. Deixe assim:

```bash
sed -i 's/BASE 30, 40/BASE 30,40/' datasets/env/75x75_410v/env_config.txt
```

### 4.2 Arquivos de configuração dos agentes

`cfg/` precisa ter `exp_1..5.txt` e `soc_1..5.txt`, cada um com seu `NAME` (`EXP_1` ... `SOC_5`). Se faltar algum (4 ou 5), copie do 3 e troque o nome:

```bash
cd sma/2026_1
for k in 4 5; do
  sed "s/EXP_3/EXP_$k/" cfg/exp_3.txt > cfg/exp_$k.txt
  sed "s/SOC_3/SOC_$k/" cfg/soc_3.txt > cfg/soc_$k.txt
done
```

### 4.3 Tempos das duas configurações

O tempo de cada agente vem da linha `TLIM` do seu `cfg`:

| Config | Exploração (`exp_*.txt`) | Socorro (`soc_*.txt`) |
|---|---|---|
| Relaxada | `TLIM 4000` | `TLIM 2000` |
| Restrita | `TLIM 400` | `TLIM 200` |

O `rodar.sh` (seção 5) troca isso automaticamente. Para trocar à mão (exemplo relaxada):

```bash
sed -i -E 's/^TLIM[[:space:]]+[0-9.]+/TLIM 4000/' cfg/exp_*.txt
sed -i -E 's/^TLIM[[:space:]]+[0-9.]+/TLIM 2000/' cfg/soc_*.txt
```

---

## 5. Como rodar

### 5.1 Checklist antes de rodar

Da pasta `sma/2026_1` com o venv ativo:

```bash
R=../..
ls $R/Classificacao/modelos_classificacao/melhor_rn.joblib \
   $R/Regressao/modelos_regressao/melhor_rn.joblib \
   $R/Regressao/modelos_regressao/scaler.joblib \
   $R/Cluster/cluster.py \
   $R/Sequenciamento/sequenciamento.py \
   $R/datasets/env/75x75_410v/env_config.txt \
   $R/datasets/vict/410v/data.csv \
   vs/exploration/exp.py vs/exploration/coordinator.py soc.py main.py
grep -h "^BASE" $R/datasets/env/75x75_410v/env_config.txt     # deve ser: BASE 30,40
python3 -c "import vs.exploration.exp as e; print(e.__file__)"  # deve apontar para sma/2026_1/vs/exploration/exp.py
```

Se algum `ls` falhar, a pasta ou o arquivo está no lugar errado.

### 5.2 Rodar direto (sem salvar nada além do terminal)

```bash
cd ~/Projeto-Sistemas-Inteligentes/sma/2026_1
python main.py
```

Ao final o simulador pede ENTER no terminal.

### 5.3 Rodar salvando log e saídas (recomendado)

Crie o `rodar.sh` em `sma/2026_1/` (ele acompanha este README) e dê permissão:

```bash
chmod +x rodar.sh
./rodar.sh relaxada      # exploração 4000 / socorro 2000
./rodar.sh restrita      # exploração  400 / socorro  200
```

Cada execução cria `runs/<config>_<data>_<hora>/` contendo:

| Arquivo | Conteúdo |
|---|---|
| `run.log` | saída completa, **com o horário em cada linha** (útil para achar onde o simulador demorou) |
| `resumo.txt` | só as linhas importantes (exploração finalizada, pipeline, socorro, estatísticas, erros) |
| `cfg/` | os `cfg` usados (prova de qual TLIM foi rodado) |
| `cluster_txt/` | cópia de `Cluster/clusters/` |
| `clusters_ordenados/` | cópia de `Sequenciamento/clusters_ordenados/` (**é o que vai no Moodle**) |
| `resultados_sequencias.csv` | atribuição e ordem por agente |
| `map_com_tri_sobr.csv` | mapa com `tri` e `sobr` previstos |

As cópias existem porque o pipeline **apaga e recria** as pastas de saída a cada execução. Sem a cópia, a execução seguinte sobrescreve a anterior.

O script também envia o ENTER final automaticamente, então não precisa ficar na frente do terminal.

### 5.4 Log à mão, sem o script

```bash
python3 -u main.py 2>&1 | tee run.log
```

O `-u` evita buffer de saída quando há pipe. Para filtrar o que importa:

```bash
grep -E "PIPELINE|Exploracao finalizada|recebeu|has finished|succesfully|dead|Total of (found|saved)|Traceback|Error" run.log \
  | grep -v InconsistentVersionWarning
```

### 5.5 Só a exploração (scripts do explorador)

`relaxado.sh` e `restrito.sh` rodam apenas o `run_exploration.py`, sem socorro, e geram `results/<config>_<data>/statistics.json` com vítimas encontradas e sobreposição:

```bash
chmod +x relaxado.sh restrito.sh
./relaxado.sh
```

---

## 6. Como saber se deu certo

No `resumo.txt` ou no log, em ordem:

1. `[EXP_k] Exploracao finalizada ...` cinco vezes e `SOC_1: Map received from explorer EXP_k` cinco vezes.
2. `--- PIPELINE: EXPORTANDO MAPA ---`, `CLASSIFICAÇÃO ... REGRESSÃO`, `CLUSTERIZAÇÃO`, `SEQUENCIAMENTO`.
3. `SOC_n: recebeu X vítimas; planejou Y, Z não atendidas; ... sobra prevista ...` para os 5 socorristas.
4. `ENV: ag ... succesfully terminated, it is at the base` para **os 10 agentes**. Qualquer `is dead` ou `not at the base` é erro.
5. No fim, `Total of found victims (Ve)` e `Total of saved victims (Vs)`.

Verificações extras de sanidade:

```bash
# a classificação deve gerar uma mistura de 0, 1, 2 e 3 (e não tudo igual)
python3 -c "import pandas as pd; d=pd.read_csv('../../Cluster/map.csv'); print(d[d.id>=0].tri.value_counts().sort_index())"
```

A restrição de idade deve valer: SOC_3, SOC_4 e SOC_5 só salvam vítimas com idade > 12.

---

## 7. Problemas comuns

| Sintoma | Causa e solução |
|---|---|
| `ValueError: invalid literal for int() ... ''` ao criar o `Env` | `BASE 30, 40` com espaço. Corrija conforme 4.1. |
| `FileNotFoundError: ./datasets/vict/408v/data.csv` | `main.py` ainda aponta para o cenário antigo. Confira `grid_str = "75x75"` e `vict_str = "410v"`. |
| `ModuleNotFoundError: vs.exploration` | Rodou de fora de `sma/2026_1`, ou falta `vs/exploration/` (com `__init__.py`). |
| `AttributeError: ... map_data` no `merge_maps` | O explorador não está entregando um `Map` do professor. O `coordinator.export_map()` deve retornar `export_legacy()`. |
| `CalledProcessError` na clusterização ou sequenciamento | O erro real está nas linhas acima dele no log: caminho relativo errado dentro do script, arquivo de entrada faltando, ou biblioteca não instalada. |
| `Command 'python' not found` | O venv não está ativo. `source venv/bin/activate`. |
| Todas as vítimas com `tri = 1` | Colunas dos sinais vitais deslocadas na exportação do `main.py`. Em `exportar_mapa_csv` deve haver `sinais = sinais[1:1 + len(VITAIS)]`. |
| Simulador trava / janela "não responde" | O `Env` redesenha as 5625 células a cada ciclo, e o A\* do explorador é pesado. Veja a seção 8. |

---

## 8. Deixar mais rápido (opcional)

O `Env.__draw` redesenha o grid inteiro a cada ciclo e consome cerca de um terço do tempo. Dá para limitar isso no `main.py`, sem mexer em `vs/`. Acrescente esta função e chame `limitar_desenho(env)` logo antes de `env.run()`:

```python
def limitar_desenho(env, cada=25):
    """O Env redesenha o grid inteiro a cada ciclo; aqui só 1 a cada 'cada' ciclos."""
    original = env._Env__draw
    contador = {"n": 0}
    def draw():
        contador["n"] += 1
        if contador["n"] % cada == 1:
            original()
    env._Env__draw = draw
```

Os resultados da simulação não mudam, só a janela atualiza menos vezes.

---

## 9. Subindo para o Git

Garanta que **não** vão para o repositório: o `venv/`, `__pycache__/`, `runs/` e `results/`. Exemplo de `.gitignore` na raiz:

```
venv/
__pycache__/
*.pyc
runs/
results/
sma/2026_1/runs/
sma/2026_1/results/
```

Os modelos `.joblib` **precisam** ser versionados (ou entregues junto), senão o `main.py` não encontra os modelos em outra máquina. Verifique que o `.gitignore` não os exclui (`git check-ignore -v Classificacao/modelos_classificacao/melhor_rn.joblib` não deve imprimir nada).

```bash
git add Classificacao Regressao Cluster Sequenciamento sma/2026_1
git status        # confira que venv/ e runs/ não aparecem
git commit -m "Pipeline integrado: classificação, regressão, clusterização, sequenciamento e socorro"
git push
```

---

## 10. Entrega no Moodle

Conforme o enunciado:

1. **Código dos programas** que você fez, **sem** o VictimSim (`vs/` do professor). O `vs/exploration/` é código da equipe e deve ir.
2. **Arquivos de saída `cluster_*.txt` ordenados**: são os de `Sequenciamento/clusters_ordenados/` (guardados em cada `runs/<config>_.../clusters_ordenados/`).
3. **Relatório em PDF.**

---

## Limitações conhecidas

- **Config restrita:** o explorador pode detectar uma vítima sem ter energia para ler os sinais vitais. Nesse caso ela fica com sinais `-1` no `map.csv` e entra na predição de `tri` e `sobr`. Na relaxada isso não acontece (todas as vítimas são lidas).
- **Sobreposição dos exploradores:** o `Coordinator` impede que dois exploradores leiam a mesma vítima, então a sobreposição medida é 0 por construção.
- **Sequenciamento e tempo:** na config restrita a atribuição de clusters não leva o tempo de cada socorrista em conta. Alguns agentes terminam com folga enquanto outros deixam vítimas de fora.
