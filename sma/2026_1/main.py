import glob
import os
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd

# importa classes
from vs.environment import Env
from vs.constants import VS
from vs.exploration.exp import Explorer
from vs.exploration.coordinator import Coordinator
from soc import Rescuer

# ---------------- CAMINHOS DO PROJETO ----------------
VITAIS = ["idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim"]

SMA_DIR        = os.path.dirname(os.path.abspath(__file__))              # .../sma/2026_1
ROOT_DIR       = os.path.abspath(os.path.join(SMA_DIR, "..", ".."))      # .../Projeto-Sistemas-Inteligentes

# Classificação (alternativa: melhor_cart.joblib)
CLASS_DIR      = os.path.join(ROOT_DIR, "Classificacao")
MODELO_TRI     = os.path.join(CLASS_DIR, "modelos_classificacao", "melhor_rn.joblib")
SCALER_TRI     = None

# Regressão (alternativa: melhor_cart.joblib)
REG_DIR        = os.path.join(ROOT_DIR, "Regressao")
MODELO_SOBR    = os.path.join(REG_DIR, "modelos_regressao", "melhor_rn.joblib")
SCALER_SOBR    = os.path.join(REG_DIR, "modelos_regressao", "scaler.joblib")

# Clusterização
CLUSTER_DIR    = os.path.join(ROOT_DIR, "Cluster")
SCRIPT_CLUSTER = os.path.join(CLUSTER_DIR, "cluster.py")
MAP_CSV        = os.path.join(CLUSTER_DIR, "map.csv")
MAP_PREENCHIDO = os.path.join(CLUSTER_DIR, "out", "map_com_tri_sobr.csv")
CLUSTER_TXT    = os.path.join(CLUSTER_DIR, "clusters")

# Sequenciamento
SEQ_DIR        = os.path.join(ROOT_DIR, "Sequenciamento")
SCRIPT_SEQ     = os.path.join(SEQ_DIR, "sequenciamento.py")
DIR_SEQ_TXT    = os.path.join(SEQ_DIR, "clusters_ordenados")
CSV_SEQ_ORDEM  = os.path.join(SEQ_DIR, "resultados_sequencias.csv")


def _limpar_txt(pasta):
    """Remove .txt de execuções anteriores para evitar sobras de outros cenários."""
    os.makedirs(pasta, exist_ok=True)
    for arq in glob.glob(os.path.join(pasta, "*.txt")):
        os.remove(arq)


def exportar_mapa_csv(mapa, victims, caminho_csv):
    """Converte o mapa unificado + vítimas encontradas pelos exploradores para o formato map.csv."""
    os.makedirs(os.path.dirname(caminho_csv), exist_ok=True)
    linhas = []

    for (x, y), (diff, vic_seq, _actions) in mapa.map_data.items():
        row = {"x_rel": x, "y_rel": y, "obst": diff, "id": vic_seq}
        if vic_seq != VS.NO_VICTIM and vic_seq in victims:
            info = victims[vic_seq]
            sinais = info[1] if (isinstance(info, tuple) and len(info) == 2 and isinstance(info[0], tuple)) else info
            sinais = sinais[1:1 + len(VITAIS)]   # descarta o vid, pega as 10 colunas de VITAIS
            for col, val in zip(VITAIS, sinais[:len(VITAIS)]):
                row[col] = val
        else:
            for col in VITAIS:
                row[col] = -1
        row["tri"] = -1
        row["sobr"] = -1.0
        linhas.append(row)

    df = pd.DataFrame(linhas, columns=["x_rel", "y_rel", "obst", "id"] + VITAIS + ["tri", "sobr"])
    df.to_csv(caminho_csv, index=False)
    return df


def _escalar(modelo, caminho_scaler, X):
    """Aplica o scaler externo só se o modelo não for um Pipeline com scaler próprio (evita escalar 2x)."""
    if not caminho_scaler or hasattr(modelo, "named_steps"):
        return X
    return pd.DataFrame(joblib.load(caminho_scaler).transform(X), columns=X.columns, index=X.index)


def executar_classificacao_e_regressao(df):
    """Executa Classificação (tri) e Regressão (sobr) nas vítimas encontradas."""
    mask_vit = df["id"] != VS.NO_VICTIM
    df["sobr"] = df["sobr"].astype(float)

    if mask_vit.any():
        X = df.loc[mask_vit, VITAIS]

        # Classificação -> tri (0=VD, 1=AM, 2=VM, 3=PR)
        modelo_tri = joblib.load(MODELO_TRI)
        X_tri = _escalar(modelo_tri, SCALER_TRI, X)
        df.loc[mask_vit, "tri"] = modelo_tri.predict(X_tri)

        # Regressão -> sobr em [0, 1]
        modelo_sobr = joblib.load(MODELO_SOBR)
        X_sobr = _escalar(modelo_sobr, SCALER_SOBR, X)
        sobr = modelo_sobr.predict(X_sobr)
        df.loc[mask_vit, "sobr"] = np.clip(sobr, 0.0, 1.0).round(3)

    df["tri"] = df["tri"].astype(int)
    df.to_csv(MAP_CSV, index=False)
    os.makedirs(os.path.dirname(MAP_PREENCHIDO), exist_ok=True)
    df.to_csv(MAP_PREENCHIDO, index=False)
    return df


def executar_pipeline(mapa, victims):
    """
    Chamado automaticamente pelo SOC_1 quando os 5 exploradores terminam o mapa:
      1. Exporta mapa + vítimas encontradas para Cluster/map.csv
      2. Classificação (tri) e Regressão (sobr) -> salva map.csv e Cluster/out/map_com_tri_sobr.csv
      3. Clusterização (Cluster/cluster.py) -> gera Cluster/clusters/*.txt
      4. Sequenciamento (Sequenciamento/sequenciamento.py) -> gera clusters_ordenados/*.txt e resultados_sequencias.csv
    """
    print("\n--- PIPELINE: EXPORTANDO MAPA ---")
    df = exportar_mapa_csv(mapa, victims, MAP_CSV)

    print("--- PIPELINE: CLASSIFICAÇÃO (tri) E REGRESSÃO (sobr) ---")
    executar_classificacao_e_regressao(df)

    print("--- PIPELINE: CLUSTERIZAÇÃO ---")
    _limpar_txt(CLUSTER_TXT)
    subprocess.run([sys.executable, SCRIPT_CLUSTER], cwd=CLUSTER_DIR, check=True)

    print("--- PIPELINE: SEQUENCIAMENTO ---")
    _limpar_txt(DIR_SEQ_TXT)
    subprocess.run([sys.executable, SCRIPT_SEQ], cwd=SEQ_DIR, check=True)


def main(vict_folder, env_folder, config_ag_folder):
    # Instantiate the environment
    env = Env(vict_folder, env_folder)

    # config files for the agents
    cfg_exp = []   # arquivos de cfg dos exploradores
    cfg_soc = []   # arquivos de cfg dos socorristas
    exp = []       # agentes exploradores
    soc = []       # agentes socorristas

    # coordenação compartilhada entre os exploradores (estratégia de exploração)
    coordinator = Coordinator(expected_explorers=5)

    for i in range(5):
        cfg_exp.append(os.path.join(config_ag_folder, f"exp_{i+1}.txt"))
        cfg_soc.append(os.path.join(config_ag_folder, f"soc_{i+1}.txt"))

        # instancia um socorrista e salva na lista
        soc.append(Rescuer(env, cfg_soc[i]))

        # exploradores precisam conhecer o socorrista mestre (0)
        # para enviarem o mapa de exploração, e o coordenador compartilhado
        exp.append(Explorer(env, cfg_exp[i], soc[0], coordinator))

    # registra no mestre (SOC_1) o pipeline da main e a pasta dos .txt ordenados
    soc[0].set_pipeline(executar_pipeline, seq_dir=DIR_SEQ_TXT, seq_csv=CSV_SEQ_ORDEM)

    # os socorristas precisam se conhecer para executar a estratégia de socorro
    for i in range(5):
        soc[i].set_rescuers(soc)

    env.run()


if __name__ == '__main__':
    print("------------------")
    print("--- INICIO SMA ---")
    print("------------------")

    grid_str = "75x75"
    vict_str = "410v"

    # usa sma/2026_1/datasets se o cenário estiver lá; senão usa datasets/ da raiz
    datasets_base = os.path.join(SMA_DIR, "datasets")
    if not os.path.isdir(os.path.join(datasets_base, "vict", vict_str)):
        datasets_base = os.path.join(ROOT_DIR, "datasets")

    vict_folder = os.path.join(datasets_base, "vict", vict_str)
    env_folder = os.path.join(datasets_base, "env", f"{grid_str}_{vict_str}")
    config_ag_folder = os.path.join(SMA_DIR, "cfg")

    main(vict_folder, env_folder, config_ag_folder)