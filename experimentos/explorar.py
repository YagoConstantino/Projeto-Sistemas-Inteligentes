"""
Roda só a exploração do main.py e salva o mapa e as vítimas encontradas em saida/<config>.
Uso: python experimentos/explorar.py relaxada|restrita
"""
import builtins
import os
import pickle
import re
import shutil
import sys

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(EXP_DIR, ".."))
SMA_DIR = os.path.join(ROOT_DIR, "sma", "2026_1")

CONFIGS = {"relaxada": (4000, 2000), "restrita": (400, 200)}  # (exploração, socorro)

config = sys.argv[1]
t_exp, t_soc = CONFIGS[config]
saida = os.path.join(EXP_DIR, "saida", config)
os.makedirs(saida, exist_ok=True)

# Cópia dos cfg com o TLIM da config (os originais não mudam)
cfg_dir = os.path.join(saida, "cfg")
shutil.rmtree(cfg_dir, ignore_errors=True)
shutil.copytree(os.path.join(SMA_DIR, "cfg"), cfg_dir)
for nome in os.listdir(cfg_dir):
    tlim = t_exp if nome.startswith("exp_") else t_soc
    arq = os.path.join(cfg_dir, nome)
    with open(arq, encoding="utf-8") as f:
        txt = f.read()
    with open(arq, "w", encoding="utf-8") as f:
        f.write(re.sub(r"^TLIM\s+[0-9.]+", f"TLIM {tlim}", txt, flags=re.M))

# Sem janela e sem redesenhar o grid, só para rodar mais rápido
os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, SMA_DIR)
from vs.environment import Env
Env._Env__draw = lambda self: None
builtins.input = lambda *a: ""   # o Env pede ENTER no final

import main as m


def salvar_exploracao(mapa, victims):
    """Substitui o pipeline da main: guarda o que os exploradores entregaram ao SOC_1."""
    with open(os.path.join(saida, "exploracao.pkl"), "wb") as f:
        pickle.dump({"map_data": dict(mapa.map_data), "victims": dict(victims),
                     "tlim_exp": t_exp, "tlim_soc": t_soc}, f)
    print(f"--- EXPLORAÇÃO SALVA: {len(victims)} vítimas lidas ---")


m.executar_pipeline = salvar_exploracao

datasets = os.path.join(ROOT_DIR, "datasets")
m.main(os.path.join(datasets, "vict", "410v"),
       os.path.join(datasets, "env", "75x75_410v"),
       cfg_dir)
