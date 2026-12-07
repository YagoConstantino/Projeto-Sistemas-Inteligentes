#!/usr/bin/env bash
# ============================================================
# Roda o SMA completo (main.py) com uma configuração de tempo,
# salva o log (com horário em cada linha) e uma cópia de todas as
# saídas da execução em runs/<config>_<data>/.
#
# Uso:  ./rodar.sh relaxada     # exploração 4000 / socorro 2000
#       ./rodar.sh restrita     # exploração  400 / socorro  200
# ============================================================
set -euo pipefail

cd "$(dirname "$(realpath "$0")")"
ROOT="$(realpath ../..)"

case "${1:-}" in
  relaxada) T_EXP=4000; T_SOC=2000 ;;
  restrita) T_EXP=400;  T_SOC=200  ;;
  *) echo "uso: $0 relaxada|restrita"; exit 1 ;;
esac

# 1) tempo limite de cada agente (linha TLIM dos cfg)
sed -i -E "s/^TLIM[[:space:]]+[0-9.]+/TLIM ${T_EXP}/" cfg/exp_*.txt
sed -i -E "s/^TLIM[[:space:]]+[0-9.]+/TLIM ${T_SOC}/" cfg/soc_*.txt

# 2) pasta desta execução
OUT="runs/${1}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
echo "Config: $1 (exploração $T_EXP / socorro $T_SOC)  ->  $OUT"

# 3) roda: -u deixa a saída sem buffer (horários corretos); o printf manda o
#    ENTER que o simulador pede no final; cada linha do log ganha o horário
printf '\n' | python3 -u main.py 2>&1 \
  | while IFS= read -r linha; do printf '%(%H:%M:%S)T %s\n' -1 "$linha"; done \
  | tee "$OUT/run.log"

# 4) copia as saídas (o pipeline apaga/reescreve estas pastas a cada execução)
cp -r cfg "$OUT/cfg"
[ -d "$ROOT/Cluster/clusters" ]              && cp -r "$ROOT/Cluster/clusters" "$OUT/cluster_txt"
[ -d "$ROOT/Sequenciamento/clusters_ordenados" ] && cp -r "$ROOT/Sequenciamento/clusters_ordenados" "$OUT/clusters_ordenados"
[ -f "$ROOT/Sequenciamento/resultados_sequencias.csv" ] && cp "$ROOT/Sequenciamento/resultados_sequencias.csv" "$OUT/"
[ -f "$ROOT/Cluster/out/map_com_tri_sobr.csv" ]  && cp "$ROOT/Cluster/out/map_com_tri_sobr.csv" "$OUT/"

# 5) resumo com o que importa
grep -E "Exploracao finalizada|PIPELINE|recebeu|has finished|succesfully|is dead|not at the base|Total of (found|saved)|Traceback|Error" \
  "$OUT/run.log" | grep -v "InconsistentVersionWarning" > "$OUT/resumo.txt" || true
echo; echo "== resumo ($OUT/resumo.txt) =="; cat "$OUT/resumo.txt"
