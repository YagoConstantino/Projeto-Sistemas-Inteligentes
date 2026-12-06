##  RESCUER AGENT
### @Author: Tacla (UTFPR)
### Demo of use of VictimSim
### Not a complete version of DFS; it comes back prematuraly
### to the base when it enters into a dead end position


from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map
import csv
import glob
import heapq
import os
import statistics

N_EXPLORERS = 5    # número de exploradores
SAFETY = 1e-6      # margem conservadora nas contas de tempo

# Caminhos padrão dos arquivos .txt de clusters ordenados e do CSV de atribuição por agente
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CLUSTERS_DIR = os.path.join(_ROOT_DIR, "Sequenciamento", "clusters_ordenados")
SEQ_CSV = os.path.join(_ROOT_DIR, "Sequenciamento", "resultados_sequencias.csv")


## Classe que define o Agente Rescuer com um plano fixo
class Rescuer(AbstAgent):
    def __init__(self, env, config_file):
        """
        @param env: a reference to an instance of the environment class
        @param config_file: the absolute path to the agent's config file"""

        super().__init__(env, config_file)

        # Specific initialization for the rescuer
        self.map = Map()            # only SOC_1 has all maps (it is the master)
        self.victims = {}           # list of found victims
        self.plan = []              # a list of planned actions
        self.plan_x = 0             # the x position of the rescuer during the planning phase
        self.plan_y = 0             # the y position of the rescuer during the planning phase
        self.plan_visited = set()   # positions already planned to be visited
        self.plan_rtime = self.TLIM # the remaing time during the planning phase
        self.plan_walk_time = 0.0   # previewed time to walk during rescue
        self.x = 0                  # the current x position of the rescuer when executing the plan
        self.y = 0                  # the current y position of the rescuer when executing the plan
        self.explorers_remaining = {f"EXP_{i+1}" for i in range(N_EXPLORERS)} # control explorers
        self.rescuers = []          # list of all rescuers

        # Conexão com o pipeline da main (classificação, regressão, clusterização e sequenciamento)
        self.pipeline = None
        self.seq_dir = CLUSTERS_DIR # pasta onde ficam os .txt gerados pelo sequenciamento
        self.seq_csv = SEQ_CSV      # CSV opcional com colunas: agente, ordem, arquivo

        # Auxiliares do A* e estatística
        self.dmin = 1.0
        self.blocked = set()
        self.rescued = []
        self.walk_cost = 0.0
        self.aid_cost = 0.0

        # Starts in IDLE state.
        # It changes to ACTIVE when the map arrives
        self.set_state(VS.IDLE)

    def set_rescuers(self, rescuers_lst):
        """ each rescuer has the reference to the others"""
        self.rescuers = rescuers_lst

    def set_pipeline(self, pipeline_fn, seq_dir=None, seq_csv=None):
        """Registra no mestre (SOC_1) o pipeline da main e, opcionalmente, sobrescreve os caminhos."""
        self.pipeline = pipeline_fn
        if seq_dir is not None:
            self.seq_dir = seq_dir
        if seq_csv is not None:
            self.seq_csv = seq_csv

    def _read_txt_ids(self, filepath):
        """Lê um arquivo .txt com um ID de vítima por linha."""
        with open(filepath, "r", encoding="utf-8") as f:
            return [int(tok) for tok in f.read().split()]

    def _load_sequences_from_disk(self):
        """
        Apenas lê os arquivos .txt já ordenados e atribuídos pelo sequenciamento:
          1) Se existir seq_csv (ex.: resultados_sequencias.csv com colunas agente, ordem, arquivo),
             lê os .txt de cada agente na ordem indicada.
          2) Senão, procura arquivos por socorrista (soc_1.txt..soc_5.txt ou agente_1.txt..agente_5.txt).
        """
        n = len(self.rescuers)
        clusters = [[] for _ in range(n)]

        if not self.seq_dir or not os.path.isdir(self.seq_dir):
            print(f"{self.NAME}: pasta de sequências não encontrada ({self.seq_dir}).")
            return clusters

        # Caso 1: CSV de atribuição (agente, ordem, arquivo) + arquivos <arquivo>.txt
        if self.seq_csv and os.path.isfile(self.seq_csv):
            por_agente = {i: [] for i in range(1, n + 1)}
            with open(self.seq_csv, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    ag = int(row["agente"])
                    ordem = int(row["ordem"])
                    nome = row["arquivo"].strip()
                    if not nome.endswith(".txt"):
                        nome += ".txt"
                    if 1 <= ag <= n:
                        por_agente[ag].append((ordem, nome))

            for ag in range(1, n + 1):
                for _ordem, nome in sorted(por_agente[ag], key=lambda t: t[0]):
                    arq = os.path.join(self.seq_dir, nome)
                    if os.path.isfile(arq):
                        clusters[ag - 1].append(self._read_txt_ids(arq))
            return clusters

        # Caso 2: um arquivo .txt por socorrista (soc_1.txt .. soc_N.txt ou agente_1.txt .. agente_N.txt)
        for prefixo in ("soc_", "agente_", "rescuer_"):
            arqs = [os.path.join(self.seq_dir, f"{prefixo}{i+1}.txt") for i in range(n)]
            if any(os.path.isfile(a) for a in arqs):
                for i, arq in enumerate(arqs):
                    if os.path.isfile(arq):
                        clusters[i].append(self._read_txt_ids(arq))
                return clusters

        # Fallback: lê qualquer *.txt na pasta em ordem alfabética
        arqs = sorted(glob.glob(os.path.join(self.seq_dir, "*.txt")))
        for idx, arq in enumerate(arqs):
            clusters[idx % n].append(self._read_txt_ids(arq))
        return clusters

    def _flatten_clusters(self, clusters):
        """Achata [[v1, v2], [v3]] ou [v1, v2, v3] preservando a ordem exata."""
        seq = []
        for item in clusters:
            if isinstance(item, (list, tuple)):
                seq.extend(self._flatten_clusters(item))
            else:
                seq.append(item)
        return seq

    def do_rescue(self, map, clusters):
        """ O agente socorrista executa a estratégia de salvamento tendo
            o mapa e os clusters que foram atribuídos a ele.
        """
        self.map = map
        sequence = self._flatten_clusters(clusters)

        self.dmin = min(
            (d for d, _, _ in self.map.map_data.values() if 0 < d < VS.OBST_WALL),
            default=1.0,
        )
        self.plan_rescue(sequence)

        # It changes to ACTIVE when the map arrives
        self.set_state(VS.ACTIVE)

    def _neighbors(self, coord):
        """Vizinhos transponíveis de coord: (nb, dx, dy, custo)."""
        data = self.map.map_data
        actions = data[coord][2]
        for i, (dx, dy) in AbstAgent.AC_INCR.items():
            nb = (coord[0] + dx, coord[1] + dy)
            if actions[i] == VS.CLEAR and nb in data and data[nb][0] < VS.OBST_WALL:
                base = self.COST_LINE if (dx == 0 or dy == 0) else self.COST_DIAG
                yield nb, dx, dy, base * data[nb][0]

    def _h(self, a, b):
        """Distância octil * menor dificuldade do mapa (admissível e consistente)."""
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        mx, mn = max(dx, dy), min(dx, dy)
        diag = min(self.COST_DIAG, 2 * self.COST_LINE)
        return self.dmin * (self.COST_LINE * (mx - mn) + diag * mn)

    def _astar(self, start, goal, blocked=None):
        """@return (passos [(dx, dy)], custo) ou None se não há caminho."""
        data = self.map.map_data
        if (start not in data or goal not in data
                or data[start][0] >= VS.OBST_WALL or data[goal][0] >= VS.OBST_WALL):
            return None
        if start == goal:
            return [], 0.0

        blocked = blocked or set()
        g = {start: 0.0}
        parent = {}
        closed = set()
        tie = 0
        heap = [(self._h(start, goal), 0.0, tie, start)]

        while heap:
            _f, _ng, _t, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            if cur == goal:
                steps = []
                while cur != start:
                    cur, dx, dy = parent[cur]
                    steps.append((dx, dy))
                steps.reverse()
                return steps, g[goal]

            closed.add(cur)
            for nb, dx, dy, cost in self._neighbors(cur):
                if nb in closed or nb in blocked:
                    continue
                ng = g[cur] + cost
                if ng < g.get(nb, float("inf")):
                    g[nb] = ng
                    parent[nb] = (cur, dx, dy)
                    tie += 1
                    heapq.heappush(heap, (ng + self._h(nb, goal), -ng, tie, nb))
        return None

    def _dist_to_base(self):
        """Dijkstra reverso: custo mínimo de cada célula até a base (0, 0)."""
        radj = {}
        for c, (d, _, _) in self.map.map_data.items():
            if d < VS.OBST_WALL:
                for nb, _dx, _dy, cost in self._neighbors(c):
                    radj.setdefault(nb, []).append((c, cost))

        dist = {(0, 0): 0.0}
        heap = [(0.0, (0, 0))]
        while heap:
            d, v = heapq.heappop(heap)
            if d > dist.get(v, float("inf")):
                continue
            for u, cost in radj.get(v, []):
                if d + cost < dist.get(u, float("inf")):
                    dist[u] = d + cost
                    heapq.heappush(heap, (d + cost, u))
        return dist

    def plan_rescue(self, sequence):
        """Planeja o resgate com A* seguindo a ordem lida e garantindo retorno à base."""
        base = (0, 0)
        fa = self.COST_FIRST_AID
        ret = self._dist_to_base()
        positions = {
            seq: coord
            for coord, (_d, seq, _a) in self.map.map_data.items()
            if seq != VS.NO_VICTIM
        }

        remaining, seen = [], set()
        for seq in sequence:
            if seq in seen or seq not in positions or positions[seq] not in ret:
                continue
            seen.add(seq)
            remaining.append(seq)

        self.plan = []
        self.plan_visited = set()
        self.plan_walk_time = 0.0
        self.plan_x, self.plan_y = base
        self.plan_rtime = self.get_rtime()
        planned = 0

        while remaining:
            pos = (self.plan_x, self.plan_y)
            chosen = None
            for seq in remaining:
                target = positions[seq]
                if self._h(pos, target) + fa + ret[target] > self.plan_rtime - SAFETY:
                    continue
                res = self._astar(pos, target)
                if res and res[1] + fa + ret[target] <= self.plan_rtime - SAFETY:
                    chosen = (seq, target, res[0], res[1])
                    break
            if chosen is None:
                break

            seq, target, steps, cost = chosen
            remaining.remove(seq)
            if not steps:
                continue
            self.plan.extend((dx, dy, False) for dx, dy in steps[:-1])
            self.plan.append((steps[-1][0], steps[-1][1], True))
            self.plan_rtime -= cost + fa
            self.plan_walk_time += cost
            self.plan_x, self.plan_y = target
            self.plan_visited.add(target)
            planned += 1

        # Volta à base assim que nenhuma vítima restante couber no combustível
        pos = (self.plan_x, self.plan_y)
        if pos != base:
            res = self._astar(pos, base)
            if res:
                steps, cost = res
                self.plan.extend((dx, dy, False) for dx, dy in steps)
                self.plan_rtime -= cost
                self.plan_walk_time += cost
                self.plan_x, self.plan_y = base

        print(
            f"{self.NAME}: recebeu {len(sequence)} vítimas; planejou {planned}, "
            f"{len(sequence) - planned} não atendidas; {len(self.plan)} passos; "
            f"sobra prevista {self.plan_rtime:.2f} de {self.TLIM:.2f}"
        )

    def merge_maps(self, exp_name, map, victims):
        """ The explorer named exp_name sends the map containing the walls and
        victims' location. The rescuer becomes ACTIVE. From now,
        the deliberate method is called by the environment"""

        # Merge received map directly into self.map
        for coord, cell_data in map.map_data.items():
            difficulty, victim_seq, actions_res = cell_data
            if not self.map.in_map(coord):
                self.map.add(coord, difficulty, victim_seq, list(actions_res))
            else:
                cur_diff, cur_vic, cur_act = self.map.map_data[coord]
                new_diff = min(cur_diff, difficulty)
                new_vic = cur_vic if cur_vic != VS.NO_VICTIM else victim_seq
                new_act = [
                    VS.CLEAR if (a == VS.CLEAR or b == VS.CLEAR) else a
                    for a, b in zip(cur_act, actions_res)
                ]
                self.map.add(coord, new_diff, new_vic, new_act)

        print(f"{self.NAME}: Map received from explorer {exp_name}")

        # Merge found victims
        self.victims.update(victims)

        # Mark this explorer as received
        self.explorers_remaining.discard(exp_name)

        if self.explorers_remaining:
            print(f"{self.NAME}: Waiting for remaining explorers... {self.explorers_remaining}")
            return

        # print the merged map
        self.map.draw()

        ##################
        ### CLUSTERING ###
        ##################
        # Dispara o pipeline da main (classificação, regressão, clusterização, sequenciamento)
        # e lê os arquivos .txt prontos gerados em disco.
        if self.pipeline is not None:
            self.pipeline(self.map, self.victims)

        clusters = self._load_sequences_from_disk()

        #####################
        ### SEND CLUSTERS ###
        #####################
        # Send map and cluster to the other rescuer agents
        for i in range(len(self.rescuers)):
            self.rescuers[i].do_rescue(self.map, clusters[i])

    def deliberate(self) -> bool:
        """ This is the choice of the next action. The simulator calls this
        method at each reasonning cycle if the agent is ACTIVE.
        Must be implemented in every agent
        @return True: there's one or more actions to do
        @return False: there's no more action to do """

        # No more actions to do
        if self.plan == []:  # empty list, no more actions to do
            print(f"{self.NAME} has finished the plan")
            return False

        # Takes the first action of the plan (walk action) and removes it from the plan
        dx, dy, there_is_vict = self.plan.pop(0)

        # Walk - just one step per deliberation
        rtime_bef = self.get_rtime()
        walked = self.walk(dx, dy)

        # Rescue the victim at the current position
        if walked == VS.EXECUTED:
            self.walk_cost += rtime_bef - self.get_rtime()
            self.x += dx
            self.y += dy
            # check if there is a victim at the current position
            if there_is_vict:
                seq = self.check_for_victim()
                rtime_bef = self.get_rtime()
                rescued = self.first_aid() # True when rescued (-2 = TIME_EXCEEDED)
                if rescued is True and seq != VS.NO_VICTIM:
                    self.aid_cost += rtime_bef - self.get_rtime()
                    self.rescued.append(seq)
                    print(f"{self.NAME} Victim rescued at ({self.x}, {self.y})")
                else:
                    print(f"{self.NAME} Plan fail - victim not found at ({self.x}, {self.y})")
        else:
            print(f"{self.NAME} Plan fail - walk error - agent at ({self.x}, {self.y})")
            if walked == VS.BUMPED:
                self.blocked.add((self.x + dx, self.y + dy))
                res = self._astar((self.x, self.y), (0, 0), self.blocked)
                self.plan = [(x, y, False) for (x, y) in res[0]] if res else []
            else:
                self.plan = []

        return True

    def summary(self, population_std=True):
        """Estatísticas finais do socorrista."""
        env = self.get_env()
        tri_env = getattr(env, "tri", None)
        sobr_env = getattr(env, "sobr", None)
        cnt = [0, 0, 0, 0]
        sobr = []
        for v in self.rescued:
            if tri_env is not None:
                cnt[tri_env[v]] += 1
            if sobr_env is not None:
                sobr.append(sobr_env[v])
        mean = statistics.fmean(sobr) if sobr else 0.0
        std = (
            (statistics.pstdev(sobr) if population_std else statistics.stdev(sobr))
            if len(sobr) > 1
            else 0.0
        )
        return {
            "agente": self.NAME,
            "VD": cnt[0],
            "AM": cnt[1],
            "VM": cnt[2],
            "PR": cnt[3],
            "total": len(self.rescued),
            "custo_trajeto": round(self.walk_cost, 2),
            "custo_first_aid": round(self.aid_cost, 2),
            "sobr_media": round(mean, 4),
            "sobr_desvio": round(std, 4),
        }