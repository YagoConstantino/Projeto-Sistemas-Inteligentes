import math
import os

from enum import Enum
from collections import deque

from ..abstract_agent import AbstAgent
from ..constants import VS

from .coordinator import MissionPhase
from .map import DIRECTIONS, CellState
from .path_planner import PathPlanner
from .energy_manager import EnergyManager


class ExplorerState(Enum):
    RECONNAISSANCE = "reconnaissance"
    WAITING = "waiting"
    EXPLORING = "exploring"
    BACKTRACKING = "backtracking"
    RELOCATING = "relocating"
    RETURNING = "returning"
    FINISHED = "finished"


class Explorer(AbstAgent):

    MAX_DIFFICULTY = 3.0
    ENERGY_MARGIN = 0.10
    INITIAL_DISPERSION_STEPS = int(
        os.getenv("EXP_DISPERSION_STEPS", "10")
    )

    RETURN_WEIGHT = float(
        os.getenv("EXP_RETURN_WEIGHT", "4.0")
    )

    SCOUT_BOUNDS = {
        "EXP_1": ("x_max", "y_min"),
        "EXP_2": ("x_min", "y_max"),
    }

    def __init__(self, env, config_file, resc, coordinator):

        super().__init__(env, config_file)

        self.resc = resc
        self.coordinator = coordinator
        self.map = coordinator.map

        self.x = 0
        self.y = 0

        self.victims = {}
        self.dfs_stack = [(0, 0)]
        self.route = deque()
        self.target = None
        self.previous_direction = None

        self.conservative_return_cost = 0.0
        self.safety_returns = 0
        self.safety_recalculations = 0

        self.movements = 0
        self.revisits = 0

        self.movements_by_state = {
            state.value: 0 for state in ExplorerState
        }

        self.revisits_by_state = {
            state.value: 0 for state in ExplorerState
        }
        self.relocations = 0
        self.backtracking_steps = 0
        self.recognition_steps = 0

        self.planner = PathPlanner(
            self.map,
            cost_line=self.COST_LINE,
            cost_diag=self.COST_DIAG,
            max_difficulty=self.MAX_DIFFICULTY,
        )

        self.energy = EnergyManager(
            self.planner,
            initial_energy=self.TLIM,
            margin=self.ENERGY_MARGIN,
        )

        self.internal_state = (
            ExplorerState.RECONNAISSANCE
            if self.NAME in self.SCOUT_BOUNDS
            else ExplorerState.EXPLORING
        )

        self.coordinator.register_explorer(self)

        self.coordinator.register_visit(
            self.NAME,
            self.position,
            1.0,
            self.check_for_victim(),
            self.check_walls_and_lim(),
        )

        self.set_state(VS.ACTIVE)

    @property
    def position(self):
        return (self.x, self.y)

    def transition(self, state):
        self.internal_state = state

    # ========================================================
    # Percepcao e coleta
    # ========================================================

    def observe(self):
        self.map.register_perception(
            self.position,
            self.check_walls_and_lim(),
        )

    def collect_victim(self):

        victim_id = self.check_for_victim()

        if victim_id == VS.NO_VICTIM:
            return False

        if self.coordinator.victim_collected(victim_id):
            return False

        remaining = self.get_rtime()

        if self.internal_state == ExplorerState.RETURNING:
            remaining_route = list(self.route)

            if (
                remaining_route
                and remaining_route[0] == self.position
            ):
                remaining_route.pop(0)

            path = [self.position] + remaining_route

            if path[-1] != (0, 0):
                return False

            return_cost = self.planner.path_cost(path)

            allowed = (
                remaining
                >= return_cost * (1 + self.ENERGY_MARGIN)
                + self.COST_READ
            )
        else:
            allowed = self.energy.can_read_victim(
                remaining,
                self.COST_READ,
            )

        if not allowed:
            return False

        if remaining < self.COST_READ:
            return False

        if self.internal_state != ExplorerState.RETURNING:

            required = (
                self.conservative_return_cost
                + self.COST_READ
            )

            if remaining < required:
                return False

        signals = self.read_vital_signals()

        if not isinstance(signals, list) or not signals:
            return False

        collected = self.coordinator.register_victim(
            self.NAME,
            self.position,
            signals,
        )

        if collected:
            self.victims[victim_id] = (
                self.position,
                list(signals),
            )

        return collected

    # ========================================================
    # Movimentacao
    # ========================================================

    def move_to(self, destination):

        dx = destination[0] - self.x
        dy = destination[1] - self.y

        if (dx, dy) not in DIRECTIONS:
            raise ValueError("Movimento nao adjacente")

        if not self.map.is_free(destination):
            return False

        visited_before = self.map.is_visited(destination)

        origin = self.position

        reverse_cost = self.planner.movement_cost(
            destination,
            origin,
        )

        before = self.get_rtime()
        result = self.walk(dx, dy)
        after = self.get_rtime()

        if result == VS.TIME_EXCEEDED:
            self.coordinator.mark_failed(self.NAME)
            return False

        if result == VS.BUMPED:
            self.observe()
            return False

        if result != VS.EXECUTED:
            return False

        self.x, self.y = destination

        self.conservative_return_cost += reverse_cost

        if self.position == (0, 0):
            self.conservative_return_cost = 0.0

        base_cost = (
            self.COST_DIAG if dx and dy
            else self.COST_LINE
        )

        difficulty = (before - after) / base_cost

        self.previous_direction = (dx, dy)
        self.movements += 1

        state = self.internal_state.value

        self.movements_by_state[state] += 1

        if visited_before:
            self.revisits += 1
            self.revisits_by_state[state] += 1

        self.coordinator.register_visit(
            self.NAME,
            self.position,
            difficulty,
            self.check_for_victim(),
            self.check_walls_and_lim(),
        )

        self.collect_victim()

        return True

    # ========================================================
    # Reconhecimento
    # ========================================================

    def missing_bounds(self):
        return [
            name
            for name in self.SCOUT_BOUNDS.get(self.NAME, ())
            if self.map.bounds[name] is None
        ]

    def recognition_direction(self):

        missing = self.missing_bounds()

        dx = (
            1 if "x_max" in missing
            else -1 if "x_min" in missing
            else 0
        )

        dy = (
            1 if "y_max" in missing
            else -1 if "y_min" in missing
            else 0
        )

        return dx, dy

    def recognition_rank(self, coord):

        dx = coord[0] - self.x
        dy = coord[1] - self.y

        desired_x, desired_y = self.recognition_direction()

        projection = dx * desired_x + dy * desired_y

        return (
            -projection,
            self.planner.movement_cost(self.position, coord),
            DIRECTIONS.index((dx, dy)),
        )

    def finish_recognition(self):

        self.coordinator.mark_recognition_done(self.NAME)

        self.route.clear()
        self.target = None

        self.transition(ExplorerState.EXPLORING)

        print(
            f"[{self.NAME}] Reconhecimento concluido",
            self.position,
            "energia:",
            round(self.get_rtime(), 2),
        )

        self.coordinator.update_coordination()

    def recognize(self):

        if not self.missing_bounds():
            self.finish_recognition()
            return True

        candidates = self.map.unvisited_neighbors(
            self.position
        )

        if candidates:

            destination = min(
                candidates,
                key=self.recognition_rank,
            )

            if self.move_to(destination):
                self.dfs_stack.append(self.position)
                self.recognition_steps += 1

            return True

        if len(self.dfs_stack) > 1:

            destination = self.dfs_stack[-2]

            if self.move_to(destination):
                self.dfs_stack.pop()
                self.backtracking_steps += 1

            return True

        result = self.planner.nearest_frontier(
            self.position
        )

        if result is None:
            self.finish_recognition()
            return True

        self.route = deque(result.path[1:])
        self.target = result.path[-1]

        return self.follow_route(recognition=True)

    # ========================================================
    # Online DFS
    # ========================================================

    def restricted_neighbors(self, coord):

        count = 0

        for dx, dy in DIRECTIONS:

            neighbor = (coord[0] + dx, coord[1] + dy)

            if self.map.is_outside(neighbor):
                continue

            cell = self.map.get(neighbor)

            if cell is None:
                count += 1
                continue

            if cell.visited:
                continue

            if cell.state in (
                CellState.UNKNOWN,
                CellState.FREE,
            ):
                count += 1

        return count

    def estimated_local_cost(self, coord):

        dx = coord[0] - self.x
        dy = coord[1] - self.y

        base_cost = (
            self.COST_DIAG if dx and dy
            else self.COST_LINE
        )

        cell = self.map.get(coord)

        difficulty = (
            cell.difficulty
            if cell is not None
            and cell.difficulty is not None
            else 1.0
        )

        return base_cost * difficulty

    def neighbor_rank(self, coord):

        direction = (
            coord[0] - self.x,
            coord[1] - self.y,
        )

        owner = self.coordinator.sectors.owner(coord)

        # Antes da divisao territorial, os agentes
        # recebem orientacoes iniciais diferentes.
        preferred = {
            "EXP_1": (1, -1),
            "EXP_2": (-1, 1),
            "EXP_3": (-1, -1),
            "EXP_4": (1, 1),
            "EXP_5": (1, 0),
        }.get(self.NAME, (0, 0))

        projection = (
            direction[0] * preferred[0]
            + direction[1] * preferred[1]
        )

        if (
            self.coordinator.phase == MissionPhase.RECONNAISSANCE
            and self.movements < self.INITIAL_DISPERSION_STEPS
        ):
            return (
                -projection,
                self.restricted_neighbors(coord),
                self.estimated_local_cost(coord),
                DIRECTIONS.index(direction),
            )

        sector_penalty = (
            0.0 if owner in (None, self.NAME)
            else 0.75
        )

        movement_cost = self.estimated_local_cost(coord)

        restricted = self.restricted_neighbors(coord)

        # Penaliza celulas de outros setores sem impedir
        # seu aproveitamento quando forem vantajosas.
        def base_distance(position):
            x, y = map(abs, position)

            diagonal = min(x, y)
            straight = max(x, y) - diagonal

            return (
                diagonal * self.COST_DIAG
                + straight * self.COST_LINE
            )

        consumed_fraction = max(
            0.0,
            min(1.0, 1.0 - self.get_rtime() / self.TLIM)
        )

        return_weight = (
            self.RETURN_WEIGHT
            * consumed_fraction ** 2
        )

        return_delta = (
            base_distance(coord)
            - base_distance(self.position)
        )

        score = (
            movement_cost
            + 0.35 * restricted
            + sector_penalty
            + return_weight * return_delta
        )

        return (
            score,
            restricted,
            0 if direction == self.previous_direction else 1,
            DIRECTIONS.index(direction),
        )

    def choose_neighbor(self):

        candidates = self.map.unvisited_neighbors(
            self.position
        )

        if not candidates:
            return None

        return min(candidates, key=self.neighbor_rank)

    # ========================================================
    # Backtracking e fronteiras
    # ========================================================

    def backtracking_candidate(self, allowed):

        if len(self.dfs_stack) < 2:
            return None

        allowed = set(allowed)
        path = [self.position]

        for ancestor in reversed(self.dfs_stack[:-1]):

            path.append(ancestor)

            candidates = [
                coord
                for coord in self.map.unvisited_neighbors(
                    ancestor
                )
                if coord in allowed
            ]

            if not candidates:
                continue

            destination = min(
                candidates,
                key=lambda coord: (
                    self.restricted_neighbors(coord),
                    self.planner.movement_cost(
                        ancestor, coord
                    ),
                    coord,
                ),
            )

            candidate = path + [destination]

            return (
                candidate,
                self.planner.path_cost(candidate),
            )

        return None

    def choose_relocation(self):

        own = self.coordinator.sectors.frontiers_of(
            self.NAME
        )

        all_frontiers = self.map.frontiers()

        nearest = self.planner.nearest_frontier(
            self.position,
            all_frontiers,
        )

        own_nearest = None

        if own:

            own_nearest = self.planner.nearest_frontier(
                self.position,
                own,
            )

        selected = nearest

        # Aceita uma fronteira do proprio setor somente
        # quando seu custo adicional for pequeno.
        if own_nearest is not None:

            if nearest is None or (
                own_nearest.cost
                <= nearest.cost * 1.25 + 2.0
            ):
                selected = own_nearest

        if selected is not None:

            backtrack = self.backtracking_candidate(
                [selected.path[-1]]
            )

            if backtrack is not None:

                path, cost = backtrack

                if math.isfinite(cost) and (
                    cost <= selected.cost + 1e-9
                ):

                    self.route = deque(path[1:])
                    self.target = path[-1]

                    self.transition(
                        ExplorerState.BACKTRACKING
                    )

                    return True

            self.route = deque(selected.path[1:])
            self.target = selected.path[-1]

            self.relocations += 1

            self.transition(
                ExplorerState.RELOCATING
            )

            return True

        # Preserva a possibilidade de coletar vitimas
        # anteriormente detectadas, mas nao lidas.
        best = None

        for coord in self.map.pending_victims():

            if coord == self.position:
                continue

            result = self.planner.find_path(
                self.position, coord
            )

            if result is None:
                continue

            return_path = self.planner.return_to_base(coord)

            if return_path is None:
                continue

            required = (
                result.cost
                + self.COST_READ
                + return_path.cost
                * (1 + self.ENERGY_MARGIN)
            )

            if required > self.get_rtime():
                continue

            if best is None or result.cost < best.cost:
                best = result

        if best is not None:

            self.route = deque(best.path[1:])
            self.target = best.path[-1]

            self.relocations += 1

            self.transition(
                ExplorerState.RELOCATING
            )

            return True

        return False

    def follow_route(self, recognition=False):

        if not self.route:

            self.target = None

            if not recognition:
                self.transition(ExplorerState.EXPLORING)

            return True

        if self.target is not None:

            cell = self.map.get(self.target)

            pending = (
                cell is not None
                and cell.victim_id is not None
                and cell.victim_id >= 0
                and cell.signals is None
            )

            if self.map.is_visited(self.target) and not pending:

                self.route.clear()
                self.target = None

                if not recognition:
                    self.transition(ExplorerState.EXPLORING)

                return True

        destination = self.route[0]

        if not self.move_to(destination):

            self.route.clear()
            self.target = None

            if not recognition:
                self.transition(ExplorerState.EXPLORING)

            return True

        self.route.popleft()

        if recognition:
            self.recognition_steps += 1

        if self.internal_state == ExplorerState.BACKTRACKING:
            self.backtracking_steps += 1

        if self.position in self.dfs_stack:

            index = self.dfs_stack.index(self.position)

            self.dfs_stack = self.dfs_stack[:index + 1]

        else:
            self.dfs_stack.append(self.position)

        if not self.route:

            self.target = None

            if not recognition:
                self.transition(ExplorerState.EXPLORING)

        return True

    def explore(self):

        destination = self.choose_neighbor()

        if destination is not None:

            if self.move_to(destination):
                self.dfs_stack.append(self.position)

            return True

        if self.choose_relocation():
            return self.follow_route()

        self.start_return()

        return True

    # ========================================================
    # Retorno definitivo
    # ========================================================

    def start_return(self):

        if self.internal_state == ExplorerState.RECONNAISSANCE:
            self.coordinator.mark_recognition_done(self.NAME)

        self.coordinator.mark_returning(self.NAME)

        self.transition(ExplorerState.RETURNING)

        self.route.clear()
        self.target = None

        result = self.energy.plan_return(self.position)

        if result is not None:
            self.route = deque(result.path[1:])

        print(
            f"[{self.NAME}] Iniciando retorno",
            "posicao:", self.position,
            "energia:", round(self.get_rtime(), 2),
            "custo:",
            round(result.cost, 2)
            if result is not None else "sem caminho",
        )

    def return_step(self):

        if self.position == (0, 0):
            return self.finish()

        if not self.route:

            result = self.energy.plan_return(self.position)

            if result is None:
                self.coordinator.mark_failed(self.NAME)
                return False

            self.route = deque(result.path[1:])

        destination = self.route[0]

        if self.move_to(destination):
            self.route.popleft()
        else:
            self.route.clear()

        if self.NAME in self.coordinator.failed:
            return False

        if self.position == (0, 0):
            return self.finish()

        return True

    # ========================================================
    # Encerramento
    # ========================================================

    def finish(self):

        if self.position != (0, 0):
            self.coordinator.mark_failed(self.NAME)
            return False

        self.transition(ExplorerState.FINISHED)

        self.coordinator.mark_finished(self.NAME)

        print(
            f"[{self.NAME}] Exploracao finalizada",
            self.statistics(),
        )

        self.resc.merge_maps(
            self.NAME,
            self.coordinator.export_map(),
            self.victims,
        )

        return False

    def statistics(self):

        return {
            "movements": self.movements,
            "revisits": self.revisits,
            "movements_by_state": dict(
                self.movements_by_state
            ),
            "revisits_by_state": dict(
                self.revisits_by_state
            ),
            "relocations": self.relocations,
            "backtracking_steps": self.backtracking_steps,
            "recognition_steps": self.recognition_steps,
            "victims": len(self.victims),
            "remaining_energy": self.get_rtime(),
            "energy_calculations": self.energy.calculations,
            "safety_returns": self.safety_returns,
            "safety_recalculations": self.safety_recalculations,
        }

    # ========================================================
    # Ciclo principal
    # ========================================================

    def refresh_energy_safety(self):

        self.safety_recalculations += 1

        previous_cost = self.conservative_return_cost

        can_continue = self.energy.recalculate(
            self.position,
            self.get_rtime(),
        )

        if self.energy.return_path is not None:

            self.conservative_return_cost = (
                self.energy.return_cost
            )

        print(
            f"[{self.NAME}] Checkpoint adaptativo",
            "energia:", round(self.get_rtime(), 2),
            "estimativa anterior:",
            round(previous_cost, 2),
            "custo atualizado:",
            round(self.conservative_return_cost, 2),
        )

        return (
            can_continue
            and self.safe_to_explore()
        )

    def safe_to_explore(self):

        max_step = (
            max(self.COST_LINE, self.COST_DIAG)
            * self.MAX_DIFFICULTY
        )

        required = (
            self.conservative_return_cost
            + 2 * max_step
            + 2 * self.COST_READ
        )

        return self.get_rtime() >= required

    def deliberate(self):

        if self.internal_state == ExplorerState.FINISHED:
            return False

        self.coordinator.update_coordination()

        if self.NAME in self.coordinator.failed:
            return False

        if self.internal_state == ExplorerState.RETURNING:
            return self.return_step()

        if self.internal_state == ExplorerState.WAITING:

            if self.coordinator.phase == MissionPhase.RECONNAISSANCE:
                return True

            self.transition(ExplorerState.EXPLORING)

        previous_calculations = self.energy.calculations

        should_return = self.energy.should_return(
            self.position,
            self.get_rtime(),
        )

        if self.energy.calculations != previous_calculations:

            if self.energy.return_path is not None:

                self.conservative_return_cost = (
                    self.energy.return_cost
                )

        if should_return:

            self.start_return()
            return self.return_step()

        if not self.safe_to_explore():

            if not self.refresh_energy_safety():

                self.safety_returns += 1

                print(
                    f"[{self.NAME}] Retorno preventivo",
                    "energia:", round(self.get_rtime(), 2),
                    "custo atualizado:",
                    round(self.conservative_return_cost, 2),
                )

                self.start_return()
                return self.return_step()

        self.collect_victim()

        if self.internal_state == ExplorerState.RECONNAISSANCE:

            if self.route and self.missing_bounds():
                return self.follow_route(recognition=True)

            return self.recognize()

        if self.internal_state in (
            ExplorerState.BACKTRACKING,
            ExplorerState.RELOCATING,
        ):

            target_cell = self.map.get(self.target)

            pending = (
                target_cell is not None
                and target_cell.victim_id is not None
                and target_cell.victim_id >= 0
                and target_cell.signals is None
            )

            if not pending and self.map.unvisited_neighbors(
                self.position
            ):

                self.route.clear()
                self.target = None

                self.transition(
                    ExplorerState.EXPLORING
                )

                return self.explore()

            return self.follow_route()

        return self.explore()
