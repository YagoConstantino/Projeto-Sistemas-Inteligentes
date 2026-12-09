# ============================================================
# Planejamento de caminhos
# ============================================================
# Implementa o algoritmo A* para calcular caminhos de menor
# custo, considerando a dificuldade do terreno e os obstaculos.
# Permite localizar fronteiras e planejar o retorno a base.
# Com heuristica nula, comporta-se como o algoritmo de Dijkstra.

import heapq
import math

from dataclasses import dataclass
from itertools import count


@dataclass
class PathResult:
    path: list
    cost: float
    expanded: int

    @property
    def steps(self):
        return max(0, len(self.path) - 1)

    def movements(self):
        movements = []

        for i in range(len(self.path) - 1):
            origin = self.path[i]
            destination = self.path[i + 1]

            dx = destination[0] - origin[0]
            dy = destination[1] - origin[1]

            movements.append((dx, dy))

        return movements


class PathPlanner:

    def __init__(
        self,
        shared_map,
        cost_line=1.0,
        cost_diag=1.5,
        max_difficulty=3.0,
        min_difficulty=0.0,
    ):

        if cost_line <= 0 or cost_diag <= 0:
            raise ValueError("Custos devem ser positivos")

        if max_difficulty <= 0:
            raise ValueError("Dificuldade maxima invalida")

        if not 0 <= min_difficulty <= max_difficulty:
            raise ValueError("Dificuldade minima invalida")

        self.map = shared_map

        self.cost_line = cost_line
        self.cost_diag = cost_diag

        self.max_difficulty = max_difficulty
        self.min_difficulty = min_difficulty

    def movement_cost(self, origin, destination):

        dx = abs(destination[0] - origin[0])
        dy = abs(destination[1] - origin[1])

        if max(dx, dy) != 1:
            raise ValueError("Celulas nao adjacentes")

        if not self.map.is_free(destination):
            return math.inf

        cell = self.map.get(destination)

        difficulty = (
            cell.difficulty
            if cell.difficulty is not None
            else self.max_difficulty
        )

        base_cost = (
            self.cost_diag
            if dx and dy
            else self.cost_line
        )

        return base_cost * difficulty

    def heuristic(self, origin, destination):

        dx = abs(destination[0] - origin[0])
        dy = abs(destination[1] - origin[1])

        diagonal = min(dx, dy)
        cardinal = max(dx, dy) - diagonal

        if self.cost_diag < self.cost_line:
            return (
                max(dx, dy)
                * self.cost_diag
                * self.min_difficulty
            )

        diagonal_cost = min(
            self.cost_diag,
            2 * self.cost_line,
        )

        return (
            diagonal * diagonal_cost
            + cardinal * self.cost_line
        ) * self.min_difficulty

    def reconstruct_path(self, parents, destination):

        path = [destination]

        while path[-1] in parents:
            path.append(parents[path[-1]])

        path.reverse()

        return path

    def find_path(self, origin, destination):

        if not self.map.is_free(origin):
            return None

        if not self.map.is_free(destination):
            return None

        if origin == destination:
            return PathResult([origin], 0.0, 0)

        queue = []
        sequence = count()

        parents = {}
        costs = {origin: 0.0}

        expanded = 0

        heapq.heappush(
            queue,
            (
                self.heuristic(origin, destination),
                next(sequence),
                0.0,
                origin,
            ),
        )

        while queue:

            _, _, current_cost, current = heapq.heappop(
                queue
            )

            if current_cost > costs.get(current, math.inf):
                continue

            expanded += 1

            if current == destination:

                return PathResult(
                    path=self.reconstruct_path(
                        parents,
                        destination,
                    ),
                    cost=current_cost,
                    expanded=expanded,
                )

            for neighbor in self.map.free_neighbors(current):

                new_cost = (
                    current_cost
                    + self.movement_cost(current, neighbor)
                )

                if new_cost >= costs.get(neighbor, math.inf):
                    continue

                costs[neighbor] = new_cost
                parents[neighbor] = current

                priority = (
                    new_cost
                    + self.heuristic(neighbor, destination)
                )

                heapq.heappush(
                    queue,
                    (
                        priority,
                        next(sequence),
                        new_cost,
                        neighbor,
                    ),
                )

        return None

    def path_cost(self, path):

        if not path:
            return math.inf

        if not self.map.is_free(path[0]):
            return math.inf

        return sum(
            self.movement_cost(origin, destination)
            for origin, destination in zip(
                path,
                path[1:],
            )
        )

    def return_to_base(self, origin):

        return self.find_path(origin, (0, 0))

    def nearest_frontier(self, origin, candidates=None):

        if candidates is None:
            candidates = self.map.frontiers()

        targets = {
            coord for coord in candidates
            if self.map.is_free(coord)
            and not self.map.is_visited(coord)
        }

        if not targets or not self.map.is_free(origin):
            return None

        sequence = count()

        queue = [(0.0, next(sequence), origin)]

        costs = {origin: 0.0}
        parents = {}
        expanded = 0

        while queue:

            current_cost, _, current = heapq.heappop(queue)

            if current_cost > costs.get(current, math.inf):
                continue

            expanded += 1

            if current in targets:

                return PathResult(
                    path=self.reconstruct_path(
                        parents, current
                    ),
                    cost=current_cost,
                    expanded=expanded,
                )

            for neighbor in self.map.free_neighbors(current):

                new_cost = (
                    current_cost
                    + self.movement_cost(current, neighbor)
                )

                if new_cost >= costs.get(neighbor, math.inf):
                    continue

                costs[neighbor] = new_cost
                parents[neighbor] = current

                heapq.heappush(
                    queue,
                    (
                        new_cost,
                        next(sequence),
                        neighbor,
                    ),
                )

        return None
