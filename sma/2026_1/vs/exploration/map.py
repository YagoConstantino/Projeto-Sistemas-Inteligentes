# Map Class
# @Author: Cesar A. Tacla, UTFPR
#
## A map representing the explored region of the 2D grid
## The map is a dictionaire whose keys are pairs (x, y).
## The map contains only visited positions.
##
## Associated to each key, there are:
## - the degree of difficulty to access the cell
## - the victim seq number (if there is one) or VS.NO_VICTIM if there is no victim
## - the known actions' results from the cell represented as vector of 8 integers, in the following
##   order: [up, up-right, right, down-right, down, down-left, left, up-left]. Each position may
##   have the following values:
##   VS.UNK  the agent ignores if it is possible to go towards the direction (useful if you want
##           to not use the check_walls_and_lim method of the AbstAgent and save only tried actions)
##   VS.WALL the agent cannot execute the action (there is a wall),
##   VS.END  the agent cannot execute the action (end of grid)
##   VS.CLEAR the agent can execute the action

from ..constants import VS

from map import Map

# ============================================================
# Mapa compartilhado
# ============================================================
# Armazena e atualiza as informacoes do ambiente descobertas
# pelos exploradores, incluindo celulas, obstaculos, vitimas,
# limites e setores. Identifica fronteiras de exploracao e
# permite exportar o mapa no formato original do simulador.

from dataclasses import dataclass, field
from enum import Enum


DIRECTIONS = (
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
)


class CellState(Enum):
    UNKNOWN = "unknown"
    FREE = "free"
    WALL = "wall"
    OUTSIDE = "outside"


@dataclass
class Cell:
    state: CellState = CellState.UNKNOWN
    visited: bool = False
    difficulty: float | None = None
    victim_id: int | None = None
    signals: list | None = None
    sector: str | None = None
    actions: list = field(
        default_factory=lambda: [VS.UNK] * 8
    )


class SharedMap:

    def __init__(self):
        self.cells = {}

        self.bounds = {
            "x_min": None,
            "x_max": None,
            "y_min": None,
            "y_max": None,
        }

        self.revision = 0

    def get(self, coord):
        return self.cells.get(coord)

    def get_or_create(self, coord):
        if coord not in self.cells:
            self.cells[coord] = Cell()
            self.revision += 1

        return self.cells[coord]

    def is_visited(self, coord):
        cell = self.get(coord)
        return cell is not None and cell.visited

    def is_outside(self, coord):
        x, y = coord
        b = self.bounds

        return (
            (b["x_min"] is not None and x < b["x_min"])
            or
            (b["x_max"] is not None and x > b["x_max"])
            or
            (b["y_min"] is not None and y < b["y_min"])
            or
            (b["y_max"] is not None and y > b["y_max"])
        )

    def is_free(self, coord):
        if self.is_outside(coord):
            return False

        cell = self.get(coord)

        return (
            cell is not None
            and cell.state == CellState.FREE
        )

    def register_state(self, coord, state):
        cell = self.get_or_create(coord)

        if state == CellState.UNKNOWN:
            return

        if cell.state not in (CellState.UNKNOWN, state):
            raise ValueError(
                f"Estado conflitante em {coord}: "
                f"{cell.state} -> {state}"
            )

        if cell.state != state:
            cell.state = state
            self.revision += 1

    def register_visit(self, coord, difficulty, victim_id):
        if difficulty <= 0 or difficulty >= VS.OBST_WALL:
            raise ValueError("Dificuldade invalida")

        self.register_state(coord, CellState.FREE)

        cell = self.get_or_create(coord)

        cell.visited = True
        cell.difficulty = difficulty
        cell.victim_id = victim_id

        self.revision += 1

    def register_signals(self, coord, signals):
        cell = self.get(coord)

        if cell is None or not cell.visited:
            raise ValueError("Celula ainda nao visitada")

        if cell.victim_id is None or cell.victim_id < 0:
            raise ValueError("Celula sem vitima conhecida")

        if not isinstance(signals, list) or not signals:
            raise ValueError("Sinais vitais invalidos")

        if cell.signals is None:
            cell.signals = list(signals)
            self.revision += 1

    def register_bound(self, name, value):
        previous = self.bounds[name]

        if previous is not None and previous != value:
            raise ValueError(
                f"Limite conflitante: {name}"
            )

        if previous is None:
            self.bounds[name] = value
            self.revision += 1

    def register_perception(self, coord, actions):
        if len(actions) != 8:
            raise ValueError("Esperadas oito direcoes")

        self.register_state(coord, CellState.FREE)

        cell = self.get_or_create(coord)

        states = {
            VS.CLEAR: CellState.FREE,
            VS.WALL: CellState.WALL,
            VS.END: CellState.OUTSIDE,
        }

        cardinal_bounds = {
            0: ("y_min", coord[1]),
            2: ("x_max", coord[0]),
            4: ("y_max", coord[1]),
            6: ("x_min", coord[0]),
        }

        for i, action in enumerate(actions):

            if action == VS.UNK:
                continue

            if action not in states:
                raise ValueError("Percepcao invalida")

            dx, dy = DIRECTIONS[i]
            neighbor = (coord[0] + dx, coord[1] + dy)

            self.register_state(neighbor, states[action])

            cell.actions[i] = action

            if action == VS.END and i in cardinal_bounds:
                name, value = cardinal_bounds[i]
                self.register_bound(name, value)

        self.revision += 1

    def dimensions_known(self):
        return all(
            value is not None
            for value in self.bounds.values()
        )

    def observed_bounds(self):
        coords = [
            coord
            for coord, cell in self.cells.items()
            if cell.state in (CellState.FREE, CellState.WALL)
        ]

        xs = [coord[0] for coord in coords] or [0]
        ys = [coord[1] for coord in coords] or [0]

        b = self.bounds

        return (
            b["x_min"] if b["x_min"] is not None else min(xs),
            b["x_max"] if b["x_max"] is not None else max(xs),
            b["y_min"] if b["y_min"] is not None else min(ys),
            b["y_max"] if b["y_max"] is not None else max(ys),
        )

    def dimensions(self):
        xmin, xmax, ymin, ymax = self.observed_bounds()

        return (
            xmax - xmin + 1,
            ymax - ymin + 1,
        )

    def neighbors(self, coord):
        x, y = coord

        return [
            (x + dx, y + dy)
            for dx, dy in DIRECTIONS
        ]

    def free_neighbors(self, coord):
        return [
            neighbor
            for neighbor in self.neighbors(coord)
            if self.is_free(neighbor)
        ]

    def unvisited_neighbors(self, coord):
        return [
            neighbor
            for neighbor in self.free_neighbors(coord)
            if not self.is_visited(neighbor)
        ]

    def frontiers(self):
        return [
            coord
            for coord, cell in self.cells.items()
            if self.is_free(coord)
            and not cell.visited
            and any(
                self.is_visited(neighbor)
                for neighbor in self.neighbors(coord)
            )
        ]

    def pending_victims(self):
        return [
            coord
            for coord, cell in self.cells.items()
            if cell.victim_id is not None
            and cell.victim_id >= 0
            and cell.signals is None
        ]

    def assign_sector(self, coord, explorer_name):
        if self.is_outside(coord):
            return

        cell = self.get_or_create(coord)

        if cell.state not in (
            CellState.WALL,
            CellState.OUTSIDE,
        ):
            cell.sector = explorer_name

    def export_legacy(self):
        result = Map()

        for coord, cell in self.cells.items():

            if cell.state == CellState.WALL:
                result.add(
                    coord,
                    VS.OBST_WALL,
                    VS.NO_VICTIM,
                    [VS.UNK] * 8,
                )

            elif cell.visited and cell.difficulty is not None:
                result.add(
                    coord,
                    cell.difficulty,
                    cell.victim_id,
                    list(cell.actions),
                )

        return result

    def statistics(self):
        return {
            "known_free": sum(
                c.state == CellState.FREE
                for c in self.cells.values()
            ),
            "visited": sum(
                c.visited for c in self.cells.values()
            ),
            "walls": sum(
                c.state == CellState.WALL
                for c in self.cells.values()
            ),
            "victims_detected": sum(
                c.victim_id is not None
                and c.victim_id >= 0
                for c in self.cells.values()
            ),
            "victims_collected": sum(
                c.signals is not None
                for c in self.cells.values()
            ),
            "frontiers": len(self.frontiers()),
        }
