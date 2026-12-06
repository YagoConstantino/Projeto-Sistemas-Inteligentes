# ============================================================
# Gerenciamento de setores
# ============================================================
# Realiza a divisao angular do ambiente entre os exploradores,
# distribuindo as celulas nao visitadas proporcionalmente a
# energia util de cada agente e considerando suas posicoes.
# Permite redistribuir os setores conforme a exploracao avanca.

import math

from .map import CellState


class SectorManager:

    def __init__(self, shared_map):

        self.map = shared_map

        self.assignments = {}
        self.quotas = {}

        self.revision = 0

    def available_cells(self):

        xmin, xmax, ymin, ymax = (
            self.map.observed_bounds()
        )

        result = []

        for x in range(xmin, xmax + 1):

            for y in range(ymin, ymax + 1):

                coord = (x, y)

                if self.map.is_outside(coord):
                    continue

                cell = self.map.get(coord)

                if cell is not None:

                    if cell.visited:
                        continue

                    if cell.state in (
                        CellState.WALL,
                        CellState.OUTSIDE,
                    ):
                        continue

                result.append(coord)

        return result

    def calculate_quotas(self, count, energies):

        if count < 0:
            raise ValueError("Quantidade invalida")

        if any(
            not math.isfinite(value)
            for value in energies.values()
        ):
            raise ValueError("Energia invalida")

        energies = {
            name: max(0.0, value)
            for name, value in energies.items()
        }

        total = sum(energies.values())

        if total <= 0:
            return {
                name: 0
                for name in energies
            }

        exact = {
            name: count * energy / total
            for name, energy in energies.items()
        }

        quotas = {
            name: math.floor(value)
            for name, value in exact.items()
        }

        remaining = count - sum(quotas.values())

        order = sorted(
            energies,
            key=lambda name: (
                -(exact[name] - quotas[name]),
                name,
            ),
        )

        for name in order[:remaining]:
            quotas[name] += 1

        return quotas

    @staticmethod
    def angle(coord):

        x, y = coord

        return math.atan2(y, x)

    @staticmethod
    def angular_distance(a, b):

        return abs(
            (a - b + math.pi)
            % (2 * math.pi)
            - math.pi
        )

    def explorer_angle(self, name, positions):

        position = positions.get(name, (0, 0))

        if position != (0, 0):
            return self.angle(position)

        # Orientacoes iniciais para agentes na base.
        # Coordenada y cresce para baixo.

        default_angles = {
            "EXP_1": -math.pi / 4,
            "EXP_2": 3 * math.pi / 4,
            "EXP_3": -3 * math.pi / 4,
            "EXP_4": math.pi / 4,
            "EXP_5": 0.0,
        }

        return default_angles.get(name, 0.0)

    def clear_assignments(self):

        self.assignments.clear()

        for cell in self.map.cells.values():
            cell.sector = None

    def choose_partition(
        self,
        cells,
        quotas,
        positions,
    ):

        angles = {
            name: self.explorer_angle(name, positions)
            for name, quota in quotas.items()
            if quota > 0
        }

        agents = sorted(
            angles,
            key=lambda name: (angles[name], name),
        )

        if not agents or not cells:
            return {}

        ordered_cells = sorted(
            cells,
            key=lambda coord: (
                self.angle(coord),
                coord[0] ** 2 + coord[1] ** 2,
                coord,
            ),
        )

        # Avalia rotacoes do ponto de corte angular.
        # Mantem setores contiguos na ordenacao circular.

        n = len(ordered_cells)

        best_score = math.inf
        best_assignment = {}

        offsets = sorted({
            i * n // 36
            for i in range(36)
        })

        for offset in offsets:

            rotated = (
                ordered_cells[offset:]
                + ordered_cells[:offset]
            )

            cursor = 0
            score = 0.0
            assignment = {}

            for name in agents:

                quota = quotas[name]

                sector = rotated[
                    cursor:cursor + quota
                ]

                cursor += quota

                if not sector:
                    continue

                middle = sector[len(sector) // 2]

                score += (
                    self.angular_distance(
                        self.angle(middle),
                        angles[name],
                    )
                )

                assignment[name] = sector

            if score < best_score:

                best_score = score
                best_assignment = assignment

        return best_assignment

    def distribute(self, energies, positions):

        cells = self.available_cells()

        self.quotas = self.calculate_quotas(
            len(cells),
            energies,
        )

        partition = self.choose_partition(
            cells,
            self.quotas,
            positions,
        )

        self.clear_assignments()

        for name, sector in partition.items():

            for coord in sector:

                self.assignments[coord] = name

                self.map.assign_sector(
                    coord,
                    name,
                )

        self.revision += 1

        return dict(self.quotas)

    def owner(self, coord):

        return self.assignments.get(coord)

    def belongs_to(self, coord, name):

        return self.owner(coord) == name

    def cells_of(self, name, unvisited_only=True):

        return [
            coord
            for coord, owner in self.assignments.items()
            if owner == name
            and not self.map.is_outside(coord)
            and (
                self.map.get(coord) is None
                or self.map.get(coord).state
                not in (
                    CellState.WALL,
                    CellState.OUTSIDE,
                )
            )
            and (
                not unvisited_only
                or not self.map.is_visited(coord)
            )
        ]

    def frontiers_of(self, name):

        return [
            coord
            for coord in self.map.frontiers()
            if self.belongs_to(coord, name)
        ]

    def statistics(self):

        return {
            "revision": self.revision,
            "assigned_cells": len(self.assignments),
            "quotas": dict(self.quotas),
            "remaining": {
                name: len(self.cells_of(name))
                for name in self.quotas
            },
        }
