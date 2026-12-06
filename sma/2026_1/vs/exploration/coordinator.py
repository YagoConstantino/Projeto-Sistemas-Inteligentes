# ============================================================
# Coordenacao dos exploradores
# ============================================================
# Centraliza as informacoes compartilhadas entre os agentes,
# gerenciando o mapa, as vitimas e as fases da missao.
# Coordena o reconhecimento e a distribuicao dos setores
# conforme a energia e a disponibilidade dos exploradores.

from enum import Enum

from .map import SharedMap
from .sector_manager import SectorManager
from ..constants import VS


class MissionPhase(Enum):
    RECONNAISSANCE = "reconnaissance"
    EXPLORATION = "exploration"
    FINISHED = "finished"


class Coordinator:

    def __init__(self, expected_explorers=5):

        self.map = SharedMap()
        self.sectors = SectorManager(self.map)
        self.last_partition = None

        self.expected_explorers = expected_explorers

        self.explorers = {}
        self.positions = {}

        self.scouts = {"EXP_1", "EXP_2"}

        self.recognition_done = set()
        self.returning = set()
        self.finished = set()
        self.failed = set()

        self.victims = {}
        self.phase = MissionPhase.RECONNAISSANCE

        self.sector_revision = 0

    def register_explorer(self, explorer):

        name = explorer.NAME

        if name in self.explorers:
            raise ValueError(
                f"Explorador duplicado: {name}"
            )

        if len(self.explorers) >= self.expected_explorers:
            raise ValueError("Limite de exploradores atingido")

        self.explorers[name] = explorer
        self.positions[name] = (0, 0)

    def register_visit(
        self,
        name,
        coord,
        difficulty,
        victim_id,
        actions,
    ):

        if name not in self.explorers:
            raise ValueError("Explorador nao registrado")

        self.positions[name] = coord

        self.map.register_visit(
            coord,
            difficulty,
            victim_id,
        )

        self.map.register_perception(coord, actions)

    def register_victim(self, name, coord, signals):

        if name not in self.explorers:
            raise ValueError("Explorador nao registrado")

        if self.positions[name] != coord:
            raise ValueError("Explorador fora da celula")

        cell = self.map.get(coord)

        if cell is None:
            raise ValueError("Celula desconhecida")

        victim_id = cell.victim_id

        if victim_id is None or victim_id < 0:
            raise ValueError("Vitima desconhecida")

        if victim_id in self.victims:
            return False

        self.map.register_signals(coord, signals)

        self.victims[victim_id] = (
            coord,
            list(signals),
        )

        return True

    def victim_collected(self, victim_id):
        return victim_id in self.victims

    def mark_recognition_done(self, name):

        if name not in self.scouts:
            raise ValueError("Agente nao reconhecedor")

        self.recognition_done.add(name)

    def recognition_complete(self):

        completed = (
            self.recognition_done
            | self.returning
            | self.finished
            | self.failed
        )

        return self.scouts.issubset(completed)

    def mark_returning(self, name):

        if name not in self.returning:
            self.returning.add(name)
            self.sector_revision += 1

    def mark_finished(self, name):

        if name not in self.finished:
            self.finished.add(name)
            self.sector_revision += 1

        self.update_mission_status()

    def mark_failed(self, name):

        if name not in self.failed:
            self.failed.add(name)
            self.sector_revision += 1

        self.update_mission_status()

    def refresh_agent_states(self):

        for name, explorer in self.explorers.items():

            if explorer.get_state() == VS.DEAD:
                self.mark_failed(name)

    def update_mission_status(self):

        completed = self.finished | self.failed

        if len(completed) == self.expected_explorers:
            self.phase = MissionPhase.FINISHED

    def available_explorers(self):

        excluded = (
            self.returning
            | self.finished
            | self.failed
        )

        return {
            name: explorer
            for name, explorer in self.explorers.items()
            if name not in excluded
        }

    def start_exploration(self):

        if not self.recognition_complete():
            raise RuntimeError(
                "Reconhecimento ainda nao concluido"
            )

        self.phase = MissionPhase.EXPLORATION

    def export_map(self):
        return self.map.export_legacy()

    def statistics(self):

        result = self.map.statistics()

        result.update({
            "phase": self.phase.value,
            "explorers": len(self.explorers),
            "recognition_done": len(self.recognition_done),
            "returning": len(self.returning),
            "finished": len(self.finished),
            "failed": len(self.failed),
        })

        return result




    def partition_signature(self):

        return (
            tuple(self.map.bounds.items()),
            self.sector_revision,
        )

    def redistribute_sectors(self):

        energies = {}

        for name, explorer in self.available_explorers().items():

            energies[name] = (
                explorer.energy.estimate_useful_energy(
                    self.positions[name],
                    explorer.get_rtime(),
                )
            )

        quotas = self.sectors.distribute(
            energies,
            self.positions,
        )

        self.last_partition = self.partition_signature()

        print("[COORD] Distribuicao territorial:", quotas)

        return quotas

    def update_coordination(self):

        self.refresh_agent_states()

        if self.phase == MissionPhase.FINISHED:
            return

        if self.phase == MissionPhase.RECONNAISSANCE:

            if not self.recognition_complete():
                return

            self.start_exploration()
            self.redistribute_sectors()

            print(
                "[COORD] Reconhecimento concluido:",
                self.map.observed_bounds(),
            )

            print(
                "[COORD] Dimensoes:",
                self.map.dimensions(),
            )

            print(
                "[COORD] Limites confirmados:",
                self.map.dimensions_known(),
            )

        elif self.phase == MissionPhase.EXPLORATION:

            if self.last_partition != self.partition_signature():

                self.redistribute_sectors()
