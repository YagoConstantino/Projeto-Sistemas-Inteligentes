# ============================================================
# Gerenciamento energetico
# ============================================================
# Gerencia a energia disponivel de cada explorador, calculando
# a reserva de retorno e a energia util para exploracao.
# Utiliza checkpoints adaptativos para auxiliar nas decisoes
# de continuidade da exploracao, coleta de vitimas e retorno.

import math

class EnergyManager:

    EPSILON = 1e-6

    def __init__(
        self,
        planner,
        initial_energy,
        margin=0.10,
    ):

        if initial_energy <= 0:
            raise ValueError("Energia inicial invalida")

        if margin < 0:
            raise ValueError("Margem invalida")

        self.planner = planner
        self.initial_energy = float(initial_energy)
        self.margin = float(margin)

        self.return_cost = 0.0
        self.reserve = 0.0
        self.return_path = None

        self.next_checkpoint = self.initial_energy / 2

        self.calculations = 0
        self.return_required = False

    def checkpoint_reached(self, remaining):

        return (
            remaining
            <= self.next_checkpoint + self.EPSILON
        )

    def useful_energy(self, remaining):

        return max(
            0.0,
            remaining - self.reserve,
        )

    def estimate_useful_energy(self, position, remaining):
        """
        Estimativa independente para divisao territorial.

        Nao modifica os checkpoints de retorno.
        """

        result = self.planner.return_to_base(position)

        if result is None:
            return 0.0

        reserve = result.cost * (1 + self.margin)

        return max(0.0, remaining - reserve)

    def recalculate(self, position, remaining):

        result = self.planner.return_to_base(position)

        self.calculations += 1

        if result is None:

            self.return_path = None
            self.return_cost = math.inf
            self.reserve = math.inf

            self.return_required = True
            self.next_checkpoint = remaining

            return False

        self.return_path = result
        self.return_cost = result.cost

        self.reserve = (
            self.return_cost * (1 + self.margin)
        )

        useful = remaining - self.reserve

        if useful <= self.EPSILON:

            self.return_required = True
            self.next_checkpoint = remaining

            return False

        self.next_checkpoint = (
            self.reserve + useful / 2
        )

        return True

    def should_return(self, position, remaining):

        if self.return_required:
            return True

        if remaining <= self.EPSILON:

            self.return_required = True

            return True

        if self.checkpoint_reached(remaining):

            self.recalculate(position, remaining)

        return self.return_required

    def plan_return(self, position):

        self.return_required = True

        self.return_path = (
            self.planner.return_to_base(position)
        )

        return self.return_path

    def can_read_victim(self, remaining, read_cost):

        return (
            remaining + self.EPSILON
            >= read_cost
        )

    def can_read_during_return(
        self,
        position,
        remaining,
        read_cost,
    ):

        result = self.planner.return_to_base(position)

        if result is None:
            return False

        required = (
            result.cost * (1 + self.margin)
            + read_cost
        )

        return (
            remaining + self.EPSILON >= required
        )

    def statistics(self, remaining):

        return {
            "initial_energy": self.initial_energy,
            "remaining_energy": remaining,
            "consumed_energy": (
                self.initial_energy - remaining
            ),
            "return_cost": self.return_cost,
            "reserve": self.reserve,
            "useful_energy": self.useful_energy(remaining),
            "next_checkpoint": self.next_checkpoint,
            "calculations": self.calculations,
            "return_required": self.return_required,
        }
