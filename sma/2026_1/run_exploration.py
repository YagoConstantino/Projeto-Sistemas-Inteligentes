import argparse
import shutil
import csv
import json
import re
import time

from pathlib import Path

from vs.environment import Env
from vs.constants import VS

from vs.exploration.coordinator import Coordinator
from vs.exploration.exp import Explorer


class ExplorationReceiver:
    """
    Receptor temporario dos resultados.

    Nao executa resgate e nao participa
    fisicamente da simulacao.
    """

    def __init__(self):
        self.deliveries = {}

    def merge_maps(self, name, agent_map, victims):

        self.deliveries[name] = {
            "map": agent_map,
            "victims": dict(victims),
        }

        print(
            f"[RECEIVER] {name}: "
            f"{len(victims)} vitimas entregues"
        )


def prepare_configs(project, output, energy):

    directory = output / "cfg"

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    configs = []

    for number in range(1, 6):

        filename = f"exp_{number}.txt"

        source = project / "cfg" / filename
        destination = directory / filename

        text = source.read_text()

        text, replacements = re.subn(
            r"(?m)^TLIM\s+.*$",
            f"TLIM {energy}",
            text,
        )

        if replacements != 1:
            raise ValueError(
                f"TLIM invalido em {source}"
            )

        destination.write_text(text)

        configs.append(destination)

    return configs


def export_map(coordinator, output):

    destination = output / "map.csv"

    with destination.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "x_rel",
            "y_rel",
            "state",
            "visited",
            "difficulty",
            "victim_id",
            "signals",
            "sector",
        ])

        for coord, cell in sorted(
            coordinator.map.cells.items()
        ):

            writer.writerow([
                coord[0],
                coord[1],
                cell.state.value,
                int(cell.visited),
                cell.difficulty,
                cell.victim_id,
                json.dumps(cell.signals),
                cell.sector,
            ])

    print("Mapa exportado:", destination)


def export_victims(coordinator, output):

    destination = output / "victims.csv"

    with destination.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "victim_id",
            "x_rel",
            "y_rel",
            "signals",
        ])

        for victim_id, record in sorted(
            coordinator.victims.items()
        ):

            position, signals = record

            writer.writerow([
                victim_id,
                position[0],
                position[1],
                json.dumps(signals),
            ])

    print("Vitimas exportadas:", destination)


def export_statistics(
    coordinator,
    explorers,
    receiver,
    output,
    energy,
    elapsed,
    total_victims,
):

    coordinator.refresh_agent_states()

    states = {
        VS.ACTIVE: "ACTIVE",
        VS.IDLE: "IDLE",
        VS.ENDED: "ENDED",
        VS.DEAD: "DEAD",
    }

    agents = []

    for explorer in explorers:

        record = {
            "name": explorer.NAME,
            "physical_state": states.get(
                explorer.get_state(),
                "UNKNOWN",
            ),
            "internal_state": (
                explorer.internal_state.value
            ),
            "position": list(explorer.position),
            "initial_energy": explorer.TLIM,
            **explorer.statistics(),
        }

        record["consumed_energy"] = (
            record["initial_energy"]
            - record["remaining_energy"]
        )

        agents.append(record)

    total_movements = sum(
        agent["movements"]
        for agent in agents
    )

    total_revisits = sum(
        agent["revisits"]
        for agent in agents
    )

    total_collections = sum(
        agent["victims"]
        for agent in agents
    )

    unique_victims = len(coordinator.victims)

    completed = all(
        agent["physical_state"] in ("ENDED", "DEAD")
        for agent in agents
    )

    statistics = {
        "completed": completed,
        "energy_per_explorer": energy,
        "elapsed_seconds": elapsed,
        "bounds": coordinator.map.bounds,
        "dimensions": coordinator.map.dimensions(),
        "dimensions_known": (
            coordinator.map.dimensions_known()
        ),
        "map": coordinator.map.statistics(),
        "total_victims": total_victims,
        "unique_victims": unique_victims,
        "victims_percentage": (
            100 * unique_victims / total_victims
            if total_victims else None
        ),
        "delivered_victims": len({
            victim_id
            for delivery in receiver.deliveries.values()
            for victim_id in delivery["victims"]
        }),
        "victim_overlap": (
            total_collections / unique_victims - 1
            if unique_victims else None
        ),
        "total_movements": total_movements,
        "total_revisits": total_revisits,
        "revisit_percentage": (
            100 * total_revisits / total_movements
            if total_movements else 0
        ),
        "total_energy_consumed": sum(
            agent["consumed_energy"]
            for agent in agents
        ),
        "successful_explorers": sum(
            agent["physical_state"] == "ENDED"
            for agent in agents
        ),
        "failed_explorers": sum(
            agent["physical_state"] == "DEAD"
            for agent in agents
        ),
        "deliveries": len(receiver.deliveries),
        "agents": agents,
    }

    destination = output / "statistics.json"

    destination.write_text(
        json.dumps(
            statistics,
            indent=4,
            ensure_ascii=False,
        )
    )

    with (output / "agents.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(agents[0].keys()),
        )

        writer.writeheader()
        writer.writerows(agents)

    print("\n===== RESULTADO FINAL =====")

    for key, value in statistics.items():

        if key != "agents":
            print(f"{key}: {value}")

    print("\n===== EXPLORADORES =====")

    for agent in agents:
        print(agent)

    print("\nResultados:", output)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--energy",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--scenario",
        default="75x75_410v",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.energy <= 0:
        parser.error("Energia deve ser positiva")

    project = Path(__file__).resolve().parent

    output = args.output.expanduser().resolve()

    if output.exists():
        raise FileExistsError(
            f"Diretorio ja existe: {output}"
        )

    victim_folder = args.scenario.rsplit("_", 1)[-1]

    total_victims = int(
        victim_folder.removesuffix("v")
    )

    env_folder = (
        project.parents[1] / "datasets/env" / args.scenario
    )

    vict_folder = (
        project.parents[1] / "datasets/vict" / victim_folder
    )

    required = [
        env_folder / "env_config.txt",
        env_folder / "env_obst.txt",
        env_folder / "env_victims.txt",
        vict_folder / "data.csv",
    ]

    for path in required:

        if not path.is_file():
            raise FileNotFoundError(path)

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    configs = prepare_configs(
        project,
        output,
        args.energy,
    )

    print("===== INICIO DA EXPLORACAO =====")
    print("Cenario:", args.scenario)
    print("Energia:", args.energy)
    print("Exploradores:", len(configs))

    runtime_env = output / "environment"
    shutil.copytree(env_folder, runtime_env)

    config_path = runtime_env / "env_config.txt"
    config_text = config_path.read_text()

    config_text = re.sub(
        r"(?m)^(BASE\s+\d+)\s*,\s*(\d+)",
        r"\1,\2",
        config_text,
    )

    config_path.write_text(config_text)

    env = Env(
        str(vict_folder),
        str(runtime_env),
    )

    coordinator = Coordinator(
        expected_explorers=5
    )

    receiver = ExplorationReceiver()

    explorers = [
        Explorer(
            env,
            str(config),
            receiver,
            coordinator,
        )
        for config in configs
    ]

    start = time.perf_counter()

    try:

        env.run()

    finally:

        elapsed = time.perf_counter() - start

        export_map(
            coordinator,
            output,
        )

        export_victims(
            coordinator,
            output,
        )

        export_statistics(
            coordinator,
            explorers,
            receiver,
            output,
            args.energy,
            elapsed,
            total_victims,
        )


if __name__ == "__main__":
    main()
