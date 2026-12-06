# Exploracao multiagente

Implementacao de cinco agentes exploradores utilizando
o simulador VictimSim3.

## Dependencias

- Python 3.10 ou superior
- Pygame
- Bash
- Arquivos do VictimSim3

Instalacao do Pygame:

    python -m pip install pygame

Caso os arquivos do simulador nao estejam presentes,
execute a partir da raiz do repositorio:

    cp -n vs/{abstract_agent.py,constants.py,environment.py,physical_agent.py} sma/2026_1/vs/

## Execucao

A partir da pasta sma/2026_1:

Cenario restrito (energia 400):

    ./restrito.sh

Cenario relaxado (energia 4000):

    ./relaxado.sh

## Resultados

Cada execucao gera um diretorio em results/ contendo:

- map.csv: mapa descoberto pelos exploradores.
- victims.csv: vitimas identificadas.
- agents.csv: estatisticas individuais.
- statistics.json: estatisticas consolidadas.
- cfg/: configuracoes utilizadas.
- environment/: copia do ambiente utilizado.

## Implementacao

Os modulos desenvolvidos estao em vs/exploration/.

- exp.py: comportamento dos exploradores.
- map.py: mapa compartilhado.
- coordinator.py: coordenacao dos agentes.
- sector_manager.py: distribuicao territorial.
- path_planner.py: planejamento de caminhos.
- energy_manager.py: gerenciamento energetico.

O script run_exploration.py executa exclusivamente
a etapa de exploracao, sem agentes socorristas.
