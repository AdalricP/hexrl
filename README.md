# Game of Hex

This repository contains a clean Hex implementation with no swap rule, plus a self-play training scaffold for reinforcement learning agents. The rules layer is deterministic and complete on its own; the RL layer combines PPO updates with periodic elite selection and mutation across a population of agents.

## What is included

- A Hex engine with:
  - left-to-right `RED` and top-to-bottom `BLUE`
  - legal move checks
  - BFS-based win detection
  - coordinate helpers such as `A1` and `G13`
  - ASCII rendering for debugging
- A lightweight environment that exposes:
  - perspective-aware observations
  - flat action indexing
  - legal action masks
- A training scaffold that:
  - runs self-play episodes
  - updates each agent with PPO
  - periodically evaluates the population
  - keeps elites and respawns the rest via mutation

## Project layout

- `hexgame/engine.py`: board rules, move application, coordinates, rendering
- `hexgame/env.py`: RL-friendly environment wrapper
- `hexgame/ppo.py`: PyTorch policy/value network and PPO updater
- `hexgame/evolution.py`: population ranking and mutation
- `hexgame/train.py`: end-to-end training loop and CLI
- `tests/test_engine.py`: rules and environment smoke tests

## Local usage

The shortest path is:

```bash
python run.py --board-size 5 --population-size 6 --generations 20
```

On the first run, `run.py` will:

- create `.venv` with Python 3.11 or 3.12
- install this package and PyTorch into that venv
- save checkpoints under `.runs/run-<runID>`
- launch the trainer with any CLI flags you pass

Continue an existing run:

```bash
python run.py --continue <runID> --generations 10
```

Export the current best agent after a run finishes:

```bash
python run.py --generations 1000 --export-model models/model-1000
```

Visualize training while it runs:

```bash
python run.py --viz
```

That animates the first game of each generation directly in the terminal using ASCII.

Play a single deterministic showcase game from a saved run:

```bash
python run.py --showcase <runID>
```

To run the test suite:

```bash
./.venv/bin/python -m unittest -v
```

If you want to call the trainer directly after the venv already exists:

```bash
./.venv/bin/python -m hexgame.train --board-size 5 --population-size 6 --generations 20
```

## Example engine usage

```python
from hexgame.engine import HexBoard, RED

board = HexBoard(size=5)
board.apply_move("A1")
board.apply_move("A2")
board.apply_move("B1")
board.apply_move("B2")
board.apply_move("C1")

print(board.render_ascii())
print(board.game_status())
print(board.has_won(RED))
```
