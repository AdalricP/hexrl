from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None

from hexgame.engine import BLUE, RED
from hexgame.storage import create_run_directory, load_run_state, save_run_state
from hexgame.train import PopulationTrainer, TrainerConfig


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TrainingStateTests(unittest.TestCase):
    def test_checkpoint_round_trip(self) -> None:
        config = TrainerConfig(
            board_size=3,
            population_size=2,
            generations=1,
            games_per_generation=2,
            hidden_channels=8,
            hidden_dim=16,
            minibatch_size=4,
            evaluation_games=1,
            evolution_interval=1,
        )
        trainer = PopulationTrainer(config)
        history = trainer.train()

        with tempfile.TemporaryDirectory() as temp_dir:
            run_id, run_dir = create_run_directory(temp_dir, run_id="testrun")
            state = trainer.export_state(run_id, history)
            save_run_state(run_dir, state)
            loaded_state = load_run_state(run_dir)
            resumed_trainer, resumed_history = PopulationTrainer.from_state(loaded_state)

        self.assertEqual(resumed_trainer.completed_generations, trainer.completed_generations)
        self.assertEqual(len(resumed_trainer.population.agents), len(trainer.population.agents))
        self.assertEqual(len(resumed_history), len(history))

        winner = resumed_trainer.play_match(
            resumed_trainer.population.agents[0],
            resumed_trainer.population.agents[1],
            deterministic=True,
        )
        self.assertIn(winner, {RED, BLUE})
