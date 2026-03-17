from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import random
import statistics
from typing import Any, Callable

from .engine import BLUE, PLAYER_NAMES, RED, format_coordinate
from .env import HexEnv
from .evolution import EvolutionConfig, PopulationManager
from .ppo import PPOAgent, PPOConfig, RolloutAccumulator, TrajectoryStep, require_torch
from .viz import animate_frames, build_game_frame

GenerationCallback = Callable[["PopulationTrainer", list[dict[str, Any]]], None]


@dataclass(slots=True)
class TrainerConfig:
    board_size: int = 5
    population_size: int = 6
    generations: int = 20
    games_per_generation: int = 48
    hidden_channels: int = 64
    hidden_dim: int = 256
    learning_rate: float = 3e-4
    entropy_coef: float = 0.01
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    update_epochs: int = 4
    minibatch_size: int = 256
    max_grad_norm: float = 0.5
    evolution_interval: int = 5
    elite_fraction: float = 0.34
    mutation_scale: float = 0.02
    evaluation_games: int = 2
    seed: int = 7
    device: str = "cpu"


class PopulationTrainer:
    def __init__(
        self,
        config: TrainerConfig,
        *,
        agents: list[PPOAgent] | None = None,
        population_generation: int = 0,
        completed_generations: int = 0,
    ) -> None:
        require_torch()
        self.config = config
        self.completed_generations = completed_generations
        self.rng = random.Random(config.seed)
        self.ppo_config = PPOConfig(
            board_size=config.board_size,
            hidden_channels=config.hidden_channels,
            hidden_dim=config.hidden_dim,
            learning_rate=config.learning_rate,
            entropy_coef=config.entropy_coef,
            clip_ratio=config.clip_ratio,
            value_coef=config.value_coef,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            update_epochs=config.update_epochs,
            minibatch_size=config.minibatch_size,
            max_grad_norm=config.max_grad_norm,
            device=config.device,
        )

        if agents is None:
            agents = [
                PPOAgent(agent_id=f"agent-0-{index}", config=replace(self.ppo_config))
                for index in range(config.population_size)
            ]

        self.population = PopulationManager(
            agents=agents,
            config=EvolutionConfig(
                elite_fraction=config.elite_fraction,
                mutation_scale=config.mutation_scale,
                evaluation_games=config.evaluation_games,
            ),
            seed=config.seed,
        )
        self.population.generation = population_generation

    def sample_matchup(self) -> tuple[PPOAgent, PPOAgent]:
        agents = self.population.agents
        if len(agents) == 1:
            return agents[0], agents[0]
        first = self.rng.choice(agents)
        second = self.rng.choice(agents)
        while second is first:
            second = self.rng.choice(agents)
        if self.rng.random() < 0.5:
            return first, second
        return second, first

    def play_episode(
        self,
        red_agent: PPOAgent,
        blue_agent: PPOAgent,
        *,
        deterministic: bool = False,
        collect_trajectories: bool = False,
        capture_frames: bool = False,
        title: str = "Hex self-play",
    ) -> dict[str, Any]:
        env = HexEnv(size=self.config.board_size)
        env.reset(starting_player=RED)
        agents = {RED: red_agent, BLUE: blue_agent}
        trajectories: dict[int, list[TrajectoryStep]] | None = None
        if collect_trajectories:
            trajectories = {
                RED: [],
                BLUE: [],
            }

        frames: list[str] = []
        if capture_frames:
            frames.append(
                build_game_frame(
                    title=title,
                    board=env.render(),
                    red_agent=red_agent.agent_id,
                    blue_agent=blue_agent.agent_id,
                    move_number=0,
                )
            )

        while True:
            player = env.board.current_player
            observation = env.observation(player)
            action_mask = env.legal_action_mask()
            action, log_prob, value = agents[player].act(
                observation,
                action_mask,
                deterministic=deterministic,
            )
            if trajectories is not None:
                trajectories[player].append(
                    TrajectoryStep(
                        observation=observation,
                        action_mask=action_mask,
                        action=action,
                        log_prob=log_prob,
                        value=value,
                    )
                )

            step = env.step(action)
            winner = step.info["winner"]
            if capture_frames:
                frames.append(
                    build_game_frame(
                        title=title,
                        board=env.render(),
                        red_agent=red_agent.agent_id,
                        blue_agent=blue_agent.agent_id,
                        move_number=env.board.move_count,
                        acting_player=PLAYER_NAMES[player],
                        action=format_coordinate(step.info["coord"]),
                        winner=PLAYER_NAMES[winner] if winner is not None else None,
                    )
                )

            if step.done:
                result: dict[str, Any] = {
                    "winner": int(step.info["winner"]),
                    "moves": env.board.move_count,
                }
                if trajectories is not None:
                    result["trajectories"] = trajectories
                if capture_frames:
                    result["frames"] = frames
                return result

    def play_match(
        self,
        red_agent: PPOAgent,
        blue_agent: PPOAgent,
        deterministic: bool = False,
    ) -> int:
        return int(
            self.play_episode(
                red_agent,
                blue_agent,
                deterministic=deterministic,
            )["winner"]
        )

    def train(
        self,
        *,
        history: list[dict[str, Any]] | None = None,
        visualize: bool = False,
        visualize_delay: float = 0.35,
        generation_callback: GenerationCallback | None = None,
    ) -> list[dict[str, Any]]:
        history = [] if history is None else list(history)
        final_generation = self.completed_generations + self.config.generations

        for generation in range(self.completed_generations + 1, final_generation + 1):
            accumulators = {
                agent.agent_id: RolloutAccumulator()
                for agent in self.population.agents
            }
            move_counts: list[int] = []
            red_wins = 0
            blue_wins = 0

            for game_index in range(self.config.games_per_generation):
                red_agent, blue_agent = self.sample_matchup()
                capture_frames = visualize and game_index == 0
                episode = self.play_episode(
                    red_agent,
                    blue_agent,
                    collect_trajectories=True,
                    capture_frames=capture_frames,
                    title=f"Generation {generation} example game",
                )

                if capture_frames:
                    animate_frames(episode["frames"], delay=visualize_delay)

                winner = episode["winner"]
                move_counts.append(int(episode["moves"]))

                if winner == RED:
                    red_wins += 1
                elif winner == BLUE:
                    blue_wins += 1

                trajectories = episode["trajectories"]
                red_reward = 1.0 if winner == RED else -1.0
                blue_reward = 1.0 if winner == BLUE else -1.0
                accumulators[red_agent.agent_id].add_episode(
                    trajectories[RED],
                    red_reward,
                    self.ppo_config.gamma,
                    self.ppo_config.gae_lambda,
                )
                accumulators[blue_agent.agent_id].add_episode(
                    trajectories[BLUE],
                    blue_reward,
                    self.ppo_config.gamma,
                    self.ppo_config.gae_lambda,
                )

            updates: dict[str, dict[str, float]] = {}
            for agent in self.population.agents:
                batch = accumulators[agent.agent_id].to_batch()
                metrics = agent.update(batch)
                if metrics:
                    updates[agent.agent_id] = metrics

            record: dict[str, Any] = {
                "generation": generation,
                "mean_moves": statistics.fmean(move_counts) if move_counts else 0.0,
                "red_win_rate": red_wins / max(1, self.config.games_per_generation),
                "blue_win_rate": blue_wins / max(1, self.config.games_per_generation),
                "updated_agents": len(updates),
            }

            if generation % self.config.evolution_interval == 0:
                ranked, scores = self.population.evolve(self.play_match)
                record["leaderboard"] = [
                    [agent.agent_id, scores[agent.agent_id]] for agent in ranked
                ]
                top_agent = ranked[0]
                record["best_agent"] = top_agent.agent_id
                record["best_fitness"] = scores[top_agent.agent_id]

            self.completed_generations = generation
            history.append(record)
            print(self.format_record(record))
            if generation_callback is not None:
                generation_callback(self, history)

        return history

    def rank_population(self) -> tuple[list[PPOAgent], dict[str, float]]:
        return self.population.evaluate(self.play_match)

    def showcase(self, *, delay: float = 0.35) -> dict[str, Any]:
        ranked, scores = self.rank_population()
        red_agent = ranked[0]
        blue_agent = ranked[1] if len(ranked) > 1 else ranked[0]
        episode = self.play_episode(
            red_agent,
            blue_agent,
            deterministic=True,
            capture_frames=True,
            title="Showcase game",
        )
        animate_frames(episode["frames"], delay=delay)
        return {
            "winner": episode["winner"],
            "red_agent": red_agent.agent_id,
            "blue_agent": blue_agent.agent_id,
            "scores": scores,
        }

    def export_state(self, run_id: str, history: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "completed_generations": self.completed_generations,
            "population_generation": self.population.generation,
            "trainer_config": asdict(self.config),
            "agents": [agent.to_payload() for agent in self.population.agents],
            "history": history,
        }

    @classmethod
    def from_state(
        cls,
        state: dict[str, Any],
        *,
        config_overrides: dict[str, Any] | None = None,
    ) -> tuple["PopulationTrainer", list[dict[str, Any]]]:
        config_data = dict(state["trainer_config"])
        if config_overrides:
            config_data.update(config_overrides)
        config = TrainerConfig(**config_data)
        agents = [
            PPOAgent.from_payload(agent_payload, device_override=config.device)
            for agent_payload in state["agents"]
        ]
        trainer = cls(
            config,
            agents=agents,
            population_generation=int(state.get("population_generation", 0)),
            completed_generations=int(state.get("completed_generations", 0)),
        )
        return trainer, list(state.get("history", []))

    @staticmethod
    def format_record(record: dict[str, Any]) -> str:
        line = (
            f"generation={record['generation']} "
            f"mean_moves={record['mean_moves']:.2f} "
            f"red_win_rate={record['red_win_rate']:.2%} "
            f"blue_win_rate={record['blue_win_rate']:.2%} "
            f"updated_agents={record['updated_agents']}"
        )
        if "best_agent" in record:
            line += (
                f" best_agent={record['best_agent']} "
                f"best_fitness={record['best_fitness']:.2f}"
            )
        return line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a population of Hex agents with PPO and evolutionary selection.",
    )
    parser.add_argument("--board-size", type=int, default=5)
    parser.add_argument("--population-size", type=int, default=6)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--games-per-generation", type=int, default=48)
    parser.add_argument("--evolution-interval", type=int, default=5)
    parser.add_argument("--evaluation-games", type=int, default=2)
    parser.add_argument("--elite-fraction", type=float, default=0.34)
    parser.add_argument("--mutation-scale", type=float, default=0.02)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = TrainerConfig(
        board_size=args.board_size,
        population_size=args.population_size,
        generations=args.generations,
        games_per_generation=args.games_per_generation,
        evolution_interval=args.evolution_interval,
        evaluation_games=args.evaluation_games,
        elite_fraction=args.elite_fraction,
        mutation_scale=args.mutation_scale,
        hidden_channels=args.hidden_channels,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        clip_ratio=args.clip_ratio,
        value_coef=args.value_coef,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        device=args.device,
    )

    try:
        trainer = PopulationTrainer(config)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error

    trainer.train()


if __name__ == "__main__":
    main()
