from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable

from .engine import BLUE, RED
from .ppo import PPOAgent

MatchFn = Callable[[PPOAgent, PPOAgent, bool], int]


@dataclass(slots=True)
class EvolutionConfig:
    elite_fraction: float = 0.34
    mutation_scale: float = 0.02
    evaluation_games: int = 2


class PopulationManager:
    def __init__(
        self,
        agents: list[PPOAgent],
        config: EvolutionConfig,
        seed: int = 0,
    ) -> None:
        self.agents = list(agents)
        self.config = config
        self.rng = random.Random(seed)
        self.generation = 0

    def _apply_score(
        self,
        scores: dict[str, float],
        red_agent: PPOAgent,
        blue_agent: PPOAgent,
        winner: int,
    ) -> None:
        if winner == RED:
            scores[red_agent.agent_id] += 1.0
            scores[blue_agent.agent_id] -= 1.0
        elif winner == BLUE:
            scores[red_agent.agent_id] -= 1.0
            scores[blue_agent.agent_id] += 1.0

    def evaluate(
        self,
        play_match: MatchFn,
    ) -> tuple[list[PPOAgent], dict[str, float]]:
        scores = {agent.agent_id: 0.0 for agent in self.agents}
        if len(self.agents) == 1:
            self.agents[0].fitness = 0.0
            return self.agents[:], scores

        for index, red_agent in enumerate(self.agents):
            for blue_agent in self.agents[index + 1 :]:
                for _ in range(self.config.evaluation_games):
                    winner = play_match(red_agent, blue_agent, True)
                    self._apply_score(scores, red_agent, blue_agent, winner)
                    winner = play_match(blue_agent, red_agent, True)
                    self._apply_score(scores, blue_agent, red_agent, winner)

        ranked = sorted(
            self.agents,
            key=lambda agent: (scores[agent.agent_id], agent.agent_id),
            reverse=True,
        )
        for agent in ranked:
            agent.fitness = scores[agent.agent_id]
        return ranked, scores

    def evolve(
        self,
        play_match: MatchFn,
    ) -> tuple[list[PPOAgent], dict[str, float]]:
        ranked, scores = self.evaluate(play_match)
        elite_count = max(1, math.ceil(len(ranked) * self.config.elite_fraction))
        elites = ranked[:elite_count]

        next_population = elites[:]
        while len(next_population) < len(ranked):
            parent = self.rng.choice(elites)
            child = parent.clone(f"agent-{self.generation + 1}-{len(next_population)}")
            child.mutate(self.config.mutation_scale, self.rng)
            next_population.append(child)

        self.generation += 1
        self.agents = next_population
        return ranked, scores
