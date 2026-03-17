from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine import BLUE, EMPTY, RED, HexBoard


@dataclass(slots=True)
class StepResult:
    observation: np.ndarray
    reward: float
    done: bool
    info: dict[str, object]


class HexEnv:
    def __init__(self, size: int = 7) -> None:
        self.size = size
        self.board = HexBoard(size=size)

    @property
    def action_size(self) -> int:
        return self.size * self.size

    def reset(self, starting_player: int = RED) -> np.ndarray:
        self.board = HexBoard(size=self.size, current_player=starting_player)
        return self.observation()

    def action_to_coord(self, action: int) -> tuple[int, int]:
        if not (0 <= action < self.action_size):
            raise ValueError(f"Action {action} is outside valid range.")
        return divmod(action, self.size)

    def coord_to_action(self, cell: tuple[int, int] | str) -> int:
        row, col = self.board.normalize_cell(cell)
        return row * self.size + col

    def parse_action(self, action: int | tuple[int, int] | str) -> tuple[int, int]:
        if isinstance(action, int):
            return self.action_to_coord(action)
        return self.board.normalize_cell(action)

    def legal_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_size, dtype=np.float32)
        for row, col in self.board.legal_moves():
            mask[self.coord_to_action((row, col))] = 1.0
        return mask

    def observation(self, player: int | None = None) -> np.ndarray:
        observing_player = self.board.current_player if player is None else player
        opponent = BLUE if observing_player == RED else RED

        own = np.zeros((self.size, self.size), dtype=np.float32)
        enemy = np.zeros((self.size, self.size), dtype=np.float32)
        for row in range(self.size):
            for col in range(self.size):
                value = self.board.value_at((row, col))
                if value == observing_player:
                    own[row, col] = 1.0
                elif value == opponent:
                    enemy[row, col] = 1.0

        role_plane = np.full(
            (self.size, self.size),
            1.0 if observing_player == RED else 0.0,
            dtype=np.float32,
        )
        legal_plane = self.legal_action_mask().reshape(self.size, self.size)
        return np.stack((own, enemy, role_plane, legal_plane), axis=0)

    def step(self, action: int | tuple[int, int] | str) -> StepResult:
        coord = self.parse_action(action)
        acting_player = self.board.current_player
        self.board.apply_move(coord, acting_player)
        done = self.board.winner is not None
        reward = 1.0 if done and self.board.winner == acting_player else 0.0
        info = {
            "winner": self.board.winner,
            "acted_player": acting_player,
            "coord": coord,
        }
        return StepResult(
            observation=self.observation(),
            reward=reward,
            done=done,
            info=info,
        )

    def render(self) -> str:
        return self.board.render_ascii()
