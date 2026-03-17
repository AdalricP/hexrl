from __future__ import annotations

import unittest

from hexgame.engine import BLUE, ONGOING, RED, BLUE_WIN, RED_WIN, HexBoard, format_coordinate
from hexgame.env import HexEnv


class HexBoardTests(unittest.TestCase):
    def test_neighbors_for_center_cell(self) -> None:
        board = HexBoard(size=3)
        expected = {
            (0, 1),
            (0, 2),
            (1, 0),
            (1, 2),
            (2, 0),
            (2, 1),
        }
        self.assertEqual(set(board.neighbors((1, 1))), expected)

    def test_coordinate_round_trip_supports_multi_letter_columns(self) -> None:
        board = HexBoard(size=30)
        cell = board.normalize_cell("AA2")
        self.assertEqual(cell, (1, 26))
        self.assertEqual(format_coordinate(cell), "AA2")

    def test_red_win_detection(self) -> None:
        board = HexBoard(size=3)
        board.apply_move("A1")
        board.apply_move("A2")
        board.apply_move("B1")
        board.apply_move("B2")
        board.apply_move("C1")
        self.assertTrue(board.has_won(RED))
        self.assertEqual(board.game_status(), RED_WIN)

    def test_blue_win_detection(self) -> None:
        board = HexBoard(size=3)
        board.apply_move("A1")
        board.apply_move("B1")
        board.apply_move("A2")
        board.apply_move("B2")
        board.apply_move("C1")
        board.apply_move("B3")
        self.assertTrue(board.has_won(BLUE))
        self.assertEqual(board.game_status(), BLUE_WIN)

    def test_overwrite_is_rejected(self) -> None:
        board = HexBoard(size=3)
        board.apply_move("A1")
        with self.assertRaises(ValueError):
            board.apply_move("A1")

    def test_status_is_ongoing_on_empty_board(self) -> None:
        board = HexBoard(size=3)
        self.assertEqual(board.game_status(), ONGOING)


class HexEnvTests(unittest.TestCase):
    def test_observation_shape_and_mask(self) -> None:
        env = HexEnv(size=3)
        observation = env.reset()
        self.assertEqual(observation.shape, (4, 3, 3))
        self.assertEqual(int(env.legal_action_mask().sum()), 9)

        step = env.step("A1")
        self.assertFalse(step.done)
        self.assertEqual(int(env.legal_action_mask().sum()), 8)

    def test_illegal_action_raises(self) -> None:
        env = HexEnv(size=3)
        env.reset()
        env.step("A1")
        with self.assertRaises(ValueError):
            env.step("A1")


if __name__ == "__main__":
    unittest.main()
