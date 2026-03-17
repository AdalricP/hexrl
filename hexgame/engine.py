from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import re

EMPTY = 0
RED = 1
BLUE = 2

ONGOING = "ONGOING"
RED_WIN = "RED_WIN"
BLUE_WIN = "BLUE_WIN"

PLAYER_NAMES = {
    EMPTY: "EMPTY",
    RED: "RED",
    BLUE: "BLUE",
}

Coord = tuple[int, int]

_NEIGHBOR_DELTAS = (
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
)

_COORD_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


def other_player(player: int) -> int:
    if player == RED:
        return BLUE
    if player == BLUE:
        return RED
    raise ValueError(f"Unknown player: {player}")


def column_label(col: int) -> str:
    if col < 0:
        raise ValueError("Column index must be non-negative.")
    label = []
    value = col + 1
    while value > 0:
        value, remainder = divmod(value - 1, 26)
        label.append(chr(ord("A") + remainder))
    return "".join(reversed(label))


def column_index(label: str) -> int:
    if not label or not label.isalpha():
        raise ValueError(f"Invalid column label: {label!r}")
    value = 0
    for char in label.upper():
        value = value * 26 + (ord(char) - ord("A") + 1)
    return value - 1


def parse_coordinate(coordinate: str) -> Coord:
    match = _COORD_RE.match(coordinate.strip())
    if match is None:
        raise ValueError(f"Invalid coordinate: {coordinate!r}")
    col_label, row_label = match.groups()
    row = int(row_label) - 1
    col = column_index(col_label)
    return row, col


def format_coordinate(cell: Coord) -> str:
    row, col = cell
    if row < 0 or col < 0:
        raise ValueError(f"Cell must be non-negative, got {cell}.")
    return f"{column_label(col)}{row + 1}"


def neighbors(size: int, cell: Coord) -> list[Coord]:
    row, col = cell
    adjacent: list[Coord] = []
    for row_delta, col_delta in _NEIGHBOR_DELTAS:
        next_row = row + row_delta
        next_col = col + col_delta
        if 0 <= next_row < size and 0 <= next_col < size:
            adjacent.append((next_row, next_col))
    return adjacent


@dataclass(slots=True)
class HexBoard:
    size: int
    cells: list[int] = field(default_factory=list)
    current_player: int = RED
    winner: int | None = None
    move_count: int = 0

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError("Hex requires a board size of at least 2.")
        if not self.cells:
            self.cells = [EMPTY] * (self.size * self.size)
        elif len(self.cells) != self.size * self.size:
            raise ValueError("Board cell storage must match size * size.")
        else:
            self.cells = list(self.cells)
        if self.move_count == 0:
            self.move_count = sum(1 for value in self.cells if value != EMPTY)
        if self.winner is None and self.move_count:
            if has_won(self, RED):
                self.winner = RED
            elif has_won(self, BLUE):
                self.winner = BLUE

    def copy(self) -> "HexBoard":
        return HexBoard(
            size=self.size,
            cells=self.cells.copy(),
            current_player=self.current_player,
            winner=self.winner,
            move_count=self.move_count,
        )

    def normalize_cell(self, cell: Coord | str) -> Coord:
        if isinstance(cell, str):
            cell = parse_coordinate(cell)
        row, col = cell
        if not (0 <= row < self.size and 0 <= col < self.size):
            raise ValueError(f"Cell {cell!r} is outside a {self.size}x{self.size} board.")
        return row, col

    def index(self, cell: Coord | str) -> int:
        row, col = self.normalize_cell(cell)
        return row * self.size + col

    def value_at(self, cell: Coord | str) -> int:
        return self.cells[self.index(cell)]

    def set_value(self, cell: Coord | str, value: int) -> None:
        self.cells[self.index(cell)] = value

    def neighbors(self, cell: Coord | str) -> list[Coord]:
        return neighbors(self.size, self.normalize_cell(cell))

    def is_legal_move(self, cell: Coord | str) -> bool:
        return self.value_at(cell) == EMPTY

    def legal_moves(self) -> list[Coord]:
        return [
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
            if self.value_at((row, col)) == EMPTY
        ]

    def apply_move(self, cell: Coord | str, player: int | None = None) -> "HexBoard":
        if self.winner is not None:
            raise ValueError("Game is already finished.")
        acting_player = self.current_player if player is None else player
        if acting_player != self.current_player:
            raise ValueError(
                f"It is {PLAYER_NAMES[self.current_player]}'s turn, not {PLAYER_NAMES[acting_player]}."
            )
        if acting_player not in (RED, BLUE):
            raise ValueError(f"Unknown player: {acting_player}")
        normalized = self.normalize_cell(cell)
        if not self.is_legal_move(normalized):
            raise ValueError(f"Cell {format_coordinate(normalized)} is already occupied.")

        self.set_value(normalized, acting_player)
        self.move_count += 1

        if self.has_won(acting_player):
            self.winner = acting_player
        else:
            self.current_player = other_player(acting_player)
        return self

    def has_won(self, player: int) -> bool:
        return has_won(self, player)

    def game_status(self) -> str:
        return game_status(self)

    def matrix(self) -> list[list[int]]:
        return [
            self.cells[row * self.size : (row + 1) * self.size]
            for row in range(self.size)
        ]

    def coordinate(self, cell: Coord) -> str:
        self.normalize_cell(cell)
        return format_coordinate(cell)

    def render_ascii(self) -> str:
        header = " ".join(column_label(col) for col in range(self.size))
        lines = [f"    BLUE", f"    {header}"]
        row_width = len(str(self.size))
        symbols = {EMPTY: ".", RED: "R", BLUE: "B"}
        for row in range(self.size):
            indent = " " * row
            row_label = str(row + 1).rjust(row_width)
            cell_values = " ".join(
                symbols[self.value_at((row, col))] for col in range(self.size)
            )
            edge_prefix = "RED " if row == 0 else "    "
            edge_suffix = " RED" if row == self.size - 1 else ""
            lines.append(f"{indent}{edge_prefix}{row_label} {cell_values}{edge_suffix}")
        lines.append(f"{' ' * (self.size + 4)}BLUE")
        return "\n".join(lines)


def is_legal_move(board: HexBoard, cell: Coord | str) -> bool:
    return board.is_legal_move(cell)


def legal_moves(board: HexBoard) -> list[Coord]:
    return board.legal_moves()


def apply_move(board: HexBoard, player: int, cell: Coord | str) -> HexBoard:
    return board.apply_move(cell, player)


def _starting_cells(board: HexBoard, player: int) -> list[Coord]:
    if player == RED:
        return [
            (row, 0)
            for row in range(board.size)
            if board.value_at((row, 0)) == RED
        ]
    if player == BLUE:
        return [
            (0, col)
            for col in range(board.size)
            if board.value_at((0, col)) == BLUE
        ]
    raise ValueError(f"Unknown player: {player}")


def _is_goal_cell(board: HexBoard, player: int, cell: Coord) -> bool:
    row, col = cell
    if player == RED:
        return col == board.size - 1
    if player == BLUE:
        return row == board.size - 1
    raise ValueError(f"Unknown player: {player}")


def has_won(board: HexBoard, player: int) -> bool:
    queue = deque(_starting_cells(board, player))
    if not queue:
        return False

    visited = set(queue)
    while queue:
        cell = queue.popleft()
        if _is_goal_cell(board, player, cell):
            return True
        for adjacent in board.neighbors(cell):
            if adjacent in visited:
                continue
            if board.value_at(adjacent) != player:
                continue
            visited.add(adjacent)
            queue.append(adjacent)
    return False


def game_status(board: HexBoard) -> str:
    if board.winner == RED or has_won(board, RED):
        return RED_WIN
    if board.winner == BLUE or has_won(board, BLUE):
        return BLUE_WIN
    return ONGOING
