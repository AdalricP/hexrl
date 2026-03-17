from __future__ import annotations

import sys
import time


def build_game_frame(
    *,
    title: str,
    board: str,
    red_agent: str,
    blue_agent: str,
    move_number: int,
    acting_player: str | None = None,
    action: str | None = None,
    winner: str | None = None,
) -> str:
    lines = [
        title,
        f"RED={red_agent} | BLUE={blue_agent}",
    ]
    if acting_player is None:
        lines.append(f"move={move_number} | opening position")
    else:
        status = f"move={move_number} | {acting_player} played {action}"
        if winner is not None:
            status += f" | winner={winner}"
        lines.append(status)
    lines.extend(("", board))
    return "\n".join(lines)


def animate_frames(frames: list[str], delay: float = 0.35) -> None:
    for frame in frames:
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.write(frame)
        sys.stdout.write("\n")
        sys.stdout.flush()
        time.sleep(delay)
