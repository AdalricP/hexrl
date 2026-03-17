from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
from typing import Any

try:
    import torch
except ModuleNotFoundError:
    torch = None

from .ppo import require_torch

CHECKPOINT_FILE = "checkpoint.pt"
HISTORY_FILE = "history.json"
METADATA_FILE = "metadata.json"


def runs_root(root: str | Path) -> Path:
    return Path(root) / ".runs"


def run_directory(root: str | Path, run_id: str) -> Path:
    return runs_root(root) / f"run-{run_id}"


def generate_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{timestamp}-{secrets.token_hex(2)}"


def create_run_directory(root: str | Path, run_id: str | None = None) -> tuple[str, Path]:
    root_path = runs_root(root)
    root_path.mkdir(parents=True, exist_ok=True)

    if run_id is None:
        while True:
            candidate = generate_run_id()
            candidate_path = run_directory(root, candidate)
            if not candidate_path.exists():
                run_id = candidate
                run_path = candidate_path
                break
    else:
        run_path = run_directory(root, run_id)
        if run_path.exists():
            raise FileExistsError(f"Run directory already exists: {run_path}")

    run_path.mkdir(parents=True, exist_ok=False)
    return run_id, run_path


def resolve_run_directory(root: str | Path, run_id: str) -> Path:
    run_path = run_directory(root, run_id)
    if not run_path.exists():
        raise FileNotFoundError(f"Run {run_id!r} does not exist under {runs_root(root)}.")
    return run_path


def save_run_state(run_path: str | Path, state: dict[str, Any]) -> None:
    require_torch()
    if torch is None:
        raise RuntimeError("PyTorch is required to save run state.")

    run_dir = Path(run_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, run_dir / CHECKPOINT_FILE)

    history = state.get("history", [])
    (run_dir / HISTORY_FILE).write_text(json.dumps(history, indent=2) + "\n")
    (run_dir / METADATA_FILE).write_text(
        json.dumps(_metadata_from_state(state), indent=2) + "\n"
    )


def load_run_state(run_path: str | Path, device: str = "cpu") -> dict[str, Any]:
    require_torch()
    if torch is None:
        raise RuntimeError("PyTorch is required to load run state.")

    checkpoint_path = Path(run_path) / CHECKPOINT_FILE
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}.")
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def _metadata_from_state(state: dict[str, Any]) -> dict[str, Any]:
    history = state.get("history", [])
    latest = history[-1] if history else {}
    return {
        "run_id": state.get("run_id"),
        "completed_generations": state.get("completed_generations", 0),
        "population_generation": state.get("population_generation", 0),
        "last_updated_utc": datetime.now(timezone.utc).isoformat(),
        "best_agent": latest.get("best_agent"),
        "best_fitness": latest.get("best_fitness"),
        "trainer_config": state.get("trainer_config", {}),
    }
