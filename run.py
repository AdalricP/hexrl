from __future__ import annotations

import argparse
from dataclasses import asdict, fields
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
IMMUTABLE_CONTINUE_FIELDS = {
    "board_size",
    "population_size",
    "hidden_channels",
    "hidden_dim",
}


def ensure_runtime() -> None:
    if not VENV_PYTHON.exists():
        python_bin = find_supported_python()
        subprocess.run([python_bin, "-m", "venv", str(VENV_DIR)], check=True, cwd=ROOT_DIR)

    has_runtime = subprocess.run(
        [str(VENV_PYTHON), "-c", "import torch, hexgame"],
        cwd=ROOT_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if has_runtime.returncode != 0:
        subprocess.run(
            [str(VENV_PYTHON), "-m", "pip", "install", "-e", str(ROOT_DIR), "torch"],
            check=True,
            cwd=ROOT_DIR,
        )

    if Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        os.execv(
            str(VENV_PYTHON),
            [str(VENV_PYTHON), str(ROOT_DIR / "run.py"), *sys.argv[1:]],
        )


def find_supported_python() -> str:
    for candidate in ("python3.11", "python3.12"):
        resolved = shutil.which(candidate)
        if resolved is not None:
            return resolved
    raise SystemExit("Python 3.11 or 3.12 is required to bootstrap this project.")


ensure_runtime()

from hexgame.engine import PLAYER_NAMES  # noqa: E402
from hexgame.storage import (  # noqa: E402
    create_run_directory,
    load_run_state,
    resolve_run_directory,
    save_run_state,
)
from hexgame.train import PopulationTrainer, TrainerConfig  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run, continue, and visualize Hex PPO plus evolution training.",
    )
    parser.add_argument("--continue", dest="continue_run_id")
    parser.add_argument("--showcase", dest="showcase_run_id")
    parser.add_argument("--viz", action="store_true")
    parser.add_argument("--viz-delay", type=float, default=0.35)
    parser.add_argument("--export-model")

    defaults = TrainerConfig()
    for field_info in fields(TrainerConfig):
        default_value = getattr(defaults, field_info.name)
        parser.add_argument(
            f"--{field_info.name.replace('_', '-')}",
            dest=field_info.name,
            type=type(default_value),
            default=None,
        )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.continue_run_id and args.showcase_run_id:
        raise SystemExit("Use either --continue <runID> or --showcase <runID>, not both.")

    config_overrides = trainer_overrides_from_args(args)

    if args.showcase_run_id:
        run_dir, run_id, trainer, _ = load_existing_run(args.showcase_run_id, config_overrides)
        result = trainer.showcase(delay=args.viz_delay)
        print(
            f"showcase run={run_id} red={result['red_agent']} blue={result['blue_agent']} "
            f"winner={PLAYER_NAMES[result['winner']]}"
        )
        print(f"loaded from {run_dir}")
        return

    if args.continue_run_id:
        run_dir, run_id, trainer, history = load_existing_run(
            args.continue_run_id,
            config_overrides,
        )
        print(
            f"Continuing run {run_id} from generation {trainer.completed_generations}."
        )
    else:
        run_id, run_dir = create_run_directory(ROOT_DIR)
        trainer = PopulationTrainer(config_from_overrides(config_overrides))
        history: list[dict[str, object]] = []
        save_run_state(run_dir, trainer.export_state(run_id, history))
        print(f"Started run {run_id}.")

    def save_checkpoint(current_trainer: PopulationTrainer, current_history: list[dict[str, object]]) -> None:
        save_run_state(run_dir, current_trainer.export_state(run_id, current_history))

    try:
        history = trainer.train(
            history=history,
            visualize=args.viz,
            visualize_delay=args.viz_delay,
            generation_callback=save_checkpoint,
        )
    except KeyboardInterrupt:
        save_checkpoint(trainer, history)
        print(f"\nInterrupted. Checkpoint saved to {run_dir}.")
        return

    save_checkpoint(trainer, history)
    if args.export_model:
        export_best_agent(
            trainer=trainer,
            run_id=run_id,
            export_path=Path(args.export_model),
        )
    print(f"Saved run to {run_dir}.")
    print(f"Continue with: python run.py --continue {run_id}")
    print(f"Showcase with: python run.py --showcase {run_id}")


def trainer_overrides_from_args(args: argparse.Namespace) -> dict[str, object]:
    overrides: dict[str, object] = {}
    for field_info in fields(TrainerConfig):
        value = getattr(args, field_info.name)
        if value is not None:
            overrides[field_info.name] = value
    return overrides


def config_from_overrides(overrides: dict[str, object]) -> TrainerConfig:
    data = asdict(TrainerConfig())
    data.update(overrides)
    return TrainerConfig(**data)


def load_existing_run(
    run_id: str,
    config_overrides: dict[str, object],
) -> tuple[Path, str, PopulationTrainer, list[dict[str, object]]]:
    device = str(config_overrides.get("device", "cpu"))
    run_dir = resolve_run_directory(ROOT_DIR, run_id)
    state = load_run_state(run_dir, device=device)
    saved_config = dict(state["trainer_config"])

    for field_name in IMMUTABLE_CONTINUE_FIELDS:
        if field_name in config_overrides and config_overrides[field_name] != saved_config[field_name]:
            flag_name = field_name.replace("_", "-")
            raise SystemExit(f"--{flag_name} cannot be changed when continuing a saved run.")

    trainer, history = PopulationTrainer.from_state(
        state,
        config_overrides=config_overrides,
    )
    saved_run_id = str(state.get("run_id", run_id))
    return run_dir, saved_run_id, trainer, history


def export_best_agent(
    *,
    trainer: PopulationTrainer,
    run_id: str,
    export_path: Path,
) -> None:
    ranked, scores = trainer.rank_population()
    best_agent = ranked[0]
    export_path.parent.mkdir(parents=True, exist_ok=True)
    best_agent.save(str(export_path))

    metadata = {
        "run_id": run_id,
        "agent_id": best_agent.agent_id,
        "fitness": scores[best_agent.agent_id],
        "completed_generations": trainer.completed_generations,
        "trainer_config": asdict(trainer.config),
    }
    metadata_path = export_path.with_name(export_path.name + ".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Exported best agent to {export_path}")


if __name__ == "__main__":
    main()
