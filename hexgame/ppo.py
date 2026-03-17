from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math
import random
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ModuleNotFoundError:
    torch = None
    F = None
    nn = None


def require_torch() -> None:
    if torch is None or nn is None or F is None:
        raise RuntimeError(
            "PyTorch is required for PPO training. Use a Python 3.11 or 3.12 environment "
            "with a compatible torch build installed."
        )


@dataclass(slots=True)
class PPOConfig:
    board_size: int
    observation_channels: int = 4
    hidden_channels: int = 64
    hidden_dim: int = 256
    learning_rate: float = 3e-4
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    gamma: float = 0.99
    gae_lambda: float = 0.95
    update_epochs: int = 4
    minibatch_size: int = 256
    max_grad_norm: float = 0.5
    device: str = "cpu"


@dataclass(slots=True)
class TrajectoryStep:
    observation: np.ndarray
    action_mask: np.ndarray
    action: int
    log_prob: float
    value: float


@dataclass(slots=True)
class RolloutBatch:
    observations: np.ndarray
    action_masks: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    returns: np.ndarray
    advantages: np.ndarray

    def __len__(self) -> int:
        return int(self.actions.shape[0])


class RolloutAccumulator:
    def __init__(self) -> None:
        self._observations: list[np.ndarray] = []
        self._action_masks: list[np.ndarray] = []
        self._actions: list[int] = []
        self._log_probs: list[float] = []
        self._returns: list[float] = []
        self._advantages: list[float] = []

    def add_episode(
        self,
        steps: list[TrajectoryStep],
        final_reward: float,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        if not steps:
            return

        rewards = np.zeros(len(steps), dtype=np.float32)
        rewards[-1] = np.float32(final_reward)
        values = np.array([step.value for step in steps] + [0.0], dtype=np.float32)
        advantages = np.zeros(len(steps), dtype=np.float32)

        gae = 0.0
        for index in range(len(steps) - 1, -1, -1):
            delta = rewards[index] + gamma * values[index + 1] - values[index]
            gae = delta + gamma * gae_lambda * gae
            advantages[index] = gae
        returns = advantages + values[:-1]

        for step, advantage, discounted_return in zip(
            steps,
            advantages,
            returns,
            strict=True,
        ):
            self._observations.append(step.observation.astype(np.float32, copy=False))
            self._action_masks.append(step.action_mask.astype(np.float32, copy=False))
            self._actions.append(step.action)
            self._log_probs.append(step.log_prob)
            self._advantages.append(float(advantage))
            self._returns.append(float(discounted_return))

    def to_batch(self) -> RolloutBatch | None:
        if not self._actions:
            return None
        return RolloutBatch(
            observations=np.stack(self._observations, axis=0),
            action_masks=np.stack(self._action_masks, axis=0),
            actions=np.asarray(self._actions, dtype=np.int64),
            log_probs=np.asarray(self._log_probs, dtype=np.float32),
            returns=np.asarray(self._returns, dtype=np.float32),
            advantages=np.asarray(self._advantages, dtype=np.float32),
        )


_BaseModule = nn.Module if nn is not None else object


class HexPolicyNetwork(_BaseModule):
    def __init__(self, config: PPOConfig) -> None:
        require_torch()
        super().__init__()
        self.board_size = config.board_size
        flattened_size = config.hidden_channels * config.board_size * config.board_size
        self.encoder = nn.Sequential(
            nn.Conv2d(config.observation_channels, config.hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(config.hidden_channels, config.hidden_channels, 3, padding=1),
            nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.board_size * config.board_size),
        )
        self.value_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(self, observation: Any) -> tuple[Any, Any]:
        encoded = self.encoder(observation)
        logits = self.policy_head(encoded)
        value = self.value_head(encoded).squeeze(-1)
        return logits, value


class PPOAgent:
    def __init__(self, agent_id: str, config: PPOConfig) -> None:
        require_torch()
        self.agent_id = agent_id
        self.config = config
        self.device = torch.device(config.device)
        self.model = HexPolicyNetwork(config).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
        )
        self.fitness = 0.0

    def _masked_logits(self, logits: Any, action_mask: Any) -> Any:
        invalid_actions = action_mask <= 0
        return logits.masked_fill(invalid_actions, -1e9)

    def act(
        self,
        observation: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        require_torch()
        self.model.eval()
        with torch.no_grad():
            observation_tensor = torch.as_tensor(
                observation,
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
            action_mask_tensor = torch.as_tensor(
                action_mask,
                dtype=torch.bool,
                device=self.device,
            ).unsqueeze(0)
            logits, value = self.model(observation_tensor)
            masked_logits = self._masked_logits(logits, action_mask_tensor)
            distribution = torch.distributions.Categorical(logits=masked_logits)
            if deterministic:
                action = torch.argmax(masked_logits, dim=-1)
            else:
                action = distribution.sample()
            log_prob = distribution.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def update(self, batch: RolloutBatch | None) -> dict[str, float]:
        require_torch()
        if batch is None or len(batch) == 0:
            return {}

        self.model.train()

        observations = torch.as_tensor(
            batch.observations,
            dtype=torch.float32,
            device=self.device,
        )
        action_masks = torch.as_tensor(
            batch.action_masks,
            dtype=torch.bool,
            device=self.device,
        )
        actions = torch.as_tensor(batch.actions, dtype=torch.long, device=self.device)
        old_log_probs = torch.as_tensor(
            batch.log_probs,
            dtype=torch.float32,
            device=self.device,
        )
        returns = torch.as_tensor(batch.returns, dtype=torch.float32, device=self.device)
        advantages = torch.as_tensor(
            batch.advantages,
            dtype=torch.float32,
            device=self.device,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        metrics = {
            "loss": 0.0,
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
        }
        updates = 0

        for _ in range(self.config.update_epochs):
            permutation = torch.randperm(len(batch), device=self.device)
            for start in range(0, len(batch), self.config.minibatch_size):
                batch_indices = permutation[start : start + self.config.minibatch_size]
                logits, values = self.model(observations[batch_indices])
                masked_logits = self._masked_logits(logits, action_masks[batch_indices])
                distribution = torch.distributions.Categorical(logits=masked_logits)
                new_log_probs = distribution.log_prob(actions[batch_indices])
                ratios = torch.exp(new_log_probs - old_log_probs[batch_indices])

                sampled_advantages = advantages[batch_indices]
                unclipped = ratios * sampled_advantages
                clipped = torch.clamp(
                    ratios,
                    1.0 - self.config.clip_ratio,
                    1.0 + self.config.clip_ratio,
                ) * sampled_advantages
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = F.mse_loss(values, returns[batch_indices])
                entropy = distribution.entropy().mean()
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )
                self.optimizer.step()

                metrics["loss"] += float(loss.item())
                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy.item())
                updates += 1

        if updates == 0:
            return {}
        return {name: value / updates for name, value in metrics.items()}

    def clone(self, agent_id: str) -> "PPOAgent":
        require_torch()
        cloned = PPOAgent(agent_id=agent_id, config=replace(self.config))
        cloned.model.load_state_dict(deepcopy(self.model.state_dict()))
        cloned.optimizer.load_state_dict(deepcopy(self.optimizer.state_dict()))
        cloned.fitness = self.fitness
        return cloned

    def to_payload(self) -> dict[str, Any]:
        require_torch()
        return {
            "agent_id": self.agent_id,
            "config": asdict(self.config),
            "model_state": deepcopy(self.model.state_dict()),
            "optimizer_state": deepcopy(self.optimizer.state_dict()),
            "fitness": self.fitness,
        }

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any],
        *,
        device_override: str | None = None,
    ) -> "PPOAgent":
        require_torch()
        config_data = dict(payload["config"])
        if device_override is not None:
            config_data["device"] = device_override
        agent = cls(agent_id=payload["agent_id"], config=PPOConfig(**config_data))
        agent.model.load_state_dict(payload["model_state"])
        optimizer_state = payload.get("optimizer_state")
        if optimizer_state is not None:
            agent.optimizer.load_state_dict(optimizer_state)
        agent.fitness = float(payload.get("fitness", 0.0))
        return agent

    def mutate(self, mutation_scale: float, rng: random.Random) -> None:
        require_torch()
        with torch.no_grad():
            for parameter in self.model.parameters():
                if parameter.numel() == 0:
                    continue
                parameter.add_(
                    torch.randn_like(parameter, device=parameter.device) * mutation_scale
                )

        self.config.learning_rate = float(
            min(
                5e-3,
                max(1e-5, self.config.learning_rate * math.exp(rng.normalvariate(0.0, 0.05))),
            )
        )
        self.config.entropy_coef = float(
            min(
                0.1,
                max(1e-4, self.config.entropy_coef * math.exp(rng.normalvariate(0.0, 0.05))),
            )
        )
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
        )

    def save(self, path: str) -> None:
        require_torch()
        torch.save(self.to_payload(), path)
