"""Linear Q-learning agent with epsilon decay from 1.0 to 0.10."""

from __future__ import annotations

import random
from typing import List, Optional, Sequence

from cml.sensors import NUM_FEATURES

NUM_ACTIONS = 4


class LinearQAgent:
    """Linear Q-learning agent: Q(s, a) = w_a^T phi(s)."""

    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        num_actions: int = NUM_ACTIONS,
        alpha: float = 0.02,
        alpha_min: float = 0.002,
        alpha_decay: float = 1.0,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.10,
        epsilon_decay: float = 0.96,
        rng_seed: int = 0,
        initial_weights: Optional[List[List[float]]] = None,
    ):
        self.num_features = num_features
        self.num_actions = num_actions
        self.alpha = alpha
        self.alpha_min = alpha_min
        self.alpha_decay = alpha_decay
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self.rng = random.Random(rng_seed)

        if initial_weights is not None:
            self.weights = [list(row) for row in initial_weights]
        else:
            self.weights = [[0.0] * num_features for _ in range(num_actions)]

    def clone_weights(self) -> List[List[float]]:
        return [list(row) for row in self.weights]

    def q_values(self, features: Sequence[float]) -> List[float]:
        out: List[float] = []
        for a in range(self.num_actions):
            w = self.weights[a]
            out.append(sum(wi * fi for wi, fi in zip(w, features)))
        return out

    def select_action(self, features: Sequence[float], explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.num_actions)
        qs = self.q_values(features)
        max_q = max(qs)
        best = [a for a, q in enumerate(qs) if q >= max_q - 1e-12]
        return self.rng.choice(best)

    def update(
        self,
        features: Sequence[float],
        action: int,
        reward: float,
        next_features: Sequence[float],
        done: bool,
    ) -> float:
        """Perform one linear Q-learning TD update and return TD error."""
        qs_now = self.q_values(features)
        q_sa = qs_now[action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * max(self.q_values(next_features))
        td_error = target - q_sa
        # Clip TD error for linear function approximation stability
        if td_error > 10.0:
            td_error = 10.0
        elif td_error < -10.0:
            td_error = -10.0

        step = self.alpha * td_error
        w = self.weights[action]
        for i, fi in enumerate(features):
            if fi != 0.0:
                w[i] += step * fi
        return td_error

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def decay_alpha(self) -> None:
        if self.alpha_decay < 1.0:
            self.alpha = max(self.alpha_min, self.alpha * self.alpha_decay)

    def reset_epsilon(self) -> None:
        self.epsilon = self.epsilon_start

