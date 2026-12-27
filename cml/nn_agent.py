"""Pure-Python 2-layer MLP Neural Q-Learning agent with experience replay."""

from __future__ import annotations

from collections import deque
import math
import random
from typing import Deque, List, Optional, Sequence, Tuple

from cml.sensors import NUM_FEATURES

NUM_ACTIONS = 4


class NeuralQAgent:
    """2-layer MLP Q-network: input(62) -> hidden(32, ReLU) -> output(4, linear)."""

    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        hidden_size: int = 32,
        num_actions: int = NUM_ACTIONS,
        alpha: float = 0.005,
        gamma: float = 0.95,
        epsilon_start: float = 0.35,
        epsilon_min: float = 0.10,
        epsilon_decay: float = 0.92,
        replay_capacity: int = 2000,
        batch_size: int = 16,
        rng_seed: int = 0,
        initial_weights: Optional[dict] = None,
    ):
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.num_actions = num_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self.batch_size = batch_size
        self.rng = random.Random(rng_seed)
        self.replay: Deque[Tuple[List[float], int, float, List[float], bool]] = deque(
            maxlen=replay_capacity
        )

        if initial_weights is not None:
            self.w1: List[List[float]] = [list(r) for r in initial_weights["w1"]]
            self.b1: List[float] = list(initial_weights["b1"])
            self.w2: List[List[float]] = [list(r) for r in initial_weights["w2"]]
            self.b2: List[float] = list(initial_weights["b2"])
        else:
            # He initialization for ReLU hidden layer, small Xavier for output
            s1 = math.sqrt(2.0 / max(1, num_features))
            s2 = math.sqrt(1.0 / max(1, hidden_size))
            self.w1 = [
                [self.rng.gauss(0.0, s1) for _ in range(num_features)]
                for _ in range(hidden_size)
            ]
            self.b1 = [0.0] * hidden_size
            self.w2 = [
                [self.rng.gauss(0.0, s2) for _ in range(hidden_size)]
                for _ in range(num_actions)
            ]
            self.b2 = [0.0] * num_actions

    def clone_weights(self) -> dict:
        return {
            "w1": [list(r) for r in self.w1],
            "b1": list(self.b1),
            "w2": [list(r) for r in self.w2],
            "b2": list(self.b2),
        }

    def _forward(self, features: Sequence[float]) -> Tuple[List[float], List[float]]:
        """Return (hidden_activations, q_values)."""
        h: List[float] = []
        for j in range(self.hidden_size):
            wj = self.w1[j]
            z = self.b1[j] + sum(wj[i] * features[i] for i in range(self.num_features))
            h.append(z if z > 0.0 else 0.0)

        qs: List[float] = []
        for a in range(self.num_actions):
            wa = self.w2[a]
            qs.append(self.b2[a] + sum(wa[j] * h[j] for j in range(self.hidden_size)))
        return h, qs

    def q_values(self, features: Sequence[float]) -> List[float]:
        _, qs = self._forward(features)
        return qs

    def select_action(self, features: Sequence[float], explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(self.num_actions)
        qs = self.q_values(features)
        mx = max(qs)
        best = [a for a, q in enumerate(qs) if q >= mx - 1e-12]
        return self.rng.choice(best)

    def _train_step(
        self,
        features: Sequence[float],
        action: int,
        reward: float,
        next_features: Sequence[float],
        done: bool,
    ) -> float:
        h, qs_now = self._forward(features)
        q_sa = qs_now[action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * max(self.q_values(next_features))

        td_error = target - q_sa
        if td_error > 5.0:
            td_error = 5.0
        elif td_error < -5.0:
            td_error = -5.0

        # Gradient of 0.5 * (q_sa - target)^2 wrt q_sa is -td_error
        lr = self.alpha
        grad_out = td_error

        # Backprop through output layer for `action`
        w2_act = self.w2[action]
        dh = [grad_out * w2_act[j] for j in range(self.hidden_size)]

        self.b2[action] += lr * grad_out
        for j in range(self.hidden_size):
            if h[j] > 0.0:
                w2_act[j] += lr * grad_out * h[j]

        # Backprop through ReLU hidden layer
        for j in range(self.hidden_size):
            if h[j] <= 0.0:
                continue
            dz = dh[j]
            if dz > 2.0:
                dz = 2.0
            elif dz < -2.0:
                dz = -2.0
            self.b1[j] += lr * dz
            wj = self.w1[j]
            step_j = lr * dz
            for i, fi in enumerate(features):
                if fi != 0.0:
                    wj[i] += step_j * fi

        return td_error

    def update(
        self,
        features: Sequence[float],
        action: int,
        reward: float,
        next_features: Sequence[float],
        done: bool,
    ) -> float:
        """Online TD update + mini-batch experience replay."""
        td = self._train_step(features, action, reward, next_features, done)
        self.replay.append((list(features), action, reward, list(next_features), done))
        if len(self.replay) >= self.batch_size:
            for s, a, r, ns, d in self.rng.sample(list(self.replay), min(4, self.batch_size)):
                self._train_step(s, a, r, ns, d)
        return td

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def reset_epsilon(self) -> None:
        self.epsilon = self.epsilon_start

