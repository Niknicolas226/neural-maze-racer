"""Versioned Knowledge Base for shared weights, capped mistake buffer, and fair controls."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence

from cml.agent import LinearQAgent, NUM_ACTIONS
from cml.logger import MISTAKE_OUTCOMES, StepRecord
from cml.nn_agent import NeuralQAgent
from cml.sensors import NUM_FEATURES

SEVERITY_BONUS: Dict[str, float] = {
    "crash": 2.0,
    "stuck": 1.8,
    "dead end": 1.5,
    "loop": 1.2,
    "wrong turn": 0.8,
    "slow": 0.3,
    "good": 0.0,
}


@dataclass
class MistakeEntry:
    """Important mistake stored in the knowledge base."""

    state_features: List[float]
    action: int
    reward: float
    next_features: List[float]
    outcome: str
    done: bool
    importance: float


@dataclass
class KnowledgeBase:
    """Holds shared starting weights and a capped buffer of important mistakes."""

    version: int = 0
    max_buffer_size: int = 1500
    shared_weights: List[List[float]] = field(
        default_factory=lambda: [[0.0] * NUM_FEATURES for _ in range(NUM_ACTIONS)]
    )
    mistake_buffer: List[MistakeEntry] = field(default_factory=list)
    training_episodes: int = 0
    training_steps: int = 0

    def add_records(self, records: Sequence[StepRecord], mistakes_only: bool = True) -> int:
        """Add important mistakes from step records into the capped buffer."""
        added = 0
        for rec in records:
            if mistakes_only and rec.outcome not in MISTAKE_OUTCOMES:
                continue
            importance = abs(rec.reward) + SEVERITY_BONUS.get(rec.outcome, 0.0)
            self.mistake_buffer.append(
                MistakeEntry(
                    state_features=list(rec.state_features),
                    action=rec.action,
                    reward=rec.reward,
                    next_features=list(rec.next_features),
                    outcome=rec.outcome,
                    done=rec.done,
                    importance=importance,
                )
            )
            added += 1

        if len(self.mistake_buffer) > self.max_buffer_size:
            # Keep the highest-importance mistakes
            self.mistake_buffer.sort(key=lambda e: e.importance, reverse=True)
            self.mistake_buffer = self.mistake_buffer[: self.max_buffer_size]
        return added

    def update_shared_weights(self, agent_weights: List[List[float]], blend: float = 1.0) -> None:
        """Update shared starting weights from a trained agent."""
        for a in range(NUM_ACTIONS):
            for i in range(NUM_FEATURES):
                self.shared_weights[a][i] = (
                    (1.0 - blend) * self.shared_weights[a][i] + blend * agent_weights[a][i]
                )

    def bump_version(self, episodes_added: int = 0, steps_added: int = 0) -> int:
        self.version += 1
        self.training_episodes += episodes_added
        self.training_steps += steps_added
        return self.version

    def save_version(self, directory: str | Path) -> Path:
        """Save this KB as kb_v{version}.json in `directory`."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"kb_v{self.version}.json"
        payload = {
            "version": self.version,
            "max_buffer_size": self.max_buffer_size,
            "training_episodes": self.training_episodes,
            "training_steps": self.training_steps,
            "shared_weights": self.shared_weights,
            "mistake_buffer": [asdict(e) for e in self.mistake_buffer],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @classmethod
    def load_version(cls, path: str | Path) -> "KnowledgeBase":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = [MistakeEntry(**e) for e in data.get("mistake_buffer", [])]
        return cls(
            version=int(data["version"]),
            max_buffer_size=int(data.get("max_buffer_size", 1500)),
            shared_weights=data["shared_weights"],
            mistake_buffer=entries,
            training_episodes=int(data.get("training_episodes", 0)),
            training_steps=int(data.get("training_steps", 0)),
        )

    def create_shuffled_copy(self, rng_seed: int = 0) -> "KnowledgeBase":
        """Create a Shuffled KB: same amount of data, matched to the wrong states."""
        rng = random.Random(rng_seed)
        # Permute non-bias feature indices so weights map to wrong state features
        perm = list(range(1, NUM_FEATURES))
        rng.shuffle(perm)
        col_map = [0] + perm

        shuffled_weights = [
            [row[col_map[i]] for i in range(NUM_FEATURES)]
            for row in self.shared_weights
        ]

        # Also shuffle state_features across mistake buffer entries
        states = [list(e.state_features) for e in self.mistake_buffer]
        next_states = [list(e.next_features) for e in self.mistake_buffer]
        rng.shuffle(states)
        rng.shuffle(next_states)

        shuffled_buffer = [
            MistakeEntry(
                state_features=states[idx],
                action=e.action,
                reward=e.reward,
                next_features=next_states[idx],
                outcome=e.outcome,
                done=e.done,
                importance=e.importance,
            )
            for idx, e in enumerate(self.mistake_buffer)
        ]

        return KnowledgeBase(
            version=self.version,
            max_buffer_size=self.max_buffer_size,
            shared_weights=shuffled_weights,
            mistake_buffer=shuffled_buffer,
            training_episodes=self.training_episodes,
            training_steps=self.training_steps,
        )

    def build_agent(
        self,
        condition: str,
        rng_seed: int = 0,
        alpha: float = 0.025,
        alpha_min: float = 0.002,
        alpha_decay: float = 0.992,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.10,
        epsilon_decay: float = 0.94,
        replay_samples: int = 120,
        agent_type: str = "linear",
    ):
        """Instantiate an agent ('linear' or 'neural') under 'solo', 'shared', 'shuffled', 'weights-only', or 'buffer-only'."""
        cond = condition.lower()
        atype = agent_type.lower()
        if atype == "neural":
            nn_alpha = min(alpha, 0.008)
            agent = NeuralQAgent(
                alpha=nn_alpha,
                gamma=gamma,
                epsilon_start=epsilon_start,
                epsilon_min=epsilon_min,
                epsilon_decay=epsilon_decay,
                rng_seed=rng_seed,
            )
            if cond == "solo":
                return agent
            source_kb = self.create_shuffled_copy(rng_seed=rng_seed + 999) if cond == "shuffled" else self
            use_buffer = cond in ("shared", "shuffled", "buffer-only")
            if use_buffer and source_kb.mistake_buffer and replay_samples > 0:
                rng = random.Random(rng_seed + 77)
                k = min(replay_samples, len(source_kb.mistake_buffer))
                for entry in rng.sample(source_kb.mistake_buffer, k):
                    agent.update(
                        entry.state_features,
                        entry.action,
                        entry.reward,
                        entry.next_features,
                        entry.done,
                    )
            return agent

        if cond == "solo":
            return LinearQAgent(
                alpha=alpha,
                alpha_min=alpha_min,
                alpha_decay=alpha_decay,
                gamma=gamma,
                epsilon_start=epsilon_start,
                epsilon_min=epsilon_min,
                epsilon_decay=epsilon_decay,
                rng_seed=rng_seed,
            )

        if cond in ("shared", "weights-only", "buffer-only"):
            source_kb = self
        elif cond == "shuffled":
            source_kb = self.create_shuffled_copy(rng_seed=rng_seed + 999)
        else:
            raise ValueError(f"Unknown condition: {condition!r}")

        use_weights = cond in ("shared", "shuffled", "weights-only")
        use_buffer = cond in ("shared", "shuffled", "buffer-only")

        agent = LinearQAgent(
            alpha=alpha,
            alpha_min=alpha_min,
            alpha_decay=alpha_decay,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            rng_seed=rng_seed,
            initial_weights=source_kb.shared_weights if use_weights else None,
        )

        if use_buffer and source_kb.mistake_buffer and replay_samples > 0:
            rng = random.Random(rng_seed + 77)
            k = min(replay_samples, len(source_kb.mistake_buffer))
            sample = rng.sample(source_kb.mistake_buffer, k)
            for entry in sample:
                agent.update(
                    entry.state_features,
                    entry.action,
                    entry.reward,
                    entry.next_features,
                    entry.done,
                )
        return agent

