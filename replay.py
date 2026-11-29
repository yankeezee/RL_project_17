"""Array-payload adapter for the validated proportional replay core.

The learner's push/sample API is preserved for all four samplers. The core
stores raw = abs(TD) + epsilon; priorities exposes legacy abs(TD) for analysis.
"""
from dataclasses import replace
from time import perf_counter

import numpy as np

from outage_replay.buffer import ALPHA, EPSILON, METHODS, ReplayBuffer as PriorityCore
from outage_replay.frozen import export_frozen


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, sampler="uniform", alpha=ALPHA):
        if sampler not in METHODS:
            raise ValueError(f"Unknown sampler: {sampler}")
        if alpha != ALPHA:
            raise ValueError("The fixed protocol uses alpha=0.6")
        if not isinstance(obs_dim, int) or isinstance(obs_dim, bool) or obs_dim <= 0:
            raise ValueError("obs_dim must be a positive integer")
        self.capacity, self.obs_dim = capacity, obs_dim
        self.sampler, self.alpha = sampler, alpha
        # Legacy main starts abs(TD) priority at 1 and adds epsilon when sampling.
        # The core stores epsilon-inclusive raw priority, so add it exactly once.
        self._core = PriorityCore(capacity, initial_raw_priority=1.0 + EPSILON)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def __len__(self):
        return len(self._core)

    @property
    def size(self):
        return len(self)

    @property
    def position(self):
        return self._core._position

    @property
    def priorities(self):
        """Legacy abs(TD) values, returned as an independent analysis array."""
        return np.maximum(self._core._raw - EPSILON, 0.0)

    @property
    def outages(self):
        """Independent physical-slot tag array, for compatibility/analysis."""
        return self._core._tags.astype(bool)

    @property
    def group_sizes(self):
        return self._core.group_sizes

    @property
    def metadata_bytes(self):
        """ndarray storage, including observation arrays; excludes Python overhead."""
        return self._core.metadata_bytes + sum(a.nbytes for a in
            (self.obs, self.next_obs, self.actions, self.rewards, self.dones))

    def push(self, obs, action, reward, next_obs, done, outage=False):
        if not isinstance(done, (bool, np.bool_)):
            raise TypeError("done must be a boolean task-ending flag")
        if not isinstance(outage, (bool, np.bool_)):
            raise TypeError("outage must be an injected-delivery transition tag")
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or action < 0:
            raise ValueError("action must be a nonnegative integer")
        current = np.asarray(obs, dtype=np.float32)
        following = np.zeros(self.obs_dim, dtype=np.float32) if done else np.asarray(next_obs, dtype=np.float32)
        value = np.float32(reward)
        if current.shape != (self.obs_dim,) or following.shape != (self.obs_dim,):
            raise ValueError("observation shape differs from obs_dim")
        if not np.all(np.isfinite(current)) or not np.all(np.isfinite(following)) or not np.isfinite(value):
            raise ValueError("observations and reward must be finite")
        # Validate everything before changing occupancy, IDs or payload arrays.
        index, identity = self._core.add_tagged(self.position, outage=bool(outage))
        self.obs[index], self.next_obs[index] = current, following
        self.actions[index], self.rewards[index], self.dones[index] = action, value, done
        return index, identity

    def probabilities(self):
        return self._core.probabilities(self.sampler)

    def group_probabilities(self):
        return self._core.group_probabilities(self.sampler)

    def sample(self, batch_size, rng=None, beta=0.4):
        if rng is not None:
            if not isinstance(rng, np.random.Generator):
                raise TypeError("rng must be numpy.random.Generator")
            # Preserve the existing common learner's RNG ownership.
            self._core.rng = rng
        start = perf_counter()
        batch = self._core.sample(batch_size, method=self.sampler, beta=beta)
        indices = batch.indices
        result = {
            "obs": self.obs[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_obs": self.next_obs[indices],
            "dones": self.dones[indices],
            "outages": batch.tags.astype(bool),
            "indices": indices,
            "transition_ids": batch.transition_ids,
            "probabilities": batch.probabilities,
            "weights": batch.weights.astype(np.float32),
            "replay_counts": batch.replay_counts,
        }
        # Include payload array gathering in the measured sampler cost.
        batch = replace(batch, sample_seconds=perf_counter() - start)
        result["replay_batch"] = batch
        result["sampler_seconds"] = batch.sample_seconds
        return result

    def update_priorities(self, indices, td_errors, *, transition_ids=None):
        indices = np.asarray(indices)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise TypeError("indices must be an integer vector")
        if np.any(indices < 0) or np.any(indices >= self.size):
            raise IndexError("slot is not occupied")
        ids = self._core._ids[indices].copy() if transition_ids is None else transition_ids
        self._core.update_priorities(indices, td_errors, transition_ids=ids)

    def snapshot(self):
        return self._core.snapshot()

    def save_frozen(self, directory, *, synthetic=False, metadata=None):
        return export_frozen(self, directory, synthetic=synthetic, metadata=metadata)
