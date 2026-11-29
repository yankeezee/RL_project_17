import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import train


@pytest.mark.parametrize("failure", ["loss", "gradient"])
def test_production_train_aborts_invalid_update_before_adam(tmp_path, monkeypatch, failure):
    observation = np.array([3e38 if failure == "gradient" else 1], dtype=np.float32)

    class Environment:
        obs_size = n_actions = 1
        delivered = True
        closed = False
        def reset(self, seed=None):
            return observation.copy()
        def step(self, action):
            return observation.copy(), 2., True, {"hit":False,"timeout":True,"delivered":None}
        def close(self):
            self.closed = True

    class Model(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x)*2

    created, optimizers = [], []
    env = Environment()
    def make_model(*args):
        model = Model(1,1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(float("nan") if failure == "loss" else 0)
        created.append(model)
        return model
    original_adam = torch.optim.Adam
    def adam(*args, **kwargs):
        optimizer = original_adam(*args, **kwargs)
        optimizer.step = Mock(wraps=optimizer.step)
        optimizers.append(optimizer)
        return optimizer
    monkeypatch.setattr(train, "PredictPositionEnv", lambda **kwargs: env)
    monkeypatch.setattr(train, "mlp", make_model)
    monkeypatch.setattr(train.torch.optim, "Adam", adam)
    monkeypatch.setattr(train, "asset_fingerprints", lambda: {"unit_fixture": "not a real engine run"})
    # This numerical unit fixture does not start ViZDoom. Sandboxed Windows may
    # expose only a namespace for the externally installed native package.
    monkeypatch.setattr(sys.modules["vizdoom"], "__version__", "unit-fixture", raising=False)
    with pytest.raises(ValueError, match="finite"):
        train.train(total_steps=8, learning_starts=8, batch_size=8, buffer_capacity=16,
                    log_every=8, output_dir=tmp_path, eval_episodes=2, experiment_kind="pipeline_smoke")
    assert optimizers[0].step.call_count == 0
    assert optimizers[0].state == {}
    assert env.closed
    config = json.loads((tmp_path/"ddqn_uniform_clean_seed0_config.json").read_text())
    assert config["status"] == "failed" and config["optimizer_steps"] == 0
    assert not (tmp_path/"ddqn_uniform_clean_seed0.pt").exists()
    with pytest.raises(FileExistsError):
        train.train(total_steps=8, learning_starts=8, batch_size=8, buffer_capacity=16,
                    output_dir=tmp_path, experiment_kind="pipeline_smoke")
