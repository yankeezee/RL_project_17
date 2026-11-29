import pytest
import torch

from networks import dqn_target


class Values(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.tensor(values, dtype=torch.float32)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.values.expand(len(x), -1)


def test_shared_learner_uses_online_argmax_with_target_value():
    online, target = Values([9, 1]), Values([4, 100])
    batch = {"next_obs": torch.zeros(2, 1), "rewards": torch.tensor([2., 3.]),
             "dones": torch.tensor([0., 1.])}
    torch.testing.assert_close(dqn_target(batch, online, target), torch.tensor([5.96, 3.]))


def test_terminal_only_batch_never_evaluates_next_q():
    online, target = Values([float("nan"), float("nan")]), Values([float("nan"), float("nan")])
    batch = {"next_obs": torch.full((3, 1), float("nan")), "rewards": torch.tensor([1., 2., 3.]),
             "dones": torch.ones(3)}
    torch.testing.assert_close(dqn_target(batch, online, target), batch["rewards"])
    assert online.calls == target.calls == 0


def test_mixed_terminal_invalid_frame_is_not_passed_to_network():
    class Strict(torch.nn.Module):
        def forward(self, x):
            assert torch.isfinite(x).all()
            return torch.tensor([[2., 1.]]).expand(len(x), -1)
    batch = {"next_obs": torch.tensor([[1.], [float("nan")]]),
             "rewards": torch.tensor([1., 3.]), "dones": torch.tensor([0., 1.])}
    torch.testing.assert_close(dqn_target(batch, Strict(), Strict()), torch.tensor([2.98, 3.]))
