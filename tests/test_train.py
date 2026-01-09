import torch
import pytest

from lfm.config import ModelConfig
from lfm.model import LFMForCausalLM
from lfm.train import train_step


def test_train_step_updates_weights():
    config = ModelConfig(vocab_size=16, hidden_dim=8, num_heads=2, num_kv_groups=1, num_layers=1, ffn_dim=16)
    model = LFMForCausalLM(config)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    tokens = torch.randint(0, config.vocab_size, (2, 5))
    before = model.model.head.weight.clone()
    loss = train_step(model, optimizer, tokens, grad_clip=1.0)
    assert isinstance(loss, float)
    after = model.model.head.weight
    assert not torch.equal(before, after)


def test_train_step_errors():
    config = ModelConfig(vocab_size=16, hidden_dim=8, num_heads=2, num_kv_groups=1, num_layers=1, ffn_dim=16)
    model = LFMForCausalLM(config)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError):
        train_step(model, optimizer, torch.randint(0, config.vocab_size, (2, 5, 1)))
    with pytest.raises(ValueError):
        train_step(model, optimizer, torch.rand(2, 5))


def test_train_step_loss_required():
    class DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        def forward(self, tokens, targets=None):
            return None, None

    model = DummyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    tokens = torch.randint(0, 2, (1, 2))
    with pytest.raises(RuntimeError):
        train_step(model, optimizer, tokens)


def test_train_checkpoint_wrappers():
    from lfm import train

    with pytest.raises(RuntimeError):
        train.save_checkpoint()
    with pytest.raises(RuntimeError):
        train.load_checkpoint()
