import torch
from conftest import ROOT, TINY

from tiny_train.config import load_config
from tiny_train.model import GPT, count_params, flops_per_token

CFG = TINY


def test_forward_shapes_and_loss():
    cfg = load_config(CFG)
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    assert model(x).shape == (2, cfg.block_size, cfg.vocab_size)
    y = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    loss = model(x, y)
    assert abs(loss.item() - torch.log(torch.tensor(cfg.vocab_size)).item()) < 0.5


def test_tied_embeddings():
    model = GPT(load_config(CFG))
    assert model.lm_head.weight is model.wte.weight


def test_param_count_matches_formula():
    cfg = load_config(CFG)
    model = GPT(cfg)
    total = sum(p.numel() for p in model.parameters()) - model.wpe.weight.numel()
    assert total == count_params(cfg)


def test_real_config_sizes():
    sizes = {
        n: count_params(load_config(ROOT / "configs" / f"{n}.yaml"))
        for n in ("gpt-124m", "gpt-1.3b", "gpt-6b")
    }
    assert 120e6 < sizes["gpt-124m"] < 130e6
    assert 1.2e9 < sizes["gpt-1.3b"] < 1.4e9
    assert 6.0e9 < sizes["gpt-6b"] < 6.5e9
    assert flops_per_token(load_config(ROOT / "configs" / "gpt-124m.yaml")) > 6 * sizes["gpt-124m"]


def test_checkpoint_gives_same_loss():
    cfg = load_config(CFG)
    torch.manual_seed(0)
    a = GPT(cfg)
    cfg.checkpoint = True
    b = GPT(cfg)
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    assert torch.allclose(a(x, x), b(x, x))
