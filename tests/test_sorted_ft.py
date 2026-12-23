import pytest
import torch

pytest.importorskip("cupy")

from model.modules.feature_transformer import sorted_ft_backward
from model.modules.feature_transformer.fused_ft_functions import FusedDoubleFtFunction

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None, reason="ROCm required"
)

ROWS = 5000


def _lists(batch, max_active):
    """Lists with distinct rows, -1 padding, empty lists, and row 7 in most of them, so that it
    spans several runs."""
    rows = torch.rand(batch, ROWS, device="cuda").argsort(1)[:, :max_active].int()
    rows = torch.where(
        (rows == 7) & (torch.arange(max_active, device="cuda") > 0), 8, rows
    )
    rows[:, 0] = 7
    lengths = torch.randint(0, max_active + 1, (batch, 1), device="cuda")
    return rows.masked_fill(torch.arange(max_active, device="cuda") >= lengths, -1)


@pytest.mark.parametrize("l1", [128, 1024])
@pytest.mark.parametrize("batch", [1, 33, 1024])
@pytest.mark.parametrize("empty", [False, True])
def test_sorted_matches_direct_scatter(l1, batch, empty, monkeypatch):
    assert sorted_ft_backward.enabled(l1)
    torch.manual_seed(0)
    white, black = _lists(batch, 32), _lists(batch, 32)
    if empty:
        white.fill_(-1)
        black.fill_(-1)
    us = torch.randint(0, 2, (batch, 1), device="cuda").float()
    weight = (torch.randn(ROWS, l1, device="cuda") * 0.1).requires_grad_()
    bias = torch.full((l1,), 0.3, device="cuda", requires_grad=True)
    upstream = torch.randn(batch, l1, device="cuda")

    def grads():
        out = FusedDoubleFtFunction.apply(
            us, 1 - us, white, black, weight, bias, 1.0, l1
        )
        return torch.autograd.grad(out, (weight, bias), upstream)

    actual = grads()
    monkeypatch.setattr(sorted_ft_backward, "enabled", lambda l1_size: False)
    expected = grads()
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, atol=1e-4, rtol=1e-4)
