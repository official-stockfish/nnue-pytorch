from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from model.modules import padded_grouped_linear as padded
from model.modules.stacked_linear import StackedLinear

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"

pytestmark = pytest.mark.skipif(
    DEVICE == "cuda" and (not torch.cuda.is_available() or torch.version.hip is None),
    reason="ROCm or MPS required",
)


def _dense(x, weight, bias, indices, count):
    out = F.linear(x, weight, bias).view(len(x), count, -1)
    return out[torch.arange(len(x), device=x.device), indices.flatten().long()]


@pytest.mark.parametrize("width,outputs", [(1024, 32), (64, 32), (128, 1)])
@pytest.mark.parametrize("batch", [1, padded.CHUNK, 1000])
@pytest.mark.parametrize("count", [1, 3, 192])
@pytest.mark.parametrize("concentrated", [False, True])
def test_padded_matches_dense(width, outputs, batch, count, concentrated):
    torch.manual_seed(0)
    x = torch.randn(batch, width, device=DEVICE, requires_grad=True)
    weight = torch.randn(count * outputs, width, device=DEVICE, requires_grad=True)
    bias = torch.randn(count * outputs, device=DEVICE, requires_grad=True)
    indices = torch.randint(0, count, (batch, 1), device=DEVICE, dtype=torch.int32)
    if concentrated:
        indices.fill_(count - 1)
    upstream = torch.randn(batch, outputs, device=DEVICE)

    results = []
    for f in (_dense, padded.padded_grouped_linear):
        out = f(x, weight, bias, indices, count)
        results.append((out, *torch.autograd.grad(out, (x, weight, bias), upstream)))
    for expected, actual in zip(*results):
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("count,used", [(8, False), (32, True)])
def test_dispatch(count, used, monkeypatch):
    kernel = Mock(wraps=padded.padded_grouped_linear)
    monkeypatch.setattr(padded, "padded_grouped_linear", kernel)
    layer = StackedLinear(64, 32, count).to(DEVICE)
    indices = torch.zeros(4, 1, device=DEVICE, dtype=torch.int32)
    layer(torch.randn(4, 64, device=DEVICE), indices)
    assert kernel.called == used
