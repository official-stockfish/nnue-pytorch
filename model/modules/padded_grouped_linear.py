"""Selected-stack linear layer for ROCm and MPS, where grouped_linear.py (Triton) does not run.

Rows are sorted by stack and packed into chunks of CHUNK rows that share a stack, so one batched
matmul evaluates only the selected stack of every row: O(batch * K * N) instead of
O(batch * count * K * N). batch // CHUNK + count chunks always suffice, so no host sync is needed.
"""

import torch

CHUNK = 128


def applicable(x, weight, bias) -> bool:
    return (
        (x.is_mps or (torch.version.hip is not None and x.is_cuda))
        and x.ndim == 2
        and x.shape[0] > 0
        and x.dtype == weight.dtype == bias.dtype == torch.float32
        and not torch.is_autocast_enabled()
    )


@torch.no_grad()
def _route(ids, count):
    """The padded slot of every row and the stack of every chunk."""
    batch = len(ids)
    ordered, order = torch.sort(ids)
    sizes = torch.zeros(count, dtype=torch.long, device=ids.device)
    sizes.scatter_add_(0, ids, torch.ones_like(ids))
    first_row = torch.cumsum(sizes, 0) - sizes
    chunk_end = torch.cumsum((sizes + CHUNK - 1) // CHUNK, 0)
    first_chunk = chunk_end - (sizes + CHUNK - 1) // CHUNK

    pos = torch.arange(batch, device=ids.device) - first_row[ordered]
    slots = torch.empty_like(order)
    slots[order] = first_chunk[ordered] * CHUNK + pos
    chunks = torch.arange(batch // CHUNK + count, device=ids.device)
    stacks = torch.searchsorted(chunk_end, chunks, right=True).clamp_(max=count - 1)
    return slots, stacks


@torch.compiler.disable
def padded_grouped_linear(x, weight, bias, indices, count):
    k = x.shape[1]
    n = weight.shape[0] // count
    slots, stacks = _route(indices.flatten().long(), count)
    padded = x.new_zeros(len(stacks) * CHUNK, k).index_copy(0, slots, x)
    out = torch.baddbmm(
        bias.view(count, 1, n)[stacks],
        padded.view(-1, CHUNK, k),
        weight.view(count, n, k)[stacks].mT,
    )
    return out.reshape(-1, n)[slots]
