"""Backward of the fused double feature transformer for ROCm.

Sorts the batch's (feature row, list) entries by row and sums each run of equal rows in registers,
so a gradient row takes one write per column per run instead of one atomicAdd per active feature.
Only rows split over several runs need atomics.
"""

import numpy as np
import torch

from ...cupy_utils import HAS_CUPY, compile_kernel, cupy_stream

RUN = 256
COLUMNS_PER_THREAD = 4

_ACCUMULATOR_SRC = r"""
extern "C" __global__ void accumulator_grads(
    const float* __restrict__ us, const float* __restrict__ them,
    const float* __restrict__ grad_l0, const float* __restrict__ clamped,
    float* __restrict__ out, int batch, float max_act)
{
    const int i = blockIdx.x;
    const size_t row = (size_t)i * 2 * HALF, black = (size_t)batch * 2 * HALF;
    const float u = us[i], t = them[i];
    for (int j = threadIdx.x; j < HALF; j += blockDim.x) {
        const float* a = clamped + 2 * row + j;
        const float w0 = a[0], w1 = a[HALF], b0 = a[2 * HALF], b1 = a[3 * HALF];
        const float gw = grad_l0[row + j], gb = grad_l0[row + HALF + j];
        const float dw0 = (w0 == 0.0f || w0 == max_act) ? 0.0f : gw * w1;
        const float dw1 = (w1 == 0.0f || w1 == max_act) ? 0.0f : gw * w0;
        const float db0 = (b0 == 0.0f || b0 == max_act) ? 0.0f : gb * b1;
        const float db1 = (b1 == 0.0f || b1 == max_act) ? 0.0f : gb * b0;
        out[row + j] = u * dw0 + t * db0;
        out[row + HALF + j] = u * dw1 + t * db1;
        out[black + row + j] = t * dw0 + u * db0;
        out[black + row + HALF + j] = t * dw1 + u * db1;
    }
}
"""

_SRC = r"""
extern "C" __global__ void sorted_ft_scatter(
    const int* __restrict__ starts, const int* __restrict__ rows,
    const int* __restrict__ lists, const float* __restrict__ grads,
    float* __restrict__ grad_weight, int n_entries)
{
    const int begin = starts[blockIdx.x], end = starts[blockIdx.x + 1];
    float acc[CPT];
    for (int c = 0; c < CPT; ++c) acc[c] = 0.0f;
    for (int e = begin; e < end; ++e) {
        const float* g = grads + (size_t)lists[e] * L1 + threadIdx.x;
        for (int c = 0; c < CPT; ++c) acc[c] += g[c * blockDim.x];
    }
    float* out = grad_weight + (size_t)rows[begin] * L1 + threadIdx.x;
    const bool shared = (begin > 0 && rows[begin - 1] == rows[begin])
                     || (end < n_entries && rows[end] == rows[begin]);
    for (int c = 0; c < CPT; ++c) {
        if (shared) atomicAdd(out + c * blockDim.x, acc[c]);
        else out[c * blockDim.x] = acc[c];
    }
}
"""


def enabled(l1_size: int) -> bool:
    return (
        HAS_CUPY
        and torch.version.hip is not None
        and l1_size % (32 * COLUMNS_PER_THREAD) == 0
        and l1_size // COLUMNS_PER_THREAD <= 1024
    )


def _accumulator_grads(us, them, grad_l0, clamped, max_act):
    batch, l1_size = grad_l0.shape
    grads = torch.empty(2 * batch, l1_size, device=grad_l0.device)
    src = f"#define HALF {l1_size // 2}\n" + _ACCUMULATOR_SRC
    kernel = compile_kernel(("accumulator_grads", l1_size), src, "accumulator_grads")
    with cupy_stream(grads.device):
        kernel(
            grid=(batch,),
            block=(min(256, l1_size // 2),),
            args=(
                *(np.uintp(t.data_ptr()) for t in (us, them, grad_l0, clamped, grads)),
                np.int32(batch),
                np.float32(max_act),
            ),
        )
    return grads


@torch.compiler.disable(recursive=True)
@torch.no_grad()
def backward(us, them, white, black, grad_l0, clamped, num_inputs, max_act):
    l1_size = grad_l0.shape[1]
    grads = _accumulator_grads(us, them, grad_l0, clamped, max_act)

    indices = torch.cat([white, black])
    lists, slots = torch.nonzero(indices >= 0, as_tuple=True)
    rows, order = torch.sort(indices[lists, slots], stable=True)
    lists = lists[order].int()

    pos = torch.arange(len(rows), device=rows.device)
    is_first = torch.ones_like(rows, dtype=torch.bool)
    is_first[1:] = rows[1:] != rows[:-1]
    row_start = torch.cummax(pos * is_first, dim=0).values
    starts = torch.nonzero((pos - row_start) % RUN == 0).flatten()
    n_runs = len(starts)
    starts = torch.cat([starts, starts.new_tensor([len(rows)])]).int()

    grad_weight = torch.zeros(num_inputs, l1_size, device=grads.device)
    if n_runs:
        src = f"#define L1 {l1_size}\n#define CPT {COLUMNS_PER_THREAD}\n" + _SRC
        kernel = compile_kernel(("sorted_ft", l1_size), src, "sorted_ft_scatter")
        with cupy_stream(grads.device):
            kernel(
                grid=(n_runs,),
                block=(l1_size // COLUMNS_PER_THREAD,),
                args=(
                    *(
                        np.uintp(t.data_ptr())
                        for t in (starts, rows, lists, grads, grad_weight)
                    ),
                    np.int32(len(rows)),
                ),
            )
    return grad_weight, grads.sum(0)
