"""FP32 reduction-order controls for BF16 rounding-sensitive comparisons.

The exposed quantities are normal torch tensors. Keep the projection,
normalization and position additions separate. Attention streams keys
directly from contiguous head-major float arrays without staging or tiling.
"""
from functools import lru_cache

import torch


def butterfly(a):
    while a.size(-1) > 1:
        lo, hi = a.chunk(2, -1)
        a = lo + hi
    return a.squeeze(-1)


def reduce(x):
    # Accumulate consecutive groups of 256, then order the warp totals.
    groups = x.reshape(x.size(0), -1, 8, 32).unbind(1)
    return sum(butterfly(sum(groups)).unbind(1))[:, None]


def layer_norm(x, w, b, eps):
    x = x.float()
    # A Python scalar divisor can be lowered to a rounded reciprocal.
    # A device denominator keeps division correctly rounded in FP32.
    n = torch.full((), float(x.size(-1)), device=x.device)
    diff = x - reduce(x) / n
    inv = torch.rsqrt(reduce(diff.square()) / n + eps)
    return ((diff * inv) * w.float() + b.float()).bfloat16()


def stem(x, w, table, h, width):
    # Each dot product is a sequence of 32-wide FP32 vectors, reduced
    # with the same order as a parallel tree. Bound outer-product storage.
    v = torch.nn.functional.pad(w, (0, 8)).view(1, len(w), -1, 32)
    parts = []
    for batch in x.split(256):
        u = torch.nn.functional.pad(batch, (0, 8)).view(len(batch), 1, -1, 32)
        sums = torch.zeros((len(batch), len(w), 32), device=x.device)
        for a, b in zip(u.unbind(2), v.unbind(2)):
            sums += a * b
        parts.append(butterfly(sums))
    features = torch.cat(parts)

    def axis(size):
        c = (torch.arange(size, device=x.device) + .5) * (32 / size) - .5
        base = c.floor()
        t = c - base
        return [(base.long() + 1, 1 - t), (base.long() + 2, t)]

    padded = torch.nn.functional.pad(table, (0, 0, 1, 1, 1, 1))
    position = sum(padded[r[:, None], c] * (a[:, None] * b)[..., None]
                   for r, a in axis(h) for c, b in axis(width))
    return (features + position.flatten(0, 1)).bfloat16()


@lru_cache
def online():
    # One warp per query. Neither the native launchers nor the native
    # CUDA kernels are linked into this independent reference.
    return torch.cuda._compile_kernel(r"""
    extern "C" __global__ void online(const float* q, const float* k, const float* v,
                                      float* result, int length) {
        int query = blockIdx.x * blockDim.y + threadIdx.y;
        if (query >= length) return;
        int idx = blockIdx.y * length * 96 + threadIdx.x;
        int row = idx + query * 96;
        float a[3] = {}, maximum = -1.e30f, mass = 0;
        for (int key = 0; key < length; ++key) {
            int base = idx + key * 96;
            float dot = 0;
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                dot += (q[row + 32*j] * (1.f / sqrtf(96.f))) * k[base + 32*j];
            #pragma unroll
            for (int i = 16; i; i >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, i);
            dot = __shfl_sync(0xffffffff, dot, 0);
            float peak = fmaxf(maximum, dot);
            float previous = expf(maximum - peak), current = expf(dot - peak);
            maximum = peak;
            mass = previous * mass + current;
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                a[j] = previous * a[j] + current * v[base + 32*j];
        }
        #pragma unroll
        for (int j = 0; j < 3; ++j)
            result[row + 32*j] = a[j] * (1.f / mass);
    }
    """, "online", nvcc_options=["--fmad=false"])


def attention(q, k, v, segments):
    outputs = []
    for chunk in zip(q.split(segments), k.split(segments), v.split(segments)):
        args = [t.transpose(0, 1).float().contiguous() for t in chunk]
        y = torch.empty_like(args[0])
        h, n, _ = y.shape
        online()(grid=((n + 7) // 8, h, 1), block=(32, 8, 1), args=[*args, y, n])
        outputs.append(y.transpose(0, 1).bfloat16())
    return torch.cat(outputs).flatten(1)
