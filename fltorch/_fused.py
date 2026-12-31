"""CUDA kernels for float32 tanh MLPs with contiguous jet channels."""

from __future__ import annotations

import ctypes
from functools import lru_cache

import torch
from torch import nn

_SOURCE = r"""
// Each thread handles one point and one hidden unit. At the first activation
// x contains only the preactivation. Its tangents are rows of W and its Laplacian
// is zero. Later layers add the bias only to the value channel.
extern "C" __global__ void jet_tanh(
    const float *__restrict__ x, const float *__restrict__ param,
    float *__restrict__ y, int n, int h, int first, int compact
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int k = i % h;
    float t = tanhf(first ? x[i] : x[i] + param[k]), d = 1.f - t*t;
    float square = 0.f;
    y[i] = t;
    #pragma unroll
    for (int j=0; j<D; ++j) {
        int a = i + n*(j+1);
        float v = first ? param[k*D+j] : x[a];
        if (!compact) y[a] = d*v;
        square += v*v;
    }
    int last = i + n*(D+1);
    y[compact ? i+n : last] = (first ? 0.f : d*x[last]) - (2.f*t*d)*square;
}

extern "C" __global__ void jet_tanh_vjp(
    const float *__restrict__ x, const float *__restrict__ param,
    const float *__restrict__ g, float *__restrict__ out, int n, int h, int first, int compact
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int k = i % h, last = i+n*(D+1);
    float t = tanhf(first ? x[i] : x[i] + param[k]), d = 1.f - t*t;
    float d2 = -2.f*t*d, d3 = d*(6.f*t*t - 2.f);
    float a = g[compact ? i+n : last], square = 0.f, dot = 0.f;
    #pragma unroll
    for (int j=0; j<D; ++j) {
        int idx = i+n*(j+1);
        float v = first ? param[k*D+j] : x[idx], w = compact ? 0.f : g[idx];
        square += v*v;
        dot += v*w;
        out[idx] = d*w + (2.f*d2*a)*v;
    }
    if (!first) {
        out[last] = d*a;
        dot += a*x[last];
    }
    out[i] = d*g[i] + (d2*dot + d3*a*square);
}
"""


@lru_cache(None)
def _kernels(device, directions):
    # PyTorch's _compile_kernel looks for a CUDA toolkit even for code with
    # no includes. Invoke its bundled NVRTC directly on wheel-only installs.
    from torch.cuda._utils import _cuda_load_module, _get_gpu_rtc_library

    def check(status):
        if status:
            raise RuntimeError(f"NVRTC failed with status {status}")

    rtc = _get_gpu_rtc_library()
    source = f"#define D {directions}\n" + _SOURCE
    program = ctypes.c_void_p()
    check(rtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"jet.cu", 0, None, None))
    try:
        major, minor = torch.cuda.get_device_capability(device)
        options = (ctypes.c_char_p * 2)(f"-arch=sm_{major}{minor}".encode(), b"--fmad=false")
        check(rtc.nvrtcCompileProgram(program, len(options), options))
        size = ctypes.c_size_t()
        check(rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        binary = ctypes.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(program, binary))
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(program))
    return _cuda_load_module(binary.raw, ["jet_tanh", "jet_tanh_vjp"])


@lru_cache(None)
def _driver():
    from torch.cuda._utils import _get_gpu_runtime_library

    return _get_gpu_runtime_library().cuLaunchKernel


def _launch(x, param, d, first, compact, g=None):
    from torch.cuda._utils import _check_cuda

    n = x.shape[-2] * x.shape[-1]
    channels = 2 if compact and g is None else d + 2 - int(first and g is not None)
    out = x.new_empty((channels, *x.shape[-2:]))
    kernels = _kernels(x.device, d)
    name = "jet_tanh" if g is None else "jet_tanh_vjp"
    args = [x, param, out] if g is None else [x, param, g, out]
    if any(t.dtype != torch.float32 or not t.is_contiguous() or t.device != x.device for t in args):
        raise RuntimeError("unexpected fused tensor layout")
    values = [ctypes.c_void_p(t.data_ptr()) for t in args]
    values.extend((ctypes.c_int(n), ctypes.c_int(x.shape[-1]), ctypes.c_int(first), ctypes.c_int(compact)))
    pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    _check_cuda(_driver()(kernels[name].func, (n + 255) // 256, 1, 1, 256, 1, 1, 0, stream, pointers, None))
    return out


class _TanhMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, grad, *params):
        d = x.shape[1]
        z = torch.nn.functional.linear(x, params[0], params[1])
        saved = []
        for j in range(2, len(params), 2):
            first = j == 2
            # The last linear map only needs values and Laplacians when grad=False.
            compact = not grad and j == len(params) - 2
            y = _launch(z, params[0] if first else params[j - 1], d, first, compact)
            saved.extend((z, y))
            z = torch.mm(y.flatten(0, 1), params[j].T).view(y.shape[0], x.shape[0], -1)
        z[0].add_(params[-1])
        ctx.save_for_backward(x, *params, *saved)
        ctx.count = len(params)
        ctx.grad = grad
        return z

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        if torch.is_autocast_enabled():
            raise RuntimeError("fused=True requires backward without autocast")
        x, *tensors = ctx.saved_tensors
        params, saved = tensors[: ctx.count], tensors[ctx.count :]
        grads = []
        with torch.cuda.device(x.device):
            for j in range(ctx.count - 2, 0, -2):
                z, y = saved[j - 2 : j]
                first = j == 2
                compact = not ctx.grad and j == ctx.count - 2
                rows = g.flatten(0, 1)
                grads.extend((g[0].sum(0), torch.mm(rows.T, y.flatten(0, 1))))
                dy = torch.mm(rows, params[j]).view_as(y)
                g = _launch(z, params[0] if first else params[j - 1], x.shape[1], first, compact, dy)
            # The first W enters both z = x W^T + b and every point's tangent seed.
            sums = g.sum(1)
            grads.extend((sums[0], torch.addmm(sums[1:].T, g[0].T, x)))
            dx = torch.mm(g[0], params[0]) if ctx.needs_input_grad[0] else None
        return (dx, None, *reversed(grads))


def tanh_mlp(model, x, grad):
    """Check the complete layout before dispatching any raw CUDA pointers."""
    from .laplacian import _is_plain

    if not x.is_cuda or torch.version.hip or x.dtype != torch.float32 or torch.is_autocast_enabled():
        raise ValueError("fused=True requires NVIDIA CUDA float32 without autocast")
    if x.ndim != 2 or not 1 <= x.shape[1] <= 32 or x.shape[0] == 0:
        raise ValueError("fused=True requires nonempty (N, d) points with 1 <= d <= 32")
    if type(model) is not nn.Sequential or len(model) < 3 or len(model) % 2 == 0:
        raise ValueError("fused=True requires a sequential tanh MLP")
    if not _is_plain(model) or any(not _is_plain(layer) for layer in model):
        raise ValueError("fused=True cannot bypass hooks or overridden forward methods")
    params = []
    width = x.shape[1]
    for i, layer in enumerate(model):
        if i % 2:
            if type(layer) is not nn.Tanh:
                raise ValueError("fused=True requires nn.Tanh activations")
            continue
        if type(layer) is not nn.Linear or layer.bias is None:
            raise ValueError("fused=True requires nn.Linear layers with bias")
        w, b = layer.weight, layer.bias
        if w.ndim != 2 or w.shape[1] != width or b.shape != (w.shape[0],):
            raise ValueError("incompatible linear layer sizes")
        width = w.shape[0]
        if not width or x.shape[0] * width * (x.shape[1] + 2) >= 2**31:
            raise ValueError("fused jet exceeds CUDA indexing limits or has zero width")
        params.extend((w, b))
    if any(t.device != x.device or t.dtype != x.dtype or not t.is_contiguous() or t.is_neg() for t in params):
        raise ValueError("fused=True requires contiguous float32 parameters on the input device")
    with torch.cuda.device(x.device):
        try:
            _kernels(x.device, x.shape[1])
            _driver()
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            raise RuntimeError("CUDA fusion requires PyTorch NVRTC support. Retry with fused=False") from exc
        return _TanhMLP.apply(x, grad, *params)
