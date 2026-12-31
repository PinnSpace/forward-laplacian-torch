"""CUDA graph replay for repeated derivatives at a fixed batch shape."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from .laplacian import Derivatives, forward_laplacian


def capture_laplacian(
    model: nn.Module,
    example: Tensor,
    *,
    dims: Sequence[int] | None = None,
    grad: bool = True,
    complex_output: bool = False,
    fused: bool = False,
) -> Callable[[Tensor], Derivatives]:
    """Capture a fixed-shape CUDA forward Laplacian and its first backward pass.

    Call the result on fresh points matching the example. Finish backward before the
    next call. Optimizers can update the parameters in place between calls. Capture
    inside ``torch.no_grad()`` for evaluation only. Outputs and gradients own their data.

    Use a CUDA-graph-safe model with fixed control flow, parameters, buffers and mode.
    Warmup runs the model three times. Use one stream, without autocast, hooks or
    higher-order autograd. For LM or variable shapes use ``forward_laplacian`` directly.
    """
    if not example.is_cuda or not isinstance(model, nn.Module):
        raise ValueError("capture_laplacian needs an nn.Module and CUDA example points")
    device = example.device
    params = tuple(model.parameters())
    state = (*params, *model.buffers())
    if any(t.device != device for t in state):
        raise ValueError("model and example must be on the same CUDA device")
    if torch.is_autocast_enabled():
        raise ValueError("capture_laplacian does not support autocast")
    training = model.training

    def signature():
        return tuple((id(t), t.data_ptr(), t.requires_grad) for t in (*model.parameters(), *model.buffers()))

    original = signature()

    def check_model():
        if model.training != training or signature() != original:
            raise RuntimeError("model changed since capture, capture the Laplacian again")

    points = example.detach().clone().requires_grad_(example.requires_grad)
    active = tuple(t for t in (points, *params) if t.requires_grad)
    backward = torch.is_grad_enabled() and bool(active)
    dims = None if dims is None else tuple(dims)

    def evaluate():
        out = forward_laplacian(
            model, points, dims=dims, grad=grad, complex_output=complex_output, fused=fused
        )
        return tuple(t for t in out if t is not None)

    def differentiate(outputs, seeds):
        return torch.autograd.grad(outputs, active, seeds, allow_unused=True)

    with torch.cuda.device(device):
        stream = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            for _ in range(3):
                warm = evaluate()
                if backward:
                    differentiate(warm, tuple(torch.ones_like(t) for t in warm))
                del warm
        stream.wait_stream(side)
        forward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(forward_graph, stream=side):
            outputs = evaluate()
        if backward:
            seeds = tuple(torch.empty_like(t) for t in outputs)
            backward_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(backward_graph, stream=side):
                gradients = differentiate(outputs, seeds)
        outputs = tuple(t.detach() for t in outputs)

    generation = 0

    class Replay(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, *parameters):
            nonlocal generation
            generation += 1
            ctx.generation = generation
            ctx.save_for_backward(x, *parameters)
            points.copy_(x)
            forward_graph.replay()
            # Graph storage will be overwritten by the next replay.
            return tuple(t.clone() for t in outputs)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, *cotangents):
            if ctx.generation != generation:
                raise RuntimeError("finish backward before the next captured Laplacian call")
            if torch.cuda.current_stream(device) != stream:
                raise RuntimeError("use the CUDA stream that captured the Laplacian")
            check_model()
            saved = ctx.saved_tensors  # check versions before replaying with live weights
            for seed, cotangent in zip(seeds, cotangents, strict=True):
                seed.copy_(cotangent)
            backward_graph.replay()
            it = (None if g is None else g.clone() for g in gradients)
            return tuple(next(it) if t.requires_grad else None for t in saved)

    def run(x: Tensor) -> Derivatives:
        if x.shape != points.shape or x.dtype != points.dtype or x.device != device:
            raise ValueError("points must match the captured shape, dtype and device")
        if x.requires_grad != points.requires_grad or (torch.is_grad_enabled() and not backward and active):
            raise ValueError("gradient requirements changed since capture")
        if torch.cuda.current_stream(device) != stream or torch.is_autocast_enabled():
            raise RuntimeError("use the capture stream without autocast")
        check_model()
        out = Replay.apply(x, *params)
        return Derivatives(out[0], out[1] if grad else None, out[-1])

    return run
