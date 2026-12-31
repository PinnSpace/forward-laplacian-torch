import pytest
import torch

import fltorch as fl

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def test_capture_rejects_cpu():
    with pytest.raises(ValueError, match="CUDA"):
        fl.capture_laplacian(fl.mlp([2, 4, 1]), torch.randn(3, 2))
    with pytest.raises(ValueError, match="CUDA"):
        fl.forward_laplacian(fl.mlp([2, 4, 1]), torch.randn(3, 2), fused=True)


fusion = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.cuda._utils, "_get_gpu_rtc_library")
    or torch.version.hip is not None,
    reason="needs NVIDIA CUDA with NVRTC support",
)


@fusion
@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("widths", [[7], [11, 9, 13]])
@pytest.mark.parametrize("replay", [True, False])
def test_fused_tanh(widths, grad, replay):
    net = fl.mlp([4, *widths, 4]).float().cuda()
    net[0].bias.requires_grad_(False)
    inputs = [p for p in net.parameters() if p.requires_grad]
    x = torch.randn(4, 37, device="cuda", dtype=torch.float32).T.requires_grad_()
    kwargs = dict(grad=grad, complex_output=True)
    if replay:
        run = fl.capture_laplacian(net, x, **kwargs, fused=True)
    else:

        def run(z):
            return fl.forward_laplacian(net, z, **kwargs, fused=True)

    for z in (x, x * 2):
        expected = fl.forward_laplacian(net, z, **kwargs)
        actual = run(z)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
        seeds = [torch.randn_like(t) for t in expected if t is not None]

        def differentiate(y, points=z, weights=seeds):
            return torch.autograd.grad([t for t in y if t is not None], [points, *inputs], weights)

        torch.testing.assert_close(differentiate(actual), differentiate(expected), rtol=1e-4, atol=2e-5)
        with torch.no_grad():
            net[0].weight.add_(0.1)


@fusion
@pytest.mark.parametrize("d", [1, 2, 8, 32])
def test_fused_full_laplacian(d):
    net = fl.mlp([d, 37, 29, 1]).float().cuda()
    x = torch.randn(257, d, device="cuda", dtype=torch.float32)

    def evaluate(fused):
        y = fl.forward_laplacian(net, x, grad=False, fused=fused)
        gs = torch.autograd.grad(y.lap.square().mean(), tuple(net.parameters()))
        return y, gs

    torch.testing.assert_close(evaluate(True), evaluate(False), rtol=2e-4, atol=2e-6)


@fusion
def test_fused_unsupported_inputs():
    net = fl.mlp([4, 7, 3, 1]).float().cuda()
    x = torch.randn(33, 4, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="all coordinates"):
        fl.forward_laplacian(net, x, dims=[2], fused=True)
    with pytest.raises(ValueError, match="float32"):
        fl.forward_laplacian(net, x.double(), fused=True)
    with net[0].register_forward_hook(lambda *args: None), pytest.raises(ValueError, match="hooks"):
        fl.forward_laplacian(net, x, fused=True)
    net[1] = torch.nn.SiLU()
    with pytest.raises(ValueError, match="Tanh"):
        fl.forward_laplacian(net, x, fused=True)


@cuda
@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("complex_output", [True, False])
def test_replay_gradients_after_updates(grad, complex_output):
    net = fl.mlp([4, 16, 16, 2]).cuda()
    net[0].bias.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    example = torch.randn(32, 4, device="cuda", requires_grad=True)
    options = dict(dims=[3, 1], grad=grad, complex_output=complex_output)
    replay = fl.capture_laplacian(net, example, **options)
    original = example.detach().clone()
    opt = torch.optim.Adam(params, lr=0.01)

    def evaluate(f, x):
        out = f(x)
        loss = sum(t.abs().square().mean() for t in out if t is not None)
        return out, torch.autograd.grad(loss, [x, *params])

    history = []
    for _ in range(3):
        x = torch.randn(4, 32, device="cuda").T.requires_grad_()
        expected = evaluate(lambda z: fl.forward_laplacian(net, z, **options), x)
        actual = evaluate(replay, x)
        history.append((actual, expected))
        for p, g in zip(params, actual[1][1:], strict=True):
            p.grad = g
        opt.step()
    # Neither outputs nor parameter gradients should alias replay storage.
    for actual, expected in history:
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(example, original)


@cuda
def test_replay_lap_only_and_accumulation():
    net = fl.mlp([4, 64, 64, 64, 64, 1]).float().cuda()
    x = torch.randn(1024, 4, device="cuda", dtype=torch.float32)
    replay = fl.capture_laplacian(net, x)
    inputs = (x, x + 1)
    loss = sum(fl.forward_laplacian(net, z).lap.square().mean() for z in inputs)
    expected = torch.autograd.grad(loss, tuple(net.parameters()))
    for z in inputs:
        replay(z).lap.square().mean().backward()
    torch.testing.assert_close([p.grad for p in net.parameters()], list(expected))


@cuda
def test_replay_guards():
    net = fl.mlp([2, 8, 8, 1]).cuda()
    x = torch.randn(32, 2, device="cuda")
    replay = fl.capture_laplacian(net, x)
    with pytest.raises(ValueError, match="shape"):
        replay(x[:1])
    y = replay(x)
    replay(x + 2)
    with pytest.raises(RuntimeError, match="finish backward"):
        y.lap.sum().backward()
    y = replay(x)
    with torch.no_grad():
        net[0].weight.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        y.lap.sum().backward()
    net[0] = torch.nn.Linear(2, 8).cuda()
    with pytest.raises(RuntimeError, match="model changed"):
        replay(x)


@cuda
def test_evaluation_only():
    net = fl.mlp([3, 8, 8, 2]).cuda()
    x = torch.randn(32, 3, device="cuda")
    with torch.no_grad():
        replay = fl.capture_laplacian(net, x, grad=False)
        for z in (x, x + 1):
            torch.testing.assert_close(replay(z), fl.forward_laplacian(net, z, grad=False))
    with pytest.raises(ValueError, match="gradient requirements"):
        replay(x)
