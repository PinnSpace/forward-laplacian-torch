import math

import pytest
import torch
from reference import TOL, double_autograd, func_derivatives, rel
from torch import nn

import fltorch
import fltorch as fl

ACTIVATIONS = ["tanh", "silu", "gelu", "sin"]


def close(a, b, tol=TOL):
    assert a.shape == b.shape
    assert rel(a, b) < tol


@pytest.mark.parametrize("d", [1, 2, 5])
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_matches_torch_func_and_autograd(activation, d, device):
    net = fl.mlp([d, 24, 24, 24, 3], activation).to(device)
    x = torch.randn(17, d, device=device)
    f, g, lap = fl.forward_laplacian(net, x)
    f0, g0, h0 = func_derivatives(net, x)
    close(f, f0), close(g, g0), close(lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1))
    f1, g1, lap1 = double_autograd(net, x)
    close(f, f1), close(g, g1), close(lap, lap1)


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_complex_field(activation, device):
    net = fl.mlp([3, 20, 20, 4], activation).to(device)
    x = torch.randn(11, 3, device=device)
    psi, dpsi, lap = fl.forward_laplacian(net, x, dims=[0, 1], complex_output=True)
    f, g, h = func_derivatives(net, x)
    lap0 = h[..., 0, 0] + h[..., 1, 1]
    close(psi, torch.complex(f[:, 0::2], f[:, 1::2]))
    close(dpsi, torch.complex(g[:, 0::2], g[:, 1::2]))
    close(lap, torch.complex(lap0[:, 0::2], lap0[:, 1::2]))


def test_complex_ansatz_with_phase_and_envelope():
    net = fl.mlp([2, 16, 16, 2])

    def psi(x):
        z = fl.as_complex(net(x))
        gauss = torch.exp(-0.5 * x[..., :1] ** 2)
        return z * gauss * torch.exp(1j * 1.7 * x[..., 1:])

    x = torch.randn(9, 2)

    def split(y):
        return torch.view_as_real(psi(y)).flatten(-2)

    f, g, h = func_derivatives(split, x)
    out = fl.forward_laplacian(psi, x)
    lap = h.diagonal(dim1=-2, dim2=-1).sum(-1)
    close(out.value, fl.as_complex(f))
    close(out.grad, torch.complex(g[:, :1], g[:, 1:]))
    close(out.lap, fl.as_complex(lap))


@pytest.mark.parametrize("dims", [None, [0, 1, 2], [3, 1]])
def test_dims_and_gradient_free_mode(dims):
    net = fl.mlp([4, 16, 16, 2])
    x = torch.randn(8, 4)
    _, g0, h0 = func_derivatives(net, x)
    index = list(range(4)) if dims is None else dims
    lap0 = sum(h0[..., i, i] for i in index)
    out = fl.forward_laplacian(net, x, dims=dims)
    close(out.lap, lap0), close(out.grad, g0)
    light = fl.forward_laplacian(net, x, dims=dims, grad=False)
    close(light.lap, lap0)
    assert light.grad is None


def _coefficients(kind, n, k):
    m = torch.randn(k, k)
    mn = torch.randn(n, k, k)
    return {
        "diag": torch.rand(k) + 0.1,
        "diag_per_point": torch.rand(n, k) + 0.1,
        "full": m @ m.T,
        "indefinite_nonsymmetric": m,
        "full_per_point": mn @ mn.mT,
    }[kind]


def _dense(A, n, k):
    if A.shape == (k, k):
        return A.expand(n, k, k)
    return A if A.ndim == 3 else torch.diag_embed(A.expand(n, k))


@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("dims", [None, [3, 0, 1]])
@pytest.mark.parametrize(
    "kind", ["diag", "diag_per_point", "full", "indefinite_nonsymmetric", "full_per_point"]
)
def test_diffusion_operator(kind, dims, grad):
    n, d = 10, 4
    index = list(range(d)) if dims is None else dims
    k = len(index)
    net = fl.mlp([d, 16, 16, 2], "gelu")
    x = torch.randn(n, d)
    _, g0, h0 = func_derivatives(net, x)
    A, b = _coefficients(kind, n, k), torch.randn(n, k)
    h, g = h0[:, :, index][:, :, :, index], g0[..., index]
    expected = 0.5 * torch.einsum("nij,nmij->nm", _dense(A, n, k), h) + torch.einsum("ni,nmi->nm", b, g)
    out = fl.forward_operator(net, x, A=A, drift=b, dims=dims, grad=grad)
    close(out.lap, expected)
    if grad:
        close(out.grad, g0)


@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("per_point", [True, False])
def test_low_rank_sigma(per_point, grad):
    n, d, r = 10, 5, 2
    net = fl.mlp([d, 16, 1], "silu")
    x = torch.randn(n, d)
    sigma = torch.randn(n, d, r) if per_point else torch.randn(d, r)
    b = torch.randn(d)
    _, g0, h0 = func_derivatives(net, x)
    a = (sigma @ sigma.mT).expand(n, d, d)
    expected = 0.5 * torch.einsum("nij,nmij->nm", a, h0) + g0 @ b
    close(fl.forward_operator(net, x, sigma=sigma, drift=b, grad=grad).lap, expected)


def test_laplacian_is_special_case():
    net, x = fl.mlp([3, 16, 2]), torch.randn(6, 3)
    a = fl.forward_operator(net, x, A=torch.full((3,), 2.0))
    close(a.lap, fl.forward_laplacian(net, x).lap)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: 2 - x[..., :1] / 3 + 1.5 * x[..., 1:2],
        lambda x: x[..., :1] * x[..., 1:2] * x,
        lambda x: x / (2 + x[..., :1] ** 2),
        lambda x: 1 / (3 + torch.sin(x)),
        lambda x: torch.reciprocal(torch.exp(x)) + x**3 - x**1 + x**0,
        lambda x: torch.sigmoid(x) * torch.cos(x) - torch.square(x),
        lambda x: nn.functional.gelu(x, approximate="tanh"),
        lambda x: torch.sum(x, dim=-1, keepdim=True) * torch.cat([x, -x], dim=-1),
        lambda x: (x - torch.tensor([1.0, 2.0, 3.0])) * torch.tensor([0.5, 0.1, 2.0]),
        lambda x: torch.tensor([1.0, 2.0, 3.0]) - torch.tensor([0.5, 0.1, 2.0]) * x,
        lambda x: torch.tanh(x).sum(-1, keepdim=True) + torch.zeros(3),
    ],
)
def test_jet_arithmetic(fn):
    x = torch.randn(7, 3)
    f0, g0, h0 = func_derivatives(fn, x)
    out = fl.forward_laplacian(fn, x)
    close(out.value, f0), close(out.grad, g0)
    close(out.lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1), 1e-11)


def test_custom_module_with_skip_connection():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b, self.c = nn.Linear(3, 12), nn.Linear(12, 12), nn.Linear(12, 1, bias=False)

        def forward(self, x):
            h = torch.tanh(self.a(x))
            return self.c(h + nn.functional.silu(self.b(h)))

    net, x = Net(), torch.randn(8, 3)
    f0, g0, h0 = func_derivatives(net, x)
    out = fl.forward_laplacian(net, x)
    close(out.value, f0), close(out.grad, g0)
    close(out.lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1))


@pytest.mark.parametrize(
    "make",
    [
        lambda: fl.FourierTimeEmbedding(3, period=2.0, harmonics=4),
        lambda: fl.FourierTimeEmbedding(3, period=2.0, harmonics=2, time_dim=0, keep_time=True),
        lambda: fl.FourierFeatures(3, 6, scale=0.3),
        lambda: fl.BoundaryLayerFeatures([0.0] * 3, [1.0] * 3, eps=0.2),
    ],
)
def test_features(make):
    features = make()
    net = nn.Sequential(features, fl.mlp([features.out_features, 16, 2]))
    x = torch.rand(8, 3)
    f0, g0, h0 = func_derivatives(net, x)
    out = fl.forward_laplacian(net, x)
    close(out.value, f0), close(out.grad, g0)
    close(out.lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1))


def test_fourier_embedding_is_periodic():
    emb = fl.FourierTimeEmbedding(2, period=1.5, harmonics=3)
    net = nn.Sequential(emb, fl.mlp([emb.out_features, 8, 1]))
    x = torch.randn(5, 2)
    assert torch.allclose(net(x), net(x + torch.tensor([0.0, 1.5])), atol=1e-13)


def test_box_envelope_vanishes_on_faces_and_differentiates():
    net = fl.BoxEnvelope(fl.mlp([3, 16, 1]), [-1.0, 0.0], [1.0, 2.0], dims=[0, 1])
    x = torch.rand(8, 3)
    f0, g0, h0 = func_derivatives(net, x)
    out = fl.forward_laplacian(net, x)
    close(out.value, f0), close(out.grad, g0)
    close(out.lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1))
    x[:4, 0], x[4:, 1] = -1.0, 2.0
    assert net(x).abs().max() == 0


def test_feature_constants_survive_a_change_of_precision():
    wall = 3.141592653589793
    torch.set_default_dtype(torch.float32)
    emb = fl.FourierTimeEmbedding(1, period=0.7, harmonics=3).double()
    box = fl.BoxEnvelope(torch.nn.Identity(), [0.1], [wall]).double()
    layer = fl.BoundaryLayerFeatures([0.1], [wall], eps=1e-3).half().double()
    t = torch.rand(20, 1, dtype=torch.float64)
    x = torch.tensor([[0.1], [wall]], dtype=torch.float64)
    torch.testing.assert_close(emb(t), emb(t + 0.7), atol=1e-13, rtol=0)
    assert box(x).abs().max() == 0
    assert layer(x)[0, 1] == layer(x)[1, 2] == 1


def test_loaded_feature_constants_are_kept():
    box = fl.BoxEnvelope(torch.nn.Identity(), [0.0], [1.0])
    box.load_state_dict({"lower": torch.tensor([0.5]), "upper": torch.tensor([2.0])})
    assert box.float().double().lower.item() == 0.5


def test_parameter_gradients_flow_through():
    net, x = fl.mlp([3, 16, 16, 1]), torch.randn(9, 3)
    out = fl.forward_laplacian(net, x)
    ours = torch.autograd.grad((out.lap**2).sum(), list(net.parameters())[:-1])
    y = x.clone().requires_grad_(True)
    g = torch.autograd.grad(net(y).sum(), y, create_graph=True)[0]
    lap = sum(torch.autograd.grad(g[:, i].sum(), y, create_graph=True)[0][:, i] for i in range(3))
    theirs = torch.autograd.grad((lap**2).sum(), list(net.parameters())[:-1])
    for a, b in zip(ours, theirs, strict=True):
        close(a, b)


ELEMENTWISE = {
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "silu": nn.functional.silu,
    "gelu": nn.functional.gelu,
    "gelu_tanh": lambda h: nn.functional.gelu(h, approximate="tanh"),
    "sin": torch.sin,
    "cos": torch.cos,
    "exp": torch.exp,
    "square": torch.square,
    "reciprocal": lambda h: torch.reciprocal(h + 3),
}
RULES = {"gelu": fltorch.laplacian._gelu, "gelu_tanh": fltorch.laplacian._gelu_tanh}
OPERATORS = {
    "laplacian": lambda n: {},
    "slice": lambda n: {"dims": [0, 1]},
    "list": lambda n: {"dims": [2, 0]},
    "diag": lambda n: {"A": torch.rand(n, 3), "drift": torch.randn(3)},
    "full": lambda n: {"A": torch.randn(n, 3, 3), "drift": torch.randn(n, 3)},
}


@pytest.mark.parametrize("operator", OPERATORS)
@pytest.mark.parametrize("name", ELEMENTWISE)
def test_fused_backward_matches_generic_rule(name, operator):
    """First and second parameter derivatives against plain autograd through Jet.apply."""
    w = torch.randn(4, 3, requires_grad=True)
    x = 0.3 * torch.randn(6, 3)
    kwargs = OPERATORS[operator](6)
    propagate = fl.forward_operator if "A" in kwargs else fl.forward_laplacian
    rule = RULES.get(name) or getattr(fltorch.laplacian, f"_{name}")

    def generic(h):
        h = h + 3 if name == "reciprocal" else h
        return h.apply(*rule(h.value))

    def derivatives(activation):
        out = propagate(lambda y: activation(nn.functional.linear(y, w)), x, **kwargs)
        s = (out.lap**2).sum() + (out.grad**3).sum() + out.value.sin().sum()
        g = torch.autograd.grad(s, w, create_graph=True)[0]
        return out.lap, g, torch.autograd.grad((g**2).sum(), w)[0]

    for a, b in zip(derivatives(ELEMENTWISE[name]), derivatives(generic), strict=True):
        close(a.detach(), b.detach())


def test_learnable_coefficients_receive_gradients():
    net, x = fl.mlp([2, 8, 1]), torch.randn(5, 2)
    A = torch.tensor([0.5, 2.0], requires_grad=True)
    _, _, h = func_derivatives(net, x)
    fl.forward_operator(net, x, A=A).lap.sum().backward()
    close(A.grad, 0.5 * h.diagonal(dim1=-2, dim2=-1).sum((0, 1)).detach())


def test_composes_with_torch_func():
    from torch.func import functional_call, grad, vmap

    net, x = fl.mlp([3, 8, 8, 1], "silu"), torch.randn(5, 3)
    params = dict(net.named_parameters())

    def lap(p, y):
        return fl.forward_laplacian(lambda z: functional_call(net, p, (z,)), y[None]).lap.sum()

    per_point = vmap(grad(lap), in_dims=(None, 0))(params, x)
    total = torch.autograd.grad(fl.forward_laplacian(net, x).lap.sum(), net[0].weight)[0]
    close(per_point["0.weight"].sum(0).detach(), total)


def test_known_laplacian():
    x = torch.rand(6, 4)

    def u(y):
        s = torch.sin(math.pi * y)
        return s[..., :1] * s[..., 1:2] * s[..., 2:3] * s[..., 3:]

    close(fl.forward_laplacian(u, x).lap, -4 * math.pi**2 * u(x))


def test_unsupported_operations_raise():
    x = torch.randn(4, 3)
    for bad in (torch.relu, torch.erf, lambda y: y[0], lambda y: torch.sum(y), nn.LayerNorm(3)):
        with pytest.raises(NotImplementedError):
            fl.forward_laplacian(bad, x)
    with pytest.raises(TypeError):
        fl.forward_laplacian(lambda y: x, x)
    with pytest.raises(ValueError):
        fl.forward_laplacian(lambda y: y * torch.ones(5, 4, 3), x)


def test_bad_arguments_raise():
    net, x = fl.mlp([3, 4, 1]), torch.randn(4, 3)
    for kwargs in (
        {},
        {"A": torch.eye(3), "sigma": torch.eye(3)},
        {"A": torch.eye(2)},
        {"A": torch.eye(3), "drift": torch.ones(2)},
        {"sigma": torch.ones(2, 2)},
    ):
        with pytest.raises(ValueError):
            fl.forward_operator(net, x, **kwargs)
    for dims in ([], [0, 0], [3]):
        with pytest.raises(ValueError):
            fl.forward_laplacian(net, x, dims=dims)
    with pytest.raises(ValueError):
        fl.forward_laplacian(net, x[0])
    with pytest.raises(ValueError):
        fl.forward_laplacian(net, x, complex_output=True)


class PairNetwork(torch.nn.Module):
    """A network shared by all particles, with reshaping, stacking, distances and logarithms."""

    def __init__(self, particles):
        super().__init__()
        self.particles, self.net = particles, fl.mlp([3, 7, 1], "silu")

    def forward(self, x):
        r = torch.sqrt(torch.square(x.reshape(-1, self.particles, 3)).sum(-1) + 0.1)
        out = self.net(torch.stack([r, torch.log(r), torch.nn.functional.softplus(r)], -1))
        return out.sum(1) + out.reshape(-1, self.particles).sum(-1, keepdim=True) ** 2


def test_features_shared_between_particles(device):
    net, x = PairNetwork(4).to(device), torch.randn(9, 12, device=device)
    f, g, h = func_derivatives(net, x)
    out = fl.forward_laplacian(net, x)
    assert rel(out.value, f) < TOL
    assert rel(out.grad, g) < TOL
    assert rel(out.lap, h.diagonal(dim1=-2, dim2=-1).sum(-1)) < TOL


@pytest.mark.parametrize("dims", [None, [1]])
def test_local_derivatives_match_the_whole_system(dims, device):
    """``u(x) = sum_i phi(x_i, x_{i+1})`` from two directions per pair instead of six."""
    phi = fl.mlp([2, 8, 1], "sin").to(device)
    x = torch.randn(5, 6, dtype=torch.float64, device=device)
    pairs = torch.stack([x, x.roll(-1, 1)], -1)
    local = fl.forward_laplacian(phi, pairs, dims=dims)
    flat = fl.forward_laplacian(phi, pairs.reshape(-1, 2), dims=dims)
    assert local.grad.shape == (5, 6, 1, 2)
    for a, b in zip(local, flat, strict=True):
        torch.testing.assert_close(a.reshape(b.shape), b)
    if dims is None:
        full = torch.func.vmap(torch.func.hessian(lambda y: phi(torch.stack([y, y.roll(-1)], -1)).sum()))(x)
        torch.testing.assert_close(local.lap.sum((1, 2)), full.diagonal(dim1=1, dim2=2).sum(1))


def test_softplus_beta():
    def f(x):
        return torch.nn.functional.softplus(x, beta=3.0)

    x = torch.randn(9, 1)
    assert rel(fl.forward_laplacian(f, x).lap, func_derivatives(f, x)[2].reshape(9, 1)) < TOL


def test_noncontiguous_dims(device):
    net, x = fl.mlp([5, 8, 2]).to(device), torch.randn(6, 5, device=device)
    h = func_derivatives(net, x)[2].diagonal(dim1=-2, dim2=-1)
    for grad in (True, False):
        assert (
            rel(fl.forward_laplacian(net, x, dims=[4, 0, 2], grad=grad).lap, h[..., [0, 2, 4]].sum(-1)) < TOL
        )


def test_points_axis_is_protected():
    x = torch.randn(4, 6)
    for f in (lambda x: x.sum(0), lambda x: x.reshape(2, 12), lambda x: torch.stack([x, x], 0)):
        with pytest.raises(NotImplementedError):
            fl.forward_laplacian(f, x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_runs_inside_a_cuda_graph():
    net, x = fl.mlp([5, 16, 1]).cuda(), torch.randn(50, 5, device="cuda")
    A, b = torch.rand(3, 3, device="cuda"), torch.rand(3, device="cuda")

    def f():
        lap = fl.forward_laplacian(net, x, dims=[0, 3]).lap
        op = fl.forward_operator(net, x, A=A, drift=b, dims=[0, 2, 4]).lap
        return torch.autograd.grad((lap + op).square().sum(), net[0].weight)[0]

    expected = f()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = f()
    graph.replay()
    assert rel(out, expected) < TOL
