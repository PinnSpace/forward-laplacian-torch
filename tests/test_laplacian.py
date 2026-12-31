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
    "mish": nn.functional.mish,
    "erf": torch.erf,
    "erfc": torch.erfc,
    "atan": torch.atan,
    "sinh": torch.sinh,
    "cosh": torch.cosh,
    "asinh": torch.asinh,
    "log1p": lambda h: torch.log1p(h + 3),
    "expm1": torch.expm1,
    "rsqrt": lambda h: torch.rsqrt(h + 3),
}
SHIFTED = ("reciprocal", "log1p", "rsqrt")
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
        h = h + 3 if name in SHIFTED else h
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
    for bad in (torch.relu, torch.abs, lambda y: y[0], lambda y: torch.sum(y), nn.BatchNorm1d(3)):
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


# -- shortcuts for the first layer of an nn.Sequential ---------------------------
def _plain(net):
    """The same function without the shortcuts, which need an ``nn.Sequential``."""
    return lambda x: net(x)


def _all_derivatives(net, x, inputs, propagate=fl.forward_laplacian, **kwargs):
    """The outputs, and first and second derivatives of a function of them in ``inputs``."""
    out = [t for t in propagate(net, x, **kwargs) if t is not None]
    real = [torch.view_as_real(t) if t.is_complex() else t for t in out]
    s = sum((t**2).sum() + t.sin().sum() for t in real)
    first = torch.autograd.grad(s, inputs, create_graph=True)
    second = torch.autograd.grad(sum((g**2).sum() for g in first), inputs)
    return [t.detach() for t in (*out, *first, *second)]


def _same_derivatives(net, x, inputs, **kwargs):
    ours = _all_derivatives(net, x, inputs, **kwargs)
    for a, b in zip(ours, _all_derivatives(_plain(net), x, inputs, **kwargs), strict=True):
        close(a, b)


@pytest.fixture
def always_qr(monkeypatch):
    """Use the QR factorisation for small batches as well, and count the uses."""
    calls = []
    apply = fltorch.laplacian._QR.apply
    monkeypatch.setattr(fltorch.laplacian, "QR_MIN_SAVING", {"cpu": 0, "cuda": 0})
    monkeypatch.setattr(fltorch.laplacian._QR, "apply", lambda W: calls.append(W.shape) or apply(W))
    return calls


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grad": True},
        {"grad": False},
        {"grad": True, "complex_output": True},
        {"grad": False, "dims": list(range(40))},
        {"grad": False, "dims": list(range(127, 0, -3)), "complex_output": True},
        {"grad": True, "dims": list(range(127, -1, -1))},
    ],
)
def test_wide_first_layer(kwargs, always_qr, device):
    net = fl.mlp([128, 32, 32, 2], "silu").to(device)
    x = torch.randn(7, 128, device=device, requires_grad=True)
    _same_derivatives(net, x, [x, *net.parameters()], **kwargs)
    assert always_qr == [(32, len(kwargs.get("dims", range(128))))]


@pytest.mark.parametrize("activation", [*ACTIVATIONS, "mish", nn.Sigmoid(), nn.GELU("tanh")])
@pytest.mark.parametrize("grad", [True, False])
def test_shallow_contraction(activation, grad, device):
    net = fl.mlp([8, 13, 4], activation).to(device)
    x = torch.randn(5, 2, 8, device=device, requires_grad=True)
    _same_derivatives(net, x, [x, *net.parameters()], dims=[5, 1, 3], grad=grad, complex_output=True)


@pytest.fixture
def contractions(monkeypatch):
    """Force the size cutoffs and check which calls actually take a shortcut."""
    calls = []
    readout = fltorch.laplacian._readout

    def record(last, f, lap, derivatives, complex_output):
        calls.append(len(derivatives))
        return readout(last, f, lap, derivatives, complex_output)

    monkeypatch.setattr(fltorch.laplacian, "_readout", record)
    for name in ("_PAIR_MIN", "_DIRECTION_MIN"):
        monkeypatch.setattr(fltorch.laplacian, name, {"cpu": 0, "cuda": 0})
    return calls


@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("dims", [None, [8, 3, 5, 1]])
def test_two_hidden_contraction(contractions, grad, dims, device):
    net = fl.mlp([9, 4, 8, 2], "silu").to(device)
    net[3] = nn.Tanh()
    with torch.no_grad():
        net[0].weight[1].copy_(net[0].weight[0])
    x = torch.randn(10, 9, device=device, requires_grad=True)
    _same_derivatives(net, x, [x, *net.parameters()], dims=dims, grad=grad, complex_output=True)
    assert contractions == [2 if grad else 0]


@pytest.mark.parametrize("kind", ["partial", "constant", "per_point"])
def test_few_directions_full_gradient(contractions, kind, device):
    net = fl.mlp([20, 7, 9, 6, 2], "sin").to(device)
    net[3] = nn.Sigmoid()
    x = torch.randn(5, 20, device=device, requires_grad=True)
    inputs = [x, *net.parameters()]
    if kind == "partial":
        _same_derivatives(net, x, inputs, dims=[9, 3, 7], complex_output=True)
    else:
        batch = (5,) if kind == "per_point" else ()
        sigma = torch.randn(*batch, 6, 2, device=device, requires_grad=True)
        b = torch.randn(*batch, 6, device=device, requires_grad=True)
        _same_derivatives(
            net,
            x,
            [*inputs, sigma, b],
            propagate=fl.forward_operator,
            sigma=sigma,
            drift=b,
            dims=[9, 3, 7, 1, 5, 4],
            complex_output=True,
        )
    assert contractions == [3]


def test_contractions_respect_hooks(contractions):
    net = fl.mlp([20, 4, 8, 1])
    x = torch.randn(10, 20)
    seen = []
    with net[3].register_forward_hook(lambda *args: seen.append(True)):
        fl.forward_laplacian(net, x)
        fl.forward_laplacian(net, x, dims=[3])
        fl.forward_operator(net, x, sigma=torch.randn(20, 2))
    assert seen == [True] * 3
    assert not contractions


@pytest.mark.parametrize("grad", [True, False])
def test_projected_operator(monkeypatch, device, grad):
    monkeypatch.setattr(fltorch.laplacian, "QR_MIN_SAVING", {"cpu": 0, "cuda": 0})
    net = fl.mlp([18, 4, 6, 2]).to(device)
    with torch.no_grad():
        net[0].weight[1].zero_()
    x = torch.randn(5, 18, device=device, requires_grad=True)
    A = torch.randn(9, 9, device=device, requires_grad=True)
    drift = torch.randn(5, 9, device=device, requires_grad=True)
    _same_derivatives(
        net,
        x,
        [x, A, drift, *net.parameters()],
        propagate=fl.forward_operator,
        A=A,
        drift=drift,
        dims=range(17, 0, -2),
        grad=grad,
        complex_output=True,
    )


@pytest.mark.parametrize("grad", [True, False])
def test_shallow_laplacian_bias_gradient(grad):
    net = fl.mlp([3, 8, 1])
    lap = fl.forward_laplacian(net, torch.randn(5, 3), grad=grad).lap
    (bias_grad,) = torch.autograd.grad(lap.sum(), net[-1].bias)
    assert torch.equal(bias_grad, torch.zeros_like(bias_grad))


def test_projected_partial_laplacian(monkeypatch):
    monkeypatch.setattr(fltorch.laplacian, "QR_MIN_SAVING", {"cpu": 0})
    net = fl.mlp([18, 4, 6, 2])
    x = torch.randn(5, 18, requires_grad=True)
    _same_derivatives(net, x, [x, *net.parameters()], dims=[7, 4, 1])


def test_wide_first_layer_matches_torch_func(always_qr, device):
    net, x = fl.mlp([20, 6, 6, 2]).to(device), torch.randn(5, 20, device=device)
    f, g, h = func_derivatives(net, x)
    out = fl.forward_laplacian(net, x)
    assert len(always_qr) == 1
    close(out.value, f), close(out.grad, g), close(out.lap, h.diagonal(dim1=-2, dim2=-1).sum(-1))


def test_wide_first_layer_alone(always_qr):
    net, x = nn.Sequential(nn.Linear(9, 4)), torch.randn(5, 9)
    for grad in (True, False):
        out = fl.forward_laplacian(net, x, grad=grad, complex_output=True)
        assert out.lap.abs().max() == 0 and out.lap.is_complex()
        close(out.value, fl.as_complex(net(x)))
    grad = fl.forward_laplacian(net, x).grad
    close(grad, net[0].weight.expand(5, 4, 9))
    assert len(always_qr) == 3


def test_wide_first_layer_is_not_used_with_inactive_coordinates(always_qr):
    net, x = fl.mlp([20, 6, 1]), torch.randn(5, 20)
    _same_derivatives(net, x, list(net.parameters()), dims=[0, 3, 4])
    assert not always_qr


def test_small_batches_skip_the_factorisation(monkeypatch):
    monkeypatch.setattr(fltorch.laplacian._QR, "apply", None)
    fl.forward_laplacian(fl.mlp([20, 6, 1]), torch.randn(5, 20))


@pytest.mark.parametrize("defect", ["zero", "zero row", "equal rows"])
def test_wide_first_layer_without_full_rank(defect, always_qr, device):
    net, x = fl.mlp([12, 5, 5, 1]).to(device), torch.randn(6, 12, device=device)
    with torch.no_grad():
        W = net[0].weight
        W[1] = W[0] if defect == "equal rows" else 0
        W.mul_(0 if defect == "zero" else 1)
    params = list(net.parameters())

    def gradients(f, use_grad):
        out = fl.forward_laplacian(f, x)
        s = (out.lap + 1).square().sum() + out.value.sin().sum()
        return torch.autograd.grad(s + out.grad.square().sum() if use_grad else s, params)

    for a, b in zip(gradients(net, False), gradients(_plain(net), False), strict=True):
        close(a, b)
    # The gradient in all coordinates needs full rank; its failure must not go unnoticed.
    assert gradients(net, True)[0].isnan().all()


def test_wide_first_layer_composes_with_torch_func(always_qr):
    from torch.func import functional_call, grad, vmap

    class Lap(nn.Module):
        def __init__(self, shortcut):
            super().__init__()
            self.net, self.shortcut = fl.mlp([8, 4, 4, 1], "silu"), shortcut

        def forward(self, y):
            out = fl.forward_laplacian(self.net if self.shortcut else _plain(self.net), y)
            return out.lap.sum() + (out.grad**3).sum()

    a, b = Lap(True), Lap(False)
    b.load_state_dict(a.state_dict())
    x = torch.randn(5, 8)
    params = {k: torch.stack([v, 1.1 * v, v.flip(0)]).detach() for k, v in a.named_parameters()}

    def per_model_and_point(module):
        f = grad(lambda p, y: functional_call(module, p, (y[None],)))
        return vmap(vmap(f, in_dims=(None, 0)), in_dims=(0, None))(params, x)

    ours, theirs = per_model_and_point(a), per_model_and_point(b)
    assert always_qr
    for k in ours:
        close(ours[k], theirs[k])


@pytest.mark.parametrize("shape", [(6, 5), (6, 3, 5), (4, 3, 2, 5)])
@pytest.mark.parametrize("dims", [None, [1, 2], [4, 0]])
@pytest.mark.parametrize("grad", [True, False])
def test_analytic_linear_and_fourier_layers(shape, dims, grad, device):
    x = torch.randn(shape, device=device, requires_grad=True)
    fourier = fl.FourierFeatures(5, 6, scale=0.2)
    for net in (fl.mlp([5, 9, 9, 2]), nn.Sequential(fourier, nn.Linear(12, 7), nn.Tanh(), nn.Linear(7, 2))):
        net.to(device)
        _same_derivatives(net, x, [x, *net.parameters()], dims=dims, grad=grad)


@pytest.mark.parametrize("dims", [None, [2, 0]])
@pytest.mark.parametrize("first", ["linear", "fourier"])
def test_analytic_layers_match_torch_func(first, dims):
    layers = [nn.Linear(3, 8)] if first == "linear" else [fl.FourierFeatures(3, 4, scale=0.3)]
    net, x = nn.Sequential(*layers, nn.Tanh(), nn.Linear(8, 2)), torch.randn(6, 3)
    f, g, h = func_derivatives(net, x)
    out = fl.forward_laplacian(net, x, dims=dims)
    close(out.value, f), close(out.grad, g)
    close(out.lap, h.diagonal(dim1=-2, dim2=-1)[..., dims or [0, 1, 2]].sum(-1))


@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("dims", [None, [3, 0, 1]])
@pytest.mark.parametrize("drift", [None, "constant", "per point"])
@pytest.mark.parametrize(
    "kind", ["diag", "diag_per_point", "full", "full_per_point", "sigma", "sigma_per_point"]
)
@pytest.mark.parametrize("first", ["linear", "fourier"])
def test_analytic_layers_in_operators(first, kind, drift, dims, grad):
    n, k = 10, 4 if dims is None else 3
    x = torch.randn(n, 4, requires_grad=True)
    if kind.startswith("sigma"):
        kwargs = {"sigma": torch.randn(n, k, 2) if "point" in kind else torch.randn(k, 2)}
    else:
        kwargs = {"A": _coefficients(kind, n, k)}
    if drift:
        kwargs["drift"] = torch.randn(k) if drift == "constant" else torch.randn(n, k)
    net = fl.mlp([4, 6, 6, 2])
    if first == "fourier":
        net = nn.Sequential(fl.FourierFeatures(4, 3, scale=0.2), nn.Linear(6, 6), nn.Tanh(), nn.Linear(6, 2))
    inputs = [x, *net.parameters()]
    _same_derivatives(net, x, inputs, propagate=fl.forward_operator, dims=dims, grad=grad, **kwargs)


@pytest.mark.parametrize("per_point", [True, False])
@pytest.mark.parametrize("sequential", [True, False])
def test_learnable_sigma_has_exact_derivatives(sequential, per_point, device):
    """First and second derivatives in ``sigma``, against ``1/2 tr(sigma sigma^T H)``."""
    net = fl.mlp([4, 7, 7, 2], "gelu").to(device)
    x = torch.randn(6, 4, device=device)
    sigma = torch.randn((6, 3, 2) if per_point else (3, 2), device=device, requires_grad=True)
    dims = [3, 0, 1]
    h = func_derivatives(net, x)[2].detach()[:, :, dims][..., dims]

    def derivatives(lap):
        g = torch.autograd.grad((lap**3).sum(), sigma, create_graph=True)[0]
        return lap.detach(), g.detach(), torch.autograd.grad((g**2).sum(), sigma)[0]

    f = net if sequential else _plain(net)
    ours = derivatives(fl.forward_operator(f, x, sigma=sigma, dims=dims, grad=False).lap)
    a = (sigma @ sigma.mT).expand(6, 3, 3)
    for u, v in zip(ours, derivatives(0.5 * torch.einsum("nij,nmij->nm", a, h)), strict=True):
        close(u, v)


def test_hooks_and_subclasses_see_the_first_layer():
    class Doubled(nn.Linear):
        def forward(self, x):
            return 2 * super().forward(x)

    x = torch.randn(5, 3)
    net = nn.Sequential(Doubled(3, 6), nn.Tanh(), nn.Linear(6, 1))
    close(fl.forward_laplacian(net, x).value, net(x))
    for target in (lambda net: net[0], lambda net: net):
        net, calls = fl.mlp([3, 6, 1]), []
        target(net).register_forward_hook(lambda m, args, out, calls=calls: calls.append(type(out)))
        fl.forward_laplacian(net, x)
        assert calls == [fl.Jet]


# -- elementwise functions --------------------------------------------------------
@pytest.mark.parametrize("operator", OPERATORS)
def test_backward_in_pieces(operator, device):
    """Enough points for the backward pass to run over several slices of them."""
    n = 40_000 if device.type == "cuda" else 4000
    x = torch.randn(n, 3, device=device)
    kwargs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in OPERATORS[operator](n).items()
    }
    propagate = fl.forward_operator if "A" in kwargs else fl.forward_laplacian
    net = fl.mlp([3, 64, 64, 1], "silu").to(device)
    params = list(net.parameters())

    def gradients(create_graph):
        out = propagate(net, x, **kwargs)
        s = (out.lap**2).mean() + (out.grad**3).mean() + out.value.sin().mean()
        return torch.autograd.grad(s, params, create_graph=create_graph)

    for a, b in zip(gradients(False), gradients(True), strict=True):
        close(a, b.detach())


def test_evaluation_without_a_graph():
    net, x = fl.mlp([3, 8, 8, 2], "gelu"), torch.randn(9, 3)
    expected = fl.forward_laplacian(net, x)
    with torch.no_grad():
        out = fl.forward_laplacian(net, x)
    assert out.lap.grad_fn is None and expected.lap.grad_fn is not None
    for a, b in zip(out, expected, strict=True):
        close(a, b.detach())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
@pytest.mark.parametrize("grad", [True, False])
def test_first_layer_shortcuts_inside_a_cuda_graph(grad, always_qr):
    wide = fl.mlp([40, 8, 8, 1]).cuda()
    fourier = nn.Sequential(fl.FourierFeatures(40, 5, scale=0.1), nn.Linear(10, 1)).cuda()
    sigma, x = torch.randn(40, 3, device="cuda"), torch.randn(50, 40, device="cuda")

    def f():
        outs = [fl.forward_laplacian(net, x, grad=grad) for net in (wide, fourier)]
        outs.append(fl.forward_operator(wide, x, sigma=sigma, grad=grad))
        s = sum(o.lap.square().sum() + (o.grad.square().sum() if grad else 0) for o in outs)
        return torch.autograd.grad(s, wide[0].weight)[0]

    expected = f()
    torch.cuda.set_sync_debug_mode("error")
    try:
        f()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = f()
    graph.replay()
    assert always_qr
    assert rel(out, expected) < TOL


# -- networks and features for scientific problems ------------------------------------
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_modified_mlp(activation, device):
    net = fl.ModifiedMLP([3, 12, 12, 12, 2], activation).to(device)
    x = torch.randn(9, 3, device=device)
    act = net.activation
    u, v, h = act(net.u(x)), act(net.v(x)), act(net.first(x))
    for layer in net.hidden:
        z = act(layer(h))
        h = (1 - z) * u + z * v
    close(net(x), net.out(h))
    f, g, lap = fl.forward_laplacian(net, x)
    f0, g0, h0 = func_derivatives(net, x)
    close(f, f0), close(g, g0), close(lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1))
    assert sum(isinstance(m, nn.Linear) for m in net.modules()) == 6


def test_modified_mlp_trains_with_the_layerwise_jacobian():
    net, x = fl.ModifiedMLP([1, 10, 10, 1]), torch.linspace(0, 1, 40).unsqueeze(1)

    def residual():
        return [fl.forward_laplacian(net, x).lap + math.pi**2 * torch.sin(math.pi * x), 10 * net(x[::39])]

    opt = fl.LevenbergMarquardt(net, jacobian="layerwise")
    for _ in range(40):
        opt.step(residual)
    assert (net(x) - torch.sin(math.pi * x)).abs().max() < 1e-3


def test_modified_mlp_bad_sizes():
    for sizes in ([2, 1], [2, 8, 9, 1]):
        with pytest.raises(ValueError):
            fl.ModifiedMLP(sizes)
    with pytest.raises(ValueError, match="activation"):
        fl.ModifiedMLP([2, 8, 1], "relu6")


@pytest.mark.parametrize("bias", [True, False])
def test_factorised_linear_layer(bias, device):
    layer = fl.RWFLinear(4, 6, bias=bias, mean=0.7, std=0.2).to(device)
    assert layer.s.shape == (6, 1) and layer.V.shape == (6, 4) and (layer.bias is not None) == bias
    close(layer.weight, torch.exp(layer.s) * layer.V)
    net = nn.Sequential(layer, nn.Tanh(), fl.RWFLinear(6, 2).to(device))
    x = torch.randn(9, 4, device=device)
    f, g, lap = fl.forward_laplacian(net, x)
    f0, g0, h0 = func_derivatives(net, x)
    close(f, f0), close(g, g0), close(lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1))
    assert all(p.grad is None for p in net.parameters())
    lap.sum().backward()
    assert layer.s.grad.abs().max() > 0 and layer.V.grad.abs().max() > 0


def test_factorised_linear_layer_starts_like_mlp():
    layer = fl.RWFLinear(300, 200, mean=2.0, std=0.1)
    bound = math.sqrt(6 / 500)
    assert layer.weight.abs().max() <= bound * (1 + 1e-12)
    assert layer.weight.std().item() == pytest.approx(bound / math.sqrt(3), rel=0.02)
    assert layer.s.mean().item() == pytest.approx(2, abs=0.05) and not layer.bias.any()


@pytest.mark.parametrize("symmetric", [True, False])
def test_pair_features(symmetric, device):
    features = fl.PairFeatures(symmetric)
    pairs = torch.randn(7, 5, 2, device=device)
    a, b = pairs.unbind(-1)
    out = features(pairs)
    assert out.shape[-1] == features.out_features
    close(out[..., :2], torch.stack([a**2 + b**2, a * b], -1))
    if not symmetric:
        close(out[..., 2], a - b)
    net = nn.Sequential(features, fl.mlp([features.out_features, 8, 1])).to(device)
    x = pairs[:, 0]
    f, g, lap = fl.forward_laplacian(net, x)
    f0, g0, h0 = func_derivatives(net, x)
    close(f, f0), close(g, g0), close(lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1))
    if symmetric:
        close(net(x.flip(-1)), net(x)), close(net(-x), net(x))
    with pytest.raises(ValueError, match="pairs"):
        features(torch.randn(3, 4, device=device))


def _affine_data(device="cpu"):
    x = torch.randn(200, 3, device=device) * torch.tensor([1e-3, 1.0, 1e4], device=device) + 5
    y = torch.stack([1e3 * x[:, 1], 7 + 1e-4 * x[:, 0]], 1)
    return x, y


def test_affine_model(device):
    x, y = _affine_data(device)
    net = fl.mlp([3, 8, 2]).to(device)
    model = fl.AffineModel.from_data(net, x, y)
    z = (x - x.mean(0)) / x.std(0)
    close(model.normalized(x), net(z), 1e-9)
    close(model(x), y.mean(0) + y.std(0) * net(z), 1e-9)
    close(model.residual(x, y), net(z) - (y - y.mean(0)) / y.std(0), 1e-9)
    close(model.residual(x, y) * model.y_scale, model(x) - y, 1e-9)
    close(model(x), fl.AffineModel(net, x.mean(0), x.std(0), y.mean(0), y.std(0)).to(device)(x), 1e-12)
    f, g, lap = fl.forward_laplacian(model, x[:6])
    f0, g0, h0 = func_derivatives(model, x[:6])
    close(f, f0), close(g, g0, 1e-9), close(lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1), 1e-9)


def test_affine_model_constants():
    torch.set_default_dtype(torch.float32)
    model = fl.AffineModel(fl.mlp([1, 4, 1]), [0.1], [0.3], 0.7, 1.1).double()
    expected = torch.tensor([0.1, 0.3, 0.7, 1.1], dtype=torch.float64)
    constants = [model.x_mean, model.x_scale, model.y_mean, model.y_scale]
    assert torch.equal(torch.cat([c.reshape(1) for c in constants]), expected)
    x, y = (t.float() for t in _affine_data())
    model = fl.AffineModel.from_data(fl.mlp([3, 4, 2]), x, y)
    assert model(x).dtype == torch.float32 and model.x_scale.dtype == torch.float32
    assert torch.equal(model.double().x_scale, x.double().std(0))
    # A constant column, or a single point, has no scale of its own.
    flat = fl.AffineModel.from_data(fl.mlp([3, 4, 2]), torch.ones(5, 3), y[:5])
    single = fl.AffineModel.from_data(fl.mlp([3, 4, 2]), x[:1], y[:1])
    assert torch.equal(flat.x_scale, torch.ones(3)) and torch.equal(single.y_scale, torch.ones(2))
    assert {"x_mean", "x_scale", "y_mean", "y_scale"} <= set(model.state_dict())
    for bad in ([0.0], [float("nan")]):
        with pytest.raises(ValueError, match="scales"):
            fl.AffineModel(fl.mlp([1, 4, 1]), [0.1], bad, 0.7, 1.1)


def test_affine_model_makes_badly_scaled_data_easy():
    x, y = _affine_data()
    model = fl.AffineModel.from_data(fl.mlp([3, 8, 2]), x, y)
    opt = fl.LevenbergMarquardt(model, scaling="marquardt")
    for _ in range(60):
        opt.step(lambda: model.residual(x, y))
    assert ((model(x) - y).std(0) / y.std(0)).max() < 1e-3


# -- rules for modern architectures ---------------------------------------------------
F = nn.functional


def _math_attention():
    """Attention in plain operations: the fused kernels lack the derivatives of the reference."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel(SDPBackend.MATH)


def _check_rule(f, x, inputs=(), reference=None, order=2, tol=TOL):
    """Value, gradient, Laplacian and a general operator of ``f`` against nested ``torch.func``.

    Then derivatives up to ``order`` in ``x`` and ``inputs`` of a function of them. ``reference``
    is ``f`` written in other operations, where those of PyTorch have wrong high derivatives.
    """
    n, d = x.shape
    x = x.clone().requires_grad_(True)
    inputs = [x, *inputs]
    A, b = torch.randn(d, d, device=x.device), torch.randn(d, device=x.device)

    def flat(y):
        return (reference or f)(y).reshape(len(y), -1)

    value, grad, hess = func_derivatives(flat, x)
    lap = hess.diagonal(dim1=-2, dim2=-1).sum(-1)
    op = 0.5 * torch.einsum("nmij,ij->nm", hess, A) + grad @ b
    ours = fl.forward_laplacian(f, x)
    assert ours.value.shape == f(x).shape
    ours = (
        ours.value.reshape(n, -1),
        ours.grad.reshape(n, -1, d),
        ours.lap.reshape(n, -1),
        fl.forward_operator(f, x, A=A, drift=b).lap.reshape(n, -1),
    )
    theirs = (value, grad, lap, op)
    weights = [torch.randn_like(t) for t in theirs]
    for _ in range(order + 1):
        for a, b in zip(ours, theirs, strict=True):
            close(a.detach(), b.detach(), tol)
        ours, theirs = (
            torch.autograd.grad(
                sum((w * t + 0.1 * t**2).sum() for w, t in zip(weights, ts, strict=False)),
                inputs,
                create_graph=True,
            )
            for ts in (ours, theirs)
        )
        weights = [torch.randn_like(t) for t in theirs]


def _tokens(x):
    """``(N, 3, 4)`` smooth features of ``(N, 2)`` points, with a Laplacian that is not zero."""
    M = torch.linspace(-1, 1.3, 24, dtype=x.dtype, device=x.device).cos().view(2, 12)
    return torch.sin(x @ M if isinstance(x, torch.Tensor) else F.linear(x, M.mT)).reshape(-1, 3, 4)


@pytest.mark.parametrize(
    "fn",
    [
        *(f for name, f in ELEMENTWISE.items() if name not in SHIFTED),
        torch.special.erf,
        torch.special.erfc,
        torch.arctan,
        torch.arcsinh,
        nn.Mish(),
        lambda h: torch.log1p(h**2),
        lambda h: torch.special.log1p(h**2),
        lambda h: torch.special.expm1(-(h**2)),
        lambda h: torch.rsqrt(1 + h**2),
    ],
)
def test_smooth_activations(fn, device):
    _check_rule(lambda x: fn(2 * _tokens(x)), torch.randn(3, 2, device=device))


TAILS = [0.0, 1e-300, 1e-9, 5.0, 26.0, 28.0, 45.0, 400.0, 800.0, 1e5, 1e155, 1e200, 1.7e308]


@pytest.mark.parametrize("name", ["mish", "erf", "erfc", "atan", "asinh", "expm1", "log1p", "rsqrt"])
def test_activations_far_out(name, device):
    """Derivatives stay finite, and go to their limits, where squares or exponentials overflow."""
    rule = getattr(fltorch.laplacian, f"_{name}")
    x = torch.tensor([v for v in TAILS if name != "rsqrt" or v >= 1e-9], device=device)
    if name not in ("expm1", "log1p", "rsqrt"):
        x = torch.cat([x, -x, torch.tensor([math.inf, -math.inf], device=device)])
    elif name == "expm1":
        x = -x
    out = rule(x, third=True)
    assert len(out) == 4 and not any(t.isnan().any() for t in out)
    assert all(t.isfinite().all() for t in out[1:])
    far = x.abs() > 1e100
    slope = {"mish": (x > 0).to(x), "expm1": torch.exp(x)}.get(name, torch.zeros_like(x))
    assert (out[1] - slope)[far].abs().max() < 1e-90
    assert max(t[far].abs().max() for t in out[2:]) < 1e-90
    # The same through a jet, with derivatives of the Laplacian.
    y = x[x.isfinite()][:, None].requires_grad_(True)
    fn = getattr(F, name, None) or getattr(torch, name)
    lap = fl.forward_laplacian(fn, y).lap
    first = torch.autograd.grad(lap.sum(), y, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), y)[0]
    assert all(t.isfinite().all() for t in (lap, first, second))
    close(first.detach()[:, 0], out[3][x.isfinite()])


def test_activations_keep_small_derivatives():
    x = torch.tensor([-40.0, -100.0, -700.0])
    for t in fltorch.laplacian._expm1(x, third=True)[1:]:
        assert torch.equal(t, torch.exp(x))
    close(fltorch.laplacian._erfc(-x[:1] / 2)[1], -2 / math.sqrt(math.pi) * torch.exp(-((x[:1] / 2) ** 2)))
    f = fltorch.laplacian._mish(x, third=True)
    for t, p in zip(f, (x, x + 1, x + 2, x + 3), strict=True):  # x exp(x) and its derivatives
        close(t, p * torch.exp(x), 1e-14)


@pytest.mark.parametrize("name", ["atan", "asinh", "log1p", "expm1", "sinh", "cosh"])
def test_complex_activations(name):
    """Of a holomorphic function: ``L f(z) = f' L z + f'' Q(z, z)`` from differences along ``x``."""
    fn, x = getattr(torch, name), torch.rand(5, 1)

    def f(y):
        return fn(fl.as_complex(torch.cat([0.3 * y, 0.2 * y**2], -1)))

    def split(y):
        return torch.view_as_real(f(y)).flatten(-2)

    out, (value, grad, hess) = fl.forward_laplacian(f, x), func_derivatives(split, x)
    close(out.value, fl.as_complex(value)), close(out.grad[..., 0], fl.as_complex(grad[..., 0]))
    close(out.lap, fl.as_complex(hess[..., 0, 0]))


SHAPES = {
    "mean": lambda h: h.mean(1),
    "mean_keepdim": lambda h: torch.mean(h, -1, keepdim=True) * h,
    "mean_axes": lambda h: h.mean((1, -1), keepdim=True) + h,
    "sum_axes": lambda h: h.sum((1, 2), keepdim=True) * h,
    "transpose": lambda h: h.transpose(1, 2) * torch.transpose(h, -1, -2),
    "mT": lambda h: h.mT,
    "permute": lambda h: h.permute(0, 2, 1) + torch.permute(h, (0, -1, 1)) + h.permute([-3, 2, 1]),
    "movedim": lambda h: h.movedim(1, -1) + torch.movedim(h, (1, 2), (2, 1)),
    "unsqueeze": lambda h: h.unsqueeze(1) * torch.unsqueeze(h, -1).transpose(1, -1).transpose(-1, 2),
    "unsqueeze_last": lambda h: h.unsqueeze(-1) ** 2,
    "squeeze": lambda h: h[:, :1].squeeze(1) + torch.squeeze(h[:, 1:2]) + h[:, 2:, None].squeeze((1, 2)),
    "flatten": lambda h: h.flatten(1) + torch.flatten(h, -2, -1),
    "nn_flatten": lambda h: nn.Unflatten(1, (4, 3))(nn.Flatten()(h)),
    "unflatten": lambda h: h.unflatten(-1, (2, 2)) + torch.unflatten(h, 2, (2, -1)),
    "view": lambda h: h.view(-1, 2, 6) + h.reshape(h.shape[0], 2, -1),
    "split": lambda h: h.split(2, -1)[1] * torch.split(h, [2, 2], dim=2)[0],
    "chunk": lambda h: h.chunk(2, dim=1)[1] + torch.chunk(h, 3, 1)[0],
    "unbind": lambda h: h.unbind(1)[2] * torch.unbind(h, -2)[0],
    "roll": lambda h: h.roll(1, -1) * torch.roll(h, (1, 2), (1, 2)),
    "index_select": lambda h: h.index_select(1, torch.tensor([2, 0, 2], device=h.device)),
    "contiguous": lambda h: h.mT.contiguous() + torch.clone(h).mT,
    "index": lambda h: h[:, 0] * h[:, -1, :] + h[..., 1, :],
    "index_mixed": lambda h: h[:, 1:, None, ::2] + h[:, ..., :1, None, 2:],
    "index_list": lambda h: h[:, [0, 2, 2]] + h[:, torch.tensor([1, 0, 1])],
    "index_pairs": lambda h: h[:, [0, 2], [1, 3]],
    "index_mask": lambda h: h[:, torch.tensor([True, False, True])],
    "index_mask_2d": lambda h: h[:, torch.eye(3, 4, dtype=torch.bool)],
    "index_all": lambda h: h[:] + h[...] + h[..., :, :, :],
    "pad": lambda h: F.pad(h, (1, 2)),
    "pad_value": lambda h: F.pad(h, (1, 0, 0, 2), value=3.5),
    "pad_reflect": lambda h: F.pad(h, (1, 2), mode="reflect"),
    "pad_replicate": lambda h: F.pad(h, (3, 1), mode="replicate"),
    "pad_circular": lambda h: F.pad(h, (2, 1), mode="circular"),
    "pad_module": lambda h: nn.ConstantPad1d(1, -2.0)(h) + nn.CircularPad1d(1)(h),
    "avg_pool1d": lambda h: F.avg_pool1d(h, 3, stride=1, padding=1),
    "avg_pool1d_flat": lambda h: F.avg_pool1d(h[:, 0], 2),
    "avg_pool2d": lambda h: F.avg_pool2d(h.unflatten(2, (2, 2)), 2, ceil_mode=True),
    "avg_pool2d_options": lambda h: nn.AvgPool2d(2, 1, 1, count_include_pad=False)(h.unsqueeze(1)),
    "avg_pool3d": lambda h: F.avg_pool3d(h.unflatten(2, (2, 2)).unsqueeze(1), (2, 1, 2)),
    "adaptive_1d": lambda h: F.adaptive_avg_pool1d(h, 3),
    "adaptive_2d": lambda h: nn.AdaptiveAvgPool2d((2, 3))(h.unsqueeze(1)),
    "adaptive_3d": lambda h: F.adaptive_avg_pool3d(h.unflatten(2, (2, 2)).unsqueeze(1), (2, 1, 2)),
}


@pytest.mark.parametrize("name", SHAPES)
def test_shape_rules(name, device):
    _check_rule(lambda x: SHAPES[name](_tokens(x)), torch.randn(5, 2, device=device), order=1)


@pytest.mark.parametrize(
    "bad",
    [
        lambda h: h.mean(),
        lambda h: torch.mean(h),
        lambda h: h.mean(0),
        lambda h: h.mean((0, 1)),
        lambda h: h.mean(()),
        lambda h: h.sum((-3, 1)),
        lambda h: h.transpose(0, 1),
        lambda h: torch.transpose(h, -1, -3),
        lambda h: h.permute(1, 0, 2),
        lambda h: torch.permute(h, (2, 1, 0)),
        lambda h: h.movedim(0, 1),
        lambda h: h.movedim(1, 0),
        lambda h: h.unsqueeze(0),
        lambda h: h.unsqueeze(-4),
        lambda h: h.squeeze(0),
        lambda h: h.flatten(),
        lambda h: torch.flatten(h, 0, 1),
        lambda h: h.unflatten(0, (2, 2)),
        lambda h: h.view(2, 2, 3, 4),
        lambda h: h.split(2),
        lambda h: torch.split(h, 2, dim=-3),
        lambda h: h.chunk(2),
        lambda h: torch.unbind(h),
        lambda h: h.roll(1),
        lambda h: torch.roll(h, (1, 1), (0, 1)),
        lambda h: h.index_select(0, torch.tensor([0])),
        lambda h: h[0],
        lambda h: h[1:],
        lambda h: h[None],
        lambda h: h[[0, 1]],
        lambda h: h[..., 0, 0, 0],
        lambda h: h[..., None, 0, :, :],
        lambda h: h[torch.ones(4, dtype=torch.bool)],
        lambda h: h[..., torch.ones(4, 3, 4, dtype=torch.bool)],
        lambda h: h[:, [0, 1], :, None][:, [0, 1], :, [0, 0]],
        lambda h: h[:, True],
        lambda h: F.pad(h, (0, 0, 0, 0, 1, 1)),
        lambda h: F.avg_pool3d(h, 1),
        lambda h: F.avg_pool1d(h.sum(1).sum(1), 2),
        lambda h: F.conv2d(h, torch.ones(4, 1, 1, 1)),
        lambda h: F.conv1d(h[:, 0], torch.ones(4, 1, 1)),
        lambda h: F.conv1d(torch.ones(4, 3, 4), h),
        lambda h: F.conv1d(h, torch.ones(3, 3, 1), h[:, 0, 0]),
        lambda h: F.layer_norm(h, (4, 3, 4)),
        lambda h: F.batch_norm(h, None, None, training=True),
        lambda h: F.batch_norm(h, None, None),
        lambda h: F.batch_norm(h, torch.zeros(3), torch.ones(3), training=True),
        lambda h: torch.softmax(h, 0),
        lambda h: F.softmax(h, dim=-3),
        lambda h: F.softmax(h),
        lambda h: F.log_softmax(h, 0),
        lambda h: torch.logsumexp(h, (0, 1)),
        lambda h: torch.ones(4, 4) @ h[:, 0],
        lambda h: torch.ones(4) @ h[:, 0],
        lambda h: h[:, 0] @ h[:, 0],
        lambda h: h @ h[:, 0],
        lambda h: h[:, None] @ h.mT,
        lambda h: h[:, 0, 0] @ torch.ones(4),
        lambda h: torch.einsum("nij,nij->ij", h, h),
        lambda h: torch.einsum("nij->ijn", h),
        lambda h: torch.einsum("nij,mij->nm", h, h),
        lambda h: torch.einsum("nij,nij,nij->n", h, h, h),
        lambda h: torch.einsum("nni->ni", h[:, [0, 1, 2, 2]]),
        lambda h: torch.einsum("ij,j", h[:, 0], h[:, 0, 0]),
        lambda h: F.scaled_dot_product_attention(h, h, h, dropout_p=0.1),
        lambda h: F.scaled_dot_product_attention(h[:, 0], h[:, 0], h[:, 0]),
        lambda h: torch.relu(h),
        lambda h: torch.amax(h, 1),
    ],
)
def test_rules_protect_the_points(bad):
    with pytest.raises(NotImplementedError):
        fl.forward_laplacian(lambda x: bad(_tokens(x)), torch.randn(4, 2))


def test_rules_check_their_arguments():
    x = torch.randn(4, 2)
    for bad in (
        lambda h: h[:, 0] @ torch.ones(5, 4, 2),
        lambda h: torch.ones(5, 1, 3, 3) @ h,
        lambda h: torch.bmm(h, torch.ones(4, 4)),
        lambda h: torch.einsum("nij", h, h),
        lambda h: F.layer_norm(h, (3,)),
        lambda h: F.scaled_dot_product_attention(h, h, h, torch.ones(3, 3), is_causal=True),
    ):
        with pytest.raises(ValueError):
            fl.forward_laplacian(lambda x, bad=bad: bad(_tokens(x)), x)
    for bad in (lambda h: h.mean(3), lambda h: h.sum(-4), lambda h: h.unsqueeze(5)):
        with pytest.raises(IndexError):
            fl.forward_laplacian(lambda x, bad=bad: bad(_tokens(x)), x)


def test_squeeze_of_a_single_point():
    out = fl.forward_laplacian(lambda x: _tokens(x)[:, :1].squeeze(), torch.randn(4, 2))
    assert out.lap.shape == (4, 4)
    with pytest.raises(NotImplementedError):  # a tensor would lose the axis over points
        fl.forward_laplacian(lambda x: _tokens(x)[:, :1].squeeze(), torch.randn(1, 2))
    assert fl.forward_laplacian(lambda x: _tokens(x)[:, :1].squeeze(1), torch.randn(1, 2)).lap.shape == (1, 4)


# The third derivative of F.layer_norm is wrong in PyTorch 2.11, so the reference is written out.
def _normalized(h, axes, weight=1.0, bias=0.0, eps=1e-5, center=True):
    dims = tuple(range(-axes, 0))
    u = h - h.mean(dims, keepdim=True) if center else h
    return u / torch.sqrt((u * u).mean(dims, keepdim=True) + eps) * weight + bias


@pytest.mark.parametrize("shape", [(4,), (3, 4)])
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_normalization(kind, affine, shape, device):
    if kind == "rms" and not hasattr(nn, "RMSNorm"):
        pytest.skip("needs torch 2.4")
    norm = (nn.LayerNorm if kind == "layer" else nn.RMSNorm)(shape, elementwise_affine=affine).to(device)
    with torch.no_grad():
        for p in norm.parameters():
            p.normal_()
    weight, bias = getattr(norm, "weight", None), getattr(norm, "bias", None)
    eps = 1e-5 if kind == "layer" else torch.finfo(torch.float64).eps

    def reference(x):
        w, b = (1.0 if weight is None else weight), (0.0 if bias is None else bias)
        return _normalized(_tokens(x), len(shape), w, b, eps, kind == "layer")

    x = torch.randn(3, 2, device=device)
    _check_rule(lambda x: norm(_tokens(x)), x, list(norm.parameters()), reference)


def test_normalization_edge_cases(device):
    x = torch.randn(5, 3, device=device)
    # An input that is the same in all features, at every point.
    ones = torch.ones(4, device=device)
    out = fl.forward_laplacian(lambda y: F.layer_norm(torch.sin(y[:, :1]) * ones, (4,)), x)
    assert max(t.abs().max() for t in out) < 1e-12
    # A weight of zero still receives a gradient.
    norm = nn.LayerNorm(3).to(device)
    nn.init.zeros_(norm.weight)
    out = fl.forward_laplacian(lambda y: norm(torch.sin(y)), x)
    assert out.lap.abs().max() == 0
    unit = fl.forward_laplacian(lambda y: F.layer_norm(torch.sin(y), (3,)), x).lap
    out.lap.sum().backward()
    close(norm.weight.grad, unit.sum(0))


@pytest.mark.parametrize("affine", [True, False])
def test_batch_norm(affine, device):
    x = torch.randn(4, 2, device=device)
    for norm, features in (
        (nn.BatchNorm1d(3, affine=affine), _tokens),
        (nn.BatchNorm1d(4, affine=affine), None),
    ):
        norm.to(device)
        with torch.no_grad():
            norm.running_mean.normal_(), norm.running_var.uniform_(0.5, 2)
            for p in norm.parameters():
                p.normal_()
        f = features or (lambda x: _tokens(x)[:, 0])
        with pytest.raises(NotImplementedError, match="points"):
            fl.forward_laplacian(lambda x, norm=norm, f=f: norm(f(x)), x)
        norm.eval()
        _check_rule(lambda x, norm=norm, f=f: norm(f(x)), x, list(norm.parameters()), order=1)
    image = nn.BatchNorm2d(3).to(device).eval()
    _check_rule(lambda x: image(_tokens(x).unflatten(2, (2, 2))), x, order=1)


@pytest.mark.parametrize(
    "fn",
    [
        lambda h: torch.softmax(h, -1),
        lambda h: torch.softmax(h, dim=1),
        lambda h: F.softmax(h, dim=-2),
        nn.Softmax(dim=-1),
        lambda h: torch.log_softmax(h, 1),
        lambda h: F.log_softmax(h, dim=-1),
        lambda h: torch.logsumexp(h, -1),
        lambda h: torch.logsumexp(h, 1, keepdim=True),
        lambda h: torch.logsumexp(h, dim=(1, 2)),
        lambda h: torch.softmax(h.sum(1), 1),
    ],
)
def test_softmax_rules(fn, device):
    _check_rule(lambda x: fn(3 * _tokens(x)), torch.randn(3, 2, device=device))


def test_softmax_of_extreme_logits(device):
    """Equal shifts change nothing, however large; and probabilities sum to one with all derivatives."""
    x = torch.randn(6, 2, device=device)
    shift = torch.tensor([[-3e4], [2.0**20], [0.0]], device=device)
    plain = fl.forward_laplacian(lambda x: torch.softmax(_tokens(x), -1), x)
    for a, b in zip(
        fl.forward_laplacian(lambda x: torch.softmax(_tokens(x) + shift, -1), x), plain, strict=True
    ):
        close(a, b, 1e-9)  # the shift itself rounds the logits
    out = fl.forward_laplacian(lambda x: torch.softmax(1e4 * _tokens(x), -1), x)
    assert all(t.isfinite().all() for t in out)
    close(out.value.sum(-1), torch.ones(6, 3, device=device), 1e-14)
    for t, size in ((plain, 1), (out, 1e4)):  # up to rounding of the derivatives of the logits
        assert t.grad.sum(2).abs().max() < 1e-14 * size and t.lap.sum(2).abs().max() < 1e-14 * size**2
    s = fl.forward_laplacian(lambda x: torch.logsumexp(_tokens(x) + 1e6, -1), x)
    s0 = fl.forward_laplacian(lambda x: torch.logsumexp(_tokens(x), -1), x)
    close(s.value - 1e6, s0.value, 1e-9), close(s.grad, s0.grad, 1e-9), close(s.lap, s0.lap, 1e-9)


def test_softmax_with_masked_entries(device):
    """Entries at ``-inf`` drop out; a group of nothing else gives zeros and no ``nan`` anywhere."""
    x = torch.randn(4, 2, device=device, requires_grad=True)
    mask = torch.zeros(3, 4, device=device)
    mask[0, 1:3], mask[1] = -math.inf, -math.inf
    out = fl.forward_laplacian(lambda x: torch.softmax(_tokens(x) + mask, -1), x)
    kept = fl.forward_laplacian(lambda x: torch.softmax(_tokens(x)[:, 0][:, [0, 3]], -1), x)
    for a, b in zip(out, kept, strict=True):
        close(a[:, 0][:, [0, 3]].detach(), b.detach())
        assert a[:, 0, 1:3].abs().max() == 0 and a[:, 1].abs().max() == 0
    log = fl.forward_laplacian(lambda x: F.log_softmax(_tokens(x) + mask, -1), x)
    s = fl.forward_laplacian(lambda x: torch.logsumexp(_tokens(x) + mask, -1), x)
    assert (log.value[:, 1] == -math.inf).all() and (s.value[:, 1] == -math.inf).all()
    for ts in (out, log, s):
        assert not any(t.isnan().any() for t in ts)
        first = torch.autograd.grad((ts.lap**2).sum() + (ts.grad**2).sum(), x, create_graph=True)[0]
        second = torch.autograd.grad(first.sum(), x)[0]
        assert first.isfinite().all() and second.isfinite().all()


PRODUCTS = {
    "jet_const": lambda h, W, V: h @ W,
    "const_jet": lambda h, W, V: V @ h,
    "jet_vector": lambda h, W, V: h @ W[:, 0] + torch.matmul(V[0], h).sum(-1, keepdim=True),
    "flat_const": lambda h, W, V: h[:, 0] @ W,
    "tensor_method": lambda h, W, V: V.matmul(h),
    "jet_jet": lambda h, W, V: h @ h.mT,
    "jet_jet_products": lambda h, W, V: (V @ h) @ h.mT @ (h @ W),
    "jet_jet_axes": lambda h, W, V: h.unflatten(2, (2, 2)) @ h[:, :1].unflatten(2, (2, 2)),
    "bmm": lambda h, W, V: torch.bmm(h, h.mT) @ V + torch.bmm(h.mT, h)[:, 1:, 1:],
    "einsum_const": lambda h, W, V: torch.einsum("nij,jk->nik", h, W),
    "einsum_implicit": lambda h, W, V: torch.einsum("aij,jk", h, W),
    "einsum_three": lambda h, W, V: torch.einsum("li, nij, jk -> nlk", V, h, W),
    "einsum_jets": lambda h, W, V: torch.einsum("nij,nkj->nik", h, h),
    "einsum_outer": lambda h, W, V: torch.einsum("bi,bj,jk->bijk", h[:, 0], torch.tanh(h[:, 1]), W),
    "einsum_scalar": lambda h, W, V: torch.einsum("nij,nij->n", h, h),
    "einsum_ellipsis": lambda h, W, V: torch.einsum("...ij,...kj->...ik", h, h),
    "einsum_broadcast": lambda h, W, V: torch.einsum("n...j,jk->n...k", h, W),
    "einsum_trace": lambda h, W, V: (
        torch.einsum("nii->n", h[..., :3]) + torch.einsum("nii->ni", h[..., :3])[:, 0]
    ),
    "attention": lambda h, W, V: F.scaled_dot_product_attention(h, V @ h, h @ W),
    "attention_causal": lambda h, W, V: F.scaled_dot_product_attention(h, h, h @ W, is_causal=True),
    "attention_bool": lambda h, W, V: F.scaled_dot_product_attention(h, h, h, V > -0.3),
    "attention_bias": lambda h, W, V: F.scaled_dot_product_attention(h, h, h, V, scale=0.7),
    "attention_jet_bias": lambda h, W, V: F.scaled_dot_product_attention(h, h, h, h @ h.mT),
    "attention_queries": lambda h, W, V: F.scaled_dot_product_attention(W.mT, h, h),
    "attention_values": lambda h, W, V: F.scaled_dot_product_attention(V, V, h),
    "attention_heads": lambda h, W, V: F.scaled_dot_product_attention(
        *(h.unflatten(-1, (2, 2)).transpose(1, 2) for _ in range(3))
    ),
}


@pytest.mark.parametrize("name", PRODUCTS)
def test_matrix_products(name, device):
    W, V = (torch.randn(s, device=device, requires_grad=True) for s in ((4, 5), (3, 3)))
    x = torch.randn(3, 2, device=device)
    with torch.no_grad():
        V[0, 0] = V[1, 1] = V[2, 2] = 0.5  # every token may attend to something
    out = PRODUCTS[name](_tokens(x), W, V)
    used = out.grad_fn and torch.autograd.grad(out.sum(), [W, V], allow_unused=True)
    inputs = [t for t, g in zip((W, V), used or (None, None), strict=True) if g is not None]
    with _math_attention():
        _check_rule(lambda x: PRODUCTS[name](_tokens(x), W, V), x, inputs)


def test_products_with_constants_for_each_point(device):
    x, C = torch.randn(4, 2, device=device), torch.randn(4, 4, 3, device=device)
    products = (
        lambda h, C: h @ C,
        lambda h, C: torch.bmm(h, C),
        lambda h, C: torch.bmm(C, h),
        lambda h, C: torch.einsum("nij,njk->nki", h, C),
        lambda h, C: F.scaled_dot_product_attention(h, C.mT, C.mT),
    )
    for f in products:
        together = fl.forward_laplacian(lambda x, f=f: f(_tokens(x), C), x)
        for i in range(4):
            single = fl.forward_laplacian(lambda x, f=f, i=i: f(_tokens(x), C[i : i + 1]), x[i : i + 1])
            for a, b in zip(together, single, strict=True):
                close(a[i : i + 1], b)


@pytest.mark.parametrize("operator", OPERATORS)
def test_products_with_every_operator(operator):
    """The cross terms use the coefficients that belong to each point and coordinate."""
    x, kwargs = torch.randn(6, 3), OPERATORS[operator](6)

    def f(y):
        h = torch.sin(y * torch.tensor([1.0, 2.0, 0.5])).unsqueeze(1) * torch.tensor([[1.0], [0.4]])
        return torch.softmax(h @ (h.mT @ h), -1).sum(1)

    def reference(y):  # the same with products and sums of numbers only
        h = torch.sin(y * torch.tensor([1.0, 2.0, 0.5])).unsqueeze(1) * torch.tensor([[1.0], [0.4]])
        a, b, c = h[..., :1], h[..., 1:2], h[..., 2:]
        gram = [(a * h).sum(1, keepdim=True), (b * h).sum(1, keepdim=True), (c * h).sum(1, keepdim=True)]
        e = torch.exp(a * gram[0] + b * gram[1] + c * gram[2])
        return (e / e.sum(-1, keepdim=True)).sum(1)

    propagate = fl.forward_operator if "A" in kwargs else fl.forward_laplacian
    for a, b in zip(propagate(f, x, **kwargs), propagate(reference, x, **kwargs), strict=True):
        close(a, b)


def test_attention_of_a_token_without_keys(device):
    mask = torch.tensor([[True, True, False], [False] * 3, [False, True, True]], device=device)
    x = torch.randn(4, 2, device=device, requires_grad=True)
    out = fl.forward_laplacian(lambda x: F.scaled_dot_product_attention(*[_tokens(x)] * 3, mask), x)
    assert all(t.isfinite().all() for t in out) and all(t[:, 1].abs().max() == 0 for t in out)
    close(out.value.detach(), F.scaled_dot_product_attention(*[_tokens(x)] * 3, mask).nan_to_num().detach())
    assert torch.autograd.grad((out.lap**2).sum(), x)[0].isfinite().all()


CONVOLUTIONS = {
    "1d": lambda: nn.Conv1d(3, 5, 2),
    "1d_options": lambda: nn.Conv1d(3, 6, 2, stride=2, padding=3, dilation=2, groups=3),
    "1d_no_bias": lambda: nn.Conv1d(3, 2, 3, padding="same", bias=False),
    "1d_circular": lambda: nn.Conv1d(3, 2, 3, padding=2, padding_mode="circular"),
    "1d_reflect": lambda: nn.Conv1d(3, 2, 2, padding="same", padding_mode="reflect"),
    "2d": lambda: nn.Conv2d(3, 4, (2, 1), padding=(1, 0)),
    "2d_options": lambda: nn.Conv2d(3, 3, 2, stride=(1, 2), padding=2, dilation=(2, 1), groups=3),
    "3d": lambda: nn.Conv3d(3, 2, (1, 2, 1), padding=(0, 1, 1), stride=(1, 1, 2)),
}


def _signal(x, conv):
    """Input of a convolution: 3 channels, 4 positions, or 2 by 2, or 2 by 1 by 2."""
    shapes = {1: (4,), 2: (2, 2), 3: (2, 1, 2)}
    return _tokens(x).reshape(-1, 3, *shapes[len(conv.kernel_size)])


@pytest.mark.parametrize("name", CONVOLUTIONS)
def test_convolutions(name, device):
    conv = CONVOLUTIONS[name]().to(device)
    x = torch.randn(3, 2, device=device)
    _check_rule(lambda x: conv(_signal(x, conv)) ** 2, x, list(conv.parameters()), order=1)


class Transformer(nn.Module):
    """One block with everything above, on three tokens."""

    def __init__(self, dim=6):
        super().__init__()
        self.embed, self.qkv = nn.Linear(2, 3 * dim), nn.Linear(dim, 3 * dim)
        self.first, self.second = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.conv, self.up = nn.Conv1d(3, 3, 3, padding=1, groups=3), nn.Linear(dim, dim)
        self.out = nn.Linear(dim, 1)

    def forward(self, x):
        h = self.embed(x).unflatten(-1, (3, -1))
        q, k, v = (t.unflatten(-1, (2, -1)).transpose(1, 2) for t in self.qkv(self.first(h)).chunk(3, -1))
        h = h + F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        return self.out((h + F.mish(self.up(self.conv(self.second(h))))).mean(1))


def test_transformer_composes_with_torch_func(device):
    from torch.func import functional_call, grad, vmap

    net, x = Transformer().to(device), torch.randn(4, 2, device=device)
    f, g, lap = fl.forward_laplacian(net, x)
    with _math_attention():
        f0, g0, h0 = func_derivatives(net, x)
    close(f, f0), close(g, g0), close(lap, h0.diagonal(dim1=-2, dim2=-1).sum(-1))
    params = {k: v.detach() for k, v in net.named_parameters()}

    def loss(p, y):
        return fl.forward_laplacian(lambda z: functional_call(net, p, (z,)), y[None]).lap.square().sum()

    each = vmap(grad(loss), in_dims=(None, 0))(params, x)
    total = torch.autograd.grad(lap.square().sum(), list(net.parameters()), allow_unused=True)
    for k, t in zip(params, total, strict=True):
        close(each[k].sum(0), torch.zeros_like(params[k]) if t is None else t)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_transformer_inside_a_cuda_graph():
    net, x = Transformer().cuda(), torch.randn(20, 2, device="cuda")

    def f():
        lap = fl.forward_laplacian(net, x).lap
        return torch.autograd.grad(lap.square().sum(), net.embed.weight)[0]

    expected = f().clone()
    for _ in range(2):
        f()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = f()
    graph.replay()
    assert rel(out, expected) < TOL


def test_single_precision(device):
    net, x = Transformer().to(device, torch.float32), torch.randn(9, 2, device=device).float()
    out = fl.forward_laplacian(net, x)
    assert out.lap.dtype == torch.float32
    assert rel(out.lap.double(), fl.forward_laplacian(net.double(), x.double()).lap) < 1e-4
