"""Reference derivatives by nested ``torch.func`` transforms and double autograd."""

import torch
from torch.func import functional_call, hessian, jacrev, vmap

TOL = 1e-11


def rel(a, b):
    """Relative error in the 2-norm; absolute if the reference is exactly zero."""
    error, scale = torch.linalg.vector_norm(a - b).item(), torch.linalg.vector_norm(b).item()
    return error / scale if scale > 0 else error


def func_derivatives(f, x):
    """``f, grad f, hess f`` with shapes ``(N, m)``, ``(N, m, d)``, ``(N, m, d, d)``."""

    def single(p):
        return f(p.unsqueeze(0)).squeeze(0)

    return f(x), vmap(jacrev(single))(x), vmap(hessian(single))(x)


def double_autograd(f, x):
    """Gradient and Laplacian by nested ``torch.autograd.grad``."""
    x = x.clone().requires_grad_(True)
    y = f(x)
    grads, laps = [], []
    for j in range(y.shape[1]):
        g = torch.autograd.grad(y[:, j].sum(), x, create_graph=True)[0]
        lap = sum(
            torch.autograd.grad(g[:, i].sum(), x, retain_graph=True)[0][:, i] for i in range(x.shape[1])
        )
        grads.append(g)
        laps.append(lap)
    return y.detach(), torch.stack(grads, 1).detach(), torch.stack(laps, 1)


def param_jacobian(model, residual_of_model, x):
    """``d residual / d theta`` by ``torch.func.jacrev`` over a functional call."""
    params = {k: v.detach() for k, v in model.named_parameters()}

    def r(p):
        out = residual_of_model(lambda y: functional_call(model, p, (y,)), x)
        out = torch.view_as_real(out) if out.is_complex() else out
        return out.reshape(-1)

    jac = jacrev(r)(params)
    return torch.cat([jac[k].flatten(1) for k in params], dim=1)
