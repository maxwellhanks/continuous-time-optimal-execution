"""Direct feedback optimisation on a unit horizon, with one unit of inventory."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
OUT = Path("results")
OUT.mkdir(exist_ok=True)
N = 32
SEEDS = [11, 29, 47]
SPEEDS = np.array([0.1, 1.0, 8.0])
RHO = np.array([0.25, 16.0])
CHECKPOINTS = (0, 1, 5, 10, 20, 50, 100, 200, 400, 600, 800, 1000, 1250, 1500)
MODELS = ("lq", "power", "nominal", "mixture")


def net():
    """Two inputs, two hidden layers and a strictly positive output."""
    return nn.Sequential(
        nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 16),
        nn.Tanh(), nn.Linear(16, 1), nn.Softplus()
    )


def schedule(model, power, z0, n=N):
    """Return integral costs and all n+1 inventories for a batch of initial risks."""
    x = torch.ones_like(z0)
    states = [x]
    total = torch.zeros_like(x)
    for m in range(n, 0, -1):
        z = z0 * (m / n)**power * x**(2 - power)
        inputs = torch.stack((torch.log1p(z), torch.full_like(x, 1 / m)), dim=-1)
        d = model(inputs).squeeze(-1)
        y = x * (1 - 1 / m) * torch.exp(-z * d / m)
        total = total + ((n * (x - y))**power + z0 * (x*x + x*y + y*y) / 3) / n
        states.append(y)
        x = y
    return total, torch.stack(states, dim=-1)


def chain(speed, n=N):
    """Compute the transition matrix and conditional risk coefficients (a,b,c)."""
    b, w = np.polynomial.legendre.leggauss(24)
    u = (1 + b) / 2
    rates = RHO.mean() + np.exp(-2 * speed * u[:, None] / n) * (RHO - RHO.mean())
    basis = np.stack(((1 - u)**2, 2*u*(1 - u), u**2), axis=1)
    K = (rates.T * (w / (2*n))) @ basis
    p = (1 - np.exp(-2 * speed / n)) / 2
    return np.array([[1 - p, p], [p, 1 - p]]), K


def fractions(model, n=N):
    """Fraction retained at each decision, columns ordered low then high."""
    m = torch.arange(n, 0, -1)
    r = m / n
    features = torch.stack([r.repeat_interleave(2), torch.tensor([-1., 1.]).repeat(n)], 1)
    d = model(features).reshape(n, 2)
    return (1 - 1 / m[:, None]) * torch.exp(-r[:, None] * d / n)


def evaluate(speed, ratios=None, n=N):
    """Evaluate a fixed table of fractions or solve the grid Bellman recursion."""
    P, K = chain(speed, n)
    A = np.zeros(2)
    records = []
    for j in range(n - 1, -1, -1):
        a, b, c = K.T
        D = n + c + P @ A
        if j == n - 1:
            k = np.zeros(2)
        elif ratios is None:
            k = np.clip((n - b / 2) / D, 0, 1)
        else:
            k = ratios[j]
        assert np.all((k >= 0) & (k <= 1))
        A = n + a + (b - 2*n)*k + D*k*k
        records.append(k)
    return A, np.array(records[::-1])


# Precompute quantities that do not depend on the neural parameters.
times = torch.arange(N)[:, None]
prob = torch.tensor(np.array([chain(s)[0][0, 1] for s in SPEEDS]))
risk = torch.tensor(np.array([chain(s)[1] for s in SPEEDS]))


def sample_loss(model, randomise, batch=256):
    """Sample a chain per order, integrating risk over each decision interval."""
    env = torch.randint(3, (batch,)) if randomise else torch.ones(batch, dtype=torch.long)
    initial = torch.randint(2, (batch,))
    jump = torch.rand(N - 1, batch) < prob[env]
    states = torch.cat((initial[None], initial[None] + jump.cumsum(0)), 0) % 2
    k = fractions(model)[times, states]
    y = torch.cumprod(k, 0)
    x = torch.cat((torch.ones(1, batch), y[:-1]), 0)
    a, b, c = risk[env[None, :], states].unbind(-1)
    return (N*(x - y)**2 + a*x*x + b*x*y + c*y*y).sum(0).mean()


def train(kind, seed, log):
    """Fit one network. Checkpoint scores never enter the gradient."""
    torch.manual_seed(seed)
    model = net()
    optim = torch.optim.Adam(model.parameters(), lr=0.01)
    constant = kind in ("lq", "power")
    p = 2 if kind == "lq" else 1.5
    for step in range(1501):
        if step in CHECKPOINTS:
            with torch.no_grad():
                if constant:
                    score = schedule(model, p, torch.tensor([4.]))[0].item()
                else:
                    score = evaluate(1., fractions(model).numpy())[0].mean()
                log.writerow([kind, seed, step, score])
        if step == 1500:
            break
        if step in (1000, 1350):
            optim.param_groups[0]["lr"] *= .2
        if constant:
            loss = schedule(model, p, 9 * torch.rand(128))[0].mean()
        else:
            loss = sample_loss(model, kind == "mixture")
        optim.zero_grad()
        loss.backward()
        optim.step()
    print(f"{kind:8s}  seed {seed}  evaluation cost {score:.9f}", flush=True)
    torch.save(model.state_dict(), OUT / f"{kind}_{seed}.pt")


def restore(kind, seed):
    """Load only the tensor state dictionary into a fresh CPU model."""
    model = net()
    state = torch.load(OUT / f"{kind}_{seed}.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state)
    return model.eval()


def train_all():
    with (OUT / "training.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["model", "seed", "update", "cost"])
        for seed in SEEDS:
            for name in MODELS:
                train(name, seed, log)
                f.flush()


if __name__ == "__main__":
    train_all()
