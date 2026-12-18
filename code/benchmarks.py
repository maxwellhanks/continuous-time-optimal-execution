"""Continuous and time-grid optima. All examples use T = q = kappa = 1."""
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq


def continuous(p, rho):
    """Return (value, duration-equation root) for the study's power laws."""
    if rho < 0 or not 1 < p <= 2:
        raise ValueError("Use nonnegative risk and an exponent in (1, 2].")
    if rho == 0:
        return 1., p - 1
    if p == 2:
        g = np.sqrt(rho)
        return g / np.tanh(g), rho / np.sinh(g)**2

    def duration(e):
        return quad(lambda x: ((p - 1) / (e + rho*x*x))**(1/p),
                    0, 1, epsabs=1e-13, epsrel=1e-13)[0]

    # At zero risk the root is p-1. With positive risk it moves to the left.
    left = (p - 1) / 2
    while duration(left) < 1:
        left /= 2
        if left < 1e-14:
            raise ValueError("Root too close to zero for the chosen quadrature.")
    e = brentq(lambda c: duration(c) - 1, left, p - 1, xtol=1e-15)
    value = quad(lambda x: p * ((e + rho*x*x) / (p - 1))**((p - 1)/p),
                 0, 1, epsabs=1e-13, epsrel=1e-13)[0] - e
    return value, e


def cost(x, p, rho):
    """Exact integral for the piecewise-linear path through inventory nodes x."""
    n = len(x) - 1
    v = -n * np.diff(x)
    return np.mean(abs(v)**p + rho*(x[1:]**2 + x[1:]*x[:-1] + x[:-1]**2)/3)


def grid(p, rho, n):
    """Damped Newton solve. Return (cost, inventory, tangent-plane error bound)."""
    if n < 1 or p <= 1 or rho < 0:
        raise ValueError("Need n >= 1, p > 1, rho >= 0.")
    x = np.linspace(1, 0, n + 1)
    if n == 1:
        return cost(x, p, rho), x, 0.
    for _ in range(60):
        v = -n * np.diff(x)
        g = np.diff(p * v**(p - 1)) + rho*(x[:-2] + 4*x[1:-1] + x[2:])/(3*n)
        # Vertices of the feasible set hold inventory one up to a cut-off.
        err = g @ x[1:-1] - min(0, np.cumsum(g).min())
        if err < 2e-11:
            return cost(x, p, rho), x, err
        b = n * p * (p - 1) * v**(p - 2)
        off = -b[1:-1] + rho/(3*n)
        diag = b[1:] + b[:-1] + 4*rho/(3*n)
        H = np.array([np.r_[0, off], diag, np.r_[off, 0]])
        dx = np.r_[0, solve_banded((1, 1), H, -g), 0]
        step = 1.
        while (np.diff(x + step*dx).max() >= 0 or
               cost(x + step*dx, p, rho) > cost(x, p, rho) + 1e-14):
            step /= 2
            if step < 1e-12:
                raise ValueError("Line search failed.")
        x += step * dx
    raise ValueError("Newton iteration failed.")


def switching(speed, rho, eps=1e-7):
    """Integrate the regular remainder after removing the 1/r singularity."""
    def rhs(r, d):
        return rho - 2*d/r - d*d + speed*(d[::-1] - d)

    sol = solve_ivp(rhs, (eps, 1.), rho*eps/3, rtol=1e-11, atol=1e-13, method="DOP853")
    if not sol.success:
        raise RuntimeError(sol.message)
    return 1 + sol.y[:, -1]
