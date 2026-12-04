"""Generate the figures in ../assets.

    python scripts/figures.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from twistor_lab import incidence as I  # noqa: E402
from twistor_lab import penrose as P  # noqa: E402
from twistor_lab import spinors as S  # noqa: E402

ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)


def light_cone_figure():
    origin = S.minkowski_to_spinor(0, 0, 0, 0)
    t = np.linspace(-2, 2, 401)
    x = np.linspace(-2, 2, 401)
    T, Xg = np.meshgrid(t, x, indexing="ij")
    D = np.empty_like(T)
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            Y = S.minkowski_to_spinor(T[i, j], Xg[i, j], 0.3, 0.0)
            D[i, j] = abs(I.lines_meet_det(origin, Y))
    fig, ax = plt.subplots(figsize=(5.6, 5))
    im = ax.pcolormesh(Xg, T, np.log10(D + 1e-16), cmap="magma", shading="auto", vmin=-4, vmax=1)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$t$")
    ax.set_aspect("equal")
    ax.set_title("Where do the lines $L_0$ and $L_y$ meet in $\\mathbb{PT}$?\n"
                 "$\\log_{10}|\\det[L_0\\,|\\,L_y]|$ on the slice $y = 0.3$, $z = 0$")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(ASSETS / "light-cone-from-incidence.png", dpi=160)


def penrose_figure():
    A = np.array([1, 2, 0.5, -1], dtype=complex)
    B = np.array([3, -1, 1, 2], dtype=complex)
    rng = np.random.default_rng(3)
    X = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    exact = P.scalar_field_exact(X, A, B)
    ns = np.arange(4, 65, 4)
    errs = [max(abs(P.scalar_field_numeric(X, A, B, n) - exact), 1e-17) for n in ns]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].semilogy(ns, errs, marker="o", ms=3)
    axes[0].set_xlabel("trapezoid nodes on the contour")
    axes[0].set_ylabel(r"$|\Phi_n(x) - \Phi(x)|$")
    axes[0].set_title("Contour integral over $L_x \\cong \\mathbb{CP}^1$:\ngeometric convergence")
    axes[0].grid(True, which="both", alpha=0.3)

    t = np.linspace(-3, 3, 301)
    x = np.linspace(-3, 3, 301)
    T, Xg = np.meshgrid(t, x, indexing="ij")
    F = np.empty_like(T)
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            F[i, j] = abs(P.scalar_field_exact(S.minkowski_to_spinor(T[i, j], Xg[i, j], 0, 0), A, B))
    im = axes[1].pcolormesh(Xg, T, np.log10(F), cmap="viridis", shading="auto")
    axes[1].set_xlabel("$x$")
    axes[1].set_ylabel("$t$")
    axes[1].set_aspect("equal")
    axes[1].set_title(r"$\log_{10}|\Phi|$, Penrose transform of $1/((A\cdot Z)(B\cdot Z))$")
    fig.colorbar(im, ax=axes[1], shrink=0.85)
    fig.tight_layout()
    fig.savefig(ASSETS / "penrose-transform.png", dpi=160)


if __name__ == "__main__":
    light_cone_figure()
    penrose_figure()
    print("figures written to", ASSETS)
