"""
VEGAS adaptive Monte Carlo — grid density vs. phase-space sample density
--------------------------------------------------------------------------
Uses the `vegas` package (Lepage's reference implementation, the same
algorithm McMule's `vegas` module wraps) to reproduce, on toy integrands,
the two ideas from the McMule diagram:

  1. The 1D unit-hypercube grid VEGAS learns concentrates where the
     integrand is largest.
  2. Points drawn from the adapted map in 2D land more densely where
     the ("cross section"-like) integrand is largest.

Requirements:
    pip install vegas numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import vegas


def plot_grid_vs_integrand(outfile="vegas_grid_1d.png"):
    """Adapt a 1D VEGAS grid to a peaked integrand and plot grid density
    against the integrand shape."""

    def integrand_1d(x):
        # toy peaked "matrix element" -- swap in anything you like
        return np.exp(-200 * (x[0] - 0.5) ** 2)

    integ = vegas.Integrator([[0, 1]])
    integ(integrand_1d, nitn=10, neval=2000)  # training iterations: adapt the grid

    grid = np.array(integ.map.grid[0])        # adapted grid boundaries (default: 250 nodes)

    xs = np.linspace(0, 1, 400)
    ys = [integrand_1d([x]) for x in xs]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(xs, ys, color="#1D9E75", lw=2, label="integrand")
    for g in grid[::10]:                      # thin out nodes for a readable plot
        ax.axvline(g, color="gray", alpha=0.35, lw=0.8)
    ax.set_xlabel("unit hypercube coordinate x")
    ax.set_ylabel("integrand value")
    ax.set_title("VEGAS adapted grid density vs. integrand shape")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


def plot_phasespace_density(outfile="vegas_phasespace_2d.png"):
    """Adapt a 2D VEGAS grid to a forward-peaked toy integrand, draw samples
    from it, and scatter-plot where they land."""

    def integrand_2d(x):
        # toy "cross section" peaked at small (x0, x1), e.g. forward scattering
        r2 = x[0] ** 2 + x[1] ** 2
        return 1.0 / (r2 + 0.02) ** 2

    integ = vegas.Integrator([[0, 1], [0, 1]])
    integ(integrand_2d, nitn=10, neval=4000)  # adapt

    points = []
    n_wanted = 4000
    for xb, wgt in integ.random_batch():      # draw batches from the adapted map
        points.append(xb)
        if sum(len(p) for p in points) > n_wanted:
            break
    points = np.vstack(points)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(points[:, 0], points[:, 1], s=3, alpha=0.35,
               color="#1D9E75", linewidths=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("phase-space coordinate 1")
    ax.set_ylabel("phase-space coordinate 2")
    ax.set_title("Sample density in physical phase space\n(density ∝ |M|²)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_grid_vs_integrand()
    plot_phasespace_density()
    print("Saved vegas_grid_1d.png and vegas_phasespace_2d.png")
