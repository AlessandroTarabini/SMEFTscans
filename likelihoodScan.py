"""1D / 2D likelihood scans of the EFT coefficients in the simplified likelihood approach.

  -2 dlnL(c) = (mu(c) - r)^T V^-1 (mu(c) - r) - min

  r     : measured signal strengths: best-fit values in xs_scans/<obs>_asimov*.txt (Asimov, default)
          or xs_scans/<obs>_observed*.txt (data, with --observed)
  V_ij  : sigma_i * rho_ij * sigma_j, with sigma = max(total_up, |total_down|) and
          rho from xs_scans/correlation_matrix.txt (bins that are not in the matrix are not used)
  mu(c) : scaling equation of each production mode i (decay f), averaged over the production modes:
            linear-only      : mu^i = 1 + sum_j (A^i_j + A^f_j - A^tot_j) c_j
            linear+quadratic : mu^i = 1 + sum_j (A^i_j + A^f_j - A^tot_j) c_j
                                        + sum_jk (B^i_jk + B^f_jk - B^tot_jk) c_j c_k
                                        + (A^i.c)(A^f.c) - (A^i.c)(A^tot.c) - (A^f.c)(A^tot.c) + (A^tot.c)^2
          These are read from scaling/scaling_combined_<obs>.json (scaling_combined_<obs>_custom.json with --custom,
          i.e. with the custom treatment of the production modes and of the decay, see combParam_ggH.py and combParam_scaling.py),
          where they are stored expanded:
            a_j   = A^i_j + A^f_j - A^tot_j           (the linear-only equation uses only these)
            b_j_k = coefficient of c_j c_k in the linear+quadratic equation (B terms and A*A products)
  The coefficients that are not scanned are fixed to zero.
  min   : found inside the scanned ranges with a minimiser (scipy, Nelder-Mead) started from the SM and from the
          lowest point of the scan, the lowest of the two results is the best fit

Usage (one coefficient = 1D scan, two coefficients = 2D scan):

  python3 likelihoodScan.py chg                         # range chosen automatically, both scaling equations
  python3 likelihoodScan.py chg --scaling linear        # linear-only
  python3 likelihoodScan.py chg --scaling quadratic     # linear+quadratic
  python3 likelihoodScan.py chg=-0.01,0.01              # range given by hand
  python3 likelihoodScan.py chg chb                     # 2D: ranges adjusted to contain the 95% CL region
  python3 likelihoodScan.py chg chb=-0.02,0.02 --points 150   # a range given by hand is never adjusted
  python3 likelihoodScan.py chg --observables PTH NJ    # only a subset of the observables
  python3 likelihoodScan.py chg chgtil --custom         # custom treatment of the production modes and of the decay
  python3 likelihoodScan.py chg chgtil --observed       # observed results instead of the Asimov ones

Output: scans/scan_<coefficients>_<linear|quadratic>.txt and .pdf
        ("_custom" and "_observed" are added at the end of the name with --custom and --observed)
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from combParam_scaling import load_common

HERE = os.path.dirname(os.path.abspath(__file__))
XS_DIR = os.path.join(HERE, "xs_scans")
SCALING_DIR = os.path.join(HERE, "scaling")
OUT_DIR = os.path.join(HERE, "scans")

# observable name in xs_scans -> observable name in the scaling files
OBSERVABLES = {"PTH": "PTH", "NJ": "NJ", "MassJ0J1": "MJJ", "PTJ0": "PTJ0", "DPhiJ0J1": "DPhiJ0J1"}

# scaling equation -> (highest order of the terms that are used, label)
SCALINGS = {"linear": (1, "linear-only"), "quadratic": (2, "linear+quadratic")}


def load_inputs(observables, label="", data="asimov"):
    """Scaling terms, measured values and inverse covariance for the bins of the correlation matrix.
    data: "asimov" or "observed", the measurements are read from xs_scans/<obs>_<data>*.txt."""
    # correlation matrix: one row per POI, "r_<obs>_<bin> rho_0 rho_1 ..."
    pois, rho = [], []
    with open(f"{XS_DIR}/correlation_matrix.txt") as f:
        for line in f:
            if line.startswith("r_"):
                pois.append(line.split()[0])
                rho.append([float(x) for x in line.split()[1:]])
    rho = np.array(rho)

    best, sigma, scaling_bins = {}, {}, {}
    for obs in observables:
        # measurements: "POI best_fit total_up total_down ..."
        measured = []
        files = glob.glob(f"{XS_DIR}/{obs}_{data}*.txt")  # e.g. PTH_observed.txt, NJ_observed_scan.txt
        assert len(files) == 1, f"Expected one file {XS_DIR}/{obs}_{data}*.txt, found {len(files)}"
        with open(files[0]) as f:
            for line in f:
                if line.startswith("r_"):
                    poi, fit, up, down = line.split()[:4]
                    measured.append(poi)
                    best[poi] = float(fit)
                    sigma[poi] = max(abs(float(up)), abs(float(down)))
        # the measured bins and the bins of the scaling equation are both in increasing order
        terms, names, _ = load_common(f"{SCALING_DIR}/scaling_combined_{OBSERVABLES[obs]}{label}.json")
        assert len(names) == len(measured), f"{obs}: {len(measured)} measured bins but {len(names)} bins in the scaling equation"
        for i, poi in enumerate(measured):
            scaling_bins[poi] = {term: val[i] for term, val in terms.items()}

    # keep the bins of the selected observables that are in the correlation matrix
    keep = [i for i, poi in enumerate(pois) if poi in best]
    pois = [pois[i] for i in keep]
    sig = np.array([sigma[poi] for poi in pois])
    cov = rho[np.ix_(keep, keep)] * np.outer(sig, sig)
    all_terms = sorted({term for poi in pois for term in scaling_bins[poi]})
    scaling = {term: np.array([scaling_bins[poi].get(term, 0.0) for poi in pois]) for term in all_terms}
    return scaling, np.array([best[poi] for poi in pois]), np.linalg.inv(cov)


def chi2(values, coeffs, scaling, best, cov_inv):
    """values: array (npoints, ncoeffs) with the scanned coefficients, all the others are zero."""
    mu = np.ones((len(values), len(best)))
    for term, val in scaling.items():
        if set(term) <= set(coeffs):
            mu += np.prod([values[:, coeffs.index(c)] for c in term], axis=0)[:, None] * val
    diff = mu - best
    return np.einsum("ni,ij,nj->n", diff, cov_inv, diff)


def auto_range(coeff, *inputs):
    """Range of a coefficient: where -2 dlnL (w.r.t. the SM) first exceeds 10, with all the others at zero."""
    x = np.logspace(-6, 3, 181)
    sm = chi2(np.zeros((1, 1)), [coeff], *inputs)[0]
    edges = []
    for sign in (-1, +1):
        above = chi2(sign * x[:, None], [coeff], *inputs) - sm > 10
        if not above.any():
            print(f"WARNING: no sensitivity to {coeff} up to {sign * x[-1]:g}")
        edges.append(sign * (x[np.argmax(above)] if above.any() else x[-1]))
    return edges


def intervals(x, q, level):
    """Intervals of x where q < level (the crossings are interpolated linearly)."""
    below = q < level
    edges = [x[0]] if below[0] else []
    for i in np.where(below[1:] != below[:-1])[0]:
        edges.append(x[i] + (level - q[i]) * (x[i + 1] - x[i]) / (q[i + 1] - q[i]))
    if below[-1]:
        edges.append(x[-1])
    return list(zip(edges[::2], edges[1::2]))


def grid_scan(axes, coeffs, inputs):
    """chi2 on the grid defined by the axes of the scanned coefficients, shape (len(axes[0]), len(axes[1]), ...)."""
    grid = np.array(np.meshgrid(*axes, indexing="ij")).reshape(len(axes), -1).T  # all the points
    return chi2(grid, coeffs, *inputs).reshape([len(axis) for axis in axes])


def best_fit(axes, q, coeffs, inputs):
    """Minimum of the chi2 inside the scanned ranges: minimiser started from the SM (or the closest point of the ranges)
    and from the lowest point of the grid, the lowest result is kept.
    Returns the best-fit values of the coefficients and the chi2 there."""
    scale = np.array([axis[-1] - axis[0] for axis in axes])  # the minimiser works in units of the scanned ranges
    bounds = [(axis[0] / s, axis[-1] / s) for axis, s in zip(axes, scale)]
    sm = np.array([np.clip(0.0, axis[0], axis[-1]) for axis in axes])
    lowest = np.array([axis[i] for axis, i in zip(axes, np.unravel_index(np.argmin(q), q.shape))])
    fits = [
        minimize(lambda u: chi2(np.array([u * scale]), coeffs, *inputs)[0], start / scale, bounds=bounds,
                 method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 5000})
        for start in (sm, lowest)
    ]
    fit = min(fits, key=lambda fit: fit.fun)
    best = fit.x * scale
    if any(np.isclose(b, axis[[0, -1]], rtol=0, atol=1e-6 * s).any() for b, axis, s in zip(best, axes, scale)):
        print("WARNING: the best fit is at the edge of the scanned range (flat direction, or range that does not contain the minimum)")
    return best, fit.fun


def fit_ranges(axes, fixed, coeffs, inputs):
    """2D scan: adjust the ranges that are not given by hand until they contain the 95% CL region (plus a margin)."""
    start = axes
    for _ in range(40):
        q = grid_scan(axes, coeffs, inputs)
        inside = q - q.min() < 5.99
        if inside.sum() < 3 * max(inside.any(axis=0).sum(), inside.any(axis=1).sum()):
            break  # the region is thinner than ~3 grid points: it cannot be resolved with this grid
        new = []
        for i, axis in enumerate(axes):
            values = axis[inside.any(axis=1 - i)]  # values of this coefficient inside the 95% CL region
            margin = 0.2 * max(values[-1] - values[0], axis[1] - axis[0])
            new.append(axis if fixed[i] else np.linspace(values[0] - margin, values[-1] + margin, len(axis)))
        change = max(np.abs(n[[0, -1]] - a[[0, -1]]).max() / (a[-1] - a[0]) for n, a in zip(new, axes))
        axes = new
        if change < 0.05:  # the region is contained and the ranges are stable
            return axes
        if any(a[-1] - a[0] > 100 * (s[-1] - s[0]) for a, s in zip(axes, start)):
            break
    print(f"WARNING: the 95% CL region of {coeffs[0]}, {coeffs[1]} is too long and thin to be contained in the plot (flat direction?):")
    print("         the ranges of the 1D scans are used. Give the ranges by hand and/or increase --points to see more of it")
    return start


def scan(coefficients, name, inputs, npoints, out, title):
    """Run the 1D / 2D scan for one scaling equation and write <out>.txt and <out>.pdf."""
    print(f"\n{SCALINGS[name][1]} scaling equation")
    coeffs = [coeff for coeff, _ in coefficients]
    axes = [np.linspace(*(limits or auto_range(coeff, *inputs)), npoints) for coeff, limits in coefficients]

    plt.figure()
    if len(coeffs) == 1:
        x = axes[0]
        q = grid_scan(axes, coeffs, inputs)
        best, minimum = best_fit(axes, q, coeffs, inputs)
        q = q - minimum
        print(f"Best fit: {coeffs[0]} = {best[0]:.4g}")
        for level, cl in [(1.0, "68%"), (3.84, "95%")]:
            print(f"  {cl} CL: " + " U ".join(f"[{lo:.4g}, {hi:.4g}]" for lo, hi in intervals(x, q, level)))
        np.savetxt(out + ".txt", np.column_stack([x, q]), fmt="%.8g", header=f"{coeffs[0]} -2dlnL")

        plt.plot(x, q, color="black")
        for level in (1.0, 3.84):
            plt.axhline(level, color="grey", linestyle="--", linewidth=1)
        plt.xlim(x[0], x[-1])
        plt.ylim(0, 10)
        plt.xlabel(coeffs[0])
        plt.ylabel(r"$-2\,\Delta\ln L$")
    else:
        x, y = fit_ranges(axes, [limits is not None for _, limits in coefficients], coeffs, inputs)
        q = grid_scan([x, y], coeffs, inputs)
        (best_x, best_y), minimum = best_fit([x, y], q, coeffs, inputs)
        q = q - minimum
        print(f"Best fit: {coeffs[0]} = {best_x:.4g}, {coeffs[1]} = {best_y:.4g}")
        print(f"Ranges: {coeffs[0]} [{x[0]:.4g}, {x[-1]:.4g}], {coeffs[1]} [{y[0]:.4g}, {y[-1]:.4g}]")
        points = np.column_stack([np.repeat(x, len(y)), np.tile(y, len(x)), q.ravel()])
        np.savetxt(out + ".txt", points, fmt="%.8g", header=f"{coeffs[0]} {coeffs[1]} -2dlnL")

        q = q.T  # rows = y, columns = x for the plot
        plt.pcolormesh(x, y, q, vmin=0, vmax=10, cmap="Blues_r", shading="auto", rasterized=True)  # keeps the pdf light
        plt.colorbar(label=r"$-2\,\Delta\ln L$")
        # 68% and 95% CL for two parameters
        plt.contour(x, y, q, levels=[2.30, 5.99], colors="black", linestyles=["solid", "dashed"])
        plt.plot([], [], "k-", label="68% CL")
        plt.plot([], [], "k--", label="95% CL")
        plt.plot(best_x, best_y, "k+", markersize=10, label="Best fit")
        plt.plot(0, 0, "r*", markersize=10, label="SM")
        plt.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9)  # above the plot
        plt.xlabel(coeffs[0])
        plt.ylabel(coeffs[1])

    plt.title(f"{title} ({SCALINGS[name][1]})", fontsize=9, pad=6 if len(coeffs) == 1 else 26)
    plt.savefig(out + ".pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Wrote {out}.txt and {out}.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("coefficients", nargs="+", help="one (1D) or two (2D) coefficients: name or name=min,max")
    parser.add_argument("--scaling", choices=list(SCALINGS), help="scaling equation: linear-only or linear+quadratic (default: both)")
    parser.add_argument("--points", type=int, help="points per coefficient (default: 201 for 1D, 101 for 2D)")
    parser.add_argument("--observables", nargs="+", default=list(OBSERVABLES), choices=list(OBSERVABLES))
    parser.add_argument("--custom", action="store_true", help='use the scaling equations with the custom treatment (production modes and decay), output labelled "_custom"')
    parser.add_argument("--observed", action="store_true", help='use the observed results instead of the Asimov ones, output labelled "_observed"')
    args = parser.parse_args()
    if len(args.coefficients) > 2:
        parser.error("at most two coefficients can be scanned")
    label = "_custom" if args.custom else ""
    data = "observed" if args.observed else "asimov"

    scaling, best, cov_inv = load_inputs(args.observables, label, data)
    available = sorted({c for term in scaling for c in term})

    coefficients = []  # (name, limits), limits = None when the range has to be chosen automatically
    for arg in args.coefficients:
        coeff, _, limits = arg.partition("=")
        if coeff not in available:
            parser.error(f"unknown coefficient {coeff}, available: {' '.join(available)}")
        coefficients.append((coeff, [float(x) for x in limits.split(",")] if limits else None))
    npoints = args.points or (201 if len(coefficients) == 1 else 101)
    print(f"Scanning {', '.join(c for c, _ in coefficients)} using {len(best)} bins of {', '.join(args.observables)} ({data})")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = f"{OUT_DIR}/scan_" + "_".join(c for c, _ in coefficients)
    if len(args.observables) < len(OBSERVABLES):
        out += "_" + "-".join(args.observables)

    for name in [args.scaling] if args.scaling else list(SCALINGS):
        # the linear-only scaling equation is given by the a_* terms alone
        terms = {term: val for term, val in scaling.items() if len(term) <= SCALINGS[name][0]}
        title = ", ".join(args.observables) + (" - custom" if args.custom else "") + (" - observed" if args.observed else "")
        scan(coefficients, name, (terms, best, cov_inv), npoints, f"{out}_{name}{label}" + ("_observed" if args.observed else ""), title)
