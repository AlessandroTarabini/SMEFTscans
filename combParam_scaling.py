"""Combine production (i), decay (f) and total width (tot) into the final scaling equation.

For each production mode and each bin (eq. 16):

  mu^{i,f}(c) = 1 + sum_j (A^i_j + A^f_j - A^tot_j) c_j
                  + sum_jk (B^i_jk + B^f_jk - B^tot_jk) c_j c_k
                  + (A^i.c)(A^f.c) - (A^i.c)(A^tot.c) - (A^f.c)(A^tot.c) + (A^tot.c)^2

The result is again a quadratic polynomial, saved in the "common" json layout
(central values only):

  mu[bin] = 1 + sum_j a_j[bin] c_j + sum_{j<=k} b_j_k[bin] c_j c_k

The linear-only scaling equation, mu^i(c) = 1 + sum_j (A^i_j + A^f_j - A^tot_j) c_j,
is given by the a_* terms alone.

  python3 combParam_scaling.py            # -> scaling/scaling_<production>_<decay>_<obs>.json
  python3 combParam_scaling.py --custom   # -> scaling/scaling_<production>_<decay>_<obs>_custom.json

Custom treatment (--custom):
  ggH                       : the custom parameterisation written by combParam_ggH.py --custom is used
  qqH, WH_lep, ZH_lep, ttH  : the linear terms A^i listed in CUSTOM_ZERO are forced to zero (see custom_production)
  decay                     : the linear terms A^f listed in CUSTOM_ZERO_DECAY are forced to zero (see custom_decay)
"""
import argparse
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, "params")
QQH_DIR = "/eos/user/a/atarabin/EFTparams/qqH_largeStat/equations"  # produced with larger statistics
VH_DIR = "/eos/user/a/atarabin/EFTparams/qqH_WHlep_ZHlep_SMEFTsim/equations"
TTH_DIR = "/eos/user/a/atarabin/EFTparams/ttH_SMEFTsim/equations"
OUT_DIR = os.path.join(HERE, "scaling")

PRODUCTION = {
    "ggH": PARAMS + "/ggH_{obs}{label}.common.json",  # label = "_custom" with --custom
    "qqH": QQH_DIR + "/qqH_SMEFTsim_topU3l_CPV.{obs}.common.json",
    "WH_lep": VH_DIR + "/WH_lep_SMEFTsim_topU3l_CPV.{obs}.common.json",
    "ZH_lep": VH_DIR + "/ZH_lep_SMEFTsim_topU3l_CPV.{obs}.common.json",
    "ttH": TTH_DIR + "/ttH_SMEFTsim_topU3l_CPV.{obs}.common.json",
}
# sm_xs in the EFT2Obs files is the fiducial XS x BR in fb (after the Rivet selection) divided by the events per job
# ("nevents" of the production): sm_xs * EVENTS_PER_JOB is in fb. To be updated when a parameterisation is replaced.
EVENTS_PER_JOB = {"ggH": 2500, "qqH": 3000, "WH_lep": 2000, "ZH_lep": 2000, "ttH": 2000}
DECAY = {"Hgg": "/eos/user/a/atarabin/EFTparams/Hgg_SMEFTsim/H_aa_SMEFTsim_topU3l_CPV.myh1.common.json"}
TOT = PARAMS + "/Higgs_tot.json"
OBSERVABLES = ["PTH", "NJ", "PTJ0", "MJJ", "DPhiJ0J1"]

# Custom treatment of qqH, WH_lep, ZH_lep and ttH: observable -> coefficients with the linear term A^i forced to zero
CUSTOM_ZERO = {
    "PTH": ["chbtil", "chwtil", "chwbtil"],
    "NJ": ["chbtil", "chwtil", "chwbtil"],
    "PTJ0": ["chbtil", "chwtil", "chwbtil"],
    "MJJ": ["chbtil", "chwtil", "chwbtil"],
    "DPhiJ0J1": ["chbtil"],
}
# Custom treatment of the decay: coefficients with the linear term A^f forced to zero
CUSTOM_ZERO_DECAY = ["chbtil", "chwtil", "chwbtil"]

# A parameterisation is a dict {(c_j,): A_j, (c_j, c_k): B_jk} with c_j <= c_k (alphabetical).


def custom_production(prod, production, obs):
    """Custom treatment of a production parameterisation (label "_custom").

    ggH: nothing to do here, the custom parameterisation is written by combParam_ggH.py --custom.
    qqH, WH_lep, ZH_lep, ttH: A_chbtil = 0 for all the observables,
                              A_chwtil = A_chwbtil = 0 for all the observables but DPhiJ0J1.
    """
    if production != "ggH":
        for coeff in CUSTOM_ZERO[obs]:
            if (coeff,) in prod:
                prod[(coeff,)] = np.zeros_like(prod[(coeff,)])
    return prod


def custom_decay(dec):
    """Custom treatment of the decay parameterisation (label "_custom"): A_chbtil = A_chwtil = A_chwbtil = 0."""
    for coeff in CUSTOM_ZERO_DECAY:
        if (coeff,) in dec:
            dec[(coeff,)] = 0.0
    return dec


def load_common(filename):
    """Binned parameterisation: "a_x" / "b_x_y" -> array over the bins."""
    with open(filename) as f:
        d = json.load(f)
    terms = {tuple(sorted(k.split("_")[1:])): np.array(v, dtype=float) for k, v in d["data"]["central"].items()}
    return terms, d["metadata"]["observable_names"], d["data"]["sm_xs"]


def load_inclusive(filename):
    """Inclusive parameterisation in the common json format (one bin): "a_x" / "b_x_y" -> number."""
    terms, names, _ = load_common(filename)
    assert len(names) == 1, f"{filename} is not inclusive"
    return {term: float(val[0]) for term, val in terms.items()}


def load_flat(filename):
    """Inclusive parameterisation: "A_x" / "B_x_2" / "B_x_y" -> number (the "u_*" keys are ignored)."""
    with open(filename) as f:
        d = json.load(f)
    terms, duplicated = {}, set()
    for k, v in d.items():
        if k.startswith("u_"):
            continue
        coeffs = k.split("_")[1:]
        if coeffs[-1] == "2":  # B_x_2 is the x^2 term
            coeffs = [coeffs[0], coeffs[0]]
        term = tuple(sorted(coeffs))
        if term in terms:
            duplicated.add(term)
        terms[term] = v
    # WARNING: some cross terms are stored twice with different values (B_x_y and B_y_x).
    # They are never used in the scans, so they are fixed to zero.
    if duplicated:
        print(f"WARNING: {os.path.basename(filename)}: {len(duplicated)} cross terms appear as both B_x_y and B_y_x, fixed to zero:")
        print("         " + ", ".join("_".join(t) for t in sorted(duplicated)))
    for term in duplicated:
        terms[term] = 0.0
    return terms


def product(p1, p2, cj, ck):
    """Coefficient of c_j c_k (c_j <= c_k) in (sum_j A1_j c_j) * (sum_j A2_j c_j)."""
    a1j, a1k = p1.get((cj,), 0.0), p1.get((ck,), 0.0)
    a2j, a2k = p2.get((cj,), 0.0), p2.get((ck,), 0.0)
    return a1j * a2j if cj == ck else a1j * a2k + a1k * a2j


def scaling(prod, dec, tot):
    """Eq. 16."""
    out = {}
    # A^i + A^f - A^tot and B^i + B^f - B^tot
    for sign, p in [(+1, prod), (+1, dec), (-1, tot)]:
        for term, val in p.items():
            out[term] = out.get(term, 0.0) + sign * val
    # products of the linear terms
    coeffs = sorted({c for p in (prod, dec, tot) for term in p for c in term})
    for j, cj in enumerate(coeffs):
        for ck in coeffs[j:]:
            out[(cj, ck)] = (
                out.get((cj, ck), 0.0)
                + product(prod, dec, cj, ck)
                - product(prod, tot, cj, ck)
                - product(dec, tot, cj, ck)
                + product(tot, tot, cj, ck)
            )
    return out


def bin_edges(name):
    """Edges encoded at the end of a bin name, e.g. "dphi_jj_m5_m3p14" -> (-5, -3.14), "njets_eta4p7_geq4" -> (4,)."""
    edges = re.findall(r"_(?:geq)?(m?\d+(?:p\d+)?|inf)(?=_|$)", name)
    return tuple(float(e.replace("m", "-").replace("p", ".")) for e in edges)


def write(terms, names, sm_xs, metadata, filename):
    nbins = len(names)
    order = sorted(range(nbins), key=lambda i: bin_edges(names[i]))  # bins in increasing order
    central = {}
    for term in sorted(terms):
        val = (terms[term] * np.ones(nbins))[order]
        if np.any(val != 0):  # terms that vanish in all the bins are not saved
            central[("a_" if len(term) == 1 else "b_") + "_".join(term)] = [float("%.8g" % v) for v in val]
    res = {
        "metadata": dict(
            metadata,
            coefficients=sorted({c for k in central for c in k.split("_")[1:]}),
            observable_names=[names[i] for i in order],
            observable_shape="(%d,)" % nbins,
        ),
        "data": {"central": central, "sm_xs": [sm_xs[i] for i in order]},  # sm_xs is the one of the production mode
    }
    s = json.dumps(res, sort_keys=True, indent=1)
    s = re.sub(r"\[[^\[\]]*\]", lambda m: " ".join(m.group().split()), s)  # one line per list
    with open(filename, "w") as f:
        f.write(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--custom", action="store_true", help='custom treatment of the production modes and of the decay, output labelled "_custom"')
    args = parser.parse_args()
    label = "_custom" if args.custom else ""

    os.makedirs(OUT_DIR, exist_ok=True)
    tot = load_flat(TOT)
    for decay, decay_file in DECAY.items():
        dec = load_inclusive(decay_file)
        if args.custom:
            dec = custom_decay(dec)
        for production, production_file in PRODUCTION.items():
            for obs in OBSERVABLES:
                filename = production_file.format(obs=obs, label=label)
                if not os.path.exists(filename):
                    print(f"Skipping {production} {obs}: {filename} not found")
                    continue
                prod, names, sm_xs = load_common(filename)
                if args.custom:
                    prod = custom_production(prod, production, obs)
                out = f"{OUT_DIR}/scaling_{production}_{decay}_{obs}{label}.json"
                metadata = {"production": production, "decay": decay, "observable": obs}
                write(scaling(prod, dec, tot), names, sm_xs, metadata, out)
                print(f"Wrote {out}")
