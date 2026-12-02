"""Build the ggH parameterisation ("common" json format) from the SMEFT@NLO ones.

  ggH = loop + tree + tree-loop-2 + tree-loop-4, summed term by term (uncertainties in quadrature),
  then renamed to the SMEFTsim notation (ROSETTA). sm_xs is the one of the loop contribution.

  python3 combParam_ggH.py            # -> params/ggH_<obs>.common.json
  python3 combParam_ggH.py --custom   # -> params/ggH_<obs>_custom.common.json (see custom_ggH)
"""
import argparse
import json
import os
import re

import numpy as np

a_s = 0.1181
g_s = 2 * np.sqrt(a_s * np.pi)

IN_DIR = "/eos/user/a/atarabin/EFTparams/ggH_SMEFTatNLO"
SMEFTSIM_DIR = "/eos/user/a/atarabin/EFTparams/ggH_SMEFTsim/equations"  # used by the custom treatment
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params")

# observable -> name used in the file of each contribution
GGH_CONTRIBUTIONS = ["loop", "tree", "tree-loop-2", "tree-loop-4"]
GGH_OBSERVABLES = {
    "PTH": {"loop": "PTH", "tree": "pt_h", "tree-loop-2": "pt_h", "tree-loop-4": "pt_h"},
    "NJ": {c: "NJ" for c in GGH_CONTRIBUTIONS},
    "PTJ0": {c: "PTJ0" for c in GGH_CONTRIBUTIONS},
    "MJJ": {c: "MJJ" for c in GGH_CONTRIBUTIONS},
    "DPhiJ0J1": {c: "DPhiJ0J1" for c in GGH_CONTRIBUTIONS},
}

# terms to drop from a given contribution before summing
GGH_DROP = {"tree-loop-4": ["b_cpg_cpg"]}

# SMEFT@NLO coefficient = factor * SMEFTsim coefficient
ROSETTA = {
    "cll1221": ("cll1", 1.0),
    "cpdc": ("chdd", 1.0),
    "cdp": ("chbox", 1.0),
    "c3pl1": ("chl3", 1.0),
    "c3pl2": ("chl3", 1.0),
    "ctp": ("cthre", 1.0),
    "ctg": ("ctgre", -1.0 / g_s),
    "cpg": ("chg", 1.0),
}


def load(filename):
    """Read a common json into numpy arrays."""
    with open(filename) as f:
        d = json.load(f)
    return {
        "names": d["metadata"]["observable_names"],
        "central": {k: np.array(v, dtype=float) for k, v in d["data"]["central"].items()},
        "u_MC": {k: np.array(v, dtype=float) for k, v in d["data"]["u_MC"].items()},
        "sm_xs": np.array(d["data"]["sm_xs"], dtype=float),
    }


def add(params):
    """Sum parameterisations term by term (uncertainties in quadrature).
    sm_xs is not summed: all the contributions describe the same SM cross section, the one of the first (loop) is kept."""
    names = params[0]["names"]
    zeros = np.zeros(len(names))
    out = {"names": names, "central": {}, "u_MC": {}, "sm_xs": params[0]["sm_xs"]}
    for p in params:
        assert p["names"] == names, "Bins do not match between contributions"
        for term in p["central"]:
            out["central"][term] = out["central"].get(term, zeros) + p["central"][term]
            out["u_MC"][term] = np.sqrt(out["u_MC"].get(term, zeros) ** 2 + p["u_MC"][term] ** 2)
    return out


def rename(p, rosetta):
    """Translate the coefficients; terms that end up with the same name are merged."""
    zeros = np.zeros(len(p["names"]))
    out = {"names": p["names"], "central": {}, "u_MC": {}, "sm_xs": p["sm_xs"]}
    for term in p["central"]:
        kind, *coeffs = term.split("_")  # "a_x" or "b_x_y"
        factor = 1.0
        new_coeffs = []
        for c in coeffs:
            new_c, f = rosetta.get(c, (c, 1.0))
            new_coeffs.append(new_c)
            factor *= f
        new_term = "_".join([kind] + sorted(new_coeffs))
        out["central"][new_term] = out["central"].get(new_term, zeros) + factor * p["central"][term]
        out["u_MC"][new_term] = np.sqrt(out["u_MC"].get(new_term, zeros) ** 2 + (factor * p["u_MC"][term]) ** 2)
    return out


def write(p, filename):
    """Write a parameterisation in the common json format."""
    coeffs = sorted({c for term in p["central"] for c in term.split("_")[1:]})
    res = {
        "metadata": {
            "coefficients": coeffs,
            "observable_names": p["names"],
            "observable_shape": "(%d,)" % len(p["names"]),
        },
        "data": {
            "central": {k: np.round(v, 6).tolist() for k, v in p["central"].items()},
            "u_MC": {k: np.round(v, 6).tolist() for k, v in p["u_MC"].items()},
            "sm_xs": ["%g" % v for v in p["sm_xs"]],
        },
    }
    s = json.dumps(res, sort_keys=True, indent=1)
    s = re.sub(r"\[[^\[\]]*\]", lambda m: " ".join(m.group().split()), s)  # one line per list
    with open(filename, "w") as f:
        f.write(s)


def combine_ggH(obs):
    params = []
    for contrib in GGH_CONTRIBUTIONS:
        p = load(f"{IN_DIR}/{contrib}_CMS_2025_I2915441_{GGH_OBSERVABLES[obs][contrib]}.common.json")
        for term in GGH_DROP.get(contrib, []):
            del p["central"][term], p["u_MC"][term]
        params.append(p)
    return rename(add(params), ROSETTA)


def custom_ggH(obs):
    """Custom treatment of ggH (label "_custom"): SMEFT@NLO has no CP-odd operator, so chgtil is introduced by hand.

      A_chg      : as it is
      A_chgtil   = 0
      B_chgtil^2 = B_chg^2
      (all the other terms are unchanged, there are no cross terms with chgtil)

    Exception: DPhiJ0J1, where the whole parameterisation is the SMEFTsim one (sm_xs is kept from SMEFT@NLO).
    """
    p = combine_ggH(obs)
    if obs == "DPhiJ0J1":
        smeftsim = load(f"{SMEFTSIM_DIR}/ggH_SMEFTsim_topU3l_CPV.{obs}.common.json")
        assert smeftsim["names"] == p["names"], "Bins do not match between SMEFTsim and SMEFT@NLO"
        # WARNING: the equations are from SMEFTsim but sm_xs (used to weight the production modes) is from SMEFT@NLO
        print(f"WARNING: custom ggH {obs}: the parameterisation is taken from SMEFTsim, but sm_xs is kept from SMEFT@NLO")
        smeftsim["sm_xs"] = p["sm_xs"]
        return smeftsim
    for kind in ("central", "u_MC"):
        p[kind]["a_chgtil"] = np.zeros(len(p["names"]))
        p[kind]["b_chgtil_chgtil"] = p[kind]["b_chg_chg"].copy()
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--custom", action="store_true", help='custom treatment of ggH (see custom_ggH), output labelled "_custom"')
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    for obs in GGH_OBSERVABLES:
        if args.custom:
            p, out = custom_ggH(obs), f"{OUT_DIR}/ggH_{obs}_custom.common.json"
        else:
            p, out = combine_ggH(obs), f"{OUT_DIR}/ggH_{obs}.common.json"
        write(p, out)
        print(f"Wrote {out}")
