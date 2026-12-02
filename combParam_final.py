"""Combine the scaling equations of the production modes into the final one.

In each bin the final scaling equation is the average of the production modes,
weighted by their SM fiducial cross section in fb (XS from MG5, after the Rivet selection):

  mu[bin] = sum_p xs_p[bin] * mu_p[bin] / sum_p xs_p[bin],   xs_p = sm_xs_p * EVENTS_PER_JOB[p]

sm_xs in the input files is in fb / (events per job), see EVENTS_PER_JOB in combParam_scaling.py.

Input: the files written by combParam_scaling.py. The output has the same layout (sm_xs = sum of xs_p, in fb).

  python3 combParam_final.py            # -> scaling/scaling_combined_<obs>.json
  python3 combParam_final.py --custom   # custom treatment (production modes and decay) -> scaling/scaling_combined_<obs>_custom.json
"""
import argparse

import numpy as np

from combParam_scaling import DECAY, EVENTS_PER_JOB, OBSERVABLES, OUT_DIR, PRODUCTION, bin_edges, load_common, write

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--custom", action="store_true", help='use the scaling equations with the custom treatment, output labelled "_custom"')
    args = parser.parse_args()
    label = "_custom" if args.custom else ""

    print("WARNING: the final scaling equation is just the weighted average of the production modes, based on the XS from MG5 (sm_xs)")
    for decay in DECAY:
        for obs in OBSERVABLES:
            scalings, xs = {}, {}
            for production in PRODUCTION:
                scalings[production], names_p, sm_xs = load_common(f"{OUT_DIR}/scaling_{production}_{decay}_{obs}{label}.json")
                if not xs:
                    names = names_p  # the bin names of the first production mode are used in the output
                # the bin names can differ between production modes (e.g. pt_h_450_inf / pT_h_450_10000): match the lower edges
                assert [bin_edges(n)[0] for n in names_p] == [bin_edges(n)[0] for n in names], f"Bins do not match for {production} {obs}"
                xs[production] = np.array(sm_xs, dtype=float) * EVENTS_PER_JOB[production]  # in fb
            xs_tot = sum(xs.values())

            final = {}
            print(f"\n{obs}: weights per bin (fiducial XS x BR in fb: " + ", ".join(f"{p} {x.sum():.3g}" for p, x in xs.items()) + ")")
            for production in PRODUCTION:
                weight = xs[production] / xs_tot
                print(f"  {production:7s}" + " ".join("%9.3g" % w for w in weight))
                for term, val in scalings[production].items():
                    final[term] = final.get(term, 0.0) + weight * val

            out = f"{OUT_DIR}/scaling_combined_{obs}{label}.json"
            metadata = {"production": "+".join(PRODUCTION), "decay": decay, "observable": obs}
            write(final, names, ["%g" % x for x in xs_tot], metadata, out)
            print(f"Wrote {out}")
