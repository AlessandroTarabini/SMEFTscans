# Simplified-likelihood EFT scans (H → γγ)

Small scripts that build the EFT scaling equations of the H → γγ differential cross sections
(PTH, NJ, PTJ0, MJJ, DPhiJ0J1) and run 1D / 2D likelihood scans of the Wilson coefficients
in the simplified likelihood approach.

## Commands

Run everything from this directory, in this order:

```bash
python3 combParam_ggH.py        # 1. ggH parameterisation            -> params/ggH_<obs>.common.json
python3 combParam_scaling.py    # 2. production x decay / width      -> scaling/scaling_<production>_Hgg_<obs>.json
python3 combParam_final.py      # 3. average of the production modes -> scaling/scaling_combined_<obs>.json
python3 likelihoodScan.py chg   # 4. likelihood scan                 -> scans/scan_<coefficients>_<linear|quadratic>.txt/.pdf
```

With the custom treatment (see below), add `--custom` to all four commands.
The outputs get the label `_custom`, so the two versions can coexist:

```bash
python3 combParam_ggH.py --custom
python3 combParam_scaling.py --custom
python3 combParam_final.py --custom
python3 likelihoodScan.py chg chgtil --custom
```

Options of the scan (one coefficient = 1D scan, two coefficients = 2D scan):

```bash
python3 likelihoodScan.py chg                        # both scaling equations, range chosen automatically
python3 likelihoodScan.py chg --scaling linear       # linear-only
python3 likelihoodScan.py chg --scaling quadratic    # linear+quadratic
python3 likelihoodScan.py chg=-0.01,0.01             # range given by hand
python3 likelihoodScan.py chg chb                    # 2D: ranges adjusted to contain the 95% CL region
python3 likelihoodScan.py chg --observables PTH NJ   # only a subset of the observables
python3 likelihoodScan.py chg --points 401           # points per coefficient
python3 likelihoodScan.py chg --observed             # observed results instead of the Asimov ones (output labelled _observed)
```

## What each step does

1. **`combParam_ggH.py`**: sums the SMEFT@NLO ggH contributions term by term
   (uncertainties in quadrature) and renames the coefficients to the SMEFTsim notation.
2. **`combParam_scaling.py`**: for each production mode `i`, combines production, decay (`f`) and total width:

   ```
   mu = 1 + sum_j (A^i_j + A^f_j - A^tot_j) c_j
          + sum_jk (B^i_jk + B^f_jk - B^tot_jk) c_j c_k
          + (A^i.c)(A^f.c) - (A^i.c)(A^tot.c) - (A^f.c)(A^tot.c) + (A^tot.c)^2
   ```

   The linear-only equation is the first line alone. The result is stored expanded,
   as `a_j` (linear) and `b_j_k` (quadratic) terms per bin.
3. **`combParam_final.py`**: averages the production modes in each bin, weighted by their SM fiducial cross section in fb
   (`sm_xs` × events per job, see the notes). This is just the weighted average based on the XS from MG5, not the correct approach.
4. **`likelihoodScan.py`**: `-2 dlnL = (mu(c) - r)^T V^-1 (mu(c) - r) - min`, with the measured signal strengths
   (`<obs>_asimov*.txt`, or `<obs>_observed*.txt` with `--observed`) and the correlation matrix from `xs_scans/`
   (the same matrix for Asimov and observed). The uncertainty of each bin is the larger of the up and down ones,
   the bins that are not in the correlation matrix are not used, and the coefficients that are not scanned are fixed to zero.
   The minimum (best fit) is found inside the scanned ranges with a minimiser (scipy), started from the SM and from the lowest point of the scan.

## Parameterisations

All the inputs are in `/eos/user/a/atarabin/EFTparams/`, except the total width.

| Piece | Input | Used as |
|---|---|---|
| ggH | `ggH_SMEFTatNLO/` | loop + tree + tree-loop-2 + tree-loop-4 (`b_cpg_cpg` dropped from tree-loop-4), renamed with `ROSETTA` in `combParam_ggH.py`; `sm_xs` from the loop contribution |
| qqH | `qqH_largeStat/equations/` | as it is |
| WH_lep, ZH_lep | `qqH_WHlep_ZHlep_SMEFTsim/equations/` | as it is |
| ttH | `ttH_SMEFTsim/equations/` | as it is |
| Decay H → γγ | `Hgg_SMEFTsim/H_aa_SMEFTsim_topU3l_CPV.myh1.common.json` | as it is, same for all the production modes |
| Total width | `params/Higgs_tot.json` | the 14 cross terms stored twice (`B_x_y` and `B_y_x`) are fixed to zero |

For qqH, WH_lep, ZH_lep and ttH the files without tag are used (e.g. `qqH_SMEFTsim_topU3l_CPV.<obs>.common.json`).

### Custom treatment (`--custom`)

| Piece | Treatment | Where |
|---|---|---|
| ggH: PTH, NJ, PTJ0, MJJ | `chgtil` is introduced by hand: `A_chgtil = 0`, `B_chgtil^2 = B_chg^2` | `custom_ggH` in `combParam_ggH.py` |
| ggH: DPhiJ0J1 | parameterisation from `ggH_SMEFTsim/equations/`, `sm_xs` kept from SMEFT@NLO | `custom_ggH` in `combParam_ggH.py` |
| qqH, WH_lep, ZH_lep, ttH | `A_chbtil = 0` for all the observables; `A_chwtil = A_chwbtil = 0` for all the observables but DPhiJ0J1 | `CUSTOM_ZERO` in `combParam_scaling.py` |
| Decay H → γγ | `A_chbtil = A_chwtil = A_chwbtil = 0` | `CUSTOM_ZERO_DECAY` in `combParam_scaling.py` |

## Notes

- `sm_xs` in the EFT2Obs files is the SM cross section × BR(H → γγ) of each bin after the Rivet selection, in fb,
  divided by the events per job of the production (`nevents`). `combParam_final.py` multiplies it by `EVENTS_PER_JOB`
  (in `combParam_scaling.py`: ggH 2500, qqH 3000, WH_lep, ZH_lep and ttH 2000) to weight the production modes in fb.
  `EVENTS_PER_JOB` has to be updated when a parameterisation is replaced.
- The four ggH SMEFT@NLO contributions describe the same SM cross section, so the ggH `sm_xs` is the one of the loop contribution, not their sum.
- The Asimov signal strengths in `xs_scans/` are between 0.996 and 1.001, not exactly 1. When the scan has a degenerate
  direction (ring or valley), the best fit can therefore be anywhere along it, at the same likelihood as the SM to within 1e-4.
- MJJ is called `MassJ0J1` in `xs_scans/` and in the `--observables` option.
- `scaling/` and `scans/` are generated by the commands above and are not tracked by git (see `.gitignore`).
