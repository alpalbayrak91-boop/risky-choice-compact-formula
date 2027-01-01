# A rank-dependent, scale-normalised formula for aggregate binary risky choice (technical note)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25130728.svg)](https://doi.org/10.5281/zenodo.25130728)

Cite as: Albayrak, A. (2026). risky-choice-compact-formula, v1.0.0. Zenodo. https://doi.org/10.5281/zenodo.25130729 (version DOI; the badge above is the concept DOI that always resolves to the latest version).

**Author:** Alp Albayrak, Independent researcher, Istanbul, Türkiye (ORCID [0009-0008-9737-4477](https://orcid.org/0009-0008-9737-4477)).
**Version:** v1.0.0 (12 December 2026). Software and technical note; MIT licence.

**Summary, stated plainly.** An 8-parameter closed-form formula reaches a test MSE of 0.009640 (SE 0.000064) on choices13k
(50 random 90/10 splits, re-fitted on each split). The best published model under the same protocol, BEAST-GB
(a gradient-boosting model, Plonsky et al., arXiv:1904.06866), reaches 0.00843, so it is more accurate: this formula
has about 14 % higher error (0.009640 / 0.00843 = 1.144). What this formula offers is not accuracy but size and
readability: eight fitted numbers and one closed expression that can be read, differentiated and criticised, against a black
box. The 12-parameter formula of Section 11 (0.00913 in the stored 50-split log) is also above BEAST-GB. The target is an
aggregate choice share with a noise floor of about 0.0068, and the structure was chosen with access to most of the data (Section 7).
Independent re-run for this release: 50 splits with `fit_eval.py`, mean test MSE 0.009634 (SE 0.000059), see Section 4.

Status: technical note, 28 November 2026 (v1.0.0 release notes added 12 December 2026). Not peer reviewed. Numbers below are taken from script outputs (see `results.json`).
Wording note: no claim of novelty or of being best is made here; the tables give numbers and state where the
evaluation protocol is the same as, or different from, the cited work.

## 1. Problem

Each problem offers two gambles, A and B, with explicit outcomes and probabilities. The target is the share of
choices for B, aggregated over participants (`bRate`). The data set is choices13k (Peterson et al., 2021), restricted
as in the literature to problems with feedback and without ambiguity: 9,831 problems. Option A has at most two
outcomes; option B is built by the CPC15 problem generator (Erev et al., 2017) and has up to 9 outcomes.

The goal was a short, closed-form, interpretable formula (at most 12 free parameters) with low out-of-sample mean
squared error (MSE) on `bRate`.

## 2. The formula

Notation for one problem. Option B has outcomes x_j with probabilities p_j (zero-probability outcomes dropped,
equal outcomes merged). Option A pays H_A with probability p_A and L_A otherwise (generator parameters).
LotShape_B is the generator's lottery-shape code of B ('-' means B is not a multi-outcome lottery).

Probability weighting (two-parameter Prelec) and utility (power, sign preserving):

```math
w(P) = \exp\!\big(-\delta\,(-\ln P)^{\gamma}\big), \qquad u(x) = \operatorname{sign}(x)\,|x|^{\alpha}
```

In the implementation P is floored at 1e-12 inside the logarithm, so w(0) is a small positive number rather than 0.

Rank-dependent decision weights of B, and the two decision weights of A:

```math
\pi_j = w\big(P(X_B \ge x_j)\big) - w\big(P(X_B > x_j)\big), \qquad \omega_H = w(p_A), \quad \omega_L = 1 - w(p_A)
```

Rank-dependent utility (RDU) difference and its scale:

```math
\Delta = \sum_j \pi_j\, u(x_j) - \big[\omega_H\, u(H_A) + \omega_L\, u(L_A)\big]
```

```math
S = \sum_j \pi_j \big[\omega_H\, |x_j - H_A| + \omega_L\, |x_j - L_A|\big]
```

Win term (probability that an independent draw of B beats A, minus the reverse) and sign term:

```math
W = \sum_j p_j \big[p_A \operatorname{sign}(x_j - H_A) + (1 - p_A)\operatorname{sign}(x_j - L_A)\big] = P(B > A) - P(B < A)
```

```math
G = \big[P(B > 0) - P(B < 0)\big] - \big[P(A > 0) - P(A < 0)\big]
```

Prediction:

```math
P(\text{choose } B) = \sigma\!\left(\kappa\,\frac{\Delta}{\operatorname{sign}(S)\,|S|^{\beta}} + w_{\text{win}}\, W + \frac{G}{\tau} + w_{\text{lot}}\,\mathbf{1}[\text{LotShape}_B \neq \text{'-'}]\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
```

The ratio is set to 0 when the absolute denominator is below 1e-9; z is clipped to [-50, 50].

What each term says:

| term | meaning |
|---|---|
| Delta | difference in rank-dependent utility: outcomes are transformed by u, probabilities by cumulative Prelec weighting |
| S, beta | decision-weighted expected absolute payoff gap between the two options; the utility difference is divided by S to the power beta, so the same value difference counts more when the two options are close to each other |
| W | how often B pays more than A minus how often it pays less (independent draws); a regret / "probability of being better" cue |
| G | difference in the probability of a gain minus the probability of a loss; a sign heuristic |
| lottery indicator | a constant bias for or against B when B is a multi-outcome lottery |

Parameters (8). "Search value" is the value returned by the search (fitted on a 6,882-problem subset);
"fit on 9,831" is our re-fit on all 9,831 problems (used for the CPC18 transfer test).

| symbol | code name | search value | fit on 9,831 |
|---|---|---|---|
| gamma | g | 0.65849 | 0.65926 |
| delta | d | 0.79210 | 0.78719 |
| alpha | a | 0.76848 | 0.76899 |
| beta | bsc | 0.90550 | 0.90625 |
| kappa | w_rdu | 2.52558 | 2.49261 |
| w_win | w_win | 0.55595 | 0.56496 |
| tau | tau_s | 4.33457 | 4.19031 |
| w_lot | w_lot | 0.12964 | 0.12113 |

Option A with a multi-outcome lottery never occurs in choices13k. It occurs in 15 of the 180 CPC18 risk menus. For
those menus only, `model.py` replaces (omega_H, omega_L) at (H_A, L_A) by rank-dependent weights over A's full
distribution (built the same way as pi_j), and uses A's full distribution in S and W. This extension is our choice; it
is not part of the searched formula. CPC18 results are also reported without these 15 menus.

## 3. Evaluation protocol (choices13k)

- 9,831 problems; 50 random splits, 90 % fit / 10 % test (983 test problems), as in Peterson et al. (2021) and the
  works compared in Section 5.
- On each split all parameters are re-fitted on the 90 % part by least squares on `bRate`: three starts (the search
  values and two multiplicative perturbations, factor exp(0.3 z), z standard normal), L-BFGS-B with finite-difference
  gradients (up to 3,000 function evaluations), then a Nelder-Mead polish from the best result.
- Convergence evidence: in 49 of 50 splits all three starts reached the same training MSE (spread below 1e-14);
  in the remaining split one start stopped at a worse point and the other two agreed. The Nelder-Mead polish
  improved the training MSE by at most 6e-16.
- Two independent implementations (the search's expression interpreter and a hand-written numpy version) agree to
  1.4e-10 in predicted probability; the residual comes from floating-point summation order amplified by the
  non-differentiable point of (-ln P)^gamma at P = 1.

## 4. Results (choices13k, 50 splits)

| model | parameters | mean test MSE | SE over splits |
|---|---|---|---|
| this formula | 8 | 0.009640 | 0.000064 |
| cumulative prospect theory, Tversky-Kahneman weighting (our baseline) | 6 | 0.020937 | 0.000122 |
| 4-parameter mixture inspired by BEAST (our baseline) | 4 | 0.020964 | 0.000121 |

Baseline rows come from an earlier run on the same 50 splits with a 400-evaluation cap (both baselines reached the
optimiser's convergence flag on every split). Noise floor (mean over problems of the squared standard error of
`bRate`, sd^2/n): 0.0068 (0.0072 with n - 1 in the denominator).

Splits in `fit_eval.py`. The measured run above indexed the 9,831 problems in a fixed internal order. `fit_eval.py`
permutes the problems in the order of the public file, so its 50 splits are different random splits of the same
problems; with that ordering the mean test MSE is 0.009634 (SE 0.000059), computed with the fast internal implementation on those splits; `fit_eval.py` itself was run on the first 3 splits and agreed with it to 3e-11.

Component removal (each variant re-fitted on the same 50 splits with the same procedure; paired difference =
mean over splits of [variant MSE minus full-model MSE], with its split-to-split SE):

| removed component | mean test MSE | SE | paired difference | paired SE |
|---|---|---|---|---|
| none (full formula) | 0.009640 | 0.000064 | - | - |
| (a) scale normalisation (denominator set to 1, beta dropped) | 0.014047 | 0.000102 | +0.004406 | 0.000068 |
| (b) win term W | 0.011005 | 0.000067 | +0.00136 | not computed |
| (c) sign term G | 0.009886 | 0.000067 | +0.000246 | 0.000017 |
| (d) lottery-shape bias | 0.009922 | 0.000063 | +0.000281 | 0.000013 |
| (e) probability weighting (w(P) = P; gamma, delta dropped) | 0.011902 | 0.000072 | +0.00226 | not computed |

Rows (b) and (e) come from the earlier run (400-evaluation cap, single start); their differences are differences of
means, not paired. For (a) the start at the search values always stopped at a poor point (training MSE about 0.020)
when the denominator is removed; the two other starts (kappa set to 0.1 and 0.01) agreed within 2.5e-9 on every split.

## 5. Comparison with published numbers (choices13k, 9,831 problems)

"Same protocol" means 50 random 90/10 splits of the 9,831 problems with re-fitting on each split. Even then the
splits themselves and the fitting procedures differ, so differences of the order of the SE are not meaningful.

| model | type | test MSE | protocol | same protocol? | source |
|---|---|---|---|---|---|
| this formula | 8-parameter closed form | 0.009640 | 50 x 90/10 | - | this note |
| BEAST-GB | gradient boosting on behavioural features | 0.00843 | 50 x 90/10 | same | Plonsky et al., arXiv:1904.06866 (v3) |
| gradient-boosted trees, combined features | black box | 0.00957 | 50 x 90/10 | same | Seror, arXiv:2603.04105 (v3), Table A.9 |
| gradient-boosted trees, summary statistics | black box | 0.00997 | 50 x 90/10 | same | Seror, arXiv:2603.04105 (v3), Table A.9 |
| AS-BEAST, manual theoretical segmentation | behavioural model, 4 segments x 6 parameters | 0.0106 | single 80/20 split | different | Shoshan, Hazan & Plonsky (2024), Decision, doi:10.1037/dec0000247, Table 1 |
| AS-BEAST, single segment | behavioural model | 0.0113 | single 80/20 split | different | same, Table 1 |
| Mixture of theories | neural mixture | 0.01139 | 50 x 90/10 | same | Seror, arXiv:2603.04105 (v3), Table 4 |
| rule gating (12 rules, softmax gate) | interpretable mixture | 0.01168 | 50 x 90/10 | same | Seror, arXiv:2603.04105 (v3), Table 4 |
| context-dependent network | neural | 0.01344 (0.0113 as quoted from Peterson et al.) | 50 x 90/10 | same | Seror, Table 4; Plonsky et al., arXiv:1904.06866 |
| neural PT / CPT / EU | neural utility models | 0.02064 / 0.02145 / 0.02215 | 50 x 90/10 | same | Seror, arXiv:2603.04105 (v3), Table 4 |
| best formula from LLM-guided symbolic regression | closed form, 10 constants | 0.0190 | split not stated in Appendix B (the 80/20 split is stated for the main experiment); 8,931 problems | different | Hong, Fan & Wang, arXiv:2606.10092, Appendix B, Table 5 |

The noise floor (0.0068) bounds what any model can reach on this target.

How this compares, without spin: BEAST-GB (0.00843) is better than this formula (0.009640) under the same protocol,
by 0.00121 in MSE, i.e. this formula has about 14 % higher error. The two gradient-boosted tree rows (0.00957, 0.00997)
are in the same range as this formula. The advantage claimed here is only parsimony and interpretability (8 parameters,
one expression, versus a black box fed with many engineered features); it is not a claim of lower error. A difference of this
size is many standard errors (SE about 0.00006), but the splits and fitting procedures of the cited works are not identical to ours.

## 6. Transfer to CPC18 (frozen parameters)

Set-up follows Seror (arXiv:2603.04105, Section 7.7 and Table 5): fit on all 9,831 choices13k problems, freeze the
parameters, predict the CPC18 calibration-set risk problems (no ambiguity), and compute the menu-level MSE.

- Data: CPC18 calibration raw data (Plonsky, Erev & Ert, 2017; Zenodo record 845873; licence CC-BY-4.0): 686
  participants, 210 games. Risk problems (Amb = 0): 182 games, 180 distinct menus (two pairs of games have identical
  parameters and are pooled), 443,000 trials, of which 354,400 are in feedback blocks 2-5. The 354,400 figure equals
  the trial count stated by Seror, so the primary target is the share of B choices in blocks 2-5 (feedback trials),
  per menu. All 5 blocks is reported as the alternative.
- Distributions are built from the generator parameters. Check of our generator: it reproduces the explicit
  distributions of all 14,568 rows of choices13k (both options, exact outcomes, probabilities within 1e-9) and of all
  210 CPC18 problems in the organisers' spreadsheet (both options; probabilities within 7.5e-8, the spreadsheet's
  rounding).
- Baselines were fitted and frozen the same way.

| model | menu MSE, blocks 2-5 (180 menus) | menu MSE, blocks 1-5 | trial Brier, blocks 2-5 | trial log loss, blocks 2-5 | source |
|---|---|---|---|---|---|
| this formula, fit on 9,831 | 0.01450 | 0.01277 | 0.1949 | 0.5683 | this note |
| this formula, search values (no re-fit) | 0.01450 | 0.01273 | 0.1949 | 0.5683 | this note |
| this formula, fit on 9,831, 165 menus where A is not a lottery | 0.01445 | 0.01256 | - | - | this note |
| CPT (Tversky-Kahneman weighting), fit on 9,831 | 0.03243 | 0.02906 | 0.2120 | 0.6136 | this note |
| BEAST-inspired 4-parameter mixture, fit on 9,831 | 0.03255 | 0.02924 | 0.2123 | 0.6141 | this note |
| constant 0.5 | 0.07203 | 0.06823 | - | - | this note |
| rule gating | 0.0148 | - | 0.1952 | 0.5705 | Seror, Table 5 |
| context-dependent network | 0.0173 | - | 0.1977 | 0.5763 | Seror, Table 5 |
| neural CPT / EU / PT | 0.0319 / 0.0318 / 0.0325 | - | 0.2111 / 0.2111 / 0.2120 | 0.6111 / 0.6115 / 0.6135 | Seror, Table 5 |
| value-based network | 0.0323 | - | 0.2122 | 0.6146 | Seror, Table 5 |
| mixture of theories | 0.0943 | - | 0.2713 | 0.7513 | Seror, Table 5 |

Comparability: same training data and the same frozen-parameter transfer; our CPT baseline (0.0324) lands close to
Seror's neural CPT (0.0319), which suggests the target definitions match, but Seror does not spell out the block
selection, so this is an inference from the trial count. Remaining differences: our fitting procedure, the extension of
the formula for the 15 menus where A is a lottery, and the formula ignores the correlation between the options' payoffs
(11 of the 182 games have Corr different from 0), as it does in choices13k.

See Section 14 for the December 2026 extension of this frozen-parameter transfer test to the 48 pure-risk games of the
held-out CPC18 competition test set (Zenodo record 2571510) and to the later 80-node search families.

## 7. Limits

- One training data set; the target is an aggregate choice share per problem, not individual behaviour.
- The parameters returned by the search were chosen on a 70 % subset of the same 9,831 problems that the 50 splits
  draw from, so the formula's structure was selected with access to most of the data; re-fitting on each split
  controls parameter values, not the choice of structure. The CPC18 test is the only evaluation on data the search
  never saw.
- CPC18 transfer is a single data set of 180 menus; no uncertainty interval is reported for it.
- Each component (Prelec weighting, power utility, payoff-difference scaling, probability-of-being-better, gain/loss
  sign cue) appears in earlier work (rank-dependent utility and Prelec weighting; decision field theory for
  difference-over-spread scaling; BEAST's regret and sign sampling tools). The combination in one closed formula is
  what is evaluated here; we did not find it in the literature we searched, which is not proof that it is absent.

## 8. How the formula was found

A fleet of LLM agents (Gemini models) searched over formulas written in a small JSON expression language and submitted
them to a verifier. The verifier scored each submission on a held-out set of 2,949 problems that the agents could not
see, using the submitted parameter values without re-fitting. This formula and all measurements in this note were
then re-implemented independently by Claude (Anthropic) in plain numpy, and re-measured under the literature protocol
above.

## 9. Data and licences

- choices13k: github.com/jcpeterson/choices13k. The repository has no licence file; its README asks users to cite
  Peterson et al. (2021) and Bourgin et al. (2019). This repository therefore does not contain the data; `fit_eval.py`
  downloads it at run time.
- CPC18 calibration data: Zenodo record 845873, CC-BY-4.0; downloaded at run time with `--cpc18`.

## 10. Files

- `model.py`: the formula, plain numpy, including the CPC15/CPC18 distribution generator.
- `fit_eval.py`: downloads the data, runs the 50-split protocol (optionally a component removal with `--ablation`)
  and the CPC18 transfer (`--cpc18`).
- `results.json`: aggregate numbers reported above.
- `check_scale_invariance.py`: scale (gauge) check of the 12-parameter formula (Section 11.4).
- `LICENSE`: MIT, for the code in this repository (not for the data sets, which are not included).

## 11. Second formula (12 parameters)

Status: addition of 29 November 2026. Not peer reviewed. This section adds a second formula next to the 8-parameter
formula of Sections 2-10; nothing above was changed. As above, no claim of novelty or of being best is made. Numbers
come from `results/choices13k_50splits_8p_vs_12p.jsonl`, `results_12p.json` and `reproduce_12p.py`.

### 11.1 Definition

Same notation as Section 2 (B has outcomes x_j with probabilities p_j; A pays H_A with probability p_A, else L_A;
N_B is the number of outcomes of the generator lottery in B, `LotNum_B`). For an option X with n_X distinct outcomes, the
signed power is `spow(a, b) = sign(a) |a|^b` (0 for a = 0). Decision weights, utility, scale and value:

```math
\pi^X_j = \operatorname{spow}\big(P(X \ge x_j), \delta_1\big) - \operatorname{spow}\big(P(X > x_j), \delta_2\big) + \frac{\varepsilon}{n_X},
\qquad u(x) = s(x)\,\operatorname{sign}(x)\,|x|^{\alpha},\quad s(x) = \sigma \text{ if } x \ge 0,\ \lambda \text{ otherwise}
```

```math
q = c_1 p_A + c_2, \qquad S = \sum_j \pi^B_j \big[\, b_j + q\,(a_j - b_j) \,\big], \quad a_j = |u(x_j) - u(H_A)|,\ b_j = |u(x_j) - u(L_A)|
```

```math
V_X = \frac{\sum_j \pi^X_j\, u(x_j)}{S^{\beta}} + \frac{\kappa}{n_X}, \qquad
E = w_{\text{win}} \sum_j p_j^{\delta_2}\big[\, s^L_j + q\,(s^H_j - s^L_j) \,\big],\quad s^H_j = \operatorname{sign}(x_j - H_A),\ s^L_j = \operatorname{sign}(x_j - L_A)
```

```math
P(\text{choose } B) = \sigma_{\text{logistic}}\!\left(\frac{V_B - V_A}{N_B^{\,\gamma}} + E\right)
```

A division by a denominator below 1e-9 gives 0; z is clipped to [-50, 50]. The decision weights are not normalised to
sum to 1. S and E are computed from B's distribution and the generator entries (H_A, p_A, L_A); for the 15 CPC18
menus where A is a lottery they use the generator parameters as written (no extension was designed for them), while V_A
uses A's full distribution. The formula contains no other fitted constants (the verifier counted 12 parameters).

| symbol | code name | role | search value | fit on 9,831 |
|---|---|---|---|---|
| delta_1 | d | exponent on P(X >= x_j) | 0.8140451 | 0.82879 |
| delta_2 | d2 | exponent on P(X > x_j) and on p_j in E | 0.8045896 | 0.81881 |
| alpha | ap | utility exponent | 0.6025299 | 0.60271 |
| lambda | lam | scale of losses | 6.6038902 | 6.13177 |
| sigma | su | scale of gains | 5.644662 | 5.40825 |
| epsilon | weq | equal-weight term, epsilon / n_X | 0.1856903 | 0.18484 |
| c_1 | c1 | slope of mixing weight q in p_A | 0.8455196 | 0.83539 |
| c_2 | c2 | intercept of mixing weight q | 0.107755 | 0.11893 |
| beta | bsc | exponent of the scale S | 0.8367681 | 0.83551 |
| gamma | gl | temperature exponent of N_B | 0.1164891 | 0.11092 |
| w_win | w_win | weight of the win term E | 0.4555746 | 0.46032 |
| kappa | kn | precision term, kappa / n_X | -0.1475962 | -0.15510 |

"Fit on 9,831" values are from the numpy re-run (`results_12p.json`, key `cpc18_numpy_rerun_reproduce_12p`); the
interpreter run gave the same values within about 0.3 %.

### 11.2 choices13k, 50 splits

Same 50 splits as `fit_eval.py` (seeds 0..49, public file order, 983 test problems). Fitting procedure for BOTH rows
below: one start at the model's search values, up to two rounds of L-BFGS-B (1,200 evaluations each); see the header of
`reproduce_12p.py`. This differs from Section 3 (no extra starts, no Nelder-Mead polish).

| model | parameters | mean test MSE | SE over splits | mean train MSE |
|---|---|---|---|---|
| 8-parameter formula (Section 2), this procedure | 8 | 0.009634 | 0.000059 | 0.009629 |
| second formula | 12 | 0.009127 | 0.000053 | 0.009107 |

Paired difference (8-parameter minus 12-parameter, per split): +0.000507, paired SE 0.000029 (t about 17); the
12-parameter formula has the lower test MSE on 50 of 50 splits (median difference 0.000511). The 8-parameter mean under
this procedure (0.009634) equals the public-order figure of Section 4. Train-test gap: 0.000020 (12 parameters) and
0.000006 (8 parameters). Range of split test MSE: 0.00834-0.01003 (12 parameters). Noise floor: 0.0068 (Section 4).

Component removal, 3 splits only (seeds 0-2; run with the search's expression interpreter, NOT reproduced by
`reproduce_12p.py`; no SE): full formula 0.009059; kappa set to 0: 0.009111 (+0.000052); epsilon and kappa both set to 0:
0.010682 (+0.001623). The equal-weight term epsilon / n_X carries most of the gain over a plain power-weighted RDU in
this family; the other components were not ablated.

Comparison with Section 5 (same protocol class, numbers there are copied, not re-verified here): 0.009127 is below the
gradient-boosted trees with combined features (0.00957) and above BEAST-GB (0.00843). Fitting procedures and splits
differ across sources, so only differences much larger than the SE are informative.

### 11.3 Transfer to CPC18 (frozen parameters)

Set-up as in Section 6 (fit on 9,831, freeze, menu-level MSE on the 180 risk menus; target: blocks 2-5, alternative
blocks 1-5). The 8-parameter row uses the extension of Section 2 for the 15 menus where A is a lottery; the 12-parameter
row uses the literal treatment described in 11.1.

| model | blocks 2-5, 180 menus | blocks 1-5, 180 menus | blocks 2-5, 165 menus (A not a lottery) | blocks 2-5, 15 menus (A a lottery) |
|---|---|---|---|---|
| second formula, fit on 9,831 | 0.01418 | 0.01233 | 0.01409 | 0.01515 |
| second formula, search values (no re-fit) | 0.01428 | 0.01241 | 0.01421 | 0.01496 |
| 8-parameter formula, fit on 9,831 | 0.01450 | 0.01277 | 0.01445 | 0.01503 |

Paired bootstrap over menus (new computation in `reproduce_12p.py`, seed 0, 4,000 resamples; blocks 2-5): mean
squared-error difference (8-parameter minus 12-parameter) +0.00032 on 180 menus, 95 % interval [-0.00102, 0.00164], the
12-parameter formula is closer on 85 of 180 menus; on the 165 menus: +0.00036, [-0.00098, 0.00168], 78 of 165. The
CPC18 advantage is therefore not distinguishable from zero at this sample size, and on the 15 menus where A is a lottery
the 12-parameter formula is not better (0.01515 versus 0.01503). Treating those 15 menus literally for the 8-parameter
formula as well gives 0.01490 for the 180 menus (interpreter run, `results_12p.json`), so the 180-menu comparison
depends on that choice; the 165-menu column does not. Rule gating (Seror, Table 5) is 0.0148 on the 180 menus.

### 11.4 Limits specific to this formula

- The formula was the best-scoring submission of the search (as of 28 November 2026) on a held-out set of 2,949
  problems that is a subset of the 9,831 used for the splits, and it was picked among several 12-parameter submissions
  of the same search. The 50-split number is therefore not free of selection (Section 7 applies). Another submission
  of the same search has 50-split test MSE 0.009232 (SE 0.000057), and on CPC18 (blocks 2-5, 180 menus) a third one has
  0.01416, marginally below 0.01418 here; this formula is not the unique best on every measure.
- Scale (gauge) check, added in v1.0.0 (`check_scale_invariance.py`). The two utility scales `su` and `lam` are not
  separately identified in a useful sense: scaling both by c multiplies the first part of V by c^(1 - beta) and
  changes nothing else, so the prediction depends on them only through rho = lam / su and kappa_u = su^(1 - beta)
  (verified numerically: the logit of the first term at (su, lam) equals kappa_u times its value at (1, rho) to 5e-14 on
  all 9,831 problems). Over the 50 stored re-fits, `su` has mean 5.41 and relative SD 6.3 %, `lam` mean 6.15 and
  6.2 %, but rho = 1.1357 (SD 0.0091, 0.8 %) and kappa_u = 1.3199 (SD 0.0075, 0.6 %). On the single fit on all 9,831
  problems the values are rho = 1.1338 and kappa_u = 1.3200. Reading: the loss-to-gain scale ratio (about 1.14, a
  mild loss aversion in this utility scale, not the Tversky-Kahneman lambda of about 2.25) and the combined scale are stable; the absolute
  size of `su` and `lam` taken alone should not be interpreted. This is an invariance of the parametrisation, not
  evidence that the formula generalises.
- Single-start fits: 2 of 50 splits used about 2,400 evaluations (two full rounds), the others stopped earlier; whether every
  fit reached its optimum was not checked (no multi-start), unlike the 8-parameter fits of Section 3.
- The 1/n_X terms depend on the number of distinct outcomes, which in choices13k is set by the problem generator; the
  readings "equal weight" and "precision" are labels, not tested mechanisms.
- Parameters were chosen on aggregate choice shares; no individual-level or out-of-lab test.
- CPC18 is one data set of 180 menus (see the bootstrap above).

### 11.5 How it was found and AI use

Found by the same fleet of LLM agents and verifier as in Section 8 (structure and starting values as submitted; the
verifier counted 12 parameters). It was then re-implemented independently in plain numpy by Claude (Anthropic): on all
9,831 problems the numpy code and the search's expression interpreter agree to 2e-15 in predicted probability, and
the 3 splits and the CPC18 fit re-run with this code reproduce the stored interpreter numbers (split test MSE to
about 2e-7, CPC18 menu MSE to 1e-6). This section, the test file and `reproduce_12p.py` were prepared with Claude Code;
the repository owner is responsible for the content.

### 11.6 Reproduce and test

```
python3 -m pip install numpy scipy           # the only dependencies
python3 -m unittest discover -s tests         # accuracy tests, no network
python3 reproduce_12p.py --from-log results/choices13k_50splits_8p_vs_12p.jsonl   # summarise stored per-split log (seconds)
python3 reproduce_12p.py --splits 3           # quick re-fit check (about 6 minutes)
python3 reproduce_12p.py                      # full: 50 splits x 2 models + CPC18 (about one hour, single thread)
```

Files added: `model12.py` (the formula), `reproduce_12p.py`, `tests/test_model12.py`, `results_12p.json`,
`results/choices13k_50splits_8p_vs_12p.jsonl` (per-split test and train MSE and fitted parameters; 8-parameter rows
named `p8`, second formula `p12`).

## 12. Robustness checks

Status: addition of 2 December 2026. Not peer reviewed. Nothing above was changed except one cell of the Section 5 table
(the protocol entry for Hong, Fan & Wang: Appendix B does not state a split; the 80/20 split is stated in the main text for
the main experiment; Appendix B reports 8,931 problems). Numbers come from `results_robustness.json`, computed from the
per-fit records in `results/robustness_all_fits.jsonl` (2,500 fits). The fits were run by this repository's workflow
`.github/workflows/robustness.yml` (GitHub Actions run 46760872191, started manually, 30 shards of about 83 fits each). The workflow now runs only unit
tests and a smoke fit on pull requests and the full matrix only on manual dispatch; to repeat the full run, execute `python3 robustness.py run --nshards 1 --procs N --out shards/all.jsonl`
locally or on another machine (about 23 core-hours) and then `python3 robustness.py aggregate --in-dir shards`. `results_robustness.json` was produced by running `python3 robustness.py aggregate` on the downloaded
shard files (the run's own aggregation job used an earlier version of `aggregate_robustness.py` without the convergence
counts in 12.1). SHA-256: `results_robustness.json` 91f0c06784daad9d083b4f2ae6f264162a0a47d75811e35aec8459af68567dd5; `results/robustness_all_fits.jsonl` 158d3f21d15d88e2ede981e985490d14480f27a2af41364e4c3a4c02d4220ca0.

Protocol: the same 50 splits as Sections 3 and 11.2; every fit uses the procedure of `reproduce_12p.py` (up to two rounds of
L-BFGS-B, 1,200 evaluations each, finite-difference gradients). "Paired difference" is the mean over the 50 splits of
[first model minus second model] in test MSE, with the split-to-split SE of that difference. The 50 random 90/10 splits are drawn from
the same 9,831 problems and are not independent, so this SE and the t value built on it are optimistic. Where t values are given
below, "NB t" uses the corrected resampled t-test of Nadeau and Bengio (2003): the variance of the mean difference is multiplied by
(1/k + n_test/n_train) / (1/k) with k = 50 and n_test/n_train = 983/8,848 (a factor 6.6 in variance, 2.6 in SE).

### 12.1 Multi-start fits (11 starts per model and split)

Start 0 is the search value of the model; starts 1-10 multiply every free parameter by exp(s z), z standard normal
(s = 0.3 for starts 1-5 and 0.6 for starts 6-10; signs are preserved). For each split the fit with the lowest training MSE
of the 11 is used for the test MSE.

| model | single start in Section 11.2 | start 0 re-run | best of 11 by training MSE | paired best of 11 minus Section 11.2 value |
|---|---|---|---|---|
| 12 parameters | 0.009127 (SE 0.000053) | 0.009127 (SE 0.000053) | 0.009127 (SE 0.000053) | +0.00000013 (SE 0.00000010) |
| 8 parameters | 0.009634 (SE 0.000059) | 0.009634 (SE 0.000059) | 0.009634 (SE 0.000059) | -0.0000000004 (SE 0.0000000005) |

More digits for the 12-parameter formula: Section 11.2 0.0091270, start 0 re-run 0.0091268, best of 11 0.0091271. The mean
test MSE of 0.009127 therefore does not change with multiple starts. The paired difference 8 parameters minus 12
parameters with best-of-11 fits is +0.000507 (SE 0.000029), the 12-parameter formula is lower on 50 of 50 splits; t = 17.3 with the split SE, 6.8 with the Nadeau-Bengio correction.

Whether the starts reach the best training loss (tolerance on the training MSE; 11 starts x 50 splits = 550 fits per model):

| model | starts within 1e-9 of the split's best | within 1e-7 | within 1e-5 | splits in which all 11 starts agree (1e-9) |
|---|---|---|---|---|
| 12 parameters | 31 % (169 of 550) | 51 % | 59 % | 0 of 50 |
| 8 parameters | 99 % (546 of 550) | 99 % | 99 % | 46 of 50 |

For the 12-parameter formula the search-value start (start 0) is within 1e-9 of the best training MSE in 21 of 50 splits; its
training MSE exceeds the best of the 11 by a median 4e-9 and at most 1.4e-7. The 381 starts that did not reach the best
have a median excess training MSE of 0.0030 (90th percentile 0.019); 38 % of them stopped at the evaluation cap
(at least 2,300 evaluations), so local minima cannot be told apart from slow convergence in this run. A single random start
of the 12-parameter formula, taken alone, gives a mean test MSE of 0.0141 over the 500 random-start fits (maximum 0.044); the
8-parameter formula gives 0.00974 (maximum 0.028; 4 of 500 fits stopped at a clearly worse point).

Parameter spread (12 parameters). Among the starts that reach the best training MSE of a split (within 1e-8), the parameters
agree closely: the median over splits of (max - min) / |mean| is below 0.5 % for every parameter (largest: gain and loss scales
0.49 % and 0.48 %; kappa 0.16 %, c_2 0.13 %). Across splits the parameters vary more: relative SD 6.5 % (sigma), 6.3 % (lambda),
3.8 % (c_2), 3.4 % (kappa), 2.6 % (gamma), at most 1.4 % for the others. Across all 11 starts, including those that stopped
elsewhere, the median relative range is 36 % (beta) to 231 % (c_2) per split. Per-parameter numbers are in
`results_robustness.json` (`T1_multistart`, `parameter_spread`). For the 8-parameter formula the relative range among all starts
of a split is below 0.01 % for every parameter.

### 12.2 Other formulas from the same search (fewer than 12 parameters)

Six leaderboard formulas were implemented in numpy (`candidates.py`; the submitted JSON expressions are in `candidates/`).
Each numpy version reproduces the training MSE reported with its submission (70 % subset of the 9,831 problems, seed
20261128) to within 3e-7 (`results/check_candidates.json`) and the predictions of the search's interpreter to 2e-16 on 8
problems (`tests/test_candidates.py`). The parameter counts are those of the search's verifier; the two smallest
formulas also contain a free constant (0.5) that the verifier does not count. Each candidate was fitted from its submitted
values (one start) on the same 50 splits; the reference is the 12-parameter formula with start 0 (paired difference is the same
to within 4e-7 against the best-of-11 fits).

| formula | parameters | mean test MSE | SE | paired difference to 12 parameters | paired SE | splits lower than 12 parameters | t (split SE) | NB t |
|---|---|---|---|---|---|---|---|---|
| 12-parameter formula (Section 11) | 12 | 0.009127 | 0.000053 | - | - | - | - | - |
| leaderboard rank 1 (`c1`) | 10 | 0.009101 | 0.000050 | -0.000025 | 0.000009 | 29 of 50 | -2.8 | -1.1 |
| leaderboard rank 9 (`c2`), other lineage | 11 | 0.009216 | 0.000054 | +0.000089 | 0.000012 | 5 of 50 | 7.5 | 2.9 |
| leaderboard rank 14 (`c3`), win term on the side of option A | 10 | 0.009301 | 0.000059 | +0.000174 | 0.000011 | 1 of 50 | 15.6 | 6.1 |

With the Nadeau-Bengio correction the paired t value of the 8-parameter formula against the 12-parameter formula (Section 12.1) is 17.3 -> 6.8
(corrected SE 0.000075). For `c1` it is -2.8 -> -1.1 (corrected SE 0.000023): the 10-parameter leaderboard formula and the 12-parameter formula are
not distinguishable in this data, and "29 of 50 splits" is close to a coin flip. For `c2` it is 7.5 -> 2.9 and for `c3` 15.6 -> 6.1.

Selection gap. The search scored each submission without re-fitting on a hidden set of 2,949 problems (30 % of the 9,831; the
split is reproducible from the public file, `robustness.py check`). Recomputed there at the submitted parameters: `c1` 0.009061,
`c2` 0.009170, `c3` 0.009234, 12 parameters 0.009090, 8 parameters 0.009566. The 50-split mean minus this hidden MSE is
+0.000040 (`c1`), +0.000046 (`c2`), +0.000067 (`c3`), +0.000037 (12 parameters), +0.000068 (8 parameters); that is 0.4 to 0.7 percent
of the MSE and 0.7 to 1.3 times the SE of a 50-split mean. This gap compares fixed submitted parameters on one subset with re-fitted
parameters on random splits; it is not a clean measure of selection inflation, because all 50 test sets are drawn from the same
9,831 problems on which the structures were searched and chosen (Section 7). A measurement on data the search never saw is
available only for CPC18 (Section 6 and 11.3); it was not repeated for the candidates here.

### 12.3 Removing one component of the 12-parameter formula

Each variant fixes one parameter at a value (or ties two parameters) and re-fits the remaining ones from two starts (the search
values and one random start, s = 0.3; the better of the two by training MSE is used). Paired difference = variant minus the full
formula's best-of-11 fit (the difference is within 1e-6 of the one against start 0).

| removed | variant | free parameters | mean test MSE | SE | paired difference | paired SE | splits where variant is lower | evaluation limit reached (of 50) |
|---|---|---|---|---|---|---|---|---|
| none | full formula | 12 | 0.009127 | 0.000053 | - | - | - | - |
| scale normalisation | beta = 0 | 11 | 0.018823 | 0.000375 | +0.009696 | 0.000369 | 0 | 47 |
| utility curvature | alpha = 1 | 11 | 0.013870 | 0.000088 | +0.004743 | 0.000061 | 0 | 19 |
| equal-weight term | epsilon = 0 | 11 | 0.010864 | 0.000061 | +0.001737 | 0.000040 | 0 | 50 |
| neither 1/n_X term | epsilon = kappa = 0 | 10 | 0.010850 | 0.000062 | +0.001723 | 0.000041 | 0 | 50 |
| no dependence on n_X or LotNum_B | epsilon = kappa = gamma = 0 | 9 | 0.010954 | 0.000064 | +0.001827 | 0.000042 | 0 | 47 |
| win term | w_win = 0 | 11 | 0.010207 | 0.000062 | +0.001080 | 0.000028 | 0 | 21 |
| mixing weight q depends on p_A | c_1 = 0 | 11 | 0.010014 | 0.000069 | +0.000887 | 0.000028 | 0 | 14 |
| temperature N_B^gamma | gamma = 0 | 11 | 0.009243 | 0.000056 | +0.000115 | 0.000008 | 0 | 15 |
| precision term | kappa = 0 | 11 | 0.009192 | 0.000054 | +0.000065 | 0.000007 | 6 | 4 |
| loss/gain scale asymmetry | lambda = sigma | 11 | 0.009152 | 0.000054 | +0.000025 | 0.000006 | 13 | 0 |
| different exponents on P(X >= x), P(X > x) | delta_2 = delta_1 | 11 | 0.009160 | 0.000054 | +0.000033 | 0.000006 | 12 | 0 |

**All differences in this table are upper bounds.** Many of these fits stopped at the evaluation limit (2 rounds x 1,200 evaluations; column "evaluation limit reached" counts the selected fits with at least 2,300 evaluations, derived from the `nfev` field of `results/robustness_all_fits.jsonl`), so they are not converged optima, and a fully converged fit could shrink a difference. Differences between rows must not be ranked or compared: the variants are nested (the 11-parameter variant with epsilon = 0 has a training MSE worse than the 10-parameter variant with epsilon = kappa = 0 in 35 of 50 splits, which cannot happen at the optima), and unequal fractions of fits hit the limit. The statement that epsilon / n_X carries most of the gain below is therefore supported by the size of the difference (about 0.0017 against a training-MSE shortfall of fits that is much smaller), not proven.

Caveats. The variants were fitted with two starts only; for beta = 0 the second start gave the lower training MSE in 24 of 50 splits
and the split-to-split SE is large (47 of 50 selected fits hit the evaluation limit); the rows with epsilon = 0, epsilon = kappa = 0, epsilon = kappa = gamma = 0 and beta = 0 are the ones where more than half of all fits hit the limit. Removing a parameter by fixing it also changes the scale on which the other parameters act
(for example sigma and lambda against beta), so a difference measures the loss with all other parameters re-fitted, not the
component's isolated "contribution".

Reading for the LotNum / LotShape question. The 12-parameter formula has no lottery-shape term; its dependence on the outcome
count enters through epsilon / n_X, kappa / n_X (n_X: distinct outcomes) and N_B^gamma (LotNum_B). Removing all three costs +0.001827
(SE 0.000042); almost all of this is epsilon / n_X (+0.001737). The loss is of the same size on the test problems where B is not a
multi-outcome lottery (LotNum_B = 1, n_X is 1 or 2: +0.001785) as where it is (+0.001876), and the variants without epsilon behave alike
in both groups. So the term is not only a correction for multi-outcome lotteries; with n_X equal to 1 or 2 it also separates a sure
outcome from a two-outcome gamble. That the generator ties n_X to its own settings in multi-outcome problems, and that this
could be a data-set artefact rather than a behavioural regularity, was not tested here (it would need a data set built with a different
generator, for example CPC18 with n_X varied independently, which this note does not have). The 8-parameter formula's lottery-shape
bias (Section 4, row (d): +0.000281, SE 0.000013) was not re-run here.

### 12.4 Parameters and test MSE

Mean test MSE over the 50 splits (SE over splits). The 8- and 12-parameter rows use the best of 11 starts, the others one start at
the submitted values. Figure: `results/complexity_accuracy.png`.

| formula | parameters | mean test MSE | SE |
|---|---|---|---|
| leaderboard (`c5`) | 2 (+ constant 0.5) | 0.010248 | 0.000067 |
| leaderboard (`c4`) | 3 (+ constant 0.5) | 0.009834 | 0.000062 |
| leaderboard (`c6`) | 5 | 0.010209 | 0.000067 |
| 8-parameter formula (Section 2) | 8 | 0.009634 | 0.000059 |
| leaderboard rank 1 (`c1`) | 10 | 0.009101 | 0.000050 |
| leaderboard (`c3`) | 10 | 0.009301 | 0.000059 |
| leaderboard (`c2`) | 11 | 0.009216 | 0.000054 |
| 12-parameter formula (Section 11) | 12 | 0.009127 | 0.000053 |
| baselines of Section 4, not re-run: CPT / 4-parameter BEAST-inspired mixture | 6 / 4 | 0.020937 / 0.020964 | 0.000122 / 0.000121 |

The relation is not monotone: the 3-parameter formula `c4` (0.009834) is lower than the 5-parameter `c6` (0.010209), and the formulas
with 10 to 12 parameters lie within 0.0002 of each other. The noise floor of Section 4 is 0.0068.

### 12.5 Limits of these checks

- Structures were searched and selected on the same 9,831 problems from which the splits are drawn (Section 7); none of 12.1-12.4
  is an evaluation on unseen data.
- Fits that did not reach the best training MSE (12.1) may be local minima or stopped by the evaluation cap; this was not separated.
- Candidates were fitted from one start (their submitted values), the component-removal variants from two.
- The six leaderboard formulas are a small selection of different lineages (ranks 1, 9, 14, 22, 26 and 27 of the leaderboard of 2 December 2026, ranked by hidden MSE rounded to four digits), not the whole table; `c2` and `c3` are not the best formulas of their lineages.

Files added: `robustness.py` (work list, shards, check of the hidden-set recomputation), `aggregate_robustness.py`, `candidates.py`,
`candidates/*.json`, `tests/test_candidates.py`, `tests/candidate_reference.json`, `results_robustness.json`,
`results/robustness_all_fits.jsonl`, `results/check_candidates.json`, `results/complexity_accuracy.png`,
`.github/workflows/robustness.yml`. This section and its code were prepared with Claude Code; the repository owner is responsible for the content.

## 13. Reproduction record and statement on authorship and AI use (v1.0.0)

Reproduction for this release (12 December 2026): clean clone, choices13k downloaded from
`github.com/jcpeterson/choices13k` (`c13k_selections.csv`, 9,831 problems after the filter), the protocol of `fit_eval.py`
(50 splits, seeds 0-49, three starts per split) run on all 50 splits: mean test MSE 0.009634, SE 0.000059. This agrees with
the 0.009634 (SE 0.000059) stated in Section 4 for the file-order splits and is within 0.000006 of the 0.009640 headline
number measured on the earlier internal ordering. The CPC18 transfer, the 12-parameter 50-split numbers and the
robustness tables were not re-run for this release; they are as stored.

The author initiated and directed this project: he set its goals and priorities, built and supervised the workflow of AI
systems used here, decided which results to release, and is responsible for the content. Within that workflow the AI
systems contributed substantially to the search for formulas and arguments, to writing and running the programs, and to
drafting the text.

## 14. Out-of-domain transfer of December 2026 search families to CPC18 calibration and held-out competition test sets

Status: addition of 22 December 2026. Not peer reviewed. Nothing above was changed except a one-sentence cross-reference
at the end of Section 6 and one entry in References. Numbers in this section come from a standalone pure-stdlib
expression-tree evaluator (archived script SHA-256 `f97765575c6093846ce61a4a251594475d95d26290938b81263d969009a5e939`;
10-model evaluation output JSON SHA-256 `483bfa4e82d44bfea423bf70bd2752996f481707874510498ca441a99c7606a1`; 3-seed
stress-test JSON SHA-256 `4747a8a7b4f83b481cb8aa8c2eda65cd1886cc4f54aa2494344257002afe172b`; earlier digests in
`docs/REDACTIONS.md`), cross-checked item by
item against an independent NumPy expression evaluator (maximum per-problem probability difference below 2.1e-15).
Four auxiliary ablation and negative-control checks reported alongside the 10-model table in Sections 14.2 and 14.3
(inside-utility aspiration shift, unconstrained 78-node backbone, frozen `e_s = 0`, and frozen `b_0 = 0`) were
evaluated under the identical frozen protocol.

### 14.1 Question and evaluation protocol

Subsequent search rounds in December 2026 (capped at 80 expression-tree nodes and 12 parameters, fitted only on the
6,882-problem training subset of choices13k, seed 20261128, with no re-fitting on all 9,831 problems) produced four new
mechanisms on top of a common 78-node cumulative-prospect-theory / rank-dependent-utility backbone with power mixing
weight `q = c_1 p_A^(c_2)` and probability-weighted regret exponent `p_j^(delta_3)`:

1. **Correlated low-outcome regret threshold (`La-Corr`, 18 December 2026):** replaces `L_A` inside the low-branch win
   comparison `sign(x_j - L_A)` by `L_A - Corr`, where `Corr` in `{-1, 0, +1}` is the generator's payoff-correlation
   flag (`cpt_rdu_qp_corr_lac_80d_10p`, 10 parameters, 80 nodes).
2. **Continuous signed-power win magnitude (`powek`, 22 December 2026):** replaces the binary step comparisons
   `sign(x_j - H_A)` and `sign(x_j - L_A)` inside the win term `E` by continuous signed powers
   `spow(x_j - H_A, e_s)` and `spow(x_j - L_A, e_s)` (`alplab_cpt_powek_c1_d3_80d_12p`, 12 parameters, 80 nodes,
   `e_s = 0.05219`; and a 10-parameter tied variant `alplab_cpt_powek_c1_tiec2_80d_10p` with `c_2 = alpha`,
   `w_win = 0.5`, `e_s = 0.00577`).

```math
E_{\text{powek}} = w_{\text{win}} \sum_j p_j^{\delta_3} \Big[\, \operatorname{spow}(x_j - L_A,\, e_s) + c_1 p_A^{c_2}\big(\operatorname{spow}(x_j - H_A,\, e_s) - \operatorname{spow}(x_j - L_A,\, e_s)\big) \,\Big]
```

3. **Global option-B intercept (`b_0`, 22 December 2026):** adds a constant logit bias `b_0 = -0.01560` while keeping
   step `sign` comparisons (`alplab_cpt_c1_d3_b0_79d_12p`, 12 parameters, 79 nodes).
4. **Inside-utility aspiration shift (`u(v - c_0)`, 22 December 2026):** shifts every outcome by `c_0` around `0.23-0.25`
   before applying power utility (`cpt_asp_c1_d3_80d_12p` and `cpt_asp_c1_tie_80d_10p`).

Because all structures and parameters were chosen on choices13k, in-domain 5-fold cross-validation cannot separate a
transferable behavioural regularity from an artefact of the choices13k problem generator. Each frozen JSON model was
therefore evaluated without re-fitting on two public external CPC18 pure-risk (`Amb = 0`) data sets from Zenodo records
845873 and 2571510 (combined 228-menu table SHA-256 `5ce86a63fbbc7d718fb32aec2c5977bc6851bd1da77879c181a8786a77f3d862`):

- **CPC18 calibration set (`Zenodo 845873`):** 180 distinct pure-risk menus (165 simple option A, 15 compound-lottery
  option A; 169 with `Corr = 0`, 11 with `Corr != 0`; mean feedback B-rate `0.5051`; median payoff spread `48`).
- **CPC18 held-out competition test set (`Zenodo 2571510`, `GameID 211..270`):** 48 pure-risk competition test games
  never used in calibration or model design (35 simple option A, 13 compound-lottery option A; 45 with `Corr = 0`,
  3 with `Corr != 0`; mean feedback B-rate `0.3766`; upper-median payoff spread `65`, midpoint median `60.5`).

All expression-tree models evaluate option A's full generated distribution in `V_A` and literal generator scalars
`(H_A, p_A, L_A)` inside `S` and `E`, as in Section 11.1 (for the 8-parameter baseline fitted on the 6,882 subset,
literal treatment on the 15 compound-A menus gives `0.014914` on the 180 calibration menus, matching the `0.01490`
literal-treatment check noted in Section 11.3). Alongside frozen zero-shot MSE on feedback blocks 2-5, we report a
2-parameter affine-logit 5-fold cross-validation (`sigmoid(a_0 + a_1 * logit(p))`, seed `20261218`), which absorbs any
constant base-rate or overall temperature shift across experiments while holding the model's ranking of menus fixed, and
paired menu-level bootstrap 95 % confidence intervals (2,000 resamples, seed `20261218`) against the 18 December
out-of-domain reference `La-Corr`.

### 14.2 Results across 10 canonical frozen models (plus inside-utility aspiration negative control)

In the table below, "train 6,882" is the MSE on the 6,882-problem choices13k search subset (every model agrees with its
stored submission MSE to `< 1e-6`, and the last seven to `<= 4.3e-9`). "Paired diff vs La-Corr (Test 48)" is
`MSE(La-Corr) - MSE(model)` on the 48 held-out competition games, so positive values mean lower error than `La-Corr`.

| model (`nodes / params`) | train 6,882 MSE | CPC18 Calib 180, Blk 2-5 zero-shot | Calib `Corr != 0` (11 menus) | Calib 180 `2p-5CV` | CPC18 Held-out Test 48, Blk 2-5 zero-shot | Test 48 `2p-5CV` | paired diff vs `La-Corr` on Test 48 [95 % bootstrap CI] |
|---|---|---|---|---|---|---|---|
| `cpt_prelec2_rms_powwin` (`10p` baseline) | 0.009875 | 0.015229 | 0.026053 | 0.013625 | 0.017633 | 0.016390 | -0.001690 [-0.005684, +0.001890] |
| `rdu_prelec_olcek_kazanma_v1` (`79d, 8p`, search fit, literal A) | 0.009662 | 0.014914 | 0.024305 | 0.012658 | 0.018500 | 0.014493 | -0.002557 [-0.006158, +0.001736] |
| `kompakt_asimetri_korelasyon_70d_10p` (`70d, 10p`, 15 Dec) | 0.009399 | 0.014298 | 0.024429 | 0.012223 | 0.017429 | 0.015109 | -0.001486 [-0.003174, -0.000073] |
| `blok_ucegrilik_cpt_rdus_80d_11p` (`80d, 11p`, `Block^tb`, 15 Dec) | 0.009200 | 0.014013 | 0.024743 | 0.011691 | 0.016227 | 0.013537 | -0.000284 [-0.001228, +0.000648] |
| `aspirasyon_hayalkirikligi_cpt_80d_10p` (`80d, 10p`, 15 Dec) | 0.009112 | 0.013991 | 0.024376 | 0.012123 | 0.016600 | 0.013363 | -0.000657 [-0.001911, +0.000590] |
| `cpt_rdu_aspiration_c0_80d_12p` (`80d, 12p`, 17 Dec) | 0.009017 | 0.013887 | 0.025439 | 0.012031 | 0.016362 | 0.013669 | -0.000419 [-0.001495, +0.000255] |
| `cpt_rdu_qp_corr_lac_80d_10p` (`80d, 10p`, **`La-Corr` ref**, 18 Dec) | 0.009045 | 0.013606 | **0.024083** | **0.011669** | 0.015943 | 0.013438 | reference (0) |
| `alplab_cpt_powek_c1_d3_80d_12p` (`80d, 12p`, `e_s = 0.05219`, 22 Dec) | 0.009039 | 0.013669 | 0.025018 | 0.011753 | **0.015649** | **0.013086** | +0.000294 [+0.000016, +0.000602] |
| `alplab_cpt_powek_c1_tiec2_80d_10p` (`80d, 10p`, `c_2 = alpha`, `e_s = 0.00577`, 22 Dec) | 0.009055 | **0.013586** | 0.024954 | 0.011730 | 0.015706 | 0.013294 | +0.000237 [-0.000003, +0.000595] |
| `alplab_cpt_c1_d3_b0_79d_12p` (`79d, 12p`, `b_0 = -0.01560`, 22 Dec) | 0.009042 | 0.013751 | 0.025190 | 0.011886 | 0.015926 | 0.013441 | +0.000017 [-0.000155, +0.000209] |
| *negative control:* `cpt_asp_c1_d3_80d_12p` (`80d, 12p`, `u(v - c_0)`, 22 Dec) | *0.009017* | *0.013882* | *0.025431* | *0.012023* | *0.016376* | *0.013687* | *-0.000433 (degrades OOD)* |

### 14.3 Interpretation and boundary notes (what transfers and what does not)

1. **Continuous win magnitude `(x_B - H_A)^(e_s)` (`alplab_cpt_powek_c1_d3_80d_12p`) — overall difference against `La-Corr` is statistically inconclusive; gain is concentrated in wide-spread uncorrelated games.**
   On the 48 held-out competition test games (`Zenodo 2571510`), `powek_c1_d3` has lower mean zero-shot MSE than
   `La-Corr` (`0.015649` vs `0.015943`, mean per-game squared-error difference `powek_c1_d3 - La-Corr = -0.000294`, i.e.
   reduction `+0.000294`; `2p-5CV` `0.013086` vs `0.013438`), and paired percentile bootstrap 95 % intervals for the mean
   reduction exclude zero across three independent seeds (`2,000` resamples: seed `20261218` `[+0.000016, +0.000602]`,
   seed `20261219` `[+0.000028, +0.000618]`, seed `20261220` `[+0.000026, +0.000591]`; `10,000` resamples: lower bounds
   `+0.000020` to `+0.000022`, empirical `P(boot mean <= 0) = 0.016-0.018`; `0.014-0.017` at `2,000` resamples).
   However, per-game and non-parametric checks show that **overall superiority over `La-Corr` is statistically
   inconclusive**: `powek_c1_d3` is closer on only **25 of 48 games** (`La-Corr` on 23, 0 ties; exact two-sided binomial
   sign test `p = 0.885`, one-sided `p = 0.443`; median per-game difference `-0.000028`; two-sided Wilcoxon signed-rank
   test `p = 0.107`, `z = 1.61`). The positive mean difference is right-skewed and driven by the three widest-spread
   games (`GameID 253`, `269`, `251`, spreads `251`, `183`, `173`, contributing `64.8 %` (`64.75 %`) of the total squared-error
   reduction; dropping `GameID 253` lowers the mean gap from `+0.000294` to `+0.000203`, and dropping all three lowers it
   to `+0.000110`).
   Sub-slice checks on Test 48 isolate where the term acts: on the 3 correlated games (`Corr != 0`), `La-Corr` wins all
   3 of 3 (`0.001859` vs `0.001995`, reduction `-0.000136`); removing those 3 games (`n = 45`, `Corr = 0`) raises the
   mean reduction to `+0.000322` (`0.016559` vs `0.016882`, 3-seed CIs `[+0.000020, +0.000665]`), though the game split
   remains `25` of `45` (two-sided sign test `p = 0.552`). Within wide-spread games (`spread > 65`, `n = 23`), the mean
   reduction is `+0.000685` (`0.016371` vs `0.017055`, `16` of `23` games closer, two-sided sign test `p = 0.093`,
   3-seed CIs `[+0.000285, +0.001193]`), and on uncorrelated wide-spread games (`Corr = 0` and `spread > 65`, `n = 21`)
   it reaches `+0.000764` (`0.017650` vs `0.018415`, `16` of `21` closer, two-sided sign test `p = 0.027`). Conversely,
   on narrow-spread games (`spread <= 65`, `n = 25`), the direction reverses slightly in favour of `La-Corr` (`-0.000066`,
   `0.014985` vs `0.014920`, `powek_c1_d3` closer on `9` of `25`, sign test `p = 0.230`).
   On the 180 calibration menus (`Zenodo 845873`), `powek_c1_d3` trails `La-Corr` (`0.013669` vs `0.013606`, exact gap
   `+0.00006335`, 3-seed bootstrap CIs `[-0.000395, +0.000201]`; `2p-5CV` `0.011753` vs `0.011669`). By weighted
   arithmetic, `90.16 %` (`+0.00005712` of `+0.00006335`) of that calibration gap sits in the 11 correlated menus
   (`Corr != 0`: `0.025018` vs `0.024083`) and `9.84 %` (`+0.00000623`) in the 169 uncorrelated menus (`0.012930` vs
   `0.012924`, `84` of `169` wins), because under the 80-node cap spending 2 nodes on `pow(..., e_s)` precludes
   `sub(L_A, Corr)`. Even on those 11 correlated calibration menus, however, the difference is noisy rather than uniform:
   `La-Corr` is closer on 6 of 11 menus (`powek_c1_d3` on 5 of 11), the net sum comes mainly from two opposing outliers
   (`GameID 30` at `Corr = +1`: `+0.021481` for `La-Corr`, vs `GameID 28` at `Corr = -1`: `-0.012273` for `powek_c1_d3`),
   and the 11-menu bootstrap 95 % interval (`[-0.005883, +0.003152]`) spans zero widely. Taken together across both CPC18
   sets, `powek_c1_d3` does not establish overall out-of-domain dominance over `La-Corr`; it provides a narrower,
   tail-driven error reduction on wide-payoff uncorrelated games while losing the state-correlation cue under the
   80-node budget.
2. **Tied 10-parameter `powek` (`alplab_cpt_powek_c1_tiec2_80d_10p`) — statistical tie with `La-Corr`.**
   Tying `c_2 = alpha` and `w_win = 0.5` yields the lowest point zero-shot MSE on the 180 calibration menus (`0.013586`
   vs `0.013606`, closer on 101 of 180 menus, 95 % interval `[-0.000280, +0.000267]`) and ranks second on the 48 held-out
   test games (`0.015706`, 95 % interval `[-0.000003, +0.000595]`; `2p-5CV` `0.013294`). Both confidence intervals
   against `La-Corr` span zero, so the `-0.000020` calibration edge is within sampling noise. Moreover, setting
   `e_s = 0` with all other parameters frozen gives `0.013659` (calibration) and `0.015828` (held-out test) against
   `0.013645` and `0.015945` for the unconstrained 78-node backbone (`cpt_rdu_qp_c2free_78d_10p`), indicating
   that roughly half of `tiec2`'s gain comes from parameter regularisation (`c_2 = alpha`, `w_win = 0.5`) and half from
   the small positive exponent `e_s = 0.00577`.
3. **Option-B intercept `b_0` (`alplab_cpt_c1_d3_b0_79d_12p`) — non-transferring base-rate offset.**
   Adding `b_0 = -0.01560` worsens CPC18 calibration error (`0.013751` vs `0.013606`) and matches `La-Corr` on the
   held-out test (`0.015926` vs `0.015943`, interval `[-0.000155, +0.000209]`) only because the mean human B-choice share
   happens to drop from `0.5051` in calibration to `0.3766` in the held-out set. Under 2-parameter affine-logit
   recalibration (`2p-5CV`), `b_0 = -0.01560` and the `b_0 = 0` ablation produce identical MSEs to six decimal places
   (`0.011886` on calibration, `0.013441` on held-out test), confirming that `b_0` is a data-set base-rate intercept
   rather than a structural choice mechanism.
4. **Inside-utility aspiration shift `u(v - c_0)` — explicit choices13k overfitting boundary.**
   Models fitted on 22 December that subtract `c_0 ~ 0.23-0.25` inside power utility reach the lowest in-domain
   choices13k errors (`0.009017` training MSE, `0.009041` 5-fold CV), where zero payoffs are common and heavily weighted,
   but degrade out-of-domain transfer on both CPC18 sets (`0.013882` / `0.016376` zero-shot; `0.012023` / `0.013687`
   `2p-5CV`), underperforming the unshifted 78-node backbone (`0.013645` / `0.015945`). Lower in-domain CV error below
   `0.00905` on choices13k therefore does not imply better out-of-domain generalisation.

## References

- Peterson, J. C., Bourgin, D. D., Agrawal, M., Reichman, D., & Griffiths, T. L. (2021). Using large-scale
  experiments and machine learning to discover theories of human decision-making. Science 372, 1209-1214.
  doi:10.1126/science.abe2629
- Bourgin, D. D., et al. (2019). Cognitive model priors for predicting human decisions. ICML.
- Erev, I., Ert, E., Plonsky, O., Cohen, D., & Cohen, O. (2017). From anomalies to forecasts: Toward a descriptive
  model of decision under risk, under ambiguity, and from experience. Psychological Review 124(4), 369-409.
  doi:10.1037/rev0000062
- Plonsky, O., Erev, I., & Ert, E. (2017). Calibration data for Choice Prediction Competition 2018 (CPC18). Zenodo,
  record 845873.
- Plonsky, O., Erev, I., & Ert, E. (2019). Raw data for Choice Prediction Competition 2018 (CPC18) competition test set.
  Zenodo, record 2571510. https://doi.org/10.5281/zenodo.2571510
- Plonsky, O., et al. Predicting human decisions with behavioral theories and machine learning. arXiv:1904.06866 (v3).
- Seror, A. (2026). A Random Rule Model. arXiv:2603.04105 (v3).
- Shoshan, V., Hazan, T., & Plonsky, O. (2024). Decision. doi:10.1037/dec0000247
- Hong, Fan & Wang (2026). Decision-Making under Combinatorial Risk. arXiv:2606.10092.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. Machine Learning 52, 239-281. doi:10.1023/A:1024068626366
- Prelec, D. (1998). The probability weighting function. Econometrica 66(3), 497-527.

### 14.4 Reproducing Section 14 from this repository

The pure-Python evaluator (`cpc18_transfer/evaluate_cpc18_transfer.py`), the 10 frozen JSON expression-tree models (`cpc18_transfer/frozen_10_models.json`), the pure-risk CPC18 menus compiled from Zenodo 845873 and 2571510 (`cpc18_transfer/cpc18_menus_20261218.csv`), and the archived result/stress-test tables (`results/cpc18_transfer_20261222_results.json`, `results/cpc18_transfer_20261222_stresstest.json`) are included directly in this repository:

```bash
python3 -O cpc18_transfer/evaluate_cpc18_transfer.py
```
## 15. Ultra-compact Pareto frontier, zero-parameter rational rule, and label-swap symmetry audit

Status: addendum draft of 25 December 2026. Not peer reviewed. Nothing in Sections 1-14 was altered. All models in this
section were searched and fitted solely on the 6,882-problem training subset of choices13k (seed `20261128`, no access
to the 30 % held-out choices13k split) and evaluated zero-shot on the two external CPC18 pure-risk (`Amb = 0`) data sets
using the exact Section 14 protocol (`bRate_blocks2to5_fb` primary zero-shot column and 2-parameter affine-logit 5-fold
CV with seed `20261218`; distribution check confirms `0 / 48` lottery-pair overlap between the 6,882 training problems
and CPC18 Held-out Test 48, and `2 / 180` ordered / `4 / 180` unordered overlap with CPC18 Calib 180).

### 15.1 Motivation: parsimony frontier below 40 nodes and A/B label-swap invariance

Sections 11-14 focused on 70-80 node, 8-12 parameter formulas reaching `0.0090-0.0097` training MSE. Two structural
questions remained open at the compact end of the frontier (below `0.0106` training MSE, under 40 expression-tree nodes
and 6 parameters):

1. **Minimal complexity and parameter count:** How many expression-tree nodes and fitted parameters are actually needed
   to stay below `0.0106` MSE on the 6,882-problem training set without losing zero-shot out-of-domain accuracy on CPC18?
2. **Exact option-label symmetry (`P(B | A, B) + P(B | B, A) = 1`):** Many high-accuracy expression trees normalize
   payoffs by an asymmetric denominator built from option A's generator scalars `(H_A, p_A, L_A)` against option B's
   outcomes `x_B`. When options A and B are swapped on the 6,882 training problems, those asymmetric denominators produce
   large label-order violations (`max |P(B | A, B) + P(B | B, A) - 1|` between `0.445` and `0.496`).

### 15.2 Compact formulas (33-40 nodes, 0-3 parameters)

Every model below shares a single three-piece value function with fixed logistic temperature `tau = 1/2`:
(i) BEAST-like sampling weight `p + c / n`, (ii) power utility `spow(x / S, a)` scaled by a cross-option `L1` spread `S`,
and (iii) a rival-ceiling sign bonus `c * sign(x - max(x_rival))` (discontinuous at exact rival-ceiling payoff ties
`x_i = max(x_rival)`, which occur in `317 / 6,882` training problems and `17 / 228` CPC18 menus).

```math
V(X \mid Y) = \sum_{i=1}^{n_X} \left(p_i + \frac{c}{n_X}\right)\left[\operatorname{spow}\!\left(\frac{x_i}{S(A,B)},\, a\right) + c \cdot \operatorname{sign}\!\left(x_i - \max_j y_j\right)\right], \qquad P(B) = \sigma\!\left(\frac{V_B - V_A}{1/2}\right)
```

Three scale choices `S(A, B)` span the frontier:

1. **Mode-anchored scale (`modeA_cdl_33d_2p`, 33 nodes, 2 parameters: `c = 0.091300`, `a = 0.682726`):**
   `S = E_B[|x_B - mode(A)|] + c * (H_A - L_A)`, where `mode(A) = argmax_p(x_A)` (breaking maximum-probability ties
   toward the smallest payoff `x` in ascending canonical order; because `1,163 / 6,882` training problems and `31 / 228`
   CPC18 menus—including `4 / 48` Test 48 games—contain tied maximum probabilities in `A` or `B` (`291 / 6,882`,
   `11 / 228`, and `2 / 48` in option `A` alone), `mode` is discontinuous under infinitesimal probability tilts). Freeing the spread weight `d` (`modeA_ddl_33d_3p`, 33 nodes, 3 parameters) lowers
   training MSE from `0.010572` to `0.010519` (`-0.000053`).
2. **Zero-fitted-parameter rational discretization (`modeA_dl10_37d_0p`, 37 nodes, 0 parameters; `l1b_exact_40d_0p`, 40 nodes, 0 parameters):**
   Fixing the three constants to simple rationals `a = 2/3`, `tau = 1/2`, and `c = d = 1/10` removes all free parameters
   while keeping training MSE at `0.010598` (mode-anchored, 37 nodes) and `0.010387` (exact two-branch `L1` scale, 40 nodes).
   *Caveat:* these rational constants were discretized from fitted values on the 6,882-problem training subset rather than
   derived a priori; zero-parameter counts reflect the frozen formula, not zero prior data exposure.
3. **Exact A/B-symmetric mutual mode scale (`sym_maxmode_36d_2p`, 36 nodes, 2 parameters: `c = 0.089515`, `a = 0.682021`):**
   `S(A, B) = max(E_A[|x_A - mode(B)|], E_B[|x_B - mode(A)|])`. Because `S(A, B) = S(B, A)` identically,
   `P(B | A, B) + P(B | B, A) = 1` holds to machine precision (`max` deviation `2.22e-16` across all 6,882 training problems).

### 15.3 Term-by-term refitted ablation (6-step removal from `modeA_ddl_33d_3p`)

Starting from the 33-node, 3-parameter mode-anchored baseline `modeA_ddl_33d_3p` (`0.010519` training MSE on the 6,882
choices13k training problems), each structural component was removed one at a time and all remaining free parameters were
refitted on the same 6,882 problems (Nelder-Mead, 3 random restarts, seed `42`; when removing the entire scale denominator
`S`, a free logistic temperature `tau` was allowed so the unscaled comparison does not confound missing normalization with
a mismatched fixed temperature):

| removed component | nodes / params | train 6,882 MSE | MSE increase (`Delta MSE`) | refitted parameters |
|---|---:|---:|---:|---|
| none (full `modeA_ddl_33d_3p`) | 33 / 3 | 0.010519 | +0.000000 | `c=0.092607, a=0.680086, d=0.052364` |
| `- d * (H_A - L_A)` spread floor | 27 / 2 | 0.011011 | +0.000492 | `c=0.089899, a=0.676367` |
| `- c * sign(x - max(x_rival))` rival ceiling | 25 / 3 | 0.011764 | +0.001244 | `c=0.088137, a=0.749185, d=0.056917` |
| `- c / n` BEAST equal-weight term | 29 / 3 | 0.012784 | +0.002265 | `c=0.105695, a=0.716948, d=0.035535` |
| `- tau = 0.5` fixed temperature (`tau = 1`) | 32 / 3 | 0.015006 | +0.004487 | `c=0.204576, a=0.608036, d=0.007483` |
| `- power concavity a` (`a = 1` linear) | 31 / 2 | 0.018072 | +0.007553 | `c=0.015372, d=0.143504` |
| `- full scale denominator S` (unscaled, free `tau`) | 18 / 3 | 0.018680 | +0.008161 | `c=0.149663, a=0.757245, tau=3.738525` |

The contribution ranking mirrors Section 12.3 on the 12-parameter model: **scale normalization (`+0.008161`) > power
concavity (`+0.007553`) > logistic sharpness (`+0.004487`) > BEAST `c / n` sampling (`+0.002265`) > rival-ceiling sign
(`+0.001244`) > option-A spread floor (`+0.000492`)**.

### 15.4 In-domain training, CPC18 zero-shot transfer, and A/B swap invariance

**Metric alignment note (Blocks 2-5 vs Blocks 1-5):** Following Section 14, the primary zero-shot CPC18 columns below use
feedback blocks 2-5 (`bRate_blocks2to5_fb`). Because block 1 (no feedback) has systematically lower MSE across all models,
evaluating on all five blocks (`bRate_blocks1to5`) shifts Test 48 MSE downward by roughly `0.0022-0.0025` for every model.
Both `bRate_blocks2to5_fb` and `bRate_blocks1to5` (plus `bRate_block1`) are therefore shown in separate columns below so
Section 14 and Section 15 figures remain directly comparable. Parity with Section 14 was verified on
`rdu_prelec_olcek_kazanma_v1` to 6 decimal places (`Calib 180 Blk 2-5 = 0.014914`, `Test 48 Blk 2-5 = 0.018500`).

| model (`nodes / params`) | train 6,882 MSE | CPC18 Calib 180, Blk 2-5 zero-shot | Calib 180 `2p-5CV` | CPC18 Test 48, Blk 2-5 zero-shot | Test 48 `2p-5CV` | Test 48, Blk 1-5 zero-shot | Test 48, Blk 1 zero-shot | max A/B swap dev (`N=6,882`) |
|---|---|---|---|---|---|---|---|---|
| `ev_lojistik` (`4d, 1p` baseline) | 0.026515 | 0.032967 | 0.028868 | 0.032715 | 0.032655 | 0.030999 | 0.031461 | 0.0000 |
| `cpt_tk92` (`45d, 6p` baseline) | 0.020779 | 0.032384 | 0.031738 | 0.035774 | 0.043788 | 0.032524 | 0.026854 | 0.0000 |
| `rdu_prelec_olcek_kazanma_v1` (`79d, 8p`, Sec 14 ref) | 0.009662 | 0.014914 | 0.012658 | 0.018500 | 0.014493 | 0.016327 | 0.014966 | 0.4453 |
| `cpt_rdu_aspiration_c0_80d_12p` (`80d, 12p`, Sec 14 ref) | 0.009017 | 0.013887 | 0.012031 | 0.016362 | 0.013669 | 0.014009 | 0.011927 | 0.4739 |
| `prior_artik_beast_l1_tavan_36d_2p` (`36d, 2p`, prior short ref) | 0.010357 | 0.015911 | 0.014377 | 0.018353 | 0.016339 | 0.015979 | 0.013809 | 0.4925 |
| `modeA_ddl_33d_3p` (`33d, 3p`) | 0.010519 | 0.016468 | 0.015286 | 0.018304 | 0.017153 | 0.015923 | 0.013728 | 0.2746 |
| `modeA_cdl_33d_2p` (`33d, 2p`) | 0.010572 | 0.016188 | 0.014741 | **0.017567** | 0.016042 | **0.015255** | **0.013339** | 0.2911 |
| `modeA_dl10_35d_1p` (`35d, 1p`, `a=2/3, d=1/10`) | 0.010596 | 0.016610 | 0.015292 | 0.018300 | 0.016823 | 0.015886 | 0.013562 | 0.2945 |
| `modeA_dl10_37d_0p` (`37d, 0p`, `2/3, 1/2, 1/10`) | 0.010598 | 0.016645 | 0.015367 | 0.018459 | 0.016970 | 0.016036 | 0.013674 | 0.2944 |
| `sym_maxmode_36d_2p` (`36d, 2p`, exact A/B symmetric) | 0.010446 | 0.016079 | 0.014430 | 0.018821 | 0.016688 | 0.016394 | 0.014014 | **0.0000** |
| `l1b_exact_38d_1p` (`38d, 1p`, `a=2/3`) | 0.010376 | 0.016328 | 0.014919 | 0.018966 | 0.017091 | 0.016495 | 0.013942 | 0.4929 |
| `l1b_exact_40d_0p` (`40d, 0p`, `2/3, 1/2, 1/10`) | 0.010387 | 0.016421 | 0.015126 | 0.019452 | 0.017539 | 0.016952 | 0.014278 | 0.4956 |

*Note:* Bold entries in Table 15.4 mark point-estimate minima within the seven compact rules (or zero swap deviation) only and do not establish statistical significance.

### 15.5 Interpretation and explicit limits

1. **Zero-shot OOD parsimony (`modeA_cdl_33d_2p` and `modeA_dl10_37d_0p`):** On CPC18 Held-out Test 48 (Blocks 2-5),
   `modeA_cdl_33d_2p` (33 nodes, 2 parameters) achieves `0.017567` zero-shot MSE (`+0.000786` lower than `prior_artik_beast_l1_tavan_36d_2p`,
   hereafter `prior_36d_2p`; paired bootstrap 95 % CI `[-0.000497, +0.002574]`, 2,000 resamples, seed `20261218`, 22/48 game wins;
   and `+0.000933` lower than the 79-node 8-parameter baseline `0.018500`, paired bootstrap 95 % CI `[-0.002780, +0.004691]`,
   22/48 game wins). The zero-parameter rule `modeA_dl10_37d_0p` reaches `0.018459` (paired bootstrap 95 % CI vs the
   8-parameter baseline `[-0.003691, +0.003701]`, 24/48 game wins). Because every Test 48 confidence interval spans zero
   widely—and breaking maximum-probability ties toward the largest payoff shifts `modeA_cdl_33d_2p` Test 48 MSE to
   `0.018479`—statistical superiority over `prior_36d_2p` or the 8-parameter baseline is not established, and these Test 48
   point differences are indistinguishable from sampling noise. Moreover, on CPC18 Calib 180 (`0.016079-0.016645` vs
   `0.014914`) and after 2-parameter affine-logit recalibration (`2p-5CV`), the 8-12 parameter models remain substantially
   more accurate (`0.013086-0.014493`, Section 14.2, vs `0.016042-0.017539` across the seven compact rules on Test 48).
   Thus the compact rules serve as interpretable parsimony benchmarks rather than replacements for the 80-node frontier.
2. **Label-swap symmetry vs mean Test 48 MSE (`sym_maxmode_36d_2p`):** Restoring exact A/B symmetry (`max` swap deviation
   `2.22e-16` vs `0.4925` for `prior_36d_2p`) costs only `+0.000089` on choices13k training MSE (`0.010446` vs `0.010357`)
   and wins **33 of 48** CPC18 Test 48 games against `prior_36d_2p`, yet trails slightly on mean Test 48 MSE (`0.018821`
   vs `0.018353`, paired bootstrap 95 % CI `[-0.001722, +0.000291]`, 2,000 resamples, seed `20261218`; 95 % paired-bootstrap
   CI spans zero, so statistical difference in mean Test 48 MSE is not established) due to a small number of high-spread outliers.
3. **What is not yet verified:** The 25 December compact models have not yet been evaluated on the 30 % held-out
   choices13k test split or under the 50-split refit protocol of Section 12. All claims in this section are therefore
   scoped strictly to the 6,882-problem choices13k training split and the frozen zero-shot CPC18 OOD sets above.

### 15.6 Reproducing Section 15 from this repository

The pure-Python evaluator (`short_pareto/evaluate_short_pareto.py`), the 7 frozen compact Pareto models (`short_pareto/compact_pareto_20261225_models.json`), and the 36-node 2-parameter reference (`short_pareto/reference_prior_36d_2p.json`) reproduce the CPC18 zero-shot/2p-5CV benchmarks, 2,000-resample paired bootstrap CIs, and A/B symmetry checks directly from this repository:

```bash
python3 -O short_pareto/evaluate_short_pareto.py
```

When a local `choices13k` training split CSV (`N=6,882`, seed `20261128`) is available, pass `--train-csv <path>` (and optionally `--refit-ablation` for live pure-stdlib Nelder-Mead refits without SciPy) to also reproduce and verify all 8 `choices13k` training MSEs, the `N=6,882` swap-symmetry checks, and the 6-step ablation table in Section 15.3.
