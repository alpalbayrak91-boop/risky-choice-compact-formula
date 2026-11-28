# A rank-dependent, scale-normalised formula for aggregate binary risky choice (technical note)

Status: technical note, 28 November 2026. Not peer reviewed. Numbers below are taken from script outputs (see `results.json`).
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
| best formula from LLM-guided symbolic regression | closed form, 10 constants | 0.0190 | 80/20 | different | Hong, Fan & Wang, arXiv:2606.10092, Appendix B, Table 5 |

The noise floor (0.0068) bounds what any model can reach on this target.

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

## 7. Limits

### Frozen-transfer audit

Run `python audit_transfer.py --cache cache --predictions cpc18_menus.csv` to reproduce the checks below.
The script reads the eight full-data parameter values from `results.json`. The optional CSV contains the
generator descriptors, correlation, observed feedback choice share, frozen prediction, and squared error for
each menu. It can be joined to another model's predictions for a paired comparison.

| CPC18 calibration menus (feedback blocks 2–5) | Menus | Mean squared error |
|---|---:|---:|
| All menus, replicating Section 6 | 180 | 0.014501 |
| After excluding marginal payoff distributions also found in choices13k | 175 | 0.014716 |

The sensitivity check matches the two marginal payoff distributions after merging equal outcomes and rounding
probabilities to 12 decimal places. It allows A and B to switch positions and ignores correlation and the
generator's encoding. Three menus matched in their original order and two matched after reversal. The
overlap is in the choice problems. The CPC18 participants supplied new choice observations. The published
rule-gating score of 0.0148 applies to all 180 menus. A comparison on the 175 would require scoring that model
on those same menus.

With parameters and observed choice shares held fixed, a percentile bootstrap over 180 equally weighted menus
(20,000 resamples, seed 20261128) gives a 95% interval of **0.01199–0.01723** for the formula's MSE.
This describes sensitivity to the menu mix under exchangeable menu sampling. It omits participant-sampling
and fitting uncertainty. Estimating the uncertainty in the difference from rule-gating requires both models'
predictions on the same menus.

One diagnostic example is CPC18 game 30. Its two possible paired outcomes (A, B) were (0, 0) and (6, 8).
Across the 2,500 feedback trials participants chose B 2,427 times (97.08%). The frozen prediction is 62.46%.
The model computes its win cue from independent draws and therefore cannot distinguish payoff couplings when
the marginals and other inputs stay fixed. This post hoc example motivates a joint-outcome term whose
predictive value would need testing on separately reserved data.

### Scope of the evidence

- One training data set; the target is an aggregate choice share per problem, not individual behaviour.
- The parameters returned by the search were chosen on a 70 % subset of the same 9,831 problems that the 50 splits
  draw from, so the formula's structure was selected with access to most of the data; re-fitting on each split
  controls parameter values, not the choice of structure. Only the CPC18 evaluation uses choice responses
  collected outside the search dataset. Repeated verifier scores could also inform formula selection even
  when the held-out responses were hidden from agents.
- CPC18 transfer uses a single calibration data set of 180 menus. The formula and rule-gating have numerically
  close MSEs on this benchmark. Establishing non-inferiority would require a prespecified margin and a
  comparison of paired errors.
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
- `LICENSE`: MIT, for the code in this repository (not for the data sets, which are not included).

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
- Plonsky, O., et al. Predicting human decisions with behavioral theories and machine learning. arXiv:1904.06866 (v3).
- Seror, A. (2026). A Random Rule Model. arXiv:2603.04105 (v3).
- Shoshan, V., Hazan, T., & Plonsky, O. (2024). Decision. doi:10.1037/dec0000247
- Hong, Fan & Wang (2026). Decision-Making under Combinatorial Risk. arXiv:2606.10092.
- Prelec, D. (1998). The probability weighting function. Econometrica 66(3), 497-527.
