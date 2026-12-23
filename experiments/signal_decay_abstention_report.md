# Signal decay and abstention sensitivity

## Scope and protocol

This is a synthetic-only study. It trains the Ridge direction core and CMA-ES thresholds at signal strength 0.5, then tests stationary (0.5), decayed (0.15), and collapsed (0.0) signals. A separate null control trains and tests at 0.0. All paths use the same trend generator; at S=0 it is exactly identical to the explicit null process.

Three paired parameterizations use entry ceilings 0.60, 0.99, and 1.05. Because `decode_thresholds` linearly rescales the full sigmoid output range when the ceiling changes, 1.05 versus 0.99 also changes interior thresholds and CMA-ES search geometry; it is not an isolated causal ablation of the flat option. Scores are bounded by tanh to [-1, 1], so only the 1.05 arm can represent a guaranteed-flat policy. There is no minimum-trade reward. The arms use 30 independent training clusters, 20 held-out synthetic paths per cluster, CMA-ES 12 generations × 16 candidates, and costs C=0, 1, 5. Random streams are separated by SeedSequence domain and reused intentionally for paired comparisons.

Six primary contrasts were fixed in advance: 1.05 minus 0.99 for decay and collapse at C=1 and C=5, and stationary and null controls at C=1. They compare two decoder parameterizations, not the causal effect of adding only a flat option. Intervals are unadjusted paired cluster-mean Student t intervals (df=29); exact two-sided sign tests on cluster effects receive Holm adjustment across those six contrasts. The t intervals target the mean; sign tests target the direction/median and can disagree. Remaining cells are descriptive. Returns are cumulative log-return approximations after relative transaction costs, not compounded simple returns.

## Results

| Test condition | C | Net cap 0.60 | Net cap 0.99 | Net cap 1.05 | 1.05−0.60 | 1.05−0.99 | 95% t interval for 1.05−0.99 | Positive clusters (1.05−0.99) | Turnover 0.60 / 0.99 / 1.05 | Flat models at 1.05 | Holm p (primary) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stationary | 0 | 11.6840% | 11.2920% | 11.2485% | -0.4355% | -0.0435% | [-0.1921%, 0.1051%] | 13/30 | 281.5 / 261.1 / 269.1 | 0/30 | — |
| stationary | 1 | 9.8508% | 9.6047% | 9.4602% | -0.3906% | -0.1445% | [-0.2823%, -0.0067%] | 12/30 | 262.8 / 237.5 / 237.2 | 0/30 | 1 |
| stationary | 5 | 4.7589% | 4.9589% | 4.8297% | 0.0708% | -0.1291% | [-0.5112%, 0.2530%] | 14/30 | 202.0 / 137.5 / 140.9 | 1/30 | — |
| decay | 0 | 2.9166% | 2.7660% | 2.7537% | -0.1629% | -0.0124% | [-0.0890%, 0.0643%] | 15/30 | 360.8 / 329.8 / 339.6 | 0/30 | — |
| decay | 1 | 0.6715% | 0.7630% | 0.7429% | 0.0714% | -0.0201% | [-0.1138%, 0.0735%] | 14/30 | 335.8 / 297.0 / 296.1 | 0/30 | 1 |
| decay | 5 | -5.4142% | -3.0535% | -3.2314% | 2.1828% | -0.1779% | [-0.6748%, 0.3190%] | 18/30 | 252.3 / 157.9 / 165.4 | 1/30 | 1 |
| collapse | 0 | 0.0668% | 0.0219% | 0.0475% | -0.0194% | 0.0256% | [-0.0150%, 0.0661%] | 17/30 | 393.4 / 357.8 / 367.6 | 0/30 | — |
| collapse | 1 | -2.3678% | -2.0927% | -2.0608% | 0.3070% | 0.0319% | [-0.0953%, 0.1591%] | 16/30 | 365.7 / 320.2 / 319.7 | 0/30 | 1 |
| collapse | 5 | -8.8333% | -5.4071% | -5.6652% | 3.1681% | -0.2581% | [-0.9422%, 0.4260%] | 17/30 | 272.6 / 164.4 / 173.2 | 1/30 | 1 |
| null | 0 | -0.0742% | -0.0935% | -0.0806% | -0.0064% | 0.0129% | [-0.0629%, 0.0886%] | 17/30 | 539.3 / 478.0 / 469.2 | 0/30 | — |
| null | 1 | -3.3688% | -2.2047% | -2.1257% | 1.2432% | 0.0790% | [-0.1494%, 0.3074%] | 14/30 | 505.3 / 321.0 / 314.8 | 1/30 | 1 |
| null | 5 | -12.7787% | -1.5382% | -1.3490% | 11.4297% | 0.1892% | [-0.2784%, 0.6567%] | 20/30 | 390.7 / 44.8 / 40.7 | 9/30 | — |

## Primary contrast details

| Condition | C | Mean delta 1.05−0.99 | t interval | Sign-test p | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|
| decay | 1 | -0.0201% | [-0.1138%, 0.0735%] | 0.8555 | 1 |
| decay | 5 | -0.1779% | [-0.6748%, 0.3190%] | 0.3616 | 1 |
| collapse | 1 | 0.0319% | [-0.0953%, 0.1591%] | 0.8555 | 1 |
| collapse | 5 | -0.2581% | [-0.9422%, 0.4260%] | 0.5847 | 1 |
| stationary | 1 | -0.1445% | [-0.2823%, -0.0067%] | 0.3616 | 1 |
| null | 1 | 0.0790% | [-0.1494%, 0.3074%] | 0.8555 | 1 |

## Interpretation limits

Across the six predeclared primary contrasts, none of the Holm-adjusted sign-test p-values is below 0.05. This shows no detected consistent difference between the two decoder parameterizations; because their interior mappings differ, it does not isolate a causal flat-option effect and does not establish equivalence. In the C=5 null control, increasing the ceiling from 0.60 to 0.99 changes mean turnover from 390.7 to 44.8 and mean net return from -12.78% to -1.54%. The 1.05 arm has mean net return -1.35%; its paired increment over 0.99 is 0.19% with t interval [-0.28%, 0.66%]. 9 of 30 1.05 models remain fully flat across all their test paths, versus no guaranteed-flat models under the 0.99 cap.

The Ridge direction core is fit on the same training bars used to optimize CMA-ES thresholds, so the null result includes in-sample score/threshold selection optimism. A follow-up should cross-fit or chronologically separate Ridge-score production from threshold selection. These results describe a stationary synthetic trend generator with controlled signal decay; they do not estimate historical FX performance. Costs are a constant synthetic half-spread plus commission; this experiment does not call the production FX spread schedule or Numba backtest engine.
