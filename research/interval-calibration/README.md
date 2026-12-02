# Median-preserving interval calibration

This development experiment tests whether the model's errors on already-observed history can calibrate the uncertainty of future forecasts. It builds on the [PR #58 recipe](https://github.com/Abel-ai-lab/nanoTSFM/pull/58). The first screen uses frozen proxy models with the native univariate decoder and phase tokens disabled. The mature-checkpoint follow-up is below.

At each observed historical patch, pair the preceding token's q50 prediction with the realized value and divide the residual by the predicted q20–q80 width, with a floor in the model's normalized coordinate system. Pool signed errors, absolute errors, and q10/q90 misses over the last 4, 16 and 31 patches. A small head learns on GEP Train to adjust both the center and the width. The initial controls used observed history alone or reversed the order of the same valid residual patches before pooling. They share the same training windows, update count and initialization.

After decomposing the learned adjustment, we replayed only its intervals on the same development panels. Given ordinary forecast $q$ and the learned forecast $\tilde q$, the replay predicts $q_{0.5}+\tilde q_\tau-\tilde q_{0.5}$ within the first 512 leads. All leads after 512 and the median at every lead come from the original forecast. The evaluation uses observed targets and nine equally weighted pinball levels. Ratios compare paired forecasts on the same windows, with equal weight for products after source-level aggregation.

| GEP development panel | H48 | H480 | H896 |
| --- | ---: | ---: | ---: |
| 15 held-out products | +0.540 | −2.422 | −0.500 |
| Climate and healthcare | +1.233 | −0.028 | −0.160 |
| Energy | −0.909 | −0.915 | −0.404 |
| Web and sales | −0.134 | −0.544 | −0.956 |

Numbers are $100\log(\text{candidate risk}/\text{baseline risk})$, so negative values improve. H896 improves in all three seeds on all four panels, and after leaving out any single product. The median and its MASE are unchanged by construction. H48 regresses in two panels. At H480, two of three seeds regress on the climate and healthcare panel. Reversing error order sometimes performed equally well or better. The replay is a post-hoc decomposition, so confirmation requires a locked lead band, a mature checkpoint and the deployed forecast path.

`intervals.py` implements the replay for supplied forecast arrays and `test_intervals.py` checks the median, lead-band boundary and ordering. Run `python -m unittest discover -s research/interval-calibration` with NumPy installed. Raw data, predictions, losses and checkpoints remain on RunPod. The experiment's interval-replay manifest is `1a423f60fc05febeeb3bf87c831958ba41e0c014bd1a1ef58fbbb73368f25182`.

Codex assisted with the experiment and report. The base model and phase views build on nanoTSFM and Record 6.

## Mature-checkpoint follow-up

A separate screen used a 23.35M-parameter seed-7 checkpoint at 74,972 updates and the native 1,024-point, univariate inference path. We fit upper and lower scales on 262 real GEP-L Train windows and locked the median, leads 1–48, and every lead after 512. The strict arm uses only a 256-point prefix to estimate the phase clock for older forecast errors. The shuffled arm learns on residuals from a different row within the same source and with the same eligible-patch mask. Its evaluation uses correctly paired history, like the strict arm.

| GEP panel | Strict vs native, H480 | Strict vs native, H896 | Strict vs shuffled, H480 | Strict vs shuffled, H896 |
| --- | ---: | ---: | ---: | ---: |
| Mature validation | −0.190 | +0.612 | −0.005 | +0.009 |
| Mature test | −0.042 | +0.426 | +0.006 | +0.006 |
| 15 products | −0.162 | +0.747 | +0.015 | +0.001 |

The small H480 gain flips on every panel when its most favorable group is removed. H896 gets worse on all three panels, including with simple fixed scales. The strict arm also loses to the history-only arm in every H480 and H896 comparison above. This run does not support advancing the interval correction to official evaluation. It used one mature native checkpoint without the full release decoder.

`optimal_side_scale` provides a stronger constant-scale control. For residual $r=y-q_{0.5}$ and nonzero offset $d=q_\tau-q_{0.5}$, use ratios $r/d$ with weight $w|d|$. The optimum is the first ratio whose cumulative weight reaches $\sum w|d|\tau'$, where $\tau'=\tau$ for positive offsets and $\tau'=1-\tau$ for negative ones. Clipping this optimum enforces the same fixed multiplier bounds. The supplied tests compare the solver with exhaustive evaluation at all knots of both sides. The mature screen's signed results manifest is `6cebe353a02e83c5564dd6325249d7149cda4919932b74223cd33da8ad7d922f`.

The exact fixed-scale solution reproduces the near-term and long-term trade-off. With the same training windows and scales optimized against the mean log risk across training sources, H480 instead deteriorates by +0.487, +0.268 and +0.481 log percentage points. The corresponding H896 changes are −0.089, +0.015 and −0.093. Scoring just the first 480 leads of the H896 populations already shows deterioration of +1.348, +0.814 and +1.253 in the strict arm. H480 and H896 do not share origins within any panel. These results limit transfer across the forecast populations under this fit. The exact-control and band-attribution manifests are `3171e0679c95209dbe132ad2b8fdbac823ee69c8f75a951548aae88da5433c8b` and `7d5b5b31c32071396b19d74b2b5a20bfb120df222b4332d20cf216265c0cfe7f`.
