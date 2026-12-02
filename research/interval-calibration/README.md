# Median-preserving interval calibration

This development experiment tests whether the model's errors on already-observed history can calibrate the uncertainty of future forecasts. It builds on the [PR #58 recipe](https://github.com/Abel-ai-lab/nanoTSFM/pull/58). The results below use frozen proxy models with the native univariate decoder and phase tokens disabled. The fixed 97-task GIFT-Eval outcome of this candidate is pending.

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
