# Measured results

The release contains **465 fitted fold models in 155 three-fold groups**. Of these, 321 are classical, ordinal or fusion fits and 144 are neural. The quick profile has 36 fits, standard 240 and full adds 186. Three further hybrid CNN folds used seed 17 and CUDA. Nine of the 465 fits are chronological diagnostics. All remaining fits hold out a room. The groups cover overlapping configurations and repeated algorithms. They do not provide 155 independent replications.

## Primary two-second comparison

The table shows the lowest observed standard MAE per modality across 80 standard groups. Values are equal-room means on 2,087 non-overlapping windows. A, B and C show MAE when that room was withheld. Regression rows use clipped integer counts.

| Signal and model | A | B | C | MAE | Exact | Within one |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RSSI random forest regression | 1.036 | 1.345 | 1.366 | 1.249 | 25.1% | 63.5% |
| CSI linear regression | 1.118 | 0.895 | 1.410 | 1.141 | 29.7% | 69.1% |
| Hybrid random forest regression | 1.474 | 1.287 | 0.912 | 1.224 | 27.4% | 66.4% |
| Training-mean baseline | 2.003 | 1.960 | 1.996 | 1.986 | 13.0% | 37.4% |

Continuous MAE was 1.269 for the RSSI forest, 1.233 for CSI linear regression and 1.250 for the hybrid forest. The CSI linear model took about 0.21 ms per single-window prediction and occupied about 0.007 MiB. The hybrid forest averaged 3.15 ms and 0.347 MiB. These exclude signal collection and extraction. Both measurements depend on local hardware and background load.

## Extended room holdouts

These descriptive minima span many additional configurations. They have no independent fourth-room confirmation. They must not be used to claim a tuned deployment accuracy.

| Signal · Extra Trees regression | A | B | C | Mean MAE | Exact | Within one |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RSSI temporal features, 2 s | 1.092 | 1.150 | 0.981 | 1.074 | 32.1% | 71.3% |
| CSI all features, 10 s | 1.124 | 1.183 | 0.825 | 1.044 | 30.8% | 70.6% |
| Hybrid all features, 10 s | 1.102 | 1.198 | 0.790 | 1.030 | 33.0% | 69.9% |

Hybrid all-feature MAE at 0.5, 1, 2, 5 and 10 seconds was 1.472, 1.397, 1.292, 1.161 and 1.030. Longer observation reduced the number of eligible windows to 411 at ten seconds. At two seconds, temporal-only hybrid features gave 1.042, frequency-only 1.225, statistical-only 1.286, top-40 selection 1.210 and PCA 1.630. RSSI-scaled hybrid CSI gave 1.269. The small difference between ten-second CSI and hybrid scores is insufficient evidence for a general fusion advantage.

## Failure modes

- Chronological two-second Extra Trees regression MAE was 0.827 RSSI, 0.617 CSI and 0.612 hybrid. Matching cross-room scores were 1.326, 1.295 and 1.292. Familiar recording conditions substantially reduced error.
- Ordinal CSI achieved 1.175 MAE versus 1.428 for logistic classification. Errors larger than two people occurred on 11.8% versus 20.8% of windows by equal-room averages.
- Standard neural models underperformed the mean baseline. The best standard neural configuration was the hybrid Transformer at 2.515 MAE. The hybrid CNN reached 3.024 and the dual encoder 3.269. For the standard dual encoder with C held out, inner loss fell from 1.90 to 0.77 while B validation loss rose from 3.40 to 8.26. Early stopping selected one epoch. Do not infer reliable transfer from falling training loss.
- Low occupancy was difficult. At two seconds hybrid Extra Trees regression MAE was 0.804 for empty, 1.952 for 1–2, 1.201 for 3–5 and 1.043 for 6–7 people.
- Stress tests used copies of the held-out measurements and the original models. Hybrid MAE changed from 1.292 to 1.294 with about 20% packet loss, 1.288 with every other packet, 1.393 with independent Gaussian noise of standard deviation one in each input's units and 1.137 after zeroing every fourth subcarrier group. RSSI noise raised its error from 1.326 to 1.798. Unexpected improvements in some perturbations could reflect room-specific shifts. One perturbation seed cannot establish robustness.
- On A8 and C8, the hybrid Extra Trees regressor averaged 2.561 people absolute error. Clipping makes a correct estimate of eight impossible.

## Verification and files

See `results/folds.csv`, `results/comparison.csv`, `results/runs`, `results/confusion` and `results/figures`. The interactive latency plot is standalone HTML. Every model was saved and reloaded in training. An additional batch verification checked 335,299 CSV rows against on-disk models, with no count mismatches after disabling reduced-precision recurrent inference. Multiple configurations evaluate the same windows. Twelve initial failures from custom sklearn estimator fitted-state handling were resolved and retained as historical attempts. See `EXPERIMENT_LOG.md`.

Only three rooms and one recording per class per room are available. Next experiments should use independently collected sessions, repeated placements and an untouched room. Independent calibration data would also support more defensible class probabilities.

