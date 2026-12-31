# Experiment log

Exact UTC timestamps, full configuration, software versions, training rooms, fold metrics and device details are recorded under results/runs. Failures have separate files in experiments. Run IDs are stable hashes of the dataset, configuration and version with a held-out room suffix.

| Stage | What ran | Outcome |
| --- | --- | --- |
| Audit | CRC and SHA-256, header and IQ parsing, sampling and label checks | 26 files, 229,837 complete packets, 210,832 primary 3×2 packets |
| Windows | Median-filtered 0.5, 1, 2, 5, 10 seconds | 8,347, 4,190, 2,087, 827, 411 primary windows |
| Quick classical | Dummy, Extra and Ridge in three modalities | 27 verified folds. Started before other profiles |
| Standard classical | 10 classifiers, 8 regressors, ordinal, hybrid late fusion | 174 completed fits. 12 initial custom estimator attempts failed and were corrected |
| Extended classical | Duration, feature families, filters, PCA, selection, chronological and calibrated hybrid | 120 completed fits including nine chronological diagnostics |
| Neural quick | CNN, two epochs, CPU | Nine completed. Executed before standard neural training |
| Neural standard | Eight architectures with hybrid-only dual encoder | 66 completed, 12-epoch ceiling. Frequent inner validation degradation |
| Neural full | Two inner room directions, up to 30 epochs each | 66 completed, refit on both outer training rooms |
| CUDA check | Additional hybrid CNN, seed 17, eight-epoch ceiling | Three completed on laptop RTX 4060 |
| Diagnostics | Extra Trees stress and 8p scoring, permutation importance, CatBoost SHAP | Stored in robustness.json and importance.json |
| Verification | Re-infer CSV rows from persisted models in .venv | 465 folds, 335,299 rows. Zero count differences after cuDNN TF32 was disabled. Maximum absolute score difference below 0.000043 |
| Application | Windows run_tests.bat | 31 pytest tests, one Vitest component test, production build and one ten-page Edge integration test passed |

The initial CUDA download ran concurrently with classical work. A separate isolated CPU environment was used for the quick, standard and extended neural experiments. Setup selected PyTorch 2.16.0+cpu there and 2.11.0+cu128 for .venv. Training on different backends can produce different fitted weights. Use results/verification.json to distinguish reloading from retraining. Per-fold failures remain visible in experiment history even when a later run succeeded.
