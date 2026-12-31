# Models and validation

## Protocol

Primary folds train on A+B and test C, A+C and test B, or B+C and test A. Every model sees the same eligibility masks for a given duration. The dataset contains a single recording per room and count. Validation must hold out a room to retain all classes while keeping recordings disjoint. Inner model selection uses only outer training rooms. The dashboard lists observed rankings after evaluation. No outer-test error selects settings for another fold.

A secondary Extra Trees regressor uses the first approximately 70% of each recording in one room, excludes windows within two seconds on either side of the cutoff and tests on the remaining tail. The two sets share recording conditions. This diagnostic measures interpolation in a familiar environment. The automated checks reject packet intersections, repeated IDs, wrong test rooms and insufficient separation. Metadata never enters X or seq.

## Classical models

Every fit uses a scikit-learn pipeline with training-only standardization. Optional PCA retains 95% of training variance. Optional selection keeps up to 40 columns by training class ANOVA F score, treating integer levels as groups. PCA and selection are mutually exclusive. Default seed is 42.

| Implementation | Role |
| --- | --- |
| Dummy, Mean | Empirical class prior with modal prediction, or training mean |
| Logistic, Linear, Ridge | Multiclass linear scores, least squares, or L2-regularized counts |
| Tree, Forest, Extra | Single decision tree, bagged trees or randomized cut points for classification |
| ForestReg, ExtraReg | Average numerical leaf predictions |
| KNN, KNNReg | Vote or average among 11 standardized neighbors |
| SVM, SVR | Radial basis decision boundaries or epsilon-insensitive regression |
| XGBoost, XGBReg, LightGBM, CatBoost | Gradient boosted trees. XGBoost also predicts continuous counts |
| Ordinal | Seven logistic estimates of P(y > k). Enforce nonincreasing scores by cumulative minimum. Count thresholds at or above 0.5 |
| Late | Separate RSSI and CSI Extra Trees classifiers. Average their eight class-score vectors |

Standard uses 48 trees or iterations for configurable ensembles. Inner LeaveOneGroupOut evaluates both training-room directions. Ridge searches alpha 10, 100, 1000. Extra and SVR each sample three combinations using RandomizedSearchCV. Other models use fixed settings. The inner objective is negative MAE on estimator outputs. The selected pipeline is refitted on both training rooms. Performance does not justify an exhaustive search with only three rooms.

## Neural networks

Each classifier consumes measured sequences. MLP uses temporal mean and standard deviation. CNN learns temporal kernels. LSTM and GRU average recurrent outputs. CNN-LSTM pools convolved time steps before recurrence. TCN uses four residual causal convolutions at dilations 1, 2, 4 and 8. Transformer uses learned positions, a 32-dimensional embedding, four heads and one encoder layer. Dual concatenates two separately learned convolutional embeddings. All finish with dropout and an eight-way linear head.

Defaults are AdamW, learning rate 0.003, batch size 96, cosine scheduling, cross entropy, gradient norm cap 1 and output dropout 0.25. Stop after four unimproved inner validation epochs. Quick, standard and full budgets are 2, 12 and 30 epochs. Quick and standard validate on the alphabetically later training room. Full repeats with the rooms swapped and rounds the average of the two selected epoch counts upward. Reinitialize and refit on both training rooms for that duration. Save weights, input normalization and architecture fields. On cancellation an unfinished neural stage resumes at its last saved epoch. An interrupted classical fold starts again. Run a saved job configuration with `python -m src.train experiments/<job>.json` if the server has restarted.

## Reading results

The primary score is MAE on integer estimates. For regression store the raw prediction, use nearest-integer rounding with ties to even and clip to [0,7] for the display and classification metrics. Continuous MAE and other raw-output errors are retained separately. Within-one and within-two include exact hits. Bias equals predicted minus recorded people. Confusion rows are actual classes. Macro scores weight classes equally. Room averages weight rooms equally. The process high-water mark on Windows includes imported libraries, cached data and earlier fits. It is not isolated model RAM. Latency samples time the first 24 single-window predictions after warmup. Feature timing covers shared extraction across modalities. Training time includes fitting and persistence. CUDA and CPU results may differ slightly in floating point. The checked release disables cuDNN TF32 for reproducible recurrent predictions.

Inspect `results/benchmark.csv` for a descriptive Pareto flag over standard MAE, latency, model size and process peak. `results/importance.json` contains held-out permutation changes for the hybrid Extra Trees regressor, training tree importances, and CatBoost native SHAP logit contributions for the first 64 held-out windows per room. The local example explains the predicted class for the first window. This ordered subset favors empty-room windows. A large contribution is an association. Probability scores remain uncalibrated. Reliability diagrams describe the held-out data only.
