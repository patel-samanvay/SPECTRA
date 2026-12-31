# Known limits and resolved issues

## Interpreting the benchmark

- There are only three rooms and one recording per class in each primary room. Nearby windows are correlated. Observed rankings are exploratory. No claim of significance, person identity, location or reliability in a new building follows.
- Sampling is irregular. B5 contains a 15.424-second gap. Windows with long gaps are excluded. Spectral estimates are interpolated and coarse for short windows. No validated phase correction is available.
- The network models transferred poorly. Scores are uncalibrated. A class score should not be presented as a guaranteed probability. The 8p experiments measure saturation outside the closed set.
- Chronological runs share recording conditions. Only Extra Trees regression has a dedicated three-room chronological benchmark in the release. The training UI restricts neural training to room holdouts.
- Model-size and latency measures are local. Peak working set on Windows covers a training process, potentially including earlier folds. The Linux fallback reports current resident size. CPU and GPU class scores can differ slightly. Integer predictions matched across the verified release.
- Perturbations use one fixed random realization per window. Low-count rooms deserve extra scrutiny. SHAP examples cover the first 64 windows per held-out room and overrepresent empty rooms.

## Operational scope

- Live hardware is intentionally disabled. CSV is a local developer adapter. The browser has no arbitrary recording or model upload. Use only trusted local bundles. The dataset README requests non-commercial research and citations alongside a GPLv3 file. Check rights before further distribution.
- The release includes results and models. The original ZIP and generated feature caches stay in the workspace. A new machine must supply the ZIP and rebuild those caches. Linux commands are documented but were not exercised on this Windows machine.
- Run only one training writer at a time. The dashboard keeps its current worker handle in memory. After a server restart, incomplete jobs can be picked up with their saved JSON through the command line. A cancelled classical fold restarts at fold granularity. Resume of a partially trained neural stage uses saved epochs.
- Vite warns about a chart-heavy bundle above 500 kB. The build succeeds and assets are local. The current FastAPI test client warns about a future change to its HTTP transport.
- Multi-room independent sessions, probability calibration, repeated stress seeds and extensive optimization remain future work.

## Resolved during development

The initial ordinal and late-fusion implementations lacked fitted attribute suffixes. All 12 affected folds were retrained and verified. The CUDA download finished successfully. Disabling cuDNN TF32 fixed four recurrent count discrepancies seen when checking CPU-trained LSTMs on the GPU. Browser checks now accommodate locale-dependent digit grouping and ECharts rendering layers.
