# Decisions
1. Preserve ZIP. Respect README research terms and exclude recordings from distributions. Follow Halperin MATLAB/C reference format.
2. Use disjoint 2 s windows, median filtering inside each window, explicit modality prefixes and no RSSI scaling in strict CSI. Separate CPU environment for initial fits while CUDA downloads.
3. Fixed seed, inner grouped search on Ridge, Extra and SVR. Early stopping uses only an outer training room. Refit both rooms. Benchmark count metrics use clipped nearest integer.
4. Full neural validation reverses the internal training rooms and averages selected epochs. Local model files verified against registry SHA before inference.
5. Localhost port 8766 serves bundled UI. Record class scores as uncalibrated. CPU 2.16 and CUDA 2.11 dependency locks are separate.
6. Disable cuDNN TF32 for recurrent numerical consistency. Keep source, models and results archives separate. Deliver the data and derived NPZ files locally only. Preserve configuration failures as history.
