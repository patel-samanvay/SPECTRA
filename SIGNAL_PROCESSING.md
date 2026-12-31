# Signal processing

## RSSI

Use the raw A, B and C header fields plus the recorded AGC. Zero denotes an unavailable field. For each available chain estimate dBm as raw − 44 − AGC. For total received strength sum the three linear milliwatt estimates and convert that sum to dBm. This is equivalent to [get_total_rss.m](https://github.com/dhalperi/linux-80211n-csitool-supplementary/blob/master/matlab/get_total_rss.m). The four channels are chain estimates and aggregate power. They are receiver-specific estimates. No external power-meter calibration was performed.

## CSI

Complex samples are signed IQ pairs restored to physical receive order. The primary amplitude is hypot(I,Q) in integer-derived counts. No RSSI, AGC or noise field scales the strict CSI input. Receiver gain behavior can still affect the measured amplitudes. Raw phase is atan2(Q,I). Across recordings, 49.35–50.15% of adjacent wrapped phase changes exceeded π/2 in magnitude. This indicates frequent discontinuities. With no verified timing or frequency-offset correction, phase is excluded.

The separate calibrated hybrid run follows [get_scaled_csi.m](https://github.com/dhalperi/linux-80211n-csitool-supplementary/blob/master/matlab/get_scaled_csi.m) for 3×2 packets. Let S be total RSS in mW divided by the sum of all squared IQ magnitudes divided by 30. The stored gain is sqrt(2S / (thermal + 6S)). Thermal power is the reported noise in mW with −92 dBm substituted for the −127 sentinel. Multiply IQ or amplitude by this per-packet gain for the approximate SNR-scaled representation. It embeds RSSI information, so only the hybrid experiments use it. Raw IQ and gain remain independently accessible.

## Windows and transforms

Time windows are half-open, anchored to recording time zero. Incomplete final spans are dropped. Require at least max(8,18 × seconds) packets and no boundary or interior gap beyond min(0.35 × seconds, 0.30 s). See `src.signals.windows` and `matrix` for fractional overlap and packet-count fallback. Use `matrix(100, packets=True)` for 100-packet segments on this clock. For a nonmonotonic external source supply a corrected time grid before any frequency features. A packet count alone cannot recover physical frequencies.

Store window ID, source key, room, y, start/end times of first and last included packets, half-open packet indices i/j into the eligible stream, packet count, maximum internal gap, preprocessing and feature times. The feature cache includes supplementary windows identified by y=8. Both training and scoring masks explicitly select y<8 for the primary experiments.

Filtering occurs independently inside each window. Missing values are interpolated per channel with endpoint extension and zero fallback for an entirely absent channel. Default median width is three packets. Optional methods are a moving average, a local median/MAD outlier replacement at approximately three scaled MADs, raw measurements and per-window z-scores. Subcarrier selection is available through the carriers argument. Filtering in the signal lab applies to the chosen preview interval. It does not edit the experiment inputs.

## Feature layouts

`results/features.csv` describes every tabular column. Names follow signal.family.channel.statistic. RSSI contributes 91 columns and CSI contributes 209. Early fusion concatenates aligned vectors. Family filters support stat, time and freq. Summary channels are four RSSI fields or six CSI links averaged over groups. CSI also includes mean and standard deviation of each of 30 link-averaged subcarriers, adjacent correlations and leading singular values and variance shares of the window-local standardized subcarrier matrix. That decomposition describes only the current window. Dataset-level feature PCA and selection are fitted separately inside each training fold.

Temporal statistics include absolute first differences, lag-one standardized products and lag-one covariance. For the low-frequency descriptors, interpolate on an approximately 20 Hz grid inside the observed span, remove the channel mean, apply a Hann taper and divide Fourier magnitudes by grid length before squaring. Use bins above DC through 5 Hz. Reject sparse or gapped sampling for spectral display. Feature extraction uses zero placeholders when the spectral gate fails, including under stress tests. This interpolation is an approximation with limited resolution at 0.5 s. Avoid interpreting peaks as physical motion frequencies.

The neural tensor uses 48 equally spaced points over the observed window. RSSI has four channels. CSI has six link means plus 30 subcarrier means. Hybrid has all 40. The sequence is interpolated from measured temporal samples. Longer windows have coarser neural sampling. Only training sequences determine channel scaling.
