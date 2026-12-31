# SPECTRA interview guide

Follow one prediction from a frame in `data/extracted/RoomC/3p` to a point in the replay graph. The decoder reconstructs signed complex values. Windowing puts two seconds of one recording into a sample. Feature engineering summarizes power and channel variation. The model trained on rooms A and B estimates a count. Only then does the replay service compare the result with the recording label.

## Data and radio measurements

1. **What does device-free mean here?** The subjects need no personal radio or wearable. A transmitter and receiver measure a shared propagation channel. This implementation reads previously recorded measurements.
2. **What does RSSI tell you?** It is a receiver-specific strength indicator. SPECTRA estimates each chain's received power using the Intel offset and AGC.
3. **Why combine RSSI in linear units?** Decibels are logarithmic. Adding two equal powers increases the total by about 3 dB. Summing the dBm numbers would produce an invalid value.
4. **What does CSI add?** Complex coefficients describe frequency-dependent transmission over each antenna link. Amplitudes across 30 groups reveal variation an aggregate strength cannot distinguish.
5. **How might people change CSI?** Bodies can attenuate, reflect or scatter signals. Geometry and motion also change these patterns, so a channel response cannot uniquely determine the count.
6. **How large is a dominant packet?** It contains 30 × 3 × 2 complex samples. The 360 signed IQ bytes plus 90 group-control bits occupy 372 packed bytes after padding.
7. **Why two byte orders?** The file length prefix is big-endian, while multibyte feedback header fields use little-endian encoding. The IQ payload is a separate bit stream.
8. **Why skip three bits per group?** The Intel layout places three control bits before each group. Ignoring them shifts subsequent sample boundaries.
9. **How is antenna order recovered?** Two-bit fields specify destination receive chains. Validate uniqueness, invert the permutation for indexed reads, and flag invalid orderings.
10. **How was decoding verified?** Tests use a known signed-byte fixture and compare selected real packets against a scalar integer bit cursor independent of the vectorized unpacking routine.

## From signals to inputs

11. **Why keep the raw measurements?** They let an engineer reproduce the conversion, compare filtering choices and diagnose unusual samples.
12. **Why exclude phase?** Roughly half of adjacent wrapped phase jumps exceeded π/2. The recordings lack a verified correction for timing and radio offsets.
13. **Could scaling contaminate CSI-only results?** Yes. The reference gain calculation uses total RSS. Strict CSI uses raw magnitude only. The scaled comparison belongs to hybrid.
14. **How are gaps detected?** Compare consecutive elapsed timestamps and window edges. Reject long gaps even if enough samples remain elsewhere in the window.
15. **Why use windows?** Neighboring packets are correlated. A window captures variability and defines an observation delay. Windows in one recording can still be dependent.
16. **Why median filtering?** A short median resists isolated spikes. It can suppress genuine fast changes, so the extended profile also evaluates raw signals and a local MAD alternative.
17. **What does lag-one correlation measure?** The average product of neighboring standardized samples describes persistence at the observed packet cadence. Jitter limits comparisons across sampling rates.
18. **How is the spectrum estimated?** Interpolate an eligible interval to a roughly 20 Hz grid, center, taper, transform and summarize positive frequencies through 5 Hz. Short windows resolve very few bins.
19. **How do the two PC calculations differ?** Window-local singular features summarize one window. Pipeline PCA learns a common projection from the current training partition only.
20. **How are the modalities aligned?** Both use the same packet indices and time grid. Concatenate the tabular vectors or the sequence channels before training. Late fusion averages class scores from two classifiers.

## Learning and evaluation

21. **Why include a dummy model?** The training mean supplies a count baseline of 1.986 MAE across rooms. A complex method can perform worse.
22. **What does ridge regression change?** It adds an L2 coefficient penalty to least squares, which can stabilize estimation with correlated features. Inner room validation selects the penalty.
23. **What distinguishes Extra Trees from a random forest?** Extra Trees samples candidate cut points at random. A random forest optimizes splits across selected inputs and typically bootstraps the rows.
24. **Why standardize before KNN or SVM?** Their distances or kernels depend on feature scale. A high-variance input can dominate the similarity calculation.
25. **How does boosting learn?** Later trees reduce the objective's remaining error using gradient information. The project compares XGBoost, LightGBM and CatBoost.
26. **Why ordinal prediction?** Eight counts have an order. Seven cumulative classifiers model crossing successive count thresholds. Enforcing nonincreasing scores avoids contradictory decisions.
27. **What happens to a regression estimate of 7.8?** It remains 7.8 in the raw CSV field and continuous metrics. The displayed count rounds then clips to seven.
28. **What does the CNN learn?** Short temporal kernels process real sequences and pool over time. This lets the network learn local variations from measurements.
29. **How do recurrent and temporal convolutional models differ?** LSTM and GRU maintain gated states. TCN uses causal dilated convolutions and residual paths. CNN-LSTM feeds local convolutional features into a recurrent layer.
30. **What is the Transformer input?** Each of 48 real time samples has a channel vector projected to 32 dimensions. Learned positions retain temporal order. Four attention heads combine information between samples.
31. **How does the dual model fuse inputs?** One encoder processes four RSSI channels and the other processes 36 CSI channels. Their pooled embeddings are concatenated for the eight-class head.
32. **What is data leakage?** Information available only in a test recording influences training. Examples include fitting PCA before splitting or putting overlapping windows from a recording on both sides of a split.
33. **How does leave-one-room-out address leakage?** A complete room is reserved for final scoring. Both training rooms supply the only inputs for tuning and refitting. Repeat with each room held out.
34. **How is a stopping epoch selected?** Monitor cross entropy on one inner room. Stop after four epochs without improvement. The extended profile averages epoch choices from both inner directions, then refits on both rooms.
35. **Why can training loss fall while test error rises?** One training room contains stable patterns that identify a recording. A model can learn those patterns and fail when the multipath geometry changes.
36. **Why distinguish chronological testing?** It shares the room and recording. Hybrid Extra Trees achieved 0.612 MAE there and 1.292 across rooms. A time gap prevents shared packets but cannot remove shared geometry.
37. **How should MAE and exact accuracy be read together?** MAE weights a miss by its distance. Exact accuracy treats a one-person and a five-person miss equally. Within-one accuracy adds a practical tolerance.
38. **What does an importance score establish?** Permutation importance measures sensitivity to shuffling. Tree importance tracks impurity reductions. SHAP allocates model output relative to a reference. Correlation and sampling bias affect all three.

## Operating the application

39. **How does replay avoid using the answer?** The server uses room and recording to select measurements and a compatible held-out artifact. Only X or seq reaches predict. Actual count is read separately for scoring and display. The browser receives results by SSE.
40. **How would you support another radio?** Start with a consented lab protocol and a new Source adapter. Verify clocks, IQ scaling and group mappings. Collect repeated labeled recordings from several rooms, retrain and keep independent environments for acceptance testing.
