# Dataset and binary audit

The supplied RadioPoints archive is read without alteration. See [README](README.md) for the two requested citations and use terms. The audited SHA-256 is `0c2044405d22dea16170c0308b7f92895cc6ecaa449ef2fda923155b84cd211d`.

| Measurement | Recomputed value |
| --- | ---: |
| Rooms | 3 |
| Recordings A / B / C | 9 / 8 / 9 |
| Complete feedback records | 229,837 |
| Complete primary 3 RX × 2 TX records | 210,832 |
| Primary recordings | 24 |
| Supplementary recordings | A8, C8 |
| Incomplete trailing frames | 15 |
| Malformed complete frames / invalid permutations | 0 / 0 |
| Unavailable RSSI fields | 0 |
| Elapsed time range | 121.923–184.250 s |
| Mean packet rate range | 38.84–54.46 Hz |

All supplied preliminary counts agree. The README describes 0–7. Two additional files labeled 8p exist. The shared-class analysis excludes them. The recording filename is validated against a strict pattern. Each recording has one label, with no person positions or identity annotations.

## Decoder

A big-endian two-byte length covers the code and body. Code 187 indicates beamforming feedback. The next 20 bytes are little-endian. Offsets 0 and 4 hold the low timestamp and counter. Bytes 6–7 are reserved. RX, TX, RSSI A/B/C, signed noise, AGC and selector occupy offsets 8–15. Payload size and rate flags start at 16 and 18. For r receivers and t streams, require ceil(30 × (3 + 16rt) / 8) payload bytes.

At each group skip three bits and read signed real and imaginary bytes, least-significant bit first. TX varies fastest. Two-bit selector fields give destination RX indices. Invalid permutations retain raw order with a false flag and are excluded from analysis. Arrays named iq32 and iq31 end in two IQ components. Matching idx arrays map into the full packet metadata. Byte offsets allow reference checks against original extracted files. Unknown codes are skipped, malformed complete lengths are counted and truncated tails stop decoding.

The implementation was checked against the published [record reader](https://github.com/dhalperi/linux-80211n-csitool-supplementary/blob/master/matlab/read_bf_file.m) and [C decoder](https://github.com/dhalperi/linux-80211n-csitool-supplementary/blob/master/matlab/read_bfee.c). Tests include a known signed fixture and a separate scalar bit-cursor implementation on samples from A1, B3 and C4. MATLAB MEX was not executed.

## Timing and coverage

The low clock is unwrapped at 32 bits, interpreted as microseconds and rebased per recording. Counter differences are taken modulo 65,536. No forward counter gaps were found. This cannot establish that every transmitted packet arrived. B5 contains an interval of 15.424 s and C5 an interval of 0.546 s. Avoid interpolating across outages. The complete file-level evidence is in `results/audit.json`.

| Duration | Primary windows | Supplementary windows |
| --- | ---: | ---: |
| 0.5 s | 8,347 | 729 |
| 1 s | 4,190 | 364 |
| 2 s | 2,087 | 182 |
| 5 s | 827 | 72 |
| 10 s | 411 | 36 |

The primary two-second counts are 704 for A, 658 for B and 725 for C. Every comparison at a given duration uses aligned windows.
