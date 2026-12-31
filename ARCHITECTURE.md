# Architecture

A single FastAPI process serves a compiled React and TypeScript application. There is no separate development server in the normal launch. The dashboard consumes JSON, downloads and server-sent events over loopback. Benchmarks can run entirely from the command line.

## Data flow

1. `src.records` CRC-checks the original ZIP, reads allowlisted entries, validates frames and stores raw headers, IQ, antenna order validity, dBm values and gain in `data/processed/<key>.npz`. The key is a room letter followed by the count. `results/audit.json` records the source SHA and integrity statistics.
2. `src.signals` loads the eligible packet indices. It generates independent windows, tabular X and 48-step seq arrays alongside separate metadata. `src.dictionary` writes the column definitions to `results/features.csv`. Caches include the source fingerprint.
3. `src.metrics` establishes each fold. `src.classical` and `src.neural` perform training. `src.train` orchestrates model serialization, reload verification, evaluation and timing. It hashes the effective configuration, dataset fingerprint and version to form the group ID. A suffix identifies the test room.
4. Each completed fold has a CSV and JSON in `results/runs`, a joblib or PT model and matching JSON in `models`. The JSON registry contains metrics, provenance, input layout, training rooms and settings. App submissions get a separate replicate ID. Failures and worker logs live in `experiments`. Completed epochs have resumable optimizer and scheduler state in `experiments/checkpoints` while training. Best and refit snapshots remain separate.
5. `src.analysis` produces SHAP, permutation, robustness and supplementary results. `src.report` rebuilds comparison tables, confusion matrices and plots. `scripts.verify` reloads each locally trusted model to check the CSVs. `scripts.export` packages allowlisted paths. The app reads fold records directly, while bulk CSVs and archives are snapshots refreshed by export.
6. `src.replay.Session` chooses a held-out artifact, derives boundaries from the selected recording and recomputes features before prediction. SSE waits for the window end at the selected speed. Pausing closes the connection. Resume starts at the next unconsumed window. Seeking estimates the selected window immediately and resets history.

## Local API

Interactive schema at [localhost docs](http://127.0.0.1:8766/docs). Routes use the `/api` prefix.

| Paths | Behavior |
| --- | --- |
| dataset, recordings/{key}, features | Audit, recording metadata, feature layout and sample |
| signals/{key} | Bounded raw and processed signals, heatmap and spectrum. Parameters include rx, tx, sc, method, size, start and span |
| models, evaluation/{run}, explain | Registry and aggregate comparisons, individual results, attributions |
| POST jobs, POST jobs/cancel | Validated configuration starts one background Python process or cancels the current process |
| GET jobs, jobs/events | State and rolling log, SSE updates while active |
| predict/{group}/{key}/{index}, replay/{group}/{key} | Window inference and timestamp-paced SSE with index and speed |
| files, export?file=..., figure/{name} | List, download or preview allowlisted outputs |

Only fixed modules are launched by the worker. There is no model upload, command-entry field, file browser outside the allowlist or live network capture. Keep the local workspace trusted. Joblib permits executable serialization and an adjacent digest detects accidental changes only. Do not replace files with untrusted artifacts. Use one server worker and avoid simultaneous CLI writes to active jobs.

## Extending inputs

`src.sources.Source.read()` returns seconds, four RSSI channels in dBm, amplitudes shaped N × 30 × 3 × 2 and optional scaling gain represented as an N-vector. CSVRecordingSource accepts a header followed by 185 finite numeric columns ordered as time, A/B/C/aggregate, then 180 nonnegative amplitudes with TX varying fastest. It rebases increasing seconds and supplies unity gain. Use raw or filtered processing on these files. SyntheticTestSource is deterministic test input. Both adapters are Python interfaces. The dashboard uses the audited Intel recordings. FutureESP32Source intentionally raises an error. A laboratory extension requires consent, packet format validation, new timing and antenna calibration, labeled training and independent evaluation on that hardware.
