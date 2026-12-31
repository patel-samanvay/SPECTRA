# SPECTRA · Counting people with Wi-Fi

[**Open the interactive Streamlit demo**](https://spectra-wifi.streamlit.app/) · [View the full benchmark](RESULTS.md) · [Download models and results](https://github.com/patel-samanvay/SPECTRA/releases/tag/v1.0.0)

**Signal Processing and Environmental Classification Through Radio Analysis**

How well can a model estimate the number of people in a room it has never seen? SPECTRA tests that question on Wi-Fi measurements from three rooms, each recorded at occupancies from zero to seven people. Models train on two rooms and predict the count in the third. Each room takes a turn as the test room.

## Try the interactive demo

Open [spectra-wifi.streamlit.app](https://spectra-wifi.streamlit.app/) in a browser. On a narrow screen, expand the sidebar to see the recording and experiment controls.

1. Select **Room C** and **3** people. This selects a recording with a known count. The model never receives that count as an input.
2. Choose **Hybrid** and a **2 s** window. Press **Play** or drag the window slider. The dashed line shows the recorded count and the solid line shows the model's estimates.
3. Switch rooms while keeping the model fixed. Compare the MAE bars across rooms, then use **Compare models** to filter the table and download a CSV.

The viewer replays **333,505 saved predictions across 152 configurations**. Many models use the same recordings, so this total counts predictions across experiments. The app runs without live sensors, raw recordings, model weights, a training service or a separate API.

## What the experiments showed

For the standard two-second experiments, linear regression on channel state information (CSI) gave the lowest average count error. Adding received signal strength (RSSI) did not improve that result. The table shows the lowest mean absolute error (MAE) for each signal in this comparison, plus a baseline that predicts the training mean.

| Signal | Model | MAE in people ↓ | Exact count | Within one person |
| --- | --- | ---: | ---: | ---: |
| Baseline | Training mean | 1.986 | 13.0% | 37.4% |
| RSSI | Random forest regression | 1.249 | 25.1% | 63.5% |
| CSI | Linear regression | **1.141** | 29.7% | 69.1% |
| Hybrid | Random forest regression | 1.224 | 27.4% | 66.4% |

Each room has equal weight. For example, an estimate of 4 when the recorded count is 3 contributes an absolute error of 1. It counts toward “within one person” and misses “exact count.”

Across the wider set of experiments, hybrid Extra Trees regression with ten-second windows reached **1.030 MAE**. The longer window trades faster updates for more signal history. The same three rooms were used to compare many configurations, and adjacent windows are correlated. These results are exploratory. Performance in a new building remains unknown.

## Run the viewer locally

Run these commands from the repository root in a fresh Python 3.12 or 3.13 environment.

```sh
python -m pip install -r demo/requirements.txt
python -m streamlit run demo/streamlit_app.py
```

Streamlit Community Cloud runs [demo/streamlit_app.py](demo/streamlit_app.py) from `main` on Python 3.12. The app uses [demo/requirements.txt](demo/requirements.txt) and the bundled `demo/predictions.json.gz`. To refresh that file after restoring the benchmark results, run `python demo/prepare.py` locally and review the export before publishing.

## Restore the full offline project on Windows

```powershell
git clone https://github.com/patel-samanvay/SPECTRA.git
cd SPECTRA
```

**Restoring from GitHub** — Clone this repository, then get the model and result ZIPs from [the v1.0.0 release](https://github.com/patel-samanvay/SPECTRA/releases/tag/v1.0.0). Check the SHA-256 values and extract both at the repository root. Download the [original RadioPoints ZIP](https://github.com/RadioPoints/Device-free_RF_Human_Sensing_Datasets/archive/refs/heads/master.zip) separately and keep its original name. Run `setup.bat`, `process_dataset.bat` and `run.bat` in order. The clone already contains the source, so you can skip the source ZIP.

Double-click **run.bat** or run `.\run.bat` from PowerShell. If the environment or frontend build is missing, the launcher calls setup to rebuild it. Open [the local dashboard](http://127.0.0.1:8766/) if the browser does not open. Ctrl+C stops the server in its console. Choose **Occupancy estimation**, select a recording and a model, then press Play. The model receives measurements only. The recorded count is displayed separately.

For a fresh installation use 64-bit Python 3.13, Node.js 22.12+ with npm and optionally uv. Put `Device-free_RF_Human_Sensing_Datasets-master.zip` beside this README. If starting without a Git clone, extract the source archive as well, preserving paths. The original recordings must be supplied separately. Internet access is needed to install dependencies. Dashboard assets and processing work offline after setup.

| Windows command | Purpose |
| --- | --- |
| `.\setup.bat` | Create .venv, install locked packages, build the React UI |
| `.\process_dataset.bat` | Verify and extract the ZIP, decode packets and cache five window sizes |
| `.\train_quick.bat` | Baselines and a short CNN run |
| `.\train_standard.bat` | Include quick, classical and neural benchmarks, importance and perturbation runs |
| `.\train_full.bat` | Include standard, duration and feature comparisons, chronological splits, longer training and figures |
| `.\run.bat` | Serve the app. Missing data trigger processing. Missing model artifacts trigger quick training |
| `.\run_tests.bat` | Pytest, Vitest, production build and headless Edge test on port 8778 |
| `.\export_results.bat` | Recheck predictions and create the three ZIPs and SHA-256 manifest |

Setup selects the cu128 lock when nvidia-smi is present. For CPU-only installation set `$env:SPECTRA_CPU='1'` before setup. The standard benchmark used a separate CPU environment. Local environments are excluded from distribution. On another platform use the platform-appropriate PyTorch build. Tested on Windows 11, Python 3.13.7, Node 26.7.0. The frontend uses local CSS and ECharts. No paid services or hardware interfaces are required.

## Full CPU workflow on Linux

The following is the portable CPU workflow for x86-64. Linux was not run on this Windows host. The browser test needs Chrome when using the channel below.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
npm --prefix frontend ci
npm --prefix frontend run build
python -m src.records
python -m src.signals 2 .5 1 5 10
python -m src.dictionary
python -m src.train quick
python -m src.train standard
python -m src.train full
python -m src.analysis
python -m src.report
python -m pytest -q tests
npm --prefix frontend test
SPECTRA_BROWSER=chrome python -m scripts.browser_test
python -m scripts.export
python -m scripts.serve
```

Use `python -m src.train scripts/cuda.json` for the additional seed-17 hybrid CNN. Device selection is automatic. `python -m scripts.verify` independently checks the delivered predictions using the local models. `python -m src.train standard --force` intentionally replaces that profile's matching artifacts. The default reuses complete matching folds. Back up work before changing model or feature code and use a fresh output directory for a new version.

## Technical guides

- [Measured results](RESULTS.md) and [known limitations](KNOWN_ISSUES.md)
- [Architecture and API](ARCHITECTURE.md)
- [Dataset and audit](DATASET_GUIDE.md)
- [Signal and feature definitions](SIGNAL_PROCESSING.md)
- [Models and evaluation](MODEL_GUIDE.md)
- [Interview guide](INTERVIEW_GUIDE.md)

## Data attribution

[RadioPoints Device-free RF Human Sensing Datasets](https://github.com/RadioPoints/Device-free_RF_Human_Sensing_Datasets) supplies WiFi-CrowdCounting. The supplied README requests non-commercial research use and acknowledgement of both works below. The archive also includes GPLv3 text. The parser preserves these files locally under data/extracted. Obtain clarification from the authors before redistribution or other uses.

1. Simone Di Domenico, Giovanni Pecoraro, Ernestina Cianca and Mauro De Sanctis. “Trained-Once Device-Free Crowd Counting and Occupancy Estimation Using WiFi: A Doppler Spectrum Based Approach.” WiMob 2016. [DOI](https://doi.org/10.1109/WiMOB.2016.7763227).
2. Simone Di Domenico, Mauro De Sanctis, Ernestina Cianca and Giuseppe Bianchi. “A Trained-once Crowd Counting Method Using Differential WiFi Channel State Information.” WPA 2016. [DOI](https://doi.org/10.1145/2935651.2935657).

The decoder follows Daniel Halperin's [Intel 5300 CSI Tool supplementary MATLAB and C formats](https://github.com/dhalperi/linux-80211n-csitool-supplementary/tree/master/matlab). No original recording or feature matrix is included in the ZIP releases.
