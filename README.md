# SPECTRA

**Signal Processing and Environmental Classification Through Radio Analysis**

Estimate aggregate occupancy from recorded Intel 5300 Wi-Fi measurements. Explore RSSI and CSI, replay a held-out recording, compare models and export local results. The supported count range is 0–7. Live capture is disabled. Use only authorized research data.

## Streamlit results demo

Choose a held-out room, recorded occupancy and model to replay saved estimates. The demo compares 152 configurations and includes 333,505 window predictions. It does not read raw recordings, load model weights, train models or connect to the local API.

Run these commands from the repository root in a fresh Python 3.12 or 3.13 environment.

```sh
python -m pip install -r demo/requirements.txt
python -m streamlit run demo/streamlit_app.py
```

For Streamlit Community Cloud, select branch `main`, entrypoint `demo/streamlit_app.py` and Python 3.12. The app uses the dependencies in `demo/requirements.txt` and the bundled `demo/predictions.json.gz`. To refresh that file after restoring the benchmark results, run `python demo/prepare.py` locally and review the export before publishing.

## Start on Windows

**Restoring from GitHub** — Clone this repository, then get the model and result ZIPs from [the v1.0.0 release](https://github.com/patel-samanvay/SPECTRA/releases/tag/v1.0.0). Check the SHA-256 values and extract both at the repository root. Download the [original RadioPoints ZIP](https://github.com/RadioPoints/Device-free_RF_Human_Sensing_Datasets/archive/refs/heads/master.zip) separately and keep its original name. Run `setup.bat`, `process_dataset.bat` and `run.bat` in order. The clone already contains the source, so you can skip the source ZIP.

Double-click **run.bat** or run `.\run.bat` from PowerShell. If the environment or frontend build is missing, the launcher calls setup to rebuild it. Open [the local dashboard](http://127.0.0.1:8766/) if the browser does not open. Ctrl+C stops the server in its console. Choose **Occupancy estimation**, select a recording and a model, then press Play. The model receives measurements only. The recorded count is displayed separately.

For a fresh installation use 64-bit Python 3.13, Node.js 22.12+ with npm and optionally uv. Put `Device-free_RF_Human_Sensing_Datasets-master.zip` beside this README. If restoring this release, extract all three trusted archives into the same directory, preserving paths. The original recordings must be supplied separately. Internet access is needed to install dependencies. Dashboard assets and processing work offline after setup.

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

Setup selects the cu128 lock when nvidia-smi is present. For CPU-only installation set `$env:SPECTRA_CPU='1'` before setup. The prepared .venv is CUDA-capable. The separate .cpu environment was used for the standard benchmark. Both environments are excluded from distribution. On another platform use the platform-appropriate PyTorch build. Tested on Windows 11, Python 3.13.7, Node 26.7.0. The frontend uses local CSS and ECharts. No paid services or hardware interfaces are required.

## Linux shell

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

## What the results mean

The standard two-second CSI linear model averaged **1.141 people MAE** and **29.7% exact accuracy** across held-out rooms. The broader exploratory comparisons include longer windows. These are correlated measurements in three environments. Generalization to an unrelated room or radio is unknown. Read [RESULTS](RESULTS.md) and [KNOWN_ISSUES](KNOWN_ISSUES.md) before interpreting rankings.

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
