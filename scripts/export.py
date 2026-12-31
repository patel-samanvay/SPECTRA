import hashlib
import sys
import zipfile
from pathlib import Path


def paths(patterns):
    return sorted(
        {
            p
            for pattern in patterns
            for p in Path(".").glob(pattern)
            if p.is_file() and not p.is_symlink()
        }
    )


def package():
    out = Path("releases")
    out.mkdir(exist_ok=True)
    bundles = {
        "Source": paths(
            [
                "*.md",
                "*.bat",
                "requirements*.txt",
                ".gitignore",
                "src/*.py",
                "tests/*.py",
                "scripts/*.py",
                "scripts/*.json",
                "backend/*.py",
                "frontend/*.tsx",
                "frontend/*.json",
                "frontend/*.css",
                "frontend/*.mjs",
                "frontend/index.html",
                "frontend/public/icon.svg",
            ]
        ),
        "Results": paths(
            [
                "results/*.json",
                "results/*.csv",
                "results/runs/*.csv",
                "results/runs/*.json",
                "results/confusion/*.csv",
                "results/figures/*",
                "results/screenshots/*.png",
                "experiments/failure*.json",
                "RESULTS.md",
                "KNOWN_ISSUES.md",
                "EXPERIMENT_LOG.md",
                "DATASET_GUIDE.md",
                "README.md",
            ]
        ),
        "Models": paths(
            [
                "models/*.joblib",
                "models/*.pt",
                "models/*.json",
                "MODEL_GUIDE.md",
                "README.md",
                "requirements*.txt",
            ]
        ),
    }
    sums = []
    for name, files in bundles.items():
        target = out / f"SPECTRA-{name}.zip"
        tmp = target.with_suffix(".partial")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in files:
                z.write(p, p.as_posix())
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None
            assert not any(
                p.startswith("data/") or "node_modules" in p or p.endswith(".zip")
                for p in z.namelist()
            )
        tmp.replace(target)
        with target.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        sums.append(f"{h}  {target.name}")
        print(name, len(files), target.stat().st_size, flush=True)
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="ascii")


if __name__ == "__main__":
    if "--package-only" not in sys.argv:
        from scripts.verify import verify_all
        from src.analysis import inventory, summarize
        from src.dictionary import write_dictionary
        from src.report import FIG, plots, signal_plots, table

        write_dictionary()
        verify_all()
        runs = inventory()
        if (
            any(
                r["config"]["profile"] == "full" and r["config"]["strategy"] == "chrono"
                for r in runs
            )
            and Path("results/importance.json").exists()
        ):
            FIG.mkdir(exist_ok=True)
            df, s = table(runs)
            signal_plots()
            plots(runs, df, s)
        else:
            import pandas as pd

            pd.DataFrame(summarize(runs)).to_csv("results/comparison.csv", index=False)
    package()
