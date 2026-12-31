import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".mpl"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
