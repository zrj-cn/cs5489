"""Experiment analysis for the report: data exploration, probes, figures.

Needs scikit-learn and matplotlib (track_b/requirements-analysis.txt) but no torch;
everything reads the caches written by `python -m trackb ...`.
"""
import os

# scikit-learn grid searches run in parallel worker processes; multi-threaded
# BLAS inside each worker oversubscribes the CPU (and here shares it with GPU
# scoring jobs), which made a seconds-long search take tens of minutes.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
