"""Inspect the sample used by algorithm="auto" without building an MST."""
import argparse

import numpy as np

from fast_hdbscan._mst_selection import CUTOFF, ProbeResult, probe_mst, recommend_mst

__all__ = ["CUTOFF", "ProbeResult", "probe_mst", "recommend_mst"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", help="Dense Euclidean feature matrix in NPY format")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    x = np.load(args.matrix, mmap_mode="r")
    print("Sample recommendation", recommend_mst(x, seed=args.seed) or "uncertain")
    print("Full probe", probe_mst(x, seed=args.seed, early_exit=False))


if __name__ == "__main__":
    main()
