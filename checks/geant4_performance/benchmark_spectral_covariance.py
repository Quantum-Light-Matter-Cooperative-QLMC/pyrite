"""Bounded CPU comparison of fine-bin covariance collection strategies."""

import json
import platform
import time
import tracemalloc

import numpy as np
import scipy
from scipy import sparse

PRIMARIES = 8192
BINS = 256
BATCH = 1024
REPEATS = 5
SEED = 1665
OCCUPANCIES = (0.004, 0.1)


def _dense(rows):
    mean = rows.mean(axis=0)
    scatter = np.zeros((rows.shape[1], rows.shape[1]))
    for offset in range(0, len(rows), BATCH):
        centered = rows[offset : offset + BATCH] - mean
        scatter += centered.T @ centered
    return scatter


def _sparse(rows):
    matrix = sparse.csr_matrix(rows)
    total = np.asarray(matrix.sum(axis=0)).ravel()
    return (matrix.T @ matrix).toarray() - np.outer(total, total) / len(rows)


def _diagonal_batches(rows):
    mean = rows.mean(axis=0)
    diagonal = np.zeros(rows.shape[1])
    batch_means = []
    for offset in range(0, len(rows), BATCH):
        block = rows[offset : offset + BATCH]
        diagonal += np.square(block - mean).sum(axis=0)
        batch_means.append(block.mean(axis=0))
    return diagonal, np.asarray(batch_means)


def _measure(methods, rows):
    result = {}
    for name, method in methods.items():
        method(rows)
        result[name] = dict(seconds=[], temporary_peak_bytes=[])
    # Rotate execution order on the same warmed input.
    order = list(methods)
    for i in range(REPEATS):
        for name in order[i % len(order) :] + order[: i % len(order)]:
            method = methods[name]
            start = time.perf_counter()
            method(rows)
            result[name]["seconds"].append(time.perf_counter() - start)
            tracemalloc.start()
            method(rows)
            result[name]["temporary_peak_bytes"].append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
    return result


def main():
    rng = np.random.default_rng(SEED)
    results = []
    methods = dict(dense_batches=_dense, sparse_gram=_sparse, diagonal_batches=_diagonal_batches)
    for occupancy in OCCUPANCIES:
        active = rng.random((PRIMARIES, BINS)) < occupancy
        rows = active * rng.exponential(size=(PRIMARIES, 1))
        dense, sparse_cov = _dense(rows), _sparse(rows)
        diagonal, batches = _diagonal_batches(rows)
        np.testing.assert_allclose(sparse_cov, dense, atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(diagonal, dense.diagonal(), atol=1e-10, rtol=1e-12)
        results.append(
            dict(
                occupancy=float(active.mean()),
                zero_primaries=int((~active.any(axis=1)).sum()),
                dense_scatter_bytes=dense.nbytes,
                diagonal_and_batch_bytes=diagonal.nbytes + batches.nbytes,
                measurements=_measure(methods, rows),
            )
        )
    print(
        json.dumps(
            dict(
                platform=platform.machine(),
                numpy=np.__version__,
                scipy=scipy.__version__,
                primaries=PRIMARIES,
                bins=BINS,
                batch_size=BATCH,
                repeats=REPEATS,
                seed=SEED,
                results=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
