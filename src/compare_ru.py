import numpy as np
import polars as pl


def uncertainty(results, n=5000):
    part = results.group_by("query", maintain_order=True).agg(pl.col("gain").sum(), pl.len())
    gain, count = part["gain"].to_numpy(), part["len"].to_numpy()
    rng = np.random.default_rng(42)
    boot = []
    for i in range(0, n, 100):
        sample = rng.integers(0, len(count), (100, len(count)))
        boot.append(gain[sample].sum(axis=1) / count[sample].sum(axis=1))
    return np.percentile(np.concatenate(boot), [2.5, 97.5])
