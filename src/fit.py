from pathlib import Path

import numpy as np
import polars as pl

W = Path("work")
discount = np.zeros(105)
discount[:10] = 1 / np.log2(2 + np.arange(10))


class Groups:
    def __init__(self, df):
        self.idx = df["idx"].to_numpy()
        self.start = np.r_[0, np.flatnonzero(np.diff(df["g"].to_numpy())) + 1]
        self.size = np.diff(np.r_[self.start, len(df)])
        self.g = np.repeat(np.arange(len(self.start), dtype=np.int32), self.size)
        self.pos = np.arange(len(df)) - self.start[self.g]
        self.y = df["target"].to_numpy().astype("f")
        if self.y.min() >= 0:
            self.ideal = self.dcg(self.y)
            assert self.ideal.min() > 0
            self.weight = self.y / self.ideal[self.g]
            self.total = np.add.reduceat(self.weight, self.start)[self.g]
            self.ny = np.add.reduceat(self.y, self.start)[self.g]

    def dcg(self, p):
        order = np.lexsort((-p, self.g))
        return np.add.reduceat(self.y[order] * discount[self.pos], self.start)

    def score(self, p):
        return self.dcg(p) / self.ideal

    def softmax(self, p):
        ep = np.exp(p - np.maximum.reduceat(p, self.start)[self.g])
        return ep / np.add.reduceat(ep, self.start)[self.g]

    def grad(self, p, d):
        q = self.softmax(p)
        return self.total * q - self.weight, np.maximum(self.total * q * (1 - q), 0.00001)


def load(days, extras=(), subset=None):
    frames = []
    for day in days:
        d = pl.read_parquet(W / f"base{day}.parquet").with_columns(
            (pl.col("g") + day * 100000).alias("g")
        )
        for extra in extras:
            a = pl.read_parquet(W / f"{extra}{day}.parquet")
            assert a["idx"].equals(d["idx"])
            d = d.hstack(a.drop("idx"))
        if subset:
            d = d.select(["idx", "g", "target"] + subset)
        frames.append(d)
    f = pl.concat(frames)
    meta = Groups(f)
    f = f.drop("idx", "target", "g")
    X = f.to_numpy(order="c")
    X[~np.isfinite(X)] = np.nan
    return X, meta, f.columns


def report(t, p):
    score = t.score(p)
    return "%.7f (se %.5f)" % (score.mean(), score.std() / np.sqrt(len(score)))
