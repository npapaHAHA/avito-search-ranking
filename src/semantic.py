import gc
import sys
import time
from collections import defaultdict

import numpy as np
import polars as pl
from features import C, W, data


def build(day):
    ts = time.time()
    ids = pl.read_parquet(W / f"ruids{day}.parquet")
    Q = pl.read_parquet(W / f"ruq{day}.parquet")["query"]
    query_idx = {q: i for i, q in enumerate(Q)}
    vectors = np.load(W / f"ruvec{day}.npy", mmap_mode="r")
    allq = vectors[: len(Q), 0].astype("f")
    d = data(day).select("idx", "g", "q", "h", "uc", "ui", "lp", "pctr")
    other = defaultdict(set)
    for h, q in d.filter(C("uc") > 0).select("h", "q").unique().iter_rows():
        other[h].add(query_idx[q])
    d = d.filter(C("idx").is_in(ids["idx"].implode()))
    assert ids["idx"].equals(d["idx"])
    qids = ids["qid"].to_numpy()
    tids = ids["tid"].to_numpy()
    g = d["g"].to_numpy()
    edges = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1, len(g)]
    users = d["h"].to_numpy()
    viewed = d["ui"].fill_null(0).to_numpy() > 0
    prices = d["lp"].to_numpy()
    prob = d["pctr"].to_numpy()
    cols = "ru_cos ru_tok ru_center ru_near ru_nbprice ru_nbctr ru_nbabs ru_nblow ru_neighbor ru_pricefit ru_seen ru_alt ru_weighted ru_altdiff ru_focus ru_confidence".split()
    out = np.full((len(d), len(cols)), np.nan, dtype="f")
    for s, e in zip(edges[:-1], edges[1:]):
        if e == s:
            continue
        qi = qids[s]
        b = vectors[tids[s:e]].astype("f")
        tt = np.ascontiguousarray(b[:, 0])
        cos = tt @ allq[qi]
        tok = b[:, 1] @ vectors[qi, 1].astype("f")
        z = out[s:e]
        z[:, 0], z[:, 1] = cos, tok
        p = prices[s:e]
        ctr = prob[s:e]
        pair = tt @ tt.T
        if viewed[s:e].any():
            z[:, 10] = pair[:, viewed[s:e]].max(1)
        if e - s > 1:
            z[:, 2] = (pair.sum(1) - 1) / (e - s - 1)
            np.fill_diagonal(pair, -10.0)
            z[:, 3] = pair.max(1)
            weight = np.exp(12 * (pair - z[:, 3:4]))
            weight /= weight.sum(1, keepdims=True)
            z[:, 4] = p - weight @ p
            z[:, 5] = (ctr + 0.001) / (weight @ ctr + 0.001)
            z[:, 6] = np.abs(z[:, 4])
            z[:, 7] = (weight * (p[None, :] < p[:, None])).sum(1)
            z[:, 8] = cos - weight @ cos
        matches = np.exp(10 * (cos - cos.max()))
        z[:, 9] = abs(p - (p @ matches) / matches.sum())
        for h in np.unique(users[s:e]):
            if h not in other or len(other[h]) <= 1:
                continue
            alts = sorted(other[h] - {int(qi)})
            if not alts:
                continue
            aa = allq[alts]
            x = aa @ allq[qi]
            w = np.exp(5 * (x - x.max()))
            mask = users[s:e] == h
            sims = tt[mask] @ aa.T
            z[mask, 11] = sims.max(1)
            z[mask, 12] = (sims @ w) / w.sum()
            z[mask, 13] = z[mask, 12] - cos[mask]
            z[mask, 14] = (sims - cos[mask, None] * x[None, :]).max(1)
            z[mask, 15] = x.max()
    f = pl.DataFrame(out, schema=cols, orient="row").hstack(d.select("idx", "g", "pctr", "lp"))
    f = f.with_columns(
        [C(c).mean().over("g").alias(c + "_mean") for c in ["ru_cos", "ru_tok", "ru_center"]]
        + [C(c).std().over("g").alias(c + "_std") for c in ["ru_cos", "ru_tok"]]
        + [
            C(c).rank("average", descending=True).over("g").alias(c + "_rank")
            for c in ["ru_cos", "ru_tok", "ru_center", "ru_weighted", "ru_focus", "ru_seen"]
        ]
        + [
            (C(c) - C(c).max().over("g")).alias(c + "_gap")
            for c in ["ru_cos", "ru_tok", "ru_weighted"]
        ]
        + [
            (C(c) - C(c).mean().over("g")).alias(c + "_delta")
            for c in ["ru_cos", "ru_tok", "ru_center", "ru_alt", "ru_focus"]
        ]
    )
    f = f.with_columns(
        ((C("ru_cos_delta")) / (0.01 + C("ru_cos_std"))).alias("ru_z"),
        ((C("ru_tok_delta")) / (0.01 + C("ru_tok_std"))).alias("ru_tokz"),
        (C("ru_cos_delta") - C("ru_center_delta")).alias("ru_specific"),
        (C("ru_tok") - C("ru_cos")).alias("ru_diff"),
        (C("pctr") * (C("ru_cos") * 1.6).exp()).rank(descending=True).over("g").alias("ru_prank"),
        (C("pctr") * (C("ru_tok") * 1.6).exp()).rank(descending=True).over("g").alias("ru_trank"),
    )
    f = f.select("idx", pl.exclude("idx", "g", "pctr", "lp").cast(pl.Float32))
    f.write_parquet(W / f"bert{day}.parquet")
    print("Semantic", day, f.shape, round(time.time() - ts, 1), flush=True)


if __name__ == "__main__":
    for day in [int(d) for d in sys.argv[1:]] or [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]:
        build(day)
        gc.collect()
