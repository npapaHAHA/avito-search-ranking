import sys
import time

import numpy as np
import polars as pl
from fit import W


def build(day):
    ts = time.time()
    df = pl.read_parquet(
        W / f"base{day}.parquet",
        columns=[
            "idx",
            "g",
            "pctr",
            "price",
            "age",
            "pr",
            "ui",
            "uc",
            "pldiff",
            "aldiff",
            "pmean",
            "pstd",
        ],
    )
    wp = pl.read_parquet(
        W / f"wplus{day}.parquet",
        columns=["idx", "wp_fuzzy", "wp_bm", "wp_next", "wp_prev", "wp_histprice", "wp_hist"],
    )
    ru = pl.read_parquet(W / f"bert{day}.parquet", columns=["idx", "ru_tok", "ru_cos"])
    assert df["idx"].equals(wp["idx"]) and df["idx"].equals(ru["idx"])
    spans = np.r_[0, np.flatnonzero(np.diff(df["g"].to_numpy())) + 1, len(df)]
    pr = df["pr"].to_numpy()
    pk = np.log1p(df["price"].to_numpy())
    old = np.log1p(df["age"].to_numpy())
    p = df["pctr"].to_numpy()
    lp = np.log(p + 0.008)
    rel = wp["wp_fuzzy"].to_numpy()
    bm = wp["wp_bm"].to_numpy()
    hist = wp["wp_histprice"].to_numpy()
    usr = np.nan_to_num(abs(pr), nan=0).clip(0, 4)
    seen = np.nan_to_num(hist, nan=0).clip(0, 3)
    words = np.log1p(
        wp["wp_next"].to_numpy() * 2 + wp["wp_prev"].to_numpy() + wp["wp_hist"].to_numpy() * 0.5
    )
    z = ru["ru_tok"].to_numpy() * 0.5 + ru["ru_cos"].to_numpy() * 0.5
    match = 0.55 * rel + 0.25 * bm + 0.2 * z
    prior = (
        1.35 * lp
        + 0.85 * match
        + 0.43 * words
        - 0.27 * usr
        - 0.4 * seen
        - 0.06 * old
        - 0.12 * np.clip(df["pldiff"].to_numpy(), -2, 2)
    )
    cols = "xp_costlow xp_costhigh xp_agehigh xp_pgap xp_psecond xp_rankcost xp_comp xp_frontier xp_rankage xp_localp xp_localprice xp_matchp xp_condres xp_resblur xp_similarprice xp_similarlow xp_itemcluster xp_profile xp_base xp_rank xp_hi xp_ratio xp_fresh xp_relgap".split()
    out = np.full((len(df), len(cols)), np.nan, dtype="f")
    for s, e in zip(spans[:-1], spans[1:]):
        if e - s <= 1:
            continue
        n = e - s
        v = out[s:e]
        cost = pk[s:e]
        age = old[s:e]
        score = lp[s:e]
        m = match[s:e]
        h = prior[s:e]
        dp = cost[:, None] - cost[None, :]
        da = age[:, None] - age[None, :]
        dc = score[:, None] - score[None, :]
        dm = m[:, None] - m[None, :]
        v[:, 0] = np.where(dp > 0.00001, dp, 12.0).min(1)
        v[:, 1] = np.where(dp < -0.00001, -dp, 12.0).min(1)
        v[:, 2] = np.where(da < -0.00001, -da, 12.0).min(1)
        v[:, 3] = np.where(dc > 0.00001, dc, 6.0).min(1)
        v[:, 4] = score - np.partition(score, -2)[-2]
        v[:, 5] = ((dp >= 0) & (dc < 0)).sum(1)
        v[:, 6] = ((dp >= -0.08) & (dc < 0) & (dm <= 0.05) & (da > -0.35)).sum(1)
        v[:, 7] = ((dc > 0) & (dp < 0) & (dm >= 0)).sum(1) / n
        v[:, 8] = ((da >= 0) & (dc < 0)).sum(1)
        w = np.exp(-np.abs(dp) * 2.5 - np.abs(dm) * 1.5)
        v[:, 9] = score - w @ score / w.sum(1)
        v[:, 10] = cost - w @ cost / w.sum(1)
        w = np.exp(-np.abs(dm) * 6)
        v[:, 11] = score - w @ score / w.sum(1)
        X = np.stack(
            [cost - cost.mean(), age - age.mean(), 2 * (m - m.mean()), usr[s:e] - usr[s:e].mean()],
            axis=1,
        ).clip(-3, 3)
        beta = np.linalg.solve(
            X.T @ X + np.eye(X.shape[1], dtype="f") * (0.07 * n), (score - score.mean()) @ X
        )
        v[:, 12] = score - score.mean() - X @ beta
        v[:, 13] = v[:, 12] + 0.15 * X[:, 2] - 0.09 * X[:, 0] - 0.06 * X[:, 1]
        w = np.exp((m - m.max()) * 4 + (score - score.max()))
        v[:, 14] = cost - (cost @ w) / w.sum()
        v[:, 15] = ((dp >= 0) & (dm <= 0.05)).sum(1) / n
        v[:, 16] = (abs(dp) < 0.12).sum(1) / n
        v[:, 17] = np.exp(-2 * usr[s:e]) + np.exp(-2 * seen[s:e])
        v[:, 18] = h - h.mean()
        v[:, 19] = (h[:, None] < h[None, :]).sum(1)
        v[:, 20] = h - h.max()
        v[:, 21] = v[:, 18] / (0.01 + h.std())
        v[:, 22] = score - score.mean() - 0.12 * (age - age.mean())
        v[:, 23] = m - m.mean()
    pl.DataFrame(out, schema=cols, orient="row").hstack(df.select("idx")).write_parquet(
        W / f"xplus{day}.parquet"
    )
    print("Price comparisons", day, len(df), round(time.time() - ts, 1), flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]:
        build(int(s))
