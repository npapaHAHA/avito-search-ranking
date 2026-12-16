import gc
import sys
import time

import polars as pl
from features import C, W, data


def paired(d):
    f = d.filter(pl.len().over("profile", "it") > 1).sort(["profile", "it", "age", "ch", "g"])
    f = f.with_columns(
        pl.struct("it", "profile").hash().alias("pairid"),
        (C("pctr").clip(0.0001, 0.99) / (1 - C("pctr"))).log().alias("lgit"),
    )
    f = f.with_columns(
        *[
            pl.when(C("pairid") == C("pairid").shift(s)).then(C(c).shift(s)).alias(p + c)
            for s, p in [(-1, "fn"), (1, "bp")]
            for c in ("g", "age", "s", "lgit", "pctr")
        ]
    )
    f = f.with_columns(
        (C("fns") != C("s")).alias("sx_cross"),
        (C("bps") != C("s")).alias("sx_oldcross"),
        (86400 * (C("fnage") - C("age"))).alias("sx_dt"),
        (C("fnlgit") - C("lgit")).alias("sx_dlog"),
        (C("lgit") - C("bplgit")).alias("sx_plog"),
        (C("fnpctr") - C("pctr")).alias("dp"),
        (C("fnpctr") - C("pctr")).abs().alias("da"),
        (C("pctr").cum_max(reverse=True).over("pairid") - C("pctr")).alias("sx_maxfuture"),
        (C("pctr") - C("pctr").cum_max().over("pairid")).alias("sx_maxpast"),
    )
    pair = ["g", "fng"]
    prev = ["g", "bpg"]
    f = f.with_columns(
        (C("sx_dlog") - C("sx_dlog").median().over(pair)).alias("res"),
        (C("sx_plog") - C("sx_plog").median().over(prev)).alias("res_prev"),
        (C("dp") - C("dp").median().over(pair)).alias("res_dp"),
        (C("dp").abs() > 0).mean().over(pair).alias("sx_shifts"),
        C("sx_dlog").count().over(pair).alias("sx_overlap"),
        C("fnpctr").alias("sx_fp"),
        C("dp").rank(descending=True).over(pair).alias("sx_p_rank"),
        C("da").rank(descending=True).over(pair).alias("sx_abs_rank"),
    )
    f = f.with_columns(
        (C("res") / (0.002 + C("res").abs().median().over(pair))).alias("sx_robust"),
        (C("res_prev") / (0.002 + C("res_prev").abs().median().over(prev))).alias("sx_previous"),
        (C("res_dp") / (0.0005 + C("res_dp").abs().median().over(pair))).alias("sx_probjump"),
        (C("da") / (0.0005 + C("da").sum().over(pair))).alias("sx_contribution"),
        ((C("res_dp") * C("pctr").sqrt()) / (0.0005 + C("res_dp").std().over(pair))).alias(
            "sx_weighted"
        ),
        (C("res") - C("res").max().over(pair)).alias("sx_frommax"),
    )
    return f.select("idx", pl.col("^sx_.*$"))


def build(day):
    ts = time.time()
    base = pl.read_parquet(W / f"base{day}.parquet", columns=["idx"])
    d = data(day).select(
        "idx", "g", "q", "s", "h", "uv", "uc", "ui", "ch", "ih", "it", "lp", "pr", "age", "pctr"
    )
    d = d.with_columns(pl.when(C("uc") > 0).then(C("h")).otherwise(C("s")).alias("profile"))
    extra = paired(d)
    prior = d.filter(C("ui") > 0).unique(["profile", "it"], keep="first", maintain_order=True)
    stats = prior.group_by("profile").agg(
        C("lp").median().alias("vlp"),
        C("lp").std().alias("vspread"),
        C("lp").sort_by("ih").first().alias("latest"),
        pl.len().alias("vcount"),
    )
    pages = (
        d.filter(C("ch").is_not_null())
        .group_by("g", "profile", maintain_order=True)
        .agg(C("ch").median().alias("t"), C("s").first(), C("pctr").mean().alias("pg"))
        .sort(["profile", "t", "g"])
    )
    pages = pages.with_columns(
        (3600 * (C("t").shift(-1).over("profile") - C("t"))).alias("sx_nexttime"),
        (3600 * (C("t") - C("t").shift(1).over("profile"))).alias("sx_lasttime"),
        (C("s") == C("s").shift(-1).over("profile")).alias("sx_same"),
        (C("pg") - C("pg").shift(-1).over("profile")).alias("sx_trend"),
        C("pg").rank(descending=True).over(["s", "profile"]).alias("sx_quality"),
        C("t").rank().over(["s", "profile"]).alias("sx_page"),
        C("t").rank(descending=True).over(["s", "profile"]).alias("sx_revpage"),
    ).select("g", "profile", pl.col("^sx_.*$"))
    d = d.filter(C("idx").is_in(base["idx"].implode()))
    d = d.join(extra, on="idx", how="left", maintain_order="left")
    d = d.join(pages, on=["g", "profile"], how="left", maintain_order="left")
    d = d.join(stats, on="profile", how="left", maintain_order="left")
    d = d.with_columns(
        (C("lp") - C("vlp")).alias("sx_price_delta"),
        (C("lp") - C("latest")).abs().alias("sx_latest_dist"),
        ((C("lp") - C("vlp")).abs() / (C("vspread").fill_null(0) + 0.25)).alias("sx_view_dist"),
        (C("sx_dlog").abs().max().over("g")).alias("sx_bigshift"),
        C("vcount").alias("sx_viewcount"),
        (C("pctr") * (C("pr").abs().fill_null(0) * (-0.32)).exp()).alias("personal"),
        (C("pctr") * ((C("lp") - C("vlp")).abs().fill_null(0) * (-0.48)).exp()).alias("seen_score"),
    )
    d = d.with_columns(
        C("sx_price_delta").abs().rank().over("g").alias("sx_viewrank"),
        C("personal").rank(descending=True).over("g").alias("sx_user_rank"),
        (C("personal") / (0.001 + C("personal").mean().over("g"))).alias("sx_user_ratio"),
        C("seen_score").rank(descending=True).over("g").alias("sx_hist_rank"),
        (C("seen_score") / (0.001 + C("seen_score").mean().over("g"))).alias("sx_hist_ratio"),
    )
    out = d.select("idx", pl.col("^sx_.*$").cast(pl.Float32))
    assert out["idx"].equals(base["idx"]) and out.width <= 36
    out.write_parquet(W / f"splus{day}.parquet")
    print(day, out.shape, round(time.time() - ts, 1), flush=True)


if __name__ == "__main__":
    for day in [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]:
        build(day)
        gc.collect()
