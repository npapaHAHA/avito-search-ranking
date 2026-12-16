import gc
import time
from pathlib import Path

import polars as pl

W = Path("work")
C = pl.col


def prepare(which):
    infile = W / (which + ".csv.gz")
    df = pl.read_csv(
        infile,
        infer_schema_length=10000,
        low_memory=True,
        schema_overrides={
            "price": pl.Float32,
            "item_age_days": pl.Float32,
            "user_logcat_median_view_price_7d": pl.Float32,
        },
    )
    df = df.with_columns(pl.col(pl.Int64).cast(pl.Int32), pl.col(pl.Float64).cast(pl.Float32))
    df.write_parquet(W / (which + ".parquet"))


def data(day):
    which = "test" if day >= 8 else "train"
    path = W / (which + ".parquet")
    if not path.exists():
        prepare(which)
    d = pl.scan_parquet(path).with_row_index("idx").filter(C("day") == day).collect()
    if which == "test":
        d = d.with_columns(pl.lit(-1).alias("target"))
    d = d.with_columns(
        C("search_id").rle_id().cast(pl.Int32).alias("g"),
        C("item_id").hash().alias("it"),
        C("query").fill_null("").str.to_lowercase().str.strip_chars().alias("q"),
        C("title").fill_null("").str.to_lowercase().alias("t"),
        C("price").log1p().alias("lp"),
        C("item_age_days").log1p().alias("la"),
        (C("pctr") + 0.001).log().alias("lc"),
    )
    assert d["g"].max() + 1 == d["search_id"].n_unique()
    assert (
        d.select(
            (C("item_id") < C("item_id").shift(1))
            .fill_null(False)
            .and_(C("g") == C("g").shift(1))
            .any()
        ).item()
        == False
    )
    d = d.rename(
        {
            "user_views_7d": "uv",
            "user_item_views_7d": "ui",
            "user_logcat_views_7d": "uc",
            "user_item_hours_since_view": "ih",
            "user_logcat_view_share_7d": "cs",
            "user_logcat_hours_since_view": "ch",
            "user_logcat_median_view_price_7d": "up",
            "price_vs_user_logcat_median_7d": "pr",
            "item_age_days": "age",
            "user_known": "known",
            "location_id": "loc",
            "category": "cat",
        }
    )
    d = d.with_columns(
        pl.struct("loc", "q", "uv").hash().alias("s"),
        pl.struct("loc", "uv", "uc", "up").hash().alias("h"),
        C("t").hash().alias("ti"),
        pl.len().over("g").cast(pl.Float32).alias("n"),
    )
    return d


def build(day):
    start = time.time()
    d = data(day)
    d = d.with_columns(
        pl.len().over("it").alias("f_item"),
        pl.len().over("s", "it").alias("f_sitem"),
        pl.len().over("s").alias("f_s"),
        pl.len().over("ti").alias("f_title"),
        pl.len().over("g", "ti").alias("dup_title"),
        pl.len().over("g", "price").alias("dup_price"),
        pl.len().over("g", "uc", "ch").alias("in_cat"),
        C("age").min().over("s", "it").alias("a0"),
        C("age").max().over("s", "it").alias("a1"),
        C("pctr").mean().over("s", "it").alias("spm"),
        C("pctr").mean().over("it").alias("ipm"),
        C("pctr").mean().over("s").alias("sm"),
        C("pctr").max().over("s").alias("smx"),
        C("ch").median().over("g").alias("time"),
        C("pctr").rank("average", descending=True).over("g").cast(pl.Float32).alias("p_rank"),
        C("price").rank("average").over("g").cast(pl.Float32).alias("pr_rank"),
        C("age").rank("average").over("g").cast(pl.Float32).alias("ag_rank"),
        C("pctr").mean().over("g").alias("pmean"),
        C("pctr").std().over("g").alias("pstd"),
        C("pctr").max().over("g").alias("pmax"),
        C("pctr").min().over("g").alias("pmin"),
        C("pr").abs().alias("aprice"),
        C("lp").median().over("g").alias("median"),
        C("la").median().over("g").alias("medage"),
    )
    d = d.with_columns(
        (C("age") - C("a0")).alias("after"),
        (C("a1") - C("age")).alias("before"),
        (C("pctr") - C("spm")).alias("schange"),
        (C("pctr") - C("ipm")).alias("ichange"),
        (C("pctr") / (C("sm") + 0.001)).alias("sratio"),
        (C("pmean") / (C("sm") + 0.001)).alias("gratio"),
        (C("time") - C("time").min().over("s")).alias("s_time"),
        (C("time").max().over("s") - C("time")).alias("s_end"),
        (C("lp") - C("median")).alias("pldiff"),
        (C("la") - C("medage")).alias("aldiff"),
        (C("pctr") - C("pmean")).alias("pdiff"),
        (C("pctr") - C("pmax")).alias("ptop"),
        (C("pctr") / (C("pmean") + 0.001)).alias("prel"),
        (C("pctr") / (C("pmax") + 0.001)).alias("ptrel"),
        ((C("pctr") - C("pmean")) / (C("pstd") + 0.0001)).alias("pz"),
        (C("pstd") / (C("pmean") + 0.001)).alias("pcv"),
        (C("p_rank") / C("n")).alias("ppct"),
        (C("ag_rank") / C("n")).alias("apct"),
        (C("pr_rank") / C("n")).alias("rpct"),
        (C("pr_rank") - C("p_rank")).alias("rp_gap"),
        (C("ag_rank") - C("p_rank")).alias("ap_gap"),
        (C("ag_rank") - C("pr_rank")).alias("ar_gap"),
        (C("in_cat") / C("n")).alias("cat_frac"),
        (C("ui") / (1 + C("uc"))).alias("ui_frac"),
        (C("ih") - C("ch")).abs().alias("ihgap"),
        (C("age") - C("ch") / 24).alias("since"),
        (C("age") % 1).alias("agefrac"),
        (C("price") % 100).alias("mod100"),
        (C("price") % 1000).alias("mod1000"),
        (C("price") / (10 ** (C("price") + 1).log10().floor())).alias("price_base"),
        (C("pctr") * C("price").pow(0.18)).alias("cost_p"),
        (C("pctr") / (1 + C("age")).pow(0.11)).alias("new_p"),
        (C("price") - C("up")).abs().alias("upgap"),
        C("ui").max().over("g").alias("uimax"),
        C("ui").sum().over("g").alias("uisum"),
        C("uc").max().over("g").alias("ucmax"),
        C("uc").min().over("g").alias("ucmin"),
        C("aprice").rank().over("g").alias("urank"),
        C("aprice").min().over("g").alias("umin"),
        C("pr").median().over("g").alias("prmed"),
        C("lp").std().over("g").alias("psd"),
        C("la").std().over("g").alias("asd"),
        C("lp").min().over("g").alias("pcheap"),
        C("la").min().over("g").alias("anew"),
        C("lp").max().over("g").alias("pexp"),
        C("la").max().over("g").alias("aold"),
    )
    d = d.with_columns(
        C("pldiff").abs().alias("plabs"),
        C("aldiff").abs().alias("alabs"),
        (C("aprice") - C("umin")).alias("umin_gap"),
        (C("pr").abs() - C("prmed").abs()).alias("u_better"),
        (C("pldiff") / (C("psd") + 0.01)).alias("pzprice"),
        (C("aldiff") / (C("asd") + 0.01)).alias("pzage"),
        (C("lp") - C("pcheap")).alias("from_cheap"),
        (C("la") - C("anew")).alias("from_new"),
        (C("pexp") - C("lp")).alias("from_exp"),
        (C("aold") - C("la")).alias("from_old"),
        C("after").mean().over("g").alias("avg_after"),
        C("before").mean().over("g").alias("avg_before"),
        C("f_sitem").mean().over("g").alias("avg_rep"),
        C("f_item").mean().over("g").alias("avg_f"),
        C("schange").mean().over("g").alias("avg_change"),
        C("schange").std().over("g").alias("sd_change"),
        C("f_sitem").max().over("g").alias("max_rep"),
        (C("f_item") - C("f_sitem")).alias("f_other"),
        (C("f_title") - C("f_item")).alias("f_similar"),
        (C("uc") - C("ucmax")).alias("ucgap"),
        (C("uc") / (C("ucmax") + 1)).alias("ucfrac"),
        pl.corr("pr_rank", "p_rank").over("g").alias("corr_cost"),
        pl.corr("ag_rank", "p_rank").over("g").alias("corr_age"),
        C("cost_p").rank(descending=True).over("g").alias("cost_rank"),
        C("new_p").rank(descending=True).over("g").alias("new_rank"),
    )
    d = d.with_columns(
        (C("schange") - C("avg_change")).alias("p_personal"),
        (C("f_sitem") - C("avg_rep")).alias("repdiff"),
        (C("pz") * C("pcv").sqrt()).alias("p_norm"),
        (C("pz") - C("pzprice") * 0.5).alias("p_deal"),
        (C("pz") - C("pzage") * 0.5).alias("p_fresh"),
        (C("pz") + C("pzprice") * C("corr_cost")).alias("p_resid"),
        (C("pz") + C("pzage") * C("corr_age")).alias("a_resid"),
    )
    if day < 8:
        d = d.filter(C("target").max().over("g") > 0)
    d.select("idx", "g", "q", "t", "title", "price", "pctr", "age").write_parquet(
        W / f"raw{day}.parquet"
    )
    f = d.drop(
        "item_id",
        "search_id",
        "day",
        "title",
        "query",
        "it",
        "q",
        "t",
        "ti",
        "h",
        "s",
        "user_history_present",
        "a0",
        "a1",
        "spm",
        "ipm",
        "time",
        "la",
        "lp",
        "lc",
    )
    f = f.with_columns(pl.exclude("g", "idx", "target").cast(pl.Float32))
    f.write_parquet(W / f"base{day}.parquet")
    print(day, f.shape, f["g"].n_unique(), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    for day in [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]:
        build(day)
        gc.collect()
