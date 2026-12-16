import re
import time
from collections import defaultdict

import numpy as np
import polars as pl
from features import C, W, data
from rapidfuzz import fuzz

token = re.compile("[a-zа-яё]+|[0-9]+")


def stems(x):
    return {w[:4] for w in token.findall(x.replace("ё", "е"))}


def build_context(day):
    ts = time.time()
    d = data(day)
    d = d.with_columns(
        pl.when(C("uc") > 0).then(C("h")).otherwise(C("s")).alias("profile"),
        pl.col("pctr").rank("average", descending=True).over("g").alias("posp"),
        (C("pctr").clip(0.0001, 0.99) / (1 - C("pctr"))).log().alias("logit"),
        C("ui").max().over("g").alias("imax"),
    )
    queries = defaultdict(set)
    for h, q in d.filter(C("uc") > 0).select("profile", "q").unique().iter_rows():
        queries[h].add(q)
    d = d.with_columns(
        pl.struct("it", "profile").hash().alias("groupitem"),
        pl.struct("it", "s").hash().alias("sessionitem"),
    )
    d = d.with_columns(
        [
            pl.len().over("groupitem").alias("repall"),
            pl.len().over("sessionitem").alias("repq"),
            C("price").filter(C("ui") > 0).median().over("g").alias("viewmed"),
            C("lp").median().over("s").alias("sprice"),
            C("lp").median().over("profile").alias("hprice"),
            C("pctr").median().over("profile").alias("hpctr"),
            C("pctr").median().over("g").alias("gpctr"),
            C("lp").median().over("g").alias("gprice"),
            C("pctr").std().over("g").alias("gsd"),
            C("age").median().over("s").alias("sage"),
            C("price").median().over("g", "ti").alias("tprice"),
            C("pctr").max().over("g", "ti").alias("tpmax"),
            C("pctr").max().over("g", "price").alias("cpmax"),
            C("age").min().over("g", "ti").alias("tamin"),
            C("age").min().over("g", "price").alias("camin"),
            C("age").min().over("groupitem").alias("afirst"),
            C("age").max().over("groupitem").alias("alast"),
        ]
    )
    d = d.with_columns(
        [
            (C("repall").cast(pl.Int32) - C("repq").cast(pl.Int32)).alias("otherq"),
            (C("age") - C("afirst")).alias("prevh"),
            (C("alast") - C("age")).alias("nexth"),
            (C("lp") - C("viewmed").log1p()).abs().alias("viewdiff"),
            (C("lp") - C("sprice")).alias("spricediff"),
            (C("lp") - C("hprice")).alias("hpricediff"),
            (C("gpctr") / (0.001 + C("hpctr"))).alias("gpctrratio"),
            (C("gprice") - C("hprice")).alias("ghprice"),
            (C("la") - C("sage").log1p()).alias("sagediff"),
            (C("lp") - C("tprice").log1p()).alias("tcheap"),
            (C("pctr") - C("tpmax")).alias("tpdiff"),
            (C("pctr") - C("cpmax")).alias("cpdiff"),
            (C("la") - C("tamin").log1p()).alias("tafresh"),
            (C("la") - C("camin").log1p()).alias("cafresh"),
        ]
    )
    both = d.filter(C("repq") > 1).sort(["sessionitem", "age"])
    both = both.with_columns(
        [
            pl.when(C("sessionitem") == C("sessionitem").shift(i))
            .then(C(c).shift(i) - C(c))
            .alias(prefix + c)
            for i, prefix in [(-1, "n_"), (1, "b_")]
            for c in ("age", "pctr", "logit", "posp", "lp")
        ]
        + [
            pl.when(C("sessionitem") == C("sessionitem").shift(-1))
            .then(C("g").shift(-1))
            .alias("ng")
        ]
    )
    both = both.with_columns(
        (C("n_logit") - C("n_logit").median().over("g", "ng")).alias("nsurprise"),
        C("n_logit").std().over("g", "ng").alias("nstd"),
        C("n_logit").abs().alias("nabs"),
        C("n_logit").rank(descending=True).over("g", "ng").alias("nrank"),
        pl.len().over("g", "ng").alias("nover"),
    )
    both = both.with_columns(
        (C("nsurprise") / (0.001 + C("nstd"))).alias("njump"), C("nsurprise").abs().alias("nshock")
    )
    orig = pl.read_parquet(W / f"base{day}.parquet", columns=["idx"])
    d = d.filter(C("idx").is_in(orig["idx"].implode()))
    assert d["idx"].equals(orig["idx"])
    d = d.join(
        both.select(
            "idx",
            "n_age",
            "n_pctr",
            "n_logit",
            "n_posp",
            "n_lp",
            "b_age",
            "b_logit",
            "b_posp",
            "nsurprise",
            "nstd",
            "nabs",
            "nrank",
            "nover",
            "njump",
            "nshock",
        ),
        on="idx",
        how="left",
        maintain_order="left",
    )
    out = d.select(
        "idx",
        "repall",
        "otherq",
        "prevh",
        "nexth",
        "viewdiff",
        "spricediff",
        "hpricediff",
        "gpctrratio",
        "ghprice",
        "sagediff",
        "tcheap",
        "tpdiff",
        "cpdiff",
        "tafresh",
        "cafresh",
        "n_age",
        "n_pctr",
        "n_logit",
        "n_posp",
        "n_lp",
        "b_age",
        "b_logit",
        "b_posp",
        "nsurprise",
        "nstd",
        "nabs",
        "nrank",
        "nover",
        "njump",
        "nshock",
    )
    qextra = {}
    hist = defaultdict(list)
    for g, t in d.filter(C("ui") > 0).select("g", "t").iter_rows():
        hist[g].append(t)
    extra = np.zeros((len(d), 7), dtype="f")
    for i, (h, g, q, t) in enumerate(d.select("profile", "g", "q", "t").iter_rows()):
        if g in hist:
            extra[i, 0] = max(fuzz.token_sort_ratio(t, tv) for tv in hist[g])
        if h not in queries or len(queries[h]) <= 1:
            continue
        if (h, q) not in qextra:
            other = queries[h] - {q}
            stem = stems(q)
            allq = [stems(q1) for q1 in other]
            same = set.union(*allq) & stem
            bonus = set.union(*allq) - stem
            qextra[h, q] = same, bonus, allq
        same, bonus, allq = qextra[h, q]
        wt = stems(t)
        extra[i, 1:] = (
            len(allq),
            len(same & wt),
            len(bonus & wt),
            len(bonus),
            max(len(wt & x) / max(1, len(x)) for x in allq),
            sum(len(wt & x) for x in allq) / len(allq),
        )
    out = out.hstack(
        pl.DataFrame(
            extra,
            schema=[
                "viewmatch",
                "nq",
                "consistent",
                "additional",
                "nbonus",
                "altmatch",
                "avgmatch",
            ],
            orient="row",
        )
    )
    out.with_columns(pl.exclude("idx").cast(pl.Float32)).write_parquet(W / f"context{day}.parquet")
    print("context", day, out.shape, round(time.time() - ts, 1), flush=True)


if __name__ == "__main__":
    for day in [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]:
        build_context(day)
