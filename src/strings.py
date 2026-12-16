import os

os.environ["POLARS_MAX_THREADS"] = "2"
import collections
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz

W = Path("work")
token = re.compile("[a-zа-яё]+|[0-9]+")
num = re.compile("[0-9]+")
cyr = re.compile("[а-яё]")
lat = re.compile("[a-z]")
norm = lambda x: x.replace("ё", "е")


def build(day):
    ts = time.time()
    df = pl.read_parquet(W / f"raw{day}.parquet")
    texts = df["title"].fill_null("").to_list()
    tt = df["t"].to_list()
    starts = np.r_[0, np.flatnonzero(np.diff(df["g"].to_numpy())) + 1, len(df)]
    prices = df["price"].to_numpy()
    cols = "qlen qwords qnum tlen twords tnum tupper tpunct tlat tcyr tdigit tdiff tsame tprefix qintitle subindex first_match fullmatch pct_match tit_match word_jac exact_words stemmed first_stem qcov qdcov qdmis qdextra digits_match pr_match sim partial set_sim sorted_sim partial_sort common_c common_frac top_frac rarity overlap token_cost".split()
    z = np.empty((len(df), len(cols)), dtype="f")
    for s, e in zip(starts[:-1], starts[1:]):
        q = norm(df["q"][int(s)])
        words = token.findall(q)
        query = " ".join(words)
        qjoin = "".join(words)
        qw = set(words)
        qnum = set(num.findall(q))
        pref = set(x[:4] for x in qw)
        qn = max(1, len(qw))
        q0 = words[0] if words else "_"
        qlen = max(1, len(qjoin))
        tsplit = [token.findall(norm(t)) for t in tt[s:e]]
        sets = [set(x) for x in tsplit]
        freq = collections.Counter(w for x in sets for w in x)
        cnt = e - s
        common = {w for w, n in freq.items() if n > cnt * 0.34}
        med = {}
        for i, ws in enumerate(sets, int(s)):
            for w in ws:
                med.setdefault(w, []).append(float(prices[i]))
        med = {w: sum(v) / len(v) for w, v in med.items() if len(v) > 1}
        for i, (l, tw) in enumerate(zip(tsplit, sets), int(s)):
            t = tt[i]
            title = " ".join(l)
            tj = "".join(l)
            tn = max(1, len(tw))
            tnum = set(num.findall(t))
            inter = qw & tw
            n = len(inter)
            di = len(qnum & tnum)
            st = {x[:4] for x in tw}
            match = len(st & pref)
            f = tj.find(qjoin)
            costs = [med[w] for w in tw if w in med]
            tokcost = (
                np.log((float(prices[i]) + 1) / ((sum(costs) / len(costs)) + 1))
                if costs
                else np.nan
            )
            z[i] = (
                len(qjoin),
                len(words),
                len(qnum),
                len(t),
                len(l),
                len(tnum),
                sum(c.isupper() for c in texts[i]),
                len(t) - len(tj) - len(l) + 1,
                len(lat.findall(t)),
                len(cyr.findall(t)),
                sum(c.isdigit() for c in t),
                len(tj) - len(qjoin),
                int(tj == qjoin),
                int(f == 0),
                int(f >= 0),
                f if f >= 0 else 99,
                int(q0 in tw),
                int(qw <= tw),
                n / qn,
                n / tn,
                n / max(1, len(qw | tw)),
                n,
                match / max(1, len(pref)),
                int(q0[:4] in st),
                sum(len(w) for w in inter) / qlen,
                di / max(1, len(qnum)),
                len(qnum) - di,
                len(tnum) - di,
                int(tnum == qnum),
                int(str(int(prices[i])) in qnum),
                fuzz.ratio(tj, qjoin),
                fuzz.partial_ratio(tj, qjoin),
                fuzz.token_set_ratio(title, query),
                fuzz.token_sort_ratio(title, query),
                fuzz.partial_token_sort_ratio(title, query),
                len(tw & common),
                len(tw & common) / max(1, len(common)),
                max((freq[x] for x in tw), default=0) / cnt,
                sum(freq[w] == 1 for w in tw) / tn,
                sum(freq[w] for w in tw) / (cnt * tn),
                tokcost,
            )
    out = pl.DataFrame(z, schema=cols, orient="row").hstack(df.select("idx", "g", "pctr"))
    out = out.with_columns(
        [
            (pl.col(c) - pl.col(c).mean().over("g")).alias(c + "_diff")
            for c in (
                "tlen",
                "twords",
                "sim",
                "partial",
                "set_sim",
                "stemmed",
                "pct_match",
                "overlap",
            )
        ]
        + [
            pl.col(c).rank(descending=True).over("g").cast(pl.Float32).alias(c + "_rank")
            for c in ("sim", "partial", "sorted_sim", "pct_match", "stemmed")
        ]
        + [
            pl.col(c).mean().over("g").alias(c + "_mean")
            for c in ("sim", "pct_match", "stemmed", "partial", "tlen")
        ]
    )
    out = out.with_columns(
        (pl.col("pctr") * (pl.col("sim") + 60))
        .rank(descending=True)
        .over("g")
        .cast(pl.Float32)
        .alias("ps_rank"),
        (pl.col("pctr") * (pl.col("stemmed") + 1))
        .rank(descending=True)
        .over("g")
        .cast(pl.Float32)
        .alias("pstem_rank"),
    )
    out.drop("g", "pctr").write_parquet(W / f"text{day}.parquet")
    print("text", day, out.shape, round(time.time() - ts, 2), flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as ex:
        list(ex.map(build, [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]))
