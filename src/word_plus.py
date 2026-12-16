import gc
import math
import re
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz

W = Path("work")
C = pl.col
TOK = re.compile(r"[a-zа-яё]+|\d+")
STOP = set("для в на и от с из по к за со или у под при без во не до а о как для the and".split())
TERM = re.compile(
    r"(иями|ями|ами|ого|его|ому|ему|ыми|ими|ой|ая|ый|ое|ие|ые|ее|ий|ах|ях|ов|ев|ую|юю|ом|ем|ой|ей|ую|ы|и|а|я|о|е|у|ю|ь)$"
)
MAP = {
    "айфон": "iphone",
    "айфоны": "iphone",
    "ифон": "iphone",
    "эпл": "apple",
    "эппл": "apple",
    "плейстейшен": "ps",
    "плейстейшн": "ps",
    "playstation": "ps",
    "пс": "ps",
    "иксбокс": "xbox",
    "хбокс": "xbox",
    "пк": "pc",
    "самсунг": "samsung",
    "про": "pro",
    "макс": "max",
    "гб": "gb",
    "тб": "tb",
    "сиоми": "xiaomi",
    "сяоми": "xiaomi",
    "хуавей": "huawei",
    "мл": "ml",
    "р": "r",
    "см": "cm",
    "х": "x",
    "плюс": "plus",
    "сони": "sony",
    "найк": "nike",
    "адидас": "adidas",
    "бу": "бу",
}
NEW = re.compile(
    r"\b(нов(?:ый|ые|ая|ое|ого|еньк)|нов[ау]?\b|не\s*(?:б[у/]|нош|польз|надев)|запечатан|новинк|с бирк|новы|не вскрыт|в упаковке|new\b)"
)
BAD = re.compile(
    r"\b(на (?:запчаст|детал|разбор|ремонт)|под (?:ремонт|разбор)|разбит|ремонт |не\s*(?:рабоч|исправ|включ)|дефект|сломан|муляж|реплик|копи[яи]|разборк|брак\b|пустая коробка)"
)
SHOP = re.compile(
    r"\b(достав|гарант|новинк|оптом|опт\b|в налич|под заказ|наличи|рассроч|обмен|выкуп|трейд|trade|склад|скидк|распродаж|подарок|бесплатн|магазин|производ|акци[яи])"
)


@lru_cache(maxsize=60000)
def stem(w):
    if w in MAP:
        return MAP[w]
    if len(w) <= 4 or not ("а" <= w[-1] <= "я"):
        return w
    x = TERM.sub("", w)
    return x if len(x) >= 4 else w


def tokens(t):
    return [stem(w) for w in TOK.findall(t.replace("ё", "е")) if w not in STOP]


def day_profile(day, raw):
    p = "train" if day < 8 else "test"
    d = (
        pl.scan_parquet(W / (p + ".parquet"))
        .with_row_index("idx")
        .filter(C("day") == day)
        .select(
            "idx",
            pl.struct(
                "location_id",
                "user_views_7d",
                "user_logcat_views_7d",
                "user_logcat_median_view_price_7d",
            )
            .hash(2)
            .alias("h"),
            C("query").fill_null("").str.to_lowercase().str.strip_chars().alias("q"),
            C("title").fill_null("").str.to_lowercase().alias("t"),
            C("user_item_views_7d").alias("ui"),
            C("user_logcat_hours_since_view").alias("ch"),
            C("user_logcat_views_7d").alias("uc"),
            "price",
        )
        .collect()
    )
    d = d.with_columns(
        pl.when(C("uc") > 0).then(C("h")).otherwise(pl.lit(0, dtype=pl.UInt64)).alias("h")
    )
    profile = defaultdict(list)
    for h, q, ch in d.filter(C("h") > 0).select("h", "q", "ch").unique().sort("ch").iter_rows():
        if ch is not None:
            profile[h].append((q, ch))
    seen = defaultdict(list)
    for h, t, p in (
        d.filter((C("ui") > 0) & (C("h") > 0))
        .select("h", "t", "price")
        .unique()
        .sort("h", "t", "price")
        .iter_rows()
    ):
        seen[h].append((set(tokens(t)), math.log1p(p)))
    users = d.filter(C("idx").is_in(raw["idx"].implode()))
    assert users["idx"].equals(raw["idx"])
    return users["h"].to_numpy(), users["ch"].to_numpy(), profile, seen


def alternate(h, hr, q, qs, profile, seen):
    alt = profile.get(h)
    prev = Counter()
    following = Counter()
    votes = Counter()
    hist = Counter()
    vprices = []
    if alt:
        uniq = {}
        for text, ch in alt:
            if text == q:
                continue
            delta = ch - hr
            if text not in uniq or abs(delta) < abs(uniq[text]):
                uniq[text] = delta
        for other, delta in uniq.items():
            terms = set(tokens(other))
            related = (0.3 + len(terms & qs)) / (0.6 + len(terms | qs))
            scale = related**0.55 / (1 + abs(delta) * 8) ** 0.6
            pred = prev if delta < 0 else following
            for w in terms - qs:
                votes[w] += 1
                pred[w] += scale
    if h in seen:
        for ws, lp in seen[h]:
            hist.update(ws - qs)
            if ws & qs:
                vprices.append(lp)
        if not vprices:
            vprices = [lp for _, lp in seen[h]]
    return prev, following, votes, hist, vprices


COLS = "wp_cov wp_bm wp_fuzzy wp_head wp_rare wp_nmiss wp_nde dist_num wp_first wp_extra wp_rare_extra wp_new wp_bad wp_shop wp_upper wp_prev wp_next wp_alt wp_alt_any wp_hist wp_histprice wp_ctr wp_cost wp_peer wp_center wp_pp".split()


def build(day):
    ts = time.time()
    df = pl.read_parquet(W / f"raw{day}.parquet")
    assert df["idx"].equals(pl.read_parquet(W / f"base{day}.parquet", columns=["idx"])["idx"])
    users, hours, profile, seen = day_profile(day, df)
    edges = np.r_[0, np.flatnonzero(np.diff(df["g"].to_numpy())) + 1, len(df)]
    prices = np.log1p(df["price"].to_numpy())
    prob = df["pctr"].to_numpy()
    titles = df["t"].to_list()
    original = df["title"].fill_null("").to_list()
    qs = df["q"].to_list()
    result = np.empty((len(df), len(COLS)), dtype="f")
    for s, e in zip(edges[:-1], edges[1:]):
        query = qs[s]
        ql = tokens(query)
        qw = set(ql)
        first = ql[0] if ql else ""
        qnum = {n for n in qw if n.isdigit()}
        qnumi = [float(n) for n in qnum]
        tsplit = [tokens(t) for t in titles[s:e]]
        tws = [set(l) for l in tsplit]
        cnt = Counter(w for words in tws for w in words)
        n = e - s
        wg = {
            w: (0.22 + math.log((n + 1) / (cnt[w] + 0.5))) * (1.3 if w.isdigit() else 1.0)
            for w in qw
        }
        total = sum(wg.values()) or 1.0
        obtainable = sum(v for w, v in wg.items() if cnt[w]) or 1.0
        rare = max((wg[w] for w in qw if cnt[w]), default=1.0)
        cache = {}
        wordscores = defaultdict(list)
        for j, words in enumerate(tws):
            for w in words - qw:
                wordscores[w].append(j)
        common_price = {
            w: sum(float(prices[s + k]) for k in js) / len(js)
            for w, js in wordscores.items()
            if len(js) > 1
        }
        for j, (wl, wt) in enumerate(zip(tsplit, tws)):
            i = s + j
            t = titles[i]
            overlap = qw & wt
            sup = wt - qw
            found = sum(wg[w] for w in overlap)
            size = max(1, len(wl))
            nums = {w for w in wt if w.isdigit()}
            nde = len(nums - qnum)
            if qnumi and nums:
                gap = min(abs(float(x) - y) / (1 + y) for x in nums for y in qnumi)
            else:
                gap = math.nan
            key = users[i]
            if key not in cache:
                cache[key] = alternate(key, hours[i], query, qw, profile, seen)
            prev, nxt, votes, hist, vp = cache[key]
            pre = sum(prev[w] for w in sup) if prev else 0
            nex = sum(nxt[w] for w in sup) if nxt else 0
            vote = sum(votes[w] for w in sup) if votes else 0
            his = sum(hist[w] for w in sup) if hist else 0
            costs = [common_price[w] for w in sup if w in common_price]
            px = float(prices[i])
            gap_price = min((abs(px - lp) for lp in vp), default=math.nan)
            miss = qw - wt
            fuzzy = found
            if miss:
                for w in miss:
                    if w.isdigit() or len(w) < 3:
                        continue
                    high = max((fuzz.ratio(w, v, score_cutoff=60.0) for v in sup), default=0.0)
                    fuzzy += wg[w] * (high * 0.01) ** 3
            fi = min((k for k, w in enumerate(wl) if w in qw), default=100)
            result[i] = (
                found / total,
                found / (obtainable * (0.7 + size * 0.075)),
                fuzzy / obtainable,
                int(bool(wl) and wl[0] == first),
                max((wg[w] for w in overlap), default=0.0) / rare,
                len(qnum - nums),
                nde,
                gap,
                fi,
                max((cnt[w] for w in sup), default=0) / n,
                sum(cnt[w] == 1 for w in sup) / size,
                int(bool(NEW.search(t))),
                int(bool(BAD.search(t))),
                int(bool(SHOP.search(t))),
                int(bool(original[i]) and original[i][0].isupper()),
                pre,
                nex,
                vote,
                int(vote > 0),
                his,
                gap_price,
                found / obtainable,
                px - sum(costs) / len(costs) if costs else math.nan,
                0.0,
                0.0,
                0.0,
            )
        x = result[s:e]
        rel = x[:, 21]
        mask = rel[None, :] >= rel[:, None] - 0.00001
        denom = mask.sum(1)
        p = prob[s:e]
        cost = prices[s:e]
        x[:, 23] = (p + 0.001) / ((mask @ p) / denom + 0.001)
        x[:, 24] = cost - (mask @ cost) / denom
        x[:, 25] = (mask & (p[None, :] > p[:, None])).sum(1)
    f = pl.DataFrame(result, schema=COLS, orient="row").hstack(df.select("idx", "g", "pctr"))
    f = f.with_columns(
        [
            (C(c) - C(c).mean().over("g")).alias(c + "_d")
            for c in ("wp_bm", "wp_fuzzy", "wp_ctr", "wp_extra")
        ]
        + [
            C(c).rank(descending=True).over("g").alias(c + "_r")
            for c in ("wp_bm", "wp_fuzzy", "wp_ctr")
        ]
        + [
            (C("pctr") * (1 + C("wp_fuzzy") * 0.8)).rank(descending=True).over("g").alias("wp_pr"),
            (
                C("pctr")
                * (
                    1
                    + C("wp_fuzzy") * 0.65
                    + C("wp_next").clip(0, 1) * 0.65
                    + C("wp_prev").clip(0, 1) * 0.4
                )
            )
            .rank(descending=True)
            .over("g")
            .alias("wp_palt"),
        ]
    )
    f = f.select("idx", pl.exclude("idx", "g", "pctr").cast(pl.Float32))
    assert f.width <= 36 and not np.isinf(f.drop("idx").to_numpy()).any()
    f.write_parquet(W / f"wplus{day}.parquet")
    print("Word features", day, f.shape, round(time.time() - ts, 1), "s", flush=True)
    gc.collect()


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    days = [int(d) for d in sys.argv[1:]] or [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]
    with ProcessPoolExecutor(2) as ex:
        list(ex.map(build, days))
