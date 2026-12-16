from itertools import groupby
from math import log2
from pathlib import Path

import polars as pl
from blend_plus import score_day
from compare_ru import uncertainty

W = Path("work")


def audit(day):
    raw = (
        pl.read_parquet(
            W / "train.parquet", columns=["search_id", "item_id", "day", "query", "target"]
        )
        .with_row_index("idx")
        .filter(pl.col("day") == day)
    )
    idx, previous, current, _ = score_day(day)
    pred = dict(zip(idx, zip(previous, current)))
    results = []

    def dcg(y):
        return sum(t / log2(r + 2) for r, t in enumerate(y[:10]))

    for _, rows in groupby(raw.iter_rows(), key=lambda x: x[1]):
        group = list(rows)
        ideal = dcg(sorted((r[-1] for r in group), reverse=True))
        if not ideal:
            continue
        row = [(group[0][-2] or "").lower().strip(), day]
        for j in [0, 1]:
            seq = sorted(group, key=lambda x: (-pred[x[0]][j], x[2]))
            row.append(dcg([r[-1] for r in seq]) / ideal)
        for r in group:
            pred.pop(r[0])
        results.append(row)
    assert not pred
    return pl.DataFrame(
        results, schema=["query", "day", "baseline", "final"], orient="row"
    ).with_columns((pl.col("final") - pl.col("baseline")).alias("gain"))


def report():
    df = pl.concat([audit(day) for day in [2, 3, 4]])
    cols = ["baseline", "final", "gain"]
    print(df.group_by("day").agg(pl.len(), pl.col(cols).mean()).sort("day").to_dicts())
    for days in [[2], [3, 4], [2, 3, 4]]:
        sub = df.filter(pl.col("day").is_in(days))
        print(days, sub.select(pl.len(), pl.col(cols).mean()).to_dicts(), uncertainty(sub))


if __name__ == "__main__":
    report()
