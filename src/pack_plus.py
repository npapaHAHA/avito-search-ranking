import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
from blend_plus import score_day
from verify import check_pack

W = Path("work")


def export(out):
    out.mkdir(exist_ok=True, parents=True)
    keys = pl.read_parquet(W / "test.parquet", columns=["search_id", "item_id"])
    sample = pl.read_csv(W / "sample_submission.csv", columns=["search_id", "item_id"])
    scores = np.full(len(keys), np.nan, dtype="float64")
    for day in [8, 9, 10, 11, 12]:
        ix, _, pred, _ = score_day(day)
        assert np.isnan(scores[ix]).all()
        scores[ix] = pred
    assert np.isfinite(scores).all()
    result = keys.with_columns(pl.Series("score", scores))
    if not keys.equals(sample):
        result = sample.join(
            result, on=["search_id", "item_id"], validate="1:1", maintain_order="left"
        )
    assert result.height == sample.height == keys.height == 979632
    assert result["score"].null_count() == 0 and result.select("search_id", "item_id").equals(
        sample
    )
    result.write_csv(out / "submission.csv")
    subprocess.run(
        [
            sys.executable,
            str(W / "pack_submission.py"),
            str(out / "submission.csv"),
            "--candidates",
            str(W / "test.csv.gz"),
            "--output",
            str(out / "submission-top10.txt"),
        ],
        check=True,
    )
    check_pack(out)


if __name__ == "__main__":
    export(Path("outputs/RuBERT-Plus"))
