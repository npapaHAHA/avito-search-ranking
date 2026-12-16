import numpy as np
import polars as pl
from fit import Groups, W
from plus_models import prev


def score_day(day):
    frame = pl.read_parquet(W / f"base{day}.parquet", columns=["idx", "g", "target", "f_sitem"])
    groups = Groups(frame)
    ids = groups.idx
    for name in ["pred", "ru_pred", "ru_nn", "extra_lgb", "extra_cat", "extra_nn"]:
        with np.load(W / f"{name}{day}.npz") as arrays:
            assert np.array_equal(ids, arrays["idx"])
    old = prev(day)
    light = np.load(W / f"extra_lgb{day}.npz")["p"]
    cat = np.load(W / f"extra_cat{day}.npz")["p"]
    net = np.load(W / f"extra_nn{day}.npz")["p"]
    repeat = np.maximum.reduceat(frame["f_sitem"].to_numpy(), groups.start) > 1
    other = 0.35 * old + 0.4 * light + 0.25 * cat
    p = np.where(repeat[groups.g], 0.75 * other + 0.25 * net, 0.60 * other + 0.40 * net)
    assert np.isfinite(p).all()
    return ids, old, p, repeat
