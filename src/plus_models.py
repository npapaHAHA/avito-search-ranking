import gc
import sys
import time

import numpy as np
import polars as pl
from fit import W, load

EXTRA = ["text", "context", "bert", "splus", "wplus"]


def prev(day):
    with (
        np.load(W / f"pred{day}.npz") as a,
        np.load(W / f"ru_pred{day}.npz") as b,
        np.load(W / f"ru_nn{day}.npz") as n,
    ):
        assert np.array_equal(a["idx"], b["idx"]) and np.array_equal(a["idx"], n["idx"])
        return 0.325 * (a["a"] + b["a"]) + 0.35 * n["p12"]


def report(day, p, v):
    a = prev(day)
    print(
        day,
        "old, new, blend(.5)",
        *[round(v.score(z).mean(), 7) for z in [a, p, (a + p) * 0.5]],
        flush=True,
    )


def choose(names):
    omit = "loc pcheap pexp aold anew pmin pmax smx sm f_title f_similar f_sitem medage aprice uimax ucmin price_base agefrac cost_p new_p pr_rank ag_rank ppct apgap pcvg ui_frac_gap tprefix qintitle ap_gap ar_gap hpricediff n_lp n_age b_age n_posp b_posp n_logit nchg tcheap tp_diff tcyr tlat tdigit tdiff tsame qintitle subindex first_match fullmatch tit_match exact_words stemmed first_stem qcov qdcov qdmis qdextra digits_match pr_match sim partial set_sim sorted_sim partial_sort common_c common_frac top_frac rarity overlap token_cost twords_diff partial_diff pct_match_diff sim_rank partial_rank qnum tnum tpunct tupper pct_match_mean partial_mean stemmed_mean sim_mean ru_near ru_center ru_nbabs ru_pricefit ru_center_mean ru_tok_mean ru_tok_std ru_center_rank ru_tok_gap ru_tokz ru_cos_gap ru_diff ru_alt ru_seen_rank ru_focus_rank ru_weighted_rank ru_weighted_gap".split()
    return [n for n in names if n not in omit]


def matrix(days, extra):
    names = [
        n for n in pl.read_parquet_schema(W / "base8.parquet") if n not in ("idx", "g", "target")
    ]
    for x in extra:
        names.extend(n for n in pl.read_parquet_schema(W / f"{x}8.parquet") if n != "idx")
    return load(days, extra, choose(names))


def lgbfit(X, m, names):
    import lightgbm as lgb

    p = dict(
        num_leaves=21,
        min_data_in_leaf=280,
        max_bin=96,
        learning_rate=0.073,
        lambda_l2=7,
        feature_fraction=0.69,
        bagging_fraction=0.9,
        bagging_freq=1,
        force_col_wise=True,
        verbosity=-1,
        num_threads=5,
        seed=421,
        metric="None",
        objective=m.grad,
    )
    dataset = lgb.Dataset(X, label=m.y, feature_name=names)
    model = lgb.train(p, dataset, num_boost_round=260)
    print(
        "Gains",
        sorted(
            [(round(float(x)), n) for n, x in zip(names, model.feature_importance("gain"))],
            reverse=True,
        )[:23],
        flush=True,
    )
    return model


def run(cut, method="lgb", saved=False):
    ts = time.time()
    if saved:
        if method == "lgb":
            import lightgbm as lgb

            model = lgb.Booster(model_file=str(W / "extra_lgb5.txt"))
            names = model.feature_name()
        else:
            from catboost import CatBoost

            model = CatBoost()
            model.load_model(str(W / "extra_cat5.cbm"))
            names = model.feature_names_
    else:
        X, m, names = matrix(range(cut), EXTRA)
        print(method, cut, X.shape, flush=True)
        if method == "lgb":
            model = lgbfit(X, m, names)
            if cut == 5:
                model.save_model(str(W / "extra_lgb5.txt"))
        else:
            from solution import learn_cat

            model = learn_cat(X, m, names)
            if cut == 5:
                model.save_model(str(W / "extra_cat5.cbm"))
        del X, m
        gc.collect()
    for day in [cut] if cut < 5 else range(8, 13):
        T, v, fn = matrix([day], EXTRA)
        assert names == fn
        pred = (
            model.predict(T, raw_score=True, num_threads=5)
            if method == "lgb"
            else model.predict(T, thread_count=5)
        )
        if cut < 5:
            report(day, pred, v)
        np.savez(W / f"extra_{method}{day}.npz", idx=v.idx, p=pred)
        del T, v, pred
        gc.collect()
    print("done", method, cut, round(time.time() - ts, 1), flush=True)


if __name__ == "__main__":
    if "predict" in sys.argv:
        run(5, sys.argv[1], saved=True)
    else:
        for s in sys.argv[2:]:
            run(int(s), sys.argv[1])
