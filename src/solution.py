import gc
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fit import W, load, report


def learn_lgb(X, m, F, threads=5):
    import lightgbm as lgb

    p = dict(
        num_leaves=19,
        min_data_in_leaf=280,
        max_bin=96,
        learning_rate=0.07,
        lambda_l2=5,
        feature_fraction=0.76,
        bagging_fraction=0.86,
        bagging_freq=1,
        force_col_wise=True,
        verbosity=-1,
        num_threads=threads,
        seed=120,
        metric="None",
        objective=m.grad,
    )
    dataset = lgb.Dataset(X, label=m.y, feature_name=F)
    model = lgb.train(p, dataset, num_boost_round=250, callbacks=[lgb.log_evaluation(50)])
    print("LightGBM done", flush=True)
    return model


def learn_cat(X, m, F):
    from catboost import CatBoost, Pool

    device = os.environ.get("MODEL_DEVICE", "GPU")
    params = dict(
        loss_function="QuerySoftMax",
        task_type=device,
        iterations=420,
        depth=7,
        learning_rate=0.08,
        random_seed=192,
        l2_leaf_reg=3,
        allow_writing_files=False,
        verbose=105,
        thread_count=4,
        border_count=96,
        bootstrap_type="Bernoulli",
        subsample=0.86,
    )
    if device == "GPU":
        params.update(devices="0", gpu_ram_part=0.45)
    model = CatBoost(params)
    data = Pool(X, label=m.weight, group_id=m.g, feature_names=F, thread_count=4)
    model.fit(data)
    print("CatBoost done", flush=True)
    return model


def ensemble(l, c):
    return 0.5 * l + 0.5 * c


def predict(valid, saved=False):
    ts = time.time()
    tr = [0, 1, 2, 3] if valid else [0, 1, 2, 3, 4]
    te = [4] if valid else [8, 9, 10, 11, 12]
    extras = ["text", "context"]
    if saved:
        import lightgbm as lgb
        from catboost import CatBoost

        model_lgb = lgb.Booster(model_file=str(W / "model5.txt"))
        model_cat = CatBoost()
        model_cat.load_model(str(W / "model5.cbm"))
        F = model_lgb.feature_name()
        assert F == model_cat.feature_names_
    else:
        X, m, F = load(tr, extras)
        print("training", tr, X.shape, "groups", len(m.size), flush=True)
        with ThreadPoolExecutor(2) as pool:
            cat = pool.submit(learn_cat, X, m, F)
            lgb = pool.submit(learn_lgb, X, m, F)
            model_lgb = lgb.result()
            model_lgb.save_model(str(W / f"model{len(tr)}.txt"))
            model_cat = cat.result()
            model_cat.save_model(str(W / f"model{len(tr)}.cbm"))
        del X, m, cat, lgb
        gc.collect()
        print("Fitted in", time.time() - ts, flush=True)
    for day in te:
        T, v, TF = load([day], extras)
        assert TF == F
        p = T[:, F.index("pctr")]
        l = model_lgb.predict(T, raw_score=True, num_threads=6)
        c = model_cat.predict(T, thread_count=6)
        a = ensemble(l, c)
        if valid:
            print("Holdout", day, "searches with actions", len(v.size), "rows", len(T))
            for name, pred in [("pctr", p), ("LightGBM", l), ("CatBoost", c), ("Ensemble", a)]:
                print(name, report(v, pred))
            diff = v.score(a) - v.score(p)
            print(
                "Mean paired gain and standard error", diff.mean(), diff.std() / np.sqrt(len(diff))
            )
        assert np.isfinite(a).all()
        np.savez(W / f"pred{day}.npz", idx=v.idx, l=l, c=c, a=a)
        print("predicted", day, len(T), time.time() - ts, flush=True)
        del T, v, p, l, c, a
        gc.collect()


if __name__ == "__main__":
    predict(False, saved="predict" in sys.argv)
