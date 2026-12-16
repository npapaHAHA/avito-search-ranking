import gc
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fit import W, load, report
from solution import learn_cat, learn_lgb


def experiment(cut, reload_models=False):
    tr = list(range(cut))
    te = [cut] if cut < 5 else list(range(8, 13))
    extras = ["text", "context", "bert"]
    start = time.time()
    if reload_models:
        import lightgbm as lgb
        from catboost import CatBoost

        lm = lgb.Booster(model_file=str(W / f"ru_lgb{cut}.txt"))
        cm = CatBoost()
        cm.load_model(str(W / f"ru_cat{cut}.cbm"))
        names = lm.feature_name()
        assert names == cm.feature_names_
    else:
        X, m, names = load(tr, extras)
        print("Training until", cut, "rows x features", X.shape, "groups", len(m.size), flush=True)
        with ThreadPoolExecutor(2) as pool:
            cf = pool.submit(learn_cat, X, m, names)
            lf = pool.submit(learn_lgb, X, m, names)
            lm = lf.result()
            lm.save_model(str(W / f"ru_lgb{cut}.txt"))
            cm = cf.result()
            cm.save_model(str(W / f"ru_cat{cut}.cbm"))
        del X, m, cf, lf
        gc.collect()
        gain = lm.feature_importance("gain")
        print(
            "Top gains",
            sorted([(round(float(x)), n) for n, x in zip(names, gain)], reverse=True)[:22],
            flush=True,
        )
        print("Training took", round(time.time() - start, 1), "sec", flush=True)
    for day in te:
        T, v, tf = load([day], extras)
        assert names == tf
        l = lm.predict(T, raw_score=True, num_threads=6)
        c = cm.predict(T, thread_count=6)
        a = (l + c) * 0.5
        assert np.isfinite(a).all()
        np.savez(W / f"ru_pred{day}.npz", idx=v.idx, l=l, c=c, a=a)
        print("Predicted", day, len(T), flush=True)
        if cut < 5:
            print("Holdout", day, "searches", len(v.size), flush=True)
            print("by semantic similarity", report(v, T[:, names.index("ru_cos")]))
            for name, p in [("LightGBM", l), ("CatBoost", c), ("Ensemble", a)]:
                print(name, report(v, p), flush=True)
            if (W / f"pred{day}.npz").exists():
                old = np.load(W / f"pred{day}.npz")
                assert np.array_equal(old["idx"], v.idx)
                pred = old["a"]
                delta = v.score(a) - v.score(pred)
                print(
                    "baseline",
                    report(v, pred),
                    "gain",
                    delta.mean(),
                    "paired SE",
                    delta.std() / np.sqrt(len(delta)),
                    flush=True,
                )
        del T, v, l, c, a
        gc.collect()


if __name__ == "__main__":
    if "predict" in sys.argv:
        experiment(5, reload_models=True)
    else:
        for cut in sys.argv[1:]:
            experiment(int(cut))
