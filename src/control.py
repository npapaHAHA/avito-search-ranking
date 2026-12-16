import gc
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fit import W, load, report
from solution import learn_cat, learn_lgb


def baseline(day):
    extras = ["text", "context"]
    X, m, names = load(list(range(day)), extras)
    with ThreadPoolExecutor(2) as pool:
        cf = pool.submit(learn_cat, X, m, names)
        lf = pool.submit(learn_lgb, X, m, names)
        lm = lf.result()
        cm = cf.result()
    del X, m
    gc.collect()
    T, v, F = load([day], extras)
    assert F == names
    l = lm.predict(T, raw_score=True, num_threads=6)
    c = cm.predict(T, thread_count=6)
    a = 0.5 * (l + c)
    print("Baseline", day, report(v, a))
    np.savez(W / f"pred{day}.npz", idx=v.idx, l=l, c=c, a=a)


if __name__ == "__main__":
    for day in sys.argv[1:]:
        baseline(int(day))
