import gc
import sys
from concurrent.futures import ProcessPoolExecutor

import contextual
import features

if __name__ == "__main__":
    train = sys.argv[1] == "train"
    days = ([0, 1, 2, 3, 4] if train else []) + [8, 9, 10, 11, 12]
    if train:
        features.prepare("train")
    features.prepare("test")
    for day in days:
        features.build(day)
        contextual.build_context(day)
        gc.collect()
    import strings

    with ProcessPoolExecutor(4) as ex:
        list(ex.map(strings.build, days))
