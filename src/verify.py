import base64
import csv
import hashlib
import itertools
import math
import zlib
from pathlib import Path

W = Path("work")


def check_pack(out):
    packed = (out / "submission-top10.txt").read_text(encoding="ascii").splitlines()
    sample = (W / "packed_sample_submission.csv").read_text(encoding="ascii").splitlines()
    assert len(packed) == 3 and packed[:2] == sample[:2] and packed[0] == "BOOTCAMP-TOP10-1"
    indices = zlib.decompress(base64.b64decode(packed[2], validate=True))
    digest = hashlib.sha256()
    n = 0
    row_count = 0
    searches = 0
    before = ""
    with (out / "submission.csv").open(encoding="utf-8", newline="") as csvfile:
        reader = csv.reader(csvfile)
        assert next(reader) == ["search_id", "item_id", "score"]
        for k, g in itertools.groupby(reader, key=lambda r: r[0]):
            assert k > before
            before = k
            group = sorted((r[1], float(r[2])) for r in g)
            assert len(group) <= 256 and len(group) == len(set(t[0] for t in group))
            for item, score in group:
                assert math.isfinite(score)
                digest.update(f"{len(k)}:{k}{len(item)}:{item}".encode("utf-8"))
            order = sorted(range(len(group)), key=lambda i: (-group[i][1], group[i][0]))[:10]
            assert bytes(order) == indices[n : n + len(order)]
            n += len(order)
            row_count += len(group)
            searches += 1
    assert n == len(indices) and digest.hexdigest() == packed[1]
    assert searches == 29368 and row_count == 979632
    print(
        "Verified",
        row_count,
        "pairs,",
        searches,
        "searches,",
        n,
        "encoded positions, SHA-256",
        packed[1],
    )
