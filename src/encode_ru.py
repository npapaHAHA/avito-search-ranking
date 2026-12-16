import gc
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from download_model import MODEL, get
from tokenizers import Tokenizer

W = Path("work")
DAYS = [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]


def get_texts(day):
    raw = pl.read_parquet(W / f"raw{day}.parquet", columns=["idx", "title", "q"])
    titles = raw["title"].fill_null("").str.strip_chars()
    part = "train" if day < 8 else "test"
    queries = (
        pl.scan_parquet(W / (part + ".parquet"))
        .filter(pl.col("day") == day)
        .select(pl.col("query").fill_null("").str.to_lowercase().str.strip_chars().unique())
        .collect()["query"]
        .sort()
    )
    unique = pl.concat([queries, titles.rename("query")]).unique(maintain_order=True)
    loc = pl.DataFrame({"text": unique}).with_row_index("code")
    ids = pl.DataFrame({"text": titles}).join(loc, on="text", how="left", maintain_order="left")[
        "code"
    ]
    qids = pl.DataFrame({"text": raw["q"]}).join(loc, on="text", how="left", maintain_order="left")[
        "code"
    ]
    assert ids.null_count() == qids.null_count() == 0
    return unique, queries, raw["idx"], ids, qids


def init():
    import torch
    from transformers import BertModel

    get()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = (
        BertModel.from_pretrained(str(MODEL), local_files_only=True, use_safetensors=True)
        .eval()
        .to(device)
    )
    if device == "cuda":
        net.half()
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    print("Encoder", device, torch.__version__, flush=True)
    return net, tokenizer, device


def encode(strings, net, tokenizer, device):
    import torch
    from torch.nn.functional import normalize

    n = len(strings)
    vectors = np.empty((n, 2, 312), dtype="float16")
    batch = 1024 if device == "cuda" else 128
    with torch.inference_mode():
        for start in range(0, n, 24576):
            encoded = tokenizer.encode_batch(strings[start : start + 24576].to_list())
            seq = [e.ids for e in encoded]
            lens = np.asarray([len(x) for x in seq])
            order = lens.argsort(kind="stable")
            for j in range(0, len(order), batch):
                which = order[j : j + batch]
                width = int(lens[which[-1]])
                a = np.zeros((len(which), width), dtype=np.int64)
                for k, i in enumerate(which):
                    a[k, : lens[i]] = seq[i]
                x = torch.as_tensor(a, device=device)
                mask = x != 0
                h = net(input_ids=x, attention_mask=mask).last_hidden_state
                cls = normalize(h[:, 0].float(), dim=1)
                content = x > 4
                lexical = normalize((h.float() * content.unsqueeze(2)).sum(1), dim=1)
                vectors[start + which] = torch.stack((cls, lexical), dim=1).half().cpu().numpy()
    assert np.isfinite(vectors).all()
    return vectors


def process(days):
    net, tokenizer, device = init()
    for day in days:
        ts = time.time()
        unique, queries, idx, ids, qids = get_texts(day)
        vectors = encode(unique, net, tokenizer, device)
        sim = (
            vectors[ids[:50].to_numpy(), 0].astype("f")
            * vectors[qids[:50].to_numpy(), 0].astype("f")
        ).sum(1)
        np.save(W / f"ruvec{day}.npy", vectors)
        pl.DataFrame({"query": queries}).write_parquet(W / f"ruq{day}.parquet")
        pl.DataFrame({"idx": idx, "tid": ids, "qid": qids}).write_parquet(W / f"ruids{day}.parquet")
        print(
            "RuBERT",
            day,
            len(unique),
            "avg sample cosine",
            round(float(sim.mean()), 4),
            "seconds",
            round(time.time() - ts, 1),
            flush=True,
        )
        del vectors, unique, queries, ids, qids
        gc.collect()


if __name__ == "__main__":
    process([int(d) for d in sys.argv[1:]] or DAYS)
