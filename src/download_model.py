import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

MODEL = Path("work/rubert")
REV = "93769a3baad2b037e5c2e4312fccf6bcfe082bf1"
SHA = "92ef89061050e29f478b5037430789109fece437a938fe1c4ab686828441d107"


def fetch(name):
    p = MODEL / name
    p.parent.mkdir(parents=True, exist_ok=True)
    for t in range(3):
        try:
            if not p.exists():
                with requests.get(
                    "https://huggingface.co/sergeyzh/rubert-tiny-turbo/resolve/" + REV + "/" + name,
                    stream=True,
                    timeout=45,
                ) as r:
                    if not r.ok:
                        raise RuntimeError(f"{name} HTTP {r.status_code}")
                    tmp = p.with_suffix(p.suffix + ".tmp")
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(2**19):
                            f.write(chunk)
                    if name == "model.safetensors":
                        with tmp.open("rb") as f:
                            assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
                    tmp.replace(p)
            print(name, p.stat().st_size, flush=True)
            return
        except Exception as e:
            print(name, str(e)[:110])
            if t == 2:
                raise
            time.sleep(2 + t)


def get():
    files = "model.safetensors 1_Pooling/config.json config.json modules.json sentence_bert_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt".split()
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(fetch, files))
    with (MODEL / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA


if __name__ == "__main__":
    get()
