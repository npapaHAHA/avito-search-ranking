import gc
import sys
import time

import numpy as np
import torch
from fit import W, load
from safetensors.torch import load_file, save_file
from torch import nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(5)
torch.set_float32_matmul_precision("high")


def transform(X, knots=None):
    if knots is None:
        sub = X[np.random.default_rng(42).choice(len(X), min(len(X), 32768), replace=False)]
        qs = np.linspace(0, 1, 1025)
        knots = np.stack([np.nanquantile(col, qs) for col in sub.T], axis=0).astype("f")
        knots = torch.as_tensor(np.nan_to_num(knots), device=DEV)
    parts = []
    for start in range(0, len(X), 65536):
        x = torch.as_tensor(X[start : start + 65536], device=DEV).T.contiguous()
        missing = torch.isnan(x)
        x = torch.nan_to_num(x)
        h = torch.searchsorted(knots, x, right=True, out_int32=True)
        l = torch.searchsorted(knots, x, right=False, out_int32=True)
        p = ((l + h).float() / knots.shape[1] - 1).clamp(-0.9995, 0.9995)
        z = (1.41421356 * torch.erfinv(p)).masked_fill(missing, 0.0)
        parts.append(torch.cat([z, missing.float() * 0.55], dim=0).T.half().contiguous())
    return torch.cat(parts), knots


def batches(m):
    gs = np.minimum((m.size - 1) // 40, 2)
    result = []
    for b in np.unique(gs):
        groups = np.flatnonzero(gs == b)
        width = m.size[groups].max()
        ar = np.arange(width)
        mask = ar[None, :] < m.size[groups, None]
        ix = np.where(mask, m.start[groups, None] + ar[None, :], 0)
        result.append((torch.tensor(ix, device=DEV), torch.tensor(mask, device=DEV)))
    return result


class QueryNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(width, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(160, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.mix = nn.Sequential(
            nn.Linear(192, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.16), nn.Linear(96, 1)
        )

    def forward(self, x, valid):
        v = self.stem(x)
        ctx = (v * valid.unsqueeze(2)).sum(1, keepdim=True) / valid.sum(1, keepdim=True).unsqueeze(
            2
        )
        return self.mix(torch.cat([v, v - ctx], dim=2)).squeeze(2).float().masked_fill(~valid, -1e4)


def fit_net(data, y, batch, seed, epochs, eval_fn=None):
    torch.manual_seed(seed)
    net = QueryNet(data.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025)
    steps = sum((len(ix) + 127) // 128 for ix, _ in batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.002,
        epochs=epochs,
        steps_per_epoch=steps,
        pct_start=0.1,
        div_factor=4,
        final_div_factor=10,
    )
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        net.train()
        order = [
            (k, g)
            for k, (ix, _) in enumerate(batch)
            for g in torch.randperm(len(ix), device=DEV).split(128)
        ]
        rng.shuffle(order)
        for k, r in order:
            ix, mask = batch[k][0][r], batch[k][1][r]
            opt.zero_grad(set_to_none=True)
            out = net(data[ix].float(), mask)
            loss = -(out.log_softmax(1) * y[ix] * mask).sum() / len(ix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        if eval_fn and epoch in [2, 4, 6, 8, 10, 12, 16, 20, epochs]:
            eval_fn(net, epoch)
    return net


@torch.inference_mode()
def infer(net, data, batch):
    net.eval()
    out = torch.empty(len(data), device=DEV)
    for ids, valid in batch:
        for i in range(0, len(ids), 512):
            ix, mask = ids[i : i + 512], valid[i : i + 512]
            score = net(data[ix].float(), mask)
            out[ix[mask]] = score[mask]
    return out.cpu().numpy()


def run(cut, seeds, epochs, train=True):
    ts = time.time()
    extras = ["text", "context", "bert"]
    if train:
        X, m, F = load(list(range(cut)), extras)
        print("Neural", cut, DEV, X.shape, "loaded", time.time() - ts, flush=True)
        data, knots = transform(X)
        batch = batches(m)
        y = torch.as_tensor(m.weight, dtype=torch.float, device=DEV)
        del X, m
        gc.collect()
        print("Normalized", time.time() - ts, flush=True)
    else:
        knots = load_file(str(W / f"knots{cut}.safetensors"))["table"].to(DEV)
    if cut < 5:
        T, v, tf = load([cut], extras)
        assert tf == F
        test, _ = transform(T, knots)
        bt = batches(v)
        old = np.load(W / f"pred{cut}.npz")["a"]
        sem = np.load(W / f"ru_pred{cut}.npz")["a"]
        a = 0.5 * (old + sem)
        del T
        variants = {}

        def evaluate(net, epoch):
            pred = infer(net, test, bt)
            variants.setdefault(epoch, []).append(pred)
            if len(variants[epoch]) == len(seeds):
                pred = np.mean(variants[epoch], axis=0)
                print(
                    "epoch",
                    epoch,
                    "neural",
                    round(v.score(pred).mean(), 6),
                    "mix 35%",
                    round(v.score(0.65 * a + 0.35 * pred).mean(), 6),
                    "mix 50%",
                    round(v.score(0.5 * a + 0.5 * pred).mean(), 6),
                    flush=True,
                )

    nets = []
    for seed in seeds:
        if train:
            net = fit_net(data, y, batch, seed, epochs, evaluate if cut < 5 else None)
            print("Trained seed", seed, round(time.time() - ts, 1), flush=True)
            if cut == 5:
                save_file(net.state_dict(), str(W / f"ru_net{seed}.safetensors"))
                save_file({"table": knots}, str(W / f"knots{cut}.safetensors"))
        else:
            net = QueryNet(2 * len(knots)).to(DEV)
            net.load_state_dict(load_file(str(W / f"ru_net{seed}.safetensors")))
        nets.append(net)
    if cut < 5:
        np.savez(
            W / f"ru_nn{cut}.npz",
            idx=v.idx,
            **{f"p{k}": np.mean(group, axis=0) for k, group in variants.items()},
        )
    else:
        for day in [8, 9, 10, 11, 12]:
            T, v, tf = load([day], extras)
            test, _ = transform(T, knots)
            del T
            bt = batches(v)
            pred = np.mean([infer(net, test, bt) for net in nets], axis=0)
            np.savez(W / f"ru_nn{day}.npz", idx=v.idx, p12=pred)
            print("NN predicted", day, len(pred), flush=True)


if __name__ == "__main__":
    if "predict" in sys.argv:
        run(5, [73, 172, 301], 12, train=False)
    else:
        for cut in sys.argv[1:]:
            run(int(cut), [73, 172, 301], 12)
