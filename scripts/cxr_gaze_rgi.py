#!/usr/bin/env python3
"""RadGazeIntent-style baseline (configs/cxr_gaze/rgi_v1.json): image + fixation sequence, no dictation, run causally on
next-finding anticipation. Re-implemented from Pham et al. (ACM MM 2025); deviations are listed in the config.

  fix                       fixation index per row of every set          -> artifacts/cxr_gaze/rgi/fix_<set>.npz
  train --setting P|R --seed S                                           -> artifacts/cxr_gaze/rgi/<setting>/s<S>/{model.pt,run.json,log.jsonl}
  score                     chosen setting on dev and both test sets; NG3 on the test sets -> artifacts/cxr_gaze/rgi/pred_*.npy
  report                                                                 -> artifacts/cxr_gaze/rgi/report.json
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s2 = load("s2", "cxr_gaze_s2.py")
OUT = s2.OUT
RG = OUT / "rgi"
T = OUT / "test"
EGD = (DATA_ROOT / "egd-cxr/physionet/1.0.0")
NF, D = 64, 384
SETS = ("fit", "dev", "reflacx_test", "egd_cxr")


def rows_of(st):
    return dict(np.load(s2.S2 / f"rows_{st}.npz")) if st in ("fit", "dev") else dict(np.load(T / f"rows_{st}.npz"))


def feats_file(st):
    return OUT / "s3/feats_rad.npy" if st in ("fit", "dev") else T / f"feats_rad_{st}.npy"


def fixations():
    """per reading: start, end, u, v (normalised), fixations inside the image only"""
    out = {}
    for r in json.loads((OUT / "prep/readings.json").read_text()) + [
            r for r in json.loads((T / "readings.json").read_text()) if r["set"] == "reflacx_test"]:
        F = list(csv.DictReader(open(s2.DATA / r["id"] / "fixations.csv")))
        a = np.array([[float(f["timestamp_start_fixation"]), float(f["timestamp_end_fixation"]),
                       float(f["x_position"]) / r["W"], float(f["y_position"]) / r["H"]] for f in F]).reshape(-1, 4)
        out[r["id"]] = a
    import pandas as pd
    egd = {r["dicom"]: r for r in json.loads((T / "readings.json").read_text()) if r["set"] == "egd_cxr"}
    f = pd.read_csv(EGD / "fixations.csv", usecols=["DICOM_ID", "FPOGS", "FPOGD", "FPOGV", "X_ORIGINAL", "Y_ORIGINAL"])
    for d, g in f.groupby("DICOM_ID"):
        if d in egd:
            r = egd[d]
            s, dur = g["FPOGS"].to_numpy(float), g["FPOGD"].to_numpy(float)
            out[r["id"]] = np.stack([s, s + dur, g["X_ORIGINAL"].to_numpy(float) / r["W"],
                                     g["Y_ORIGINAL"].to_numpy(float) / r["H"]], 1)[g["FPOGV"].to_numpy() == 1]
    for k, a in out.items():
        a = a[np.argsort(a[:, 0], kind="stable")]
        out[k] = a[(a[:, 2] >= 0) & (a[:, 2] < 1) & (a[:, 3] >= 0) & (a[:, 3] < 1)]
    return out


def fix():
    RG.mkdir(parents=True, exist_ok=True)
    fx = fixations()
    for st in SETS:
        d = rows_of(st)
        rids = np.unique(d["reading"])
        flat, off = [], {}
        n = 0
        for rid in rids:
            off[rid] = n
            flat.append(fx[rid])
            n += len(fx[rid])
        flat = np.concatenate(flat).astype(np.float32)
        hi = np.zeros(len(d["t"]), np.int64)
        lo = np.zeros(len(d["t"]), np.int64)
        for i, (rid, t) in enumerate(zip(d["reading"], d["t"])):
            a = fx[rid]
            k = int(np.searchsorted(a[:, 0], t, side="right"))
            hi[i], lo[i] = off[rid] + k, off[rid] + max(0, k - NF)
        np.savez(RG / f"fix_{st}.npz", flat=flat, lo=lo, hi=hi, t=d["t"].astype(np.float32))
        print(json.dumps({"set": st, "rows": len(lo), "fixations": len(flat),
                          "mean_seq": float((hi - lo).mean()), "empty_rows": int((hi == lo).sum())}), flush=True)


def sincos2d(uv, dim):
    """uv [...,2] in [0,1] -> [..., dim] sinusoidal (dim/4 frequencies per axis, sin and cos)"""
    import torch
    q = dim // 4
    fr = torch.exp(torch.arange(q, device=uv.device) * (-math.log(1000.0) / q)) * 100.0
    a = uv[..., :1] * fr, uv[..., 1:] * fr
    return torch.cat([a[0].sin(), a[0].cos(), a[1].sin(), a[1].cos()], -1)


def sincos1d(n, dim, device):
    import torch
    pos = torch.arange(n, device=device).float()[:, None]
    fr = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim, device=device)
    pe[:, 0::2], pe[:, 1::2] = (pos * fr).sin(), (pos * fr).cos()
    return pe


def make_rgi():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, cross):
            super().__init__()
            self.n1, self.att = nn.LayerNorm(D), nn.MultiheadAttention(D, 8, dropout=0.1, batch_first=True)
            self.cross = cross
            if cross:
                self.n2, self.catt = nn.LayerNorm(D), nn.MultiheadAttention(D, 8, dropout=0.1, batch_first=True)
            self.n3 = nn.LayerNorm(D)
            self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * D, D))

        def forward(self, x, mask=None, pad=None, mem=None, mem_pad=None):
            h = self.n1(x)
            x = x + self.att(h, h, h, attn_mask=mask, key_padding_mask=pad, need_weights=False)[0]
            if self.cross:
                h = self.n2(x)
                x = x + self.catt(h, mem, mem, key_padding_mask=mem_pad, need_weights=False)[0]
            return x + self.ff(self.n3(x))

    class RGI(nn.Module):
        def __init__(self):
            super().__init__()
            self.periph, self.fovea = nn.Linear(768, D), nn.Linear(768, D)
            self.dur = nn.Linear(1, D)
            self.empty = nn.Parameter(torch.randn(1, 1, D) * 0.02)  # stands for "no fixation yet"
            self.enc = nn.ModuleList([Block(False) for _ in range(4)])
            self.dec = nn.ModuleList([Block(True) for _ in range(6)])
            self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, len(s2.groups())))

        def forward(self, F, uv, dur, valid):
            """F [B,768,37,37]; uv [B,NF,2]; dur [B,NF]; valid [B,NF] (right-aligned: last slot = latest fixation)"""
            B, dev = F.shape[0], F.device
            P = nn.functional.adaptive_avg_pool2d(F, 8).flatten(2).transpose(1, 2)  # [B,64,768]
            g = (torch.arange(8, device=dev).float() + 0.5) / 8
            puv = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(64, 2)
            p = self.periph(P) + sincos2d(puv, D)
            fov = nn.functional.grid_sample(F, (uv * 2 - 1)[:, :, None], align_corners=False)[..., 0].transpose(1, 2)
            f = self.fovea(fov) + sincos2d(uv, D) + sincos1d(NF, D, dev) + self.dur(torch.log1p(dur)[..., None])
            f = torch.where(valid[..., None], f, self.empty.expand(B, NF, D))
            x = torch.cat([p, f], 1)
            n = 64 + NF
            mask = torch.ones(n, n, dtype=torch.bool, device=dev)  # True = blocked
            mask[:, :64] = False  # every token sees the peripheral tokens
            mask[64:, 64:] = torch.ones(NF, NF, dtype=torch.bool, device=dev).triu(1)  # fixations: causal, incl. self
            pad = torch.cat([torch.zeros(B, 64, dtype=torch.bool, device=dev), ~valid], 1)
            pad[:, -1] = False  # the read-out slot is never masked (empty token when there is no fixation)
            for blk in self.enc:
                x = blk(x, mask=mask, pad=pad)
            e = x[:, 64:]
            mem = nn.functional.avg_pool1d(e.transpose(1, 2), 5, 2, padding=2).transpose(1, 2)  # pooling attention keys
            # a pooled key is masked only when its whole window is padding
            mem_pad = -nn.functional.max_pool1d(-(pad[:, 64:]).float()[:, None], 5, 2, padding=2)[:, 0] > 0.5
            mem_pad[:, -1] = False
            cm = torch.ones(NF, NF, dtype=torch.bool, device=dev).triu(1)
            for blk in self.dec:  # padding slots hold the finite "empty" encoding, so causal masking alone is safe
                e = blk(e, mask=cm, mem=mem, mem_pad=mem_pad)
            return self.head(e[:, -1])
    return RGI()


class Data:
    def __init__(self, st, device):
        import torch
        z = np.load(RG / f"fix_{st}.npz")
        d = rows_of(st)
        self.st, self.n = st, len(z["lo"])
        self.flat = torch.from_numpy(z["flat"]).to(device)
        self.lo, self.hi = torch.from_numpy(z["lo"]).to(device), torch.from_numpy(z["hi"]).to(device)
        self.t = torch.from_numpy(z["t"]).to(device)
        self.img = torch.from_numpy(d["img"]).long().to(device)
        self.y = d["y"][:, s2.groups()]
        self.feats = torch.from_numpy(np.load(feats_file(st))).to(device)
        self.dev = device

    def batch(self, idx):
        import torch
        hi, lo, t = self.hi[idx], self.lo[idx], self.t[idx]
        k = hi[:, None] - NF + torch.arange(NF, device=self.dev)[None]  # right-aligned
        valid = k >= lo[:, None]
        f = self.flat[k.clamp(min=0)]
        start, end = f[..., 0], torch.minimum(f[..., 1], t[:, None])
        dur = (end - start).clamp(min=0) * valid
        uv = torch.where(valid[..., None], f[..., 2:4], torch.zeros_like(f[..., 2:4]))
        return self.feats[self.img[idx]].float(), uv, dur, valid


def predict(net, data):
    import torch
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for i in range(0, data.n, 512):
            idx = torch.arange(i, min(i + 512, data.n), device=data.dev)
            out.append(torch.sigmoid(net(*data.batch(idx)).float()).cpu().numpy())
    net.train()
    return np.concatenate(out)


def macro(y, p):
    return float(np.nanmean([s2.auroc(y[:, j], p[:, j]) for j in range(y.shape[1])]))


def train(setting, seed):
    import torch
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    fit = Data("fit", dev)
    inner = np.load(s2.S2 / "rows_fit.npz")["inner"]
    tr = torch.from_numpy(np.flatnonzero(~inner)).to(dev)
    iv_idx = np.flatnonzero(inner)
    Ytr = torch.from_numpy(fit.y.astype(np.float32)).to(dev)
    net = make_rgi().to(dev)
    if setting == "P":
        opt = torch.optim.AdamW(net.parameters(), lr=1e-5)
        bs, steps, eval_every = 32, 4000, 4000
        sched = None
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
        bs = 256
        per = math.ceil(len(tr) / bs)
        steps, eval_every = 12 * per, per
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / per if s < per else
                                                  0.5 * (1 + math.cos(math.pi * (s - per) / (steps - per))))
    scaler = torch.cuda.amp.GradScaler()
    out = RG / setting / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    best, started, perm, pos = -1.0, time.monotonic(), None, 0

    def inner_auc():
        net.eval()
        ps = []
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            for i in range(0, len(iv_idx), 512):
                idx = torch.from_numpy(iv_idx[i:i + 512]).to(dev)
                ps.append(torch.sigmoid(net(*fit.batch(idx)).float()).cpu().numpy())
        net.train()
        return macro(fit.y[iv_idx], np.concatenate(ps))
    for step in range(1, steps + 1):
        if perm is None or pos + bs > len(perm):
            perm, pos = tr[torch.randperm(len(tr), device=dev, generator=gen)], 0
        idx = perm[pos:pos + bs]
        pos += bs
        with torch.autocast("cuda", torch.float16):
            logits = net(*fit.batch(idx))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), Ytr[idx])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if sched:
            sched.step()
        if step % eval_every == 0:
            auc = inner_auc()
            rec = {"step": step, "loss": float(loss), "inner_auc": auc, "s": round(time.monotonic() - started)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if auc > best:
                best = auc
                torch.save(net.state_dict(), out / "model.pt")
                (out / "run.json").write_text(json.dumps({"setting": setting, "seed": seed, "step": step, "inner_auc": auc,
                                                          "config": "configs/cxr_gaze/rgi_v1.json"}) + "\n")


def score():
    import torch
    dev = torch.device("cuda")
    runs = {s: [json.loads((RG / s / f"s{k}/run.json").read_text()) for k in (0, 1, 2)] for s in ("P", "R")}
    chosen = max(runs, key=lambda s: np.mean([r["inner_auc"] for r in runs[s]]))
    (RG / "chosen.json").write_text(json.dumps({"chosen": chosen, "inner_auc": {s: [r["inner_auc"] for r in v]
                                                                                for s, v in runs.items()}}) + "\n")
    for st in ("dev", "reflacx_test", "egd_cxr"):
        data = Data(st, dev)
        ps = []
        for k in (0, 1, 2):
            net = make_rgi().to(dev)
            net.load_state_dict(torch.load(RG / chosen / f"s{k}/model.pt", map_location=dev, weights_only=True))
            ps.append(predict(net, data))
        np.save(RG / f"pred_{st}_RGI.npy", np.mean(ps, 0).astype(np.float32))
        print(json.dumps({"set": st, "chosen": chosen, "macro": macro(data.y, np.mean(ps, 0))}), flush=True)
        del data
    vocab = json.loads((s2.S2 / "vocab.json").read_text())  # NG3 on the test sets, frozen (rgi_v1.json scoring)
    for st in ("reflacx_test", "egd_cxr"):
        d = dict(np.load(T / f"rows_{st}.npz"))
        feats = torch.from_numpy(np.load(T / f"feats_rad_{st}.npy")).to(dev)
        keys = ("dstate", "words", "wage", "uv", "gvalid", "shown", "img")
        Tn = {k: torch.from_numpy(d[k]).to(dev) for k in keys}
        for k in ("wage", "uv", "shown"):
            Tn[k] = Tn[k].float()
        ps = []
        for k in (0, 1, 2):
            net = s2.make_net(len(vocab) + 2, "NG3").to(dev)
            net.load_state_dict(torch.load(OUT / f"s3/NG3/s{k}/model.pt", map_location=dev, weights_only=True))
            net.eval()
            o = []
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                for i in range(0, len(Tn["img"]), 1024):
                    b = {kk: v[i:i + 1024] for kk, v in Tn.items()}
                    o.append(torch.sigmoid(net(feats[b["img"].long()].float(), b).float()).cpu().numpy())
            ps.append(np.concatenate(o))
        np.save(RG / f"pred_{st}_NG3.npy", np.mean(ps, 0).astype(np.float32))


def report():
    G = s2.groups()
    res = {"config": "configs/cxr_gaze/rgi_v1.json", "chosen": json.loads((RG / "chosen.json").read_text())}
    for st in ("dev", "reflacx_test", "egd_cxr"):
        d = rows_of(st)
        Y = d["y"]
        if st == "dev":
            preds = {m: np.mean([np.load(OUT / f"s3/{m}/s{k}/dev.npy") for k in (0, 1, 2)], 0) for m in ("NB3", "NA3", "NG3")}
        else:
            preds = {m: np.load(T / f"pred_{st}_{m}.npy") for m in ("NB3", "NA3")}
            preds["NG3"] = np.load(RG / f"pred_{st}_NG3.npy")
        preds["RGI"] = np.load(RG / f"pred_{st}_RGI.npy")
        cols = [j for j, g in enumerate(G) if 0 < Y[:, g].sum() < len(Y)]
        subj = d["subject"]
        subjects = np.unique(subj)
        idx = {s: np.flatnonzero(subj == s) for s in subjects}
        rng = np.random.default_rng(20261123)
        draws = [np.concatenate([idx[s] for s in rng.choice(subjects, len(subjects))]) for _ in range(2000)]

        def mac(P, rows=slice(None)):
            return float(np.nanmean([s2.auroc(Y[rows, G[j]], P[rows, j]) for j in cols]))

        def compare(a, b):
            boot = [mac(preds[a], r) - mac(preds[b], r) for r in draws]
            return {"diff": mac(preds[a]) - mac(preds[b]), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])]}
        res[st] = {"macro_auc": {m: mac(p) for m, p in preds.items()},
                   "compare": {f"{a}-{b}": compare(a, b) for a, b in (("NB3", "RGI"), ("NG3", "RGI"), ("RGI", "NA3"))}}
    (RG / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    for st in ("dev", "reflacx_test", "egd_cxr"):
        print(st, {k: round(v, 4) for k, v in res[st]["macro_auc"].items()},
              {k: (round(v["diff"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in res[st]["compare"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fix", "train", "score", "report"))
    ap.add_argument("--setting", choices=("P", "R"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"fix": fix, "train": lambda: train(a.setting, a.seed), "score": score, "report": report}[a.stage]()


if __name__ == "__main__":
    main()
