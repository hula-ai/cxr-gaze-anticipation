#!/usr/bin/env python3
"""S2 of configs/cxr_gaze/s2_v1.json: a transformer over image, dictation so far and recent gaze that predicts which
finding the radiologist names in the next 2 s. Fit -> dev; the MIMIC test readings and EGD-CXR are not read.

  build                         rows of fit and dev (same rows as S1b)       -> artifacts/cxr_gaze/s2/rows_{fit,dev}.npz, feats.npy
  train  --variant NA|NB|NG --seed S                                          -> artifacts/cxr_gaze/s2/<variant>/s<S>/{model.pt,dev.npy,log.jsonl}
  logistic                      S1b logistic A and B refitted, dev probabilities -> artifacts/cxr_gaze/s2/logistic_{A,B}.npy
  report                        G5                                            -> artifacts/cxr_gaze/s2/report.json
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/cxr_gaze"
S2 = OUT / "s2"
spec = importlib.util.spec_from_file_location("field", ROOT / "scripts/cxr_gaze_field.py")
fieldmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fieldmod)
Dictation, RATE, DATA = fieldmod.Dictation, fieldmod.RATE, fieldmod.DATA
LEX_NAMES = [k for k in json.loads(fieldmod.S0.read_text())["lexicon"] if k != "note"]
NW, NGZ, GSTEP = 48, 40, 3
NLEX = len(Dictation.LEX)


def groups():
    """the 16 groups S1b scored, as lexicon indices"""
    names = json.loads((OUT / "s1b/result.json").read_text())["per_group"]
    return [LEX_NAMES.index(n) for n in names]


def inner(subject):
    return int(hashlib.sha1((subject + ":s2inner").encode()).hexdigest(), 16) % 10 == 0


def norm_word(w):
    return re.sub(r"[^a-z0-9]", "", w.lower()) or "<p>"


def reading_rows(r, vocab):
    words_csv = r.get("words_csv") or DATA / r["id"] / "timestamps_transcription.csv"  # test sets: own paths
    dc = Dictation(r["id"], words_csv)
    if not len(dc.s):
        return None
    W = list(csv.DictReader(open(words_csv)))
    wid = np.array([vocab.get(norm_word(w["word"]), 1) for w in W], np.int32)
    z = np.load(r.get("gaze30") or OUT / "prep/gaze30" / f"{r['id']}.npz")
    lexhit = dc.tags[:, len(Dictation.SP):]
    ts = np.arange(dc.s.min(), dc.e.max() + 1e-9, 0.5)  # as S1b
    n = len(ts)
    so_far = np.stack([(lexhit[dc.s <= t].sum(0) > 0) for t in ts]).astype(np.float32)
    lab = lambda a, b: np.stack([(lexhit[(dc.s > t + a) & (dc.s <= t + b)].sum(0) > 0) for t in ts]).astype(np.int8)
    words, wage = np.zeros((n, NW), np.int32), np.zeros((n, NW), np.float16)
    for i, t in enumerate(ts):
        k = np.flatnonzero(dc.s <= t)[-NW:]
        words[i, NW - len(k):] = wid[k]  # right-aligned: last slot = most recent word
        wage[i, NW - len(k):] = np.log1p(t - dc.s[k])
    last = np.floor(ts * RATE).astype(int)
    kb = last[:, None] - GSTEP * np.arange(NGZ - 1, -1, -1)[None]  # [n, 40] oldest .. newest
    inb = (kb >= 0) & (kb < len(z["valid"]))
    kc = np.clip(kb, 0, len(z["valid"]) - 1)
    gvalid = inb & z["valid"][kc]
    uv = np.stack([z["xy"][kc, 0] / float(z["aspect"]), z["xy"][kc, 1]], -1)
    uv = np.where(gvalid[..., None], np.clip(np.nan_to_num(uv), 0, 1), 0).astype(np.float16)
    shown = np.where(gvalid[..., None], np.nan_to_num(z["shown"][kc]), 0).astype(np.float16)
    return {"t": ts, "dstate": np.concatenate([dc(ts), so_far], 1).astype(np.float32), "words": words, "wage": wage,
            "uv": uv, "gvalid": gvalid, "shown": shown, "y": lab(0, 2), "y1": lab(0, 1), "y2": lab(1, 2)}


def build():
    rows = json.loads((OUT / "prep/readings.json").read_text())
    S2.mkdir(parents=True, exist_ok=True)
    counts = {}
    for r in rows:
        if r["partition"] == "fit" and not inner(r["subject"]):
            W = list(csv.DictReader(open(DATA / r["id"] / "timestamps_transcription.csv")))
            for w in W:
                counts[norm_word(w["word"])] = counts.get(norm_word(w["word"]), 0) + 1
    vocab = {w: i + 2 for i, w in enumerate(sorted(w for w, c in counts.items() if c >= 2))}  # 0 pad, 1 UNK
    (S2 / "vocab.json").write_text(json.dumps(vocab) + "\n")
    dicoms = sorted({r["dicom"] for r in rows})
    img = {d: i for i, d in enumerate(dicoms)}
    feats = np.lib.format.open_memmap(S2 / "feats.partial.npy", "w+", np.float16, (len(dicoms), 384, 32, 32))
    for d, i in img.items():
        feats[i] = np.load(OUT / "features" / f"{d}.npy")
    feats.flush()
    del feats
    (S2 / "feats.partial.npy").replace(S2 / "feats.npy")
    for part in ("fit", "dev"):
        acc = {}
        for r in rows:
            if r["partition"] != part:
                continue
            o = reading_rows(r, vocab)
            if o is None:
                continue
            n = len(o["t"])
            o.update(img=np.full(n, img[r["dicom"]], np.int32), subject=np.array([r["subject"]] * n),
                     reading=np.array([r["id"]] * n), inner=np.full(n, part == "fit" and inner(r["subject"])))
            for k, v in o.items():
                acc.setdefault(k, []).append(v)
        acc = {k: np.concatenate(v) for k, v in acc.items()}
        np.savez(S2 / f"rows_{part}.npz", **acc)
        print(json.dumps({"partition": part, "rows": len(acc["t"]), "inner": int(acc["inner"].sum()),
                          "readings": len(np.unique(acc["reading"])), "vocab": len(vocab) + 2}), flush=True)


def auroc(y, p):
    from scipy.stats import rankdata
    pos = y.sum()
    if pos == 0 or pos == len(y):
        return float("nan")
    r = rankdata(p)
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


def make_net(vocab_size, variant):
    import torch
    from torch import nn
    D = 192
    lag = variant.endswith("L")  # S6 (s6_lag_v1.json): per-group lag kernel over the gaze tokens
    variant = variant.rstrip("L")

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            # S3 (s3_v1.json): RAD-DINO + frozen RadBERT states; S4 (s4_v1.json): RadBERT fine-tuned inside the model
            # S5 (s5_v1.json): S3 with the MIMIC-tuned causal RadBERT states + one token of its 16 prior logits
            base, self.s3, self.ft = variant.rstrip("345"), variant[-1] in "345", variant.endswith("4")
            self.p5 = variant.endswith("5")
            self.text, self.gaze = base in ("NA", "NB"), base in ("NB", "NG")
            fdim = 768 if self.s3 else 384
            self.img = nn.Linear(fdim, D)
            self.imgpos = nn.Parameter(torch.randn(256, D) * 0.02)
            self.dstate = nn.Linear(Dictation.DIM + NLEX, D)
            if self.text:
                self.wemb = nn.Embedding(vocab_size, D, padding_idx=0)
                self.wpos = nn.Parameter(torch.randn(NW, D) * 0.02)
                self.wage = nn.Linear(1, D)
                if self.s3:
                    self.rtext = nn.Linear(768, D)
                    self.rpos = nn.Parameter(torch.randn(32, D) * 0.02)
                if self.p5:
                    self.prior = nn.Linear(16, D)
                if self.ft:
                    self.bert = s3mod().radbert()[1]
            if self.gaze:
                self.gfeat = nn.Linear(fdim, D)
                self.gloc = nn.Linear(16 + 4, D)
                self.gpos = nn.Parameter(torch.randn(NGZ, D) * 0.02)
            self.lag = lag and self.gaze
            if self.lag:  # zero-initialised: at step 0 the model equals its base
                self.lagw = nn.Parameter(torch.zeros(len(groups()), NGZ))
                self.lagv = nn.Parameter(torch.zeros(len(groups()), D))
                self.lagnorm = nn.LayerNorm(D)
            self.kind = nn.Embedding(5, D)
            self.cls = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            layer = nn.TransformerEncoderLayer(D, 4, 4 * D, 0.1, activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, len(groups())))

        def forward(self, F, b):
            """F [B,384,32,32] image features; b dict of batch tensors"""
            B = F.shape[0]
            tok = [self.cls.expand(B, -1, -1)]
            pad = [torch.zeros(B, 1, dtype=torch.bool, device=F.device)]
            ds = b["dstate"]
            if not self.text:  # NG: only speaking, pause, log word count
                ds = torch.cat([ds[:, :3], torch.zeros_like(ds[:, 3:])], 1)
            tok.append((self.dstate(ds) + self.kind.weight[0])[:, None])
            pad.append(pad[0])
            im = (nn.functional.avg_pool2d(F, 2) if F.shape[-1] == 32 else nn.functional.adaptive_avg_pool2d(F, 16))
            im = im.flatten(2).transpose(1, 2)
            tok.append(self.img(im) + self.imgpos + self.kind.weight[1])
            pad.append(torch.zeros(B, 256, dtype=torch.bool, device=F.device))
            if self.text:
                w = b["words"].long()
                tok.append(self.wemb(w) + self.wpos + self.wage(b["wage"][..., None]) + self.kind.weight[2])
                pad.append(w == 0)
                if self.ft:
                    tid, tlen = b["tid"].long(), b["tlen"].long()
                    att = (torch.arange(tid.shape[1], device=F.device)[None] < tlen[:, None]).long()
                    hs = self.bert(input_ids=tid, attention_mask=att).last_hidden_state
                    pos = tlen[:, None] - 32 + torch.arange(32, device=F.device)[None]  # last 32 positions, right-aligned
                    rpad = pos < 0
                    rt = hs.gather(1, pos.clamp(min=0)[..., None].expand(-1, -1, hs.shape[-1]))
                    tok.append(self.rtext(rt.float()) + self.rpos + self.kind.weight[4])
                    pad.append(rpad)
                elif self.s3:
                    tok.append(self.rtext(b["rtok"].float()) + self.rpos + self.kind.weight[4])
                    pad.append(b["rpad"])
                if self.p5:
                    tok.append((self.prior(b["prior"].float()) + self.kind.weight[4])[:, None])
                    pad.append(pad[0])
            if self.gaze:
                uv = b["uv"]
                g = nn.functional.grid_sample(F, (uv * 2 - 1)[:, :, None], align_corners=False)[..., 0].transpose(1, 2)
                fr = (2 ** torch.arange(4, device=F.device).float() * math.pi)
                ang = uv[..., None] * fr  # [B,40,2,4]
                four = torch.cat([ang.sin(), ang.cos()], -1).flatten(2)
                e = self.gfeat(g) + self.gloc(torch.cat([four, b["shown"]], -1))
                if POOL:  # s22: gaze-weighted mean of the token embeddings (no per-token position), one token
                    m = b["gvalid"][..., None].to(e.dtype)
                    tok.append((e * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1) + self.kind.weight[3])
                    pad.append(~b["gvalid"].any(1, keepdim=True))
                else:
                    tok.append(e + self.gpos + self.kind.weight[3])
                    pad.append(~b["gvalid"])
            h = self.enc(torch.cat(tok, 1), src_key_padding_mask=torch.cat(pad, 1))
            out = self.head(h[:, 0])
            if self.lag:  # gaze tokens are the last NGZ tokens, oldest .. newest
                hg = self.lagnorm(h[:, -NGZ:].float())
                logits = self.lagw[None].float() + torch.where(b["gvalid"][:, None, :], 0.0, -1e4)
                w = torch.softmax(logits, -1) * b["gvalid"][:, None, :].any(-1, keepdim=True)
                out = out + (torch.einsum("bgt,btd->bgd", w, hg) * self.lagv[None].float()).sum(-1)
            return out
    return Net()


POOL = False  # s22_pool_v1.json: one mean-pooled gaze token (set by train(..., gaze_tf='pool') or by the evaluator)


def s3mod():
    spec3 = importlib.util.spec_from_file_location("s3", ROOT / "scripts/cxr_gaze_s3.py")
    m = importlib.util.module_from_spec(spec3)
    spec3.loader.exec_module(m)
    return m


def load_rows(part):
    return dict(np.load(S2 / f"rows_{part}.npz"))


def gaze_transform(d, kind, seed):
    """s19 E6, in place on a rows dict: 'last' keeps only the newest valid gaze token; 'shuffle' permutes the 40 tokens
    of each row (uv, shown, gvalid together)"""
    gv = d["gvalid"]
    if kind == "last":
        idx = np.where(gv.any(1), gv.shape[1] - 1 - np.argmax(gv[:, ::-1], 1), -1)
        keep = np.zeros_like(gv)
        r = np.flatnonzero(idx >= 0)
        keep[r, idx[r]] = True
        d["gvalid"] = gv & keep
    elif kind == "nowindow":  # s20_round3_v1.json E11: displayed window = full image on every valid token
        d["shown"] = np.where(gv[..., None], np.array([0, 0, 1, 1], d["shown"].dtype), 0).astype(d["shown"].dtype)
    elif kind == "shuffle":
        rng = np.random.default_rng(20261201 + seed)
        perm = np.argsort(rng.random(gv.shape), 1)
        for k in ("uv", "gvalid", "shown"):
            d[k] = np.take_along_axis(d[k], perm[..., None] if d[k].ndim == 3 else perm, 1)


def train(variant, seed, mismatch=False, gaze_tf=None):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev_ = torch.device("cuda")
    G = groups()
    vocab = json.loads((S2 / "vocab.json").read_text())
    core = variant.rstrip("L")
    s5 = core.endswith("5")
    s3, s4 = core.endswith("3") or s5, core.endswith("4")
    root = S2.parent / ("s5" if s5 else "s3" if s3 else "s4" if s4 else "s2")
    feats = torch.from_numpy(np.load(S2.parent / ("s3/feats_rad.npy" if s3 or s4 else "s2/feats.npy"))).to(dev_)
    keys = ("dstate", "words", "wage", "uv", "gvalid", "shown", "img") + (("rtok", "rpad") if s3 else ()) + (
        ("tid", "tlen") if s4 else ()) + (("prior",) if s5 else ())

    def tensors(d, sel):
        out = {k: torch.from_numpy(d[k][sel]).to(dev_) for k in keys}
        for k in ("wage", "uv", "shown"):
            out[k] = out[k].float()
        return out
    fit, dev = load_rows("fit"), load_rows("dev")
    if s3:
        for part, d in (("fit", fit), ("dev", dev)):
            z = np.load(root / f"text_{part}.npz")
            assert len(z["rtok"]) == len(d["y"])
            d["rtok"], d["rpad"] = z["rtok"], z["rpad"]
            if s5:
                d["prior"] = z["prior"]
    if s4:
        for part, d in (("fit", fit), ("dev", dev)):
            z = np.load(S2.parent / f"s4/textids_{part}.npz")
            assert len(z["tid"]) == len(d["y"])
            d["tid"], d["tlen"] = z["tid"], z["tlen"]
    if mismatch:  # s7_mismatch_v1.json: gaze of a row of another reading of another image, same partition
        for d in (fit, dev):
            rng = np.random.default_rng(20261125)
            n_ = len(d["y"])
            src = rng.integers(0, n_, n_)
            for _ in range(100):
                bad = (d["img"][src] == d["img"]) | (d["reading"][src] == d["reading"])
                if not bad.any():
                    break
                src[bad] = rng.integers(0, n_, int(bad.sum()))
            assert not ((d["img"][src] == d["img"]) | (d["reading"][src] == d["reading"])).any()
            for k in ("uv", "gvalid", "shown"):
                d[k] = d[k][src]
    global POOL
    POOL = gaze_tf == "pool"
    if gaze_tf and gaze_tf != "pool":  # s19_gazeform_v1.json E6
        for part, d in (("fit", fit), ("dev", dev)):
            gaze_transform(d, gaze_tf, {"fit": 1, "dev": 2}[part])
    tr, iv = ~fit["inner"], fit["inner"]
    Ttr, Tiv, Tdev = tensors(fit, tr), tensors(fit, iv), tensors(dev, slice(None))
    Ytr = torch.from_numpy(fit["y"][tr][:, G].astype(np.float32)).to(dev_)
    Yiv = fit["y"][iv][:, G]
    net = make_net(len(vocab) + 2, variant).to(dev_)
    if s4:
        bert = [p for n_, p in net.named_parameters() if n_.startswith("bert.")]
        rest = [p for n_, p in net.named_parameters() if not n_.startswith("bert.")]
        opt = torch.optim.AdamW([{"params": rest, "lr": 3e-4, "weight_decay": 0.05},
                                 {"params": bert, "lr": 2e-5, "weight_decay": 0.01}])
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
    epochs, bs = 12, 256
    n = len(Ytr)
    steps = epochs * math.ceil(n / bs)
    warm = math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    scaler = torch.cuda.amp.GradScaler()
    out = root / (variant + ("_mis" if mismatch else "") + (f"_{gaze_tf}" if gaze_tf else "")) / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")

    def predict(T):
        net.eval()
        ps = []
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            for i in range(0, len(T["img"]), 1024):
                b = {k: v[i:i + 1024] for k, v in T.items()}
                ps.append(torch.sigmoid(net(feats[b["img"].long()].float(), b).float()).cpu().numpy())
        net.train()
        return np.concatenate(ps)
    best, started = -1.0, time.monotonic()
    gen = torch.Generator(device=dev_)
    gen.manual_seed(seed)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=dev_, generator=gen)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            b = {k: v[idx] for k, v in Ttr.items()}
            with torch.autocast("cuda", torch.float16):
                logits = net(feats[b["img"].long()].float(), b)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), Ytr[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss) * len(idx)
        piv = predict(Tiv)
        auc = float(np.nanmean([auroc(Yiv[:, j], piv[:, j]) for j in range(len(G))]))
        rec = {"epoch": epoch, "train_bce": tot / n, "inner_auc": auc, "s": round(time.monotonic() - started)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if auc > best:
            best = auc
            torch.save(net.state_dict(), out / "model.pt")
            np.save(out / "dev.npy", predict(Tdev).astype(np.float32))
            (out / "run.json").write_text(json.dumps({"variant": variant, "seed": seed, "best_epoch": epoch,
                                                      "inner_auc": auc, "config": f"configs/cxr_gaze/{'s3' if s3 else 's4' if s4 else 's2'}_v1.json"}) + "\n")


def logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    spec_b = importlib.util.spec_from_file_location("s1b", ROOT / "scripts/cxr_gaze_s1b.py")
    s1b = importlib.util.module_from_spec(spec_b)
    spec_b.loader.exec_module(s1b)
    G = groups()
    rows = json.loads((OUT / "prep/readings.json").read_text())
    data = {}
    for part in ("fit", "dev"):
        A, B, Y = [], [], []
        for r in rows:
            if r["partition"] == part:
                o = s1b.rows_of(r)
                if o is not None:
                    A.append(o[0]), B.append(o[1]), Y.append(o[2])
        data[part] = (np.concatenate(A), np.concatenate(B), np.concatenate(Y))
    dev = load_rows("dev")
    assert np.array_equal(data["dev"][2], dev["y"]), "S1b and S2 dev rows differ"
    for name, k in (("A", 0), ("B", 1)):
        P = np.zeros((len(dev["y"]), len(G)), np.float32)
        for j, g in enumerate(G):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
            m.fit(data["fit"][k], data["fit"][2][:, g])
            P[:, j] = m.predict_proba(data["dev"][k])[:, 1]
        np.save(S2 / f"logistic_{name}.npy", P)
        print(name, float(np.mean([auroc(dev["y"][:, g], P[:, j]) for j, g in enumerate(G)])), flush=True)


def report():
    G = groups()
    dev = load_rows("dev")
    preds = {"logistic_A": np.load(S2 / "logistic_A.npy"), "logistic_B": np.load(S2 / "logistic_B.npy")}
    runs = {}
    for v in ("NA", "NB", "NG"):
        seeds = [S2 / v / f"s{s}" for s in (0, 1, 2) if (S2 / v / f"s{s}/dev.npy").exists()]
        if seeds:
            preds[v] = np.mean([np.load(p / "dev.npy") for p in seeds], 0)
            runs[v] = [json.loads((p / "run.json").read_text()) for p in seeds]
    subj = dev["subject"]
    subjects = np.unique(subj)
    idx = {s: np.flatnonzero(subj == s) for s in subjects}
    rng = np.random.default_rng(20261123)
    draws = [np.concatenate([idx[s] for s in rng.choice(subjects, len(subjects))]) for _ in range(2000)]

    def macro(P, Y, rows=slice(None)):
        a = [auroc(Y[rows, g], P[rows, j]) for j, g in enumerate(G)]
        return float(np.nanmean(a)), a

    def compare(a, b, Y=dev["y"]):
        da, pa = macro(preds[a], Y)
        db, pb = macro(preds[b], Y)
        boot = [macro(preds[a], Y, r)[0] - macro(preds[b], Y, r)[0] for r in draws]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        per = [x - y for x, y in zip(pa, pb)]
        return {"diff": da - db, "ci95": [float(lo), float(hi)], "groups_positive": int(sum(d > 0 for d in per)),
                "per_group": {LEX_NAMES[g]: float(d) for g, d in zip(G, per)}}
    res = {"config": "configs/cxr_gaze/s2_v1.json", "rows_dev": int(len(subj)), "subjects_dev": int(len(subjects)),
           "runs": runs, "macro_auc": {k: macro(p, dev["y"])[0] for k, p in preds.items()}}
    pairs = [("NB", "logistic_B"), ("NB", "NA"), ("NA", "logistic_A"), ("NG", "logistic_B"), ("NB", "NG")]
    res["compare"] = {f"{a}-{b}": compare(a, b) for a, b in pairs if a in preds and b in preds}
    if "NA" in preds and "NB" in preds:
        res["horizons_NB-NA"] = {h: {"NB": macro(preds["NB"], dev[h])[0], "NA": macro(preds["NA"], dev[h])[0]}
                                 for h in ("y1", "y2")}
        s, g = res["compare"]["NB-logistic_B"], res["compare"]["NB-NA"]
        res["G5"] = {"stronger": bool(s["diff"] > 0 and s["ci95"][0] > 0),
                     "gaze_still_adds": bool(g["diff"] > 0 and g["ci95"][0] > 0 and g["groups_positive"] >= 2 * len(G) / 3)}
    (S2 / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("runs",)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("build", "train", "logistic", "report"))
    ap.add_argument("--variant", choices=("NA", "NB", "NG", "NA3", "NB3", "NG3", "NA4", "NB4", "NA5", "NB5", "NB3L", "NB5L"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mismatch", action="store_true", help="s7_mismatch_v1.json: gaze from another reading of another image")
    ap.add_argument("--gaze-tf", choices=("last", "shuffle", "nowindow", "pool"), help="s19_gazeform_v1.json E6; s20 E11")
    a = ap.parse_args()
    {"build": build, "train": lambda: train(a.variant, a.seed, a.mismatch, a.gaze_tf), "logistic": logistic, "report": report}[a.stage]()


if __name__ == "__main__":
    main()
