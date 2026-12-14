#!/usr/bin/env python3
"""Official RadGazeIntent code (github.com/UARK-AICV/RadGazeIntent, pinned in $TOOLS_ROOT/RadGazeIntent)
adapted to causal next-finding anticipation: configs/cxr_gaze/rgi_official_v1.json.

  fix                 last 200 fixations started at or before t, per row of every set -> artifacts/cxr_gaze/rgi_official/fix_<set>.npz
  images              224x224 RGB per image of every set (official transform size)    -> artifacts/cxr_gaze/rgi_official/img_<set>.npy
  train --seed S      official model + hyperparameters, BCE at the last fixation      -> artifacts/cxr_gaze/rgi_official/s<S>/
  score               mean of the seeds on dev, REFLACX test, EGD-CXR                 -> artifacts/cxr_gaze/rgi_official/pred_<set>.npy
  report              NB3 - official RGI, paired patient bootstrap                    -> artifacts/cxr_gaze/rgi_official/report.json
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = (TOOLS_ROOT / "RadGazeIntent")
NF, BS, ITERS, EVERY = 200, 32, 4000, 500


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s2 = load("s2", "cxr_gaze_s2.py")
OUT = s2.OUT / "rgi_official"
SETS = ("fit", "dev", "reflacx_test", "egd_cxr")


def rows_of(st):
    te = s2.OUT / "test"
    return dict(np.load(s2.S2 / f"rows_{st}.npz")) if st in ("fit", "dev") else dict(np.load(te / f"rows_{st}.npz"))


def fix():
    """A1: also the causal label of every fixation (groups named in (s_k, s_k + 2 s]) as a 16-bit mask"""
    rgi = load("rgi", "cxr_gaze_rgi.py")
    te = load("te", "cxr_gaze_test.py")
    fx = rgi.fixations()
    G = s2.groups()
    nsp = len(s2.Dictation.SP)
    test_paths = {r["id"]: r["words_csv"] for r in json.loads((te.T / "readings.json").read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    for st in SETS:
        d = rows_of(st)
        uv = np.zeros((len(d["t"]), NF, 2), np.float32)
        n = np.zeros(len(d["t"]), np.int32)
        fl = np.zeros((len(d["t"]), NF), np.uint16)
        dic = {}
        for i, (rid, t) in enumerate(zip(d["reading"], d["t"])):
            if rid not in dic:
                dc = s2.Dictation(rid, test_paths.get(rid))
                hit = dc.tags[:, nsp:][:, G] > 0 if len(dc.s) else np.zeros((0, len(G)), bool)
                dic[rid] = (dc.s, hit)
            ws, hit = dic[rid]
            a = fx[rid]
            k = int(np.searchsorted(a[:, 0], t, side="right"))
            sl = a[max(0, k - NF):k]
            seq = sl[:, 2:4]
            n[i] = len(seq)
            if len(seq):
                uv[i, :len(seq)] = seq
                uv[i, len(seq):] = seq[-1]  # official padding repeats the last fixation
                within = (ws[None] > sl[:, :1]) & (ws[None] <= sl[:, :1] + 2)  # [fixations, words]
                lab = (within.astype(np.int32) @ hit.astype(np.int32)) > 0     # [fixations, groups]
                fl[i, :len(seq)] = (lab * (1 << np.arange(len(G)))).sum(1)
        np.savez(OUT / f"fix_{st}.npz", uv=uv, n=n, fl=fl)
        print(json.dumps({"set": st, "rows": len(n), "mean_len": float(n.mean()), "empty": int((n == 0).sum())}), flush=True)


def images():
    from PIL import Image
    te = load("te", "cxr_gaze_test.py")
    prep = json.loads((s2.OUT / "prep/readings.json").read_text())
    test = json.loads((te.T / "readings.json").read_text())
    for st in SETS:
        if st in ("fit", "dev"):
            pngs = {r["dicom"]: r.get("png") or str(te.REFLACX_PNG / f"{r['dicom']}.png") for r in prep}
        else:
            pngs = {r["dicom"]: r["png"] for r in test if r["set"] == st}
        order = sorted(pngs)  # the img index order of the row files (s2 build / test rows_stage)
        arr = np.stack([np.asarray(Image.open(pngs[d]).convert("RGB").resize((224, 224), Image.BILINEAR), np.uint8)
                        for d in order])
        np.save(OUT / f"img_{st}.npy", arr)
        print(json.dumps({"set": st, "images": len(arr)}), flush=True)


def official():
    """official modules, with every torch.load restricted to tensors"""
    import torch
    real = torch.load
    torch.load = lambda *a, **k: real(*a, **{**k, "weights_only": True})
    sys.path.insert(0, str(REPO))
    from common.config import JsonConfig
    from common.utils import transform_fixations
    from radgazeintent.models import HumanAttnTransformer
    return JsonConfig, transform_fixations, HumanAttnTransformer


def make_model(device):
    import os
    JsonConfig, transform_fixations, HAT = official()
    os.chdir(REPO)  # the official configs name their backbone config and weights relative to the repository root
    hp = JsonConfig(str(REPO / "configs/base.json"))
    G = s2.groups()
    cat = {s2.LEX_NAMES[g]: j for j, g in enumerate(G)}
    m = HAT(hp.Data, num_decoder_layers=hp.Model.n_dec_layers, hidden_dim=hp.Model.embedding_dim, nhead=hp.Model.n_heads,
            catIds=cat, num_output_layers=hp.Model.num_output_layers, train_encoder=hp.Train.train_backbone,
            train_pixel_decoder=hp.Train.train_pixel_decoder, dropout=hp.Train.dropout, dim_feedforward=hp.Model.hidden_dim,
            parallel_arch=hp.Model.parallel_arch, dorsal_source=hp.Model.dorsal_source, num_encoder_layers=hp.Model.n_enc_layers,
            project_queries=hp.Train.project_queries, output_feature_map_name=hp.Model.output_feature_map_name).to(device)
    return m, hp, transform_fixations


class Data:
    def __init__(self, st, device):
        import torch
        z = np.load(OUT / f"fix_{st}.npz")
        self.uv, self.n = z["uv"], z["n"]
        self.fl = z["fl"] if "fl" in z else None
        self.img = torch.from_numpy(np.load(OUT / f"img_{st}.npy")).to(device)  # uint8 [N,224,224,3]
        d = rows_of(st)
        self.idx, self.y = d["img"].astype(np.int64), d["y"][:, s2.groups()].astype(np.float32)
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]

    def batch(self, rows, hp, tf):
        import torch
        im = self.img[torch.from_numpy(self.idx[rows]).to(self.device)].permute(0, 3, 1, 2).float() / 255
        im = (im - self.mean) / self.std
        n = torch.from_numpy(self.n[rows]).long()
        fixs = torch.from_numpy(self.uv[rows]) * 224 / 225  # official: pixel / (im_w + 1)
        pad = (torch.arange(NF)[None] >= n[:, None]).float()
        lo, hi = tf(fixs, pad, hp.Data, False, return_highres=True)
        last = (n - 1).clamp(min=0)
        return im, lo.to(self.device), hi.to(self.device), last.to(self.device)


def predict(m, hp, tf, data, rows=None):
    import torch
    rows = np.arange(len(data.idx)) if rows is None else rows
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            im, lo, hi, last = data.batch(rows[i:i + 64], hp, tf)
            lg = m(im, lo, lo == hp.Data.pad_idx, hi)["outputs_logit"]
            out.append(torch.sigmoid(lg[torch.arange(len(last)), last]).float().cpu().numpy())
    m.train()
    return np.concatenate(out)


def train(seed, lr=None, tag=None):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda")
    m, hp, tf = make_model(dev)
    fit = Data("fit", dev)
    inner = s2.load_rows("fit")["inner"]
    tr, iv = np.flatnonzero(~inner), np.flatnonzero(inner)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr or hp.Train.adam_lr, betas=tuple(hp.Train.adam_betas))
    bits = torch.tensor([1 << j for j in range(fit.y.shape[1])], device=dev, dtype=torch.int32)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ITERS)
    out = OUT / (tag or f"s{seed}")
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")
    best, started, perm, pos = -1.0, time.monotonic(), rng.permutation(tr), 0
    m.train()
    for it in range(1, ITERS + 1):
        if pos + BS > len(perm):
            perm, pos = rng.permutation(tr), 0
        rows = perm[pos:pos + BS]
        pos += BS
        im, lo, hi, last = fit.batch(rows, hp, tf)
        lg = m(im, lo, lo == hp.Data.pad_idx, hi)["outputs_logit"]
        # A1: dense causal supervision over all real fixations, as the official BCE over non-padding positions
        fl = torch.from_numpy(fit.fl[rows].astype(np.int32)).to(dev)
        tgt = ((fl[..., None] & bits) > 0).float()
        real = torch.arange(NF, device=dev)[None] < torch.from_numpy(fit.n[rows]).to(dev)[:, None]
        if real.any():
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lg[real], tgt[real])
        else:
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % EVERY == 0:
            p = predict(m, hp, tf, fit, iv)
            auc = float(np.nanmean([s2.auroc(fit.y[iv, j], p[:, j]) for j in range(p.shape[1])]))
            rec = {"iter": it, "loss": float(loss), "inner_auc": auc, "s": round(time.monotonic() - started)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if auc > best:
                best = auc
                torch.save({k: v for k, v in m.state_dict().items()}, out / "model.pt")
    (out / "run.json").write_text(json.dumps({"best_inner_auc": best, "iters": ITERS, "batch": BS, "max_fixations": NF,
                                              "lr": lr or hp.Train.adam_lr, "supervision": "dense causal (A1)"}) + "\n")


def score(prefix="s"):
    import torch
    dev = torch.device("cuda")
    for st in ("dev", "reflacx_test", "egd_cxr"):
        data = Data(st, dev)
        ps = []
        for seed in (0, 1, 2):
            m, hp, tf = make_model(dev)
            m.load_state_dict(torch.load(OUT / f"{prefix}{seed}/model.pt", map_location=dev, weights_only=True))
            ps.append(predict(m, hp, tf, data))
        np.save(OUT / f"pred_{st}.npy", np.mean(ps, 0).astype(np.float32))
        print(json.dumps({"set": st, "rows": len(ps[0])}), flush=True)


def report():
    te = s2.OUT / "test"
    G = s2.groups()
    res = {}
    for st in ("dev", "reflacx_test", "egd_cxr"):
        d = rows_of(st)
        Y = d["y"][:, G]
        nb3 = (np.mean([np.load(s2.OUT / f"s3/NB3/s{k}/dev.npy") for k in (0, 1, 2)], 0) if st == "dev"
               else np.load(te / f"pred_{st}_NB3.npy"))
        rgio = np.load(OUT / f"pred_{st}.npy")
        rgir = np.load(s2.OUT / f"rgi/pred_{st}_RGI.npy")
        macro = lambda P, r=slice(None): float(np.nanmean([s2.auroc(Y[r, j], P[r, j]) for j in range(len(G))]))
        subj = d["subject"]
        us = np.unique(subj)
        idx = {s: np.flatnonzero(subj == s) for s in us}
        rng = np.random.default_rng(20261123)
        draws = [np.concatenate([idx[s] for s in us[rng.integers(0, len(us), len(us))]]) for _ in range(2000)]
        diff = [macro(nb3, r) - macro(rgio, r) for r in draws]
        res[st] = {"NB3": macro(nb3), "RGI_official": macro(rgio), "RGI_reimplementation": macro(rgir),
                   "NB3-RGI_official": {"diff": macro(nb3) - macro(rgio), "ci95": [float(x) for x in np.percentile(diff, [2.5, 97.5])]}}
        print(st, json.dumps(res[st]), flush=True)
    (OUT / "report.json").write_text(json.dumps(res, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("fix", "images", "train", "score", "report"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--tag", help="run directory name (default s<seed>)")
    ap.add_argument("--prefix", default="s", help="score: run directories <prefix><seed>")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"fix": fix, "images": images, "train": lambda: train(a.seed, a.lr, a.tag), "score": lambda: score(a.prefix),
     "report": report}[a.stage]()


if __name__ == "__main__":
    main()
