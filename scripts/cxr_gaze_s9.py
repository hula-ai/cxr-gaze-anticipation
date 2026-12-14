#!/usr/bin/env python3
"""S9 of configs/cxr_gaze/s9_phase2_v1.json: Phase 2 GPU ablations and self-contained Sec. 2 asymmetry test.

  g2g       Self-contained Speech -> Gaze Transformer (no_text vs with_text vs pos_ctrl, 3 seeds) on 6x6 fixation 1s ahead
            -> artifacts/cxr_gaze/s9/g2g_report.json
  rgi_text  Dictation-augmented causal RadGazeIntent (RGI + 194k text prior, and RGI + NA5) fitted strictly on fit[inner]
            -> artifacts/cxr_gaze/s9/rgi_text_report.json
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


# ------------------------------------------------------------------ 2B: Self-contained Speech -> Gaze Transformer

def make_g2g_net(vocab_size, s2, use_text=False, pos_ctrl=False):
    import torch
    import torch.nn as nn
    D = 192
    NLEX = len(s2.Dictation.LEX)

    class G2GNet(nn.Module):
        """Identical 4-layer Transformer over RAD-DINO + 40 gaze history tokens (last 4 s) predicting the 6x6 cell
        of the fixation 1 s ahead (36-way softmax)."""
        def __init__(self):
            super().__init__()
            self.use_text = use_text
            self.pos_ctrl = pos_ctrl
            self.img = nn.Linear(768, D)
            self.imgpos = nn.Parameter(torch.randn(256, D) * 0.02)
            self.dstate = nn.Linear(s2.Dictation.DIM + NLEX, D)
            if use_text:
                self.wemb = nn.Embedding(vocab_size, D, padding_idx=0)
                self.wpos = nn.Parameter(torch.randn(s2.NW, D) * 0.02)
                self.wage = nn.Linear(1, D)
                self.rtext = nn.Linear(768, D)
                self.rpos = nn.Parameter(torch.randn(32, D) * 0.02)
                self.prior = nn.Linear(16, D)
            if pos_ctrl:
                self.qcue = nn.Linear(4, D)
            self.gfeat = nn.Linear(768, D)
            self.gloc = nn.Linear(16 + 4, D)
            self.gpos = nn.Parameter(torch.randn(s2.NGZ, D) * 0.02)
            self.kind = nn.Embedding(5, D)
            self.cls = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            layer = nn.TransformerEncoderLayer(D, 4, 4 * D, 0.1, activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 36))

        def forward(self, F, b):
            B = F.shape[0]
            tok = [self.cls.expand(B, -1, -1)]
            pad = [torch.zeros(B, 1, dtype=torch.bool, device=F.device)]
            ds = b["dstate"]
            if not self.use_text:
                ds = torch.cat([ds[:, :3], torch.zeros_like(ds[:, 3:])], 1)
            tok.append((self.dstate(ds) + self.kind.weight[0])[:, None])
            pad.append(pad[0])
            im = nn.functional.adaptive_avg_pool2d(F, 16).flatten(2).transpose(1, 2)
            tok.append(self.img(im) + self.imgpos + self.kind.weight[1])
            pad.append(torch.zeros(B, 256, dtype=torch.bool, device=F.device))
            if self.use_text:
                w = b["words"].long()
                tok.append(self.wemb(w) + self.wpos + self.wage(b["wage"][..., None]) + self.kind.weight[2])
                pad.append(w == 0)
                tok.append(self.rtext(b["rtok"].float()) + self.rpos + self.kind.weight[4])
                pad.append(b["rpad"])
                tok.append((self.prior(b["prior"].float()) + self.kind.weight[4])[:, None])
                pad.append(pad[0])
            if self.pos_ctrl:
                tok.append((self.qcue(b["qcue"].float()) + self.kind.weight[4])[:, None])
                pad.append(pad[0])
            uv = b["uv"]
            g = nn.functional.grid_sample(F, (uv * 2 - 1)[:, :, None], align_corners=False)[..., 0].transpose(1, 2)
            fr = (2 ** torch.arange(4, device=F.device).float() * math.pi)
            ang = uv[..., None] * fr
            four = torch.cat([ang.sin(), ang.cos()], -1).flatten(2)
            tok.append(self.gfeat(g) + self.gloc(torch.cat([four, b["shown"]], -1)) + self.gpos + self.kind.weight[3])
            pad.append(~b["gvalid"])
            h = self.enc(torch.cat(tok, 1), src_key_padding_mask=torch.cat(pad, 1))
            return self.head(h[:, 0])

    return G2GNet()


def future_fixation_cells(rows, readings_meta, s0, horizon=1.0):
    """Return (valid_mask [N], cell_id [N] in 0..35, quad_onehot [N, 4]) for fixation at t + horizon."""
    meta = {r["id"]: r for r in readings_meta}
    N = len(rows["t"])
    valid = np.zeros(N, dtype=bool)
    cell = np.zeros(N, dtype=np.int64)
    quad = np.zeros((N, 4), dtype=np.float32)
    fix_cache = {}
    for rid in np.unique(rows["reading"]):
        rd = meta[rid]
        Wd, Hd = rd["W"], rd["H"]
        fcsv = (DATA_ROOT / "reflacx_gaze/1.0.0/main_data") / rid / "fixations.csv"
        F = list(csv.DictReader(open(fcsv)))
        fix = {
            "s": np.array([float(x["timestamp_start_fixation"]) for x in F]),
            "e": np.array([float(x["timestamp_end_fixation"]) for x in F]),
            "x": np.array([float(x["x_position"]) for x in F]),
            "y": np.array([float(x["y_position"]) for x in F]),
        }
        ri = np.flatnonzero(rows["reading"] == rid)
        ts = rows["t"][ri]
        for row_i, t in zip(ri, ts):
            j = int(s0.fixation_at(fix, np.array([t + horizon]))[0])
            if j < 0:
                nxt = int(np.searchsorted(fix["s"], t + horizon, side="right"))
                if nxt < len(fix["s"]) and fix["s"][nxt] <= t + horizon + 0.25:
                    j = nxt
                else:
                    continue
            cx = int(min(5, max(0, fix["x"][j] / Wd * 6)))
            cy = int(min(5, max(0, fix["y"][j] / Hd * 6)))
            valid[row_i] = True
            cell[row_i] = cy * 6 + cx
            qx, qy = int(cx >= 3), int(cy >= 3)
            quad[row_i, qy * 2 + qx] = 1.0
    return valid, cell, quad


def g2g_stage():
    import torch
    s0 = load("s0", "cxr_gaze_s0.py")
    s2 = load("s2", "cxr_gaze_s2.py")
    out_dir = s2.OUT / "s9"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_ = torch.device("cuda")
    vocab = json.loads((s2.S2 / "vocab.json").read_text())
    readings_meta = json.loads((s2.OUT / "prep/readings.json").read_text())
    feats = torch.from_numpy(np.load(s2.OUT / "s3/feats_rad.npy")).to(dev_)

    fit, dev = s2.load_rows("fit"), s2.load_rows("dev")
    for part, d in (("fit", fit), ("dev", dev)):
        z = np.load(s2.OUT / "s5" / f"text_{part}.npz")
        d["rtok"], d["rpad"], d["prior"] = z["rtok"], z["rpad"], z["prior"]
        val_m, cell, quad = future_fixation_cells(d, readings_meta, s0, horizon=1.0)
        d["fvalid"], d["fcell"], d["qcue"] = val_m, cell, quad

    keys = ("dstate", "words", "wage", "uv", "gvalid", "shown", "img", "rtok", "rpad", "prior", "qcue")

    def to_tensors(d, sel):
        o = {k: torch.from_numpy(d[k][sel]).to(dev_) for k in keys}
        for k in ("wage", "uv", "shown", "qcue"):
            o[k] = o[k].float()
        return o

    tr = (~fit["inner"]) & fit["fvalid"]
    iv = fit["inner"] & fit["fvalid"]
    dv = dev["fvalid"]
    Ttr, Tiv, Tdev = to_tensors(fit, tr), to_tensors(fit, iv), to_tensors(dev, dv)
    Ytr = torch.from_numpy(fit["fcell"][tr]).to(dev_)
    Yiv = torch.from_numpy(fit["fcell"][iv]).to(dev_)
    Ydev = dev["fcell"][dv]
    Sdev = dev["subject"][dv]
    print(json.dumps({"fit_tr": int(tr.sum()), "fit_iv": int(iv.sum()), "dev": int(dv.sum()), "dev_patients": int(len(np.unique(Sdev)))}), flush=True)

    dev_probs = {}
    for cond, use_text, pos_ctrl in (
        ("no_text", False, False),
        ("with_text", True, False),
        ("pos_ctrl", True, True),
    ):
        ps_seeds = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            np.random.seed(seed)
            net = make_g2g_net(len(vocab) + 2, s2, use_text=use_text, pos_ctrl=pos_ctrl).to(dev_)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
            epochs, bs = 12, 256
            n = len(Ytr)
            steps = epochs * math.ceil(n / bs)
            warm = math.ceil(n / bs)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))
            )
            scaler = torch.cuda.amp.GradScaler()

            def eval_loss_and_probs(T, Y_t=None):
                net.eval()
                outs = []
                with torch.no_grad(), torch.autocast("cuda", torch.float16):
                    for i in range(0, len(T["img"]), 1024):
                        b = {k: v[i:i + 1024] for k, v in T.items()}
                        outs.append(net(feats[b["img"].long()].float(), b).float())
                lg = torch.cat(outs, 0)
                net.train()
                loss_v = float(torch.nn.functional.cross_entropy(lg, Y_t)) if Y_t is not None else None
                return loss_v, torch.softmax(lg, -1).cpu().numpy()

            best_loss, best_p, started = 1e9, None, time.monotonic()
            gen = torch.Generator(device=dev_)
            gen.manual_seed(seed)
            for epoch in range(1, epochs + 1):
                perm = torch.randperm(n, device=dev_, generator=gen)
                for i in range(0, n, bs):
                    idx = perm[i:i + bs]
                    b = {k: v[idx] for k, v in Ttr.items()}
                    with torch.autocast("cuda", torch.float16):
                        lg = net(feats[b["img"].long()].float(), b)
                    loss = torch.nn.functional.cross_entropy(lg.float(), Ytr[idx])
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                iv_loss, _ = eval_loss_and_probs(Tiv, Yiv)
                if iv_loss < best_loss:
                    best_loss = iv_loss
                    _, best_p = eval_loss_and_probs(Tdev)
            print(f"G2G cond={cond} seed={seed} best_iv_nats={best_loss:.4f} elapsed={round(time.monotonic()-started)}s", flush=True)
            ps_seeds.append(best_p)
        dev_probs[cond] = np.mean(ps_seeds, 0)

    # Compute dev log-loss (nats), top-1/top-5 acc, paired patient bootstrap 95% CI
    us = np.unique(Sdev)
    idx_s = {s: np.flatnonzero(Sdev == s) for s in us}
    rng = np.random.default_rng(20261123)
    draws = [np.concatenate([idx_s[s] for s in us[rng.integers(0, len(us), len(us))]]) for _ in range(2000)]

    nll = {c: -np.log(np.clip(p[np.arange(len(Ydev)), Ydev], 1e-7, 1.0)) for c, p in dev_probs.items()}
    top1 = {c: float((p.argmax(1) == Ydev).mean()) for c, p in dev_probs.items()}
    top5 = {c: float((np.argsort(-p, 1)[:, :5] == Ydev[:, None]).any(1).mean()) for c, p in dev_probs.items()}

    def cmp_nll(a, b):
        # positive delta = b has LOWER log-loss than a (b is better)
        d = nll[a] - nll[b]
        return {
            "delta_nats_improvement": float(d.mean()),
            "ci95": [float(x) for x in np.percentile([d[r].mean() for r in draws], [2.5, 97.5])],
        }

    res = {
        "config": "configs/cxr_gaze/s9_phase2_v1.json",
        "dev_rows": int(dv.sum()),
        "dev_patients": int(len(us)),
        "uniform_nats": float(math.log(36)),
        "dev_logloss_nats": {c: float(v.mean()) for c, v in nll.items()},
        "dev_top1": top1,
        "dev_top5": top5,
        "compare": {
            "with_text_vs_no_text": cmp_nll("no_text", "with_text"),
            "pos_ctrl_vs_with_text": cmp_nll("with_text", "pos_ctrl"),
            "pos_ctrl_vs_no_text": cmp_nll("no_text", "pos_ctrl"),
        },
    }
    (out_dir / "g2g_report.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)


# ------------------------------------------------------------------ 2C: Dictation-augmented RadGazeIntent

def rgi_text_stage():
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    s2 = load("s2", "cxr_gaze_s2.py")
    s5 = load("s5", "cxr_gaze_s5.py")
    s8 = load("s8", "cxr_gaze_s8.py")
    rgio = load("rgio", "cxr_gaze_rgi_official.py")

    out_dir = s2.OUT / "s9"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_ = torch.device("cuda")
    G = s2.groups()

    # 1. Score frozen official RadGazeIntent (dense_s0..s2) on fit[inner] (out-of-fold for both RGI and NA5!)
    fit = s2.load_rows("fit")
    iv_idx = np.flatnonzero(fit["inner"])
    rgi_iv_path = out_dir / "pred_fit_inner_rgi_official.npy"
    if not rgi_iv_path.exists():
        m, hp, tf = rgio.make_model(dev_)
        d_fit = rgio.Data("fit", dev_)
        ps = []
        for seed in (0, 1, 2):
            m.load_state_dict(torch.load(rgio.OUT / f"dense_s{seed}/model.pt", map_location=dev_, weights_only=True))
            ps.append(rgio.predict(m, hp, tf, d_fit, iv_idx))
        np.save(rgi_iv_path, np.mean(ps, 0).astype(np.float32))
    p_rgi_iv = np.load(rgi_iv_path)

    # Also score frozen NA5 (3 seeds) on fit[inner]
    na5_iv_path = out_dir / "pred_fit_inner_NA5.npy"
    if not na5_iv_path.exists():
        vocab = json.loads((s2.S2 / "vocab.json").read_text())
        z_fit = np.load(s2.OUT / "s5/text_fit.npz")
        feats = torch.from_numpy(np.load(s2.OUT / "s3/feats_rad.npy")).to(dev_)
        keys = ("dstate", "words", "wage", "uv", "gvalid", "shown", "img")
        T_iv = {k: torch.from_numpy(fit[k][iv_idx]).to(dev_) for k in keys}
        T_iv["rtok"] = torch.from_numpy(z_fit["rtok"][iv_idx]).to(dev_)
        T_iv["rpad"] = torch.from_numpy(z_fit["rpad"][iv_idx]).to(dev_)
        T_iv["prior"] = torch.from_numpy(z_fit["prior"][iv_idx]).to(dev_)
        for k in ("wage", "uv", "shown"):
            T_iv[k] = T_iv[k].float()
        ps = []
        for seed in (0, 1, 2):
            net = s2.make_net(len(vocab) + 2, "NA5").to(dev_)
            net.load_state_dict(torch.load(s2.OUT / "s5/NA5" / f"s{seed}/model.pt", map_location=dev_, weights_only=True))
            net.eval()
            o = []
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                for i in range(0, len(iv_idx), 1024):
                    b = {k: v[i:i + 1024] for k, v in T_iv.items()}
                    o.append(torch.sigmoid(net(feats[b["img"].long()].float(), b).float()).cpu().numpy())
            ps.append(np.concatenate(o))
        np.save(na5_iv_path, np.mean(ps, 0).astype(np.float32))
    p_na5_iv = np.load(na5_iv_path)

    def logit(p):
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))

    # Build features on fit[inner] (out-of-fold)
    z_fit = np.load(s2.OUT / "s5/text_fit.npz")
    prior_iv = z_fit["prior"][iv_idx]       # [N_iv, 16] (already logits from RadBERT text prior)
    dstate_iv = fit["dstate"][iv_idx]       # [N_iv, 30]
    Y_iv = fit["y"][iv_idx][:, G]

    # Fit per-group calibrated logistic fusion strictly on fit[inner]:
    # (1) RGI + text_prior + dstate (no RAD-DINO!)
    # (2) RGI + NA5 (adds our full RAD-DINO + text prior no-gaze model to RGI)
    X_iv_tp = np.concatenate([logit(p_rgi_iv), prior_iv, dstate_iv], 1)
    X_iv_na = np.concatenate([logit(p_rgi_iv), logit(p_na5_iv)], 1)
    clfs_tp, clfs_na = [], []
    for j in range(len(G)):
        c1 = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=2000))
        c1.fit(X_iv_tp, Y_iv[:, j])
        clfs_tp.append(c1)
        c2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=2000))
        c2.fit(X_iv_na, Y_iv[:, j])
        clfs_na.append(c2)

    data, G = s5.sets()
    res = {"config": "configs/cxr_gaze/s9_phase2_v1.json", "fit_inner_rows": int(len(iv_idx)), "sets": {}}
    for st in ("dev", "reflacx_test", "egd_cxr"):
        rows, preds = data[st]
        Y = rows["y"][:, G]
        p_rgi = np.load(rgio.OUT / f"pred_{st}.npy")
        z_st = np.load(s2.OUT / "s5" / f"text_{st}.npz")
        X_tp = np.concatenate([logit(p_rgi), z_st["prior"], rows["dstate"]], 1)
        X_na = np.concatenate([logit(p_rgi), logit(preds["NA5"])], 1)
        p_rgi_tp = np.column_stack([clfs_tp[j].predict_proba(X_tp)[:, 1] for j in range(len(G))]).astype(np.float32)
        p_rgi_na = np.column_stack([clfs_na[j].predict_proba(X_na)[:, 1] for j in range(len(G))]).astype(np.float32)

        P = {
            "RGI_official": p_rgi,
            "RGI+text_prior": p_rgi_tp,
            "RGI+NA5": p_rgi_na,
            "NA5": preds["NA5"],
            "NB5L": preds["NB5L"],
        }
        # Also include Ours image+gaze only (NG3) on test sets if present
        ng_path = s2.OUT / "test" / f"pred_{st}_NG3.npy"
        if ng_path.exists():
            P["Ours_img_gaze"] = np.load(ng_path)

        subj_inv, boot_counts = s8.make_boot_counts(rows["subject"])
        pt_auc, pt_ap, bt_auc, bt_ap = s8.boot_macro_metrics(Y, P, subj_inv, boot_counts)
        pairs = [("NB5L", "RGI_official"), ("NB5L", "RGI+text_prior"), ("NB5L", "RGI+NA5"), ("RGI+NA5", "NA5")]
        if "Ours_img_gaze" in P:
            pairs.append(("Ours_img_gaze", "RGI_official"))
        cmp = {}
        for a, b in pairs:
            da = bt_auc[a] - bt_auc[b]
            dp = bt_ap[a] - bt_ap[b]
            cmp[f"{a}-{b}"] = {
                "auroc_diff": pt_auc[a] - pt_auc[b],
                "auroc_ci95": [float(x) for x in np.percentile(da, [2.5, 97.5])],
                "auprc_diff": pt_ap[a] - pt_ap[b],
                "auprc_ci95": [float(x) for x in np.percentile(dp, [2.5, 97.5])],
            }
        res["sets"][st] = {"macro_auroc": pt_auc, "macro_auprc": pt_ap, "compare": cmp}
        print(f"RGI_TEXT {st}: AUROC={ {k: round(v,4) for k,v in pt_auc.items()} }", flush=True)
        for k, v in cmp.items():
            print(f"   {k}: AUROC {v['auroc_diff']:+.4f} {[round(x,4) for x in v['auroc_ci95']]} | AUPRC {v['auprc_diff']:+.4f} {[round(x,4) for x in v['auprc_ci95']]}", flush=True)

    (out_dir / "rgi_text_report.json").write_text(json.dumps(res, indent=1) + "\n")
    print("Saved", out_dir / "rgi_text_report.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("g2g", "rgi_text"))
    a = ap.parse_args()
    {"g2g": g2g_stage, "rgi_text": rgi_text_stage}[a.stage]()


if __name__ == "__main__":
    main()
