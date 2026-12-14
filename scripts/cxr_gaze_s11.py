#!/usr/bin/env python3
"""S11 of configs/cxr_gaze/s11_review_v1.json (OSP review response).

  topk                      E1 hit@1/hit@3 on saved test predictions (CPU)        -> s11/topk.json
  noise                     E2 eye-tracker offset/dropout on frozen NB5L           -> s11/noise.json
  lagprep                   E4 1.0-s-delayed fit/dev rows and text features        -> s11/lag1/{s2,s3,s5}
  lagtrain --variant V --seed S   E4 training (NA5 | NB5L)                         -> s11/lag1/s5/<V>/s<S>
  lageval                   E4 lag-trained models on 1.0-s-delayed test sets       -> s11/lag_eval.json
"""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s2 = load("s2", "cxr_gaze_s2.py")
s5 = load("s5", "cxr_gaze_s5.py")
s8 = load("s8", "cxr_gaze_s8.py")
te = load("te", "cxr_gaze_test.py")
OUT = s2.OUT / "s11"
LAG = OUT / "lag1"
SETS = ("reflacx_test", "egd_cxr")
G = s2.groups()
KEYS = ("dstate", "words", "wage", "uv", "gvalid", "shown", "img", "rtok", "rpad", "prior")


def vocab():
    return json.loads((s2.OUT / "s2/vocab.json").read_text())


def test_rows(st):
    d = dict(np.load(te.T / f"rows_{st}.npz"))
    z = np.load(s2.OUT / "s5" / f"text_{st}.npz")
    d["rtok"], d["rpad"], d["prior"] = z["rtok"], z["rpad"], z["prior"]
    return d


def saved_preds(st):
    return {"NA5": np.load(s5.S5 / f"pred_{st}_NA5.npy"),
            "NB5L": np.load(s2.OUT / "s6" / f"pred_{st}_NB5L.npy")}


def predict(variant, d, feats, wroot=None):
    """3-seed mean probabilities of a frozen model on rows d"""
    import torch
    T = {k: torch.from_numpy(np.ascontiguousarray(d[k])).cuda() for k in KEYS}
    for k in ("wage", "uv", "shown"):
        T[k] = T[k].float()
    ps = []
    for seed in (0, 1, 2):
        net = s2.make_net(len(vocab()) + 2, variant).cuda()
        w = (wroot or s5.S5) / variant / f"s{seed}/model.pt"
        net.load_state_dict(torch.load(w, map_location="cuda", weights_only=True))
        net.eval()
        o = []
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            for i in range(0, len(T["img"]), 1024):
                b = {k: v[i:i + 1024] for k, v in T.items()}
                o.append(torch.sigmoid(net(feats[b["img"].long()].float(), b).float()).cpu().numpy())
        ps.append(np.concatenate(o))
    return np.mean(ps, 0).astype(np.float32)


def compare(Y, P, subj, ref="NA5"):
    subj_inv, counts = s8.make_boot_counts(subj)
    pt_auc, pt_ap, bt_auc, bt_ap = s8.boot_macro_metrics(Y, P, subj_inv, counts)
    out = {"macro_auroc": pt_auc, "macro_auprc": pt_ap, "delta": {}}
    for m in P:
        if m == ref:
            continue
        out["delta"][m] = {"auroc": pt_auc[m] - pt_auc[ref],
                           "auroc_ci95": [float(x) for x in np.percentile(bt_auc[m] - bt_auc[ref], [2.5, 97.5])],
                           "auprc": pt_ap[m] - pt_ap[ref],
                           "auprc_ci95": [float(x) for x in np.percentile(bt_ap[m] - bt_ap[ref], [2.5, 97.5])]}
    return out


def show(tag, r):
    print(tag, {m: round(v, 4) for m, v in r["macro_auroc"].items()},
          {m: (round(v["auroc"], 4), [round(x, 4) for x in v["auroc_ci95"]], round(v["auprc"], 4),
               [round(x, 4) for x in v["auprc_ci95"]]) for m, v in r["delta"].items()}, flush=True)


# ------------------------------------------------------------------ E1

def topk_stage():
    res = {"config": "configs/cxr_gaze/s11_review_v1.json", "sets": {}}
    for st in SETS:
        d = dict(np.load(te.T / f"rows_{st}.npz"))
        Y = d["y"][:, G].astype(bool)
        keep = Y.any(1)
        Y, subj = Y[keep], d["subject"][keep]
        P = {m: p[keep] for m, p in saved_preds(st).items()}
        su, inv = np.unique(subj, return_inverse=True)
        n_s = np.bincount(inv, minlength=len(su)).astype(float)
        rng = np.random.default_rng(20261123)
        draws = rng.integers(0, len(su), (2000, len(su)))
        W = np.stack([np.bincount(dr, minlength=len(su)) for dr in draws]).astype(float)  # [B, S]
        st_res = {"rows": int(keep.sum())}
        for k in (1, 3):
            hits = {}
            for m, p in P.items():
                top = np.argsort(-p, 1)[:, :k]
                h = Y[np.arange(len(Y))[:, None], top].any(1).astype(float)
                hits[m] = (float(h.mean()), np.bincount(inv, weights=h, minlength=len(su)))
            boot = {m: (W @ hs) / (W @ n_s) for m, (_, hs) in hits.items()}
            st_res[f"hit@{k}"] = {m: v[0] for m, v in hits.items()}
            for m in ("NB5L",):
                dd = boot[m] - boot["NA5"]
                st_res[f"hit@{k}_delta_{m}"] = {"diff": hits[m][0] - hits["NA5"][0],
                                                "ci95": [float(x) for x in np.percentile(dd, [2.5, 97.5])]}
        res["sets"][st] = st_res
        print(st, json.dumps(st_res), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "topk.json").write_text(json.dumps(res, indent=1) + "\n")


# ------------------------------------------------------------------ E2

def perturb(d, sigma=0.0, drop=0.0, seed=20261126):
    rng = np.random.default_rng(seed)
    uv = d["uv"].astype(np.float32).copy()
    gv = d["gvalid"].copy()
    sh = d["shown"].astype(np.float32).copy()
    if sigma > 0:
        rids, inv = np.unique(d["reading"], return_inverse=True)
        off = rng.normal(0.0, sigma, (len(rids), 2)).astype(np.float32)
        uv = np.where(gv[..., None], np.clip(uv + off[inv][:, None, :], 0.0, 1.0), uv)
    if drop > 0:
        gv = gv & (rng.random(gv.shape) >= drop)
        uv = np.where(gv[..., None], uv, 0.0)
        sh = np.where(gv[..., None], sh, 0.0)
    e = dict(d)
    e["uv"], e["gvalid"], e["shown"] = uv.astype(np.float16), gv, sh.astype(np.float16)
    return e


def noise_stage():
    import torch
    conds = {"clean": (0, 0), "offset_0.025": (0.025, 0), "offset_0.05": (0.05, 0), "offset_0.10": (0.10, 0),
             "drop_0.25": (0, 0.25), "drop_0.50": (0, 0.5), "offset_0.05+drop_0.25": (0.05, 0.25)}
    res = {"config": "configs/cxr_gaze/s11_review_v1.json", "sets": {}}
    for st in SETS:
        d = test_rows(st)
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        Y = d["y"][:, G]
        na5 = np.load(s5.S5 / f"pred_{st}_NA5.npy")
        st_res = {}
        for c, (sg, dp) in conds.items():
            e = perturb(d, sg, dp)
            P = {"NA5": na5, "NB5L": predict("NB5L", e, feats)}
            st_res[c] = compare(Y, P, d["subject"])
            show(f"{st} {c}", st_res[c])
        res["sets"][st] = st_res
        del feats
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "noise.json").write_text(json.dumps(res, indent=1) + "\n")


# ------------------------------------------------------------------ delayed text features

def delayed(d, words_csv, delay, tnet, tok):
    """text-side inputs at t - delay (gaze untouched), as s8.asr_stage"""
    voc = vocab()
    N = len(d["t"])
    dstate = np.zeros_like(d["dstate"])
    w_arr = np.zeros_like(d["words"])
    wage_arr = np.zeros_like(d["wage"])
    keys = [None] * N
    words_by_rid = {}
    for rid in np.unique(d["reading"]):
        ri = np.flatnonzero(d["reading"] == rid)
        W = list(csv.DictReader(open(words_csv(rid))))
        wlist = [w["word"] for w in W]
        stimes = np.array([float(w["timestamp_start_word"]) for w in W])
        words_by_rid[rid] = wlist
        dc = s2.Dictation(rid, words_csv(rid))
        ts_text = d["t"][ri] - delay
        lexhit = dc.tags[:, len(s2.Dictation.SP):]
        so_far = np.stack([(lexhit[dc.s <= tt].sum(0) > 0) for tt in ts_text]).astype(np.float32)
        dstate[ri] = np.concatenate([dc(ts_text), so_far], 1)
        wids = np.array([voc.get(s2.norm_word(w), 1) for w in wlist], np.int32)
        for row_i, tt, treal in zip(ri, ts_text, d["t"][ri]):
            k = int((stimes <= tt).sum())
            keys[row_i] = (rid, k)
            if k > 0:
                lo = max(0, k - 48)
                m_len = k - lo
                w_arr[row_i, 48 - m_len:] = wids[lo:k]
                wage_arr[row_i, 48 - m_len:] = np.log1p(np.maximum(0.0, treal - stimes[lo:k]))
    rtok, rpad, prior = s5.prefix_features(tnet, tok, words_by_rid, keys)
    e = dict(d)
    e.update(dstate=dstate, words=w_arr, wage=wage_arr, rtok=rtok, rpad=rpad, prior=prior)
    return e


def textnet():
    import torch
    tok = s5.tokenizer()
    tnet = s5.textmodel().cuda().eval()
    tnet.load_state_dict(torch.load(s5.S5 / "textmodel/model.pt", map_location="cuda", weights_only=True))
    return tnet, tok


def test_words_csv():
    rd = {r["id"]: r for r in json.loads((te.T / "readings.json").read_text())}
    return lambda rid: rd[rid]["words_csv"]


def delayed_test(st, delay, tnet, tok):
    path = OUT / f"delayed_{st}_{delay:.1f}.npz"
    if path.exists():
        return dict(np.load(path))
    e = delayed(test_rows(st), test_words_csv(), delay, tnet, tok)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, **e)
    return e


# ------------------------------------------------------------------ E4

def lagprep_stage():
    tnet, tok = textnet()
    for sub in ("s2", "s3", "s5"):
        (LAG / sub).mkdir(parents=True, exist_ok=True)
    for src, dst in ((s2.OUT / "s2/vocab.json", LAG / "s2/vocab.json"), (s2.OUT / "s3/feats_rad.npy", LAG / "s3/feats_rad.npy")):
        if not dst.exists():
            os.symlink(src, dst)
    wc = lambda rid: s2.DATA / rid / "timestamps_transcription.csv"
    for part in ("fit", "dev"):
        d = s2.load_rows(part)
        z = np.load(s2.OUT / "s5" / f"text_{part}.npz")
        d["rtok"], d["rpad"], d["prior"] = z["rtok"], z["rpad"], z["prior"]
        e = delayed(d, wc, 1.0, tnet, tok)
        np.savez(LAG / "s5" / f"text_{part}.npz", rtok=e.pop("rtok"), rpad=e.pop("rpad"), prior=e.pop("prior"))
        np.savez(LAG / "s2" / f"rows_{part}.npz", **e)
        print(part, len(e["t"]), "rows delayed", flush=True)


def lagtrain_stage(variant, seed):
    s2.S2 = LAG / "s2"
    s2.train(variant, seed)


def lageval_stage():
    import torch
    tnet, tok = textnet()
    res = {"config": "configs/cxr_gaze/s11_review_v1.json", "delay_s": 1.0, "sets": {}}
    for st in SETS:
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        e = delayed_test(st, 1.0, tnet, tok)
        P = {"NA5": predict("NA5", e, feats, LAG / "s5"), "NB5L": predict("NB5L", e, feats, LAG / "s5")}
        np.save(OUT / f"pred_lag1_{st}_NA5.npy", P["NA5"])
        np.save(OUT / f"pred_lag1_{st}_NB5L.npy", P["NB5L"])
        res["sets"][st] = compare(e["y"][:, G], P, e["subject"])
        show(f"{st} lag-trained", res["sets"][st])
        del feats
    (OUT / "lag_eval.json").write_text(json.dumps(res, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("topk", "noise", "lagprep", "lagtrain", "lageval"))
    ap.add_argument("--variant")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.stage == "lagtrain":
        lagtrain_stage(a.variant, a.seed)
    else:
        {"topk": topk_stage, "noise": noise_stage, "lagprep": lagprep_stage,
         "lageval": lageval_stage}[a.stage]()


if __name__ == "__main__":
    main()
