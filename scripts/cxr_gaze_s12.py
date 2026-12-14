#!/usr/bin/env python3
"""S12 of configs/cxr_gaze/s12_review_v1.json (response to the three OSP reviews of 2026-11-26).

  check                        rebuild the published test inputs with the availability code (must reproduce them)
  avail                        E1 frozen NA5/NB5L under word-end availability + strict gaze  -> s12/avail.json
  availprep                    E1 fit/dev rows + text features under 'end+0, strict gaze'          -> s12/avail0/{s2,s3,s5}
  availtrain --variant V --seed S   E1 retraining (NA5 | NB5L)                                    -> s12/avail0/s5/<V>/s<S>
  availeval                    E1 retrained models on 'end+0, strict gaze' test sets               -> s12/avail_retrain.json
  labels                       E2 regex mention classes vs REFLACX reader ellipse labels (CPU)     -> s12/labels.json
  shift                        E3 stale / circular same-reading gaze on frozen NB5L                -> s12/shift.json
  phrase                       E4 rows mid-finding-phrase excluded (CPU)                           -> s12/phrase.json
  whereprep                    E5 symlinked training root                                          -> s12/where/{s2,s3,s5}
  wheretrain --seed S          E5 NB5L without gaze-point appearance                               -> s12/where/s5/NB5L/s<S>
  whereeval                    E5 test evaluation                                                  -> s12/where.json
  poe                          E6 product-of-experts baseline (CPU)                                -> s12/poe.json
  pergroup                     E7 per-group deltas with CI (CPU)                                   -> s12/pergroup.json
"""
import argparse
import csv
import importlib.util
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = "configs/cxr_gaze/s12_review_v1.json"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s11 = load("s11", "cxr_gaze_s11.py")
s2, s5, s8, te = s11.s2, s11.s5, s11.s8, s11.te
OUT = s2.OUT / "s12"
AV = OUT / "avail0"
WH = OUT / "where"
SETS, G = s11.SETS, s11.G
RATE, NW, NGZ, GSTEP = s2.RATE, s2.NW, s2.NGZ, s2.GSTEP
NSP = len(s2.Dictation.SP)


def save(name, res):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(res, indent=1) + "\n")


def test_paths():
    rd = {r["id"]: r for r in json.loads((te.T / "readings.json").read_text())}
    return (lambda rid: rd[rid]["words_csv"]), (lambda rid: rd[rid]["gaze30"])


def train_paths():
    return (lambda rid: s2.DATA / rid / "timestamps_transcription.csv"), (lambda rid: s2.OUT / "prep/gaze30" / f"{rid}.npz")


# ------------------------------------------------------------------ input construction

def gaze_from(z, last):
    """s2.reading_rows gaze tokens for newest-bin indices `last` [n]"""
    kb = last[:, None] - GSTEP * np.arange(NGZ - 1, -1, -1)[None]
    inb = (kb >= 0) & (kb < len(z["valid"]))
    kc = np.clip(kb, 0, len(z["valid"]) - 1)
    gvalid = inb & z["valid"][kc]
    uv = np.stack([z["xy"][kc, 0] / float(z["aspect"]), z["xy"][kc, 1]], -1)
    uv = np.where(gvalid[..., None], np.clip(np.nan_to_num(uv), 0, 1), 0).astype(np.float16)
    shown = np.where(gvalid[..., None], np.nan_to_num(z["shown"][kc]), 0).astype(np.float16)
    return uv, gvalid, shown


def regaze(d, gpath, newest):
    """replace gaze tokens; newest(t [n], rid) -> newest 30-Hz bin index [n]"""
    e = dict(d)
    uv, gv, sh = d["uv"].copy(), d["gvalid"].copy(), d["shown"].copy()
    for rid in np.unique(d["reading"]):
        ri = np.flatnonzero(d["reading"] == rid)
        z = np.load(gpath(rid))
        uv[ri], gv[ri], sh[ri] = gaze_from(z, newest(d["t"][ri], rid))
    e["uv"], e["gvalid"], e["shown"] = uv, gv, sh
    return e


def strict_newest(t, rid):
    return np.floor(t * RATE).astype(int) - 1


def paper_newest(t, rid):
    return np.floor(t * RATE).astype(int)


def textside(d, wcsv, delay, end, tnet, tok):
    """text inputs from the words available at t: (END if end else START) + delay <= t, prefix-closed"""
    voc = s11.vocab()
    N = len(d["t"])
    dstate = np.zeros((N, d["dstate"].shape[1]), np.float32)
    w_arr = np.zeros((N, NW), np.int32)
    wage_arr = np.zeros((N, NW), np.float16)
    keys = [None] * N
    words_by_rid = {}
    for rid in np.unique(d["reading"]):
        ri = np.flatnonzero(d["reading"] == rid)
        W = list(csv.DictReader(open(wcsv(rid))))
        wlist = [w["word"] for w in W]
        words_by_rid[rid] = wlist
        dc = s2.Dictation(rid, wcsv(rid))
        t = d["t"][ri]
        a = np.maximum.accumulate((dc.e if end else dc.s) + delay)
        k = np.searchsorted(a, t, side="right")  # words 0..k-1 available at t
        ds = dc(t - delay)  # voice-activity features (speaking, pause) as s8/s11
        avail = np.arange(len(a))[None] < k[:, None]
        ds[:, 2] = np.log1p(k)
        recent = (avail & (a[None] > t[:, None] - 3)).astype(np.float32)
        ds[:, 3:] = recent @ dc.tags
        lexhit = dc.tags[:, NSP:]
        so_far = ((avail.astype(np.float32) @ lexhit) > 0).astype(np.float32)
        dstate[ri] = np.concatenate([ds, so_far], 1)
        wids = np.array([voc.get(s2.norm_word(w), 1) for w in wlist], np.int32)
        for row_i, kk, tt in zip(ri, k, t):
            keys[row_i] = (rid, int(kk))
            lo = max(0, kk - NW)
            m = kk - lo
            if m:
                w_arr[row_i, NW - m:] = wids[lo:kk]
                wage_arr[row_i, NW - m:] = np.log1p(np.maximum(0.0, tt - dc.s[lo:kk]))
    rtok, rpad, prior = s5.prefix_features(tnet, tok, words_by_rid, keys)
    e = dict(d)
    e.update(dstate=dstate, words=w_arr, wage=wage_arr, rtok=rtok, rpad=rpad, prior=prior)
    return e


CONDS = {"start+0 (paper)": (0.0, False, False), "start+0, strict gaze": (0.0, False, True),
         "end+0, strict gaze": (0.0, True, True), "end+0.5, strict gaze": (0.5, True, True),
         "end+1.0, strict gaze": (1.0, True, True)}


def build_test(st, cond, tnet, tok):
    delay, end, strict = CONDS[cond]
    tag = re.sub(r"[^a-z0-9.]+", "_", cond)
    path = OUT / f"inputs_{st}_{tag}.npz"
    if path.exists():
        return dict(np.load(path))
    wcsv, gpath = test_paths()
    d = s11.test_rows(st)
    if cond != "start+0 (paper)":
        d = textside(d, wcsv, delay, end, tnet, tok)
        if strict:
            d = regaze(d, gpath, strict_newest)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d)
    return d


def check_stage():
    """rebuild the paper's inputs from scratch with textside/regaze and compare to the stored ones"""
    tnet, tok = s11.textnet()
    wcsv, gpath = test_paths()
    for st in SETS:
        d = s11.test_rows(st)
        e = regaze(textside(d, wcsv, 0.0, False, tnet, tok), gpath, paper_newest)
        for k in ("dstate", "words", "wage", "uv", "gvalid", "shown", "rpad"):
            same = np.array_equal(e[k], d[k]) if e[k].dtype.kind in "biu" else np.allclose(
                e[k].astype(np.float32), d[k].astype(np.float32), atol=1e-3)
            print(st, k, "identical" if same else "DIFFERENT", flush=True)
        print(st, "prior max |diff|", float(np.abs(e["prior"] - d["prior"]).max()),
              "rtok max |diff|", float(np.abs(e["rtok"].astype(np.float32) - d["rtok"].astype(np.float32)).max()))


# ------------------------------------------------------------------ E1

def avail_stage():
    import torch
    tnet, tok = s11.textnet()
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        st_res = {}
        for cond in CONDS:
            e = build_test(st, cond, tnet, tok)
            P = {m: s11.predict(m, e, feats) for m in ("NA5", "NB5L")}
            st_res[cond] = s11.compare(e["y"][:, G], P, e["subject"])
            s11.show(f"{st} {cond}", st_res[cond])
        res["sets"][st] = st_res
        del feats
    save("avail.json", res)


def availprep_stage():
    tnet, tok = s11.textnet()
    for sub in ("s2", "s3", "s5"):
        (AV / sub).mkdir(parents=True, exist_ok=True)
    for src, dst in ((s2.OUT / "s2/vocab.json", AV / "s2/vocab.json"), (s2.OUT / "s3/feats_rad.npy", AV / "s3/feats_rad.npy")):
        if not dst.exists():
            os.symlink(src, dst)
    wcsv, gpath = train_paths()
    for part in ("fit", "dev"):
        d = s2.load_rows(part)
        z = np.load(s2.OUT / "s5" / f"text_{part}.npz")
        d["rtok"], d["rpad"], d["prior"] = z["rtok"], z["rpad"], z["prior"]
        e = regaze(textside(d, wcsv, 0.0, True, tnet, tok), gpath, strict_newest)
        np.savez(AV / "s5" / f"text_{part}.npz", rtok=e.pop("rtok"), rpad=e.pop("rpad"), prior=e.pop("prior"))
        np.savez(AV / "s2" / f"rows_{part}.npz", **e)
        print(part, len(e["t"]), "rows under end+0, strict gaze", flush=True)


def availtrain_stage(variant, seed):
    s2.S2 = AV / "s2"
    s2.train(variant, seed)


def availeval_stage():
    import torch
    tnet, tok = s11.textnet()
    res = {"config": CFG, "condition": "end+0, strict gaze", "sets": {}}
    for st in SETS:
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        e = build_test(st, "end+0, strict gaze", tnet, tok)
        P = {m: s11.predict(m, e, feats, AV / "s5") for m in ("NA5", "NB5L")}
        for m, p in P.items():
            np.save(OUT / f"pred_avail0_{st}_{m}.npy", p)
        res["sets"][st] = s11.compare(e["y"][:, G], P, e["subject"])
        s11.show(f"{st} retrained end+0 strict", res["sets"][st])
        del feats
    save("avail_retrain.json", res)


# ------------------------------------------------------------------ E2

NORM_CUES = {"normal", "unremarkable", "intact", "clear", "stable", "preserved", "normal-sized", "nonspecific",
             "unchanged", "within", "adequate"}


def near_normal(words_lower, idx, window=4):
    """a normal-descriptor cue within +-window words of idx, not crossing a sentence end"""
    for k in range(idx - 1, max(-1, idx - window - 1), -1):
        if words_lower[k].rstrip().endswith((".", ";", ":")):
            break
        if re.sub(r"^[^a-z0-9-]+|[^a-z0-9-]+$", "", words_lower[k]) in NORM_CUES:
            return True
    for k in range(idx, min(len(words_lower), idx + window + 1)):
        if k > idx and re.sub(r"^[^a-z0-9-]+|[^a-z0-9-]+$", "", words_lower[k]) in NORM_CUES:
            return True
        if words_lower[k].rstrip().endswith((".", ";", ":")):
            break
    return False


def labels_stage():
    cfg = json.loads((ROOT / "configs/label_map.json").read_text())["map"]
    names = s2.LEX_NAMES
    lex = [re.compile(names[g]) for g in G]
    rows = [r for r in json.loads((s2.OUT / "prep/readings.json").read_text())]
    rows += [r for r in json.loads((te.T / "readings.json").read_text()) if r["set"] == "reflacx_test"]
    recs = []  # (subject, split, group j, class, label)
    for r in rows:
        el = s2.DATA / r["id"] / "anomaly_location_ellipses.csv"
        W = list(csv.DictReader(open(s2.DATA / r["id"] / "timestamps_transcription.csv")))
        if not el.exists() or not W:
            continue
        E = list(csv.DictReader(open(el)))
        present = {k for e in E for k, v in e.items() if v == "True"}
        wl = [w["word"].lower() for w in W]
        split = "reflacx_test" if r.get("set") == "reflacx_test" else r["partition"]
        for j, g in enumerate(G):
            tgt = cfg[names[g]]
            if tgt is None:
                continue
            hits = [i for i, w in enumerate(wl) if lex[j].search(w)]
            nonneg = [i for i in hits if not s8.is_negated(wl, i)]
            nonnorm = [i for i in nonneg if not near_normal(wl, i)]
            cls = ("nonneg_nonnormal" if nonnorm else "nonneg_normal_only") if nonneg else ("negated_only" if hits else "none")
            recs.append((r["subject"], split, j, cls, any(t in present for t in tgt)))
    subj = np.array([x[0] for x in recs])
    split = np.array([x[1] for x in recs])
    grp = np.array([x[2] for x in recs])
    cls = np.array([x[3] for x in recs])
    lab = np.array([x[4] for x in recs])
    su, inv = np.unique(subj, return_inverse=True)
    rng = np.random.default_rng(20261123)
    Wb = np.stack([np.bincount(dr, minlength=len(su)) for dr in rng.integers(0, len(su), (2000, len(su)))]).astype(float)

    def rate(mask_den, mask_num):
        den = np.bincount(inv, weights=mask_den.astype(float), minlength=len(su))
        num = np.bincount(inv, weights=(mask_den & mask_num).astype(float), minlength=len(su))
        b = (Wb @ num) / np.maximum(Wb @ den, 1)
        return {"rate": float(num.sum() / max(den.sum(), 1)), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])],
                "n": int(mask_den.sum())}
    nonneg = np.isin(cls, ("nonneg_nonnormal", "nonneg_normal_only"))
    res = {"config": CFG, "readings": int(len(np.unique(np.array([x[0] + x[1] for x in recs])))), "pooled": {}, "per_group": {}}
    for scope, sm in (("all_reflacx", np.ones(len(recs), bool)), ("reflacx_test", split == "reflacx_test")):
        out = {f"P(label | {c})": rate(sm & (cls == c), lab) for c in ("nonneg_nonnormal", "nonneg_normal_only", "negated_only", "none")}
        out["P(label | non-negated)"] = rate(sm & nonneg, lab)
        out["recall P(non-negated | label)"] = rate(sm & lab, nonneg)
        out["recall P(nonneg_nonnormal | label)"] = rate(sm & lab, cls == "nonneg_nonnormal")
        res["pooled"][scope] = out
        print(scope, json.dumps({k: (round(v["rate"], 3), [round(x, 3) for x in v["ci95"]], v["n"]) for k, v in out.items()}), flush=True)
    for j, g in enumerate(G):
        if cfg[names[g]] is None:
            continue
        m = grp == j
        res["per_group"][names[g]] = {
            "P(label | non-negated)": rate(m & nonneg, lab), "P(label | negated_only)": rate(m & (cls == "negated_only"), lab),
            "P(label | none)": rate(m & (cls == "none"), lab), "recall": rate(m & lab, nonneg)}
        print(names[g], {k: (round(v["rate"], 3), v["n"]) for k, v in res["per_group"][names[g]].items()}, flush=True)
    save("labels.json", res)


# ------------------------------------------------------------------ E3

def shift_stage():
    import torch
    res = {"config": CFG, "sets": {}}
    _, gpath = test_paths()
    for st in SETS:
        d = s11.test_rows(st)
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        na5 = np.load(s5.S5 / f"pred_{st}_NA5.npy")
        span = {}
        for rid in np.unique(d["reading"]):
            t = d["t"][d["reading"] == rid]
            span[rid] = (t.min(), t.max() - t.min() + 0.5)
        conds = {f"stale_{x:g}s": (lambda x: lambda t, rid: np.floor((t - x) * RATE).astype(int))(x) for x in (1.0, 2.0, 4.0, 8.0)}
        conds["circular_half"] = lambda t, rid: np.floor(
            (span[rid][0] + np.mod(t - span[rid][0] + span[rid][1] / 2, span[rid][1])) * RATE).astype(int)
        st_res = {}
        for c, fn in conds.items():
            e = regaze(d, gpath, fn)
            P = {"NA5": na5, "NB5L": s11.predict("NB5L", e, feats)}
            st_res[c] = s11.compare(d["y"][:, G], P, d["subject"])
            s11.show(f"{st} {c}", st_res[c])
        res["sets"][st] = st_res
        del feats
    save("shift.json", res)


# ------------------------------------------------------------------ E4

def phrase_stage():
    wcsv, _ = test_paths()
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        d = dict(np.load(te.T / f"rows_{st}.npz"))
        mid = np.zeros(len(d["t"]), bool)
        for rid in np.unique(d["reading"]):
            ri = np.flatnonzero(d["reading"] == rid)
            dc = s2.Dictation(rid, wcsv(rid))
            g16 = dc.tags[:, NSP:][:, G].any(1)
            t = d["t"][ri]
            mid[ri] = ((dc.s[None] > t[:, None] - 1.0) & (dc.s[None] <= t[:, None]) & g16[None]).any(1)
        keep = ~mid
        Y = d["y"][:, G][keep]
        P = {m: p[keep] for m, p in s11.saved_preds(st).items()}
        r = s11.compare(Y, P, d["subject"][keep])
        r["rows_kept"], r["rows_total"] = int(keep.sum()), int(len(keep))
        r["positives_kept"], r["positives_total"] = int(Y.sum()), int(d["y"][:, G].sum())
        res["sets"][st] = r
        s11.show(f"{st} phrase-continuation rows excluded ({keep.sum()}/{len(keep)})", r)
    save("phrase.json", res)


# ------------------------------------------------------------------ E5

def patch_where():
    from torch import nn
    orig = s2.make_net

    class Zero(nn.Module):
        def forward(self, g):
            return g.new_zeros(*g.shape[:-1], 192)

    def mk(vocab_size, variant):
        net = orig(vocab_size, variant)
        net.gfeat = Zero()
        return net
    s2.make_net = mk


def whereprep_stage():
    links = {WH / "s2/vocab.json": s2.OUT / "s2/vocab.json", WH / "s2/rows_fit.npz": s2.OUT / "s2/rows_fit.npz",
             WH / "s2/rows_dev.npz": s2.OUT / "s2/rows_dev.npz", WH / "s3/feats_rad.npy": s2.OUT / "s3/feats_rad.npy",
             WH / "s5/text_fit.npz": s2.OUT / "s5/text_fit.npz", WH / "s5/text_dev.npz": s2.OUT / "s5/text_dev.npz"}
    for dst, src in links.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.symlink(src, dst)
    print("where root ready", flush=True)


def wheretrain_stage(seed):
    patch_where()
    s2.S2 = WH / "s2"
    s2.train("NB5L", seed)


def whereeval_stage():
    import torch
    patch_where()
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        d = s11.test_rows(st)
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        sp = s11.saved_preds(st)
        pw = s11.predict("NB5L", d, feats, WH / "s5")
        np.save(OUT / f"pred_where_{st}.npy", pw)
        P = {"NA5": sp["NA5"], "where_only": pw, "NB5L": sp["NB5L"]}
        r = s11.compare(d["y"][:, G], P, d["subject"])
        r["vs_full"] = s11.compare(d["y"][:, G], {"NB5L": sp["NB5L"], "where_only": pw}, d["subject"], ref="NB5L")["delta"]
        res["sets"][st] = r
        s11.show(f"{st} where-only", r)
        del feats
    save("where.json", res)


# ------------------------------------------------------------------ E6

def dwell(d):
    """6x6 dwell histogram of the valid gaze tokens of the last 2 s (20 newest tokens) + a no-gaze flag"""
    uv = d["uv"][:, -20:].astype(np.float32)
    gv = d["gvalid"][:, -20:]
    cell = np.clip((uv[..., 1] * 6).astype(int), 0, 5) * 6 + np.clip((uv[..., 0] * 6).astype(int), 0, 5)
    H = np.zeros((len(uv), 36), np.float32)
    np.add.at(H, (np.repeat(np.arange(len(uv)), 20)[gv.ravel()], cell.ravel()[gv.ravel()]), 1.0)
    n = gv.sum(1, keepdims=True)
    return np.concatenate([H / np.maximum(n, 1), (n == 0).astype(np.float32)], 1)


def poe_stage():
    s10 = load("s10", "cxr_gaze_s10.py")
    fit = s2.load_rows("fit")
    iv = np.flatnonzero(fit["inner"])
    p_na5 = np.load(s2.OUT / "s9/pred_fit_inner_NA5.npy")
    Y = fit["y"][iv][:, G]
    sub = {k: fit[k][iv] for k in ("uv", "gvalid")}
    Xg = dwell(sub)
    feats = lambda p, Xg, j: np.column_stack([s10.logit(p[:, j]), Xg])
    clfs, chosen = [], []
    for j in range(len(G)):
        m, c = s10.fit_group(feats(p_na5, Xg, j), Y[:, j], fit["subject"][iv])
        clfs.append(m)
        chosen.append(c)
    print("chosen C", chosen, flush=True)
    res = {"config": CFG, "chosen_C": chosen, "sets": {}}
    for st in SETS:
        d = dict(np.load(te.T / f"rows_{st}.npz"))
        sp = s11.saved_preds(st)
        Xt = dwell(d)
        pp = np.column_stack([clfs[j].predict_proba(feats(sp["NA5"], Xt, j))[:, 1] for j in range(len(G))])
        np.save(OUT / f"pred_poe_{st}.npy", pp.astype(np.float32))
        P = {"NA5": sp["NA5"], "PoE": pp, "NB5L": sp["NB5L"]}
        r = s11.compare(d["y"][:, G], P, d["subject"])
        r["vs_full"] = s11.compare(d["y"][:, G], {"NB5L": sp["NB5L"], "PoE": pp}, d["subject"], ref="NB5L")["delta"]
        res["sets"][st] = r
        s11.show(f"{st} PoE", r)
    save("poe.json", res)


# ------------------------------------------------------------------ E7

def pergroup_stage():
    names = s2.LEX_NAMES
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        d = dict(np.load(te.T / f"rows_{st}.npz"))
        Y = d["y"][:, G]
        sp = s11.saved_preds(st)
        subj_inv, counts = s8.make_boot_counts(d["subject"])
        onsets = {}
        st_res = {}
        for j, g in enumerate(G):
            P = {m: sp[m][:, [j]] for m in ("NA5", "NB5L")}
            if Y[:, j].sum() == 0:
                continue
            pa, pp, ba, bp = s8.boot_macro_metrics(Y[:, [j]], P, subj_inv, counts)
            st_res[names[g]] = {"positive_rows": int(Y[:, j].sum()), "auroc_NA5": pa["NA5"], "auroc_NB5L": pa["NB5L"],
                                "d_auroc": pa["NB5L"] - pa["NA5"],
                                "d_auroc_ci95": [float(x) for x in np.percentile(ba["NB5L"] - ba["NA5"], [2.5, 97.5])],
                                "auprc_NA5": pp["NA5"], "auprc_NB5L": pp["NB5L"], "d_auprc": pp["NB5L"] - pp["NA5"],
                                "d_auprc_ci95": [float(x) for x in np.percentile(bp["NB5L"] - bp["NA5"], [2.5, 97.5])]}
            v = st_res[names[g]]
            print(st, f"{names[g]:32s} pos {v['positive_rows']:5d}  dAUROC {v['d_auroc']:+.3f} {np.round(v['d_auroc_ci95'], 3)}"
                  f"  dAUPRC {v['d_auprc']:+.3f} {np.round(v['d_auprc_ci95'], 3)}", flush=True)
        res["sets"][st] = st_res
    save("pergroup.json", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("check", "avail", "availprep", "availtrain", "availeval", "labels", "shift",
                                      "phrase", "whereprep", "wheretrain", "whereeval", "poe", "pergroup"))
    ap.add_argument("--variant")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.stage == "availtrain":
        availtrain_stage(a.variant, a.seed)
    elif a.stage == "wheretrain":
        wheretrain_stage(a.seed)
    else:
        {"check": check_stage, "avail": avail_stage, "availprep": availprep_stage, "availeval": availeval_stage,
         "labels": labels_stage, "shift": shift_stage, "phrase": phrase_stage, "whereprep": whereprep_stage,
         "whereeval": whereeval_stage, "poe": poe_stage, "pergroup": pergroup_stage}[a.stage]()


if __name__ == "__main__":
    main()
