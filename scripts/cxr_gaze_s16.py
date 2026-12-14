#!/usr/bin/env python3
"""S16 of configs/cxr_gaze/s16_review_v1.json (Codex + Antigravity review rounds of 2026-11-29).

  lead                       E1 eye-voice lead, one event per word, patient bootstrap (CPU)     -> s16/lead_dedup.json
  align                      E2 word-level EGD-CXR onsets from the offline Whisper words (CPU)   -> s16/egd_words/, align.json
  alignrows                  E2 EGD-CXR rows + RadBERT prior from the aligned words (GPU)        -> s16/egd_aligned/
  vad                        E3 causal energy VAD on the EGD-CXR audio (CPU)                     -> s16/vad/<id>.npz, vad.json
  egdeval                    E2+E3 frozen / word-end / ASR(+VAD) on original and aligned rows    -> s16/egd_eval.json
  thresholds                 E4 transferred and out-of-fold thresholds, hit@k, MRR (CPU)         -> s16/thresholds.json
  support                    E5 per-group patient support, supported-group macro (CPU)           -> s16/support.json
  winprep                    E6 training roots without / with only the displayed window           -> s16/{nowin,winonly}/
  train --root R --variant V --seed S   retraining (R in nowin, winonly, llmend)                -> s16/<R>/s5/<V>/s<S>
  wineval                    E6 test evaluation (GPU)                                            -> s16/window.json
  donor                      E7 same-image gaze of another radiologist (GPU)                     -> s16/donor.json
  blocks                     E8 contiguous gaze-loss blocks (GPU)                                -> s16/blocks.json
  replay                     E9 whole-reading suggestion replay at fixed budgets (CPU)           -> s16/replay.json
  llmfeat                    E10 Qwen prior at the word-end prefixes (GPU)                       -> s16/llmend/
  llmeval                    E10 test evaluation (GPU)                                           -> s16/llm_word_end.json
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
CFG = "configs/cxr_gaze/s16_review_v1.json"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s14 = load("s14", "cxr_gaze_s14.py")
s12 = s14.s12
s11, s2, s5, te = s12.s11, s12.s2, s12.s5, s12.te
s8 = s11.s8
OUT = s2.OUT / "s16"
SETS, G, NSP, RATE, GSTEP, NGZ = s12.SETS, s12.G, s12.NSP, s12.RATE, s12.GSTEP, s12.NGZ
SEED = 20261123


def save(name, res):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(res, indent=1) + "\n")


def link(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.symlink(src, dst)


def boot_W(subj, n=2000, seed=SEED):
    su, inv = np.unique(subj, return_inverse=True)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(d, minlength=len(su)) for d in rng.integers(0, len(su), (n, len(su)))]).astype(float)
    return inv, len(su), W


def mean_ci(values, subj):
    """patient-bootstrap CI of the mean of per-item values"""
    inv, ns, W = boot_W(subj)
    s, c = np.bincount(inv, weights=values, minlength=ns), np.bincount(inv, minlength=ns).astype(float)
    b = (W @ s) / np.maximum(W @ c, 1)
    return {"mean": float(values.mean()), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])], "n": int(len(values))}


def feats_of(st):
    import torch
    return torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()


# ------------------------------------------------------------------ E1

def lead_stage():
    s0 = load("s0", "cxr_gaze_s0.py")
    rng = np.random.default_rng(SEED)
    lex = s0.lexicon()
    taus = s0.TAUS
    ev = []  # (subject, phase, real, null, n_ellipses)
    n_pairs = 0
    rds = s0.readings()
    for rd in rds:
        fix, words, ell = s0.load(rd)
        if not words or not len(fix["s"]):
            continue
        starts = np.array([w[1] for w in words])
        byword = {}
        for e in ell:
            wi = next((i for i, w in enumerate(words) if any(p.search(w[0]) and (labs & e["labels"]) for p, labs in lex)), None)
            if wi is not None:
                byword.setdefault(wi, []).append(e["box"])
                n_pairs += 1
        for wi, boxes in byword.items():
            def in_at(times):
                i = s0.fixation_at(fix, times)
                ok = i >= 0
                res = np.zeros(times.shape, bool)
                for b in boxes:
                    res[ok] |= s0.inside(b, fix["x"][i[ok]], fix["y"][i[ok]])
                return res
            real = in_at(words[wi][1] - taus).astype(float)
            null = in_at(rng.choice(starts, 200)[:, None] - taus[None]).astype(float).mean(0)
            ev.append((rd["subject"], rd["phase"], real, null, len(boxes), rd["id"]))
    subj = np.array([e[0] for e in ev])
    R, N = np.stack([e[2] for e in ev]), np.stack([e[3] for e in ev])
    phase = np.array([e[1] for e in ev])
    nb = np.array([e[4] for e in ev])

    def summary(mask):
        inv, ns, W = boot_W(subj[mask])
        D = R[mask] - N[mask]
        Ds = np.stack([np.bincount(inv, weights=D[:, k], minlength=ns) for k in range(D.shape[1])], 1)
        c = np.bincount(inv, minlength=ns).astype(float)
        curve = D.mean(0)
        k = int(np.argmax(curve))
        B = (W @ Ds) / (W @ c)[:, None]
        return {"events": int(mask.sum()), "patients": int(ns), "tau_star_s": float(taus[k]), "D_tau_star": float(curve[k]),
                "D_ci95": [float(x) for x in np.percentile(B[:, k], [2.5, 97.5])],
                "tau_star_ci95": [float(x) for x in np.percentile(taus[np.argmax(B, 1)], [2.5, 97.5])],
                "P_tau_star": float(R[mask][:, k].mean()), "Pnull_tau_star": float(N[mask][:, k].mean()),
                "curve": {"tau_s": taus.tolist(), "P": R[mask].mean(0).round(4).tolist(), "P_null": N[mask].mean(0).round(4).tolist()}}
    res = {"config": CFG, "ellipse_word_pairs": n_pairs, "readings_with_events": int(len({e[5] for e in ev})),
           "union": summary(np.ones(len(ev), bool)), "single_ellipse_words": summary(nb == 1),
           "phase3": summary(phase == 3), "phase12": summary(phase != 3)}
    for k in ("union", "single_ellipse_words", "phase3", "phase12"):
        print(k, {kk: v for kk, v in res[k].items() if kk != "curve"}, flush=True)
    save("lead_dedup.json", res)


# ------------------------------------------------------------------ E2

def egd_readings():
    return [r for r in json.loads((te.T / "readings.json").read_text()) if r["set"] == "egd_cxr"]


def aligned_csv(rid):
    return OUT / "egd_words" / rid / "timestamps_transcription.csv"


def align_stage():
    stats = {"records": 0, "multi_word_records": 0, "later_words": 0, "whisper_timed": 0, "proportional": 0}
    shifts = []
    for r in egd_readings():
        W = list(csv.DictReader(open(r["words_csv"])))
        off = [tuple(w) for w in json.loads((s14.OUT / "asr" / f"{r['id']}.json").read_text())["offline"]]
        ref = s14.ref_words(r)  # proportional split (word, start, end)
        match = dict((j, i) for i, j in s14.align(off, ref))
        out, j = [], 0
        for w in W:
            s, e, parts = float(w["timestamp_start_word"]), float(w["timestamp_end_word"]), w["word"].split()
            stats["records"] += 1
            if len(parts) <= 1:
                out.append([w["word"], s, e])
                j += len(parts)
                continue
            stats["multi_word_records"] += 1
            starts = []
            for k, p in enumerate(parts):
                prop = ref[j + k][1]
                if k == 0:
                    starts.append(s)
                    continue
                stats["later_words"] += 1
                cand = off[match[j + k]][1] if (j + k) in match else None
                if cand is not None and s <= cand <= e + 0.3:
                    stats["whisper_timed"] += 1
                    shifts.append(cand - prop)
                    starts.append(cand)
                else:
                    stats["proportional"] += 1
                    starts.append(prop)
            starts = np.maximum.accumulate(np.array(starts))
            ends = list(starts[1:]) + [max(e, starts[-1])]
            out += [[p, float(a), float(b)] for p, a, b in zip(parts, starts, ends)]
            j += len(parts)
        path = aligned_csv(r["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["word", "timestamp_start_word", "timestamp_end_word"])
            wr.writerows(out)
    shifts = np.array(shifts)
    stats["whisper_minus_proportional_s"] = {"median": float(np.median(shifts)), "mean_abs": float(np.abs(shifts).mean()),
                                             "p10": float(np.percentile(shifts, 10)), "p90": float(np.percentile(shifts, 90))}
    print(json.dumps(stats), flush=True)
    save("align.json", {"config": CFG, **stats})


def alignrows_stage():
    vocab = json.loads((s2.S2 / "vocab.json").read_text())
    dicoms = sorted({r["dicom"] for r in egd_readings()})
    img = {d: i for i, d in enumerate(dicoms)}  # as cxr_gaze_test.rows_stage
    acc = {}
    for r in egd_readings():
        ra = dict(r, words_csv=str(aligned_csv(r["id"])))
        o = s2.reading_rows(ra, vocab)
        if o is None:
            continue
        n = len(o["t"])
        o.update(img=np.full(n, img[r["dicom"]], np.int32), subject=np.array([r["subject"]] * n), reading=np.array([r["id"]] * n))
        for k, v in o.items():
            acc.setdefault(k, []).append(v)
    d = {k: np.concatenate(v) for k, v in acc.items()}
    tnet, tok = s11.textnet()
    e = s12.textside(d, lambda rid: aligned_csv(rid), 0.0, False, tnet, tok)
    (OUT / "egd_aligned").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "egd_aligned/rows_start.npz", **e)
    print("aligned rows", len(e["t"]), "positives", int(e["y"][:, G].sum()), flush=True)


# ------------------------------------------------------------------ E3

FR, HOP, SR = 400, 160, 16000


def vad_one(dicom):
    x = s14.read_audio(dicom)
    n = max(0, 1 + (len(x) - FR) // HOP)
    idx = np.arange(FR)[None] + HOP * np.arange(n)[:, None]
    en = 10 * np.log10((x[idx] ** 2).mean(1) + 1e-10)
    floor = np.array([np.percentile(en[max(0, i - 999):i + 1], 10) for i in range(n)])  # causal: frames so far, max 10 s
    raw = en > floor + 12.0
    on = np.zeros(n, bool)
    last = np.full(n, -np.inf)  # time of the last confirmed speech frame <= frame i
    run, state, last_t = 0, False, -np.inf
    tt = (np.arange(n) * HOP + FR) / SR  # frame end
    for i in range(n):
        run = run + 1 if raw[i] else 0
        if run >= 10 or (state and raw[i]):
            state, last_t = True, tt[i]
        elif state and tt[i] - last_t > 0.2:
            state = False
        on[i], last[i] = state, last_t
    return tt, on, last


def vad_feats(z, t):
    i = np.searchsorted(z["tt"], t, side="right") - 1
    ok = i >= 0
    ic = np.clip(i, 0, None)
    speaking = np.where(ok, z["on"][ic], False).astype(np.float32)
    pause = np.where(ok, np.minimum(5.0, t - z["last"][ic]), 5.0)
    pause = np.where(np.isfinite(pause), pause, 5.0).astype(np.float32)
    return speaking, np.where(speaking > 0, 0.0, pause).astype(np.float32)


def vad_stage():
    (OUT / "vad").mkdir(parents=True, exist_ok=True)
    d = s11.test_rows("egd_cxr")
    agree, n = 0, 0
    for k, r in enumerate(egd_readings()):
        p = OUT / "vad" / f"{r['id']}.npz"
        if not p.exists():
            tt, on, last = vad_one(r["dicom"])
            np.savez(p, tt=tt, on=on, last=last)
        z = np.load(p)
        ri = d["reading"] == r["id"]
        if ri.any():
            ref = s2.Dictation(r["id"], r["words_csv"])(d["t"][ri])[:, 0]
            agree += int((vad_feats(z, d["t"][ri])[0] == ref).sum())
            n += int(ri.sum())
        if k % 100 == 0:
            print(k, r["id"], flush=True)
    save("vad.json", {"config": CFG, "rows": n, "agreement_with_reference_speaking": agree / max(n, 1),
                      "note": "noise floor over frames [max(0, i-999), i], i.e. causal from the first frame"})
    print("VAD agreement", agree / max(n, 1), flush=True)


def with_vad(e):
    e = dict(e)
    ds = e["dstate"].copy()
    for rid in np.unique(e["reading"]):
        ri = np.flatnonzero(e["reading"] == rid)
        z = np.load(OUT / "vad" / f"{rid}.npz")
        ds[ri, 0], ds[ri, 1] = vad_feats(z, e["t"][ri])
    e["dstate"] = ds
    return e


def earliest(d, wcsv):
    """[rows, 16] groups of the earliest group word in (t, t+2 s] (as s13)"""
    Y = d["y"][:, G].astype(bool)
    E = np.zeros_like(Y)
    for rid in np.unique(d["reading"]):
        ri = np.flatnonzero(d["reading"] == rid)
        dc = s2.Dictation(rid, wcsv(rid))
        g = dc.tags[:, NSP:][:, G].astype(bool)
        t = d["t"][ri]
        inw = (dc.s[None] > t[:, None]) & (dc.s[None] <= t[:, None] + 2.0) & g.any(1)[None]
        s_in = np.where(inw, dc.s[None], np.inf)
        tie = inw & (s_in == s_in.min(1)[:, None])
        E[ri] = (tie[:, :, None] & g[None]).any(1)
    return E


def ranking(E, P, subj, ref="NA5"):
    keep = E.any(1)
    out = {"rows": int(keep.sum())}
    for name in P:
        p = P[name][keep]
        order = np.argsort(-p, 1)
        rank = np.argmax(E[keep][np.arange(keep.sum())[:, None], order], 1) + 1  # best rank of an earliest group
        out[name] = {"hit@1": float((rank == 1).mean()), "hit@3": float((rank <= 3).mean()), "mrr": float((1 / rank).mean())}
        out[name]["_rank"] = rank
    for name in P:
        if name == ref:
            continue
        for k, f in (("hit@1", lambda r: (r == 1).astype(float)), ("hit@3", lambda r: (r <= 3).astype(float)), ("mrr", lambda r: 1 / r)):
            out[name][f"d_{k}"] = mean_ci(f(out[name]["_rank"]) - f(out[ref]["_rank"]), subj[keep])
    for name in P:
        out[name].pop("_rank")
    return out


def egdeval_stage():
    import torch
    tnet, tok = s11.textnet()
    feats = feats_of("egd_cxr")
    _, gpath = s12.test_paths()
    wref, _ = s12.test_paths()
    res = {"config": CFG, "conditions": {}}
    base = s11.test_rows("egd_cxr")
    ali = dict(np.load(OUT / "egd_aligned/rows_start.npz"))
    for lab, d, wcsv in (("original", base, wref), ("aligned", ali, lambda rid: aligned_csv(rid))):
        conds = {"start (paper)": (d, None)}
        e = s12.regaze(s12.textside(d, wcsv, 0.0, True, tnet, tok), gpath, s12.strict_newest)
        conds["word end, strict gaze (retrained)"] = (e, s12.AV / "s5")
        a = s12.regaze(s14.asr_inputs(d, tnet, tok), gpath, s12.strict_newest)
        conds["ASR, reference timing (retrained word end)"] = (a, s12.AV / "s5")
        conds["ASR, VAD timing (retrained word end)"] = (with_vad(a), s12.AV / "s5")
        conds["ASR, VAD timing (frozen paper models)"] = (with_vad(a), None)
        E = earliest(d, wcsv)
        for c, (x, root) in conds.items():
            P = {m: s11.predict(m, x, feats, root) for m in ("NA5", "NB5L")}
            if lab == "original" and root is None and c == "start (paper)":
                res["selfcheck_max_abs_diff_vs_saved"] = {m: float(np.abs(P[m] - v).max()) for m, v in s11.saved_preds("egd_cxr").items()}
                print("selfcheck", res["selfcheck_max_abs_diff_vs_saved"], flush=True)
            r = s11.compare(d["y"][:, G], P, d["subject"])
            r["ranking"] = ranking(E, P, d["subject"])
            res["conditions"][f"{lab} | {c}"] = r
            s11.show(f"egd {lab} | {c}", r)
            print("   hit@1", {m: round(r["ranking"][m]["hit@1"], 4) for m in P}, flush=True)
            np.save(OUT / f"pred_egd_{lab}_{re.sub(r'[^a-z0-9]+', '_', c.lower())}_NB5L.npy", P["NB5L"])
            np.save(OUT / f"pred_egd_{lab}_{re.sub(r'[^a-z0-9]+', '_', c.lower())}_NA5.npy", P["NA5"])
    res["rows"] = {"original": int(len(base["t"])), "aligned": int(len(ali["t"]))}
    save("egd_eval.json", res)


# ------------------------------------------------------------------ E4

def onsets(rows, wcsv):
    """s8 2-s-gap onsets: (row indices in [tw-2, tw), group j, subject, tw)"""
    LEX = s2.Dictation.LEX
    out = []
    for rid in np.unique(rows["reading"]):
        W = list(csv.DictReader(open(wcsv(rid))))
        wl = [w["word"].lower() for w in W]
        s_t = np.array([float(w["timestamp_start_word"]) for w in W])
        tags = np.array([[bool(LEX[g].search(x)) for g in G] for x in wl], bool).reshape(len(W), len(G))
        ri = np.flatnonzero(rows["reading"] == rid)
        ri = ri[np.argsort(rows["t"][ri])]
        rt = rows["t"][ri]
        for j in range(len(G)):
            tws = s_t[tags[:, j]]
            for tw in tws:
                if ((tws < tw) & (tws > tw - 2.0)).any():
                    continue
                before = ri[(rt >= tw - 2.0) & (rt < tw)]
                if len(before):
                    out.append((before, j, rows["subject"][ri[0]], tw))
    return out


def leads(ons, P, T):
    """T [rows, 16] thresholds"""
    out = []
    for before, j, _, _ in ons:
        h = P[before, j] >= T[before, j]
        run = 0
        for v in h[::-1]:
            if not v:
                break
            run += 1
        out.append(0.5 * run)
    return np.array(out)


def thresholds_stage():
    from sklearn.model_selection import GroupKFold
    data, _ = s5.sets()
    dev_rows, dev_p = data["dev"]
    dev_neg = dev_rows["y"][:, G] == 0
    tr = {m: np.array([np.quantile(dev_p[m][dev_neg[:, j], j], 0.9) for j in range(len(G))]) for m in ("NA5", "NB5L")}
    wcsv, _ = s12.test_paths()
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        rows, preds = data[st]
        Y = rows["y"][:, G]
        P = {m: preds[m] for m in ("NA5", "NB5L")}
        ons = onsets(rows, wcsv)
        osub = np.array([o[2] for o in ons])
        schemes = {"dev_transferred": {m: np.broadcast_to(tr[m], Y.shape) for m in P}}
        if st == "egd_cxr":
            oof = {m: np.zeros(Y.shape) for m in P}
            for a, b in GroupKFold(5).split(Y, groups=rows["subject"]):
                for m in P:
                    oof[m][b] = np.array([np.quantile(P[m][a][Y[a, j] == 0, j], 0.9) for j in range(len(G))])[None]
            schemes["egd_5fold_oof"] = oof
        st_res = {"onsets": len(ons)}
        for name, T in schemes.items():
            L = {m: leads(ons, P[m], T[m]) for m in P}
            st_res[name] = {"realized_fpr": {m: float(np.mean([(P[m][Y[:, j] == 0, j] >= T[m][Y[:, j] == 0, j]).mean()
                                                               for j in range(len(G))])) for m in P},
                            "lead_mean_s": {m: float(L[m].mean()) for m in P},
                            "ge1s": {m: float((L[m] >= 1).mean()) for m in P},
                            "lead_diff": mean_ci(L["NB5L"] - L["NA5"], osub),
                            "ge1s_diff": mean_ci((L["NB5L"] >= 1).astype(float) - (L["NA5"] >= 1), osub)}
            print(st, name, json.dumps(st_res[name]), flush=True)
        st_res["ranking"] = ranking(earliest(rows, wcsv), P, rows["subject"])
        print(st, "ranking", json.dumps(st_res["ranking"]), flush=True)
        res["sets"][st] = st_res
    save("thresholds.json", res)


# ------------------------------------------------------------------ E5

def support_stage():
    res = {"config": CFG, "rule": ">= 10 distinct positive patients", "sets": {}}
    for st in SETS:
        d = dict(np.load(te.T / f"rows_{st}.npz"))
        Y = d["y"][:, G]
        pp = {s2.LEX_NAMES[g]: int(len(np.unique(d["subject"][Y[:, j] > 0]))) for j, g in enumerate(G)}
        keep = [j for j, g in enumerate(G) if pp[s2.LEX_NAMES[g]] >= 10]
        P = {m: p[:, keep] for m, p in s11.saved_preds(st).items()}
        r = s11.compare(Y[:, keep], P, d["subject"])
        res["sets"][st] = {"positive_patients": pp, "positive_rows": {s2.LEX_NAMES[g]: int(Y[:, j].sum()) for j, g in enumerate(G)},
                           "supported_groups": [s2.LEX_NAMES[G[j]] for j in keep], "supported_macro": r}
        s11.show(f"{st} supported ({len(keep)} groups)", r)
    save("support.json", res)


# ------------------------------------------------------------------ E6

def winmod(d, v):
    e = dict(d)
    if v == "nowin":
        sh = np.zeros_like(d["shown"])
        sh[d["gvalid"]] = np.array([0, 0, 1, 1], sh.dtype)
        e["shown"] = sh
    else:
        e["uv"] = np.zeros_like(d["uv"])
    return e


def winprep_stage():
    for v in ("nowin", "winonly"):
        R = OUT / v
        link(R / "s2/vocab.json", s2.OUT / "s2/vocab.json")
        link(R / "s3/feats_rad.npy", s2.OUT / "s3/feats_rad.npy")
        for part in ("fit", "dev"):
            link(R / "s5" / f"text_{part}.npz", s2.OUT / "s5" / f"text_{part}.npz")
            np.savez(R / "s2" / f"rows_{part}.npz", **winmod(s2.load_rows(part), v))
        print(v, "ready", flush=True)


def train_stage(root, variant, seed):
    if root == "winonly":
        s12.patch_where()
    s2.S2 = OUT / root / "s2"
    s2.train(variant, seed)


def wineval_stage():
    orig = s2.make_net
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        d = s11.test_rows(st)
        feats = feats_of(st)
        P = dict(s11.saved_preds(st))
        s2.make_net = orig
        P["NB5L_nowin"] = s11.predict("NB5L", winmod(d, "nowin"), feats, OUT / "nowin/s5")
        s12.patch_where()
        P["NB5L_winonly"] = s11.predict("NB5L", winmod(d, "winonly"), feats, OUT / "winonly/s5")
        s2.make_net = orig
        Y = d["y"][:, G]
        r = s11.compare(Y, P, d["subject"])
        r["vs_full"] = s11.compare(Y, P, d["subject"], ref="NB5L")["delta"]
        res["sets"][st] = r
        s11.show(st, r)
    save("window.json", res)


# ------------------------------------------------------------------ E7

def donor_stage():
    import torch
    res = {"config": CFG, "sets": {}}
    prep = {r["id"]: r for r in json.loads((s2.OUT / "prep/readings.json").read_text())}
    test = {r["id"]: r for r in json.loads((te.T / "readings.json").read_text()) if r["set"] == "reflacx_test"}
    for st in ("dev", "reflacx_test"):
        if st == "dev":
            d = s2.load_rows("dev")
            z = np.load(s2.OUT / "s5/text_dev.npz")
            d["rtok"], d["rpad"], d["prior"] = z["rtok"], z["rpad"], z["prior"]
            feats = torch.from_numpy(np.load(s2.OUT / "s3/feats_rad.npy")).cuda()
            info = prep
            wcsv = lambda rid: s2.DATA / rid / "timestamps_transcription.csv"
            gpath = lambda rid: s2.OUT / "prep/gaze30" / f"{rid}.npz"
        else:
            d = s11.test_rows(st)
            feats = feats_of(st)
            info = test
            wcsv, gpath = s12.test_paths()
        rids = np.unique(d["reading"])
        img = {}
        for rid in rids:
            img.setdefault(info[rid]["dicom"], []).append(rid)
        multi = {k: v for k, v in img.items() if len(v) >= 2}
        t0 = {rid: float(min(float(w["timestamp_start_word"]) for w in csv.DictReader(open(wcsv(rid)))))
              for v in multi.values() for rid in v}
        own_rows = np.flatnonzero(np.isin(d["reading"], [r for v in multi.values() for r in v]))
        sub = {k: v[own_rows] for k, v in d.items()}
        p_own = s11.predict("NB5L", sub, feats)
        p_na = s11.predict("NA5", sub, feats)
        acc, cnt = np.zeros_like(p_own), np.zeros(len(own_rows))
        for v in multi.values():
            for rid in v:
                ri = np.flatnonzero(sub["reading"] == rid)
                for dn in v:
                    if dn == rid:
                        continue
                    x = {k: a[ri] for k, a in sub.items()}
                    zg = np.load(gpath(dn))
                    newest = np.floor((x["t"] - t0[rid] + t0[dn]) * RATE).astype(int)
                    x["uv"], x["gvalid"], x["shown"] = s12.gaze_from(zg, newest)
                    acc[ri] += s11.predict("NB5L", x, feats)
                    cnt[ri] += 1
        p_don = acc / cnt[:, None]
        Y = sub["y"][:, G]
        P = {"NA5": p_na, "NB5L_donor": p_don, "NB5L": p_own}
        r = s11.compare(Y, P, sub["subject"])
        r["own_minus_donor"] = s11.compare(Y, P, sub["subject"], ref="NB5L_donor")["delta"]["NB5L"]
        r.update(images=len(multi), readings=int(sum(len(v) for v in multi.values())),
                 patients=int(len(np.unique(sub["subject"]))), rows=int(len(own_rows)))
        res["sets"][st] = r
        s11.show(f"{st} donor", r)
        print("  own - donor", r["own_minus_donor"], flush=True)
    save("donor.json", res)


# ------------------------------------------------------------------ E8

def blocks_stage():
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        d = s11.test_rows(st)
        feats = feats_of(st)
        P = dict(s11.saved_preds(st))
        rng = np.random.default_rng(20261129)
        newest = np.floor(d["t"] * RATE).astype(int)
        tok_t = (newest[:, None] - GSTEP * np.arange(NGZ - 1, -1, -1)[None]) / RATE
        for L in (1.0, 2.0):
            ph = {rid: rng.uniform(0, 2 * L) for rid in np.unique(d["reading"])}
            phase = np.array([ph[r] for r in d["reading"]])
            lost = (np.floor((tok_t + phase[:, None]) / L) % 2) == 0
            x = dict(d)
            x["gvalid"] = d["gvalid"] & ~lost
            x["uv"] = np.where(x["gvalid"][..., None], d["uv"], 0).astype(d["uv"].dtype)
            x["shown"] = np.where(x["gvalid"][..., None], d["shown"], 0).astype(d["shown"].dtype)
            P[f"NB5L_blocks_{L:g}s"] = s11.predict("NB5L", x, feats)
        x = dict(d)
        x["gvalid"] = np.zeros_like(d["gvalid"])
        x["uv"], x["shown"] = np.zeros_like(d["uv"]), np.zeros_like(d["shown"])
        P["NB5L_no_gaze_input"] = s11.predict("NB5L", x, feats)
        r = s11.compare(d["y"][:, G], P, d["subject"])
        res["sets"][st] = r
        s11.show(f"{st} blocks", r)
    save("blocks.json", res)


# ------------------------------------------------------------------ E9

def simulate(rows, P, theta, cooldown=4.0):
    """suggestions [rows, 16] bool with per-group cooldown, per reading in time order"""
    S = np.zeros(P.shape, bool)
    for rid in np.unique(rows["reading"]):
        ri = np.flatnonzero(rows["reading"] == rid)
        ri = ri[np.argsort(rows["t"][ri])]
        last = np.full(P.shape[1], -np.inf)
        for i in ri:
            t = rows["t"][i]
            s = (P[i] >= theta) & (t - last >= cooldown - 1e-9)
            S[i] = s
            last[s] = t
    return S


def replay_stage():
    data, _ = s5.sets()
    dev_rows, dev_p = data["dev"]
    dneg = dev_rows["y"][:, G] == 0
    wcsv, _ = s12.test_paths()
    qs = np.geomspace(1e-4, 0.3, 40)
    res = {"config": CFG, "cooldown_s": 4.0, "budgets": {}}
    for B in (1, 2, 4, 8):
        res["budgets"][B] = {}
        chosen = {}
        for m in ("NA5", "NB5L"):
            best = None
            for q in qs:
                th = np.array([np.quantile(dev_p[m][dneg[:, j], j], 1 - q) for j in range(len(G))])
                S = simulate(dev_rows, dev_p[m], th)
                fa = (S & dneg).sum() / (len(dev_rows["t"]) * 0.5 / 60)
                if fa <= B:
                    best = (q, th, fa)
            chosen[m] = best
        res["budgets"][B]["dev"] = {m: {"q": v[0], "fa_per_min": float(v[2])} for m, v in chosen.items()}
        for st in SETS:
            rows, preds = data[st]
            Y = rows["y"][:, G] > 0
            mins = len(rows["t"]) * 0.5 / 60
            ons = onsets(rows, wcsv)
            osub = np.array([o[2] for o in ons])
            out = {}
            cov = {}
            for m in ("NA5", "NB5L"):
                S = simulate(rows, preds[m], chosen[m][1])
                good = S & Y
                c = []
                for before, j, _, tw in ons:
                    early = before[rows["t"][before] <= tw - 1.0 + 1e-9]  # rows in [tw-2, tw-1]: >= 1 s ahead
                    c.append(bool(good[early, j].any()))
                cov[m] = np.array(c, float)
                out[m] = {"fa_per_min": float((S & ~Y).sum() / mins), "suggestions_per_min": float(S.sum() / mins),
                          "precision": float(good.sum() / max(S.sum(), 1)), "onset_coverage_ge1s": float(cov[m].mean())}
            out["coverage_diff"] = mean_ci(cov["NB5L"] - cov["NA5"], osub)
            res["budgets"][B][st] = out
            print(B, st, json.dumps(out), flush=True)
    save("replay.json", res)


# ------------------------------------------------------------------ E10

def llmfeat_stage():
    s15 = load("s15", "cxr_gaze_s15.py")
    tok, net = s15.tokenizer(), s15.trained_prior()
    R = OUT / "llmend"
    link(R / "s2/vocab.json", s2.OUT / "s2/vocab.json")
    link(R / "s3/feats_rad.npy", s2.OUT / "s3/feats_rad.npy")
    twc, _ = s12.train_paths()
    tsc, _ = s12.test_paths()
    parts = [(p, s12.AV / "s2" / f"rows_{p}.npz", twc, R / "s5" / f"text_{p}.npz") for p in ("fit", "dev")]
    parts += [(st, s12.OUT / f"inputs_{st}_end_0_strict_gaze.npz", tsc, OUT / f"llmend_text_{st}.npz") for st in SETS]
    for p in ("fit", "dev"):
        link(R / "s2" / f"rows_{p}.npz", s12.AV / "s2" / f"rows_{p}.npz")
    (R / "s5").mkdir(parents=True, exist_ok=True)
    for part, rpath, wcsv, dst in parts:
        if dst.exists():
            continue
        rows = np.load(rpath)
        words, keys = {}, []
        for rid in np.unique(rows["reading"]):
            dc = s2.Dictation(rid, wcsv(rid))
            words[rid] = [w["word"] for w in csv.DictReader(open(wcsv(rid)))]
            ri = np.flatnonzero(rows["reading"] == rid)
            a = np.maximum.accumulate(dc.e)
            for i, k in zip(ri, np.searchsorted(a, rows["t"][ri], side="right")):
                keys.append((i, rid, int(k)))
        keys.sort()
        U, P, Q = s15.prefix_features(net, tok, words, [(r, k) for _, r, k in keys])
        np.savez(dst, rtok=U, rpad=P, prior=Q)
        print(json.dumps({"part": part, "rows": len(keys)}), flush=True)


def llmeval_stage():
    res = {"config": CFG, "condition": "end+0, strict gaze; Qwen2.5-1.5B LoRA prior", "sets": {}}
    rad = json.loads((s12.OUT / "avail_retrain.json").read_text())["sets"]
    for st in SETS:
        e = dict(np.load(s12.OUT / f"inputs_{st}_end_0_strict_gaze.npz"))
        z = np.load(OUT / f"llmend_text_{st}.npz")
        e["rtok"], e["rpad"], e["prior"] = z["rtok"], z["rpad"], z["prior"]
        feats = feats_of(st)
        P = {m: s11.predict(m, e, feats, OUT / "llmend/s5") for m in ("NA5", "NB5L")}
        r = s11.compare(e["y"][:, G], P, e["subject"])
        r["radbert_word_end"] = rad[st]
        res["sets"][st] = r
        s11.show(f"{st} LLM word end", r)
    save("llm_word_end.json", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--root")
    ap.add_argument("--variant")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.stage == "train":
        train_stage(a.root, a.variant, a.seed)
        return
    {"lead": lead_stage, "align": align_stage, "alignrows": alignrows_stage, "vad": vad_stage, "egdeval": egdeval_stage,
     "thresholds": thresholds_stage, "support": support_stage, "winprep": winprep_stage, "wineval": wineval_stage,
     "donor": donor_stage, "blocks": blocks_stage, "replay": replay_stage, "llmfeat": llmfeat_stage,
     "llmeval": llmeval_stage}[a.stage]()


if __name__ == "__main__":
    main()
