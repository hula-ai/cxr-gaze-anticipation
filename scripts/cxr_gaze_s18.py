#!/usr/bin/env python3
"""S18 of configs/cxr_gaze/s18_replay_v1.json (CPU, saved predictions):

  replay     E1 continuous display replay at matched false-display budgets, source-frozen thresholds -> s18/replay.json
  pathology  E2 macro AUROC/AUPRC over the 11 non-anatomy groups                                  -> s18/pathology.json
  rank       E4 next-named top-1/top-3 with the word-end models                                    -> s18/rank_word_end.json
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = "configs/cxr_gaze/s18_replay_v1.json"
MODELS = ("NA5", "NB5L")
BUDGETS = (1, 2, 4)
FGRID = np.geomspace(0.0005, 0.3, 60)
B, SEED = 2000, 20261201


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s2, s5, s8, s12, te = (load(n, f) for n, f in (("s2", "cxr_gaze_s2.py"), ("s5", "cxr_gaze_s5.py"), ("s8", "cxr_gaze_s8.py"),
                                                 ("s12", "cxr_gaze_s12.py"), ("te", "cxr_gaze_test.py")))
G = s2.groups()
NSP = len(s2.Dictation.SP)
OUT = s2.OUT / "s18"
NAMES = [s2.LEX_NAMES[g] for g in G]
ANAT = {"cardiomegaly|cardiac|heart", "mediastin", "hil", "pleural", "bronch|airway"}


# ------------------------------------------------------------------ data

def data(protocol):
    """{set: (rows, {model: probs [n,16]})} for dev, reflacx_test, egd_cxr"""
    if protocol == "main":
        d, _ = s5.sets()
        return {k: (v[0], {m: v[1][m] for m in MODELS}) for k, v in d.items()}
    A = s12.AV
    dev = dict(np.load(A / "s2/rows_dev.npz"))
    out = {"dev": (dev, {m: np.mean([np.load(A / "s5" / m / f"s{s}/dev.npy") for s in range(3)], 0) for m in MODELS})}
    for st in te.SETS:
        rows = dict(np.load(s12.OUT12 / f"inputs_{st}_end_0_strict_gaze.npz")) if hasattr(s12, "OUT12") else \
            dict(np.load(s2.OUT / "s12" / f"inputs_{st}_end_0_strict_gaze.npz"))
        out[st] = (rows, {m: np.load(s2.OUT / "s12" / f"pred_avail0_{st}_{m}.npy") for m in MODELS})
    return out


def words_path(st):
    if st in ("dev", "fit"):
        return lambda rid: s2.DATA / rid / "timestamps_transcription.csv"
    p = {r["id"]: r["words_csv"] for r in json.loads((te.T / "readings.json").read_text())}
    return lambda rid: p[rid]


def onsets(rows, st):
    """per reading: list of (group j, onset time u, negated), exactly as s8 (csv words, lexicon tags, 2-s gap rule)"""
    wp = words_path(st)
    LEX = s2.Dictation.LEX
    out = {}
    for rid in np.unique(rows["reading"]):
        W = list(csv.DictReader(open(wp(rid))))
        wl = [w["word"].lower() for w in W]
        st_ = np.array([float(w["timestamp_start_word"]) for w in W])
        tags = np.array([[bool(LEX[g].search(x)) for g in G] for x in wl], bool).reshape(len(W), len(G))
        negs = np.array([s8.is_negated(wl, k) for k in range(len(W))], bool)
        lst = []
        for j in range(len(G)):
            idx = np.flatnonzero(tags[:, j])
            tws = st_[idx]
            for wi, tw in zip(idx, tws):
                if ((tws < tw) & (tws > tw - 2.0)).any():
                    continue
                lst.append((j, float(tw), bool(negs[wi])))
        out[str(rid)] = lst
    return out


# ------------------------------------------------------------------ E1 replay

def thresholds(dev, p, f):
    Y = dev["y"][:, G] == 1
    return np.array([np.quantile(p[~Y[:, j], j], 1.0 - f) for j in range(len(G))])


def replay(rows, p, tau, ons):
    """per reading: displays (n, false, ticks) and covered onsets with leads"""
    Y = rows["y"][:, G] == 1
    res = {}
    for rid in np.unique(rows["reading"]):
        ri = np.flatnonzero(rows["reading"] == rid)
        ri = ri[np.argsort(rows["t"][ri])]
        last = np.full(len(G), -np.inf)
        disp = []
        for i in ri:
            t = rows["t"][i]
            r = p[i] / tau
            q = (r >= 1.0) & (t - last >= 4.0 - 1e-9)
            if q.any():
                j = int(np.argmax(np.where(q, r, -np.inf)))
                last[j] = t
                disp.append((float(t), j, bool(Y[i, j])))
        cov = []
        for j, u, neg in ons[str(rid)]:
            ts = [t for t, jj, ok in disp if jj == j and ok and u - 2.0 <= t < u]
            cov.append((bool(ts), (u - min(ts)) if ts else 0.0, neg))
        res[str(rid)] = {"n": len(disp), "false": sum(1 for d in disp if not d[2]), "ticks": len(ri), "cov": cov}
    return res


def agg(rep, keep=None):
    n = sum(v["n"] for v in rep.values()); fa = sum(v["false"] for v in rep.values())
    mins = sum(v["ticks"] for v in rep.values()) * 0.5 / 60
    cv = [c for v in rep.values() for c in v["cov"] if keep is None or keep(c)]
    hit = [c for c in cv if c[0]]
    return {"displays_per_min": n / mins, "false_per_min": fa / mins, "precision": (n - fa) / max(n, 1),
            "coverage": len(hit) / max(len(cv), 1), "lead_covered_s": float(np.mean([c[1] for c in hit])) if hit else 0.0,
            "onsets": len(cv)}


def per_subject(rep, subj_of, keep=None):
    """patient-level sums: displays, false, minutes, onsets, covered"""
    S = {}
    for rid, v in rep.items():
        s = subj_of[rid]
        a = S.setdefault(s, np.zeros(5))
        cv = [c for c in v["cov"] if keep is None or keep(c)]
        a += [v["n"], v["false"], v["ticks"] * 0.5 / 60, len(cv), sum(c[0] for c in cv)]
    return S


def boot_cmp(RA, RB, subj_of, keep=None):
    A, Bm = per_subject(RA, subj_of, keep), per_subject(RB, subj_of, keep)
    keys = sorted(A)
    a, b = np.stack([A[k] for k in keys]), np.stack([Bm[k] for k in keys])
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys)) for _ in range(B)]).astype(float)
    def stats(x):
        s = W @ x
        return {"coverage": s[:, 4] / np.maximum(s[:, 3], 1), "precision": (s[:, 0] - s[:, 1]) / np.maximum(s[:, 0], 1),
                "false_per_min": s[:, 1] / s[:, 2]}
    sa, sb = stats(a), stats(b)
    tot = lambda x: {"coverage": x[:, 4].sum() / x[:, 3].sum(), "precision": (x[:, 0].sum() - x[:, 1].sum()) / max(x[:, 0].sum(), 1),
                     "false_per_min": x[:, 1].sum() / x[:, 2].sum()}
    ta, tb = tot(a), tot(b)
    return {k: {"diff": float(ta[k] - tb[k]), "ci95": [float(z) for z in np.percentile(sa[k] - sb[k], [2.5, 97.5])]} for k in ta}


def replay_stage():
    res = {"config": CFG, "protocols": {}}
    for prot in ("main", "word_end"):
        D = data(prot)
        dev_rows, dev_p = D["dev"]
        ons = {st: onsets(D[st][0], st) for st in D}
        subj = {st: {str(r): str(s) for r, s in zip(D[st][0]["reading"], D[st][0]["subject"])} for st in D}
        pr = {}
        curve = {m: [(f, thresholds(dev_rows, dev_p[m], f)) for f in FGRID] for m in MODELS}
        curve = {m: [(f, tau, agg(replay(dev_rows, dev_p[m], tau, ons["dev"]))) for f, tau in c] for m, c in curve.items()}
        res.setdefault("dev_curves", {})[prot] = {m: [[float(f), a["false_per_min"], a["coverage"]] for f, _, a in c] for m, c in curve.items()}
        for Bud in BUDGETS:
            chosen, rep = {}, {}
            for m in MODELS:
                best = None
                for f, tau, a in curve[m]:
                    if a["false_per_min"] <= Bud:
                        best = (f, tau, a)
                chosen[m] = {"f": float(best[0]), "dev": best[2]}
                rep[m] = {st: replay(D[st][0], D[st][1][m], best[1], ons[st]) for st in ("reflacx_test", "egd_cxr")}
            out = {"chosen": chosen, "sets": {}}
            for st in ("reflacx_test", "egd_cxr"):
                out["sets"][st] = {m: {"all": agg(rep[m][st]), "non_negated": agg(rep[m][st], lambda c: not c[2])} for m in MODELS}
                out["sets"][st]["NB5L-NA5"] = {"all": boot_cmp(rep["NB5L"][st], rep["NA5"][st], subj[st]),
                                               "non_negated": boot_cmp(rep["NB5L"][st], rep["NA5"][st], subj[st], lambda c: not c[2])}
            pr[f"budget_{Bud}_per_min"] = out
            print(prot, Bud, json.dumps({st: {m: {k: round(v, 3) for k, v in out["sets"][st][m]["all"].items()} for m in MODELS}
                                         for st in out["sets"]}), flush=True)
            print("   diff", json.dumps({st: out["sets"][st]["NB5L-NA5"]["all"] for st in out["sets"]}), flush=True)
        res["protocols"][prot] = pr
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replay.json").write_text(json.dumps(res, indent=1) + "\n")


# ------------------------------------------------------------------ E2 pathology groups

def pathology_stage():
    keep = np.array([n not in ANAT for n in NAMES])
    res = {"config": CFG, "groups": [n for n, k in zip(NAMES, keep) if k], "protocols": {}}
    for prot in ("main", "word_end"):
        D = data(prot)
        pr = {}
        for st in ("reflacx_test", "egd_cxr"):
            rows, P = D[st]
            Y = rows["y"][:, G][:, keep]
            inv, counts = s8.make_boot_counts(rows["subject"])
            au, ap, bau, bap = s8.boot_macro_metrics(Y, {m: P[m][:, keep] for m in MODELS}, inv, counts)
            pr[st] = {"auroc": au, "auprc": ap,
                      "auroc_diff": {"diff": au["NB5L"] - au["NA5"], "ci95": [float(x) for x in np.percentile(bau["NB5L"] - bau["NA5"], [2.5, 97.5])]},
                      "auprc_diff": {"diff": ap["NB5L"] - ap["NA5"], "ci95": [float(x) for x in np.percentile(bap["NB5L"] - bap["NA5"], [2.5, 97.5])]}}
            print(prot, st, json.dumps(pr[st]), flush=True)
        res["protocols"][prot] = pr
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pathology.json").write_text(json.dumps(res, indent=1) + "\n")


# ------------------------------------------------------------------ E4 rank, word end

def rank_stage():
    D = data("word_end")
    res = {"config": CFG, "sets": {}}
    for st in ("reflacx_test", "egd_cxr"):
        rows, P = D[st]
        wp = words_path(st)
        Y = rows["y"][:, G].astype(bool)
        E = np.zeros_like(Y)
        for rid in np.unique(rows["reading"]):
            ri = np.flatnonzero(rows["reading"] == rid)
            dc = s2.Dictation(rid, wp(rid))
            g = dc.tags[:, NSP:][:, G].astype(bool)
            has = g.any(1)
            t = rows["t"][ri]
            inw = (dc.s[None] > t[:, None]) & (dc.s[None] <= t[:, None] + 2.0) & has[None]
            s_in = np.where(inw, dc.s[None], np.inf)
            tie = inw & (s_in == s_in.min(1)[:, None])
            E[ri] = (tie[:, :, None] & g[None]).any(1)
        keep = Y.any(1)
        Ek, subj = E[keep], rows["subject"][keep]
        su, inv = np.unique(subj, return_inverse=True)
        n_s = np.bincount(inv, minlength=len(su)).astype(float)
        rng = np.random.default_rng(SEED)
        W = np.stack([np.bincount(rng.integers(0, len(su), len(su)), minlength=len(su)) for _ in range(B)]).astype(float)
        out = {"rows": int(keep.sum())}
        for k in (1, 3):
            hits = {}
            for m in MODELS:
                top = np.argsort(-P[m][keep], 1)[:, :k]
                h = Ek[np.arange(len(Ek))[:, None], top].any(1).astype(float)
                hits[m] = (float(h.mean()), np.bincount(inv, weights=h, minlength=len(su)))
            bt = {m: (W @ v[1]) / (W @ n_s) for m, v in hits.items()}
            out[f"hit@{k}"] = {m: v[0] for m, v in hits.items()}
            out[f"hit@{k}_diff"] = {"diff": hits["NB5L"][0] - hits["NA5"][0],
                                    "ci95": [float(x) for x in np.percentile(bt["NB5L"] - bt["NA5"], [2.5, 97.5])]}
        res["sets"][st] = out
        print(st, json.dumps(out), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rank_word_end.json").write_text(json.dumps(res, indent=1) + "\n")


def mismatch_stage():
    """E5 (amendment 1): s7 NB5L_mis on test rows with gaze of another reading of another image (GPU)"""
    import torch
    s11 = load("s11", "cxr_gaze_s11.py")
    res = {"config": CFG, "sets": {}}
    for st in ("reflacx_test", "egd_cxr"):
        d = s11.test_rows(st)
        rng = np.random.default_rng(20261125)
        n_ = len(d["y"])
        src = rng.integers(0, n_, n_)
        for _ in range(100):
            bad = (d["img"][src] == d["img"]) | (d["reading"][src] == d["reading"])
            if not bad.any():
                break
            src[bad] = rng.integers(0, n_, int(bad.sum()))
        assert not ((d["img"][src] == d["img"]) | (d["reading"][src] == d["reading"])).any()
        e = dict(d)
        for k in ("uv", "gvalid", "shown"):
            e[k] = d[k][src]
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        P = dict(s11.saved_preds(st))
        P["NB5L_mis"] = s11.predict("NB5L", e, feats, OUT / "mis_root")  # NB5L architecture, s7 mismatched weights
        assert np.abs(s11.predict("NB5L", d, feats) - P["NB5L"]).max() < 1e-3  # self-check: reproduces saved Full
        np.save(OUT / f"pred_mis_{st}.npy", P["NB5L_mis"])
        Y = d["y"][:, G]
        inv, counts = s8.make_boot_counts(d["subject"])
        au, ap, bau, bap = s8.boot_macro_metrics(Y, {m: P[m] for m in ("NA5", "NB5L", "NB5L_mis")}, inv, counts)
        ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
        res["sets"][st] = {"auroc": au, "auprc": ap,
                           "mis-NA5": {"auroc": [au["NB5L_mis"] - au["NA5"], ci(bau["NB5L_mis"] - bau["NA5"])],
                                       "auprc": [ap["NB5L_mis"] - ap["NA5"], ci(bap["NB5L_mis"] - bap["NA5"])]},
                           "NB5L-mis": {"auroc": [au["NB5L"] - au["NB5L_mis"], ci(bau["NB5L"] - bau["NB5L_mis"])],
                                        "auprc": [ap["NB5L"] - ap["NB5L_mis"], ci(bap["NB5L"] - bap["NB5L_mis"])]}}
        print(st, json.dumps(res["sets"][st]), flush=True)
    (OUT / "mismatch.json").write_text(json.dumps(res, indent=1) + "\n")


# ------------------------------------------------------------------ E7 laterality (amendment 2)

LAT_GROUPS = ("atelecta", "consolidat", "effusion", "pneumothora", "nodul", "opacit", "fractur")


def lat_rows(rows, st):
    import re
    wp = words_path(st)
    LEX = s2.Dictation.LEX
    gi = [s2.LEX_NAMES.index(n) for n in LAT_GROUPS]
    X, y, subj = [], [], []
    for rid in np.unique(rows["reading"]):
        ri = np.flatnonzero(rows["reading"] == rid)
        rt = rows["t"][ri]
        W = list(csv.DictReader(open(wp(rid))))
        wl = [re.sub(r"[^a-z]", "", w["word"].lower()) for w in W]
        raw = [w["word"].lower() for w in W]
        ts = np.array([float(w["timestamp_start_word"]) for w in W])
        for k, w in enumerate(raw):
            if not any(LEX[g].search(w) for g in gi):
                continue
            lo, hi = max(0, k - 4), min(len(W), k + 3)
            span = list(range(lo, hi))
            # clause: stop at sentence punctuation between k and the candidate
            ok = []
            for q in span:
                a, b = sorted((q, k))
                if any(raw[x].endswith((".", ";", ":")) for x in range(a, b)):
                    continue
                ok.append(q)
            words = [wl[q] for q in ok]
            if any(x in ("bilateral", "bibasilar", "both") for x in words):
                continue
            L = [q for q in ok if wl[q] in ("left", "right")]
            if len({wl[q] for q in L}) != 1:
                continue
            start = min(ts[k], min(ts[q] for q in L))
            cand = np.flatnonzero((rt >= start - 2.0) & (rt < start))
            if not len(cand):
                continue
            i = ri[cand[np.argmax(rt[cand])]]
            t = rows["t"][i]
            before = [wl[q] for q in range(len(W)) if ts[q] <= t and wl[q] in ("left", "right")]
            last = before[-1] if before else ""
            uv, gv = rows["uv"][i].astype(float), rows["gvalid"][i].astype(bool)
            f = [last == "left", last == "right", np.log1p(before.count("left")), np.log1p(before.count("right"))]
            g = []
            for n in (10, 40):
                m = gv[-n:]
                g += [uv[-n:, 0][m].mean() if m.any() else 0.5, uv[-n:, 1][m].mean() if m.any() else 0.5, m.mean()]
            X.append(f + g)
            y.append(wl[L[0]] == "right")
            subj.append(str(rows["subject"][i]))
    return np.array(X, float), np.array(y, bool), np.array(subj)


def laterality_stage():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    tr = [lat_rows(s2.load_rows(p), "dev" if p == "dev" else "fit") for p in ("fit", "dev")]
    Xtr, ytr = np.concatenate([a[0] for a in tr]), np.concatenate([a[1] for a in tr])
    cols = {"text": slice(0, 4), "text+gaze": slice(0, 10)}
    fit = {k: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr[:, c], ytr) for k, c in cols.items()}
    res = {"config": CFG, "train_mentions": int(len(ytr)), "train_right": float(ytr.mean()), "sets": {}}
    for st in ("reflacx_test", "egd_cxr"):
        rows = dict(np.load(te.T / f"rows_{st}.npz"))
        X, y, subj = lat_rows(rows, st)
        P = {k: fit[k].predict_proba(X[:, c])[:, 1] for k, c in cols.items()}
        su, inv = np.unique(subj, return_inverse=True)
        rng = np.random.default_rng(SEED)
        auc = lambda yy, pp: float(s2.auroc(yy, pp))
        bt = []
        for _ in range(B):
            idx = np.concatenate([np.flatnonzero(inv == s) for s in rng.integers(0, len(su), len(su))])
            if y[idx].all() or (~y[idx]).all():
                continue
            bt.append(auc(y[idx], P["text+gaze"][idx]) - auc(y[idx], P["text"][idx]))
        res["sets"][st] = {"mentions": int(len(y)), "patients": int(len(su)), "right": float(y.mean()),
                           "auroc": {k: auc(y, p) for k, p in P.items()},
                           "diff": {"diff": auc(y, P["text+gaze"]) - auc(y, P["text"]), "ci95": [float(x) for x in np.percentile(bt, [2.5, 97.5])]}}
        print(st, json.dumps(res["sets"][st]), flush=True)
    (OUT / "laterality.json").write_text(json.dumps(res, indent=1) + "\n")


def lat_rows_img(rows, st):
    """E7b: lat_rows plus finding group and the row's image index"""
    import re
    wp = words_path(st)
    LEX = s2.Dictation.LEX
    gi = [s2.LEX_NAMES.index(n) for n in LAT_GROUPS]
    out = []
    for rid in np.unique(rows["reading"]):
        ri = np.flatnonzero(rows["reading"] == rid)
        rt = rows["t"][ri]
        W = list(csv.DictReader(open(wp(rid))))
        wl = [re.sub(r"[^a-z]", "", w["word"].lower()) for w in W]
        raw = [w["word"].lower() for w in W]
        ts = np.array([float(w["timestamp_start_word"]) for w in W])
        for k, w in enumerate(raw):
            hit = [n for n, g in enumerate(gi) if LEX[g].search(w)]
            if not hit:
                continue
            lo, hi = max(0, k - 4), min(len(W), k + 3)
            ok = [q for q in range(lo, hi)
                  if not any(raw[x].endswith((".", ";", ":")) for x in range(*sorted((q, k))))]
            if any(wl[q] in ("bilateral", "bibasilar", "both") for q in ok):
                continue
            L = [q for q in ok if wl[q] in ("left", "right")]
            if len({wl[q] for q in L}) != 1:
                continue
            start = min(ts[k], min(ts[q] for q in L))
            cand = np.flatnonzero((rt >= start - 2.0) & (rt < start))
            if not len(cand):
                continue
            i = ri[cand[np.argmax(rt[cand])]]
            t = rows["t"][i]
            before = [wl[q] for q in range(len(W)) if ts[q] <= t and wl[q] in ("left", "right")]
            last = before[-1] if before else ""
            uv, gv = rows["uv"][i].astype(float), rows["gvalid"][i].astype(bool)
            f = [last == "left", last == "right", np.log1p(before.count("left")), np.log1p(before.count("right"))]
            g = []
            for n in (10, 40):
                m = gv[-n:]
                g += [uv[-n:, 0][m].mean() if m.any() else 0.5, uv[-n:, 1][m].mean() if m.any() else 0.5, m.mean()]
            onehot = [float(hit[0] == n) for n in range(len(gi))]
            out.append((f, g, onehot, int(rows["img"][i]), wl[L[0]] == "right", str(rows["subject"][i])))
    return out


def img_lr(feats, idx):
    f = np.asarray(feats[idx], np.float32)  # [n, 768, 37, 37]
    return f[..., :18].mean((-1, -2)) - f[..., 19:].mean((-1, -2))


def laterality_img_stage():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ftr = np.load(s2.OUT / "s3/feats_rad.npy", mmap_mode="r")
    tr = [x for p in ("fit", "dev") for x in lat_rows_img(s2.load_rows(p), p)]
    def mats(rows, feats, pca=None):
        T = np.array([r[0] + r[2] for r in rows], float); Gz = np.array([r[1] for r in rows], float)
        I = img_lr(feats, np.array([r[3] for r in rows]))
        y = np.array([r[4] for r in rows], bool); subj = np.array([r[5] for r in rows])
        return T, Gz, I, y, subj
    T, Gz, I, y, _ = mats(tr, ftr)
    pca = PCA(32, random_state=0).fit(I)
    X = {"words": T, "words+image": np.hstack([T, pca.transform(I)]), "words+image+gaze": np.hstack([T, pca.transform(I), Gz])}
    fit = {k: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(v, y) for k, v in X.items()}
    res = {"config": CFG, "stage": "E7b", "train_mentions": int(len(y)), "sets": {}}
    for st in ("reflacx_test", "egd_cxr"):
        rows = dict(np.load(te.T / f"rows_{st}.npz"))
        feats = np.load(te.T / f"feats_rad_{st}.npy", mmap_mode="r")
        T, Gz, I, y, subj = mats(lat_rows_img(rows, st), feats)
        Xs = {"words": T, "words+image": np.hstack([T, pca.transform(I)]), "words+image+gaze": np.hstack([T, pca.transform(I), Gz])}
        P = {k: fit[k].predict_proba(v)[:, 1] for k, v in Xs.items()}
        su, inv = np.unique(subj, return_inverse=True)
        rng = np.random.default_rng(SEED)
        auc = lambda yy, pp: float(s2.auroc(yy, pp))
        bt = []
        for _ in range(B):
            idx = np.concatenate([np.flatnonzero(inv == s) for s in rng.integers(0, len(su), len(su))])
            if y[idx].all() or (~y[idx]).all():
                continue
            bt.append(auc(y[idx], P["words+image+gaze"][idx]) - auc(y[idx], P["words+image"][idx]))
        res["sets"][st] = {"mentions": int(len(y)), "auroc": {k: auc(y, p) for k, p in P.items()},
                           "gaze_over_words_image": {"diff": auc(y, P["words+image+gaze"]) - auc(y, P["words+image"]),
                                                     "ci95": [float(x) for x in np.percentile(bt, [2.5, 97.5])]}}
        print(st, json.dumps(res["sets"][st]), flush=True)
    (OUT / "laterality_img.json").write_text(json.dumps(res, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("replay", "pathology", "rank", "mismatch", "laterality", "laterality_img"))
    a = ap.parse_args()
    {"replay": replay_stage, "pathology": pathology_stage, "rank": rank_stage, "mismatch": mismatch_stage, "laterality": laterality_stage, "laterality_img": laterality_img_stage}[a.stage]()


if __name__ == "__main__":
    main()
