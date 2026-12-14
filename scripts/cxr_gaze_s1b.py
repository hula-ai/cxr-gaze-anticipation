#!/usr/bin/env python3
"""S1b of configs/cxr_gaze/s1_v1.json: does the gaze of the last 2 s predict which finding the radiologist names in the
next 2 s, beyond the image and the dictation so far? Fit -> dev, MIMIC test not read.

  python scripts/cxr_gaze_s1b.py  -> artifacts/cxr_gaze/s1b/result.json
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/cxr_gaze"
spec = importlib.util.spec_from_file_location("field", ROOT / "scripts/cxr_gaze_field.py")
fieldmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fieldmod)
Dictation, GRID, RATE = fieldmod.Dictation, fieldmod.GRID, fieldmod.RATE
NG = len(Dictation.LEX)
LEX_NAMES = [k for k in json.loads(fieldmod.S0.read_text())["lexicon"] if k != "note"]


def rows_of(r):
    dc = Dictation(r["id"], r.get("words_csv"))  # test sets (configs/cxr_gaze/test_v1.json) carry their own paths
    if not len(dc.s):
        return None
    z = np.load(r.get("gaze30") or OUT / "prep/gaze30" / f"{r['id']}.npz")
    feat = np.load(r.get("feat_dino") or OUT / "features" / f"{r['dicom']}.npy").astype(np.float32).reshape(384, -1)
    lexhit = dc.tags[:, len(Dictation.SP):]  # [words, groups]
    ts = np.arange(dc.s.min(), dc.e.max() + 1e-9, 0.5)
    d = dc(ts)
    so_far = np.stack([(lexhit[dc.s <= t].sum(0) > 0) for t in ts]).astype(np.float32)
    y = np.stack([(lexhit[(dc.s > t) & (dc.s <= t + 2)].sum(0) > 0) for t in ts]).astype(np.int8)
    image = np.repeat(feat.mean(1)[None], len(ts), 0)
    A = np.concatenate([image, d, so_far], 1)
    gz, dwell = np.zeros((len(ts), 384), np.float32), np.zeros((len(ts), 36), np.float32)
    has = np.zeros((len(ts), 1), np.float32)
    for i, t in enumerate(ts):
        k = np.arange(max(0, int(np.ceil((t - 2) * RATE))), min(len(z["valid"]), int(np.floor(t * RATE)) + 1))
        k = k[z["valid"][k]]
        if not len(k):
            continue
        has[i] = 1
        u = np.clip(z["xy"][k, 0] / float(z["aspect"]), 0, 1 - 1e-6)
        v = np.clip(z["xy"][k, 1], 0, 1 - 1e-6)
        w = np.bincount((v * GRID).astype(int) * GRID + (u * GRID).astype(int), minlength=GRID * GRID) / len(k)
        gz[i] = feat @ w
        dwell[i] = np.bincount((v * 6).astype(int) * 6 + (u * 6).astype(int), minlength=36) / len(k)
    B = np.concatenate([A, gz, dwell, has], 1)
    return A, B, y


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = json.loads((OUT / "prep/readings.json").read_text())
    data = {}
    for part in ("fit", "dev"):
        A, B, Y, S = [], [], [], []
        for r in rows:
            if r["partition"] != part:
                continue
            out = rows_of(r)
            if out is None:
                continue
            A.append(out[0])
            B.append(out[1])
            Y.append(out[2])
            S += [r["subject"]] * len(out[2])
        data[part] = (np.concatenate(A), np.concatenate(B), np.concatenate(Y), np.asarray(S))
    Af, Bf, Yf, _ = data["fit"]
    Ad, Bd, Yd, Sd = data["dev"]
    groups = [g for g in range(NG) if Yf[:, g].sum() >= 200 and 0 < Yd[:, g].sum() < len(Yd)]
    pred = {"A": {}, "B": {}}
    for g in groups:
        for name, Xf, Xd in (("A", Af, Ad), ("B", Bf, Bd)):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
            m.fit(Xf, Yf[:, g])
            pred[name][g] = m.predict_proba(Xd)[:, 1]
    per = {LEX_NAMES[g]: {"positives_fit": int(Yf[:, g].sum()), "positives_dev": int(Yd[:, g].sum()),
                          "auc_A": float(roc_auc_score(Yd[:, g], pred["A"][g])),
                          "auc_B": float(roc_auc_score(Yd[:, g], pred["B"][g]))} for g in groups}
    for v in per.values():
        v["delta"] = v["auc_B"] - v["auc_A"]
    delta = float(np.mean([v["delta"] for v in per.values()]))
    rng = np.random.default_rng(20261123)
    subjects = np.unique(Sd)
    idx = {s: np.flatnonzero(Sd == s) for s in subjects}
    boot = []
    for _ in range(2000):
        rows_b = np.concatenate([idx[s] for s in rng.choice(subjects, len(subjects))])
        ds = []
        for g in groups:
            yb = Yd[rows_b, g]
            if 0 < yb.sum() < len(yb):
                ds.append(roc_auc_score(yb, pred["B"][g][rows_b]) - roc_auc_score(yb, pred["A"][g][rows_b]))
        boot.append(np.mean(ds))
    res = {"config": "configs/cxr_gaze/s1_v1.json S1b", "rows_fit": int(len(Yf)), "rows_dev": int(len(Yd)),
           "groups": len(groups), "macro_auc_A": float(np.mean([v["auc_A"] for v in per.values()])),
           "macro_auc_B": float(np.mean([v["auc_B"] for v in per.values()])), "delta": delta,
           "delta_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           "groups_positive": int(sum(v["delta"] > 0 for v in per.values())), "per_group": per}
    res["G4"] = bool(delta > 0 and res["delta_ci95"][0] > 0 and res["groups_positive"] >= 2 * len(groups) / 3)
    (OUT / "s1b").mkdir(parents=True, exist_ok=True)
    (OUT / "s1b/result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_group"}, indent=1))
    for k, v in per.items():
        print(k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()})


if __name__ == "__main__":
    main()
