#!/usr/bin/env python3
"""Chest X-ray gaze and dictation, pilot S0 (configs/cxr_gaze/s0_speech_v1.json), REFLACX MIMIC-train readings only.

  A  eye-voice lag: does gaze reach a finding's ellipse before the finding is named?
  B  does the dictation so far improve the forecast of the fixated 6x6 cell 1 s later (multinomial logistic regression,
     GroupKFold by subject)?

  python scripts/cxr_gaze_s0.py  -> artifacts/cxr_gaze/s0/result.json
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import csv
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = (DATA_ROOT / "reflacx_gaze/1.0.0/main_data")
CONFIG = ROOT / "configs/lexicon.json"
OUT = ROOT / "artifacts/cxr_gaze/s0"
TAUS = np.round(np.arange(-5, 5.0001, 0.1), 1)
SPATIAL = ["left", "right", "upper", r"lower|base|basal|basilar", r"apex|apical", r"heart|cardiac", "mediastin", "hil",
           r"costophrenic|angle", "lung"]
GRID = 6


def readings():
    out = []
    for ph in (1, 2, 3):
        for r in csv.DictReader(open(DATA / f"metadata_phase_{ph}.csv")):
            if r["eye_tracking_data_discarded"] == "False" and r["split"] == "train":
                out.append({"id": r["id"], "phase": ph, "subject": r["subject_id"],
                            "W": int(r["image_size_x"]), "H": int(r["image_size_y"])})
    return out


def load(rd):
    d = DATA / rd["id"]
    F = list(csv.DictReader(open(d / "fixations.csv")))
    fix = {k: np.array([float(f[c]) for f in F]) for k, c in (("s", "timestamp_start_fixation"),
                                                               ("e", "timestamp_end_fixation"), ("x", "x_position"),
                                                               ("y", "y_position"), ("x0", "xmin_shown_from_image"),
                                                               ("y0", "ymin_shown_from_image"),
                                                               ("x1", "xmax_shown_from_image"),
                                                               ("y1", "ymax_shown_from_image"))}
    order = np.argsort(fix["s"])
    fix = {k: v[order] for k, v in fix.items()}
    W = list(csv.DictReader(open(d / "timestamps_transcription.csv")))
    words = [(w["word"].lower(), float(w["timestamp_start_word"]), float(w["timestamp_end_word"])) for w in W]
    E = list(csv.DictReader(open(d / "anomaly_location_ellipses.csv")))
    ell = []
    for e in E:
        labels = {k for k, v in e.items() if v == "True"}
        ell.append({"box": [float(e[c]) for c in ("xmin", "ymin", "xmax", "ymax")], "labels": labels})
    return fix, words, ell


def fixation_at(fix, t):
    """index of the fixation covering time t (array), -1 if none."""
    i = np.searchsorted(fix["s"], t, side="right") - 1
    ok = (i >= 0) & (t < fix["e"][np.clip(i, 0, None)])
    return np.where(ok, i, -1)


def inside(box, x, y):
    x0, y0, x1, y1 = box
    a, b = max((x1 - x0) / 2, 1), max((y1 - y0) / 2, 1)
    return ((x - (x0 + x1) / 2) / a) ** 2 + ((y - (y0 + y1) / 2) / b) ** 2 <= 1


def lexicon():
    cfg = json.loads(CONFIG.read_text())["lexicon"]
    return [(re.compile(k), set(v)) for k, v in cfg.items() if k != "note"]


# ------------------------------------------------------------------ A

def analysis_A(data, rng):
    lex = lexicon()
    per_reading = []  # (phase, [D arrays per event])
    n_events = 0
    for rd, (fix, words, ell) in data:
        if not words or not len(fix["s"]):
            continue
        starts = np.array([w[1] for w in words])
        events = []
        for e in ell:
            hit = next((w for w in words if any(p.search(w[0]) and (labs & e["labels"]) for p, labs in lex)), None)
            if hit is None:
                continue
            tw = hit[1]

            def in_at(times):
                i = fixation_at(fix, times)
                ok = i >= 0
                res = np.zeros(times.shape, bool)
                res[ok] = inside(e["box"], fix["x"][i[ok]], fix["y"][i[ok]])
                return res
            real = in_at(tw - TAUS).astype(float)
            null_t = rng.choice(starts, 200)[:, None] - TAUS[None, :]
            null = in_at(null_t).astype(float).mean(0)
            events.append((real, null))
        if events:
            per_reading.append((rd["phase"], events))
            n_events += len(events)

    def curve(groups):
        R = np.array([ev[0] for g in groups for ev in g[1]])
        N = np.array([ev[1] for g in groups for ev in g[1]])
        return R.mean(0), N.mean(0)
    P, Pn = curve(per_reading)
    D = P - Pn
    k = int(np.argmax(D))
    boot, tau_boot = [], []
    for _ in range(2000):
        pick = rng.integers(0, len(per_reading), len(per_reading))
        R, N = curve([per_reading[i] for i in pick])
        boot.append((R - N)[k])
        tau_boot.append(float(TAUS[int(np.argmax(R - N))]))  # peak location of the resampled excess curve
    res = {"events": n_events, "readings": len(per_reading), "tau_star_s": float(TAUS[k]), "D_tau_star": float(D[k]),
           "D_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           "tau_star_ci95": [float(np.percentile(tau_boot, 2.5)), float(np.percentile(tau_boot, 97.5))],
           "P_tau_star": float(P[k]), "Pnull_tau_star": float(Pn[k]),
           "curve": {"tau_s": TAUS.tolist(), "P": P.round(4).tolist(), "P_null": Pn.round(4).tolist()}}
    sub = {}
    for name, sel in (("phase3", lambda p: p == 3), ("phase12", lambda p: p in (1, 2))):
        g = [x for x in per_reading if sel(x[0])]
        if not g:
            continue
        R, N = curve(g)
        Dg = R - N
        sub[name] = {"events": sum(len(x[1]) for x in g), "D_at_pooled_tau": float(Dg[k]),
                     "own_tau_star_s": float(TAUS[int(np.argmax(Dg))]), "own_D": float(Dg.max())}
    res["subgroups"] = sub
    ok_sub = all(v["D_at_pooled_tau"] > 0 and 0.1 <= v["own_tau_star_s"] <= 3.0 for v in sub.values())
    res["G1"] = bool(0.1 <= TAUS[k] <= 3.0 and res["D_ci95"][0] > 0 and ok_sub)
    return res


# ------------------------------------------------------------------ B

def rows_B(data, horizon):
    lex = lexicon()
    spat = [re.compile(s) for s in SPATIAL]
    X_base, X_sp, y, groups = [], [], [], []
    for rd, (fix, words, ell) in data:
        if not words or len(fix["s"]) < 3:
            continue
        Wd, Hd = rd["W"], rd["H"]
        ws = np.array([w[1] for w in words])
        we = np.array([w[2] for w in words])
        for t in np.arange(ws.min(), we.max() + 1e-9, 0.5):
            i = int(fixation_at(fix, np.array([t]))[0])
            if i < 0:
                continue
            j = int(fixation_at(fix, np.array([t + horizon]))[0])
            if j < 0:
                nxt = np.searchsorted(fix["s"], t + horizon, side="right")
                if nxt < len(fix["s"]) and fix["s"][nxt] <= t + horizon + 0.25:
                    j = nxt
                else:
                    continue
            cell = int(min(GRID - 1, max(0, fix["y"][j] / Hd * GRID))) * GRID + \
                int(min(GRID - 1, max(0, fix["x"][j] / Wd * GRID)))

            def pos(tt):
                k = np.searchsorted(fix["s"], tt, side="right") - 1
                k = max(int(k), 0)
                return fix["x"][k] / Wd, fix["y"][k] / Hd
            onehot = np.zeros(GRID * GRID)
            onehot[int(min(GRID - 1, max(0, fix["y"][i] / Hd * GRID))) * GRID +
                   int(min(GRID - 1, max(0, fix["x"][i] / Wd * GRID)))] = 1
            shown = (fix["x1"][i] - fix["x0"][i]) * (fix["y1"][i] - fix["y0"][i]) / (Wd * Hd)
            base = np.concatenate([onehot, [*pos(t), *pos(t - 0.5), *pos(t - 1.0), t, shown,
                                            (fix["x0"][i] + fix["x1"][i]) / 2 / Wd,
                                            (fix["y0"][i] + fix["y1"][i]) / 2 / Hd]])
            speaking = float(np.any((ws <= t) & (t < we)))
            ended = we[we <= t]
            since = min(5.0, t - ended.max()) if len(ended) else 5.0
            so_far = float((ws <= t).sum())
            recent = [w[0] for w in words if t - 3 < w[1] <= t]
            sp_counts = [sum(bool(p.search(w)) for w in recent) for p in spat]
            lex_counts = [sum(bool(p.search(w)) for w in recent) for p, _ in lex]
            X_base.append(base)
            X_sp.append(np.concatenate([base, [speaking, since, so_far], sp_counts, lex_counts]))
            y.append(cell)
            groups.append(rd["subject"])
    return np.array(X_base), np.array(X_sp), np.array(y), np.array(groups)


def analysis_B(data, horizon, rng):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xb, Xs, y, g = rows_B(data, horizon)
    losses = {"base": np.zeros(len(y)), "speech": np.zeros(len(y))}
    folds = []
    for f, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xb, y, g)):
        fold = {}
        for name, X in (("base", Xb), ("speech", Xs)):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            m.fit(X[tr], y[tr])
            proba = np.full((len(te), GRID * GRID), 1e-6)
            proba[:, m.classes_] = m.predict_proba(X[te])
            proba /= proba.sum(1, keepdims=True)
            losses[name][te] = -np.log(proba[np.arange(len(te)), y[te]])
            fold[name] = float(losses[name][te].mean())
        fold["delta"] = fold["base"] - fold["speech"]
        folds.append(fold)
    diff = losses["base"] - losses["speech"]
    subjects = np.unique(g)
    idx = {s: np.where(g == s)[0] for s in subjects}
    boot = []
    for _ in range(2000):
        pick = rng.choice(subjects, len(subjects))
        rows = np.concatenate([idx[s] for s in pick])
        boot.append(diff[rows].mean())
    res = {"horizon_s": horizon, "rows": int(len(y)), "subjects": int(len(subjects)),
           "logloss_base": float(losses["base"].mean()), "logloss_speech": float(losses["speech"].mean()),
           "delta": float(diff.mean()), "delta_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           "folds": folds, "uniform_logloss": float(np.log(GRID * GRID))}
    res["G2"] = bool(res["delta"] > 0 and res["delta_ci95"][0] > 0 and sum(f["delta"] > 0 for f in folds) >= 4)
    return res


def main():
    import sys
    rng = np.random.default_rng(20261123)
    rds = readings()
    data = [(rd, load(rd)) for rd in rds]
    A = analysis_A(data, rng)
    if "--peak-ci" in sys.argv:  # bootstrap CI of the peak location only (same draws as result.json); does not rewrite it
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "peak_ci.json").write_text(json.dumps({k: A[k] for k in ("events", "readings", "tau_star_s", "tau_star_ci95",
                                                                         "D_tau_star", "D_ci95")}, indent=1) + "\n")
        print(json.dumps({k: A[k] for k in ("tau_star_s", "tau_star_ci95", "D_ci95")}))
        return
    print(json.dumps({k: v for k, v in A.items() if k != "curve"}), flush=True)
    B = {f"{h}s": analysis_B(data, h, rng) for h in (1.0, 0.5, 2.0)}
    for k, v in B.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "folds"}), flush=True)
    G1, G2 = A["G1"], B["1.0s"]["G2"]
    decision = "GO" if G1 and G2 else ("STOP" if not (G1 or G2) else "PARTIAL")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps({"config": str(CONFIG.relative_to(ROOT)), "readings": len(rds),
                                                 "A": A, "B": B, "G1": G1, "G2": G2, "decision": decision},
                                                indent=1) + "\n")
    print(json.dumps({"G1": G1, "G2": G2, "decision": decision}))


if __name__ == "__main__":
    main()
