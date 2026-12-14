#!/usr/bin/env python3
"""S7 of configs/cxr_gaze/s7_mismatch_v1.json: mismatched-gaze control on development rows.
Training: scripts/cxr_gaze_s2.py train --variant NB5L --seed S --mismatch  -> artifacts/cxr_gaze/s5/NB5L_mis/s<S>/dev.npy

  python scripts/cxr_gaze_s7.py   -> artifacts/cxr_gaze/s7/report.json
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = importlib.util.spec_from_file_location("s2", ROOT / "scripts/cxr_gaze_s2.py")
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)
    root = s2.OUT / "s5"
    G = s2.groups()
    d = s2.load_rows("dev")
    Y = d["y"][:, G]
    P = {v: np.mean([np.load(root / v / f"s{k}/dev.npy") for k in (0, 1, 2)], 0) for v in ("NA5", "NB5L", "NB5L_mis")}
    macro = lambda p, r=slice(None): float(np.nanmean([s2.auroc(Y[r, j], p[r, j]) for j in range(len(G))]))
    subj = d["subject"]
    us = np.unique(subj)
    idx = {s: np.flatnonzero(subj == s) for s in us}
    rng = np.random.default_rng(20261123)
    draws = [np.concatenate([idx[s] for s in us[rng.integers(0, len(us), len(us))]]) for _ in range(2000)]

    def cmp(a, b):
        diff = macro(P[a]) - macro(P[b])
        ci = [float(x) for x in np.percentile([macro(P[a], r) - macro(P[b], r) for r in draws], [2.5, 97.5])]
        per = [s2.auroc(Y[:, j], P[a][:, j]) - s2.auroc(Y[:, j], P[b][:, j]) for j in range(len(G))]
        return {"diff": diff, "ci95": ci, "groups_positive": int(np.sum(np.array(per) > 0))}
    res = {"config": "configs/cxr_gaze/s7_mismatch_v1.json", "dev_macro_auc": {v: macro(p) for v, p in P.items()},
           "NB5L_mis-NA5": cmp("NB5L_mis", "NA5"), "NB5L-NB5L_mis": cmp("NB5L", "NB5L_mis"), "NB5L-NA5": cmp("NB5L", "NA5")}
    m, r = res["NB5L_mis-NA5"], res["NB5L-NB5L_mis"]
    res["report_in_paper"] = bool((m["diff"] < 0.005 or m["ci95"][0] <= 0) and r["ci95"][0] > 0)
    out = s2.OUT / "s7"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
