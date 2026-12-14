#!/usr/bin/env python3
"""S10 of configs/cxr_gaze/s10_fusion_v1.json: per-group late fusion baselines (RadGazeIntent + No-Gaze twin,
RadGazeIntent + text prior) with C chosen by patient-grouped CV on fit[inner].  CPU only.

  python scripts/cxr_gaze_s10.py dev      design check on dev only
  python scripts/cxr_gaze_s10.py all      dev + REFLACX test + EGD-CXR -> artifacts/cxr_gaze/s10/fusion_report.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CS = (0.01, 0.1, 1.0, 10.0)


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def logit(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def fit_group(X, y, groups):
    best = None
    for c in CS:
        losses = []
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            if y[tr].sum() == 0:
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)).fit(X[tr], y[tr])
            losses.append(log_loss(y[te], m.predict_proba(X[te])[:, 1], labels=[0, 1]))
        score = float(np.mean(losses))
        if best is None or score < best[0]:
            best = (score, c)
    return make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=2000)).fit(X, y), best[1]


def main():
    which = sys.argv[1]
    s2 = load("s2", "cxr_gaze_s2.py")
    s5 = load("s5", "cxr_gaze_s5.py")
    s8 = load("s8", "cxr_gaze_s8.py")
    rgio = load("rgio", "cxr_gaze_rgi_official.py")
    G = s2.groups()
    fit = s2.load_rows("fit")
    iv = np.flatnonzero(fit["inner"])
    p_rgi_iv = np.load(s2.OUT / "s9/pred_fit_inner_rgi_official.npy")
    p_na5_iv = np.load(s2.OUT / "s9/pred_fit_inner_NA5.npy")
    prior_iv = np.load(s2.OUT / "s5/text_fit.npz")["prior"][iv]
    dstate_iv = fit["dstate"][iv]
    Y_iv = fit["y"][iv][:, G]
    subj_iv = fit["subject"][iv]

    def feats_na(p_rgi, p_na5, j):
        return np.column_stack([logit(p_rgi[:, j]), logit(p_na5[:, j])])

    def feats_tp(p_rgi, prior, dstate, j):
        return np.column_stack([logit(p_rgi[:, j]), prior[:, j], dstate])

    clf_na, clf_tp, chosen = [], [], {"RGI+NA5": [], "RGI+text_prior": []}
    for j in range(len(G)):
        m, c = fit_group(feats_na(p_rgi_iv, p_na5_iv, j), Y_iv[:, j], subj_iv)
        clf_na.append(m); chosen["RGI+NA5"].append(c)
        m, c = fit_group(feats_tp(p_rgi_iv, prior_iv, dstate_iv, j), Y_iv[:, j], subj_iv)
        clf_tp.append(m); chosen["RGI+text_prior"].append(c)
    print("chosen C", chosen, flush=True)

    data, G2 = s5.sets()
    assert list(G2) == list(G)
    sets = ("dev",) if which == "dev" else ("dev", "reflacx_test", "egd_cxr")
    res = {"config": "configs/cxr_gaze/s10_fusion_v1.json", "chosen_C": chosen, "sets": {}}
    s9 = json.loads((s2.OUT / "s9/rgi_text_report.json").read_text())
    for st in sets:
        rows, preds = data[st]
        Y = rows["y"][:, G]
        p_rgi = np.load(rgio.OUT / f"pred_{st}.npy")
        prior = np.load(s2.OUT / "s5" / f"text_{st}.npz")["prior"]
        P = {
            "RGI+NA5": np.column_stack([clf_na[j].predict_proba(feats_na(p_rgi, preds["NA5"], j))[:, 1]
                                        for j in range(len(G))]),
            "RGI+text_prior": np.column_stack([clf_tp[j].predict_proba(feats_tp(p_rgi, prior, rows["dstate"], j))[:, 1]
                                               for j in range(len(G))]),
            "NA5": preds["NA5"], "NB5L": preds["NB5L"],
        }
        subj_inv, boot_counts = s8.make_boot_counts(rows["subject"])
        pt_auc, pt_ap, bt_auc, bt_ap = s8.boot_macro_metrics(Y, P, subj_inv, boot_counts)
        cmp = {}
        for a, b in (("NB5L", "RGI+NA5"), ("NB5L", "RGI+text_prior"), ("RGI+NA5", "NA5")):
            cmp[f"{a}-{b}"] = {
                "auroc_diff": pt_auc[a] - pt_auc[b],
                "auroc_ci95": [float(x) for x in np.percentile(bt_auc[a] - bt_auc[b], [2.5, 97.5])],
                "auprc_diff": pt_ap[a] - pt_ap[b],
                "auprc_ci95": [float(x) for x in np.percentile(bt_ap[a] - bt_ap[b], [2.5, 97.5])],
            }
        res["sets"][st] = {"macro_auroc": pt_auc, "macro_auprc": pt_ap, "compare": cmp,
                           "s9_macro_auroc": s9["sets"][st]["macro_auroc"], "s9_macro_auprc": s9["sets"][st]["macro_auprc"]}
        print(st, "AUROC", {k: round(v, 4) for k, v in pt_auc.items()}, "AUPRC", {k: round(v, 4) for k, v in pt_ap.items()})
        print("   s9 AUROC", {k: round(v, 4) for k, v in s9["sets"][st]["macro_auroc"].items()})
        for k, v in cmp.items():
            print(f"   {k}: AUROC {v['auroc_diff']:+.4f} {np.round(v['auroc_ci95'], 4)} | "
                  f"AUPRC {v['auprc_diff']:+.4f} {np.round(v['auprc_ci95'], 4)}", flush=True)
    out = s2.OUT / "s10"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"fusion_report_{which}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
