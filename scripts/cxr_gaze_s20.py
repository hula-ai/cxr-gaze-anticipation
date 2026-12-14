#!/usr/bin/env python3
"""s20 (configs/cxr_gaze/s20_round3_v1.json): bootstrap diagnostics (E9) and the 'stable' sensitivity of the
non-negated, non-normal-descriptor subset (E10). CPU only, saved predictions of the reported models.

  python -I scripts/cxr_gaze_s20.py
  -> artifacts/cxr_gaze/s20/{bootstrap,stable}.json
  ... scripts/cxr_gaze_s20.py nowindow   (GPU, after s2 train --gaze-tf nowindow seeds 0-2) -> s20/nowindow.json
"""
import csv
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = "configs/cxr_gaze/s20_round3_v1.json"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s12 = load("s12", "cxr_gaze_s12.py")
s11, s2, s8, te = s12.s11, s12.s2, s12.s8, s12.te
SETS, G = s12.SETS, s12.G
OUT = s2.OUT / "s20"
NAMES = [s2.LEX_NAMES[g] for g in G]


def save(name, res):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(res, indent=1) + "\n")


def gain(Y, P, subj, mask_pos=None, mask_keep=None):
    inv, counts = s8.make_boot_counts(subj)
    pa, pp, ba, bp = s8.boot_macro_metrics(Y, P, inv, counts, mask_pos=mask_pos, mask_keep=mask_keep)
    da, dp = ba["NB5L"] - ba["NA5"], bp["NB5L"] - bp["NA5"]
    return {"auroc": {m: pa[m] for m in P}, "auprc": {m: pp[m] for m in P},
            "auroc_diff": pa["NB5L"] - pa["NA5"], "auroc_ci95": [float(x) for x in np.nanpercentile(da, [2.5, 97.5])],
            "auprc_diff": pp["NB5L"] - pp["NA5"], "auprc_ci95": [float(x) for x in np.nanpercentile(dp, [2.5, 97.5])]}


def bootstrap_stage():
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        d = s11.test_rows(st)
        P = s11.saved_preds(st)
        Y = d["y"][:, G].astype(np.int8)
        inv, counts = s8.make_boot_counts(d["subject"])
        per = {}
        always = []
        for j, n in enumerate(NAMES):
            pos_p = np.bincount(inv, weights=Y[:, j], minlength=counts.shape[1]) > 0
            neg_p = np.bincount(inv, weights=1 - Y[:, j], minlength=counts.shape[1]) > 0
            undefined = ((counts[:, pos_p].sum(1) == 0) | (counts[:, neg_p].sum(1) == 0)).mean()
            per[n] = {"positive_patients": int(pos_p.sum()), "positive_rows": int(Y[:, j].sum()),
                      "share_undefined": float(undefined)}
            if undefined == 0:
                always.append(j)
        full = gain(Y, P, d["subject"])
        sub = gain(Y[:, always], {m: p[:, always] for m, p in P.items()}, d["subject"])
        res["sets"][st] = {"per_group": per, "groups_defined_in_every_resample": [NAMES[j] for j in always],
                           "all_groups": full, "always_defined_groups": sub,
                           "max_share_undefined": max(v["share_undefined"] for v in per.values())}
        print(st, "max undefined", res["sets"][st]["max_share_undefined"], "always", len(always),
              "gain all", round(full["auroc_diff"], 4), full["auroc_ci95"], "gain always", round(sub["auroc_diff"], 4),
              sub["auroc_ci95"], flush=True)
    save("bootstrap.json", res)


def classes(wl, norm_cues):
    """per word index matching any group: (j, class) with class in abnormal / normal_desc / negated"""
    saved = s12.NORM_CUES
    s12.NORM_CUES = norm_cues
    try:
        lex = [re.compile(n) for n in NAMES]
        out = []
        for i, w in enumerate(wl):
            for j, p in enumerate(lex):
                if p.search(w):
                    if s8.is_negated(wl, i):
                        c = "negated"
                    elif s12.near_normal(wl, i):
                        c = "normal_desc"
                    else:
                        c = "abnormal"
                    out.append((i, j, c))
        return out
    finally:
        s12.NORM_CUES = saved


def stable_stage():
    words_csv, _ = s12.test_paths()
    variants = {"paper_cues": set(s12.NORM_CUES),
                "stable_unchanged_abnormal": set(s12.NORM_CUES) - {"stable", "unchanged"}}
    res = {"config": CFG, "variants": {}}
    for vname, cues in variants.items():
        res["variants"][vname] = {}
        for st in SETS:
            d = s11.test_rows(st)
            P = s11.saved_preds(st)
            Y = d["y"][:, G].astype(bool)
            N = len(d["t"])
            has = {c: np.zeros((N, len(G)), bool) for c in ("abnormal", "normal_desc", "negated")}
            onsets = {c: 0 for c in has}
            for rid in np.unique(d["reading"]):
                ri = np.flatnonzero(d["reading"] == rid)
                W = list(csv.DictReader(open(words_csv(rid))))
                wl = [w["word"].lower() for w in W]
                s = np.array([float(w["timestamp_start_word"]) for w in W])
                t = d["t"][ri]
                for i, j, c in classes(wl, cues):
                    onsets[c] += 1
                    inwin = (s[i] > t) & (s[i] <= t + 2.0)
                    has[c][ri[inwin], j] = True
            out = {"onsets": onsets, "subsets": {}}
            for c in ("abnormal", "normal_desc", "negated"):
                keep = has[c] | ~Y
                g = gain(Y.astype(np.int8), P, d["subject"], mask_pos=has[c], mask_keep=keep)
                g["cells"] = int(has[c].sum())
                out["subsets"][c] = g
            res["variants"][vname][st] = out
            a = out["subsets"]["abnormal"]
            print(vname, st, onsets, "abnormal cells", a["cells"], "dAUROC", round(a["auroc_diff"], 4), a["auroc_ci95"],
                  "dAUPRC", round(a["auprc_diff"], 4), a["auprc_ci95"], flush=True)
    save("stable.json", res)


def nowindow_stage():
    """E11: NB5L retrained with the displayed window set to the full image, same transform at test"""
    root = OUT / "root_nowindow"
    root.mkdir(parents=True, exist_ok=True)
    link = root / "NB5L"
    if not link.exists():
        link.symlink_to(s2.OUT / "s5" / "NB5L_nowindow")
    import torch
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        d = s11.test_rows(st)
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        P = dict(s11.saved_preds(st))
        e = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
        s2.gaze_transform(e, "nowindow", 0)
        pn = s11.predict("NB5L", e, feats, root)
        np.save(OUT / f"pred_{st}_nowindow.npy", pn)
        Y = d["y"][:, G].astype(np.int8)
        g = gain(Y, {"NA5": P["NA5"][:, :len(G)] if P["NA5"].shape[1] != len(G) else P["NA5"], "NB5L": pn}, d["subject"])
        res["sets"][st] = g
        print(st, round(g["auroc_diff"], 4), g["auroc_ci95"], round(g["auprc_diff"], 4), g["auprc_ci95"], flush=True)
    save("nowindow.json", res)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "nowindow":
        nowindow_stage()
    else:
        bootstrap_stage()
        stable_stage()
