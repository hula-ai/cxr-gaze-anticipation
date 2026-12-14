#!/usr/bin/env python3
"""Conditional predictive V-information carried by gaze beyond image + dictation (configs/cxr_gaze/s21_vinfo_v1.json).

I_hat = H_B - H_BG, where H_B and H_BG are held-out cross-entropies (nats, summed over the 16 groups, mean over rows) of
the No-Gaze (NA5) and Full (NB5L) models of the paper. Patient bootstrap as in s16. No training.
Output: artifacts/cxr_gaze/s21/vinfo.json
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts/cxr_gaze"
OUT = A / "s21"
SEED, NBOOT, EPS = 20261123, 2000, 1e-7


def s2mod():
    spec = importlib.util.spec_from_file_location("s2", ROOT / "scripts/cxr_gaze_s2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bce(y, p):
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))  # [N, G] nats


def boot(subj, cols):
    """patient bootstrap of row means for each column of cols [N, K]; returns [NBOOT, K]"""
    su, inv = np.unique(subj, return_inverse=True)
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(d, minlength=len(su)) for d in rng.integers(0, len(su), (NBOOT, len(su)))]).astype(float)
    S = np.stack([np.bincount(inv, weights=cols[:, k], minlength=len(su)) for k in range(cols.shape[1])], 1)
    c = np.bincount(inv, minlength=len(su)).astype(float)
    return (W @ S) / (W @ c)[:, None], len(su)


def ci(b):
    lo, hi = np.percentile(b, [2.5, 97.5])
    return [round(float(lo), 5), round(float(hi), 5)]


def analyse(Y, pa, pb, subj, names):
    La, Lb = bce(Y, pa), bce(Y, pb)
    ha, hb = La.sum(1), Lb.sum(1)
    d = La - Lb  # per row, per group
    cols = np.column_stack([ha, hb, ha - hb, d])
    B, npat = boot(subj, cols)
    Ha, Hb, I = ha.mean(), hb.mean(), (ha - hb).mean()
    rel = B[:, 2] / B[:, 0]
    pos = Y.sum(0) > 0
    res = {"rows": int(len(Y)), "patients": int(npat),
           "H_B_nats": round(float(Ha), 5), "H_B_ci95": ci(B[:, 0]),
           "H_BG_nats": round(float(Hb), 5), "H_BG_ci95": ci(B[:, 1]),
           "I_hat_nats": round(float(I), 5), "I_hat_ci95": ci(B[:, 2]),
           "I_hat_bits": round(float(I / np.log(2)), 5), "I_hat_bits_ci95": ci(B[:, 2] / np.log(2)),
           "relative_reduction": round(float(I / Ha), 5), "relative_reduction_ci95": ci(rel),
           "per_group": {}}
    for j, n in enumerate(names):
        bj = B[:, 3 + j]
        res["per_group"][n] = {"I_c_nats": round(float(d[:, j].mean()), 6), "ci95": ci(bj),
                               "H_B_c": round(float(La[:, j].mean()), 6), "positives": int(Y[:, j].sum())}
    res["groups_I_c_ci_above_0"] = [n for n, v in res["per_group"].items() if v["ci95"][0] > 0]
    res["groups_I_c_ci_below_0"] = [n for n, v in res["per_group"].items() if v["ci95"][1] < 0]
    # where the information sits: rows whose 2-s window contains a mention vs rows without one
    anypos = Y.sum(1) > 0
    res["share_of_I_from_rows_with_a_mention"] = round(float((ha - hb)[anypos].sum() / (ha - hb).sum()), 4)
    res["rows_with_a_mention"] = round(float(anypos.mean()), 4)
    res["I_hat_rows_with_mention_nats"] = round(float((ha - hb)[anypos].mean()), 5)
    res["I_hat_rows_without_mention_nats"] = round(float((ha - hb)[~anypos].mean()), 5)
    return res


def main():
    s2 = s2mod()
    G = s2.groups()
    names = [s2.LEX_NAMES[g] for g in G]
    res = {"config": "configs/cxr_gaze/s21_vinfo_v1.json",
           "source": "scripts/cxr_gaze_s21.py", "groups": names, "conditions": {}}
    conds = [("clean", st, A / f"s5/pred_{st}_NA5.npy", A / f"s6/pred_{st}_NB5L.npy") for st in ("reflacx_test", "egd_cxr")]
    conds += [("word_end_retrained", st, A / f"s12/pred_avail0_{st}_NA5.npy", A / f"s12/pred_avail0_{st}_NB5L.npy")
              for st in ("reflacx_test", "egd_cxr")]
    c = "pred_egd_original_asr_vad_timing_retrained_word_end__"
    conds += [("real_asr", "egd_cxr", A / f"s16/{c}NA5.npy", A / f"s16/{c}NB5L.npy")]
    for cond, st, fa, fb in conds:
        r = np.load(A / f"test/rows_{st}.npz")
        Y, subj = r["y"][:, G].astype(np.float64), r["subject"]
        pa, pb = np.load(fa), np.load(fb)
        assert pa.shape == pb.shape == Y.shape, (cond, st, pa.shape, Y.shape)
        out = analyse(Y, pa, pb, subj, names)
        out["files"] = [str(fa.relative_to(ROOT)), str(fb.relative_to(ROOT))]
        res["conditions"].setdefault(cond, {})[st] = out
        print(cond, st, {k: v for k, v in out.items() if k not in ("per_group", "files")}, flush=True)
    cl = res["conditions"]["clean"]
    res["decision_primary_met"] = all(cl[st]["I_hat_ci95"][0] > 0 for st in ("reflacx_test", "egd_cxr"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vinfo.json").write_text(json.dumps(res, indent=1) + "\n")
    print("primary decision met:", res["decision_primary_met"])




def controls():
    """amendment 2026-12-04T17:06Z: control usable information"""
    s2 = s2mod()
    G = s2.groups()
    res = {"amendment": "2026-12-04T17:06Z", "sets": {}}
    for st in ("reflacx_test", "egd_cxr"):
        r = np.load(A / f"test/rows_{st}.npz")
        Y, subj = r["y"][:, G].astype(np.float64), r["subject"]
        ha = bce(Y, np.load(A / f"s5/pred_{st}_NA5.npy")).sum(1)
        hb = bce(Y, np.load(A / f"s6/pred_{st}_NB5L.npy")).sum(1)
        out = {}
        for name, f in (("other_reading_retrained", A / f"s18/pred_mis_{st}.npy"),
                        ("position_only_retrained", A / f"s12/pred_where_{st}.npy")):
            hc = bce(Y, np.load(f)).sum(1)
            B, _ = boot(subj, np.column_stack([ha - hc, hc - hb]))
            out[name] = {"I_hat_nats": round(float((ha - hc).mean()), 5), "I_hat_ci95": ci(B[:, 0]),
                         "I_own_minus_control": round(float((hc - hb).mean()), 5), "diff_ci95": ci(B[:, 1]),
                         "file": str(f.relative_to(ROOT))}
        res["sets"][st] = out
        print(st, out, flush=True)
    res["rule_a_met"] = all(res["sets"][st]["other_reading_retrained"]["diff_ci95"][0] > 0 for st in res["sets"])
    (OUT / "vinfo_controls.json").write_text(json.dumps(res, indent=1) + "\n")
    print("rule (a) met:", res["rule_a_met"])


if __name__ == "__main__":
    import sys
    controls() if sys.argv[1:] == ["controls"] else main()
