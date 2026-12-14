#!/usr/bin/env python3
"""S8 of configs/cxr_gaze/s8_eval_v1.json: Phase 1 diagnostic and clinical-utility evaluation on frozen NA5, NB5, NB5L.

  metrics   CPU-only evaluation on saved predictions -> artifacts/cxr_gaze/s8/metrics.json
  asr       GPU inference with simulated streaming ASR latency (0.5s, 1.0s) -> artifacts/cxr_gaze/s8/asr.json
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import re

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


NEG_CUES = {
    "no", "without", "negative", "absent", "free", "resolved", "clear",
    "none", "nor", "neither", "unlikely", "not", "ruled", "denies", "deny",
}
CLAUSE_STOPS = {".", ",", ";", ":", "but", "however", "except", "although", "with"}


def is_negated(words_lower, idx, window=5):
    """Return True if a negation cue appears within `window` words before `idx` without hitting a clause stop."""
    start = max(0, idx - window)
    for k in range(idx - 1, start - 1, -1):
        w = words_lower[k]
        # Strip trailing punctuation to check word, but stop if punctuation ended the previous clause
        if k < idx - 1 and any(w.endswith(p) for p in (".", ";", ":")):
            break
        clean = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", w)
        if clean in NEG_CUES:
            return True
        if clean in CLAUSE_STOPS or w in CLAUSE_STOPS:
            break
        if any(w.endswith(p) for p in (".", ",", ";", ":")):
            break
    return False


def ece_score(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (y_prob >= lo) & (y_prob < hi) if b < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def make_boot_counts(subjects, n_resamples=2000, seed=20261123):
    """Return (subj_int [N], counts [B, U]) where counts[b, u] is the multiplicity of patient u in resample b."""
    us, inv = np.unique(subjects, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(us), size=(n_resamples, len(us)))
    counts = np.zeros((n_resamples, len(us)), dtype=np.int32)
    for b in range(n_resamples):
        counts[b] = np.bincount(draws[b], minlength=len(us))
    return inv.astype(np.int32), counts


def boot_macro_metrics(Y, P_dict, subj_inv, counts, mask_pos=None, mask_keep=None):
    """Exact patient-bootstrap macro AUROC & AUPRC using pre-sorted arrays and patient weights (1000x faster).
    If mask_pos/mask_keep are given (each [N, G] bool), evaluates Y_eff = mask_pos on rows where mask_keep is True.
    Returns (point_auroc, point_auprc, boot_auroc [B], boot_auprc [B]) dicts keyed by model name.
    """
    B = counts.shape[0]
    G = Y.shape[1]
    pt_auc, pt_ap = {}, {}
    bt_auc, bt_ap = {}, {}
    for m, P in P_dict.items():
        aucs_g, aps_g = [], []
        b_auc_sum = np.zeros(B, dtype=np.float64)
        b_auc_cnt = np.zeros(B, dtype=np.int32)
        b_ap_sum = np.zeros(B, dtype=np.float64)
        b_ap_cnt = np.zeros(B, dtype=np.int32)
        for j in range(G):
            if mask_keep is not None:
                kp = mask_keep[:, j]
                yj = mask_pos[kp, j].astype(np.int8)
                pj = P[kp, j]
                sj = subj_inv[kp]
            else:
                yj = Y[:, j].astype(np.int8)
                pj = P[:, j]
                sj = subj_inv
            pos_tot = int(yj.sum())
            if pos_tot == 0 or pos_tot == len(yj):
                continue
            order = np.argsort(-pj, kind="mergesort")
            ys = yj[order]
            ss = sj[order]
            # Point estimate
            tp0 = np.cumsum(ys)
            n0 = len(ys) - pos_tot
            aucs_g.append(float((tp0[ys == 0]).sum() / (pos_tot * n0)))
            idx_pos = np.flatnonzero(ys)
            aps_g.append(float((tp0[idx_pos] / (idx_pos + 1.0)).sum() / pos_tot))
            # Bootstrap (chunked over B for low memory)
            is_pos = ys == 1
            is_neg = ~is_pos
            for b0 in range(0, B, 200):
                c = counts[b0:b0 + 200]  # [cb, U]
                w = c[:, ss]             # [cb, N_j]
                w_pos = w[:, is_pos]     # [cb, n_pos]
                P_b = w_pos.sum(axis=1).astype(np.float64)
                tot_b = w.sum(axis=1).astype(np.float64)
                N_b = tot_b - P_b
                ok = (P_b > 0) & (N_b > 0)
                if not ok.any():
                    continue
                cum_w = np.cumsum(w, axis=1)
                wy = np.zeros_like(w)
                wy[:, is_pos] = w_pos
                cum_tp = np.cumsum(wy, axis=1)
                auc_b = (cum_tp[:, is_neg] * w[:, is_neg]).sum(axis=1) / np.where(ok, P_b * N_b, 1.0)
                ap_b = (w_pos * (cum_tp[:, is_pos] / np.maximum(cum_w[:, is_pos], 1))).sum(axis=1) / np.where(ok, P_b, 1.0)
                b_auc_sum[b0:b0 + 200] += np.where(ok, auc_b, 0.0)
                b_auc_cnt[b0:b0 + 200] += ok.astype(np.int32)
                b_ap_sum[b0:b0 + 200] += np.where(ok, ap_b, 0.0)
                b_ap_cnt[b0:b0 + 200] += ok.astype(np.int32)
        pt_auc[m] = float(np.mean(aucs_g))
        pt_ap[m] = float(np.mean(aps_g))
        bt_auc[m] = b_auc_sum / np.maximum(b_auc_cnt, 1)
        bt_ap[m] = b_ap_sum / np.maximum(b_ap_cnt, 1)
    return pt_auc, pt_ap, bt_auc, bt_ap


def make_boot_draws(subjects, n_resamples=2000, seed=20261123):
    us = np.unique(subjects)
    idx = {s: np.flatnonzero(subjects == s) for s in us}
    rng = np.random.default_rng(seed)
    return [np.concatenate([idx[s] for s in us[rng.integers(0, len(us), len(us))]]) for _ in range(n_resamples)]


def safe_auprc(y, p):
    y_b = np.asarray(y, dtype=np.int8)
    pos = int(y_b.sum())
    if pos == 0 or pos == len(y_b):
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys = y_b[order]
    tp = np.cumsum(ys)
    idx = np.flatnonzero(ys)
    return float((tp[idx] / (idx + 1.0)).sum() / pos)


def metrics_stage():
    s2 = load("s2", "cxr_gaze_s2.py")
    s5 = load("s5", "cxr_gaze_s5.py")
    te = load("te", "cxr_gaze_test.py")

    out_dir = s2.OUT / "s8"
    out_dir.mkdir(parents=True, exist_ok=True)

    data, G = s5.sets()
    names = [s2.LEX_NAMES[g] for g in G]
    LEX = s2.Dictation.LEX
    models = ("NA5", "NB5", "NB5L")
    test_paths = {r["id"]: r["words_csv"] for r in json.loads((te.T / "readings.json").read_text())}

    # Dev thresholds for 10%, 5%, 2% FPR
    dev_rows, dev_preds = data["dev"]
    dev_neg = dev_rows["y"][:, G] == 0
    fpr_targets = (0.10, 0.05, 0.02)
    thr = {
        f"{int(f * 100)}": {
            m: np.array([np.quantile(dev_preds[m][dev_neg[:, j], j], 1.0 - f) for j in range(len(G))])
            for m in models
        }
        for f in fpr_targets
    }

    res = {"config": "configs/cxr_gaze/s8_eval_v1.json", "groups": names, "sets": {}}

    for st in ("dev", "reflacx_test", "egd_cxr"):
        rows, preds = data[st]
        Y = rows["y"][:, G]
        subj = rows["subject"]
        subj_inv, boot_counts = make_boot_counts(subj)

        # 1. Macro AUROC, Macro AUPRC, Brier, ECE (exact weighted patient bootstrap)
        auroc_m, auprc_m, bt_auc, bt_ap = boot_macro_metrics(
            Y, {m: preds[m] for m in models}, subj_inv, boot_counts
        )
        brier_m = {m: float(np.mean((preds[m] - Y) ** 2)) for m in models}
        ece_m = {m: float(np.mean([ece_score(Y[:, j], preds[m][:, j]) for j in range(len(G))])) for m in models}

        # Paired bootstrap for AUPRC (NB5L - NA5, NB5L - NB5)
        auprc_cmp = {}
        for a, b in (("NB5L", "NA5"), ("NB5L", "NB5")):
            diffs = bt_ap[a] - bt_ap[b]
            per_a = [safe_auprc(Y[:, j], preds[a][:, j]) for j in range(len(G))]
            per_b = [safe_auprc(Y[:, j], preds[b][:, j]) for j in range(len(G))]
            auprc_cmp[f"{a}-{b}"] = {
                "diff": auprc_m[a] - auprc_m[b],
                "ci95": [float(x) for x in np.percentile(diffs, [2.5, 97.5])],
                "groups_better": int(sum(x > y for x, y in zip(per_a, per_b))),
            }

        # 2. Per-group table (AUROC, AUPRC, pos_rows, realized FPR @ dev10%)
        per_group = {}
        for j, name in enumerate(names):
            neg_j = Y[:, j] == 0
            per_group[name] = {
                "pos_rows": int(Y[:, j].sum()),
                "prevalence": float(Y[:, j].mean()),
                "auroc_NA5": float(s2.auroc(Y[:, j], preds["NA5"][:, j])),
                "auroc_NB5": float(s2.auroc(Y[:, j], preds["NB5"][:, j])),
                "auroc_NB5L": float(s2.auroc(Y[:, j], preds["NB5L"][:, j])),
                "delta_auroc": float(s2.auroc(Y[:, j], preds["NB5L"][:, j]) - s2.auroc(Y[:, j], preds["NA5"][:, j])),
                "auprc_NA5": safe_auprc(Y[:, j], preds["NA5"][:, j]),
                "auprc_NB5L": safe_auprc(Y[:, j], preds["NB5L"][:, j]),
                "delta_auprc": float(safe_auprc(Y[:, j], preds["NB5L"][:, j]) - safe_auprc(Y[:, j], preds["NA5"][:, j])),
                "realized_fpr_dev10_NA5": float((preds["NA5"][neg_j, j] >= thr["10"]["NA5"][j]).mean()),
                "realized_fpr_dev10_NB5L": float((preds["NB5L"][neg_j, j] >= thr["10"]["NB5L"][j]).mean()),
            }

        # 3. Parse transcripts for polarity & onset analysis
        path_fn = (lambda rid: s2.DATA / rid / "timestamps_transcription.csv") if st == "dev" else (lambda rid: test_paths[rid])
        onsets_2s = []      # (before_idx, j, subject, is_neg, is_true_first, context_str)
        # Also mark each row (i, j) with whether its upcoming 2-s mention is positive-only, negated-only, or mixed
        row_has_pos = np.zeros_like(Y, dtype=bool)
        row_has_neg = np.zeros_like(Y, dtype=bool)
        reading_order = []

        for rid in np.unique(rows["reading"]):
            W = list(csv.DictReader(open(path_fn(rid))))
            words_lower = [w["word"].lower() for w in W]
            s_times = np.array([float(w["timestamp_start_word"]) for w in W])
            tags = np.array([[bool(LEX[g].search(wl)) for g in G] for wl in words_lower], bool).reshape(len(W), len(G))
            negs = np.array([is_negated(words_lower, wi) for wi in range(len(W))], bool)

            ri = np.flatnonzero(rows["reading"] == rid)
            ord_idx = np.argsort(rows["t"][ri])
            ri = ri[ord_idx]
            rt = rows["t"][ri]
            reading_order.append(ri)

            for j in range(len(G)):
                w_idx = np.flatnonzero(tags[:, j])
                if not len(w_idx):
                    continue
                tws = s_times[w_idx]
                w_negs = negs[w_idx]
                # Row-level polarity labeling for (t, t+2]
                for tw, wn in zip(tws, w_negs):
                    in_win = ri[(rt < tw) & (rt >= tw - 2.0 - 1e-9)]
                    if len(in_win):
                        if wn:
                            row_has_neg[in_win, j] = True
                        else:
                            row_has_pos[in_win, j] = True
                # Onset-level (2-s gap definition + true-first flag)
                first_seen = False
                for wi, tw, wn in zip(w_idx, tws, w_negs):
                    if ((tws < tw) & (tws > tw - 2.0)).any():
                        continue
                    is_tf = not first_seen
                    first_seen = True
                    before = ri[(rt >= tw - 2.0) & (rt < tw)]
                    if len(before):
                        ctx = " ".join(words_lower[max(0, wi - 6):min(len(words_lower), wi + 3)])
                        onsets_2s.append((before, j, rows["subject"][ri[0]], bool(wn), bool(is_tf), ctx))

        # 4. Operating-point metrics (10%, 5%, 2% dev FPR): realized FPR, FA/min, anticipation lead
        # Total dictation minutes = len(rows["t"]) * 0.5 s / 60
        total_min = len(rows["t"]) * 0.5 / 60.0
        op_res = {}
        onset_subj = np.array([o[2] for o in onsets_2s])
        onset_draws = make_boot_draws(onset_subj)
        tf_mask = np.array([o[4] for o in onsets_2s], bool)
        pos_mask = np.array([not o[3] for o in onsets_2s], bool)
        neg_mask = np.array([o[3] for o in onsets_2s], bool)

        for fk in ("10", "5", "2"):
            op_m = {}
            lead_arr = {}
            for m in models:
                P = preds[m]
                T_vec = thr[fk][m]
                hit_mat = P >= T_vec[None, :]
                neg_mat = Y == 0
                realized_fpr_macro = float(np.mean([hit_mat[neg_mat[:, j], j].mean() for j in range(len(G))]))
                # Raw false-positive rows per minute (summed across all 16 groups, and mean per group)
                fp_mat = hit_mat & neg_mat
                fa_rows_per_min_total = float(fp_mat.sum() / total_min)
                fa_rows_per_min_per_group = float(fa_rows_per_min_total / len(G))
                # False-alarm episode onsets per minute (0->1 transitions in fp_mat within each reading)
                ep_count = 0
                for ri in reading_order:
                    fp_r = fp_mat[ri]  # [len_r, 16]
                    if len(fp_r) == 0:
                        continue
                    ep_count += int(fp_r[0].sum())
                    if len(fp_r) > 1:
                        ep_count += int((fp_r[1:] & ~fp_r[:-1]).sum())
                fa_ep_per_min_total = float(ep_count / total_min)
                fa_ep_per_min_per_group = float(fa_ep_per_min_total / len(G))

                # Anticipation lead time per onset
                leads = []
                for before, j, _, _, _, _ in onsets_2s:
                    h = P[before, j] >= T_vec[j]
                    run = 0
                    for v in h[::-1]:
                        if not v:
                            break
                        run += 1
                    leads.append(0.5 * run)
                leads = np.array(leads, float)
                lead_arr[m] = leads

                op_m[m] = {
                    "realized_fpr_macro": realized_fpr_macro,
                    "fa_rows_per_min_per_group": fa_rows_per_min_per_group,
                    "fa_rows_per_min_all16": fa_rows_per_min_total,
                    "fa_episodes_per_min_per_group": fa_ep_per_min_per_group,
                    "fa_episodes_per_min_all16": fa_ep_per_min_total,
                    "lead_all_mean_s": float(leads.mean()),
                    "lead_all_ge1s": float((leads >= 1.0).mean()),
                    "lead_true_first_mean_s": float(leads[tf_mask].mean()),
                    "lead_true_first_ge1s": float((leads[tf_mask] >= 1.0).mean()),
                    "lead_positive_mean_s": float(leads[pos_mask].mean()),
                    "lead_positive_ge1s": float((leads[pos_mask] >= 1.0).mean()),
                    "lead_negated_mean_s": float(leads[neg_mask].mean()),
                    "lead_negated_ge1s": float((leads[neg_mask] >= 1.0).mean()),
                }

            # Paired bootstrap diffs NB5L - NA5 for all / true_first / positive / negated
            cmp_lead = {}
            for subset_name, mask in (
                ("all", np.ones(len(onsets_2s), bool)),
                ("true_first", tf_mask),
                ("positive", pos_mask),
                ("negated", neg_mask),
            ):
                d = lead_arr["NB5L"] - lead_arr["NA5"]
                sub_subj = onset_subj[mask]
                sub_draws = make_boot_draws(sub_subj)
                d_sub = d[mask]
                cmp_lead[subset_name] = {
                    "n_onsets": int(mask.sum()),
                    "diff_s": float(d_sub.mean()),
                    "ci95": [float(x) for x in np.percentile([d_sub[r].mean() for r in sub_draws], [2.5, 97.5])],
                }

            op_res[f"dev_fpr_{fk}pct"] = {"models": op_m, "NB5L-NA5_lead": cmp_lead}

        # 5. Row-level Positive-only vs Negated-only AUROC & AUPRC
        # For positive-only: keep rows where y==0 or row_has_pos==True (exclude negated-only positives)
        # For negated-only: keep rows where y==0 or (row_has_neg & ~row_has_pos)
        pol_res = {}
        for pol_name, pos_mat in (
            ("positive_mentions", row_has_pos),
            ("negated_only_mentions", row_has_neg & ~row_has_pos),
        ):
            keep_mat = pos_mat | (Y == 0)
            auc_p, ap_p, bt_auc_p, bt_ap_p = boot_macro_metrics(
                Y, {m: preds[m] for m in models}, subj_inv, boot_counts,
                mask_pos=pos_mat, mask_keep=keep_mat,
            )
            auc_d = bt_auc_p["NB5L"] - bt_auc_p["NA5"]
            ap_d = bt_ap_p["NB5L"] - bt_ap_p["NA5"]
            pol_res[pol_name] = {
                "total_pos_cells": int(pos_mat.sum()),
                "macro_auroc": auc_p,
                "macro_auroc_NB5L-NA5": {
                    "diff": auc_p["NB5L"] - auc_p["NA5"],
                    "ci95": [float(x) for x in np.percentile(auc_d, [2.5, 97.5])],
                },
                "macro_auprc": ap_p,
                "macro_auprc_NB5L-NA5": {
                    "diff": ap_p["NB5L"] - ap_p["NA5"],
                    "ci95": [float(x) for x in np.percentile(ap_d, [2.5, 97.5])],
                },
            }

        # Sample contexts for negation audit
        rng_s = np.random.default_rng(0)
        neg_ctxs = [o[5] for o in onsets_2s if o[3]]
        pos_ctxs = [o[5] for o in onsets_2s if not o[3]]
        audit = {
            "n_onsets_total": len(onsets_2s),
            "n_onsets_true_first": int(tf_mask.sum()),
            "n_onsets_positive": int(pos_mask.sum()),
            "n_onsets_negated": int(neg_mask.sum()),
            "share_negated": float(neg_mask.mean()),
            "sample_negated": [neg_ctxs[i] for i in rng_s.choice(len(neg_ctxs), min(10, len(neg_ctxs)), replace=False)],
            "sample_positive": [pos_ctxs[i] for i in rng_s.choice(len(pos_ctxs), min(10, len(pos_ctxs)), replace=False)],
        }

        res["sets"][st] = {
            "n_rows": int(len(rows["t"])),
            "total_dictation_min": float(total_min),
            "macro_auroc": auroc_m,
            "macro_auprc": auprc_m,
            "auprc_compare": auprc_cmp,
            "brier": brier_m,
            "ece_10bins": ece_m,
            "polarity": pol_res,
            "operating_points": op_res,
            "per_group": per_group,
            "onset_audit": audit,
        }
        print(f"=== {st} ===", flush=True)
        print("  AUROC:", {k: round(v, 4) for k, v in auroc_m.items()}, flush=True)
        print("  AUPRC:", {k: round(v, 4) for k, v in auprc_m.items()}, "diff:", round(auprc_cmp["NB5L-NA5"]["diff"], 4), [round(x, 4) for x in auprc_cmp["NB5L-NA5"]["ci95"]], flush=True)
        print("  Brier:", {k: round(v, 4) for k, v in brier_m.items()}, "ECE:", {k: round(v, 4) for k, v in ece_m.items()}, flush=True)
        print("  Pos AUROC:", {k: round(v, 4) for k, v in pol_res["positive_mentions"]["macro_auroc"].items()},
              "Neg AUROC:", {k: round(v, 4) for k, v in pol_res["negated_only_mentions"]["macro_auroc"].items()}, flush=True)
        for fk in ("10", "5", "2"):
            om = op_res[f"dev_fpr_{fk}pct"]["models"]
            cl = op_res[f"dev_fpr_{fk}pct"]["NB5L-NA5_lead"]
            print(f"  @devFPR={fk}%: realFPR NA5={om['NA5']['realized_fpr_macro']:.3f} NB5L={om['NB5L']['realized_fpr_macro']:.3f} | "
                  f"FA_ep/min/grp NA5={om['NA5']['fa_episodes_per_min_per_group']:.2f} NB5L={om['NB5L']['fa_episodes_per_min_per_group']:.2f} | "
                  f"lead all={om['NB5L']['lead_all_mean_s']:.2f} vs {om['NA5']['lead_all_mean_s']:.2f} (+{cl['all']['diff_s']:.2f}s) | "
                  f"pos=+{cl['positive']['diff_s']:.2f}s neg=+{cl['negated']['diff_s']:.2f}s tf=+{cl['true_first']['diff_s']:.2f}s", flush=True)

    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1) + "\n")
    print("Saved", out_dir / "metrics.json", flush=True)


def asr_stage():
    """Simulate streaming ASR latency (0.5 s, 1.0 s) on frozen NA5 and NB5L (3 seeds) on reflacx_test and egd_cxr."""
    import torch
    s2 = load("s2", "cxr_gaze_s2.py")
    s5 = load("s5", "cxr_gaze_s5.py")
    te = load("te", "cxr_gaze_test.py")

    out_dir = s2.OUT / "s8"
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((s2.S2 / "vocab.json").read_text())
    G = s2.groups()
    LEX = s2.Dictation.LEX
    readings_ = {r["id"]: r for r in json.loads((te.T / "readings.json").read_text())}

    tok = s5.tokenizer()
    tnet = s5.textmodel().cuda().eval()
    tnet.load_state_dict(torch.load(s5.S5 / "textmodel/model.pt", map_location="cuda", weights_only=True))

    delays = (0.0, 0.5, 1.0)
    res = {"config": "configs/cxr_gaze/s8_eval_v1.json", "delays_s": list(delays), "sets": {}}

    for st in ("reflacx_test", "egd_cxr"):
        d_orig = dict(np.load(te.T / f"rows_{st}.npz"))
        Y = d_orig["y"][:, G]
        subj = d_orig["subject"]
        subj_inv, boot_counts = make_boot_counts(subj)
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()

        # Load word lists per reading
        words_by_rid = {}
        dc_by_rid = {}
        for rid in np.unique(d_orig["reading"]):
            r = readings_[rid]
            W = list(csv.DictReader(open(r["words_csv"])))
            words_by_rid[rid] = ([w["word"] for w in W], np.array([float(w["timestamp_start_word"]) for w in W]))
            dc_by_rid[rid] = s2.Dictation(rid, r["words_csv"])

        st_res = {}
        for delay in delays:
            if delay == 0.0:
                preds = {
                    "NA5": np.load(s5.S5 / f"pred_{st}_NA5.npy"),
                    "NB5L": np.load(s2.OUT / "s6" / f"pred_{st}_NB5L.npy"),
                }
            else:
                # Recompute dictation features at t_text = t - delay (keeping gaze at real-time t)
                N = len(d_orig["t"])
                dstate = np.zeros_like(d_orig["dstate"])
                w_arr = np.zeros_like(d_orig["words"])
                wage_arr = np.zeros_like(d_orig["wage"])
                keys = [None] * N
                for rid in np.unique(d_orig["reading"]):
                    ri = np.flatnonzero(d_orig["reading"] == rid)
                    ts_text = d_orig["t"][ri] - delay
                    dc = dc_by_rid[rid]
                    wlist, stimes = words_by_rid[rid]
                    # dstate: dc(ts_text) + so_far(ts_text)
                    d_feats = dc(ts_text)
                    lexhit = dc.tags[:, len(s2.Dictation.SP):]
                    so_far = np.stack([(lexhit[dc.s <= tt].sum(0) > 0) for tt in ts_text]).astype(np.float32)
                    dstate[ri] = np.concatenate([d_feats, so_far], 1)
                    # words & wage (last 48 words started at or before t - delay, age = log1p(t - s_word) as s2.reading_rows)
                    wids = np.array([vocab.get(s2.norm_word(w), 1) for w in wlist], np.int32)
                    for idx_i, (row_i, tt, treal) in enumerate(zip(ri, ts_text, d_orig["t"][ri])):
                        k = int((stimes <= tt).sum())
                        keys[row_i] = (rid, k)
                        if k > 0:
                            lo = max(0, k - 48)
                            m_len = k - lo
                            w_arr[row_i, 48 - m_len:] = wids[lo:k]
                            wage_arr[row_i, 48 - m_len:] = np.log1p(np.maximum(0.0, treal - stimes[lo:k]))
                rtok, rpad, prior = s5.prefix_features(tnet, tok, {r: v[0] for r, v in words_by_rid.items()}, keys)
                Tn = {
                    "dstate": torch.from_numpy(dstate).cuda(),
                    "words": torch.from_numpy(w_arr).cuda(),
                    "wage": torch.from_numpy(wage_arr).float().cuda(),
                    "uv": torch.from_numpy(d_orig["uv"]).float().cuda(),
                    "gvalid": torch.from_numpy(d_orig["gvalid"]).cuda(),
                    "shown": torch.from_numpy(d_orig["shown"]).float().cuda(),
                    "img": torch.from_numpy(d_orig["img"]).cuda(),
                    "rtok": torch.from_numpy(rtok).cuda(),
                    "rpad": torch.from_numpy(rpad).cuda(),
                    "prior": torch.from_numpy(prior).cuda(),
                }
                preds = {}
                for variant in ("NA5", "NB5L"):
                    ps = []
                    for seed in (0, 1, 2):
                        net = s2.make_net(len(vocab) + 2, variant).cuda()
                        net.load_state_dict(torch.load(s5.S5 / variant / f"s{seed}/model.pt", map_location="cuda", weights_only=True))
                        net.eval()
                        o = []
                        with torch.no_grad(), torch.autocast("cuda", torch.float16):
                            for i in range(0, N, 1024):
                                b = {k: v[i:i + 1024] for k, v in Tn.items()}
                                o.append(torch.sigmoid(net(feats[b["img"].long()].float(), b).float()).cpu().numpy())
                        ps.append(np.concatenate(o))
                    preds[variant] = np.mean(ps, 0).astype(np.float32)

            pt_auc, pt_ap, bt_auc, bt_ap = boot_macro_metrics(Y, preds, subj_inv, boot_counts)
            auc_na, auc_nb = pt_auc["NA5"], pt_auc["NB5L"]
            ap_na, ap_nb = pt_ap["NA5"], pt_ap["NB5L"]
            auc_dd = bt_auc["NB5L"] - bt_auc["NA5"]
            ap_dd = bt_ap["NB5L"] - bt_ap["NA5"]
            st_res[f"{delay:.1f}s"] = {
                "macro_auroc": {"NA5": auc_na, "NB5L": auc_nb},
                "delta_auroc": {"diff": auc_nb - auc_na, "ci95": [float(x) for x in np.percentile(auc_dd, [2.5, 97.5])]},
                "macro_auprc": {"NA5": ap_na, "NB5L": ap_nb},
                "delta_auprc": {"diff": ap_nb - ap_na, "ci95": [float(x) for x in np.percentile(ap_dd, [2.5, 97.5])]},
            }
            print(f"{st} delay={delay:.1f}s: AUROC NA5={auc_na:.4f} NB5L={auc_nb:.4f} (+{auc_nb-auc_na:.4f}) | "
                  f"AUPRC NA5={ap_na:.4f} NB5L={ap_nb:.4f} (+{ap_nb-ap_na:.4f})", flush=True)
        res["sets"][st] = st_res

    (out_dir / "asr.json").write_text(json.dumps(res, indent=1) + "\n")
    print("Saved", out_dir / "asr.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("metrics", "asr"))
    a = ap.parse_args()
    {"metrics": metrics_stage, "asr": asr_stage}[a.stage]()


if __name__ == "__main__":
    main()
