#!/usr/bin/env python3
"""Pointwise 95% patient-bootstrap bands for the eye-voice lead curve (Fig. 2 of the paper).

Recomputes the events of scripts/cxr_gaze_s16.py lead_stage (same code path, same seed), checks that the curve matches
artifacts/cxr_gaze/s16/lead_dedup.json, and adds pointwise bands of P(tau), P_null(tau) and D(tau) = P - P_null from
the same 2,000 patient resamples. Output: artifacts/cxr_gaze/s16/lead_band.json. Descriptive only; declared as an
amendment of configs/cxr_gaze/s16_review_v1.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_gaze_s16 as s16  # noqa: E402


def main():
    s0 = s16.load("s0", "cxr_gaze_s0.py")
    rng = np.random.default_rng(s16.SEED)
    lex = s0.lexicon()
    taus = s0.TAUS
    ev = []
    for rd in s0.readings():
        fix, words, ell = s0.load(rd)
        if not words or not len(fix["s"]):
            continue
        starts = np.array([w[1] for w in words])
        byword = {}
        for e in ell:
            wi = next((i for i, w in enumerate(words) if any(p.search(w[0]) and (labs & e["labels"]) for p, labs in lex)), None)
            if wi is not None:
                byword.setdefault(wi, []).append(e["box"])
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
            ev.append((rd["subject"], real, null))
    subj = np.array([e[0] for e in ev])
    R, N = np.stack([e[1] for e in ev]), np.stack([e[2] for e in ev])
    inv, ns, W = s16.boot_W(subj)
    c = np.bincount(inv, minlength=ns).astype(float)

    def band(M):
        S = np.stack([np.bincount(inv, weights=M[:, k], minlength=ns) for k in range(M.shape[1])], 1)
        B = (W @ S) / (W @ c)[:, None]
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        return M.mean(0), lo, hi

    ref = json.loads((s16.OUT / "lead_dedup.json").read_text())["union"]
    P, Plo, Phi = band(R)
    P0, P0lo, P0hi = band(N)
    D, Dlo, Dhi = band(R - N)
    assert len(ev) == ref["events"], (len(ev), ref["events"])
    assert np.allclose(P.round(4), ref["curve"]["P"]) and np.allclose(P0.round(4), ref["curve"]["P_null"])
    k = int(np.argmax(D))
    res = {"config": s16.CFG, "source": "scripts/cxr_gaze_lead_band.py", "events": len(ev), "patients": int(ns),
           "resamples": int(W.shape[0]), "tau_star_s": float(taus[k]),
           "D_tau_star_ci95_check": [float(Dlo[k]), float(Dhi[k])], "reference_D_ci95": ref["D_ci95"],
           "tau_s": taus.tolist(),
           "P": P.round(4).tolist(), "P_lo": Plo.round(4).tolist(), "P_hi": Phi.round(4).tolist(),
           "P_null": P0.round(4).tolist(), "P_null_lo": P0lo.round(4).tolist(), "P_null_hi": P0hi.round(4).tolist(),
           "D": D.round(4).tolist(), "D_lo": Dlo.round(4).tolist(), "D_hi": Dhi.round(4).tolist(),
           "tau_D_lo_above_0": [float(t) for t, lo in zip(taus, Dlo) if lo > 0]}
    (s16.OUT / "lead_band.json").write_text(json.dumps(res, indent=1))
    print({k_: v for k_, v in res.items() if not isinstance(v, list) or len(v) < 5})
    print("tau with D band above 0:", min(res["tau_D_lo_above_0"]), "to", max(res["tau_D_lo_above_0"]),
          len(res["tau_D_lo_above_0"]), "of", len(taus))


if __name__ == "__main__":
    main()
