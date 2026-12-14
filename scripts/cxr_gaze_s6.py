#!/usr/bin/env python3
"""S6 of configs/cxr_gaze/s6_lag_v1.json: lag-kernel gaze module. Training: scripts/cxr_gaze_s2.py train --variant NB3L|NB5L.

  score  --variant NB3L    frozen lag-variant probabilities on REFLACX test and EGD-CXR -> artifacts/cxr_gaze/s6/pred_<set>_<variant>.npy
  testreport --variant NB3L  test comparisons with NA3/NB3, patient bootstrap      -> artifacts/cxr_gaze/s6/test_<variant>.json
  report --base NB3|NB5    dev comparison base+L vs base, kernel readout, adoption decision -> artifacts/cxr_gaze/s6/report_<base>.json
                           and the kernel plot artifacts/cxr_gaze/s6/kernel_<base>L.{pdf,png}
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def report(base):
    import torch
    s2 = load("s2", "cxr_gaze_s2.py")
    root = s2.OUT / ("s5" if base.endswith("5") else "s3")
    out = s2.OUT / "s6"
    out.mkdir(parents=True, exist_ok=True)
    G = s2.groups()
    names = [s2.LEX_NAMES[g] for g in G]
    d = s2.load_rows("dev")
    Y = d["y"][:, G]
    pb = np.mean([np.load(root / base / f"s{k}/dev.npy") for k in (0, 1, 2)], 0)
    pl = np.mean([np.load(root / f"{base}L" / f"s{k}/dev.npy") for k in (0, 1, 2)], 0)
    macro = lambda P, r=slice(None): float(np.nanmean([s2.auroc(Y[r, j], P[r, j]) for j in range(len(G))]))
    subj = d["subject"]
    us = np.unique(subj)
    idx = {s: np.flatnonzero(subj == s) for s in us}
    rng = np.random.default_rng(20261123)
    draws = [np.concatenate([idx[s] for s in us[rng.integers(0, len(us), len(us))]]) for _ in range(2000)]
    diff = macro(pl) - macro(pb)
    ci = [float(x) for x in np.percentile([macro(pl, r) - macro(pb, r) for r in draws], [2.5, 97.5])]
    # kernels: softmax over the 40 gaze tokens (oldest .. newest); age of token k = (39 - k) * 0.1 s
    K = []
    for k in (0, 1, 2):
        sd = torch.load(root / f"{base}L" / f"s{k}/model.pt", map_location="cpu", weights_only=True)
        K.append(torch.softmax(sd["lagw"].float(), -1).numpy())
        vnorm = sd["lagv"].float().norm(dim=1).numpy()
    K = np.mean(K, 0)  # [16, 40]
    age = (39 - np.arange(40)) * 0.1
    mean_k = K.mean(0)
    peak = float(age[int(np.argmax(mean_k))])
    adopt = (diff >= 0.005 and ci[0] > 0) or (diff >= -0.002 and 0.5 <= peak <= 2.0)
    res = {"config": "configs/cxr_gaze/s6_lag_v1.json", "base": base, "dev_macro_auc": {base: macro(pb), base + "L": macro(pl)},
           "diff": diff, "ci95": ci, "kernel_peak_age_s": peak,
           "kernel_peak_age_by_group_s": {n: float(age[int(np.argmax(K[j]))]) for j, n in enumerate(names)},
           "kernel_mean_by_age": {f"{a:.1f}": float(v) for a, v in zip(age, mean_k)},
           "lagv_norm_seed2_by_group": {n: float(v) for n, v in zip(names, vnorm)}, "adopt": bool(adopt)}
    (out / f"report_{base}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("kernel_mean_by_age", "lagv_norm_seed2_by_group")}, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.2, 1.8))
    for j in range(len(G)):
        ax.plot(age, K[j], color="#CFCECE", lw=0.6)
    ax.plot(age, mean_k, color="#0F4D92", lw=1.6, label="mean over groups")
    ax.axvline(1.1, color="#B64342", lw=0.8, ls="--", label="measured lead (Sec. 2)")
    ax.set_xlabel("gaze age before $t$ (s)", fontsize=7)
    ax.set_ylabel("kernel weight", fontsize=7)
    ax.tick_params(labelsize=6.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / f"kernel_{base}L.pdf")
    fig.savefig(out / f"kernel_{base}L.png", dpi=200)


def score(variant):
    import torch
    s2 = load("s2", "cxr_gaze_s2.py")
    T = s2.OUT / "test"
    out = s2.OUT / "s6"
    out.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((s2.S2 / "vocab.json").read_text())
    root = s2.OUT / ("s5" if variant.rstrip("L").endswith("5") else "s3")
    for st in ("reflacx_test", "egd_cxr"):
        d = dict(np.load(T / f"rows_{st}.npz"))
        z = np.load((s2.OUT / "s5" if variant.rstrip("L").endswith("5") else T) / f"text_{st}.npz")
        d["rtok"], d["rpad"] = z["rtok"], z["rpad"]
        keys = ["dstate", "words", "wage", "uv", "gvalid", "shown", "img", "rtok", "rpad"]
        if "prior" in z:
            d["prior"] = z["prior"]; keys.append("prior")
        feats = torch.from_numpy(np.load(T / f"feats_rad_{st}.npy")).cuda()
        Tn = {k: torch.from_numpy(d[k]).cuda() for k in keys}
        for k in ("wage", "uv", "shown"):
            Tn[k] = Tn[k].float()
        ps = []
        for seed in (0, 1, 2):
            net = s2.make_net(len(vocab) + 2, variant).cuda()
            net.load_state_dict(torch.load(root / variant / f"s{seed}/model.pt", map_location="cuda", weights_only=True))
            net.eval()
            o = []
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                for i in range(0, len(Tn["img"]), 1024):
                    b = {k: v[i:i + 1024] for k, v in Tn.items()}
                    o.append(torch.sigmoid(net(feats[b["img"].long()].float(), b).float()).cpu().numpy())
            ps.append(np.concatenate(o))
        np.save(out / f"pred_{st}_{variant}.npy", np.mean(ps, 0).astype(np.float32))
        print(json.dumps({"set": st, "variant": variant, "rows": len(ps[0])}), flush=True)


def testreport(variant):
    s2 = load("s2", "cxr_gaze_s2.py")
    T = s2.OUT / "test"
    G = s2.groups()
    res = {}
    for st in ("reflacx_test", "egd_cxr"):
        d = dict(np.load(T / f"rows_{st}.npz"))
        Y = d["y"][:, G]
        P = {"NA3": np.load(T / f"pred_{st}_NA3.npy"), "NB3": np.load(T / f"pred_{st}_NB3.npy"),
             variant: np.load(s2.OUT / "s6" / f"pred_{st}_{variant}.npy"), "RGI": np.load(s2.OUT / f"rgi/pred_{st}_RGI.npy")}
        if variant.rstrip("L").endswith("5"):
            P.update({m: np.load(s2.OUT / "s5" / f"pred_{st}_{m}.npy") for m in ("NA5", "NB5")})
        macro = lambda p, r=slice(None): float(np.nanmean([s2.auroc(Y[r, j], p[r, j]) for j in range(len(G))]))
        subj = d["subject"]
        us = np.unique(subj)
        idx = {s: np.flatnonzero(subj == s) for s in us}
        rng = np.random.default_rng(20261123)
        draws = [np.concatenate([idx[s] for s in us[rng.integers(0, len(us), len(us))]]) for _ in range(2000)]
        def cmp(a, b):
            dd = [macro(P[a], r) - macro(P[b], r) for r in draws]
            ga = sum(s2.auroc(Y[:, j], P[a][:, j]) > s2.auroc(Y[:, j], P[b][:, j]) for j in range(len(G)))
            return {"diff": macro(P[a]) - macro(P[b]), "ci95": [float(x) for x in np.percentile(dd, [2.5, 97.5])], "groups_better": int(ga)}
        res[st] = {"macro_auc": {k: macro(v) for k, v in P.items()},
                   "compare": {f"{variant}-{m}": cmp(variant, m) for m in P if m != variant}}
        print(st, json.dumps(res[st]), flush=True)
    (s2.OUT / "s6" / f"test_{variant}.json").write_text(json.dumps(res, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("report", "score", "testreport"))
    ap.add_argument("--base", default="NB3")
    ap.add_argument("--variant", default="NB3L")
    a = ap.parse_args()
    {"report": lambda: report(a.base), "score": lambda: score(a.variant), "testreport": lambda: testreport(a.variant)}[a.stage]()


if __name__ == "__main__":
    main()
