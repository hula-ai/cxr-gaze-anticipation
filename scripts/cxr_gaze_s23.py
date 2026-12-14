#!/usr/bin/env python3
"""S23 of configs/cxr_gaze/s23_seeds_v1.json: per-seed gaze gain of the reported models on both test sets (GPU)."""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = "configs/cxr_gaze/s23_seeds_v1.json"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s11 = load("s11", "cxr_gaze_s11.py")
s2, s5, s8, te = s11.s2, s11.s5, s11.s8, s11.te
G = s2.groups()
OUT = s2.OUT / "s23"


def per_seed(variant, d, feats):
    import torch
    T = {k: torch.from_numpy(np.ascontiguousarray(d[k])).cuda() for k in s11.KEYS}
    for k in ("wage", "uv", "shown"):
        T[k] = T[k].float()
    ps = []
    for seed in (0, 1, 2):
        net = s2.make_net(len(s11.vocab()) + 2, variant).cuda()
        net.load_state_dict(torch.load(s5.S5 / variant / f"s{seed}/model.pt", map_location="cuda", weights_only=True))
        net.eval()
        o = []
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            for i in range(0, len(T["img"]), 1024):
                b = {k: v[i:i + 1024] for k, v in T.items()}
                o.append(torch.sigmoid(net(feats[b["img"].long()].float(), b).float()).cpu().numpy())
        ps.append(np.concatenate(o))
    return ps


def main():
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"config": CFG, "sets": {}}
    for st in ("reflacx_test", "egd_cxr"):
        d = s11.test_rows(st)
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        saved = s11.saved_preds(st)
        P = {m: per_seed(m, d, feats) for m in ("NA5", "NB5L")}
        chk = {m: float(np.abs(np.mean(P[m], 0) - saved[m]).max()) for m in P}
        Y = d["y"][:, G]
        inv, counts = s8.make_boot_counts(d["subject"])
        out = {"ensemble_max_abs_diff": chk, "seeds": {}}
        for k in range(3):
            Pk = {"NA5": P["NA5"][k], "NB5L": P["NB5L"][k]}
            au, ap, bau, bap = s8.boot_macro_metrics(Y, Pk, inv, counts)
            ci = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
            out["seeds"][k] = {"auroc": au, "auprc": ap,
                               "auroc_gain": [au["NB5L"] - au["NA5"], ci(bau["NB5L"] - bau["NA5"])],
                               "auprc_gain": [ap["NB5L"] - ap["NA5"], ci(bap["NB5L"] - bap["NA5"])]}
        res["sets"][st] = out
        print(st, json.dumps({"check": chk, **{k: (v["auroc_gain"], v["auprc_gain"]) for k, v in out["seeds"].items()}}), flush=True)
        del feats
    res["decision_met"] = all(v["auroc_gain"][0] > 0 for s in res["sets"].values() for v in s["seeds"].values())
    (OUT / "seeds.json").write_text(json.dumps(res, indent=1) + "\n")
    print("decision met:", res["decision_met"])


if __name__ == "__main__":
    main()
