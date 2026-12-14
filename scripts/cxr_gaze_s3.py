#!/usr/bin/env python3
"""S3 of configs/cxr_gaze/s3_v1.json: the S2 model with domain-pretrained frozen encoders (RAD-DINO image, RadBERT text).
Same rows as S2 (artifacts/cxr_gaze/s2/rows_{fit,dev}.npz); the MIMIC test readings and EGD-CXR are not read.

  radfeat                 RAD-DINO patch tokens of every fit/dev image    -> artifacts/cxr_gaze/s3/feats_rad.npy [N,768,37,37] f16
  textfeat                RadBERT states of the dictation prefix per row  -> artifacts/cxr_gaze/s3/text_{fit,dev}.npz
  train via scripts/cxr_gaze_s2.py train --variant NA3|NB3|NG3 --seed S   -> artifacts/cxr_gaze/s3/<variant>/s<S>/
  report                  G6                                              -> artifacts/cxr_gaze/s3/report.json
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s2", ROOT / "scripts/cxr_gaze_s2.py")
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)
OUT, S2 = s2.OUT, s2.S2
S3 = OUT / "s3"
MODELS = MODEL_ROOT
PNG = (DATA_ROOT / "reflacx-png")
RTOK, RMAX = 32, 62


def radfeat():
    import torch
    from PIL import Image
    from transformers import Dinov2Model
    dev = torch.device("cuda")
    model = Dinov2Model.from_pretrained(MODELS / "microsoft__rad-dino", use_safetensors=True).to(dev).eval()
    rows = json.loads((OUT / "prep/readings.json").read_text())
    dicoms = sorted({r["dicom"] for r in rows})  # same order as s2 build (img index)
    size = {r["dicom"]: (r["W"], r["H"]) for r in rows}
    S3.mkdir(parents=True, exist_ok=True)
    feats = np.lib.format.open_memmap(S3 / "feats_rad.partial.npy", "w+", np.float16, (len(dicoms), 768, 37, 37))
    with torch.no_grad():
        for i in range(0, len(dicoms), 16):
            batch = []
            for d in dicoms[i:i + 16]:
                im = Image.open(PNG / f"{d}.png").convert("RGB")
                assert im.size == size[d], (d, im.size, size[d])
                a = np.asarray(im.resize((518, 518), Image.BICUBIC), np.float32) / 255.0
                batch.append((a - 0.5307) / 0.2583)
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(dev)
            h = model(pixel_values=x).last_hidden_state[:, 1:]
            assert h.shape[1] == 37 * 37
            feats[i:i + len(batch)] = h.transpose(1, 2).reshape(len(batch), 768, 37, 37).half().cpu().numpy()
            if i % 320 == 0:
                print(json.dumps({"done": i, "of": len(dicoms)}), flush=True)
    feats.flush()
    del feats
    (S3 / "feats_rad.partial.npy").replace(S3 / "feats_rad.npy")
    (S3 / "feats_rad.json").write_text(json.dumps({"model": "microsoft/rad-dino", "images": len(dicoms), "input": "518x518 bicubic, no crop",
                                                    "order": "sorted dicom ids of readings.json"}) + "\n")


def radbert():
    import torch
    from transformers import RobertaConfig, RobertaModel, RobertaTokenizerFast
    d = MODELS / "UCSD-VA-health__RadBERT-RoBERTa-4m"
    sd = torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sd = {k[len("roberta."):]: v for k, v in sd.items() if k.startswith("roberta.")}
    model = RobertaModel(RobertaConfig.from_pretrained(d), add_pooling_layer=False)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing and all("position_ids" in u for u in unexpected), (missing, unexpected)
    return RobertaTokenizerFast.from_pretrained(d), model


def textfeat():
    import torch
    dev = torch.device("cuda")
    tok, model = radbert()
    model = model.to(dev).eval()
    for part in ("fit", "dev"):
        rows = s2.load_rows(part)
        words = {}
        for rid in np.unique(rows["reading"]):
            W = list(csv.DictReader(open(s2.DATA / rid / "timestamps_transcription.csv")))
            words[rid] = ([w["word"] for w in W], np.array([float(w["timestamp_start_word"]) for w in W]))
        n = len(rows["t"])
        keys = [(r, int((words[r][1] <= t).sum())) for r, t in zip(rows["reading"], rows["t"])]
        uniq = sorted(set(keys))
        pos = {k: i for i, k in enumerate(uniq)}
        U = np.zeros((len(uniq), RTOK, 768), np.float16)
        P = np.ones((len(uniq), RTOK), bool)
        with torch.no_grad():
            for i in range(0, len(uniq), 128):
                ids = []
                for r, k in uniq[i:i + 128]:
                    x = tok(" ".join(words[r][0][:k]), add_special_tokens=False)["input_ids"][-RMAX:]
                    ids.append([tok.bos_token_id] + x + [tok.eos_token_id])
                L = max(map(len, ids))
                inp = torch.full((len(ids), L), tok.pad_token_id)
                att = torch.zeros((len(ids), L), dtype=torch.long)
                for j, x in enumerate(ids):
                    inp[j, :len(x)], att[j, :len(x)] = torch.tensor(x), 1
                with torch.autocast("cuda", torch.float16):
                    h = model(input_ids=inp.to(dev), attention_mask=att.to(dev)).last_hidden_state.float().cpu().numpy()
                for j, x in enumerate(ids):
                    m = min(RTOK, len(x))
                    U[i + j, RTOK - m:] = h[j, len(x) - m:len(x)]
                    P[i + j, RTOK - m:] = False
        idx = np.array([pos[k] for k in keys])
        np.savez(S3 / f"text_{part}.npz", rtok=U[idx], rpad=P[idx])
        print(json.dumps({"partition": part, "rows": n, "distinct_prefixes": len(uniq)}), flush=True)


def textids():
    """S4 (s4_v1.json): RadBERT token ids of the dictation prefix per row -> artifacts/cxr_gaze/s4/textids_{fit,dev}.npz"""
    tok, _ = radbert()
    S4 = OUT / "s4"
    S4.mkdir(parents=True, exist_ok=True)
    for part in ("fit", "dev"):
        rows = s2.load_rows(part)
        words = {}
        for rid in np.unique(rows["reading"]):
            W = list(csv.DictReader(open(s2.DATA / rid / "timestamps_transcription.csv")))
            words[rid] = ([w["word"] for w in W], np.array([float(w["timestamp_start_word"]) for w in W]))
        n = len(rows["t"])
        tid = np.full((n, RMAX + 2), tok.pad_token_id, np.int32)
        tlen = np.zeros(n, np.int32)
        memo = {}
        for i, (r, t) in enumerate(zip(rows["reading"], rows["t"])):
            k = (r, int((words[r][1] <= t).sum()))
            if k not in memo:
                memo[k] = [tok.bos_token_id] + tok(" ".join(words[r][0][:k[1]]), add_special_tokens=False)["input_ids"][-RMAX:] + [tok.eos_token_id]
            x = memo[k]
            tid[i, :len(x)], tlen[i] = x, len(x)
        np.savez(S4 / f"textids_{part}.npz", tid=tid, tlen=tlen)
        print(json.dumps({"partition": part, "rows": n, "mean_len": float(tlen.mean())}), flush=True)


def report(stage="s3"):
    G = s2.groups()
    S4 = OUT / "s4"
    dev = s2.load_rows("dev")
    preds, runs = {}, {}
    for root, v in ((S2, "NA"), (S2, "NB"), (S2, "NG"), (S3, "NA3"), (S3, "NB3"), (S3, "NG3"), (S4, "NA4"), (S4, "NB4")):
        seeds = [root / v / f"s{s}" for s in (0, 1, 2) if (root / v / f"s{s}/dev.npy").exists()]
        if seeds:
            preds[v] = np.mean([np.load(p / "dev.npy") for p in seeds], 0)
            runs[v] = [json.loads((p / "run.json").read_text()) for p in seeds]
    subj = dev["subject"]
    subjects = np.unique(subj)
    idx = {s: np.flatnonzero(subj == s) for s in subjects}
    rng = np.random.default_rng(20261123)
    draws = [np.concatenate([idx[s] for s in rng.choice(subjects, len(subjects))]) for _ in range(2000)]

    def macro(P, Y, rows=slice(None)):
        a = [s2.auroc(Y[rows, g], P[rows, j]) for j, g in enumerate(G)]
        return float(np.nanmean(a)), a

    def compare(a, b):
        da, pa = macro(preds[a], dev["y"])
        db, pb = macro(preds[b], dev["y"])
        boot = [macro(preds[a], dev["y"], r)[0] - macro(preds[b], dev["y"], r)[0] for r in draws]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        per = [x - y for x, y in zip(pa, pb)]
        return {"diff": da - db, "ci95": [float(lo), float(hi)], "groups_positive": int(sum(d > 0 for d in per)),
                "per_group": {s2.LEX_NAMES[g]: float(d) for g, d in zip(G, per)}}
    res = {"config": f"configs/cxr_gaze/{stage}_v1.json", "runs": runs, "macro_auc": {k: macro(p, dev["y"])[0] for k, p in preds.items()}}
    pairs = [("NB3", "NA3"), ("NA3", "NA"), ("NB3", "NB"), ("NB3", "NG3"), ("NG3", "NG")] if stage == "s3" else [
        ("NB4", "NA4"), ("NA4", "NA3"), ("NB4", "NB3"), ("NB4", "NG3")]
    res["compare"] = {f"{a}-{b}": compare(a, b) for a, b in pairs if a in preds and b in preds}
    res["horizons"] = {h: {k: macro(preds[k], dev[h])[0] for k in ("NA", "NB", "NA3", "NB3", "NA4", "NB4") if k in preds}
                       for h in ("y1", "y2")}
    g = res["compare"]["NB3-NA3" if stage == "s3" else "NB4-NA4"]
    res["G6" if stage == "s3" else "G7"] = {
        "gaze_still_adds": bool(g["diff"] > 0 and g["ci95"][0] > 0 and g["groups_positive"] >= 2 * len(G) / 3)}
    best = max([k for k in (("NB", "NB3") if stage == "s3" else ("NB", "NB3", "NB4")) if k in preds], key=lambda k: res["macro_auc"][k])
    res["test_recommendation"] = {"with_gaze": best, "without_gaze": best.replace("NB", "NA")}
    ((S3 if stage == "s3" else S4) / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))


def report4():
    report("s4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("radfeat", "textfeat", "textids", "report", "report4"))
    a = ap.parse_args()
    {"radfeat": radfeat, "textfeat": textfeat, "textids": textids, "report": report, "report4": report4}[a.stage]()


if __name__ == "__main__":
    main()
