#!/usr/bin/env python3
"""One-time test scoring of configs/cxr_gaze/test_v1.json: frozen NB3/NA3 (S3), NB/NA (S2) and logistic A/B (S1b) on
the REFLACX MIMIC-test readings and on EGD-CXR (external). Nothing is trained or selected here except the logistic
references, which are refitted on fit exactly as for dev.

  egd_png     EGD-CXR DICOM -> 8-bit RGB PNG (min-max, floor; as reflacx-png)  -> $DATA_ROOT/egd-cxr/png_full
  readings    test readings of both sets (+ EGD words csv)                       -> artifacts/cxr_gaze/test/readings.json
  gaze        30-Hz gaze bins                                                    -> artifacts/cxr_gaze/test/gaze30/<id>.npz
  features    DINOv2 (S1/S2) and RAD-DINO (S3) features (GPU)                    -> artifacts/cxr_gaze/test/{dino,rad}/<dicom>.npy
  rows        S2 rows per set, RadBERT prefix states (GPU)                       -> artifacts/cxr_gaze/test/rows_<set>.npz, text_<set>.npz
  score       NB3 NA3 NB NA probabilities (GPU)                                  -> artifacts/cxr_gaze/test/pred_<set>_<model>.npy
  logistic    logistic A/B refitted on fit, test probabilities                   -> artifacts/cxr_gaze/test/pred_<set>_logistic_{A,B}.npy
  report                                                                         -> artifacts/cxr_gaze/test/report.json
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s2 = load("s2", "cxr_gaze_s2.py")
OUT = s2.OUT
T = OUT / "test"
REFLACX = (DATA_ROOT / "reflacx_gaze/1.0.0")
REFLACX_PNG = (DATA_ROOT / "reflacx-png")
EGD = (DATA_ROOT / "egd-cxr/physionet/1.0.0")
EGD_DCM = (DATA_ROOT / "egd-cxr/images/dicom_raw")
EGD_PNG = (DATA_ROOT / "egd-cxr/png_full")
PYDICOM = str(TOOLS_ROOT / "pydicom")
SETS = ("reflacx_test", "egd_cxr")
RATE = 30


def reflacx_subjects():
    out = set()
    for ph in (1, 2, 3):
        out |= {r["subject_id"] for r in csv.DictReader(open(REFLACX / f"main_data/metadata_phase_{ph}.csv"))}
    return out


def egd_kept():
    seen = reflacx_subjects()
    return [m for m in csv.DictReader(open(EGD / "master_sheet.csv")) if m["patient_id"] not in seen]


def egd_png():
    sys.path.insert(0, PYDICOM)
    import pydicom
    from PIL import Image
    EGD_PNG.mkdir(parents=True, exist_ok=True)
    sizes, corrupt = {}, []
    for m in egd_kept():
        d = m["dicom_id"]
        ds = pydicom.dcmread(EGD_DCM / f"{d}.dcm")
        try:
            a = ds.pixel_array.astype(np.float64)
        except ValueError:  # truncated pixel data in the local copy: the image is left out (test_v1.json amendment)
            corrupt.append(d)
            continue
        u = np.floor((a - a.min()) / (a.max() - a.min()) * 255)
        if ds.PhotometricInterpretation == "MONOCHROME1":
            u = 255 - u
        target = EGD_PNG / f"{d}.png"
        if not target.exists():
            Image.fromarray(u.astype(np.uint8)).convert("RGB").save(target)
        sizes[d] = [int(a.shape[1]), int(a.shape[0]), ds.PhotometricInterpretation]
    (EGD_PNG / "sizes.json").write_text(json.dumps(sizes) + "\n")
    print(json.dumps({"egd_images": len(sizes), "corrupt": corrupt,
                      "monochrome1": sum(v[2] == "MONOCHROME1" for v in sizes.values())}))


def readings():
    T.mkdir(parents=True, exist_ok=True)
    rows = []
    for ph in (1, 2, 3):
        for r in csv.DictReader(open(REFLACX / f"main_data/metadata_phase_{ph}.csv")):
            if r["split"] == "test" and r["eye_tracking_data_discarded"] == "False":
                rows.append({"set": "reflacx_test", "id": r["id"], "subject": r["subject_id"], "dicom": r["dicom_id"],
                             "W": int(r["image_size_x"]), "H": int(r["image_size_y"]), "png": str(REFLACX_PNG / f"{r['dicom_id']}.png"),
                             "words_csv": str(REFLACX / "main_data" / r["id"] / "timestamps_transcription.csv")})
    sizes = json.loads((EGD_PNG / "sizes.json").read_text())
    with_gaze = set()
    for chunk in __import__("pandas").read_csv(EGD / "eye_gaze.csv", usecols=["DICOM_ID"], chunksize=500000):
        with_gaze |= set(chunk["DICOM_ID"])
    skipped = {"no_transcript": 0, "no_gaze": 0}
    skipped["corrupt_image"] = 0
    for m in egd_kept():
        d = m["dicom_id"]
        if d not in sizes:
            skipped["corrupt_image"] += 1
            continue
        tj = EGD / "audio_segmentation_transcripts" / d / "transcript.json"
        if not tj.exists():
            skipped["no_transcript"] += 1
            continue
        if d not in with_gaze:
            skipped["no_gaze"] += 1
            continue
        rid = "egd_" + d
        wdir = T / "words" / rid
        wdir.mkdir(parents=True, exist_ok=True)
        with open(wdir / "timestamps_transcription.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["word", "timestamp_start_word", "timestamp_end_word"])
            for x in json.loads(tj.read_text())["time_stamped_text"]:
                w.writerow([x["phrase"], x["begin_time"], x["end_time"]])
        rows.append({"set": "egd_cxr", "id": rid, "subject": m["patient_id"], "dicom": d, "W": sizes[d][0], "H": sizes[d][1],
                     "png": str(EGD_PNG / f"{d}.png"), "words_csv": str(wdir / "timestamps_transcription.csv")})
    for r in rows:
        r["gaze30"] = str(T / "gaze30" / f"{r['id']}.npz")
        r["feat_dino"] = str(T / "dino" / f"{r['dicom']}.npy")
    (T / "readings.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps({s: sum(r["set"] == s for r in rows) for s in SETS} | {"egd_skipped": skipped,
                      "egd_subjects": len({r["subject"] for r in rows if r["set"] == "egd_cxr"})}))


def egd_gaze(r, g):
    """g: eye_gaze.csv rows of this DICOM -> 30-Hz bins as cxr_gaze_prep.gaze_one (displayed window = whole image)"""
    t = g["Time (in secs)"].to_numpy(float)
    x, y = g["X_ORIGINAL"].to_numpy(float), g["Y_ORIGINAL"].to_numpy(float)
    ok = (g["BPOGV"].to_numpy() == 1) & (x >= 0) & (x < r["W"]) & (y >= 0) & (y < r["H"])
    n = int(np.floor(t.max() * RATE)) + 1
    b = np.clip(np.floor(t * RATE).astype(int), 0, n - 1)
    count = np.bincount(b, minlength=n)
    good = np.bincount(b, weights=ok, minlength=n)
    sx = np.bincount(b, weights=np.where(ok, x, 0), minlength=n)
    sy = np.bincount(b, weights=np.where(ok, y, 0), minlength=n)
    valid = (count > 0) & (good >= count / 2) & (good > 0)
    aspect = r["W"] / r["H"]
    xy = np.full((n, 2), np.nan, np.float32)
    xy[valid, 0] = sx[valid] / good[valid] / r["W"] * aspect
    xy[valid, 1] = sy[valid] / good[valid] / r["H"]
    sh = np.tile(np.array([0, 0, 1, 1], np.float32), (n, 1))
    np.savez(r["gaze30"], xy=xy, valid=valid, shown=sh, aspect=aspect, samples=count)


def gaze():
    import pandas as pd
    prep = load("prep", "cxr_gaze_prep.py")
    rows = json.loads((T / "readings.json").read_text())
    (T / "gaze30").mkdir(parents=True, exist_ok=True)
    for r in rows:
        if r["set"] == "reflacx_test":
            prep.gaze_one(r, Path(r["gaze30"]))
    egd = {r["dicom"]: r for r in rows if r["set"] == "egd_cxr"}
    g = pd.read_csv(EGD / "eye_gaze.csv", usecols=["DICOM_ID", "Time (in secs)", "BPOGV", "X_ORIGINAL", "Y_ORIGINAL"])
    for d, part in g.groupby("DICOM_ID"):
        if d in egd:
            egd_gaze(egd[d], part)
    vr = {s: float(np.mean([np.load(r["gaze30"])["valid"].mean() for r in rows if r["set"] == s])) for s in SETS}
    print(json.dumps({"valid_share": vr}))


def features():
    import cv2
    import torch
    from PIL import Image
    from transformers import Dinov2Model
    sys.path.insert(0, str(ROOT / "src"))
    from frozen_dinov2 import FrozenDinoV2
    cvgf = load("cvgf", "cache_video_gaze_features.py")
    rows = json.loads((T / "readings.json").read_text())
    imgs = {r["dicom"]: (r["png"], r["W"], r["H"]) for r in rows}
    (T / "dino").mkdir(parents=True, exist_ok=True)
    (T / "rad").mkdir(parents=True, exist_ok=True)
    dino = FrozenDinoV2.from_pretrained(*cvgf.BACKBONES["small"], device="cuda")  # as cxr_gaze_prep.features
    rad = Dinov2Model.from_pretrained((MODEL_ROOT / "microsoft__rad-dino"), use_safetensors=True).cuda().eval()
    with torch.no_grad():
        for k, (d, (png, W, H)) in enumerate(sorted(imgs.items())):
            rgb = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
            assert rgb.shape[:2] == (H, W), (d, rgb.shape, W, H)
            f = dino.encode([rgb], short_side=448, grid_size=32)["features"][0].half().cpu().numpy()
            np.save(T / "dino" / f"{d}.npy", f)
            im = Image.open(png).convert("RGB")  # as cxr_gaze_s3.radfeat
            a = (np.asarray(im.resize((518, 518), Image.BICUBIC), np.float32) / 255.0 - 0.5307) / 0.2583
            h = rad(pixel_values=torch.from_numpy(a[None]).permute(0, 3, 1, 2).cuda()).last_hidden_state[:, 1:]
            np.save(T / "rad" / f"{d}.npy", h[0].T.reshape(768, 37, 37).half().cpu().numpy())
            if k % 200 == 0:
                print(json.dumps({"done": k, "of": len(imgs)}), flush=True)


def rows_stage():
    import torch
    s3 = load("s3", "cxr_gaze_s3.py")
    vocab = json.loads((s2.S2 / "vocab.json").read_text())
    tok, bert = s3.radbert()
    bert = bert.cuda().eval()
    readings_ = json.loads((T / "readings.json").read_text())
    for st in SETS:
        sel = [r for r in readings_ if r["set"] == st]
        dicoms = sorted({r["dicom"] for r in sel})
        img = {d: i for i, d in enumerate(dicoms)}
        np.save(T / f"feats_dino_{st}.npy", np.stack([np.load(T / "dino" / f"{d}.npy") for d in dicoms]))
        np.save(T / f"feats_rad_{st}.npy", np.stack([np.load(T / "rad" / f"{d}.npy") for d in dicoms]))
        acc, words = {}, {}
        for r in sel:
            o = s2.reading_rows(r, vocab)
            if o is None:
                continue
            n = len(o["t"])
            o.update(img=np.full(n, img[r["dicom"]], np.int32), subject=np.array([r["subject"]] * n),
                     reading=np.array([r["id"]] * n))
            for k, v in o.items():
                acc.setdefault(k, []).append(v)
            W = list(csv.DictReader(open(r["words_csv"])))
            words[r["id"]] = ([w["word"] for w in W], np.array([float(w["timestamp_start_word"]) for w in W]))
        acc = {k: np.concatenate(v) for k, v in acc.items()}
        np.savez(T / f"rows_{st}.npz", **acc)
        keys = [(r, int((words[r][1] <= t).sum())) for r, t in zip(acc["reading"], acc["t"])]  # as cxr_gaze_s3.textfeat
        uniq = sorted(set(keys))
        pos = {k: i for i, k in enumerate(uniq)}
        U = np.zeros((len(uniq), s3.RTOK, 768), np.float16)
        P = np.ones((len(uniq), s3.RTOK), bool)
        with torch.no_grad():
            for i in range(0, len(uniq), 128):
                ids = []
                for r, k in uniq[i:i + 128]:
                    x = tok(" ".join(words[r][0][:k]), add_special_tokens=False)["input_ids"][-s3.RMAX:]
                    ids.append([tok.bos_token_id] + x + [tok.eos_token_id])
                L = max(map(len, ids))
                inp = torch.full((len(ids), L), tok.pad_token_id)
                att = torch.zeros((len(ids), L), dtype=torch.long)
                for j, x in enumerate(ids):
                    inp[j, :len(x)], att[j, :len(x)] = torch.tensor(x), 1
                with torch.autocast("cuda", torch.float16):
                    h = bert(input_ids=inp.cuda(), attention_mask=att.cuda()).last_hidden_state.float().cpu().numpy()
                for j, x in enumerate(ids):
                    m = min(s3.RTOK, len(x))
                    U[i + j, s3.RTOK - m:] = h[j, len(x) - m:len(x)]
                    P[i + j, s3.RTOK - m:] = False
        idx = np.array([pos[k] for k in keys])
        np.savez(T / f"text_{st}.npz", rtok=U[idx], rpad=P[idx])
        print(json.dumps({"set": st, "readings": len(words), "rows": int(len(acc["t"])),
                          "positives": {s2.LEX_NAMES[g]: int(acc["y"][:, g].sum()) for g in s2.groups()}}), flush=True)


def score():
    import torch
    vocab = json.loads((s2.S2 / "vocab.json").read_text())
    for st in SETS:
        d = dict(np.load(T / f"rows_{st}.npz"))
        z = np.load(T / f"text_{st}.npz")
        d["rtok"], d["rpad"] = z["rtok"], z["rpad"]
        for variant, root, feats_file in (("NB3", "s3", "rad"), ("NA3", "s3", "rad"), ("NB", "s2", "dino"), ("NA", "s2", "dino")):
            feats = torch.from_numpy(np.load(T / f"feats_{feats_file}_{st}.npy")).cuda()
            keys = ("dstate", "words", "wage", "uv", "gvalid", "shown", "img") + (("rtok", "rpad") if variant.endswith("3") else ())
            Tn = {k: torch.from_numpy(d[k]).cuda() for k in keys}
            for k in ("wage", "uv", "shown"):
                Tn[k] = Tn[k].float()
            ps = []
            for seed in (0, 1, 2):
                net = s2.make_net(len(vocab) + 2, variant).cuda()
                net.load_state_dict(torch.load(OUT / root / variant / f"s{seed}/model.pt", map_location="cuda", weights_only=True))
                net.eval()
                out = []
                with torch.no_grad(), torch.autocast("cuda", torch.float16):
                    for i in range(0, len(Tn["img"]), 1024):
                        b = {k: v[i:i + 1024] for k, v in Tn.items()}
                        out.append(torch.sigmoid(net(feats[b["img"].long()].float(), b).float()).cpu().numpy())
                ps.append(np.concatenate(out))
            np.save(T / f"pred_{st}_{variant}.npy", np.mean(ps, 0).astype(np.float32))
            print(json.dumps({"set": st, "model": variant, "rows": len(ps[0])}), flush=True)


def logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s1b = load("s1b", "cxr_gaze_s1b.py")
    G = s2.groups()
    fit = [r for r in json.loads((OUT / "prep/readings.json").read_text()) if r["partition"] == "fit"]

    def build(rows):
        A, B, Y = [], [], []
        for r in rows:
            o = s1b.rows_of(r)
            if o is not None:
                A.append(o[0]), B.append(o[1]), Y.append(o[2])
        return np.concatenate(A), np.concatenate(B), np.concatenate(Y)
    Af, Bf, Yf = build(fit)
    tests = {}
    for st in SETS:
        sel = [r for r in json.loads((T / "readings.json").read_text()) if r["set"] == st]
        tests[st] = build(sel)
        assert np.array_equal(tests[st][2], np.load(T / f"rows_{st}.npz")["y"]), st
    for name, k in (("A", 0), ("B", 1)):
        P = {st: np.zeros((len(tests[st][2]), len(G)), np.float32) for st in SETS}
        for j, g in enumerate(G):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
            m.fit((Af, Bf)[k], Yf[:, g])
            for st in SETS:
                P[st][:, j] = m.predict_proba(tests[st][k])[:, 1]
        for st in SETS:
            np.save(T / f"pred_{st}_logistic_{name}.npy", P[st])
    print("logistic done", flush=True)


def report():
    G = s2.groups()
    res = {"config": "configs/cxr_gaze/test_v1.json"}
    for st in SETS:
        d = dict(np.load(T / f"rows_{st}.npz"))
        preds = {m: np.load(T / f"pred_{st}_{m}.npy") for m in ("NB3", "NA3", "NB", "NA", "logistic_B", "logistic_A")}
        Y = d["y"]
        cols = [j for j, g in enumerate(G) if 0 < Y[:, g].sum() < len(Y)]
        dropped = [s2.LEX_NAMES[G[j]] for j in range(len(G)) if j not in cols]
        subj = d["subject"]
        subjects = np.unique(subj)
        idx = {s: np.flatnonzero(subj == s) for s in subjects}
        rng = np.random.default_rng(20261123)
        draws = [np.concatenate([idx[s] for s in rng.choice(subjects, len(subjects))]) for _ in range(2000)]

        def macro(P, Yh, rows=slice(None)):
            a = [s2.auroc(Yh[rows, G[j]], P[rows, j]) for j in cols]
            return float(np.nanmean(a)), a

        def compare(a, b):
            da, pa = macro(preds[a], Y)
            db, pb = macro(preds[b], Y)
            boot = [macro(preds[a], Y, r)[0] - macro(preds[b], Y, r)[0] for r in draws]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            per = [x - y for x, y in zip(pa, pb)]
            return {"diff": da - db, "ci95": [float(lo), float(hi)], "groups_positive": int(sum(v > 0 for v in per)),
                    "groups": len(cols), "per_group": {s2.LEX_NAMES[G[j]]: float(v) for j, v in zip(cols, per)}}
        r = {"readings": int(len(np.unique(d["reading"]))), "subjects": int(len(subjects)), "rows": int(len(Y)),
             "groups_scored": len(cols), "groups_dropped": dropped,
             "positives": {s2.LEX_NAMES[g]: int(Y[:, g].sum()) for g in G},
             "macro_auc": {m: macro(p, Y)[0] for m, p in preds.items()},
             "compare": {f"{a}-{b}": compare(a, b) for a, b in (("NB3", "NA3"), ("NB3", "logistic_B"), ("NA3", "logistic_A"), ("NB", "NA"))},
             "horizons": {h: {m: macro(preds[m], d[h])[0] for m in ("NB3", "NA3")} for h in ("y1", "y2")}}
        res[st] = r
    p = res["reflacx_test"]["compare"]["NB3-NA3"]
    res["primary_claim_holds"] = bool(p["diff"] > 0 and p["ci95"][0] > 0)
    (T / "report.json").write_text(json.dumps(res, indent=1) + "\n")
    for st in SETS:
        r = res[st]
        print(st, {k: r[k] for k in ("readings", "subjects", "rows", "groups_scored", "groups_dropped")})
        print(" macro", {k: round(v, 4) for k, v in r["macro_auc"].items()})
        for k, v in r["compare"].items():
            print(" ", k, round(v["diff"], 4), [round(x, 4) for x in v["ci95"]], f"{v['groups_positive']}/{v['groups']}")
        print(" horizons", r["horizons"])
    print("primary_claim_holds", res["primary_claim_holds"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("egd_png", "readings", "gaze", "features", "rows", "score", "logistic", "report"))
    a = ap.parse_args()
    {"egd_png": egd_png, "readings": readings, "gaze": gaze, "features": features, "rows": rows_stage, "score": score,
     "logistic": logistic, "report": report}[a.stage]()


if __name__ == "__main__":
    main()
