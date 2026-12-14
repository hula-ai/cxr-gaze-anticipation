#!/usr/bin/env python3
"""Data products of the chest X-ray gaze study S1 (configs/cxr_gaze/s1_v1.json). The MIMIC test readings are not read.

  readings   table of fit/dev readings (split by subject)        -> artifacts/cxr_gaze/prep/readings.json
  features   DINOv2-S/448 32x32 features of every image (GPU)    -> artifacts/cxr_gaze/features/<dicom_id>.npy [384,32,32] f16
  gaze       30-Hz gaze of one shard of readings                 -> artifacts/cxr_gaze/prep/gaze30/<id>.npz
  windows    gaze windows of fit and dev                     -> artifacts/cxr_gaze/prep/windows_{fit,dev}.npz
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = (DATA_ROOT / "reflacx_gaze/1.0.0")
PNG = (DATA_ROOT / "reflacx-png")
OUT = ROOT / "artifacts/cxr_gaze"
RATE, HISTORY, TARGET, STRIDE = 30, 30, 60, 15


def partition(subject):
    return "dev" if int(hashlib.sha1(subject.encode()).hexdigest(), 16) % 5 == 0 else "fit"


def readings_table():
    rows = []
    for ph in (1, 2, 3):
        for r in csv.DictReader(open(DATA / f"main_data/metadata_phase_{ph}.csv")):
            if r["eye_tracking_data_discarded"] != "False" or r["split"] == "test":
                continue
            rows.append({"id": r["id"], "phase": ph, "subject": r["subject_id"], "dicom": r["dicom_id"],
                         "W": int(r["image_size_x"]), "H": int(r["image_size_y"]), "mimic_split": r["split"],
                         "partition": partition(r["subject_id"])})
    (OUT / "prep").mkdir(parents=True, exist_ok=True)
    (OUT / "prep/readings.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps({"readings": len(rows), "fit": sum(r["partition"] == "fit" for r in rows),
                      "dev": sum(r["partition"] == "dev" for r in rows),
                      "subjects": len({r["subject"] for r in rows})}))


def features():
    import cv2
    import torch
    from frozen_dinov2 import FrozenDinoV2
    spec = importlib.util.spec_from_file_location("cvgf", ROOT / "scripts/cache_video_gaze_features.py")
    cvgf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cvgf)
    extractor = FrozenDinoV2.from_pretrained(*cvgf.BACKBONES["small"], device="cuda")
    dicoms = sorted({r["dicom"] for r in json.loads((OUT / "prep/readings.json").read_text())})
    out = OUT / "features"
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with torch.no_grad():
        for k, d in enumerate(dicoms):
            target = out / f"{d}.npy"
            if target.exists():
                continue
            rgb = cv2.cvtColor(cv2.imread(str(PNG / f"{d}.png")), cv2.COLOR_BGR2RGB)
            f = extractor.encode([rgb], short_side=448, grid_size=32)["features"][0].half().cpu().numpy()
            np.save(target.with_suffix(".partial.npy"), f)
            target.with_suffix(".partial.npy").replace(target)
            if k % 200 == 0:
                print(json.dumps({"done": k, "of": len(dicoms), "s": round(time.monotonic() - started)}), flush=True)
    (out / "provenance.json").write_text(json.dumps({"backbone": "dinov2-small", "short_side": 448, "grid": 32,
                                                     "images": len(dicoms), "source": str(PNG),
                                                     "provenance": extractor.provenance}, default=str) + "\n")


def gaze(shard, shards):
    import pandas as pd
    rows = json.loads((OUT / "prep/readings.json").read_text())[shard::shards]
    out = OUT / "prep/gaze30"
    out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        target = out / f"{r['id']}.npz"
        if not target.exists():
            gaze_one(r, target)
    print(json.dumps({"shard": shard, "readings": len(rows)}))


def gaze_one(r, target):
    """30-Hz gaze of one REFLACX reading (also used for the test readings, configs/cxr_gaze/test_v1.json)"""
    import pandas as pd
    if True:
        g = pd.read_csv(DATA / "gaze_data" / r["id"] / "gaze.csv")
        t = g["timestamp_sample"].to_numpy(float)
        x = pd.to_numeric(g["x_position"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(g["y_position"], errors="coerce").to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < r["W"]) & (y >= 0) & (y < r["H"])
        shown = np.stack([pd.to_numeric(g[c], errors="coerce").to_numpy(float) for c in
                          ("xmin_shown_from_image", "ymin_shown_from_image", "xmax_shown_from_image",
                           "ymax_shown_from_image")], 1) / np.array([r["W"], r["H"], r["W"], r["H"]])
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
        sh = np.full((n, 4), np.nan, np.float32)
        last = np.zeros(4)
        firsts = np.full(n, -1)
        firsts[b[::-1]] = np.arange(len(b))[::-1]  # first sample of each bin
        for k in range(n):
            if firsts[k] >= 0 and np.isfinite(shown[firsts[k]]).all():
                last = shown[firsts[k]]
            sh[k] = last
        np.savez(target, xy=xy, valid=valid, shown=sh, aspect=aspect, samples=count)


def windows():
    rows = json.loads((OUT / "prep/readings.json").read_text())
    for part in ("fit", "dev"):
        sel = [r for r in rows if r["partition"] == part]
        W, clip_index, observer, start, aspect, clips = [], [], [], [], [], []
        for k, r in enumerate(sel):
            z = np.load(OUT / "prep/gaze30" / f"{r['id']}.npz")
            ok = z["valid"]
            bad = np.concatenate(([0], np.cumsum(~ok)))
            L = HISTORY + TARGET
            full = np.flatnonzero(bad[L:] - bad[:-L] == 0) if len(ok) >= L else np.array([], int)
            picked = []
            for s in full:
                if not picked or s - picked[-1] >= STRIDE:
                    picked.append(s)
            for s in picked:
                W.append(z["xy"][s:s + L])
                clip_index.append(k)
                observer.append(r["id"])
                start.append(s)
                aspect.append(float(z["aspect"]))
            clips.append(r["id"])
        np.savez(OUT / f"prep/windows_{part}.npz", windows=np.asarray(W, np.float32), clip_index=np.asarray(clip_index, np.int32),
                 observer=np.asarray(observer), start=np.asarray(start, np.int32), aspect=np.asarray(aspect, np.float32),
                 clips=np.asarray(clips), dataset_id=np.zeros(len(W), np.int8))
        print(json.dumps({"partition": part, "readings": len(sel), "windows": len(W)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("readings", "features", "gaze", "windows"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    {"readings": readings_table, "features": features, "windows": windows}.get(a.stage, lambda: gaze(a.shard, a.shards))()


if __name__ == "__main__":
    main()
