#!/usr/bin/env python3
"""Chest X-ray where-fields F0 (image, displayed window, time) and F1 (+ dictation so far) for S1
(configs/cxr_gaze/s1_v1.json, fields). Fit/dev readings only.

  train  --field F0|F1   NLL of the 30-Hz gaze cells (every third valid bin) of the fit readings; best dev epoch kept
                         -> artifacts/cxr_gaze/fields/<F>/model.pt, log.jsonl, run.json
  export --field F       per window of fit and dev: 5 causal maps at anchor - 1 .. anchor s
                         -> artifacts/cxr_gaze/fields/<F>/maps_{fit,dev}.npz (maps [N,5,1024] f16, times [N,5])
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import argparse
import csv
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = (DATA_ROOT / "reflacx_gaze/1.0.0/main_data")
OUT = ROOT / "artifacts/cxr_gaze"
S0 = ROOT / "configs/lexicon.json"
GRID, RATE, HISTORY, FLOOR = 32, 30, 30, 1e-6
SPATIAL = ["left", "right", "upper", r"lower|base|basal|basilar", r"apex|apical", r"heart|cardiac", "mediastin", "hil",
           r"costophrenic|angle", "lung"]
MAP_OFFSETS = np.array([-1.0, -0.75, -0.5, -0.25, 0.0])


class Dictation:
    """d(t) of s1_v1.json: speaking, time since the last word (clipped 5 s), log(1 + words so far), counts of the spatial
    terms and of the lexicon groups over words started in (t - 3 s, t]."""
    LEX = [re.compile(k) for k in json.loads(S0.read_text())["lexicon"] if k != "note"]
    SP = [re.compile(s) for s in SPATIAL]
    DIM = 3 + len(SPATIAL) + len(LEX)

    def __init__(self, rid, path=None):
        """path: a timestamps_transcription.csv elsewhere (test sets, configs/cxr_gaze/test_v1.json)"""
        W = list(csv.DictReader(open(path or DATA / rid / "timestamps_transcription.csv")))
        self.s = np.array([float(w["timestamp_start_word"]) for w in W])
        self.e = np.array([float(w["timestamp_end_word"]) for w in W])
        words = [w["word"].lower() for w in W]
        self.tags = np.array([[bool(p.search(w)) for p in self.SP + self.LEX] for w in words], np.float32).reshape(
            len(words), len(self.SP) + len(self.LEX))

    def __call__(self, t):
        t = np.asarray(t, float)
        out = np.zeros((len(t), self.DIM), np.float32)
        if not len(self.s):
            out[:, 1] = 5.0
            return out
        out[:, 0] = ((self.s[None] <= t[:, None]) & (t[:, None] < self.e[None])).any(1)
        ended = np.where(self.e[None] <= t[:, None], self.e[None], -np.inf).max(1)
        out[:, 1] = np.minimum(5.0, t - ended)
        out[:, 2] = np.log1p((self.s[None] <= t[:, None]).sum(1))
        recent = ((self.s[None] > t[:, None] - 3) & (self.s[None] <= t[:, None])).astype(np.float32)
        out[:, 3:] = recent @ self.tags
        return out


def shown_mask(shown):
    """[N,4] normalised (x0, y0, x1, y1) -> [N,1,GRID,GRID] cells whose centre is displayed."""
    c = (np.arange(GRID) + 0.5) / GRID
    inx = (c[None] >= shown[:, 0:1]) & (c[None] <= shown[:, 2:3])
    iny = (c[None] >= shown[:, 1:2]) & (c[None] <= shown[:, 3:4])
    return (iny[:, :, None] & inx[:, None, :]).astype(np.float32)[:, None]


class Field(nn.Module):
    def __init__(self, dictation):
        super().__init__()
        self.feat = nn.Conv2d(384, 64, 3, padding=1)
        self.mask = nn.Conv2d(1, 64, 3, padding=1, bias=False)
        self.time = nn.Parameter(torch.zeros(64))
        self.out = nn.Conv2d(64, 1, 1)
        self.dictation = dictation
        if dictation:
            self.film = nn.Linear(Dictation.DIM, 128)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, feat_h, mask, logt, d=None):
        """feat_h [64,G,G] = self.feat(features) of the reading; mask [N,1,G,G]; logt [N]; d [N,DIM] -> log p [N,G*G]."""
        h = feat_h[None] + self.mask(mask) + logt[:, None, None, None] * self.time[None, :, None, None]
        h = nn.functional.gelu(h)
        if self.dictation:
            g, b = self.film(d).chunk(2, -1)
            h = h * (1 + g[:, :, None, None]) + b[:, :, None, None]
        logits = self.out(h).flatten(1)
        p = torch.softmax(logits, -1) * (1 - GRID * GRID * FLOOR) + FLOOR
        return p.log()


def reading_data(r, stride=3):
    z = np.load(OUT / "prep/gaze30" / f"{r['id']}.npz")
    k = np.flatnonzero(z["valid"])[::stride]
    xy = z["xy"][k]
    u = np.clip((xy[:, 0] / float(z["aspect"]) * GRID).astype(int), 0, GRID - 1)
    v = np.clip((xy[:, 1] * GRID).astype(int), 0, GRID - 1)
    return {"t": k / RATE, "cell": v * GRID + u, "shown": z["shown"][k], "allshown": z["shown"]}


def load_features(dicom, device):
    return torch.from_numpy(np.load(OUT / "features" / f"{dicom}.npy").astype(np.float32)).to(device)


def nll_of(model, r, rd, device, dict_cache):
    feat = load_features(r["dicom"], device)
    fh = model.feat(feat[None])[0]
    mask = torch.from_numpy(shown_mask(rd["shown"])).to(device)
    logt = torch.from_numpy(np.log1p(rd["t"]).astype(np.float32)).to(device)
    d = torch.from_numpy(dict_cache(rd["t"])).to(device) if model.dictation else None
    logp = model(fh, mask, logt, d)
    cell = torch.from_numpy(rd["cell"]).to(device)
    return -logp.gather(1, cell[:, None])[:, 0]


def train(field):
    torch.manual_seed(0)
    device = torch.device("cuda")
    rows = json.loads((OUT / "prep/readings.json").read_text())
    fit = [r for r in rows if r["partition"] == "fit"]
    dev = [r for r in rows if r["partition"] == "dev"]
    cache = {r["id"]: (reading_data(r), Dictation(r["id"])) for r in rows}
    model = Field(field == "F1").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    out = OUT / "fields" / field
    out.mkdir(parents=True, exist_ok=False)
    best, rng = math.inf, np.random.default_rng(0)
    log = open(out / "log.jsonl", "w")

    def dev_nll():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for r in dev:
                rd, dc = cache[r["id"]]
                if len(rd["t"]):
                    l = nll_of(model, r, rd, device, dc)
                    tot, n = tot + float(l.sum()), n + len(l)
        model.train()
        return tot / n
    started = time.monotonic()
    for epoch in range(1, 21):
        order = rng.permutation(len(fit))
        total, count = 0.0, 0
        for i in range(0, len(order), 8):
            losses = []
            for j in order[i:i + 8]:
                r = fit[j]
                rd, dc = cache[r["id"]]
                if len(rd["t"]):
                    losses.append(nll_of(model, r, rd, device, dc))
            if not losses:
                continue
            loss = torch.cat(losses).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, count = total + float(loss) * sum(len(l) for l in losses), count + sum(len(l) for l in losses)
        d = dev_nll()
        rec = {"epoch": epoch, "fit_nll": total / count, "dev_nll": d, "uniform": math.log(GRID * GRID),
               "s": round(time.monotonic() - started)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if d < best:
            best = d
            torch.save(model.state_dict(), out / "model.pt")
            (out / "run.json").write_text(json.dumps({"field": field, "best_epoch": epoch, "dev_nll": d,
                                                      "config": "configs/cxr_gaze/s1_v1.json"}) + "\n")


def export(field):
    device = torch.device("cuda")
    rows = {r["id"]: r for r in json.loads((OUT / "prep/readings.json").read_text())}
    model = Field(field == "F1").to(device)
    model.load_state_dict(torch.load(OUT / "fields" / field / "model.pt", map_location=device, weights_only=True))
    model.eval()
    for part in ("fit", "dev"):
        w = np.load(OUT / f"prep/windows_{part}.npz")
        observer, start = w["observer"], w["start"]
        maps = np.zeros((len(start), len(MAP_OFFSETS), GRID * GRID), np.float16)
        times = np.zeros((len(start), len(MAP_OFFSETS)), np.float32)
        with torch.no_grad():
            for rid in np.unique(observer):
                idx = np.flatnonzero(observer == rid)
                r = rows[str(rid)]
                z = np.load(OUT / "prep/gaze30" / f"{rid}.npz")
                t = ((start[idx] + HISTORY - 1) / RATE)[:, None] + MAP_OFFSETS[None]
                times[idx] = t
                tf = t.reshape(-1)
                b = np.clip(np.round(tf * RATE).astype(int), 0, len(z["shown"]) - 1)
                feat = load_features(r["dicom"], device)
                fh = model.feat(feat[None])[0]
                mask = torch.from_numpy(shown_mask(z["shown"][b])).to(device)
                logt = torch.from_numpy(np.log1p(np.maximum(tf, 0)).astype(np.float32)).to(device)
                d = torch.from_numpy(Dictation(str(rid))(tf)).to(device) if model.dictation else None
                p = model(fh, mask, logt, d).exp().cpu().numpy()
                maps[idx] = p.reshape(len(idx), len(MAP_OFFSETS), -1).astype(np.float16)
        np.savez(OUT / "fields" / field / f"maps_{part}.npz", maps=maps, times=times)
        print(json.dumps({"field": field, "partition": part, "windows": len(start)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "export"))
    ap.add_argument("--field", choices=("F0", "F1"), required=True)
    a = ap.parse_args()
    (train if a.stage == "train" else export)(a.field)


if __name__ == "__main__":
    main()
