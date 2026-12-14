#!/usr/bin/env python3
"""Figures of the chest X-ray gaze paper (fig) from the saved results; no model is run.

  lead.pdf    S0 eye-voice lead: P(tau) of gaze inside the finding's ellipse vs the random-word null
  groups.pdf  per finding group: AUROC gain from gaze (final model NB5L - NA5) on the REFLACX test split and on EGD-CXR
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "fig"
# no top/right spines, no grid, blue = ours, red = contrast, neutral gray = baseline, vector PDF with embedded fonts.
# Pairs checked (OKLab x100 under protan/deutan/tritan): blue-red >= 15.7, blue-gray >= 14.7, red-gray 7.4 (deutan;
# red and gray always also differ in line style).
INK, MUTED = "#272727", "#4D4D4D"
BLUE, ORANGE, GRAY = "#0F4D92", "#B64342", "#767676"  # ORANGE keeps its name: the contrast colour (red_strong)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
NAMES = {"atelecta": "atelectasis", "consolidat": "consolidation", "effusion": "effusion", "pleural": "pleural",
         "edema": "edema", "cardiomegaly|cardiac|heart": "cardiac", "pneumothora": "pneumothorax", "nodul": "nodule",
         "ground|glass": "ground-glass", "opacit": "opacity", "emphysem|hyperinfla|hyperexpan": "emphysema",
         "fibro|interstitial|reticul": "fibrosis/interstitial", "fractur": "fracture", "bronch|airway": "bronchi/airway",
         "mediastin": "mediastinum", "hil": "hilum"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK, labelsize=7, width=0.8, length=2.5)


def lead():
    a = json.loads((ROOT / "artifacts/cxr_gaze/s16/lead_dedup.json").read_text())["union"]  # s16 E1: one event per mention
    tau, p, p0 = (np.asarray(a["curve"][k]) for k in ("tau_s", "P", "P_null"))
    fig, ax = plt.subplots(figsize=(4.6, 2.1))
    style(ax)
    ax.plot(tau, p, color=BLUE, lw=1.6, label="gaze before the finding is named")
    ax.plot(tau, p0, color=GRAY, lw=1.2, ls="--", label="null: random word of the same reading")
    ax.fill_between(tau, p0, p, where=p > p0, color=BLUE, alpha=0.12, lw=0)
    ts = a["tau_star_s"]
    ax.axvline(ts, color=MUTED, lw=0.6, ls=":")
    ax.annotate(f"peak {ts:.1f} s before naming\n{a['P_tau_star']:.2f} vs {a['Pnull_tau_star']:.2f}",
                xy=(ts, a["P_tau_star"]), xytext=(-1.9, 0.30), fontsize=6.5, color=INK,
                va="bottom", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xlim(tau.min(), tau.max())
    ax.set_xlabel(r"$\tau$: time before the first mention (s)   [$\tau<0$: after]", fontsize=7, color=INK)
    ax.set_ylabel("share of mentions with\ngaze in the finding", fontsize=7, color=INK)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", labelcolor=INK)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "lead.pdf")
    fig.savefig(OUT / "lead.png", dpi=200)


def lead_band(out=ROOT / "fig"):
    """Fig. 2: lead curve with pointwise 95% patient-bootstrap bands (artifacts/cxr_gaze/s16/lead_band.json)"""
    a = json.loads((ROOT / "artifacts/cxr_gaze/s16/lead_band.json").read_text())
    ref = json.loads((ROOT / "artifacts/cxr_gaze/s16/lead_dedup.json").read_text())["union"]
    tau = np.asarray(a["tau_s"])
    p, plo, phi, p0, p0lo, p0hi = (np.asarray(a[k]) for k in ("P", "P_lo", "P_hi", "P_null", "P_null_lo", "P_null_hi"))
    fig, ax = plt.subplots(figsize=(4.6, 2.1))
    style(ax)
    ax.fill_between(tau, plo, phi, color=BLUE, alpha=0.22, lw=0)
    ax.fill_between(tau, p0lo, p0hi, color=GRAY, alpha=0.25, lw=0)
    ax.plot(tau, p, color=BLUE, lw=1.6, label="gaze before the finding is named")
    ax.plot(tau, p0, color=GRAY, lw=1.2, ls="--", label="null: random word of the same reading")
    ts = ref["tau_star_s"]
    ax.axvline(ts, color=MUTED, lw=0.6, ls=":")
    ax.annotate(f"peak {ts:.1f} s before naming\n{ref['P_tau_star']:.2f} vs {ref['Pnull_tau_star']:.2f}",
                xy=(ts, ref["P_tau_star"]), xytext=(-1.9, 0.30), fontsize=6.5, color=INK,
                va="bottom", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xlim(tau.max(), tau.min())  # time runs left to right: before naming on the left
    ax.set_ylim(top=0.6)  # room for the legend above the curve
    ax.set_xlabel(r"$\tau$: time before the first mention (s), time runs left to right   [$\tau<0$: after]",
                  fontsize=7, color=INK)
    ax.set_ylabel("share of mentions with\ngaze in the finding", fontsize=7, color=INK)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", labelcolor=INK)
    fig.tight_layout(pad=0.3)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "lead.pdf")
    fig.savefig(out / "lead.png", dpi=200)


def groups():
    import importlib.util
    spec = importlib.util.spec_from_file_location("s2", ROOT / "scripts/cxr_gaze_s2.py")
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)
    G = s2.groups()
    r = json.loads((ROOT / "artifacts/cxr_gaze/test/report.json").read_text())
    pos_egd = r["egd_cxr"]["positives"]

    def per_group(st):  # final model NB5L (s6_lag_v1.json) minus its no-gaze model NA5 (s5_v1.json)
        Y = dict(np.load(ROOT / f"artifacts/cxr_gaze/test/rows_{st}.npz"))["y"][:, G]
        pb = np.load(ROOT / f"artifacts/cxr_gaze/s6/pred_{st}_NB5L.npy")
        pa = np.load(ROOT / f"artifacts/cxr_gaze/s5/pred_{st}_NA5.npy")
        return {s2.LEX_NAMES[g]: s2.auroc(Y[:, j], pb[:, j]) - s2.auroc(Y[:, j], pa[:, j]) for j, g in enumerate(G)}
    ref, egd = per_group("reflacx_test"), per_group("egd_cxr")
    order = sorted(ref, key=lambda k: ref[k])
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=MUTED, lw=0.7)
    for i, k in enumerate(order):
        ax.plot([ref[k], egd[k]], [i, i], color="#CFCECE", lw=1.0, zorder=1)
    ax.scatter([ref[k] for k in order], y, s=18, color=BLUE, marker="o", zorder=3, label="REFLACX test",
               edgecolors="white", linewidths=0.6)
    ax.scatter([egd[k] for k in order], y, s=18, color=ORANGE, marker="s", zorder=3, label="EGD-CXR (external)",
               edgecolors="white", linewidths=0.6)
    labels = [NAMES[k] + (f" (n={pos_egd[k]} in EGD)" if pos_egd[k] < 50 else "") for k in order]
    ax.set_yticks(y, labels, fontsize=6.5, color=INK)
    ax.set_xlabel("AUROC gain from gaze (with gaze $-$ without)", fontsize=7, color=INK)
    ax.legend(frameon=False, fontsize=6.5, loc="center right", labelcolor=INK)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "groups.pdf")
    fig.savefig(OUT / "groups.png", dpi=200)


def example(rid="P300R488944", group="pneumothora"):
    """illustrative dev example (selected: the dev reading/group with the largest with-minus-without-gaze probability
    gap 1-2 s before a mention; not representative): gaze of the last 4 s on the image and P(group named in 2 s)"""
    import csv
    import importlib.util
    from PIL import Image
    spec = importlib.util.spec_from_file_location("s2", ROOT / "scripts/cxr_gaze_s2.py")
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)
    G = s2.groups()
    j = [s2.LEX_NAMES[g] for g in G].index(group)
    shown = NAMES.get(group, group)
    d = dict(np.load(ROOT / "artifacts/cxr_gaze/s2/rows_dev.npz"))
    m = np.flatnonzero(d["reading"] == rid)
    nb = np.mean([np.load(ROOT / f"artifacts/cxr_gaze/s5/NB5L/s{k}/dev.npy") for k in range(3)], 0)[m, j]  # final model
    na = np.mean([np.load(ROOT / f"artifacts/cxr_gaze/s5/NA5/s{k}/dev.npy") for k in range(3)], 0)[m, j]
    t = d["t"][m]
    words = list(csv.DictReader(open(s2.DATA / rid / "timestamps_transcription.csv")))
    hits = [float(w["timestamp_start_word"]) for w in words if group in w["word"].lower()]
    far = m[(d["y2"][m, G[j]] == 1) & (d["y1"][m, G[j]] == 0)]
    t0 = float(d["t"][far[-1]])  # last row with the mention 1-2 s ahead
    tm = min(h for h in hits if h > t0)
    r = next(x for x in json.loads((ROOT / "artifacts/cxr_gaze/prep/readings.json").read_text()) if x["id"] == rid)
    img = Image.open(f"{DATA_ROOT}/reflacx-png/{r['dicom']}.png").convert("L")
    z = np.load(ROOT / "artifacts/cxr_gaze/prep/gaze30" / f"{rid}.npz")
    k = np.arange(max(0, int(np.ceil((t0 - 4) * 30))), int(np.floor(t0 * 30)) + 1)
    k = k[z["valid"][k]]
    u = z["xy"][k, 0] / float(z["aspect"]) * r["W"]
    v = z["xy"][k, 1] * r["H"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.8, 2.3), gridspec_kw={"width_ratios": [0.8, 1.6]})
    a1.imshow(img, cmap="gray")
    a1.plot(u, v, color=BLUE, lw=0.8, alpha=0.9)
    a1.scatter(u[-1:], v[-1:], s=14, color=ORANGE, zorder=3, edgecolors="white", linewidths=0.5)
    a1.set_axis_off()
    a1.set_title("gaze, last 4 s before $t$", fontsize=6.5, color=INK)
    style(a2)
    w = (t >= tm - 12) & (t <= tm + 3)
    a2.plot(t[w] - tm, nb[w], color=BLUE, lw=1.4, marker="o", ms=2.5, label="with gaze")
    a2.plot(t[w] - tm, na[w], color=GRAY, lw=1.2, ls="--", marker="s", ms=2.2, label="without gaze")
    a2.axvline(0, color=MUTED, lw=0.7, ls=":")
    a2.axvline(t0 - tm, color=ORANGE, lw=0.8)
    a2.text(t0 - tm - 0.15, 0.97, "$t$", fontsize=7, color=ORANGE, ha="right", va="top")
    a2.text(0.3, 0.80, f'"{shown}"\nspoken', fontsize=6.5, color=INK, va="top")
    a2.set_xlabel("time relative to the word (s)", fontsize=7, color=INK)
    a2.set_ylabel(f"P({shown} named\nwithin 2 s)", fontsize=7, color=INK)
    a2.set_ylim(0, 1)
    a2.legend(frameon=False, fontsize=6.5, loc="center left", labelcolor=INK)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "example.pdf")
    fig.savefig(OUT / "example.png", dpi=200)
    print(json.dumps({"reading": rid, "group": group, "t_row": t0, "t_word": tm}))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["lead"]:
        lead_band()
        print("ok")
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    lead()
    groups()
    example()
    print("ok")
