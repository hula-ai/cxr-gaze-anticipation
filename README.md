# Eyes Ahead of the Report: Radiologist Gaze Anticipates the Next Dictated Finding in Chest X-ray Reading

Tuan-Anh Le, Anh Mai Vu, Carol C. Wu, Ngan Le, Hien Van Nguyen

Code for the paper (preprint: arXiv link to be added).

Scripts behind every number of the paper. Data are the public PhysioNet releases
REFLACX 1.0.0, MIMIC-CXR(-JPG) and EGD-CXR 1.0.0 (credentialed access); nothing derived from them is included.

Setup: Python 3.10, PyTorch 2, transformers 4.45, scikit-learn, numpy, matplotlib. Set `DATA_ROOT`, `MODEL_ROOT`
(Hugging Face snapshots: microsoft/rad-dino, UCSD-VA-health/RadBERT-RoBERTa-4m, facebook/dinov2-small at revision
ed25f3a, openai/whisper-large-v3-turbo, Qwen/Qwen2.5-1.5B) and `TOOLS_ROOT` (official RadGazeIntent code, pydicom).
`export PYTHONPATH=scripts:src`.

Each script lists its stages in its docstring (configuration file names there refer to internal protocol files that
are not part of this release); results go to `artifacts/cxr_gaze/`. `configs/lexicon.json` holds the
finding-group expressions (Table 1) and `configs/label_map.json` the group-to-REFLACX-label map used for the ellipse check.
Order: `cxr_gaze_prep.py` (readings, gaze, features) -> `cxr_gaze_s0.py` (eye-voice lead) -> `cxr_gaze_s1b.py`,
`cxr_gaze_s2.py`, `cxr_gaze_s3.py`, `cxr_gaze_s5.py`, `cxr_gaze_s6.py` (models) -> `cxr_gaze_test.py` (test rows and
evaluation) -> `cxr_gaze_s7.py` ... `cxr_gaze_s23.py` (controls, baselines, streaming ASR, laterality, usable
information) -> `cxr_gaze_lead_band.py`, `cxr_gaze_figures.py` (figures).

Splits: a REFLACX reading is development iff int(sha1(subject_id), 16) % 5 == 0; the inner selection split of the
fit patients is int(sha1(subject_id + ":s2inner"), 16) % 10 == 0. Bootstrap: 2,000 patient resamples, seed 20261123.

License: MIT (see `LICENSE`). The data are not covered by this licence; they remain under their PhysioNet licences.
