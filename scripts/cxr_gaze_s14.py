#!/usr/bin/env python3
"""S14 of configs/cxr_gaze/s14_asr_v1.json: real streaming ASR (Whisper large-v3-turbo, LocalAgreement-2) on the
EGD-CXR dictation audio, then the frozen anticipation models on the recognised words.

  asr --shard i --nshard n   streaming + offline recognition of the EGD-CXR readings (GPU)   -> s14/asr/<rid>.json
  asrsum                     clock check, WER, group-word recall/precision, emission latency (CPU) -> s14/asr_summary.json
  eval                       frozen + word-end-retrained NA5/NB5L on ASR words, strict gaze (GPU)  -> s14/asr_eval.json
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import argparse
import csv
import difflib
import importlib.util
import json
import re
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = "configs/cxr_gaze/s14_asr_v1.json"
WHISPER = (MODEL_ROOT / "openai__whisper-large-v3-turbo")
AUDIO = (DATA_ROOT / "egd-cxr/physionet/1.0.0/audio_segmentation_transcripts")
STEP, TRIM, SR = 1.0, 25.0, 16000


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s12 = load("s12", "cxr_gaze_s12.py")
s11, s2, s5, te = s12.s11, s12.s2, s12.s5, s12.te
G, NSP, NW = s12.G, s12.NSP, s12.NW
OUT = s2.OUT / "s14"
ST = "egd_cxr"


def readings():
    return [r for r in json.loads((te.T / "readings.json").read_text()) if r["set"] == ST]


def norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def read_audio(dicom):
    from scipy.signal import resample_poly
    w = wave.open(str(AUDIO / dicom / "audio.wav"))
    sr, ch, n, sw = w.getframerate(), w.getnchannels(), w.getnframes(), w.getsampwidth()
    x = np.frombuffer(w.readframes(n), {2: np.int16, 4: np.int32}[sw]).astype(np.float32)
    x = x.reshape(-1, ch).mean(1) / float(2 ** (8 * sw - 1))
    g = np.gcd(sr, SR)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


# ------------------------------------------------------------------ recognition

def dtw_fast(matrix):
    """transformers' _dynamic_time_warping (same recursion, tie-breaking and backtrace), vectorised over
    anti-diagonals instead of a Python double loop (word timestamps were ~1.2 s per call)"""
    n, m = matrix.shape
    cost = np.full((n + 1, m + 1), np.inf, np.float32)
    trace = -np.ones((n + 1, m + 1), np.float32)
    cost[0, 0] = 0
    for k in range(2, n + m + 1):          # i + j = k, 1 <= i <= n, 1 <= j <= m
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        c0, c1, c2 = cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]
        t = np.where((c0 < c1) & (c0 < c2), 0, np.where((c1 < c0) & (c1 < c2), 1, 2))
        c = np.where(t == 0, c0, np.where(t == 1, c1, c2))
        cost[i, j] = matrix[i - 1, j - 1] + c
        trace[i, j] = t
    i, j = n, m
    trace[0, :] = 2
    trace[:, 0] = 1
    ti, tj = [], []
    while i > 0 or j > 0:
        ti.append(i - 1); tj.append(j - 1)
        if trace[i, j] == 0:
            i -= 1; j -= 1
        elif trace[i, j] == 1:
            i -= 1
        elif trace[i, j] == 2:
            j -= 1
        else:
            raise RuntimeError("dtw backtrace")
    return np.array(ti)[::-1], np.array(tj)[::-1]


def make_pipe():
    import torch
    from transformers import pipeline
    import transformers.models.whisper.generation_whisper as gw
    gw._dynamic_time_warping = dtw_fast
    # transformers 4.46 copies every attention map and KV cache to the CPU after word timestamps are extracted
    # (~1.1 s per call, unused). Extract the timestamps exactly as the library does, then drop those tensors.
    M = gw.WhisperGenerationMixin
    if not getattr(M, "_s14_patched", False):
        orig = M._postprocess_outputs

        def post(self, seek_outputs, decoder_input_ids, return_token_timestamps, generation_config, is_shortform):
            if isinstance(seek_outputs, torch.Tensor) or not (return_token_timestamps and hasattr(generation_config, "alignment_heads")):
                return orig(self, seek_outputs, decoder_input_ids, return_token_timestamps, generation_config, is_shortform)
            start_idx = decoder_input_ids.shape[-1] if not is_shortform else torch.tensor(0)
            ts = self._extract_token_timestamps(seek_outputs, generation_config.alignment_heads,
                                                num_frames=getattr(generation_config, "num_frames", None),
                                                num_input_ids=decoder_input_ids.shape[-1])
            keep = {k: v for k, v in seek_outputs.items()
                    if k not in ("cross_attentions", "decoder_attentions", "encoder_attentions", "past_key_values")}
            keep["token_timestamps"] = ts[:, start_idx:]
            return orig(self, keep, decoder_input_ids, False, generation_config, is_shortform)
        M._postprocess_outputs = post
        M._s14_patched = True
    return pipeline("automatic-speech-recognition", model=str(WHISPER), torch_dtype=torch.float16, device=0)


def recognise(pipe, x, t0, chunk=False):
    """words [(text, start, end)] of audio x whose first sample is at absolute time t0"""
    if len(x) < SR // 10:
        return []
    kw = {"chunk_length_s": 30} if chunk else {}
    out = pipe({"raw": x, "sampling_rate": SR}, return_timestamps="word",
               generate_kwargs={"language": "english", "task": "transcribe"}, **kw)
    W = []
    for c in out.get("chunks", []):
        s, e = c["timestamp"]
        if s is None:
            continue
        e = s + 0.3 if e is None else e
        if norm(c["text"]):
            W.append((c["text"].strip(), t0 + float(s), t0 + float(e)))
    return W


def stream(pipe, x):
    """LocalAgreement-2 streaming; returns committed words [(text, start, end, emit)] and per-step decode times"""
    import torch
    dur = len(x) / SR
    committed, prev, buf0, dts = [], None, 0.0, []
    now = STEP
    while True:
        last = min(now, dur)
        torch.cuda.synchronize(); a = time.perf_counter()
        hyp = recognise(pipe, x[int(buf0 * SR):int(last * SR)], buf0)
        torch.cuda.synchronize(); dt = time.perf_counter() - a
        dts.append(dt)
        tail = committed[-1][2] if committed else -1.0
        new = [w for w in hyp if w[1] > tail - 0.1]
        if committed and new and norm(new[0][0]) == norm(committed[-1][0]):  # repeated last committed word
            new = new[1:]
        final = last >= dur
        if final:
            commit = new
        elif prev is None:
            commit = []
        else:
            commit = []
            for a_, b_ in zip(new, prev):
                if norm(a_[0]) != norm(b_[0]):
                    break
                commit.append(a_)
        for w in commit:
            committed.append((w[0], w[1], w[2], last + dt))
        prev = new[len(commit):]
        if committed and last - buf0 > TRIM:
            buf0 = max(buf0, committed[-1][2])
        if final:
            break
        now += STEP
    return committed, dts


def asr_stage(shard, nshard):
    pipe = make_pipe()
    (OUT / "asr").mkdir(parents=True, exist_ok=True)
    rs = readings()[shard::nshard]
    for i, r in enumerate(rs):
        path = OUT / "asr" / f"{r['id']}.json"
        if path.exists():
            continue
        x = read_audio(r["dicom"])
        words, dts = stream(pipe, x)
        off = recognise(pipe, x, 0.0, chunk=len(x) > 30 * SR)
        path.write_text(json.dumps({"id": r["id"], "dur": len(x) / SR, "stream": words, "offline": off,
                                    "decode_s": dts}) + "\n")
        print(i, len(rs), r["id"], len(words), round(float(np.mean(dts)), 3), flush=True)


# ------------------------------------------------------------------ summary

def ref_words(r):
    """reference tokens split into words; EGD-CXR tokens are often phrases ('right costophrenic'), whose span is
    shared out in proportion to word length"""
    out = []
    for w in csv.DictReader(open(r["words_csv"])):
        s, e, parts = float(w["timestamp_start_word"]), float(w["timestamp_end_word"]), w["word"].split()
        L = np.cumsum([0] + [len(p) + 1 for p in parts], dtype=float)
        L /= max(L[-1], 1.0)
        out += [(p, s + (e - s) * L[i], s + (e - s) * L[i + 1]) for i, p in enumerate(parts)]
    return out


def align(a, b):
    """index pairs of equal normalised words"""
    sm = difflib.SequenceMatcher(None, [norm(w[0]) for w in a], [norm(w[0]) for w in b], autojunk=False)
    return [(m.a + k, m.b + k) for m in sm.get_matching_blocks() for k in range(m.size)]


def wer(ref, hyp):
    r, h = [norm(w[0]) for w in ref if norm(w[0])], [norm(w[0]) for w in hyp if norm(w[0])]
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        nd = np.empty_like(d); nd[0] = i
        for j in range(1, len(h) + 1):
            nd[j] = min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (r[i - 1] != h[j - 1]))
        d = nd
    return int(d[-1]), len(r)


def gtag(words):
    lex = s2.Dictation.LEX
    return np.array([[bool(lex[g].search(w[0].lower())) for g in G] for w in words], bool).reshape(len(words), len(G))


def asrsum_stage():
    offs, lat, E, N, tp, fp, fn, dts, missing = [], [], 0, 0, 0, 0, 0, [], []
    for r in readings():
        p = OUT / "asr" / f"{r['id']}.json"
        if not p.exists():
            missing.append(r["id"]); continue
        z = json.loads(p.read_text())
        ref, hyp, off = ref_words(r), [tuple(w) for w in z["stream"]], [tuple(w) for w in z["offline"]]
        offs += [off[i][1] - ref[j][1] for i, j in align(off, ref)]
        lat += [hyp[i][3] - ref[j][2] for i, j in align(hyp, ref)]
        e, n = wer(ref, hyp); E += e; N += n
        gr, gh = gtag(ref), gtag(hyp)  # bag-of-groups per reading
        cr, ch = gr.sum(0), gh.sum(0)
        tp += int(np.minimum(cr, ch).sum()); fp += int(np.maximum(0, ch - cr).sum()); fn += int(np.maximum(0, cr - ch).sum())
        dts += z["decode_s"]
    res = {"config": CFG, "readings_missing": len(missing),
           "clock_offset_offline_minus_ref_start_s": {"median": float(np.median(offs)), "iqr": [float(x) for x in np.percentile(offs, [25, 75])], "n": len(offs)},
           "clock_check_pass": bool(abs(np.median(offs)) < 0.1),
           "stream_wer": E / max(N, 1), "ref_words": N,
           "group_words": {"recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)},
           "emission_latency_s": {"median": float(np.median(lat)), "p10": float(np.percentile(lat, 10)), "p90": float(np.percentile(lat, 90)), "n": len(lat)},
           "decode_s": {"median": float(np.median(dts)), "p95": float(np.percentile(dts, 95))}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "asr_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ evaluation

def asr_words(rid):
    return json.loads((OUT / "asr" / f"{rid}.json").read_text())["stream"]


def ref_as_asr(rid):
    """reference tokens as if emitted at their end (self-check: must reproduce s12 'end+0')"""
    r = {x["id"]: x for x in readings()}[rid]
    return [[w["word"], float(w["timestamp_start_word"]), float(w["timestamp_end_word"]), float(w["timestamp_end_word"])]
            for w in csv.DictReader(open(r["words_csv"]))]


def asr_inputs(d, tnet, tok, source=asr_words):
    """s12.textside for ASR words: available when emitted, ages from ASR starts; VAD from the reference at t"""
    voc = s11.vocab()
    rd = {r["id"]: r for r in readings()}
    N = len(d["t"])
    dstate = np.zeros((N, d["dstate"].shape[1]), np.float32)
    w_arr = np.zeros((N, NW), np.int32)
    wage_arr = np.zeros((N, NW), np.float16)
    keys, words_by_rid = [None] * N, {}
    LEX, SP = s2.Dictation.LEX, s2.Dictation.SP
    for rid in np.unique(d["reading"]):
        ri = np.flatnonzero(d["reading"] == rid)
        H = source(rid)
        wlist = [w[0] for w in H]
        words_by_rid[rid] = wlist
        hs = np.array([w[1] for w in H], float)
        tags = np.array([[bool(p.search(w.lower())) for p in SP + LEX] for w in wlist], np.float32).reshape(len(wlist), len(SP) + len(LEX))
        a = np.maximum.accumulate(np.array([w[3] for w in H], float)) if H else np.zeros(0)
        t = d["t"][ri]
        k = np.searchsorted(a, t, side="right")
        ds = s2.Dictation(rid, rd[rid]["words_csv"])(t)
        avail = np.arange(len(a))[None] < k[:, None]
        ds[:, 2] = np.log1p(k)
        recent = (avail & (a[None] > t[:, None] - 3)).astype(np.float32)  # as s12: recency by availability time
        ds[:, 3:] = recent @ tags if len(wlist) else 0.0
        so_far = ((avail.astype(np.float32) @ tags[:, NSP:]) > 0).astype(np.float32) if len(wlist) else np.zeros((len(t), len(LEX)), np.float32)
        dstate[ri] = np.concatenate([ds, so_far], 1)
        wids = np.array([voc.get(s2.norm_word(w), 1) for w in wlist], np.int32)
        for row_i, kk, tt in zip(ri, k, t):
            keys[row_i] = (rid, int(kk))
            lo = max(0, kk - NW)
            m = kk - lo
            if m:
                w_arr[row_i, NW - m:] = wids[lo:kk]
                wage_arr[row_i, NW - m:] = np.log1p(np.maximum(0.0, tt - hs[lo:kk]))
    rtok, rpad, prior = s5.prefix_features(tnet, tok, words_by_rid, keys)
    e = dict(d)
    e.update(dstate=dstate, words=w_arr, wage=wage_arr, rtok=rtok, rpad=rpad, prior=prior)
    return e


def eval_stage():
    import torch
    tnet, tok = s11.textnet()
    path = OUT / "inputs_egd_cxr_asr_strict_gaze.npz"
    if path.exists():
        e = dict(np.load(path))
    else:
        _, gpath = s12.test_paths()
        e = s12.regaze(asr_inputs(s11.test_rows(ST), tnet, tok), gpath, s12.strict_newest)
        np.savez(path, **e)
    feats = torch.from_numpy(np.load(te.T / f"feats_rad_{ST}.npy")).cuda()
    res = {"config": CFG, "condition": "streaming Whisper words (emission <= t), strict gaze", "models": {}}
    for tag, root in (("frozen", None), ("retrained_word_end", s12.AV / "s5")):
        P = {m: s11.predict(m, e, feats, root) for m in ("NA5", "NB5L")}
        for m, p in P.items():
            np.save(OUT / f"pred_asr_{tag}_{m}.npy", p)
        res["models"][tag] = s11.compare(e["y"][:, G], P, e["subject"])
        s11.show(f"{ST} ASR {tag}", res["models"][tag])
    (OUT / "asr_eval.json").write_text(json.dumps(res, indent=1) + "\n")


def selfcheck_stage():
    tnet, tok = s11.textnet()
    _, gpath = s12.test_paths()
    e = s12.regaze(asr_inputs(s11.test_rows(ST), tnet, tok, ref_as_asr), gpath, s12.strict_newest)
    ref = dict(np.load(s12.OUT / "inputs_egd_cxr_end_0_strict_gaze.npz"))
    for k in ("dstate", "words", "wage", "uv", "gvalid", "shown", "rpad", "rtok", "prior"):
        a_, b_ = e[k].astype(np.float32), ref[k].astype(np.float32)
        print(k, "max |diff|", float(np.abs(a_ - b_).max()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("asr", "asrsum", "eval", "selfcheck"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    if a.stage == "asr":
        asr_stage(a.shard, a.nshard)
    elif a.stage == "asrsum":
        asrsum_stage()
    elif a.stage == "eval":
        eval_stage()
    else:
        selfcheck_stage()
