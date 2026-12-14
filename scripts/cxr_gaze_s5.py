#!/usr/bin/env python3
"""S5 of configs/cxr_gaze/s5_v1.json.

W1: a text prior trained on the MIMIC-CXR report corpus; NA5/NB5 = S3 model with its states and logits.
W2: latency per step, and anticipation time before each mention.

  extract  --zip Z --out O   scene graphs -> FINDINGS/IMPRESSION sentences per study (stdlib only)
  corpus                     subject exclusion, words, K, held-out split        -> s5/corpus.jsonl.gz, s5/corpus.json
  tune                       RadBERT, causal mask, 16-way head on report prefixes -> s5/textmodel/{model.pt,log.jsonl}
  textfeat                   tuned states + prior logits per row (fit, dev, test sets) -> s5/text_<part>.npz
  train via scripts/cxr_gaze_s2.py train --variant NA5|NB5 --seed S             -> s5/<variant>/s<S>/
  score                      frozen NA5/NB5 on REFLACX test and EGD-CXR         -> s5/pred_<set>_<variant>.npy
  report                     W1 tables                                          -> s5/report.json
  latency                    W2 time per step (NB3, NB5)                         -> s5/latency.json
  anticipation               W2 anticipation time before mentions                -> s5/anticipation.json
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
S5 = ROOT / "artifacts/cxr_gaze/s5"
NTOK, NHEAD = 254, 16
WORD = re.compile(r"\w+|[^\w\s]")
SECTIONS = ("FINDINGS", "IMPRESSION")


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def extract(zip_path, out):
    """MIMIC-Ext-CXR-QBA scene_data.zip -> one JSON line per study with its FINDINGS/IMPRESSION sentences in order"""
    z = zipfile.ZipFile(zip_path)
    n = 0
    with gzip.open(out, "wt") as f:
        for name in z.namelist():
            if not name.endswith(".scene_graph.json"):
                continue
            d = json.loads(z.read(name))
            sents = sorted(d.get("sentences", {}).values(), key=lambda v: int(re.sub(r"\D", "", v["sent_id"]) or 0))
            keep = [[v.get("section_type") or v.get("section"), v["sentence"]] for v in sents
                    if (v.get("section_type") or v.get("section")) in SECTIONS]
            if keep:
                f.write(json.dumps({"subject": d["patient_id"].lstrip("p"), "study": d["study_id"], "sentences": keep}) + "\n")
                n += 1
    print(json.dumps({"studies": n}))


def held_out(subject):
    return int(hashlib.sha1((subject + ":s5val").encode()).hexdigest(), 16) % 50 == 0


def corpus():
    import csv
    import numpy as np
    s2, te = load("s2", "cxr_gaze_s2.py"), load("te", "cxr_gaze_test.py")
    excl = {s.lstrip("p") for s in te.reflacx_subjects()}
    excl |= {m["patient_id"].lstrip("p") for m in csv.DictReader(open(te.EGD / "master_sheet.csv"))}
    # K: mean number of words starting in (t, t + 2 s] over the S2 fit rows
    fit = s2.load_rows("fit")
    counts = []
    for rid in np.unique(fit["reading"]):
        s = np.array([float(w["timestamp_start_word"]) for w in csv.DictReader(open(s2.DATA / rid / "timestamps_transcription.csv"))])
        t = fit["t"][fit["reading"] == rid]
        counts.append(((s[None] > t[:, None]) & (s[None] <= t[:, None] + 2)).sum(1))
    K = int(round(float(np.concatenate(counts).mean())))
    kept = dropped = held = 0
    with gzip.open(S5 / "corpus_raw.jsonl.gz", "rt") as f, gzip.open(S5 / "corpus.jsonl.gz", "wt") as g:
        for line in f:
            d = json.loads(line)
            if d["subject"] in excl:
                dropped += 1
                continue
            words = WORD.findall(" ".join(s for _, s in d["sentences"]).lower())
            if not words:
                continue
            v = held_out(d["subject"])
            held += v
            kept += 1
            g.write(json.dumps({"subject": d["subject"], "val": v, "words": words}) + "\n")
    info = {"K": K, "fit_rows": int(sum(map(len, counts))), "reports_kept": kept, "reports_held_out": held,
            "reports_dropped_overlap": dropped, "excluded_subjects": len(excl)}
    (S5 / "corpus.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))


def tokenizer():
    from transformers import RobertaTokenizerFast
    return RobertaTokenizerFast.from_pretrained(load("s3", "cxr_gaze_s3.py").MODELS / "UCSD-VA-health__RadBERT-RoBERTa-4m",
                                                add_prefix_space=True)


def textmodel():
    """RadBERT-RoBERTa-4m with a causal mask (config.is_decoder) + a 16-way head"""
    import torch
    from torch import nn
    from transformers import RobertaConfig, RobertaModel
    s3 = load("s3", "cxr_gaze_s3.py")
    d = s3.MODELS / "UCSD-VA-health__RadBERT-RoBERTa-4m"
    sd = torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sd = {k[len("roberta."):]: v for k, v in sd.items() if k.startswith("roberta.")}
    cfg = RobertaConfig.from_pretrained(d)
    cfg.is_decoder = True

    class TextPrior(nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = RobertaModel(cfg, add_pooling_layer=False)
            missing, unexpected = self.bert.load_state_dict(sd, strict=False)
            assert not missing and all("position_ids" in u for u in unexpected), (missing, unexpected)
            self.head = nn.Linear(768, NHEAD)

        def forward(self, ids, att):
            h = self.bert(input_ids=ids, attention_mask=att).last_hidden_state
            return h, self.head(h)
    return TextPrior()


def encode(tok, words):
    """<s> + tokens of the words (left-truncated to NTOK), and the index of each word's last token (-1 if cut)"""
    enc = tok(words, is_split_into_words=True, add_special_tokens=False)
    ids, wid = enc["input_ids"], enc.word_ids()
    cut = max(0, len(ids) - NTOK)
    ids, wid = ids[cut:], wid[cut:]
    last = [-1] * len(words)
    for j, w in enumerate(wid):
        last[w] = j + 1  # +1 for <s>
    return [tok.bos_token_id] + ids, last


def tune():
    import numpy as np
    import torch
    s2 = load("s2", "cxr_gaze_s2.py")
    info = json.loads((S5 / "corpus.json").read_text())
    K, G = info["K"], s2.groups()
    LEX = s2.Dictation.LEX
    tok = tokenizer()
    data = {"train": [], "val": []}
    with gzip.open(S5 / "corpus.jsonl.gz", "rt") as f:
        for line in f:
            d = json.loads(line)
            words = d["words"]
            enc = tok(words, is_split_into_words=True, add_special_tokens=False, truncation=True, max_length=NTOK)
            ids, wid = enc["input_ids"], enc.word_ids()
            nw = max(wid) + 1
            tags = np.array([[bool(LEX[g].search(w)) for g in G] for w in words[:nw]], bool)
            cum = np.concatenate([np.zeros((1, len(G)), int), np.cumsum(tags, 0)])
            y = (cum[np.minimum(np.arange(nw) + 1 + K, nw)] - cum[np.arange(nw) + 1]) > 0  # words i+1..i+K
            pos = np.full(nw, -1)
            for j, w in enumerate(wid):
                pos[w] = j + 1
            data["val" if d["val"] else "train"].append((np.array([tok.bos_token_id] + ids, np.int32), pos.astype(np.int32),
                                                         y.astype(np.int8)))
    print(json.dumps({k: len(v) for k, v in data.items()}), flush=True)
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device("cuda")
    net = textmodel().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=0.01)
    bs, epochs = 32, 3
    steps = epochs * (len(data["train"]) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 1000, max(0.0, (steps - s) / max(1, steps - 1000))))
    scaler = torch.cuda.amp.GradScaler()
    out = S5 / "textmodel"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "w")

    def batch(items):
        L = max(len(x[0]) for x in items)
        ids = torch.full((len(items), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(items), L), dtype=torch.long)
        lab = torch.full((len(items), L, len(G)), -1.0)
        for i, (x, pos, y) in enumerate(items):
            ids[i, :len(x)], att[i, :len(x)] = torch.from_numpy(x.astype(np.int64)), 1
            lab[i, torch.from_numpy(pos.astype(np.int64))] = torch.from_numpy(y.astype(np.float32))
        return ids.to(dev), att.to(dev), lab.to(dev)

    def evaluate():
        net.eval()
        P, Y = [], []
        val = sorted(data["val"], key=lambda x: len(x[0]))
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            for i in range(0, len(val), 64):
                ids, att, lab = batch(val[i:i + 64])
                _, logit = net(ids, att)
                m = lab[..., 0] >= 0
                P.append(logit[m].float().cpu().numpy())
                Y.append(lab[m].cpu().numpy())
        net.train()
        P, Y = np.concatenate(P), np.concatenate(Y)
        return float(np.nanmean([s2.auroc(Y[:, j], P[:, j]) for j in range(len(G))]))
    best, step, started = -1.0, 0, time.monotonic()
    rng = np.random.default_rng(0)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(data["train"]))
        # length-bucketed batches: sort chunks of 100 batches by length, then shuffle the batches
        chunks = [sorted(order[i:i + bs * 100], key=lambda k: len(data["train"][k][0])) for i in range(0, len(order), bs * 100)]
        batches = [c[i:i + bs] for c in chunks for i in range(0, len(c), bs) if len(c[i:i + bs]) == bs]
        rng.shuffle(batches)
        tot = 0.0
        for bidx in batches:
            ids, att, lab = batch([data["train"][k] for k in bidx])
            with torch.autocast("cuda", torch.float16):
                _, logit = net(ids, att)
            m = lab[..., 0] >= 0
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit[m].float(), lab[m])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            tot += float(loss)
            if step % 500 == 0:
                print(json.dumps({"epoch": epoch, "step": step, "loss": tot / 500, "s": round(time.monotonic() - started)}), flush=True)
                tot = 0.0
        auc = evaluate()
        rec = {"epoch": epoch, "step": step, "val_macro_auc": auc, "s": round(time.monotonic() - started)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if auc > best:
            best = auc
            torch.save(net.state_dict(), out / "model.pt")
            (out / "run.json").write_text(json.dumps({"best_epoch": epoch, "val_macro_auc": auc, "K": K, "train_reports": len(data["train"]),
                                                      "val_reports": len(data["val"])}, indent=1) + "\n")


def prefix_features(net, tok, words_by_reading, keys):
    """keys [(reading, k words)] -> rtok [n,32,768] f16, rpad [n,32], prior [n,16] f32 (distinct prefixes computed once)"""
    import numpy as np
    import torch
    uniq = sorted(set(keys))
    pos = {k: i for i, k in enumerate(uniq)}
    U = np.zeros((len(uniq), 32, 768), np.float16)
    P = np.ones((len(uniq), 32), bool)
    Q = np.zeros((len(uniq), NHEAD), np.float32)
    with torch.no_grad():
        for i in range(0, len(uniq), 64):
            ids = [encode(tok, [w.lower() for w in words_by_reading[r][:k]])[0] for r, k in uniq[i:i + 64]]
            L = max(map(len, ids))
            inp = torch.full((len(ids), L), tok.pad_token_id)
            att = torch.zeros((len(ids), L), dtype=torch.long)
            for j, x in enumerate(ids):
                inp[j, :len(x)], att[j, :len(x)] = torch.tensor(x), 1
            with torch.autocast("cuda", torch.float16):
                h, logit = net(inp.cuda(), att.cuda())
            h, logit = h.float().cpu().numpy(), logit.float().cpu().numpy()
            for j, x in enumerate(ids):
                m = min(32, len(x))
                U[i + j, 32 - m:] = h[j, len(x) - m:len(x)]
                P[i + j, 32 - m:] = False
                Q[i + j] = logit[j, len(x) - 1]
    idx = np.array([pos[k] for k in keys])
    return U[idx], P[idx], Q[idx]


def reading_words(rows, paths):
    import csv
    import numpy as np
    out = {}
    for rid in np.unique(rows["reading"]):
        W = list(csv.DictReader(open(paths(rid))))
        out[rid] = ([w["word"] for w in W], np.array([float(w["timestamp_start_word"]) for w in W]))
    return out


def textfeat():
    import numpy as np
    import torch
    s2, te = load("s2", "cxr_gaze_s2.py"), load("te", "cxr_gaze_test.py")
    tok = tokenizer()
    net = textmodel().cuda().eval()
    net.load_state_dict(torch.load(S5 / "textmodel/model.pt", map_location="cuda", weights_only=True))
    test_paths = {r["id"]: r["words_csv"] for r in json.loads((te.T / "readings.json").read_text())}
    parts = [(p, s2.load_rows(p), lambda rid: s2.DATA / rid / "timestamps_transcription.csv") for p in ("fit", "dev")]
    parts += [(st, dict(np.load(te.T / f"rows_{st}.npz")), lambda rid: test_paths[rid]) for st in te.SETS]
    for part, rows, paths in parts:
        words = reading_words(rows, paths)
        keys = [(r, int((words[r][1] <= t).sum())) for r, t in zip(rows["reading"], rows["t"])]
        U, P, Q = prefix_features(net, tok, {r: w for r, (w, _) in words.items()}, keys)
        np.savez(S5 / f"text_{part}.npz", rtok=U, rpad=P, prior=Q)
        print(json.dumps({"part": part, "rows": len(keys), "distinct_prefixes": len(set(keys))}), flush=True)


def score():
    import numpy as np
    import torch
    s2, te = load("s2", "cxr_gaze_s2.py"), load("te", "cxr_gaze_test.py")
    vocab = json.loads((s2.S2 / "vocab.json").read_text())
    for st in te.SETS:
        d = dict(np.load(te.T / f"rows_{st}.npz"))
        z = np.load(S5 / f"text_{st}.npz")
        d["rtok"], d["rpad"], d["prior"] = z["rtok"], z["rpad"], z["prior"]
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        for variant in ("NB5", "NA5"):
            keys = ("dstate", "words", "wage", "uv", "gvalid", "shown", "img", "rtok", "rpad", "prior")
            Tn = {k: torch.from_numpy(d[k]).cuda() for k in keys}
            for k in ("wage", "uv", "shown"):
                Tn[k] = Tn[k].float()
            ps = []
            for seed in (0, 1, 2):
                net = s2.make_net(len(vocab) + 2, variant).cuda()
                net.load_state_dict(torch.load(S5 / variant / f"s{seed}/model.pt", map_location="cuda", weights_only=True))
                net.eval()
                out = []
                with torch.no_grad(), torch.autocast("cuda", torch.float16):
                    for i in range(0, len(Tn["img"]), 1024):
                        b = {k: v[i:i + 1024] for k, v in Tn.items()}
                        out.append(torch.sigmoid(net(feats[b["img"].long()].float(), b).float()).cpu().numpy())
                ps.append(np.concatenate(out))
            np.save(S5 / f"pred_{st}_{variant}.npy", np.mean(ps, 0).astype(np.float32))
            print(json.dumps({"set": st, "model": variant}), flush=True)


def sets():
    """{set: (rows, {model: probabilities [n,16]})} for dev, REFLACX test, EGD-CXR (probabilities of the 16 groups)"""
    import numpy as np
    s2, te = load("s2", "cxr_gaze_s2.py"), load("te", "cxr_gaze_test.py")
    G = s2.groups()
    dev = s2.load_rows("dev")
    mean_dev = lambda root, v: np.mean([np.load(root / v / f"s{s}/dev.npy") for s in (0, 1, 2)], 0)
    sig = lambda x: 1 / (1 + np.exp(-x))
    out = {"dev": (dev, {"NA3": mean_dev(S5.parent / "s3", "NA3"), "NB3": mean_dev(S5.parent / "s3", "NB3"),
                         "NA5": mean_dev(S5, "NA5"), "NB5": mean_dev(S5, "NB5"), "NB5L": mean_dev(S5, "NB5L"),
                         "prior": sig(np.load(S5 / "text_dev.npz")["prior"])})}
    for st in te.SETS:
        rows = dict(np.load(te.T / f"rows_{st}.npz"))
        preds = {m: np.load(te.T / f"pred_{st}_{m}.npy")[:, G] if np.load(te.T / f"pred_{st}_{m}.npy").shape[1] != len(G)
                 else np.load(te.T / f"pred_{st}_{m}.npy") for m in ("NA3", "NB3")}
        preds.update({m: np.load(S5 / f"pred_{st}_{m}.npy") for m in ("NA5", "NB5")})
        preds["NB5L"] = np.load(S5.parent / "s6" / f"pred_{st}_NB5L.npy")  # s6_lag_v1.json, the adopted final model
        preds["prior"] = sig(np.load(S5 / f"text_{st}.npz")["prior"])
        out[st] = (rows, preds)
    return out, G


def report():
    import numpy as np
    s2 = load("s2", "cxr_gaze_s2.py")
    data, G = sets()
    res = {}
    for st, (rows, preds) in data.items():
        Y = rows["y"][:, G]
        subj = rows["subject"]
        us = np.unique(subj)
        idx = {s: np.flatnonzero(subj == s) for s in us}
        rng = np.random.default_rng(20261123)
        draws = [np.concatenate([idx[s] for s in us[rng.integers(0, len(us), len(us))]]) for _ in range(2000)]
        macro = lambda P, r=slice(None): float(np.nanmean([s2.auroc(Y[r, j], P[r, j]) for j in range(len(G))]))
        per = lambda P: [s2.auroc(Y[:, j], P[:, j]) for j in range(len(G))]

        def compare(a, b):
            d = [macro(preds[a], r) - macro(preds[b], r) for r in draws]
            pa, pb = per(preds[a]), per(preds[b])
            return {"diff": macro(preds[a]) - macro(preds[b]), "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])],
                    "groups_better": int(sum(x > y for x, y in zip(pa, pb)))}
        res[st] = {"macro_auc": {m: macro(p) for m, p in preds.items()},
                   "compare": {f"{a}-{b}": compare(a, b) for a, b in (("NB5", "NA5"), ("NA5", "NA3"), ("NB5", "NB3"), ("NB3", "NA3"),
                                                                       ("NA5", "prior"))}}
        print(st, json.dumps({k: round(v, 4) for k, v in res[st]["macro_auc"].items()}),
              json.dumps({k: [round(v["diff"], 4)] + [round(x, 4) for x in v["ci95"]] + [v["groups_better"]]
                          for k, v in res[st]["compare"].items()}), flush=True)
    (S5 / "report.json").write_text(json.dumps(res, indent=1) + "\n")


def latency():
    import numpy as np
    import torch
    s2, s3 = load("s2", "cxr_gaze_s2.py"), load("s3", "cxr_gaze_s3.py")
    from PIL import Image
    from transformers import Dinov2Model
    vocab = json.loads((s2.S2 / "vocab.json").read_text())
    dev_rows = s2.load_rows("dev")
    words = reading_words(dev_rows, lambda rid: s2.DATA / rid / "timestamps_transcription.csv")
    rng = np.random.default_rng(0)
    sel = rng.choice(len(dev_rows["t"]), 2200, replace=False)
    feats = np.load(S5.parent / "s3/feats_rad.npy", mmap_mode="r")
    tok = tokenizer()
    res = {"device": torch.cuda.get_device_name(0)}
    # image encoder, once per image
    dino = Dinov2Model.from_pretrained(s3.MODELS / "microsoft__rad-dino", use_safetensors=True).cuda().eval()
    x = torch.randn(1, 3, 518, 518).cuda()
    times = []
    with torch.no_grad():
        for i in range(60):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            dino(pixel_values=x)
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
    res["rad_dino_per_image_ms"] = float(np.median(times[10:]) * 1000)
    base = s3.radbert()[1].cuda().eval()
    tuned = textmodel().cuda().eval()
    tuned.load_state_dict(torch.load(S5 / "textmodel/model.pt", map_location="cuda", weights_only=True))
    # load the arrays once: indexing an NpzFile re-reads and decompresses the whole array on every access
    text3 = {k: v for k, v in np.load(S5.parent / "s3/text_dev.npz").items()}
    text5 = {k: v for k, v in np.load(S5 / "text_dev.npz").items()}
    # image features are computed once per image and stay on the GPU while the image is read (not timed per step)
    on_gpu = {int(k): torch.from_numpy(np.asarray(feats[int(k)], np.float32)[None]).cuda() for k in np.unique(dev_rows["img"][sel])}
    for variant, root in (("NB3", S5.parent / "s3"), ("NB5", S5), ("NB5L", S5)):
        net = s2.make_net(len(vocab) + 2, variant).cuda().eval()
        net.load_state_dict(torch.load(root / variant / "s0/model.pt", map_location="cuda", weights_only=True))
        keys = ("dstate", "words", "wage", "uv", "gvalid", "shown")
        tt = []
        for n_, i in enumerate(sel):
            r, t = dev_rows["reading"][i], dev_rows["t"][i]
            k = int((words[r][1] <= t).sum())
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                if variant == "NB3":
                    x = tok(" ".join(words[r][0][:k]), add_special_tokens=False)["input_ids"][-s3.RMAX:]
                    ids = torch.tensor([[tok.bos_token_id] + x + [tok.eos_token_id]]).cuda()
                    h = base(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
                else:
                    ids = torch.tensor([encode(tok, [w.lower() for w in words[r][0][:k]])[0]]).cuda()
                    h, lg = tuned(ids, torch.ones_like(ids))
                b = {kk: torch.from_numpy(dev_rows[kk][i:i + 1]).cuda() for kk in keys}
                for kk in ("wage", "uv", "shown"):
                    b[kk] = b[kk].float()
                tz = text3 if variant == "NB3" else text5
                b["rtok"], b["rpad"] = torch.from_numpy(tz["rtok"][i:i + 1]).cuda(), torch.from_numpy(tz["rpad"][i:i + 1]).cuda()
                if variant.startswith("NB5"):
                    b["prior"] = torch.from_numpy(tz["prior"][i:i + 1]).cuda()
                net(on_gpu[int(dev_rows["img"][i])], b)
            torch.cuda.synchronize(); tt.append(time.perf_counter() - t0)
        tt = np.array(tt[200:]) * 1000
        res[variant] = {"median_ms": float(np.median(tt)), "p95_ms": float(np.percentile(tt, 95)), "steps": len(tt),
                        "includes": "prefix tokenisation + text encoder + model forward; image features precomputed once per image and kept on the GPU"}
    (S5 / "latency.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def anticipation():
    import csv
    import numpy as np
    s2, te = load("s2", "cxr_gaze_s2.py"), load("te", "cxr_gaze_test.py")
    data, G = sets()
    LEX = s2.Dictation.LEX
    test_paths = {r["id"]: r["words_csv"] for r in json.loads((te.T / "readings.json").read_text())}
    dev_rows, dev_preds = data["dev"]
    neg = dev_rows["y"][:, G] == 0
    thr = {m: np.array([np.quantile(dev_preds[m][neg[:, j], j], 0.9) for j in range(len(G))])
           for m in ("NA3", "NB3", "NA5", "NB5", "NB5L")}
    res = {"thresholds": "per model and group: 90th percentile of development rows with y_g = 0 (10% false-positive rate)"}
    for st, (rows, preds) in data.items():
        path = (lambda rid: s2.DATA / rid / "timestamps_transcription.csv") if st == "dev" else (lambda rid: test_paths[rid])
        onsets = []  # (row indices before the onset, ordered in time; group j; subject)
        for rid in np.unique(rows["reading"]):
            W = list(csv.DictReader(open(path(rid))))
            s = np.array([float(w["timestamp_start_word"]) for w in W])
            tags = np.array([[bool(LEX[g].search(w["word"].lower())) for g in G] for w in W], bool).reshape(len(W), len(G))
            ri = np.flatnonzero(rows["reading"] == rid)
            rt = rows["t"][ri]
            for j in range(len(G)):
                for tw in s[tags[:, j]]:
                    if ((s[tags[:, j]] < tw) & (s[tags[:, j]] > tw - 2)).any():
                        continue
                    before = ri[(rt >= tw - 2) & (rt < tw)]
                    if len(before):
                        onsets.append((before[np.argsort(rows["t"][before])], j, rows["subject"][ri[0]]))

        def ant(m):
            a = []
            for before, j, _ in onsets:
                hit = preds[m][before, j] >= thr[m][j]
                run = 0
                for h in hit[::-1]:
                    if not h:
                        break
                    run += 1
                a.append(0.5 * run)
            return np.array(a)
        A = {m: ant(m) for m in ("NA3", "NB3", "NA5", "NB5", "NB5L")}
        subj = np.array([o[2] for o in onsets])
        us = np.unique(subj)
        idx = {s: np.flatnonzero(subj == s) for s in us}
        rng = np.random.default_rng(20261123)
        draws = [np.concatenate([idx[s] for s in us[rng.integers(0, len(us), len(us))]]) for _ in range(2000)]

        def cmp(a, b):
            d = A[a] - A[b]
            return {"diff_s": float(d.mean()), "ci95": [float(x) for x in np.percentile([d[r].mean() for r in draws], [2.5, 97.5])]}
        res[st] = {"onsets": len(onsets), "mean_s": {m: float(v.mean()) for m, v in A.items()},
                   "share_ge_1s": {m: float((v >= 1).mean()) for m, v in A.items()},
                   "compare": {"NB3-NA3": cmp("NB3", "NA3"), "NB5-NA5": cmp("NB5", "NA5"), "NB5L-NA5": cmp("NB5L", "NA5")}}
        print(st, json.dumps(res[st]), flush=True)
    (S5 / "anticipation.json").write_text(json.dumps(res, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("extract", "corpus", "tune", "textfeat", "score", "report", "latency", "anticipation"))
    ap.add_argument("--zip")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.stage == "extract":
        extract(a.zip, a.out)
        return
    S5.mkdir(parents=True, exist_ok=True)
    {"corpus": corpus, "tune": tune, "textfeat": textfeat, "score": score, "report": report, "latency": latency,
     "anticipation": anticipation}[a.stage]()


if __name__ == "__main__":
    main()
