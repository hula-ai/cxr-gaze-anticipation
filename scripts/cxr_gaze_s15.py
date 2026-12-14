#!/usr/bin/env python3
"""S15 of configs/cxr_gaze/s15_llm_prior_v1.json: a LoRA-tuned decoder LLM (Qwen2.5-1.5B) as the causal text prior.

  tune                          LoRA + projection + group head on the s5 corpus (GPU)     -> s15/llmprior/{model.pt,run.json,log.jsonl}
  textfeat                      prefix features for fit/dev and the test sets (GPU)       -> s15/llm/s5/text_{fit,dev}.npz, s15/text_<set>.npz
  prep                          symlinked training root                                   -> s15/llm/{s2,s3}
  train --variant V --seed S    NA5 | NB5L on the LLM prior (GPU)                         -> s15/llm/s5/<V>/s<S>
  eval                          test sets (GPU)                                           -> s15/llm_eval.json
"""
from release_paths import DATA_ROOT, MODEL_ROOT, TOOLS_ROOT  # noqa: F401
import argparse
import gzip
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = "configs/cxr_gaze/s15_llm_prior_v1.json"
LLM = (MODEL_ROOT / "Qwen__Qwen2.5-1.5B")
NTOK, NHEAD, DIM = 254, 16, 768


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s11 = load("s11", "cxr_gaze_s11.py")
s2, s5, te = s11.s2, s11.s5, s11.te
SETS, G = s11.SETS, s11.G
OUT = s2.OUT / "s15"
LL = OUT / "llm"
PRIOR = OUT / "llmprior"


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(LLM))


def start_id(tok):
    return tok.convert_tokens_to_ids("<|endoftext|>")


def llm_net(lora=True):
    import torch
    from torch import nn
    from transformers import AutoModel
    base = AutoModel.from_pretrained(str(LLM), torch_dtype=torch.float16)
    if lora:
        from peft import LoraConfig, get_peft_model
        base = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

    class Prior(nn.Module):
        def __init__(self):
            super().__init__()
            self.llm = base
            self.proj = nn.Linear(base.config.hidden_size, DIM)
            self.head = nn.Linear(DIM, NHEAD)

        def forward(self, ids, att):
            h = self.llm(input_ids=ids, attention_mask=att).last_hidden_state
            z = self.proj(h.float())
            return z, self.head(z)
    return Prior()


def word_tokens(tok, words):
    """token ids of ' '.join(words) and the word index of each token"""
    text = " ".join(words)
    starts = np.cumsum([0] + [len(w) + 1 for w in words[:-1]]) if words else np.zeros(0, int)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    wid = [int(np.searchsorted(starts, max(b - 1, 0), side="right") - 1) for a, b in enc["offset_mapping"]]
    return enc["input_ids"], wid


def encode(tok, words):
    """start + tokens (left-truncated to NTOK) and the position of each word's last token (-1 if cut), as s5.encode"""
    ids, wid = word_tokens(tok, words)
    cut = max(0, len(ids) - NTOK)
    ids, wid = ids[cut:], wid[cut:]
    last = [-1] * len(words)
    for j, w in enumerate(wid):
        last[w] = j + 1
    return [start_id(tok)] + ids, last


# ------------------------------------------------------------------ tune

def tune_stage():
    import torch
    info = json.loads((s5.S5 / "corpus.json").read_text())
    K, LEX = info["K"], s2.Dictation.LEX
    tok = tokenizer()
    data = {"train": [], "val": []}
    with gzip.open(s5.S5 / "corpus.jsonl.gz", "rt") as f:
        for line in f:
            d = json.loads(line)
            words = d["words"]
            ids, wid = word_tokens(tok, words)
            ids, wid = ids[:NTOK], wid[:NTOK]                      # keep the first NTOK tokens (s5: truncation=True)
            if not ids:
                continue
            nw = max(wid) + 1
            tags = np.array([[bool(LEX[g].search(w)) for g in G] for w in words[:nw]], bool).reshape(nw, len(G))
            cum = np.concatenate([np.zeros((1, len(G)), int), np.cumsum(tags, 0)])
            y = (cum[np.minimum(np.arange(nw) + 1 + K, nw)] - cum[np.arange(nw) + 1]) > 0
            pos = np.full(nw, -1)
            for j, w in enumerate(wid):
                if w < nw:
                    pos[w] = j + 1
            data["val" if d["val"] else "train"].append((np.array([start_id(tok)] + ids, np.int32), pos.astype(np.int32),
                                                         y.astype(np.int8)))
    print(json.dumps({k: len(v) for k, v in data.items()}), flush=True)
    torch.manual_seed(0)
    dev = torch.device("cuda")
    net = llm_net().to(dev)
    net.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in net.parameters() if p.requires_grad]
    print("trainable", sum(p.numel() for p in params), {str(p.dtype) for p in params}, flush=True)
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    bs, epochs = 32, 3
    steps = epochs * (len(data["train"]) // bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 1000, max(0.0, (steps - s) / max(1, steps - 1000))))
    scaler = torch.cuda.amp.GradScaler()
    PRIOR.mkdir(parents=True, exist_ok=True)
    log = open(PRIOR / "log.jsonl", "w")
    pad = tok.pad_token_id if tok.pad_token_id is not None else start_id(tok)

    def batch(items):
        L = max(len(x[0]) for x in items)
        ids = torch.full((len(items), L), pad, dtype=torch.long)
        att = torch.zeros((len(items), L), dtype=torch.long)
        lab = torch.full((len(items), L, len(G)), -1.0)
        for i, (x, pos, y) in enumerate(items):
            ids[i, :len(x)], att[i, :len(x)] = torch.from_numpy(x.astype(np.int64)), 1
            ok = pos >= 0
            lab[i, torch.from_numpy(pos[ok].astype(np.int64))] = torch.from_numpy(y[ok].astype(np.float32))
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

    def save_trainable(path):
        torch.save({k: v for k, v in net.state_dict().items() if "lora_" in k or k.startswith(("proj.", "head."))}, path)
    best, step, started = -1.0, 0, time.monotonic()
    rng = np.random.default_rng(0)
    net.train()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(data["train"]))
        chunks = [sorted(order[i:i + bs * 100], key=lambda k: len(data["train"][k][0])) for i in range(0, len(order), bs * 100)]
        batches = [c[i:i + bs] for c in chunks for i in range(0, len(c), bs) if len(c[i:i + bs]) == bs]
        rng.shuffle(batches)
        tot, nan = 0.0, 0
        for bidx in batches:
            ids, att, lab = batch([data["train"][k] for k in bidx])
            with torch.autocast("cuda", torch.float16):
                _, logit = net(ids, att)
            m = lab[..., 0] >= 0
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit[m].float(), lab[m])
            if not torch.isfinite(loss):
                nan += 1
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            tot += float(loss) if torch.isfinite(loss) else 0.0
            if step % 200 == 0:
                print(json.dumps({"epoch": epoch, "step": step, "of": steps, "loss": tot / 200, "nonfinite": nan,
                                  "s": round(time.monotonic() - started)}), flush=True)
                tot = 0.0
        auc = evaluate()
        rec = {"epoch": epoch, "step": step, "val_macro_auc": auc, "nonfinite_steps": nan, "s": round(time.monotonic() - started)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if auc > best:
            best = auc
            save_trainable(PRIOR / "model.pt")
            (PRIOR / "run.json").write_text(json.dumps({"best_epoch": epoch, "val_macro_auc": auc, "K": K,
                                                        "train_reports": len(data["train"]), "val_reports": len(data["val"]),
                                                        "radbert_prior_val_macro_auc": json.loads((s5.S5 / "textmodel/run.json").read_text())["val_macro_auc"]},
                                                       indent=1) + "\n")


# ------------------------------------------------------------------ features

def trained_prior():
    import torch
    net = llm_net().cuda().eval()
    sd = torch.load(PRIOR / "model.pt", map_location="cuda", weights_only=True)
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not unexpected and all(("lora_" not in k) and not k.startswith(("proj.", "head.")) for k in missing)
    return net


def prefix_features(net, tok, words_by_reading, keys):
    """as s5.prefix_features with the LLM tokenizer: rtok [n,32,768] f16, rpad [n,32], prior [n,16] f32"""
    import torch
    uniq = sorted(set(keys))
    pos = {k: i for i, k in enumerate(uniq)}
    U = np.zeros((len(uniq), 32, DIM), np.float16)
    P = np.ones((len(uniq), 32), bool)
    Q = np.zeros((len(uniq), NHEAD), np.float32)
    enc = [encode(tok, [w.lower() for w in words_by_reading[r][:k]])[0] for r, k in uniq]
    order = np.argsort([len(x) for x in enc])
    pad = tok.pad_token_id if tok.pad_token_id is not None else start_id(tok)
    with torch.no_grad():
        for i in range(0, len(order), 64):
            sel = order[i:i + 64]
            ids = [enc[j] for j in sel]
            L = max(map(len, ids))
            inp = torch.full((len(ids), L), pad)
            att = torch.zeros((len(ids), L), dtype=torch.long)
            for j, x in enumerate(ids):
                inp[j, :len(x)], att[j, :len(x)] = torch.tensor(x), 1
            with torch.autocast("cuda", torch.float16):
                h, logit = net(inp.cuda(), att.cuda())
            h, logit = h.float().cpu().numpy(), logit.float().cpu().numpy()
            for j, x in zip(sel, ids):
                jj = list(sel).index(j)
                m = min(32, len(x))
                U[j, 32 - m:] = h[jj, len(x) - m:len(x)]
                P[j, 32 - m:] = False
                Q[j] = logit[jj, len(x) - 1]
    idx = np.array([pos[k] for k in keys])
    return U[idx], P[idx], Q[idx]


def textfeat_stage():
    tok = tokenizer()
    net = trained_prior()
    test_paths = {r["id"]: r["words_csv"] for r in json.loads((te.T / "readings.json").read_text())}
    parts = [(p, s2.load_rows(p), lambda rid: s2.DATA / rid / "timestamps_transcription.csv", LL / "s5" / f"text_{p}.npz")
             for p in ("fit", "dev")]
    parts += [(st, dict(np.load(te.T / f"rows_{st}.npz")), lambda rid: test_paths[rid], OUT / f"text_{st}.npz") for st in SETS]
    (LL / "s5").mkdir(parents=True, exist_ok=True)
    for part, rows, paths, dst in parts:
        if dst.exists():
            continue
        words = s5.reading_words(rows, paths)
        keys = [(r, int((words[r][1] <= t).sum())) for r, t in zip(rows["reading"], rows["t"])]
        U, P, Q = prefix_features(net, tok, {r: w for r, (w, _) in words.items()}, keys)
        np.savez(dst, rtok=U, rpad=P, prior=Q)
        print(json.dumps({"part": part, "rows": len(keys), "distinct_prefixes": len(set(keys))}), flush=True)


# ------------------------------------------------------------------ anticipation

def prep_stage():
    links = {LL / "s2/vocab.json": s2.OUT / "s2/vocab.json", LL / "s2/rows_fit.npz": s2.OUT / "s2/rows_fit.npz",
             LL / "s2/rows_dev.npz": s2.OUT / "s2/rows_dev.npz", LL / "s3/feats_rad.npy": s2.OUT / "s3/feats_rad.npy"}
    for dst, src in links.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.symlink(src, dst)
    print("llm root ready", flush=True)


def train_stage(variant, seed):
    s2.S2 = LL / "s2"
    s2.train(variant, seed)


def macro_prior(Y, q):
    cols = [j for j in range(Y.shape[1]) if Y[:, j].min() != Y[:, j].max()]
    return float(np.mean([s2.auroc(Y[:, j], q[:, j]) for j in cols]))


def eval_stage():
    import torch
    res = {"config": CFG, "sets": {}}
    for st in SETS:
        d = s11.test_rows(st)
        z = np.load(OUT / f"text_{st}.npz")
        e = dict(d)
        e["rtok"], e["rpad"], e["prior"] = z["rtok"], z["rpad"], z["prior"]
        feats = torch.from_numpy(np.load(te.T / f"feats_rad_{st}.npy")).cuda()
        P = {m: s11.predict(m, e, feats, LL / "s5") for m in ("NA5", "NB5L")}
        for m, p in P.items():
            np.save(OUT / f"pred_{st}_{m}_llm.npy", p)
        Y, subj = d["y"][:, G], d["subject"]
        r = s11.compare(Y, P, subj)
        sp = s11.saved_preds(st)
        r["llm_vs_radbert_nogaze"] = s11.compare(Y, {"NA5": sp["NA5"], "NA5_llm": P["NA5"]}, subj)["delta"]
        r["radbert_paper"] = {"NA5": s11.compare(Y, sp, subj)["macro_auroc"]}
        r["prior_logits_macro_auroc"] = {"llm": macro_prior(Y, z["prior"][:, G] if z["prior"].shape[1] > len(G) else z["prior"]),
                                         "radbert": macro_prior(Y, d["prior"][:, G] if d["prior"].shape[1] > len(G) else d["prior"])}
        res["sets"][st] = r
        s11.show(f"{st} LLM prior", r)
        print(st, "LLM vs RadBERT No-Gaze", r["llm_vs_radbert_nogaze"], "prior-only", r["prior_logits_macro_auroc"], flush=True)
        del feats
    (OUT / "llm_eval.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("tune", "textfeat", "prep", "train", "eval"))
    ap.add_argument("--variant")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.stage == "train":
        train_stage(a.variant, a.seed)
    else:
        {"tune": tune_stage, "textfeat": textfeat_stage, "prep": prep_stage, "eval": eval_stage}[a.stage]()
