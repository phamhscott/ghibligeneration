"""v5 symbolic pipeline — Step 2: tokenize calm corpus + train all 3 models.

Pipeline:
  1. Train a fresh REMI tokenizer on the calm-corpus windows.
  2. Tokenize all windows -> train/val/test arrays (by MAESTRO split column).
  3. Train Markov (1st and 2nd order with Kneser-Ney-like Laplace smoothing).
  4. Train an LSTM language model.
  5. Train a small decoder-only Transformer.
  6. Report train/val/test perplexity for all four models.

Idempotent: caches tokenizer, tokens, model weights.
"""

import json
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from miditok import REMI, TokenizerConfig
from symusic import Score
from torch.utils.data import DataLoader, Dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2")
CORPUS_DIR = ROOT / "out" / "v5_calm_corpus"
MANIFEST = CORPUS_DIR / "_manifest.csv"
OUT_DIR = ROOT / "out"
TOKENIZER_PATH = OUT_DIR / "v5_tokenizer.json"
TOKENS_CACHE = OUT_DIR / "v5_tokens.pkl"
MARKOV_PATH = OUT_DIR / "v5_markov.pkl"
LSTM_PATH = OUT_DIR / "v5_lstm.pt"
TRANSFORMER_PATH = OUT_DIR / "v5_transformer.pt"
SUMMARY_PATH = OUT_DIR / "v5_summary.json"

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------- step 1: tokenizer ----------

def build_or_load_tokenizer(paths):
    if TOKENIZER_PATH.exists():
        tok = REMI(params=TOKENIZER_PATH)
        print(f"[tok] loaded vocab={len(tok)}")
        return tok
    config = TokenizerConfig(
        num_velocities=16,
        beat_res={(0, 4): 8, (4, 12): 4},
        use_chords=False,
        use_tempos=False,         # we override tempo at render time
        use_sustain_pedals=False,
        use_rests=True,
        use_time_signatures=False,
        use_programs=False,
        remove_duplicated_notes=True,
    )
    tok = REMI(config)
    print(f"[tok] built vocab={len(tok)}")
    tok.save(TOKENIZER_PATH)
    return tok


# ---------- step 2: tokenize ----------

def tokenize(tok, paths, label):
    seqs, skipped = [], 0
    t0 = time.time()
    for i, p in enumerate(paths, 1):
        try:
            ids = tok(Score(str(p)))[0].ids
            if len(ids) >= 64:
                seqs.append(np.array(ids, dtype=np.int32))
            else:
                skipped += 1
        except Exception:
            skipped += 1
        if i % 500 == 0 or i == len(paths):
            print(f"  [{label}] {i}/{len(paths)} ok={len(seqs)} skip={skipped} {time.time()-t0:.1f}s",
                  flush=True)
    return seqs


def build_or_load_tokens(tok):
    if TOKENS_CACHE.exists():
        with open(TOKENS_CACHE, "rb") as f:
            data = pickle.load(f)
        print(f"[tokens] loaded train={len(data['train'])} val={len(data['val'])} test={len(data['test'])}")
        return data
    man = pd.read_csv(MANIFEST)
    train = [Path(ROOT / row.window_path) for row in man[man["split"]=="train"].itertuples()]
    val   = [Path(ROOT / row.window_path) for row in man[man["split"]=="validation"].itertuples()]
    test  = [Path(ROOT / row.window_path) for row in man[man["split"]=="test"].itertuples()]
    data = {
        "train": tokenize(tok, train, "train"),
        "val":   tokenize(tok, val, "val"),
        "test":  tokenize(tok, test, "test"),
    }
    with open(TOKENS_CACHE, "wb") as f:
        pickle.dump(data, f)
    print(f"[tokens] saved train={len(data['train'])} val={len(data['val'])} test={len(data['test'])}")
    return data


# ---------- step 3: Markov ----------

def train_markov(train_seqs, vocab_size, order=2):
    """Markov model with linear-interpolation back-off to unigram."""
    uni = Counter()
    bi = defaultdict(Counter)
    tri = defaultdict(Counter)
    for s in train_seqs:
        for i, t in enumerate(s):
            uni[int(t)] += 1
            if i >= 1:
                bi[int(s[i-1])][int(t)] += 1
            if i >= 2:
                tri[(int(s[i-2]), int(s[i-1]))][int(t)] += 1
    total = sum(uni.values())
    # Smooth with Laplace + linear interpolation back-off
    return dict(uni=dict(uni), bi={k: dict(v) for k, v in bi.items()},
                tri={k: dict(v) for k, v in tri.items()},
                total=total, vocab=vocab_size, order=order)


def markov_ppl(model, seqs, lam_uni=0.05, lam_bi=0.3, lam_tri=0.65, eps=1e-9):
    uni = model["uni"]; bi = model["bi"]; tri = model["tri"]; V = model["vocab"]
    total = model["total"]
    log_p = 0.0
    n_tok = 0
    for s in seqs:
        for i, t in enumerate(s):
            t = int(t)
            p_uni = (uni.get(t, 0) + 1) / (total + V)
            if i >= 1:
                ctx = int(s[i-1])
                d = bi.get(ctx, {})
                p_bi = d.get(t, 0) / max(sum(d.values()), 1) if d else 0
            else:
                p_bi = 0.0
            if i >= 2:
                ctx2 = (int(s[i-2]), int(s[i-1]))
                d = tri.get(ctx2, {})
                p_tri = d.get(t, 0) / max(sum(d.values()), 1) if d else 0
            else:
                p_tri = 0.0
            if i == 0:
                p = p_uni
            elif i == 1:
                p = lam_uni * p_uni + (1 - lam_uni) * (p_bi if p_bi > 0 else p_uni)
            else:
                # Trigram blend; if trigram missing, fall back to bigram, etc.
                if p_tri > 0:
                    p = lam_tri * p_tri + lam_bi * (p_bi if p_bi > 0 else p_uni) + lam_uni * p_uni
                elif p_bi > 0:
                    p = (lam_bi + lam_tri) * p_bi + (lam_uni + 0.0) * p_uni
                else:
                    p = p_uni
            log_p += math.log(max(p, eps))
            n_tok += 1
    return math.exp(-log_p / max(n_tok, 1))


# ---------- step 4: LSTM ----------

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, emb=192, hid=384, layers=2, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb)
        self.lstm = nn.LSTM(emb, hid, num_layers=layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hid, vocab_size)

    def forward(self, x):
        h = self.emb(x)
        h, _ = self.lstm(h)
        return self.head(self.drop(h))


# ---------- step 5: Transformer ----------

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=320, n_head=8, n_layer=5, max_len=512, dropout=0.15):
        super().__init__()
        self.max_len = max_len
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        mask = torch.triu(torch.ones(max_len, max_len), diagonal=1).bool()
        self.register_buffer("causal_mask", mask)

    def forward(self, x):
        _, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.drop(self.tok(x) + self.pos(pos))
        h = self.encoder(h, mask=self.causal_mask[:L, :L], is_causal=True)
        return self.head(self.ln_f(h))


# ---------- dataset helpers ----------

def concat_seqs(seqs):
    """Concatenate sequences into a single 1-D int64 array (no special separator;
    REMI Bar_None tokens already mark window boundaries naturally)."""
    return np.concatenate([np.asarray(s, np.int64) for s in seqs], axis=0)


class ChunkDS(Dataset):
    def __init__(self, seqs, chunk, n_per_epoch, seed):
        self.stream = concat_seqs(seqs)
        self.c = chunk
        self.n = n_per_epoch
        self.rng = np.random.default_rng(seed)
        assert len(self.stream) > chunk + 1, f"stream too short: {len(self.stream)} < {chunk+1}"

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        st = int(self.rng.integers(0, len(self.stream) - self.c - 1))
        ch = self.stream[st:st + self.c + 1]
        return torch.from_numpy(ch[:-1]), torch.from_numpy(ch[1:])


class EvalDS(Dataset):
    def __init__(self, seqs, chunk):
        stream = concat_seqs(seqs)
        chunks = []
        for i in range(0, len(stream) - chunk - 1, chunk):
            chunks.append(stream[i:i + chunk + 1])
        self.chunks = chunks
        self.c = chunk

    def __len__(self): return len(self.chunks)

    def __getitem__(self, i):
        ch = self.chunks[i]
        return torch.from_numpy(ch[:-1]), torch.from_numpy(ch[1:])


def nn_ppl(model, dl):
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            tot_loss += loss.item()
            tot_tok += y.numel()
    return math.exp(tot_loss / max(tot_tok, 1))


def train_nn(model, name, train_seqs, val_seqs, ckpt_path, *, chunk=384, n_per_epoch=2000,
             batch_size=32, lr=3e-3, epochs=20, weight_decay=1e-2):
    if ckpt_path.exists():
        sd = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(sd["model"])
        print(f"[{name}] loaded checkpoint val_ppl={sd.get('val_ppl', '?')}")
        return model
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_ds = ChunkDS(train_seqs, chunk, n_per_epoch, SEED)
    val_ds = EvalDS(val_seqs, chunk)
    train_dl = DataLoader(train_ds, batch_size=batch_size, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=batch_size, num_workers=0)
    best_val = float("inf"); best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        tr_loss, tr_tok = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item() * y.numel()
            tr_tok += y.numel()
        sched.step()
        tr_ppl = math.exp(tr_loss / max(tr_tok, 1))
        val_ppl = nn_ppl(model, val_dl)
        print(f"  [{name}] ep{ep:>2d} tr_ppl={tr_ppl:.2f} val_ppl={val_ppl:.2f} {time.time()-t0:.1f}s", flush=True)
        if val_ppl < best_val:
            best_val = val_ppl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    torch.save({"model": model.state_dict(), "val_ppl": best_val}, ckpt_path)
    print(f"[{name}] saved best val_ppl={best_val:.2f} -> {ckpt_path}")
    return model


# ---------- main ----------

def main():
    print(f"Device: {DEVICE}")
    if not MANIFEST.exists():
        raise SystemExit("Run symbolic_v5_filter.py first")
    man = pd.read_csv(MANIFEST)
    train_paths = [str(ROOT / r.window_path) for r in man[man["split"]=="train"].itertuples()]

    tok = build_or_load_tokenizer(train_paths)
    if not TOKENIZER_PATH.exists():
        tok.save(TOKENIZER_PATH)
    data = build_or_load_tokens(tok)
    vocab = len(tok)

    print(f"vocab={vocab}")
    print(f"train tokens: {sum(len(s) for s in data['train']):,}")
    print(f"val tokens:   {sum(len(s) for s in data['val']):,}")
    print(f"test tokens:  {sum(len(s) for s in data['test']):,}")

    # --- Markov ---
    print("\n=== Markov ===")
    if MARKOV_PATH.exists():
        with open(MARKOV_PATH, "rb") as f:
            mk = pickle.load(f)
    else:
        mk = train_markov(data["train"], vocab, order=2)
        with open(MARKOV_PATH, "wb") as f:
            pickle.dump(mk, f)
    mk_train = markov_ppl(mk, data["train"][:200])  # subsample for speed
    mk_val   = markov_ppl(mk, data["val"])
    mk_test  = markov_ppl(mk, data["test"])
    print(f"Markov (2nd-order interpolated): train={mk_train:.1f} val={mk_val:.1f} test={mk_test:.1f}")

    # --- LSTM ---
    print("\n=== LSTM ===")
    lstm = LSTMModel(vocab)
    n_params = sum(p.numel() for p in lstm.parameters())
    print(f"LSTM params: {n_params/1e6:.2f}M")
    lstm = train_nn(lstm, "lstm", data["train"], data["val"], LSTM_PATH,
                    chunk=384, n_per_epoch=1500, batch_size=32, lr=3e-3, epochs=20)
    eval_chunk = 384
    lstm_train = nn_ppl(lstm, DataLoader(EvalDS(data["train"][:200], eval_chunk), batch_size=32))
    lstm_val   = nn_ppl(lstm, DataLoader(EvalDS(data["val"], eval_chunk), batch_size=32))
    lstm_test  = nn_ppl(lstm, DataLoader(EvalDS(data["test"], eval_chunk), batch_size=32))
    print(f"LSTM: train={lstm_train:.1f} val={lstm_val:.1f} test={lstm_test:.1f}")

    # --- Transformer ---
    print("\n=== Transformer ===")
    tr = TransformerLM(vocab, d_model=320, n_head=8, n_layer=5, max_len=512, dropout=0.15)
    n_params = sum(p.numel() for p in tr.parameters())
    print(f"Transformer params: {n_params/1e6:.2f}M")
    tr = train_nn(tr, "transformer", data["train"], data["val"], TRANSFORMER_PATH,
                  chunk=384, n_per_epoch=2000, batch_size=32, lr=8e-4, epochs=24, weight_decay=5e-2)
    tr_train = nn_ppl(tr, DataLoader(EvalDS(data["train"][:200], eval_chunk), batch_size=32))
    tr_val   = nn_ppl(tr, DataLoader(EvalDS(data["val"], eval_chunk), batch_size=32))
    tr_test  = nn_ppl(tr, DataLoader(EvalDS(data["test"], eval_chunk), batch_size=32))
    print(f"Transformer: train={tr_train:.1f} val={tr_val:.1f} test={tr_test:.1f}")

    summary = {
        "vocab": vocab,
        "train_pieces": len(data["train"]),
        "val_pieces": len(data["val"]),
        "test_pieces": len(data["test"]),
        "markov":       {"train": mk_train, "val": mk_val, "test": mk_test},
        "lstm":         {"train": lstm_train, "val": lstm_val, "test": lstm_test},
        "transformer":  {"train": tr_train, "val": tr_val, "test": tr_test},
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary -> {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
