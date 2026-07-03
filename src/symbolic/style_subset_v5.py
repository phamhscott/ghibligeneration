"""v5: style-targeted fine-tuning by musical statistics.

Instead of choosing only composer names, select MAESTRO training pieces whose
MIDI statistics resemble the target aesthetic: peaceful / nostalgic / Ghibli-ish
solo piano. Then fine-tune the full-MAESTRO v4 Transformer on this subset and
generate phrase-constrained model-only samples.
"""

import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import pretty_midi
import torch
import torch.nn as nn
import torch.nn.functional as F
from miditok import REMI
from torch.utils.data import DataLoader, Dataset


sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Scott\Desktop\school\cse153\Assignment2")
OUT_DIR = ROOT / "out"
MAESTRO_DIR = ROOT / "data" / "maestro-v3.0.0"
CSV_PATH = MAESTRO_DIR / "maestro-v3.0.0.csv"
TOKENIZER_PATH = OUT_DIR / "v4_tokenizer_expressive_remi.json"
TOKENS_CACHE = OUT_DIR / "v4_tokens_expressive_remi.pkl"
PRETRAIN_CKPT = OUT_DIR / "v4_transformer_pretrained_full_maestro.pt"
STYLE_CKPT = OUT_DIR / "v5_transformer_style_stats_finetuned.pt"
STYLE_HISTORY = OUT_DIR / "v5_style_finetune_history.json"
STYLE_STATS_CSV = OUT_DIR / "v5_style_piece_stats.csv"
STYLE_SUBSET_CSV = OUT_DIR / "v5_style_subset.csv"
SUMMARY_PATH = OUT_DIR / "v5_style_summary.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42


class CausalTransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=384, n_head=8, n_layer=6, max_len=512, dropout=0.15):
        super().__init__()
        self.max_len = max_len
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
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
        _, length = x.shape
        pos = torch.arange(length, device=x.device).unsqueeze(0)
        h = self.tok_embed(x) + self.pos_embed(pos)
        h = self.drop(h)
        h = self.encoder(h, mask=self.causal_mask[:length, :length], is_causal=True)
        h = self.ln_f(h)
        return self.head(h)


class RandomChunkDataset(Dataset):
    def __init__(self, sequences, chunk_len, samples_per_epoch, seed=SEED):
        self.sequences = [np.asarray(s, dtype=np.int64) for s in sequences if len(s) > chunk_len + 1]
        self.chunk_len = chunk_len
        self.samples_per_epoch = samples_per_epoch
        self.rng = np.random.default_rng(seed)
        lengths = np.array([len(s) for s in self.sequences], dtype=float)
        self.probs = lengths / lengths.sum()

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        seq = self.sequences[self.rng.choice(len(self.sequences), p=self.probs)]
        start = int(self.rng.integers(0, len(seq) - self.chunk_len - 1))
        chunk = seq[start:start + self.chunk_len + 1]
        return torch.from_numpy(chunk[:-1].astype(np.int64)), torch.from_numpy(chunk[1:].astype(np.int64))


class EvalChunkDataset(Dataset):
    def __init__(self, sequences, chunk_len, max_chunks=240):
        chunks = []
        for seq in sequences:
            seq = np.asarray(seq, dtype=np.int64)
            for start in range(0, max(0, len(seq) - chunk_len - 1), chunk_len):
                chunks.append(seq[start:start + chunk_len + 1])
                if len(chunks) >= max_chunks:
                    break
            if len(chunks) >= max_chunks:
                break
        self.chunks = chunks

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        return torch.from_numpy(chunk[:-1].astype(np.int64)), torch.from_numpy(chunk[1:].astype(np.int64))


def extract_piece_stats(path):
    pm = pretty_midi.PrettyMIDI(str(path))
    notes = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            if n.end > n.start:
                notes.append((float(n.start), int(n.pitch), float(n.end - n.start), int(n.velocity)))
    if len(notes) < 50:
        return None
    notes.sort(key=lambda x: (x[0], x[1]))
    starts = np.array([n[0] for n in notes])
    pitches = np.array([n[1] for n in notes])
    durs = np.array([n[2] for n in notes])
    vels = np.array([n[3] for n in notes])
    onsets = np.unique(np.round(starts, 3))
    ioi = np.diff(onsets) if len(onsets) > 1 else np.array([])

    top = []
    i = 0
    while i < len(notes):
        st = notes[i][0]
        group = [notes[i]]
        i += 1
        while i < len(notes) and notes[i][0] - st < 0.03:
            group.append(notes[i])
            i += 1
        upper = [g[1] for g in group if g[1] >= 45]
        if upper:
            top.append(max(upper))
    intervals = np.diff(np.array(top)) if len(top) > 1 else np.array([])
    duration = float(pm.get_end_time())
    tempo = float(np.median(pm.estimate_tempi())) if len(pm.estimate_tempi()) else 120.0
    return {
        "duration_s": duration,
        "tempo_est": tempo,
        "notes_per_sec": float(len(notes) / max(duration, 1e-6)),
        "onsets_per_sec": float(len(onsets) / max(duration, 1e-6)),
        "velocity_mean": float(vels.mean()),
        "velocity_p90": float(np.percentile(vels, 90)),
        "median_duration": float(np.median(durs)),
        "pitch_p5": int(np.percentile(pitches, 5)),
        "pitch_p95": int(np.percentile(pitches, 95)),
        "pitch_range_90": int(np.percentile(pitches, 95) - np.percentile(pitches, 5)),
        "smooth_interval_frac": float((np.abs(intervals) <= 5).sum() / max(len(intervals), 1)),
        "large_leap_frac": float((np.abs(intervals) >= 12).sum() / max(len(intervals), 1)),
        "rest_frac": float((ioi > 0.5).sum() / max(len(ioi), 1)),
        "unique_pitches": int(len(np.unique(pitches))),
    }


def style_score(row):
    # Higher is better for peaceful / nostalgic solo piano. Targets are heuristic.
    score = 0.0
    score -= 0.35 * abs(row["tempo_est"] - 82) / 40
    score -= 0.28 * abs(row["notes_per_sec"] - 5.5) / 5
    score -= 0.22 * abs(row["onsets_per_sec"] - 4.5) / 4
    score -= 0.20 * abs(row["velocity_mean"] - 48) / 30
    score -= 0.15 * abs(row["median_duration"] - 0.22) / 0.25
    score -= 0.18 * max(0, row["pitch_range_90"] - 52) / 40
    score += 0.34 * row["smooth_interval_frac"]
    score -= 0.28 * row["large_leap_frac"]
    score += 0.12 * min(row["rest_frac"], 0.12) / 0.12
    score += 0.08 * (1.0 if 50 <= row["unique_pitches"] <= 86 else 0.0)
    return float(score)


def build_style_subset(meta):
    if STYLE_SUBSET_CSV.exists() and STYLE_STATS_CSV.exists():
        stats = pd.read_csv(STYLE_STATS_CSV)
        subset = pd.read_csv(STYLE_SUBSET_CSV)
        print(f"loaded style subset: {len(subset)} pieces")
        return stats, subset

    rows = []
    train_meta = meta[meta["split"] == "train"].reset_index(drop=False).rename(columns={"index": "meta_index"})
    for i, row in train_meta.iterrows():
        st = extract_piece_stats(MAESTRO_DIR / row["midi_filename"])
        if st is None:
            continue
        st.update({
            "all_train_index": i,
            "meta_index": int(row["meta_index"]),
            "canonical_composer": row["canonical_composer"],
            "canonical_title": row["canonical_title"],
            "midi_filename": row["midi_filename"],
        })
        st["style_score"] = style_score(st)
        rows.append(st)
        if (i + 1) % 100 == 0:
            print(f"  scored {i + 1}/{len(train_meta)} train pieces", flush=True)
    stats = pd.DataFrame(rows).sort_values("style_score", ascending=False)
    subset = stats.head(180).copy()
    stats.to_csv(STYLE_STATS_CSV, index=False)
    subset.to_csv(STYLE_SUBSET_CSV, index=False)
    print(f"saved style subset: {len(subset)} pieces")
    return stats, subset


@torch.no_grad()
def eval_ppl(model, dl, vocab_size):
    model.eval()
    total_loss, total_n = 0.0, 0
    for x, y in dl:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_n += y.numel()
    return float(math.exp(total_loss / max(total_n, 1)))


def train_style_model(model, train_seqs, val_seqs, vocab_size):
    if STYLE_CKPT.exists():
        model.load_state_dict(torch.load(STYLE_CKPT, map_location=DEVICE, weights_only=True))
        print(f"loaded style checkpoint -> {STYLE_CKPT}")
        return model

    train_ds = RandomChunkDataset(train_seqs, 512, samples_per_epoch=2200, seed=SEED + 5)
    val_ds = EvalChunkDataset(val_seqs, 512, max_chunks=240)
    train_dl = DataLoader(train_ds, batch_size=24, shuffle=False, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=24, shuffle=False)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)
    best_ppl = float("inf")
    best_state = None
    hist = []
    for epoch in range(1, 19):
        model.train()
        total_loss, total_n = 0.0, 0
        t0 = time.time()
        for x, y in train_dl:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * y.numel()
            total_n += y.numel()
        sched.step()
        train_ppl = math.exp(total_loss / max(total_n, 1))
        val_ppl = eval_ppl(model, val_dl, vocab_size)
        row = {"epoch": epoch, "train_ppl": train_ppl, "val_ppl": val_ppl, "seconds": time.time() - t0}
        hist.append(row)
        mark = ""
        if val_ppl < best_ppl:
            best_ppl = val_ppl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *"
        print(f"  style epoch {epoch:02d}/18 train_ppl={train_ppl:.2f} val_ppl={val_ppl:.2f}{mark}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), STYLE_CKPT)
    STYLE_HISTORY.write_text(json.dumps(hist, indent=2), encoding="utf-8")
    return model


def apply_top_p(logits, top_p):
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cumprobs > top_p
    remove[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask.scatter_(-1, sorted_idx, remove)
    return logits.masked_fill(mask, -float("inf"))


def no_repeat_ngram_mask(logits, generated, ngram=5):
    if len(generated) < ngram - 1:
        return logits
    prefix = tuple(generated[-(ngram - 1):])
    banned = []
    for i in range(len(generated) - ngram + 1):
        if tuple(generated[i:i + ngram - 1]) == prefix:
            banned.append(generated[i + ngram - 1])
    if banned:
        logits[:, banned] = -float("inf")
    return logits


@torch.no_grad()
def sample_fixed_bars(model, tokenizer, target_bars=16, max_tokens=4200, temperature=0.98, top_p=0.91, seed=SEED):
    id_to_tok = {v: k for k, v in tokenizer.vocab.items()}
    bar_id = int(tokenizer["Bar_None"])

    def token_pitch(token_id):
        s = id_to_tok.get(int(token_id), "")
        return int(s.split("_")[1]) if s.startswith("Pitch_") else None

    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    out = [bar_id]
    recent_pitches = []
    bars = 1
    model.eval()
    for _ in range(max_tokens - 1):
        ctx = out[-model.max_len:]
        x = torch.tensor([ctx], dtype=torch.long, device=DEVICE)
        logits = model(x)[:, -1, :] / temperature
        for tok_id, count in Counter(out[-128:]).items():
            logits[:, tok_id] -= 0.45 * min(count, 4)
        for pitch, count in Counter(recent_pitches[-32:]).items():
            key = f"Pitch_{pitch}"
            if key in tokenizer.vocab:
                logits[:, tokenizer[key]] -= 0.8 * min(count, 3)
        logits = no_repeat_ngram_mask(logits, out, 5)
        logits = apply_top_p(logits, top_p)
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=rng)
        nxt_id = int(nxt.item())
        out.append(nxt_id)
        if nxt_id == bar_id:
            bars += 1
            if bars > target_bars:
                break
        p = token_pitch(nxt_id)
        if p is not None:
            recent_pitches.append(p)
    return out


def metrics(path):
    pm = pretty_midi.PrettyMIDI(str(path))
    notes = sorted(
        [(n.start, n.pitch, n.end - n.start, n.velocity) for inst in pm.instruments for n in inst.notes if not inst.is_drum],
        key=lambda x: x[0],
    )
    starts = np.array([n[0] for n in notes])
    pitches = np.array([n[1] for n in notes])
    durs = np.array([n[2] for n in notes])
    onsets = np.unique(np.round(starts, 3))
    vals, counts = np.unique(pitches, return_counts=True)
    duration = pm.get_end_time()
    return {
        "duration_s": float(duration),
        "notes_per_sec": float(len(notes) / max(duration, 1e-6)),
        "onsets_per_sec": float(len(onsets) / max(duration, 1e-6)),
        "pitch_p5": int(np.percentile(pitches, 5)),
        "pitch_p95": int(np.percentile(pitches, 95)),
        "unique_pitches": int(len(vals)),
        "max_pitch_frac": float(counts.max() / counts.sum()),
        "median_duration": float(np.median(durs)),
    }


def candidate_score(m):
    return (
        0.25 * abs(m["notes_per_sec"] - 5.0)
        + 0.18 * abs(m["onsets_per_sec"] - 4.3)
        + 0.20 * abs(m["median_duration"] - 0.22)
        + 0.60 * max(0.0, m["max_pitch_frac"] - 0.08)
        - 0.035 * min(m["unique_pitches"], 70)
    )


def main():
    print(f"device: {DEVICE}")
    meta = pd.read_csv(CSV_PATH, encoding="utf-8")
    stats, subset = build_style_subset(meta)
    print("\nTop style-selected composers:")
    print(subset["canonical_composer"].value_counts().head(12).to_string())
    print("\nStyle subset stat means:")
    print(subset[["tempo_est", "notes_per_sec", "velocity_mean", "median_duration", "smooth_interval_frac", "rest_frac"]].mean().to_string())

    with open(TOKENS_CACHE, "rb") as f:
        token_data = pickle.load(f)
    selected_indices = subset["all_train_index"].astype(int).tolist()
    train_seqs = [token_data["all_train"][i] for i in selected_indices if i < len(token_data["all_train"])]
    val_seqs = token_data["imp_val"]

    tokenizer = REMI(params=TOKENIZER_PATH)
    model = CausalTransformerLM(len(tokenizer)).to(DEVICE)
    model.load_state_dict(torch.load(PRETRAIN_CKPT, map_location=DEVICE, weights_only=True))
    model = train_style_model(model, train_seqs, val_seqs, len(tokenizer))

    rows = []
    for seed in range(6100, 6120):
        for temp, top_p in [(0.94, 0.88), (0.98, 0.90), (1.02, 0.92)]:
            ids = sample_fixed_bars(model, tokenizer, temperature=temp, top_p=top_p, seed=seed)
            path = OUT_DIR / f"v5_style_phrase_seed{seed}_t{temp:.2f}_p{top_p:.2f}.mid"
            tokenizer.decode([ids]).dump_midi(str(path))
            m = metrics(path)
            rows.append({"score": candidate_score(m), "seed": seed, "temperature": temp, "top_p": top_p, "file": str(path), "metrics": m})
        if (seed - 6099) % 5 == 0:
            print(f"  sampled through seed {seed}", flush=True)
    rows.sort(key=lambda r: r["score"])
    best = rows[0]
    best_path = OUT_DIR / "symbolic_unconditioned_style_stats_phrase.mid"
    copyfile(best["file"], best_path)

    summary = {
        "style_subset_size": int(len(subset)),
        "top_composers": subset["canonical_composer"].value_counts().head(20).to_dict(),
        "subset_stat_means": subset[["tempo_est", "notes_per_sec", "velocity_mean", "median_duration", "smooth_interval_frac", "rest_frac"]].mean().to_dict(),
        "selected": best,
        "top_10": rows[:10],
        "output_file": str(best_path),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nTop 5 v5 style candidates:")
    print(f"{'rank':>4} {'score':>7} {'seed':>5} {'t':>4} {'p':>4} {'n/s':>5} {'on/s':>5} {'uniq':>4} {'med':>5} file")
    for rank, row in enumerate(rows[:5], 1):
        m = row["metrics"]
        print(
            f"{rank:>4} {row['score']:>7.3f} {row['seed']:>5} {row['temperature']:>4.2f} {row['top_p']:>4.2f} "
            f"{m['notes_per_sec']:>5.2f} {m['onsets_per_sec']:>5.2f} {m['unique_pitches']:>4} {m['median_duration']:>5.2f} "
            f"{Path(row['file']).name}"
        )
    print(f"\nselected -> {best_path}")
    print(f"summary -> {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
